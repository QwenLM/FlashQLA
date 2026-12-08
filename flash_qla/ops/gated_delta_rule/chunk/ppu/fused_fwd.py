# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets

from .utils import should_enable_aiu


MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count
TARGET_NUM_CTAS = int(MULTI_PROCESSOR_COUNT * 0.7)


@tilelang.jit(
    # out_idx=[-3, -2, -1],
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def tilelang_fused_chunk_gdr_fwd(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    store_o,
    is_varlen,
    is_cp,
    state_v_first,
    block_DV=128,
    enable_aiu=False,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    raw_batch_size = T.dynamic("raw_batch_size")
    block_S = chunk_size

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK)
            if state_v_first
            else (1, num_chunks, H, DK, DV)
        )
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    h0_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )
    ht_shape = (
        (raw_batch_size, H, DV, DK)
        if state_v_first
        else (raw_batch_size, H, DK, DV)
    )

    @T.prim_func
    def tilelang_fused_chunk_gdr_fwd_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
        raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
    ):
        with T.Kernel(T.ceildiv(DV, block_DV) * batch_size * H, threads=512) as (bbhv,):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            DV_start = bv * block_DV
            DV_end = (bv + 1) * block_DV

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            seq_split_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")
            chunk_split_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            raw_batch_idx = T.alloc_var("int32")
            raw_seq_end_idx = T.alloc_var("int32")
            need_store_final_state = T.alloc_var("bool")
            raw_batch_idx = cp_seq_map[bb] if is_cp else bb
            raw_seq_end_idx = (
                raw_cu_seqlens[raw_batch_idx + 1] if is_cp else seq_end_idx
            )
            need_store_final_state = store_final_state & (
                raw_seq_end_idx == seq_end_idx
            )

            num_iters = T.alloc_var("int32")
            num_unmasked_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            num_unmasked_iters = (seq_end_idx - seq_start_idx) // block_S

            q_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            o_shared = T.alloc_shared((block_S, block_DV), dtype=o_dtype)
            h_shared = T.alloc_shared(
                (block_DV, DK) if state_v_first else (DK, block_DV),
                dtype=qkva_dtype,
            )
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            vn_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )

            h_fragment = T.alloc_fragment(
                (block_DV, DK) if state_v_first else (DK, block_DV),
                dtype=accum_dtype,
            )
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            v_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_last_local = T.alloc_local((1), dtype=accum_dtype)

            T.use_swizzle(10)

            # Initialize S
            if use_initial_state:
                if state_v_first:
                    T.copy(
                        h0[bb, bh, DV_start:DV_end, 0:DK],
                        h_fragment,
                    )
                else:
                    T.copy(
                        h0[bb, bh, 0:DK, DV_start:DV_end],
                        h_fragment,
                    )
            else:
                T.clear(h_fragment)

            # Main Loop
            for i_s in T.serial(num_iters):
                left = seq_start_idx + i_s * block_S
                right = left + block_S

                # [PRODUCER] Load Q
                if right <= seq_end_idx:
                    T.copy(
                        q[batch_idx, left:right, bhg, 0:DK],
                        q_shared[:, :],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                else:
                    for j_s, j_k in T.Parallel(block_S, DK):
                        if left + j_s < seq_end_idx:
                            q_shared[j_s, j_k] = q[batch_idx, left + j_s, bhg, j_k]
                        else:
                            q_shared[j_s, j_k] = 0
                # [PRODUCER] Load K
                if right <= seq_end_idx:
                    T.copy(
                        k[batch_idx, left:right, bhg, 0:DK],
                        k_shared[:, :],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                else:
                    for j_s, j_k in T.Parallel(block_S, DK):
                        if left + j_s < seq_end_idx:
                            k_shared[j_s, j_k] = k[batch_idx, left + j_s, bhg, j_k]
                        else:
                            k_shared[j_s, j_k] = 0
                # [PRODUCER] Load V
                if right <= seq_end_idx:
                    T.copy(
                        v[batch_idx, left:right, bh, DV_start:DV_end],
                        v_shared[:, :],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                else:
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        if left + j_s < seq_end_idx:
                            v_shared[j_s, j_v] = v[batch_idx, left + j_s, bh, DV_start + j_v]
                        else:
                            v_shared[j_s, j_v] = 0
                # [PRODUCER] Load beta
                if right <= seq_end_idx:
                    for j_s in T.Parallel(block_S):
                        b_shared[j_s] = b[batch_idx, left + j_s, bh]
                else:
                    for j_s in T.Parallel(block_S):
                        if left + j_s < seq_end_idx:
                            b_shared[j_s] = b[batch_idx, left + j_s, bh]
                        else:
                            b_shared[j_s] = 0
                # [PRODUCER] Load A
                if right <= seq_end_idx:
                    T.copy(
                        a[batch_idx, left:right, bh, 0:block_S],
                        a_shared[:, :],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                else:
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if left + j_s < seq_end_idx:
                            a_shared[j_s, j_t] = a[batch_idx, left + j_s, bh, j_t]
                        else:
                            a_shared[j_s, j_t] = 0
                # [PRODUCER] Load gamma
                if right <= seq_end_idx:
                    for j_s in T.Parallel(block_S):
                        g_shared[j_s] = g[batch_idx, left + j_s, bh]
                else:
                    for j_s in T.Parallel(block_S):
                        if left + j_s < seq_end_idx:
                            g_shared[j_s] = g[batch_idx, left + j_s, bh]
                        else:
                            g_shared[j_s] = g[batch_idx, seq_end_idx - 1, bh]

                T.ptx_commit_group()
                T.sync_threads()

                # [CONSUMER_S] S4[S] S
                T.copy(h_fragment, h_shared)
                # [CONSUMER_V] Precompute g, g_last/g
                for j_s in T.Parallel(block_S):
                    g_exp_shared[j_s] = T.exp2(g_shared[j_s] * 1.442695)
                for j_s in T.Parallel(block_S):
                    g_rev_exp_shared[j_s] = T.if_then_else(
                        seq_start_idx + i_s * block_S + j_s < seq_end_idx,
                        T.exp2(
                            (
                                g_shared[block_S - 1]
                                - g_shared[j_s]
                            )
                            * 1.442695
                        ),
                        0.0,
                    )
                T.ptx_wait_group(0)
                T.sync_threads()

                # [CONSUMER_O] P = Q K^T
                T.gemm(
                    q_shared[:, :],
                    k_shared[:, :],
                    p_fragment,
                    transpose_B=True,
                    clear_accum=True,
                )
                # [CONSUMER_O] G = Lower(diag(g) @ I @ diag(1/g))
                for j_s, j_t in T.Parallel(block_S, block_S):
                    g_fragment[j_s, j_t] = (
                        g_shared[j_s] - g_shared[j_t]
                    )
                for j_s, j_t in T.Parallel(block_S, block_S):
                    if j_s >= j_t:
                        g_fragment[j_s, j_t] = T.exp2(
                            g_fragment[j_s, j_t] * 1.442695
                        )
                    else:
                        g_fragment[j_s, j_t] = 0
                # [CONSUMER_O] Ag = G * Ar * b
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] = a_shared[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= g_fragment[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= b_shared[j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_shared[j_s, j_t] = a_fragment[j_s, j_t]

                T.sync_threads()

                # [CONSUMER_S] S = g_last * S
                g_last_local[0] = g_exp_shared[block_S - 1]
                if state_v_first:
                    for j_v, j_k in T.Parallel(block_DV, DK):
                        h_fragment[j_v, j_k] *= g_last_local[0]
                else:
                    for j_k, j_v in T.Parallel(DK, block_DV):
                        h_fragment[j_k, j_v] *= g_last_local[0]
                # [CONSUMER_V] U = K @ S
                if state_v_first:
                    T.gemm(
                        k_shared[:, :],
                        h_shared,
                        u_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                else:
                    T.gemm(
                        k_shared[:, :],
                        h_shared,
                        u_fragment,
                        clear_accum=True,
                    )
                # [CONSUMER_V] W = V - g * U
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    u_fragment[j_s, j_v] *= -g_exp_shared[j_s]
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    u_fragment[j_s, j_v] += v_shared[j_s, j_v]
                # [CONSUMER_V] S2[V] W
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    v_shared[j_s, j_v] = u_fragment[j_s, j_v]
                # [CONSUMER_O] O = Q @ S
                if state_v_first:
                    T.gemm(
                        q_shared[:, :],
                        h_shared,
                        o_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                else:
                    T.gemm(
                        q_shared[:, :],
                        h_shared,
                        o_fragment,
                        clear_accum=True,
                    )
                # [CONSUMER_O] Pg = s * G * P
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_fragment[j_s, j_t] *= scale * g_fragment[j_s, j_t]
                # [CONSUMER_O] S1[1] Pg
                T.copy(p_fragment, p_shared)
                # [CONSUMER_O] O = s * g * O
                for j_s, j_k in T.Parallel(block_S, block_DV):
                    o_fragment[j_s, j_k] *= scale * g_exp_shared[j_s]

                T.sync_threads()

                # [CONSUMER_V] Vd = Ag @ W
                T.gemm(
                    a_shared[:, :],
                    v_shared[:, :],
                    v_fragment,
                    clear_accum=True,
                )
                # [CONSUMER_V] S2[2] Vd
                T.copy(v_fragment, vd_shared)
                # [CONSUMER_V] V' = g_last/g Vd
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    v_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]
                # [CONSUMER_V] S2[1] V'
                T.copy(v_fragment, vn_shared)

                T.sync_threads()

                # [CONSUMER_O] O += Pg @ Vd
                T.gemm(p_shared, vd_shared, o_fragment, clear_accum=False)

                T.sync_threads()

                # [CONSUMER_S] S += K^T @ V'
                if state_v_first:
                    T.gemm(
                        vn_shared,
                        k_shared[:, :],
                        h_fragment,
                        transpose_A=True,
                        clear_accum=False,
                    )
                else:
                    T.gemm(
                        k_shared[:, :],
                        vn_shared,
                        h_fragment,
                        transpose_A=True,
                        clear_accum=False,
                    )
                # [CONSUMER_O] S2[S] O
                T.copy(o_fragment, o_shared)

                T.sync_threads()

                # [PRODUCER] Store O
                if i_s == num_iters - 1:
                    seq_split_idx = seq_start_idx + (num_iters - 1) * block_S
                    if store_o:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if seq_split_idx + j_s < seq_end_idx:
                                o[batch_idx, seq_split_idx + j_s, bh, DV_start + j_v] = \
                                    o_shared[j_s, j_v]
                else:
                    if store_o:
                        T.copy(
                            o_shared,
                            o[batch_idx, left:right, bh, DV_start:DV_end],
                        )
                # [PRODUCER] Store S
                if store_h:
                    if state_v_first:
                        T.copy(
                            h_shared,
                            h[
                                batch_idx,
                                chunk_start_idx + i_s,
                                bh,
                                DV_start:DV_end,
                                0:DK,
                            ],
                        )
                    else:
                        T.copy(
                            h_shared,
                            h[batch_idx, chunk_start_idx + i_s, bh, 0:DK, DV_start:DV_end],
                        )

                T.sync_threads()

            # Store final S
            if need_store_final_state:
                if state_v_first:
                    T.copy(
                        h_fragment,
                        ht[raw_batch_idx, bh, DV_start:DV_end, 0:DK],
                    )
                else:
                    T.copy(
                        h_fragment,
                        ht[raw_batch_idx, bh, 0:DK, DV_start:DV_end],
                    )

            # Clear the full padding tail, not just the last chunk's remaining rows.
            if store_o:
                if bb == batch_size - 1:
                    for i_p in T.serial(T.ceildiv(num_tokens - seq_end_idx, block_S)):
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if seq_end_idx + i_p * block_S + j_s < num_tokens:
                                o[batch_idx, seq_end_idx + i_p * block_S + j_s, bh,
                                  DV_start + j_v] = 0

    if enable_aiu:
        return tilelang_fused_chunk_gdr_fwd_kernel.with_attr(
            "tilelang_pass_configs", {"tl.disable_aiu_lower": False}
        )
    return tilelang_fused_chunk_gdr_fwd_kernel


def fused_gdr_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    output_o: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    cp_seq_map: torch.LongTensor | None = None,
    raw_cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    state_v_first: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64
    output_final_state = output_final_state or False
    output_h = output_h or False
    output_o = output_o if output_o is not None else True

    if cu_seqlens is None:
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        seqlen_dtype = torch.int32
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    if cp_seq_map is None:
        cp_seq_map = torch.empty(
            (real_batch_size,), dtype=seqlen_dtype, device=k.device
        )
        is_cp = False
    else:
        is_cp = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    h = torch.empty(
        (batch_size, num_chunks, H, V, K)
        if state_v_first
        else (batch_size, num_chunks, H, K, V),
        dtype=k.dtype,
        device=k.device,
    )
    if raw_cu_seqlens is None:
        raw_cu_seqlens = torch.empty(
            (real_batch_size + 1,), dtype=seqlen_dtype, device=k.device
        )
        final_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    else:
        final_state = torch.empty(
            (raw_cu_seqlens.shape[0] - 1, H, V, K)
            if state_v_first
            else (raw_cu_seqlens.shape[0] - 1, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    o = torch.empty_like(v)

    grid_size = real_batch_size * H
    if grid_size >= TARGET_NUM_CTAS:
        block_DV = 128
    elif grid_size * 2 >= TARGET_NUM_CTAS:
        block_DV = 64
    else:
        block_DV = 32

    tilelang_fused_chunk_gdr_fwd_kernel = tilelang_fused_chunk_gdr_fwd(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        o_dtype=o.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        store_o=output_o,
        is_varlen=is_varlen,
        is_cp=is_cp,
        state_v_first=state_v_first,
        block_DV=block_DV,
        # Enable AIU by default on the native 890P backend; apply per-config gating.
        enable_aiu=should_enable_aiu(tilelang_fused_chunk_gdr_fwd, k.device),
    )
    tilelang_fused_chunk_gdr_fwd_kernel(
        q,
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        cp_seq_map,
        raw_cu_seqlens,
        o,
        h,
        final_state,
    )

    if not output_final_state:
        final_state = None
    if not output_h:
        h = None
    if not output_o:
        o = None

    return o, h, final_state
