# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets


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
    has_incomplete_tile,
    is_cp,
    state_v_first,
    block_DV=128,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    raw_batch_size = T.dynamic("raw_batch_size")
    block_S = chunk_size

    # Producer warp layout for the 512-thread CTA.  Threads 0..383 are
    # consumers; the remaining four warps run tcgen, data staging, and store.
    WARP_SIZE = 32
    CONSUMER_WARP_COUNT = 12
    TCGEN_PRODUCER_END = (CONSUMER_WARP_COUNT + 1) * WARP_SIZE
    QK_PRODUCER_BEGIN = TCGEN_PRODUCER_END
    QK_PRODUCER_END = QK_PRODUCER_BEGIN + WARP_SIZE
    VA_PRODUCER_BEGIN = QK_PRODUCER_END
    VA_PRODUCER_END = VA_PRODUCER_BEGIN + WARP_SIZE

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

            q_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((2, block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((2, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")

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

            if block_DV == 128:
                h_fragment_L = T.alloc_fragment(
                    (64, DK) if state_v_first else (DK, 64), dtype=accum_dtype
                )
                h_fragment_R = T.alloc_fragment(
                    (64, DK) if state_v_first else (DK, 64), dtype=accum_dtype
                )
            else:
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

            v_tmem = T.alloc_tmem((block_S, block_DV), dtype=accum_dtype)
            p_tmem = T.alloc_tmem((block_S, block_S), dtype=accum_dtype)
            o_tmem = T.alloc_tmem((block_S, block_DV), dtype=accum_dtype)
            if block_DV == 128:
                h_tmem_L = T.alloc_tmem(
                    (64, DK) if state_v_first else (DK, 64), dtype=accum_dtype
                )
                h_tmem_R = T.alloc_tmem(
                    (64, DK) if state_v_first else (DK, 64), dtype=accum_dtype
                )
            else:
                h_tmem = T.alloc_tmem(
                    (block_DV, DK) if state_v_first else (DK, block_DV),
                    dtype=accum_dtype,
                )

            tcbar_0 = T.alloc_barrier(arrive_count=1)
            tcbar_1 = T.alloc_barrier(arrive_count=1)
            tcbar_2 = T.alloc_barrier(arrive_count=1)
            tcbar_3 = T.alloc_barrier(arrive_count=1)
            tcbar_4 = T.alloc_barrier(arrive_count=1)
            if block_DV == 128:
                tcbar_5a = T.alloc_barrier(arrive_count=1)
                tcbar_5b = T.alloc_barrier(arrive_count=1)
            else:
                tcbar_5 = T.alloc_barrier(arrive_count=1)

            data_is_ready = T.alloc_barrier(arrive_count=[64] * 2)
            data_is_free = T.alloc_barrier(arrive_count=[384] * 2)

            bar_h_ready = T.alloc_barrier(arrive_count=128)
            bar_h_free = T.alloc_barrier(arrive_count=32)
            bar_g_ready = T.alloc_barrier(arrive_count=128)
            bar_g_free = T.alloc_barrier(arrive_count=128)
            bar_3 = T.alloc_barrier(arrive_count=256)
            bar_4 = T.alloc_barrier(arrive_count=256)
            bar_5 = T.alloc_barrier(arrive_count=256)
            bar_o_tmem_free = T.alloc_barrier(arrive_count=128)
            bar_o_ready = T.alloc_barrier(arrive_count=128)
            bar_o_free = T.alloc_barrier(arrive_count=32)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 72
            CONSUMER_S_NREG = 168
            CONSUMER_V_NREG = 128
            CONSUMER_O_NREG = 128

            if tx < 128:
                T.set_max_nreg(CONSUMER_S_NREG, 1)

                # Initialize S
                if block_DV == 128:
                    if use_initial_state:
                        if state_v_first:
                            T.copy(h0[bb, bh, :64, 0:DK], h_fragment_L)
                            T.copy(h0[bb, bh, 64:, 0:DK], h_fragment_R)
                        else:
                            T.copy(h0[bb, bh, 0:DK, :64], h_fragment_L)
                            T.copy(h0[bb, bh, 0:DK, 64:], h_fragment_R)
                    else:
                        T.clear(h_fragment_L)
                        T.clear(h_fragment_R)
                else:
                    if use_initial_state:
                        if state_v_first:
                            T.copy(h0[bb, bh, DV_start:DV_end, 0:DK], h_fragment)
                        else:
                            T.copy(h0[bb, bh, 0:DK, DV_start:DV_end], h_fragment)
                    else:
                        T.clear(h_fragment)

                # Pre-publish initial S into h_shared so U = K @ S and O = Q @ S
                # launch immediately without stalling on Consumer_S or the store
                # warp; steady state overlaps L-half publication with tcbar_5b.
                if num_iters > 0:
                    if block_DV == 128:
                        if state_v_first:
                            for j_v, j_k in T.Parallel(64, DK):
                                h_shared[j_v, j_k] = h_fragment_L[j_v, j_k]
                            for j_v, j_k in T.Parallel(64, DK):
                                h_shared[j_v + 64, j_k] = h_fragment_R[j_v, j_k]
                        else:
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_shared[j_k, j_v] = h_fragment_L[j_k, j_v]
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_shared[j_k, j_v + 64] = h_fragment_R[j_k, j_v]
                    else:
                        T.copy(h_fragment, h_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_h_ready)

                # Main Loop
                for i_s in T.serial(num_iters):
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    # Compute scalar g_last directly without waiting on Consumer_V.
                    g_last_local[0] = T.exp2(g_shared[i_s % 2, block_S - 1] * 1.442695)
                    if block_DV == 128:
                        if state_v_first:
                            for j_v, j_k in T.Parallel(64, DK):
                                h_fragment_L[j_v, j_k] *= g_last_local[0]
                            for j_v, j_k in T.Parallel(64, DK):
                                h_fragment_R[j_v, j_k] *= g_last_local[0]
                        else:
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_fragment_L[j_k, j_v] *= g_last_local[0]
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_fragment_R[j_k, j_v] *= g_last_local[0]
                        T.copy(h_fragment_L, h_tmem_L)
                        T.copy(h_fragment_R, h_tmem_R)
                    else:
                        if state_v_first:
                            for j_v, j_k in T.Parallel(block_DV, DK):
                                h_fragment[j_v, j_k] *= g_last_local[0]
                        else:
                            for j_k, j_v in T.Parallel(DK, block_DV):
                                h_fragment[j_k, j_v] *= g_last_local[0]
                        T.copy(h_fragment, h_tmem)
                    T.barrier_arrive(bar_5)

                    # [STAGE 0] 5: drain updated S from TMEM and pre-publish next h_shared
                    if block_DV == 128:
                        T.barrier_wait(tcbar_5a, i_s % 2)
                        T.tcgen05_after_thread_sync()
                        T.copy(h_tmem_L, h_fragment_L)
                        if i_s + 1 < num_iters:
                            if store_h:
                                T.barrier_wait(bar_h_free, i_s % 2)
                            if state_v_first:
                                for j_v, j_k in T.Parallel(64, DK):
                                    h_shared[j_v, j_k] = h_fragment_L[j_v, j_k]
                            else:
                                for j_k, j_v in T.Parallel(DK, 64):
                                    h_shared[j_k, j_v] = h_fragment_L[j_k, j_v]
                        T.barrier_wait(tcbar_5b, i_s % 2)
                        T.tcgen05_after_thread_sync()
                        T.barrier_arrive(data_is_free[i_s % 2])
                        T.copy(h_tmem_R, h_fragment_R)
                        if i_s + 1 < num_iters:
                            if state_v_first:
                                for j_v, j_k in T.Parallel(64, DK):
                                    h_shared[j_v + 64, j_k] = h_fragment_R[j_v, j_k]
                            else:
                                for j_k, j_v in T.Parallel(DK, 64):
                                    h_shared[j_k, j_v + 64] = h_fragment_R[j_k, j_v]
                            T.fence_proxy_async()
                            T.barrier_arrive(bar_h_ready)
                    else:
                        T.barrier_wait(tcbar_5, i_s % 2)
                        T.tcgen05_after_thread_sync()
                        T.barrier_arrive(data_is_free[i_s % 2])
                        T.copy(h_tmem, h_fragment)
                        if i_s + 1 < num_iters:
                            if store_h:
                                T.barrier_wait(bar_h_free, i_s % 2)
                            T.copy(h_fragment, h_shared)
                            T.fence_proxy_async()
                            T.barrier_arrive(bar_h_ready)

                # Store final S
                if need_store_final_state:
                    if block_DV == 128:
                        if state_v_first:
                            T.copy(h_fragment_L, ht[raw_batch_idx, bh, :64, 0:DK])
                            T.copy(h_fragment_R, ht[raw_batch_idx, bh, 64:, 0:DK])
                        else:
                            T.copy(h_fragment_L, ht[raw_batch_idx, bh, 0:DK, :64])
                            T.copy(h_fragment_R, ht[raw_batch_idx, bh, 0:DK, 64:])
                    else:
                        if state_v_first:
                            T.copy(h_fragment, ht[raw_batch_idx, bh, DV_start:DV_end, 0:DK])
                        else:
                            T.copy(h_fragment, ht[raw_batch_idx, bh, 0:DK, DV_start:DV_end])

            elif tx < 256:
                T.set_max_nreg(CONSUMER_V_NREG, 1)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE 0]
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    T.barrier_wait(bar_g_free, (i_s + 1) % 2)
                    # Precompute g, g_last/g
                    for j_s in T.Parallel(block_S):
                        g_exp_shared[j_s] = T.exp2(g_shared[i_s % 2, j_s] * 1.442695)
                    for j_s in T.Parallel(block_S):
                        g_rev_exp_shared[j_s] = T.if_then_else(
                            seq_start_idx + i_s * block_S + j_s < seq_end_idx,
                            T.exp2(
                                (
                                    g_shared[i_s % 2, block_S - 1]
                                    - g_shared[i_s % 2, j_s]
                                )
                                * 1.442695
                            ),
                            0.0,
                        )
                    T.barrier_arrive(bar_g_ready)

                    # [STAGE 0] 2
                    T.barrier_wait(tcbar_1, i_s % 2)
                    T.tcgen05_after_thread_sync()
                    T.copy(v_tmem, u_fragment)
                    T.sync_threads(101, 128)
                    # W = V - g * U
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        u_fragment[j_s, j_v] *= -g_exp_shared[j_s]
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        u_fragment[j_s, j_v] += v_shared[i_s % 2, j_s, j_v]
                    # S2[V] W
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_shared[i_s % 2, j_s, j_v] = u_fragment[j_s, j_v]
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_3)

                    # [STAGE 0] 3
                    T.barrier_wait(tcbar_3, i_s % 2)
                    T.tcgen05_after_thread_sync()
                    T.copy(v_tmem, v_fragment)
                    T.sync_threads(101, 128)
                    # S2[2] Vd
                    T.copy(v_fragment, vd_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_4)

                    # [STAGE 0] 4
                    # V' = g_last/g Vd
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        v_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]
                    # S2[1] V'
                    T.copy(v_fragment, vn_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_5)

                    T.barrier_arrive(data_is_free[i_s % 2])

            elif tx < 384:
                T.set_max_nreg(CONSUMER_O_NREG, 1)

                # Main Loop
                for i_s in T.serial(num_iters):
                    # [STAGE 0] 0, 1
                    T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                    # G = Lower(diag(g) @ I @ diag(1/g))
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        g_fragment[j_s, j_t] = (
                            g_shared[i_s % 2, j_s] - g_shared[i_s % 2, j_t]
                        )
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        if j_s >= j_t:
                            g_fragment[j_s, j_t] = T.exp2(
                                g_fragment[j_s, j_t] * 1.442695
                            )
                        else:
                            g_fragment[j_s, j_t] = 0
                    # Ag = G * Ar * b
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] = a_shared[i_s % 2, j_s, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= g_fragment[j_s, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= b_shared[i_s % 2, j_t]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_shared[i_s % 2, j_s, j_t] = a_fragment[j_s, j_t]
                    # Vd = Ag @ W only depends on a_shared (Ag) and v_shared (W),
                    # not on Pg or tcbar_2; release bar_3 immediately so tcbar_3
                    # overlaps with Pg and O = s*g*O.
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_3)

                    # [STAGE 0] 2
                    # Pg = s * G * P
                    T.barrier_wait(tcbar_0, i_s % 2)
                    T.tcgen05_after_thread_sync()
                    T.copy(p_tmem, p_fragment)
                    T.sync_threads(102, 128)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        p_fragment[j_s, j_t] *= scale * g_fragment[j_s, j_t]
                    # S1[1] Pg
                    T.copy(p_fragment, p_shared)
                    T.fence_proxy_async()

                    # [STAGE 0] 3
                    # O = s * g * O
                    T.barrier_wait(tcbar_2, i_s % 2)
                    T.tcgen05_after_thread_sync()
                    T.barrier_wait(bar_g_ready, i_s % 2)
                    T.copy(o_tmem, o_fragment)
                    T.sync_threads(102, 128)
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        o_fragment[j_s, j_v] *= scale * g_exp_shared[j_s]
                    T.sync_threads(102, 128)
                    T.barrier_arrive(bar_g_free)
                    T.copy(o_fragment, o_tmem)
                    T.barrier_arrive(bar_4)

                    # [STAGE 0] 4, 5: drain o_tmem immediately without waiting on bar_5
                    T.barrier_wait(tcbar_4, i_s % 2)
                    T.tcgen05_after_thread_sync()
                    T.copy(o_tmem, o_fragment)
                    T.sync_threads(102, 128)
                    T.barrier_arrive(bar_o_tmem_free)

                    T.barrier_wait(bar_o_free, (i_s + 1) % 2)
                    T.copy(o_fragment, o_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_o_ready)

                    T.barrier_arrive(data_is_free[i_s % 2])

            else:
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < TCGEN_PRODUCER_END:
                    for i_s in T.serial(num_iters):
                        # Issue P = Q @ K^T immediately on data_is_ready without
                        # waiting for h_shared, overlapping it with Consumer_S
                        # finishing R-half publication.
                        T.barrier_wait(data_is_ready[i_s % 2], (i_s // 2 + 0) % 2)
                        # P = Q K^T
                        T.tcgen05_gemm(
                            q_shared[i_s % 2, :, :],
                            k_shared[i_s % 2, :, :],
                            p_tmem,
                            transpose_B=True,
                            clear_accum=True,
                            mbar=tcbar_0,
                            use_2cta=False,
                        )
                        # Wait for pre-published h_shared, then issue U = K @ S
                        # first to wake Consumer_V early on the critical path.
                        T.barrier_wait(bar_h_ready, i_s % 2)
                        # U = K @ S
                        T.tcgen05_gemm(
                            k_shared[i_s % 2, :, :],
                            h_shared,
                            v_tmem,
                            transpose_B=state_v_first,
                            clear_accum=True,
                            mbar=tcbar_1,
                            use_2cta=False,
                        )
                        # O = Q @ S (only wait for Consumer_O to drain prior o_tmem)
                        T.barrier_wait(bar_o_tmem_free, (i_s + 1) % 2)
                        T.tcgen05_gemm(
                            q_shared[i_s % 2, :, :],
                            h_shared,
                            o_tmem,
                            transpose_B=state_v_first,
                            clear_accum=True,
                            mbar=tcbar_2,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_3, i_s % 2)
                        # Vd = Ag @ W
                        T.tcgen05_gemm(
                            a_shared[i_s % 2, :, :],
                            v_shared[i_s % 2, :, :],
                            v_tmem,
                            clear_accum=True,
                            mbar=tcbar_3,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_4, i_s % 2)
                        # O += Pg @ Vd
                        T.tcgen05_gemm(
                            p_shared,
                            vd_shared,
                            o_tmem,
                            clear_accum=False,
                            mbar=tcbar_4,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_5, i_s % 2)
                        # S += K^T @ V'
                        if block_DV == 128:
                            if state_v_first:
                                T.tcgen05_gemm(
                                    vn_shared[:, :64],
                                    k_shared[i_s % 2, :, :],
                                    h_tmem_L,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5a,
                                    use_2cta=False,
                                )
                                T.tcgen05_gemm(
                                    vn_shared[:, 64:],
                                    k_shared[i_s % 2, :, :],
                                    h_tmem_R,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5b,
                                    use_2cta=False,
                                )
                            else:
                                T.tcgen05_gemm(
                                    k_shared[i_s % 2, :, :],
                                    vn_shared[:, :64],
                                    h_tmem_L,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5a,
                                    use_2cta=False,
                                )
                                T.tcgen05_gemm(
                                    k_shared[i_s % 2, :, :],
                                    vn_shared[:, 64:],
                                    h_tmem_R,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5b,
                                    use_2cta=False,
                                )
                        else:
                            if state_v_first:
                                T.tcgen05_gemm(
                                    vn_shared,
                                    k_shared[i_s % 2, :, :],
                                    h_tmem,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5,
                                    use_2cta=False,
                                )
                            else:
                                T.tcgen05_gemm(
                                    k_shared[i_s % 2, :, :],
                                    vn_shared,
                                    h_tmem,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_5,
                                    use_2cta=False,
                                )

                elif tx < QK_PRODUCER_END:
                    for i_s in T.serial(num_unmasked_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load Q
                        T.tma_copy(
                            q[batch_idx, left:right, bhg, 0:DK],
                            q_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )
                        # Load K
                        T.tma_copy(
                            k[batch_idx, left:right, bhg, 0:DK],
                            k_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )
                        # Load V
                        T.tma_copy(
                            v[batch_idx, left:right, bh, DV_start:DV_end],
                            v_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )
                        # Load A
                        T.tma_copy(
                            a[batch_idx, left:right, bh, 0:block_S],
                            a_shared[i_s % 2, :, :],
                            barrier=data_is_ready[i_s % 2],
                        )

                        T.barrier_arrive(data_is_ready[i_s % 2])

                    # Specialize pure full-tile batches without the larger
                    # async-tail body. The caller derives this from the chunk
                    # count that it already synchronizes to the host.
                    if has_incomplete_tile and num_unmasked_iters < num_iters:
                        T.barrier_wait(data_is_free[num_unmasked_iters % 2], (num_unmasked_iters // 2 + 1) % 2)
                        left = seq_start_idx + num_unmasked_iters * block_S
                        right = left + block_S

                        # TMA remains the fast path for complete 64-row tiles.
                        # An incomplete packed-varlen tile must predicate each
                        # row so it does not read into the next sequence.  This
                        # warp stages Q/K with zero-fill cp.async; the following
                        # producer warp stages V/A in parallel.
                        tail_lane = tx - QK_PRODUCER_BEGIN
                        for i_copy in T.serial(block_S * DK // (WARP_SIZE * 8)):
                            copy_offset = (i_copy * WARP_SIZE + tail_lane) * 8
                            j_s = copy_offset // DK
                            j_k = copy_offset % DK
                            T.ptx_cp_async(
                                T.access_ptr(q_shared[num_unmasked_iters % 2, j_s, j_k], "w", 8),
                                T.access_ptr(q[batch_idx, left + j_s, bhg, j_k], "r", 8),
                                8,
                                left + j_s < seq_end_idx,
                            )
                        T.ptx_commit_group()

                        for i_copy in T.serial(block_S * DK // (WARP_SIZE * 8)):
                            copy_offset = (i_copy * WARP_SIZE + tail_lane) * 8
                            j_s = copy_offset // DK
                            j_k = copy_offset % DK
                            T.ptx_cp_async(
                                T.access_ptr(k_shared[num_unmasked_iters % 2, j_s, j_k], "w", 8),
                                T.access_ptr(k[batch_idx, left + j_s, bhg, j_k], "r", 8),
                                8,
                                left + j_s < seq_end_idx,
                            )
                        T.ptx_commit_group()
                        T.ptx_wait_group(0)
                        T.fence_proxy_async()

                        T.barrier_arrive(data_is_ready[num_unmasked_iters % 2])

                elif tx < VA_PRODUCER_END:
                    for i_s in T.serial(num_unmasked_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load beta
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                b_shared[i_s % 2, j_s] = b[batch_idx, left + j_s, bh]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    b_shared[i_s % 2, j_s] = b[batch_idx, left + j_s, bh]
                                else:
                                    b_shared[i_s % 2, j_s] = 0
                        # Load gamma
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                g_shared[i_s % 2, j_s] = g[batch_idx, left + j_s, bh]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % 2, j_s] = g[batch_idx, left + j_s, bh]
                                else:
                                    g_shared[i_s % 2, j_s] = g[batch_idx, seq_end_idx - 1, bh]

                        T.barrier_arrive(data_is_ready[i_s % 2])

                    if has_incomplete_tile and num_unmasked_iters < num_iters:
                        T.barrier_wait(data_is_free[num_unmasked_iters % 2], (num_unmasked_iters // 2 + 1) % 2)
                        left = seq_start_idx + num_unmasked_iters * block_S
                        tail_lane = tx - VA_PRODUCER_BEGIN

                        for i_copy in T.serial(block_S * block_DV // (WARP_SIZE * 8)):
                            copy_offset = (i_copy * WARP_SIZE + tail_lane) * 8
                            j_s = copy_offset // block_DV
                            j_v = copy_offset % block_DV
                            T.ptx_cp_async(
                                T.access_ptr(v_shared[num_unmasked_iters % 2, j_s, j_v], "w", 8),
                                T.access_ptr(v[batch_idx, left + j_s, bh, DV_start + j_v], "r", 8),
                                8,
                                left + j_s < seq_end_idx,
                            )
                        T.ptx_commit_group()

                        for i_copy in T.serial(block_S * block_S // (WARP_SIZE * 8)):
                            copy_offset = (i_copy * WARP_SIZE + tail_lane) * 8
                            j_s = copy_offset // block_S
                            j_t = copy_offset % block_S
                            T.ptx_cp_async(
                                T.access_ptr(a_shared[num_unmasked_iters % 2, j_s, j_t], "w", 8),
                                T.access_ptr(a[batch_idx, left + j_s, bh, j_t], "r", 8),
                                8,
                                left + j_s < seq_end_idx,
                            )
                        T.ptx_commit_group()

                        # Scalar loads execute while the V/A copies are in flight.
                        for j_s in T.Parallel(block_S):
                            if left + j_s < seq_end_idx:
                                b_shared[num_unmasked_iters % 2, j_s] = b[batch_idx, left + j_s, bh]
                            else:
                                b_shared[num_unmasked_iters % 2, j_s] = 0
                        # Preserve the original tail semantics by extending
                        # gamma with the last valid value.
                        for j_s in T.Parallel(block_S):
                            if left + j_s < seq_end_idx:
                                g_shared[num_unmasked_iters % 2, j_s] = g[batch_idx, left + j_s, bh]
                            else:
                                g_shared[num_unmasked_iters % 2, j_s] = g[batch_idx, seq_end_idx - 1, bh]

                        T.ptx_wait_group(0)
                        T.fence_proxy_async()
                        T.barrier_arrive(data_is_ready[num_unmasked_iters % 2])

                else:
                    for i_s in T.serial(num_unmasked_iters):
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Store S (h_shared arrives at the start of chunk i_s)
                        if store_h:
                            T.barrier_wait(bar_h_ready, i_s % 2)
                            if state_v_first:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_start_idx + i_s, bh, DV_start:DV_end, 0:DK],
                                )
                            else:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_start_idx + i_s, bh, 0:DK, DV_start:DV_end],
                                )
                            T.barrier_arrive(bar_h_free)

                        # Store O (o_shared arrives right after tcbar_4 of chunk i_s)
                        T.barrier_wait(bar_o_ready, i_s % 2)
                        if store_o:
                            T.copy(
                                o_shared,
                                o[batch_idx, left:right, bh, DV_start:DV_end],
                            )
                        T.barrier_arrive(bar_o_free)

                    if num_unmasked_iters < num_iters:
                        seq_split_idx = seq_start_idx + num_unmasked_iters * block_S
                        chunk_split_idx = chunk_start_idx + num_unmasked_iters

                        if store_h:
                            T.barrier_wait(bar_h_ready, num_unmasked_iters % 2)
                            if state_v_first:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_split_idx, bh, DV_start:DV_end, 0:DK],
                                )
                            else:
                                T.copy(
                                    h_shared,
                                    h[batch_idx, chunk_split_idx, bh, 0:DK, DV_start:DV_end],
                                )
                            T.barrier_arrive(bar_h_free)

                        T.barrier_wait(bar_o_ready, num_unmasked_iters % 2)
                        if store_o:
                            for j_s, j_v in T.Parallel(block_S, block_DV):
                                if seq_split_idx + j_s < seq_end_idx:
                                    o[batch_idx, seq_split_idx + j_s, bh, DV_start + j_v] = \
                                        o_shared[j_s, j_v]
                        T.barrier_arrive(bar_o_free)

                    # Clear the full padding tail, not just the last chunk's remaining rows.
                    # Bulk-store a zeroed smem tile via TMA; one instruction per chunk
                    # keeps the single store warp from becoming issue-bound. The
                    # remainder rows are stored from the same zeroed tile: a broadcast
                    # constant fp16 store vectorizes to 256-bit, which the sm100
                    # codegen cannot lower (pack_float16x4 expects __half).
                    if store_o and is_varlen and bb == batch_size - 1:
                        tail_rows = T.alloc_var("int32")
                        tail_rows = (num_tokens - seq_end_idx) % block_S
                        T.clear(o_shared)
                        T.fence_proxy_async()
                        for i_p in T.serial((num_tokens - seq_end_idx) // block_S):
                            T.tma_copy(
                                o_shared,
                                o[batch_idx, seq_end_idx + i_p * block_S : seq_end_idx + (i_p + 1) * block_S, bh, DV_start:DV_end],
                            )
                        T.tma_store_arrive()
                        T.tma_store_wait(0, False)
                        for j_s, j_v8 in T.Parallel(tail_rows, block_DV // 8):
                            for j_v in T.vectorized(8):
                                o[batch_idx, seq_end_idx + (num_tokens - seq_end_idx) // block_S * block_S + j_s, bh, DV_start + j_v8 * 8 + j_v] = \
                                    o_shared[j_s, j_v8 * 8 + j_v]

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
    state_v_first: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    chunk_size = a.shape[-1]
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
        has_incomplete_tile = num_tokens % chunk_size != 0
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        has_incomplete_tile = True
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
            dtype=torch.float32, device=k.device,
        )
    h = torch.empty(
        (batch_size, num_chunks, H, V, K)
        if state_v_first
        else (batch_size, num_chunks, H, K, V),
        dtype=k.dtype, device=k.device,
    )
    if raw_cu_seqlens is None:
        raw_cu_seqlens = torch.empty(
            (real_batch_size + 1,), dtype=seqlen_dtype, device=k.device
        )
        final_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32, device=k.device,
        )
    else:
        final_state = torch.empty(
            (raw_cu_seqlens.shape[0] - 1, H, V, K)
            if state_v_first
            else (raw_cu_seqlens.shape[0] - 1, H, K, V),
            dtype=torch.float32, device=k.device,
        )
    o = torch.empty_like(v)

    grid_size = real_batch_size * H
    if grid_size >= TARGET_NUM_CTAS:
        block_DV = 128
    else:
        block_DV = 64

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
        has_incomplete_tile=has_incomplete_tile,
        is_cp=is_cp,
        state_v_first=state_v_first,
        block_DV=block_DV,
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
