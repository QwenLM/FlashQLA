# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T
from tilelang.layout import make_ppu_swizzled_layout
from tilelang.ppu.intrinsics.macro.mma_macro_generator import PPUTensorCoreIntrinEmitter

from .utils import prepare_scan_layout, scan_kernels, scan_offsets, should_enable_aiu


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def tilelang_prepare_h(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    is_varlen,
    is_cp,
    state_v_first,
    enable_aiu=False,
    reordered=False,
):
    assert enable_aiu, "PPU prepare_h intrinsic path requires AIU copy (arch >= ppu0015)"
    assert qkva_dtype in (torch.float16, torch.bfloat16), "intrinsic path requires fp16/bf16"

    batch_size = T.dynamic("batch_size")
    num_offsets = (H + 1) * batch_size + 1 if reordered else batch_size + 1
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    if is_varlen:
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK)
            if state_v_first
            else (1, num_chunks, H, DK, DV)
        )
    else:
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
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
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )
    m_shape = (batch_size, H, DK, DK)

    dtype = "float16" if qkva_dtype == torch.float16 else "bfloat16"
    emitter_params = dict(
        a_dtype=dtype,
        b_dtype=dtype,
        accum_dtype="float32",
        block_row_warps=4,
        block_col_warps=4,
    )
    # X = A^T @ K -> (block_S, DK), reduction over block_S.
    emitter_x = PPUTensorCoreIntrinEmitter(
        a_transposed=True,
        b_transposed=False,
        warp_row_tiles=block_S // 4,
        warp_col_tiles=DK // 4,
        chunk=block_S,
        **emitter_params,
    )
    # U = K @ S -> (block_S, DV), reduction over DK.
    emitter_u = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=state_v_first,
        warp_row_tiles=block_S // 4,
        warp_col_tiles=DV // 4,
        chunk=DK,
        **emitter_params,
    )
    # S += X^T @ Y -> (DK, DV), reduction over block_S.
    emitter_s = PPUTensorCoreIntrinEmitter(
        a_transposed=True,
        b_transposed=False,
        warp_row_tiles=DK // 4,
        warp_col_tiles=DV // 4,
        chunk=block_S,
        **emitter_params,
    )
    # S += Y^T @ X -> (DV, DK), reduction over block_S.
    emitter_sv = PPUTensorCoreIntrinEmitter(
        a_transposed=True,
        b_transposed=False,
        warp_row_tiles=DV // 4,
        warp_col_tiles=DK // 4,
        chunk=block_S,
        **emitter_params,
    )
    emitter_state = emitter_sv if state_v_first else emitter_s
    # Z = K @ M -> (block_S, DK//2), reduction over DK.
    emitter_z = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=False,
        warp_row_tiles=block_S // 4,
        warp_col_tiles=(DK // 2) // 4,
        chunk=DK,
        **emitter_params,
    )
    # M += X^T @ Z -> (DK, DK//2), reduction over block_S.
    emitter_m = PPUTensorCoreIntrinEmitter(
        a_transposed=True,
        b_transposed=False,
        warp_row_tiles=DK // 4,
        warp_col_tiles=(DK // 2) // 4,
        chunk=block_S,
        **emitter_params,
    )

    @T.prim_func
    def tilelang_prepare_h_kernel(
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([num_offsets], dtype=seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, H], dtype=seqlen_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
        mt: T.Tensor(m_shape, dtype=ht_dtype),
    ):
        with T.Kernel(batch_size * H, threads=512) as (bbh,):
            if reordered:
                work = T.cast(chunk_offsets[batch_size + 1 + bbh], "int32")
                bb, bh = work // H, work % H
            else:
                bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            batch_token_base = T.alloc_var("int32")
            seq_end_row = T.alloc_var("int32")
            copy_left_row = T.alloc_var("int32")
            batch_token_base = batch_idx * num_tokens
            seq_end_row = batch_token_base + seq_end_idx
            # Prefix bounds make AIU pad at the sequence end, not the tensor end.
            k_view = T.Tensor((seq_end_row, Hg * DK), dtype, data=k.data)
            v_view = T.Tensor((seq_end_row, H * DV), dtype, data=v.data)
            a_view = T.Tensor((seq_end_row, H * block_S), dtype, data=a.data)
            g_view = T.Tensor((seq_end_row, H), g_dtype, data=g.data)
            b_view = T.Tensor((seq_end_row, H), b_dtype, data=b.data)

            num_iters = T.alloc_var("int32")
            num_iters = (
                num_warmup_chunks[bb, bh]
                if is_cp
                else T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            )

            calc_mt = T.alloc_var("bool")
            calc_mt = is_cp and num_iters >= T.ceildiv(
                seq_end_idx - seq_start_idx, block_S
            )
            if is_cp:
                if seq_end_idx - num_iters * block_S > seq_start_idx:
                    seq_start_idx = seq_end_idx - num_iters * block_S

            k_shared = T.alloc_shared((2 * block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((2 * block_S, DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((2 * block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared(
                (2 * block_S), dtype=accum_dtype, scope="shared"
            )
            b_shared = T.alloc_shared(
                (2 * block_S), dtype=accum_dtype, scope="shared"
            )
            h_shared = T.alloc_shared(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=qkva_dtype,
            )
            x_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            y_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            m_shared_L = T.alloc_shared((DK, DK // 2), dtype=qkva_dtype)
            m_shared_R = T.alloc_shared((DK, DK // 2), dtype=qkva_dtype)
            z_shared_L = T.alloc_shared((block_S, DK // 2), dtype=qkva_dtype)
            z_shared_R = T.alloc_shared((block_S, DK // 2), dtype=qkva_dtype)
            g_rev_exp_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )

            h_fragment = T.alloc_fragment(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=accum_dtype,
            )
            x_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            y_fragment = T.alloc_fragment((block_S, DV), dtype=accum_dtype)
            m_fragment_L = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
            m_fragment_R = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
            z_fragment_L = T.alloc_fragment((block_S, DK // 2), dtype=accum_dtype)
            z_fragment_R = T.alloc_fragment((block_S, DK // 2), dtype=accum_dtype)
            g_last_local_S = T.alloc_local((1), dtype=accum_dtype)
            g_last_local_X = T.alloc_local((1), dtype=accum_dtype)
            g_last_local_Y = T.alloc_local((1), dtype=accum_dtype)
            g_prod_X = T.alloc_fragment((1), dtype=accum_dtype)
            g_prod_Y = T.alloc_fragment((1), dtype=accum_dtype)

            x_lhs_regs = T.alloc_local(
                (emitter_x.warp_rows * emitter_x.local_size_a,), qkva_dtype
            )
            x_rhs_regs = T.alloc_local(
                (emitter_x.warp_cols * emitter_x.local_size_b,), qkva_dtype
            )
            u_lhs_regs = T.alloc_local(
                (emitter_u.warp_rows * emitter_u.local_size_a,), qkva_dtype
            )
            u_rhs_regs = T.alloc_local(
                (emitter_u.warp_cols * emitter_u.local_size_b,), qkva_dtype
            )
            s_lhs_regs = T.alloc_local(
                (emitter_state.warp_rows * emitter_state.local_size_a,), qkva_dtype
            )
            s_rhs_regs = T.alloc_local(
                (emitter_state.warp_cols * emitter_state.local_size_b,), qkva_dtype
            )
            z_lhs_regs = T.alloc_local(
                (emitter_z.warp_rows * emitter_z.local_size_a,), qkva_dtype
            )
            z_rhs_regs = T.alloc_local(
                (emitter_z.warp_cols * emitter_z.local_size_b,), qkva_dtype
            )
            m_lhs_regs = T.alloc_local(
                (emitter_m.warp_rows * emitter_m.local_size_a,), qkva_dtype
            )
            m_rhs_regs = T.alloc_local(
                (emitter_m.warp_cols * emitter_m.local_size_b,), qkva_dtype
            )

            T.annotate_layout({
                k_shared: make_ppu_swizzled_layout(k_shared, k_major=True),
                v_shared: make_ppu_swizzled_layout(v_shared, k_major=False),
                a_shared: make_ppu_swizzled_layout(a_shared, k_major=True),
                h_shared: make_ppu_swizzled_layout(h_shared, k_major=state_v_first),
                x_shared: make_ppu_swizzled_layout(x_shared, k_major=True),
                y_shared: make_ppu_swizzled_layout(y_shared, k_major=False),
                m_shared_L: make_ppu_swizzled_layout(m_shared_L, k_major=False),
                m_shared_R: make_ppu_swizzled_layout(m_shared_R, k_major=False),
                z_shared_L: make_ppu_swizzled_layout(z_shared_L, k_major=False),
                z_shared_R: make_ppu_swizzled_layout(z_shared_R, k_major=False),
                x_fragment: emitter_x.make_mma_store_layout(x_fragment),
                y_fragment: emitter_u.make_mma_store_layout(y_fragment),
                h_fragment: emitter_state.make_mma_store_layout(h_fragment),
                z_fragment_L: emitter_z.make_mma_store_layout(z_fragment_L),
                z_fragment_R: emitter_z.make_mma_store_layout(z_fragment_R),
                m_fragment_L: emitter_m.make_mma_store_layout(m_fragment_L),
                m_fragment_R: emitter_m.make_mma_store_layout(m_fragment_R),
            })

            T.use_swizzle(10)

            # Initialize S
            if use_initial_state:
                if state_v_first:
                    T.copy(h0[bb, bh, 0:DV, 0:DK], h_fragment)
                else:
                    T.copy(h0[bb, bh, 0:DK, 0:DV], h_fragment)
            else:
                T.clear(h_fragment)

            # Initialize mt
            if calc_mt:
                for j_k, j_v in T.Parallel(DK, DK // 2):
                    if j_k == j_v + DK // 2:
                        m_fragment_R[j_k, j_v] = 1
                    else:
                        m_fragment_R[j_k, j_v] = 0
                g_prod_X[0] = 0
                for j_k, j_v in T.Parallel(DK, DK // 2):
                    if j_k == j_v:
                        m_fragment_L[j_k, j_v] = 1
                    else:
                        m_fragment_L[j_k, j_v] = 0
                g_prod_Y[0] = 0

            if num_iters > 0:
                left0 = seq_start_idx
                copy_left_row = batch_token_base + left0
                T.copy(
                    k_view[
                        copy_left_row : copy_left_row + block_S,
                        bhg * DK : (bhg + 1) * DK,
                    ],
                    k_shared[0:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    v_view[
                        copy_left_row : copy_left_row + block_S,
                        bh * DV : (bh + 1) * DV,
                    ],
                    v_shared[0:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    a_view[
                        copy_left_row : copy_left_row + block_S,
                        bh * block_S : (bh + 1) * block_S,
                    ],
                    a_shared[0:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    g_view[
                        copy_left_row : copy_left_row + block_S,
                        bh : bh + 1,
                    ],
                    g_shared[0:block_S],
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    b_view[
                        copy_left_row : copy_left_row + block_S,
                        bh : bh + 1,
                    ],
                    b_shared[0:block_S],
                    annotations={"no_implicit_async_commit_wait": 1},
                )

                T.ptx_commit_group()

            # Main Loop
            for i_s in T.serial(num_iters):
                left = seq_start_idx + i_s * block_S
                par = i_s % 2
                nxt = 1 - par
                roff = par * block_S
                noff = nxt * block_S

                # [CONSUMER_S] S4[S] S
                T.copy(h_fragment, h_shared)

                T.ptx_wait_group(0)

                # [CONSUMER_Y] Precompute g_last/g. g_shared is async now, so
                # this must follow the wait; the thread that restores an invalid
                # tail row is the same thread that consumes it here.
                g_last_local_Y[0] = g[batch_idx, T.min(left + block_S - 1, seq_end_idx - 1), bh]
                for j_s in T.Parallel(block_S):
                    if left + j_s >= seq_end_idx:
                        g_shared[roff + j_s] = g[batch_idx, seq_end_idx - 1, bh]
                    g_rev_exp_shared[j_s] = T.exp2(
                        (g_last_local_Y[0] - g_shared[roff + j_s])
                        * 1.442695
                    )
                g_last_local_Y[0] = T.exp2(g_last_local_Y[0] * 1.442695)

                T.sync_threads()
                if i_s + 1 < num_iters:
                    left_n = seq_start_idx + (i_s + 1) * block_S
                    copy_left_row = batch_token_base + left_n
                    T.copy(
                        k_view[
                            copy_left_row : copy_left_row + block_S,
                            bhg * DK : (bhg + 1) * DK,
                        ],
                        k_shared[noff:noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        v_view[
                            copy_left_row : copy_left_row + block_S,
                            bh * DV : (bh + 1) * DV,
                        ],
                        v_shared[noff:noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        a_view[
                            copy_left_row : copy_left_row + block_S,
                            bh * block_S : (bh + 1) * block_S,
                        ],
                        a_shared[noff:noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        g_view[
                            copy_left_row : copy_left_row + block_S,
                            bh : bh + 1,
                        ],
                        g_shared[noff:noff + block_S],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        b_view[
                            copy_left_row : copy_left_row + block_S,
                            bh : bh + 1,
                        ],
                        b_shared[noff:noff + block_S],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )

                    T.ptx_commit_group()

                # [CONSUMER_X] X = A^T @ K
                T.clear(x_fragment)
                for ki in T.serial(block_S // 16):
                    emitter_x.ldmatrix_a(x_lhs_regs, a_shared[roff : roff + block_S, :], ki)
                    emitter_x.ldmatrix_b(x_rhs_regs, k_shared[roff : roff + block_S, :], ki)
                    emitter_x.mma(x_lhs_regs, x_rhs_regs, x_fragment, ki)
                # [CONSUMER_X] X = - b * X
                for j_s, j_k in T.Parallel(block_S, DK):
                    x_fragment[j_s, j_k] *= -b_shared[roff + j_s]
                # [CONSUMER_X] S2[X] X
                T.copy(x_fragment, x_shared)

                # [CONSUMER_S] S = g_last * S
                g_last_local_S[0] = g_last_local_Y[0]
                if state_v_first:
                    for j_v, j_k in T.Parallel(DV, DK):
                        h_fragment[j_v, j_k] *= g_last_local_S[0]
                else:
                    for j_k, j_v in T.Parallel(DK, DV):
                        h_fragment[j_k, j_v] *= g_last_local_S[0]

                # [CONSUMER_Y] U = K @ S
                T.clear(y_fragment)
                for ki in T.serial(DK // 16):
                    emitter_u.ldmatrix_a(u_lhs_regs, k_shared[roff : roff + block_S, :], ki)
                    emitter_u.ldmatrix_b(u_rhs_regs, h_shared, ki)
                    emitter_u.mma(u_lhs_regs, u_rhs_regs, y_fragment, ki)
                # [CONSUMER_Y] Y = g_last * U - g_last/g * V
                for j_s, j_v in T.Parallel(block_S, DV):
                    y_fragment[j_s, j_v] *= g_last_local_Y[0]
                for j_s, j_v in T.Parallel(block_S, DV):
                    y_fragment[j_s, j_v] -= (
                        v_shared[roff + j_s, j_v] * g_rev_exp_shared[j_s]
                    )
                # [CONSUMER_Y] S2[Y] Y
                T.copy(y_fragment, y_shared)

                T.sync_threads()

                # [CONSUMER_S] S += X^T @ Y
                if state_v_first:
                    for ki in T.serial(block_S // 16):
                        emitter_sv.ldmatrix_a(s_lhs_regs, y_shared, ki)
                        emitter_sv.ldmatrix_b(s_rhs_regs, x_shared, ki)
                        emitter_sv.mma(s_lhs_regs, s_rhs_regs, h_fragment, ki)
                else:
                    for ki in T.serial(block_S // 16):
                        emitter_s.ldmatrix_a(s_lhs_regs, x_shared, ki)
                        emitter_s.ldmatrix_b(s_rhs_regs, y_shared, ki)
                        emitter_s.mma(s_lhs_regs, s_rhs_regs, h_fragment, ki)

                T.sync_threads()

                # [CONSUMER_X] mt computation
                if calc_mt:
                    g_prod_X[0] += g_shared[roff + block_S - 1]
                    # S4[M] M
                    T.copy(m_fragment_R, m_shared_R)
                    T.sync_threads()

                    # Z = K @ M
                    T.clear(z_fragment_R)
                    for ki in T.serial(DK // 16):
                        emitter_z.ldmatrix_a(z_lhs_regs, k_shared[roff : roff + block_S, :], ki)
                        emitter_z.ldmatrix_b(z_rhs_regs, m_shared_R, ki)
                        emitter_z.mma(z_lhs_regs, z_rhs_regs, z_fragment_R, ki)
                    # S4[Z] Z
                    T.copy(z_fragment_R, z_shared_R)
                    T.sync_threads()

                    # M += X^T @ Z
                    for ki in T.serial(block_S // 16):
                        emitter_m.ldmatrix_a(m_lhs_regs, x_shared, ki)
                        emitter_m.ldmatrix_b(m_rhs_regs, z_shared_R, ki)
                        emitter_m.mma(m_lhs_regs, m_rhs_regs, m_fragment_R, ki)

                # [CONSUMER_Y] mt computation
                if calc_mt:
                    g_prod_Y[0] += g_shared[roff + block_S - 1]
                    # S4[M] M
                    T.copy(m_fragment_L, m_shared_L)
                    T.sync_threads()

                    # Z = K @ M
                    T.clear(z_fragment_L)
                    for ki in T.serial(DK // 16):
                        emitter_z.ldmatrix_a(z_lhs_regs, k_shared[roff : roff + block_S, :], ki)
                        emitter_z.ldmatrix_b(z_rhs_regs, m_shared_L, ki)
                        emitter_z.mma(z_lhs_regs, z_rhs_regs, z_fragment_L, ki)
                    # S4[Z] Z
                    T.copy(z_fragment_L, z_shared_L)
                    T.sync_threads()

                    # M += X^T @ Z
                    for ki in T.serial(block_S // 16):
                        emitter_m.ldmatrix_a(m_lhs_regs, x_shared, ki)
                        emitter_m.ldmatrix_b(m_rhs_regs, z_shared_L, ki)
                        emitter_m.mma(m_lhs_regs, m_rhs_regs, m_fragment_L, ki)

                # [PRODUCER] Store S
                if store_h:
                    if state_v_first:
                        T.copy(
                            h_shared,
                            h[
                                batch_idx,
                                chunk_start_idx + i_s,
                                bh,
                                0:DV,
                                0:DK,
                            ],
                        )
                    else:
                        T.copy(
                            h_shared,
                            h[
                                batch_idx,
                                chunk_start_idx + i_s,
                                bh,
                                0:DK,
                                0:DV,
                            ],
                        )

                T.sync_threads()

            # Store final S
            if store_final_state:
                if state_v_first:
                    T.copy(h_fragment, ht[bb, bh, 0:DV, 0:DK])
                else:
                    T.copy(h_fragment, ht[bb, bh, 0:DK, 0:DV])

            # Store mt
            if calc_mt:
                g_last_local_X[0] = T.exp2(g_prod_X[0] * 1.442695)
                for j_k, j_v in T.Parallel(DK, DK // 2):
                    m_fragment_R[j_k, j_v] *= g_last_local_X[0]
                T.copy(m_fragment_R, mt[bb, bh, 0:DK, DK // 2 :])
                g_last_local_Y[0] = T.exp2(g_prod_Y[0] * 1.442695)
                for j_k, j_v in T.Parallel(DK, DK // 2):
                    m_fragment_L[j_k, j_v] *= g_last_local_Y[0]
                T.copy(m_fragment_L, mt[bb, bh, 0:DK, : DK // 2])
            else:
                T.clear(m_fragment_R)
                T.copy(m_fragment_R, mt[bb, bh, 0:DK, DK // 2 :])
                T.clear(m_fragment_L)
                T.copy(m_fragment_L, mt[bb, bh, 0:DK, : DK // 2])

    return tilelang_prepare_h_kernel.with_attr(
        "tilelang_pass_configs", {"tl.disable_aiu_lower": False}
    )


_scan_kernels = scan_kernels(tilelang_prepare_h)


def fused_gdr_h(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = True,
    chunk_size: int = 0,
    cu_seqlens: torch.LongTensor | None = None,
    num_warmup_chunks: torch.LongTensor | None = None,
    state_v_first: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    assert K == V == 128
    if chunk_size == 0:
        chunk_size = a.shape[-1]
    assert chunk_size == 64
    output_final_state = output_final_state or False
    output_h = output_h or False

    reordered = False
    if cu_seqlens is None:
        assert num_warmup_chunks is None
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
        is_cp = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks, counts = prepare_scan_layout(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        if output_h and num_warmup_chunks is None and 2 <= real_batch_size <= 32:
            chunk_offsets, reordered = scan_offsets(chunk_offsets, counts, H)
        num_chunks = num_chunks if output_h else 0
        is_varlen = True
        if num_warmup_chunks is None:
            num_warmup_chunks = torch.empty(
                (real_batch_size, H), dtype=cu_seqlens.dtype, device=k.device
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
    ht_dtype = torch.float32
    final_state = torch.empty(
        (real_batch_size, H, V, K)
        if state_v_first
        else (real_batch_size, H, K, V),
        dtype=ht_dtype,
        device=k.device,
    )
    final_correction = torch.empty(
        (real_batch_size, H, K, K), dtype=ht_dtype, device=k.device
    )

    kernels = _scan_kernels(
        H,
        Hg,
        K,
        V,
        chunk_size,
        qkva_dtype=k.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        is_varlen=is_varlen,
        can_reorder=is_varlen and output_h and not is_cp,
        is_cp=is_cp,
        state_v_first=state_v_first,
        enable_aiu=should_enable_aiu(tilelang_prepare_h),
    )
    kernels[reordered](
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        num_warmup_chunks,
        h,
        final_state,
        final_correction,
    )

    if not output_final_state:
        final_state = None
        final_correction = None
    if not output_h:
        h = None

    return h, final_state, final_correction
