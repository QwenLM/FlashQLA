# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details].
#
# M890P fused gated-delta-rule backward kernel.
#
# M890P fused gated-delta-rule backward kernel, exposing the same fused_gdr_bwd
# interface as hopper/blackwell. Key optimizations over a naive port:
#   - async_copy (cp.async) producers with an h_shared software pipeline: the
#     next chunk's h_shared cp.async is issued right after its last use
#     (CONSUMER_K step09) and overlaps steps 12/15 + the STORE phase.
#   - per-buffer operand prefetch: each q/k/v/a/do copy for the next chunk is
#     issued right after that buffer's last read, overlapping the bulk load with
#     the rest of the iteration.
#   - GEMM reordering (U = K @ S0 hoisted before dV') and shared-buffer reuse
#     to drop fragment save/restore round-trips.
#   - fused single-pass reductions (dg, db colsum) that reuse dead fragments.
#   - vectorized STG.128 stores for dq/dk via shared staging on the common path.

import os

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets

from .utils import should_enable_aiu

@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        # Tail handling masks every OOB access explicitly; merging shared
        # allocations aggressively and skipping safe-memory legalization
        # keep outputs bit-identical on M890P (hk32 8k_1seq).
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: True,
    },
)
def tilelang_fused_chunk_gdr_bwd(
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
    h_dtype,
    o_dtype,
    seqlen_dtype,
    is_varlen,
    use_dht,
    state_v_first,
    enable_aiu=False,
    store_dh0=True,
    use_v_new=False,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size
    # The unscaled solve gradient R can overflow FP16 before beta is applied.
    # FP16 reuses V' but differentiates the inverse with beta folded into Ag.
    use_solve_grad = use_v_new and qkva_dtype == torch.bfloat16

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
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )

    @T.prim_func
    def tilelang_fused_chunk_gdr_bwd_kernel(
        dout: T.Tensor(o_shape, dtype=o_dtype),
        dht: T.Tensor(ht_shape, dtype=accum_dtype),
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        v_new: T.Tensor(v_shape, dtype=qkva_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        dq: T.Tensor(v_shape, dtype=qkva_dtype),
        dk: T.Tensor(v_shape, dtype=qkva_dtype),
        dv: T.Tensor(v_shape, dtype=qkva_dtype),
        dg: T.Tensor(g_shape, dtype=g_dtype),
        db: T.Tensor(b_shape, dtype=b_dtype),
        dh0: T.Tensor(h0_shape, dtype=accum_dtype),
    ):
        with T.Kernel(batch_size * H, threads=512 if enable_aiu else 256) as (bbh,):  # TEST_SAVE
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

            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)

            # 2+2+2+2 + 1 + 4 = 13 units
            do_shared = T.alloc_shared((block_S, DV), dtype=o_dtype)
            q_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            h_shared = T.alloc_shared(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=h_dtype,
            )
            g_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )
            b_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            # dqkv_shared merged into v_shared (non-overlapping lifetimes)
            dg_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            db_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            # 1+1 + 2+2+2 + 4 = 12 units
            tmp_shared_1_1 = T.alloc_shared((block_S, block_S), dtype=qkva_dtype, scope="shared")
            tmp_shared_1_2 = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            tmp_shared_2_1 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_2_2 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_2_3 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_4_1 = T.alloc_shared(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=qkva_dtype,
            )

            # After the last read of V, overlap the V_new load with the triangular
            # solve. Keep dV in the released solve buffer in this specialization.
            delta_shared = v_shared if use_v_new else tmp_shared_2_1
            dv_out = tmp_shared_2_1 if use_v_new else v_shared

            dk_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dv_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dg_fragment_1 = T.alloc_fragment((block_S), dtype=accum_dtype)
            dg_last_local_1 = T.alloc_fragment((1), dtype=accum_dtype)

            mask_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            dp_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            da_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            hi_fragment = T.alloc_fragment((block_S, block_S), dtype="uint16")
            lo_fragment = T.alloc_fragment((block_S, block_S), dtype="uint16")
            uint32_fragment = T.alloc_fragment((block_S, block_S), dtype="uint32")
            u_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dq_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            db_fragment = T.alloc_fragment((block_S), dtype=accum_dtype)
            db_col_fragment = T.alloc_fragment((block_S), dtype=accum_dtype)
            dg_fragment_2 = T.alloc_fragment((block_S), dtype=accum_dtype)

            dh_fragment = T.alloc_fragment(
                (DV, DK) if state_v_first else (DK, DV),
                dtype=accum_dtype,
            )
            reduce_fragment = T.alloc_fragment(
                (DK, DV) if not state_v_first else (DV, DK), dtype=accum_dtype
            )
            dg_last_local_3 = T.alloc_fragment((1), dtype=accum_dtype)
            g_last_local_3 = T.alloc_local((1), dtype=accum_dtype)
            g_next = T.alloc_fragment((block_S), dtype=accum_dtype)
            b_next = T.alloc_fragment((block_S), dtype=accum_dtype)

            # 16 stages

            T.annotate_layout(
                {
                    do_shared: tilelang.layout.make_swizzled_layout(do_shared),
                    q_shared: tilelang.layout.make_swizzled_layout(q_shared),
                    k_shared: tilelang.layout.make_swizzled_layout(k_shared),
                    v_shared: tilelang.layout.make_swizzled_layout(v_shared),
                    a_shared: tilelang.layout.make_swizzled_layout(a_shared),
                    h_shared: tilelang.layout.make_swizzled_layout(h_shared),
                    tmp_shared_1_1: tilelang.layout.make_swizzled_layout(
                        tmp_shared_1_1
                    ),
                    tmp_shared_1_2: tilelang.layout.make_swizzled_layout(
                        tmp_shared_1_2
                    ),
                    tmp_shared_2_1: tilelang.layout.make_swizzled_layout(
                        tmp_shared_2_1
                    ),
                    tmp_shared_2_2: tilelang.layout.make_swizzled_layout(
                        tmp_shared_2_2
                    ),
                    tmp_shared_2_3: tilelang.layout.make_swizzled_layout(
                        tmp_shared_2_3
                    ),
                    tmp_shared_4_1: tilelang.layout.make_swizzled_layout(
                        tmp_shared_4_1
                    ),
                }
            )

            # Prefetch the last chunk of data
            #
            # async_copy optimization: h_shared uses cp.async; the remaining
            # q/k/v/a/do prefetches are overlapped with h's cp.async.
            # g_shared cannot use cp.async (OOB uses clamp, not zero-fill).
            # b_shared OOB is zero-fill, compatible with cp.async.
            if state_v_first:
                T.async_copy(
                    h[batch_idx, chunk_start_idx + num_iters - 1, bh, 0:DV, 0:DK],
                    h_shared,
                )
            else:
                T.async_copy(
                    h[batch_idx, chunk_start_idx + num_iters - 1, bh, 0:DK, 0:DV],
                    h_shared,
                )
            for j_s, j_k in T.Parallel(block_S, DK):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    q_shared[j_s, j_k] = q[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bhg,
                        j_k,
                    ]
                else:
                    q_shared[j_s, j_k] = 0
            for j_s, j_k in T.Parallel(block_S, DK):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    k_shared[j_s, j_k] = k[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bhg,
                        j_k,
                    ]
                else:
                    k_shared[j_s, j_k] = 0
            for j_s, j_v in T.Parallel(block_S, DV):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    v_shared[j_s, j_v] = v[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bh,
                        j_v,
                    ]
                else:
                    v_shared[j_s, j_v] = 0
            for j_s, j_t in T.Parallel(block_S, block_S):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    a_shared[j_s, j_t] = a[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bh,
                        j_t,
                    ]
                else:
                    a_shared[j_s, j_t] = 0
            for j_s, j_v in T.Parallel(block_S, DV):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    do_shared[j_s, j_v] = dout[
                        batch_idx,
                        seq_start_idx + (num_iters - 1) * block_S + j_s,
                        bh,
                        j_v,
                    ]
                else:
                    do_shared[j_s, j_v] = 0
            for j_s in T.Parallel(block_S):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    g_shared[j_s] = g[
                        batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh
                    ]
                else:
                    g_shared[j_s] = g[batch_idx, seq_end_idx - 1, bh]
            for j_s in T.Parallel(block_S):
                if seq_start_idx + (num_iters - 1) * block_S + j_s < seq_end_idx:
                    b_shared[j_s] = b[
                        batch_idx, seq_start_idx + (num_iters - 1) * block_S + j_s, bh
                    ]
                else:
                    b_shared[j_s] = 0

            # Wait for h_shared cp.async to complete
            T.ptx_wait_group(0)

            if use_dht:
                if state_v_first:
                    T.copy(dht[bb, bh, 0:DV, 0:DK], dh_fragment)
                else:
                    T.copy(dht[bb, bh, 0:DK, 0:DV], dh_fragment)
            else:
                T.clear(dh_fragment)
            T.copy(dh_fragment, tmp_shared_4_1)
            # No zero-init needed for tmp_shared_2_3 (dVg) and tmp_shared_2_1 (dV'):
            # each iteration always writes before read (dOg is written first;
            # dV' is written first), so the initial value is never used.

            for i_s in T.serial(num_iters):
                chunk_idx = num_iters - i_s - 1
                left = seq_start_idx + chunk_idx * block_S
                right = left + block_S

                if i_s > 0:
                    # All q/k/v/a/do/h copies for this chunk were issued
                    # during the previous iteration, right after each buffer's
                    # last read.
                    for j_s in T.Parallel(block_S):
                        g_shared[j_s] = g_next[j_s]
                        b_shared[j_s] = b_next[j_s]

                    T.ptx_wait_group(0)

                # Zero-init dg accumulator; also acts as an implicit
                # __syncthreads so all shared loads above are visible.
                T.clear(dg_shared)

                for j_s in T.Parallel(block_S):
                    g_exp_shared[j_s] = T.exp2(g_shared[j_s] * 1.442695)
                    g_rev_exp_shared[j_s] = T.exp2(
                        (g_shared[block_S - 1] - g_shared[j_s]) * 1.442695
                    )

                # Save pre-update dstate to tmp_shared_4_1 before the dS0 *=
                # g_last update below, so the dV' and dK GEMMs read the correct
                # pre-update dstate.
                T.copy(dh_fragment, tmp_shared_4_1)

                # 01, 02, 03
                g_last_local_3[0] = g_exp_shared[block_S - 1]
                # dS0 = g_last * dSt
                if state_v_first:
                    for j_v, j_k in T.Parallel(DV, DK):
                        dh_fragment[j_v, j_k] *= g_last_local_3[0]
                else:
                    for j_k, j_v in T.Parallel(DK, DV):
                        dh_fragment[j_k, j_v] *= g_last_local_3[0]

                # 04, 05, 06, 07
                # dg_last += sum(dS0 * S0)
                # Use T.copy to give reduce_fragment a GEMM-adaptive layout
                # so T.reduce_sum generates correct cross-warp AllReduce.
                T.copy(dh_fragment, reduce_fragment)
                if state_v_first:
                    for j_v, j_k in T.Parallel(DV, DK):
                        reduce_fragment[j_v, j_k] *= h_shared[j_v, j_k]
                else:
                    for j_k, j_v in T.Parallel(DK, DV):
                        reduce_fragment[j_k, j_v] *= h_shared[j_k, j_v]

                # 10
                T.reduce_sum(
                    T.reshape(reduce_fragment, (DK * DV,)),
                    dg_last_local_3,
                    dim=0,
                    clear=True,
                )
                dg_shared[block_S - 1] += dg_last_local_3[0]

                # 13
                # dOg = s * g * dO
                for j_s, j_v in T.Parallel(block_S, DV):
                    tmp_shared_2_3[j_s, j_v] = (
                        scale * do_shared[j_s, j_v] * g_exp_shared[j_s]
                    )

                # 14
                # dS0 += Q^T @ dOg
                if state_v_first:
                    T.gemm(
                        tmp_shared_2_3,
                        q_shared,
                        dh_fragment,
                        transpose_A=True,
                        clear_accum=False,
                    )
                else:
                    T.gemm(
                        q_shared,
                        tmp_shared_2_3,
                        dh_fragment,
                        transpose_A=True,
                        clear_accum=False,
                    )

                # 15
                # Prefetch next-chunk g/b to registers; committed to shared
                # at the next loop top. Issued every iteration (incl. the
                # first) so the loop top has no global-load stall.
                if chunk_idx > 0:
                    for j_s in T.Parallel(block_S):
                        g_next[j_s] = g[batch_idx, left - block_S + j_s, bh]
                        b_next[j_s] = b[batch_idx, left - block_S + j_s, bh]
                # (tmp_shared_4_1 holds the pre-update dstate saved above.
                #  dh_fragment now holds post-update dS0 for the next iteration.)

                # P = Q @ K^T
                T.gemm(
                    q_shared,
                    k_shared,
                    p_fragment,
                    transpose_B=True,
                    clear_accum=True,
                )

                # 01
                # G = Lower(diag(g) @ I @ diag(1/g)), Pg = s * P * G
                # Merged 4 T.Parallel into 1 to eliminate 3 implicit syncs.
                # mask_fragment is still needed later (steps 02, 07, 11, 14).
                for j_s, j_t in T.Parallel(block_S, block_S):
                        g_mask = T.exp2((g_shared[j_s] - g_shared[j_t]) * 1.442695)
                        if j_s >= j_t:
                            mask_fragment[j_s, j_t] = g_mask
                            p_fragment[j_s, j_t] = p_fragment[j_s, j_t] * g_mask * scale
                        else:
                            mask_fragment[j_s, j_t] = 0
                            p_fragment[j_s, j_t] = 0
                # S1[1] Pg
                T.copy(p_fragment, tmp_shared_1_1)
                # 03 (MOVED BEFORE dV'): U = K @ S0
                if state_v_first:
                    T.gemm(
                        k_shared,
                        h_shared,
                        u_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                else:
                    T.gemm(k_shared, h_shared, u_fragment, clear_accum=True)

                # 04
                # S2[3] U — saved to tmp_shared_2_2 (free until L723)
                T.copy(u_fragment, tmp_shared_2_2)
                # W = V - g * U  — merged 2 T.Parallel into 1
                for j_s, j_v in T.Parallel(block_S, DV):
                    u_fragment[j_s, j_v] = (
                        v_shared[j_s, j_v]
                        - u_fragment[j_s, j_v] * g_exp_shared[j_s]
                    )
                if not use_solve_grad:
                    T.copy(u_fragment, tmp_shared_2_3)
                if use_v_new:
                    T.sync_threads()
                    if right <= seq_end_idx:
                        T.async_copy(v_new[batch_idx, left:right, bh, 0:DV], v_shared)
                    else:
                        for j_s, j_v in T.Parallel(block_S, DV):
                            if left + j_s < seq_end_idx:
                                v_shared[j_s, j_v] = v_new[batch_idx, left + j_s, bh, j_v]
                            else:
                                v_shared[j_s, j_v] = 0
                # dV' computation. Must be computed before the Ag^T @ dV'
                # GEMM below so it reads the current chunk's dV'.
                # 01: dV' = K @ dSt
                if state_v_first:
                    T.gemm(
                        k_shared,
                        tmp_shared_4_1,
                        dv_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                else:
                    T.gemm(
                        k_shared, tmp_shared_4_1, dv_fragment, clear_accum=True
                    )
                # dV' = g_last/g * dV'
                for j_s, j_v in T.Parallel(block_S, DV):
                    dv_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]
                # 02: dV' += Pg^T @ dO  (use tmp_shared_1_1 directly)
                T.gemm(
                    tmp_shared_1_1,
                    do_shared,
                    dv_fragment,
                    transpose_A=True,
                    clear_accum=False,
                )
                # The cached BF16 path differentiates (I + diag(beta) L) V' = diag(beta) W,
                # with W = V - exp(g) K S0 and L = tril(G * (K K^T), -1).
                T.copy(dv_fragment, tmp_shared_2_1)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    if use_solve_grad:
                        tmp_shared_1_2[j_s, j_t] = a_shared[j_s, j_t] * mask_fragment[j_s, j_t]
                    else:
                        tmp_shared_1_2[j_s, j_t] = (
                            a_shared[j_s, j_t] * b_shared[j_t] * mask_fragment[j_s, j_t]
                        )
                # R = (Ar * G)^T @ dV' for the solve, or dV = Ag^T @ dV' otherwise.
                T.gemm(
                    tmp_shared_1_2,
                    tmp_shared_2_1,
                    dv_fragment,
                    transpose_A=True,
                    clear_accum=True,
                )
                if use_solve_grad:
                    T.copy(dv_fragment, tmp_shared_2_1)
                    # d(beta) = rowsum(R * (W - L V')). Avoid division by beta
                    # so the direct contribution is also correct at beta = 0.
                    for j_s, j_v in T.Parallel(block_S, DV):
                        u_fragment[j_s, j_v] *= dv_fragment[j_s, j_v]
                    T.reduce_sum(u_fragment, db_col_fragment, dim=1, clear=True)
                    for j_s, j_v in T.Parallel(block_S, DV):
                        dv_fragment[j_s, j_v] *= b_shared[j_s]
                else:
                    if not use_v_new:
                        T.copy(dv_fragment, v_shared)
                    # dAg = dV' @ W^T
                    T.gemm(
                        tmp_shared_2_1,
                        tmp_shared_2_3,
                        da_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                if use_v_new:
                    T.ptx_wait_group(0)
                    T.sync_threads()
                    if use_solve_grad:
                        T.gemm(tmp_shared_2_1, v_shared, da_fragment, transpose_B=True, clear_accum=True)
                    T.copy(dv_fragment, tmp_shared_2_1)
                else:
                    # V' = Ag @ W
                    T.gemm(
                        tmp_shared_1_2, tmp_shared_2_3, u_fragment, clear_accum=True
                    )
                    # S2[1] V'
                    T.copy(u_fragment, tmp_shared_2_1)
                # 06
                # dPg = dO @ V'^T
                T.gemm(
                    do_shared,
                    delta_shared,
                    dp_fragment,
                    transpose_B=True,
                    clear_accum=True,
                )

                for j_s, j_t in T.Parallel(block_S, block_S):
                    if use_solve_grad:
                        # The diagonal of the triangular system is constant.
                        if j_s > j_t:
                            da_fragment[j_s, j_t] *= -mask_fragment[j_s, j_t]
                        else:
                            da_fragment[j_s, j_t] = 0
                    else:
                        da_fragment[j_s, j_t] *= mask_fragment[j_s, j_t]
                    p_fragment[j_s, j_t] *= dp_fragment[j_s, j_t]
                # p is carried un-antisymmetrized into step 12, where the joint
                # fp32 transpose covers both dg terms with one rowsum.
                # dP = s * G * dPg  — merged 2 T.Parallel into 1
                for j_s, j_t in T.Parallel(block_S, block_S):
                    dp_fragment[j_s, j_t] *= mask_fragment[j_s, j_t] * scale
                # S1[1] dP
                T.copy(dp_fragment, tmp_shared_1_1)
                # dp_fragment is dead now: it carries the deferred rowsum
                for j_s, j_t in T.Parallel(block_S, block_S):
                    dp_fragment[j_s, j_t] = p_fragment[j_s, j_t]

                # 08
                # dQ = dO @ S0^T
                if state_v_first:
                    T.gemm(
                        do_shared,
                        h_shared,
                        dq_fragment,
                        clear_accum=True,
                    )
                else:
                    T.gemm(
                        do_shared,
                        h_shared,
                        dq_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )

                if chunk_idx > 0:
                    if enable_aiu:
                        T.copy(dout[batch_idx, left - block_S:left, bh, 0:DV], do_shared)
                    else:
                        T.async_copy(dout[batch_idx, left - block_S:left, bh, 0:DV], do_shared)

                # 09
                # dQ = s * g * dQ  — merged 2 T.Parallel into 1
                for j_s, j_k in T.Parallel(block_S, DK):
                    dq_fragment[j_s, j_k] *= g_exp_shared[j_s] * scale
                # S2[1] Q
                # NOTE: uses dv_fragment (free after dV store at B1 step 04)
                T.copy(q_shared, dv_fragment)
                # dg += sum(Q * dQ)
                for j_s, j_k in T.Parallel(block_S, DK):
                    dv_fragment[j_s, j_k] *= dq_fragment[j_s, j_k]
                # first contributor to dg_fragment_2 now (p rowsum deferred): init
                T.reduce_sum(dv_fragment, dg_fragment_2, dim=1, clear=True)

                # 10
                # dQ += dP @ K — use k_shared directly (same swizzled layout
                # as tmp_shared_2_2), eliminating shared->frag->shared round-trip.
                T.gemm(
                    tmp_shared_1_1, k_shared, dq_fragment, clear_accum=False
                )
                # dq is stored directly from dq_fragment to global memory.

                if use_solve_grad:
                    # a_shared last read done.
                    if chunk_idx > 0:
                        if enable_aiu:
                            T.copy(a[batch_idx, left - block_S:left, bh, 0:block_S], a_shared)
                        else:
                            T.async_copy(a[batch_idx, left - block_S:left, bh, 0:block_S], a_shared)
                    # At = K @ K^T — use k_shared directly
                    T.gemm(
                        k_shared,
                        k_shared,
                        a_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )

                    # Reduce the solve term of dbeta before applying the row beta to d(KK^T).
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= da_fragment[j_s, j_t]
                    T.reduce_sum(a_fragment, db_fragment, dim=1, clear=True)
                    T.copy(db_fragment, db_shared)
                    for j_s in T.Parallel(block_S):
                        db_shared[j_s] += db_col_fragment[j_s]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= b_shared[j_s]
                        da_fragment[j_s, j_t] *= b_shared[j_s]
                else:
                    # 11, 12
                    # dAb * Ar
                    T.copy(a_shared, a_fragment)
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= da_fragment[j_s, j_t]
                    # db = sum((dAb * Ar)^T) = colsum(dAb*Ar). a_fragment holds
                    # dAb*Ar right now, so reduce dim=0 directly here instead of
                    # staging to tmp_shared_2_3 and reading it back transposed
                    # later — removes one shared write, one transposed read and
                    # their syncs (the transpose-via-shared round-trip). The dim=0
                    # result has a different fragment layout than the dim=1 At
                    # contribution below, so it is kept in its own fragment and the
                    # two are combined in db_shared (shared unifies the layouts).
                    # dim=0 lowers to AllReduce<128,32> (reducing_threads < block 512);
                    # batch is safe only with the blockDim.x ping-pong reduce template.
                    T.reduce_sum(a_fragment, db_col_fragment, dim=0, clear=True)
                    # dAb * Ab [ = G * dAg * Ab ]
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_fragment[j_s, j_t] *= b_shared[j_t]
                    # dg += sum((dAb * Ab + dPg * P) - (dAb * Ab + dPg * P)^T), one rowsum.
                # Transposing fp32 through bf16 shared rounds the mantissa and can
                # wipe out the antisymmetric difference (gradient vanishing), so
                # bit-transpose the hi/lo uint16 halves of each fp32 instead.
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] += dp_fragment[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    x = T.reinterpret(a_fragment[j_s, j_t], dtype="uint32")
                    lo_fragment[j_s, j_t] = x & 0xFFFF
                    hi_fragment[j_s, j_t] = x >> 16
                for j_s, j_t in T.Parallel(block_S, block_S // 2):
                    for j_t_vec in T.vectorized(2):
                        tmp_shared_1_2[j_s, j_t * 2 + j_t_vec] = T.reinterpret(
                            hi_fragment[j_s, j_t * 2 + j_t_vec],
                            dtype=qkva_dtype,
                        )
                for j_s, j_t in T.Parallel(block_S, block_S // 2):
                    for j_t_vec in T.vectorized(2):
                        hi_fragment[j_s, j_t * 2 + j_t_vec] = T.reinterpret(
                            tmp_shared_1_2[j_t * 2 + j_t_vec, j_s],
                            dtype="uint16",
                        )
                for j_s, j_t in T.Parallel(block_S, block_S // 2):
                    for j_t_vec in T.vectorized(2):
                        tmp_shared_1_2[j_s, j_t * 2 + j_t_vec] = T.reinterpret(
                            lo_fragment[j_s, j_t * 2 + j_t_vec],
                            dtype=qkva_dtype,
                        )
                for j_s, j_t in T.Parallel(block_S, block_S // 2):
                    for j_t_vec in T.vectorized(2):
                        lo_fragment[j_s, j_t * 2 + j_t_vec] = T.reinterpret(
                            tmp_shared_1_2[j_t * 2 + j_t_vec, j_s],
                            dtype="uint16",
                        )
                for j_s, j_t in T.Parallel(block_S, block_S):
                    uint32_fragment[j_s, j_t] = (hi_fragment[j_s, j_t] << 16) + \
                        lo_fragment[j_s, j_t]
                    p_fragment[j_s, j_t] = T.reinterpret(
                        uint32_fragment[j_s, j_t],
                        dtype=accum_dtype,
                    )
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] -= p_fragment[j_s, j_t]
                T.reduce_sum(a_fragment, dg_fragment_2, dim=1, clear=False)
                # Sg[S] dg
                for j_s in T.Parallel(block_S):
                    dg_shared[j_s] += dg_fragment_2[j_s]
                if not use_solve_grad:
                    # dAr = dAb * b
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        da_fragment[j_s, j_t] *= b_shared[j_t]
                    # S1[2] dAr
                    T.copy(da_fragment, tmp_shared_1_2)

                    # 13
                    # dA = -Ar^T @ dAr @ Ar^T
                    T.gemm(
                        a_shared,
                        tmp_shared_1_2,
                        da_fragment,
                        transpose_A=True,
                        clear_accum=True,
                    )
                    T.copy(da_fragment, tmp_shared_1_2)
                    T.gemm(
                        tmp_shared_1_2,
                        a_shared,
                        da_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )
                    # a_shared last read done.
                    if chunk_idx > 0:
                        if enable_aiu:
                            T.copy(a[batch_idx, left - block_S:left, bh, 0:block_S], a_shared)
                        else:
                            T.async_copy(a[batch_idx, left - block_S:left, bh, 0:block_S], a_shared)
                    # At = K @ K^T — use k_shared directly
                    T.gemm(
                        k_shared,
                        k_shared,
                        a_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )

                    # 14  — merged 2 T.Parallel into 1
                    # Mask upper-tri of dA to 0, negate lower-tri,
                    # then multiply At (=a_fragment) elementwise.
                    for j_s, j_t in T.Parallel(block_S, block_S):
                            da_neg = -da_fragment[j_s, j_t]
                            a_neg = a_fragment[j_s, j_t] * da_neg
                            if j_s > j_t:
                                da_fragment[j_s, j_t] = da_neg
                                a_fragment[j_s, j_t] = a_neg
                            else:
                                da_fragment[j_s, j_t] = 0
                                a_fragment[j_s, j_t] = 0
                    T.reduce_sum(a_fragment, db_fragment, dim=1, clear=True)
                    # db = At-rowsum part (dim=1) + colsum(dAb*Ar) part (dim=0).
                    # The two live in differently-laid-out fragments; combine them
                    # through db_shared, which unifies the layout by logical index.
                    T.copy(db_fragment, db_shared)
                    for j_s in T.Parallel(block_S):
                        db_shared[j_s] += db_col_fragment[j_s]
                    # dAt = b * dA
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        da_fragment[j_s, j_t] *= b_shared[j_s]
                # dAs = dAt + dAt^T
                T.copy(da_fragment, tmp_shared_1_2)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    da_fragment[j_s, j_t] += tmp_shared_1_2[j_t, j_s]
                # S1[1] dAs
                T.copy(da_fragment, tmp_shared_1_2)

                # dV already computed earlier (dv_out holds dV;
                # delta_shared still holds V').

                # 05
                # dVg = -g * dV  (reload dV from dv_out; dv_fragment used for Q*dQ above)
                for j_s, j_v in T.Parallel(block_S, DV):
                    dv_fragment[j_s, j_v] = (
                        -dv_out[j_s, j_v] * g_exp_shared[j_s]
                    )
                # Save dVg to tmp_shared_2_3 to avoid layout conflict
                # between dv_fragment (64x128) and da_fragment (64x64).
                T.copy(dv_fragment, tmp_shared_2_3)
                # dg += sum(dVg * U) — single pass over DV=128.
                # dv_fragment still holds dVg (f32; also saved to tmp_shared_2_3
                # for the K^T@dVg GEMM), tmp_shared_2_2 holds U. Fold the two
                # 64x64 passes into one 64x128 reduce by reusing dv_fragment
                # (dead after this) as scratch — saves an elementwise loop, a
                # reduce and a sync, and reads dVg from register not shared.
                for j_s, j_v in T.Parallel(block_S, DV):
                    dv_fragment[j_s, j_v] *= tmp_shared_2_2[j_s, j_v]
                T.reduce_sum(dv_fragment, dg_fragment_1, dim=1, clear=True)
                for j_s in T.Parallel(block_S):
                    dg_shared[j_s] += dg_fragment_1[j_s]
                # dVg already in tmp_shared_2_3 (saved above) for dS0 += K^T @ dVg

                # dS0 += K^T @ dVg (uses current-chunk K and dVg; computed
                # here because dVg only becomes available after the dVg
                # reduction above).
                if state_v_first:
                    T.gemm(
                        tmp_shared_2_3,
                        k_shared,
                        dh_fragment,
                        transpose_A=True,
                        clear_accum=False,
                    )
                else:
                    T.gemm(
                        k_shared,
                        tmp_shared_2_3,
                        dh_fragment,
                        transpose_A=True,
                        clear_accum=False,
                    )

                # 06 (REMOVED: a_fragment two-pass reads k_shared directly)

                # 07
                # dK = V' @ dSt^T
                if state_v_first:
                    T.gemm(
                        delta_shared,
                        tmp_shared_4_1,
                        dk_fragment,
                        clear_accum=True,
                    )
                else:
                    T.gemm(
                        delta_shared,
                        tmp_shared_4_1,
                        dk_fragment,
                        transpose_B=True,
                        clear_accum=True,
                    )

                # 08
                # dK = g_last/g * dK (separated from dg computation)
                for j_s, j_k in T.Parallel(block_S, DK):
                    dk_fragment[j_s, j_k] *= g_rev_exp_shared[j_s]
                # dg -= sum(K * dK) — single pass over DK=128. dk_fragment holds
                # the scaled dK (f32; still needed for the later dK += GEMMs, so
                # read-only here); reuse the now-dead dv_fragment as scratch.
                # Reading dK from register removes the shared staging copy plus a
                # pass, reduce and sync vs the old 64x64 two-pass.
                for j_s, j_k in T.Parallel(block_S, DK):
                    dv_fragment[j_s, j_k] = k_shared[j_s, j_k] * -dk_fragment[j_s, j_k]
                T.reduce_sum(dv_fragment, dg_fragment_1, dim=1, clear=True)
                for j_s in T.Parallel(block_S):
                    dg_shared[j_s] += dg_fragment_1[j_s]
                # dg_last += sum(K * dK)
                T.reduce_sum(dg_fragment_1, dg_last_local_1, dim=0, clear=True)
                # Sg[S] dg
                dg_shared[block_S - 1] -= dg_last_local_1[0]
                # Save dq to tmp_shared_2_2 (free after step 08) to release
                # dq_fragment (32 regs) until STORE. f32→bf16→f32 round-trip
                # is acceptable for final dQ output.
                T.copy(dq_fragment, tmp_shared_2_2)

                # 09
                # dK += dVg @ S0^T
                if state_v_first:
                    T.gemm(
                        tmp_shared_2_3,
                        h_shared,
                        dk_fragment,
                        clear_accum=False,
                    )
                else:
                    T.gemm(
                        tmp_shared_2_3,
                        h_shared,
                        dk_fragment,
                        transpose_B=True,
                        clear_accum=False,
                    )

                # Prefetch h_shared for NEXT iteration (overlaps with steps 12/15 + STORE)
                # h_shared is dead after step09 — safe to overwrite.
                # chunk_idx-1 is the next chunk (reverse iteration order).
                if chunk_idx > 0:
                    if state_v_first:
                        T.async_copy(
                            h[
                                batch_idx,
                                chunk_start_idx + chunk_idx - 1,
                                bh,
                                0:DV,
                                0:DK,
                            ],
                            h_shared,
                        )
                    else:
                        T.async_copy(
                            h[
                                batch_idx,
                                chunk_start_idx + chunk_idx - 1,
                                bh,
                                0:DK,
                                0:DV,
                            ],
                            h_shared,
                        )

                # 12
                # dK += dP^T @ Q
                T.gemm(
                    tmp_shared_1_1,
                    q_shared,
                    dk_fragment,
                    transpose_A=True,
                    clear_accum=False,
                )

                # q_shared last read done.
                if chunk_idx > 0:
                    if enable_aiu:
                        T.copy(q[batch_idx, left - block_S:left, bhg, 0:DK], q_shared)
                    else:
                        T.async_copy(q[batch_idx, left - block_S:left, bhg, 0:DK], q_shared)

                # 15
                # dK += dAs @ K — use k_shared directly
                T.gemm(
                    tmp_shared_1_2, k_shared, dk_fragment, clear_accum=False
                )
                # k_shared last read done.
                if chunk_idx > 0:
                    if enable_aiu:
                        T.copy(k[batch_idx, left - block_S:left, bhg, 0:DK], k_shared)
                    else:
                        T.async_copy(k[batch_idx, left - block_S:left, bhg, 0:DK], k_shared)

                # Store results.
                # The h_shared prefetch cp.async runs concurrently with these
                # stores but targets a different smem region — no conflict.
                # Store dq. Common path stores from tmp_shared_2_2 (already
                # holds the bf16 dq) so the global store is vectorized
                # (STG.128) instead of scalar per-element from the fragment.
                if i_s == 0:
                    # Boundary chunk only: reload dq into the fragment for the
                    # masked scalar store (common path uses tmp_shared_2_2
                    # directly, so the reload is skipped for 255/256 chunks).
                    T.copy(tmp_shared_2_2, dq_fragment)
                    for j_s, j_k in T.Parallel(block_S, DK):
                        if left + j_s < seq_end_idx:
                            dq[batch_idx, left + j_s, bh, j_k] = dq_fragment[
                                j_s, j_k
                            ]
                else:
                    T.copy(tmp_shared_2_2, dq[batch_idx, left:right, bh, 0:DK])

                # Store dv from dv_out (dv_out holds dv at this point)
                if i_s == 0:
                    for j_s, j_v in T.Parallel(block_S, DV):
                        if left + j_s < seq_end_idx:
                            dv[batch_idx, left + j_s, bh, j_v] = dv_out[
                                j_s, j_v
                            ]
                else:
                    T.copy(dv_out, dv[batch_idx, left:right, bh, 0:DV])
                # v_shared last read done.
                if chunk_idx > 0:
                    if enable_aiu:
                        T.copy(v[batch_idx, left - block_S:left, bh, 0:DV], v_shared)
                    else:
                        T.async_copy(v[batch_idx, left - block_S:left, bh, 0:DV], v_shared)

                # Store dk. Common path stages dk_fragment through the (now
                # dead) tmp_shared_2_1 so the global store is vectorized
                # (STG.128) instead of scalar per-element from the fragment.
                if i_s == 0:
                    for j_s, j_k in T.Parallel(block_S, DK):
                        if left + j_s < seq_end_idx:
                            dk[batch_idx, left + j_s, bh, j_k] = dk_fragment[
                                j_s, j_k
                            ]
                else:
                    T.copy(dk_fragment, tmp_shared_2_1)
                    T.copy(tmp_shared_2_1, dk[batch_idx, left:right, bh, 0:DK])

                # Store dg from dg_shared
                if i_s == 0:
                    # Fold the last gate contribution into a single-owner store.
                    for j_s in T.Parallel(block_S):
                        if left + j_s == seq_end_idx - 1 and j_s < block_S - 1:
                            dg[batch_idx, left + j_s, bh] = (
                                dg_shared[j_s] + dg_shared[block_S - 1]
                            )
                        elif left + j_s < seq_end_idx:
                            dg[batch_idx, left + j_s, bh] = dg_shared[j_s]
                else:
                    for j_s in T.Parallel(block_S):
                        dg[batch_idx, left + j_s, bh] = dg_shared[j_s]

                # Store db from db_shared
                if i_s == 0:
                    for j_s in T.Parallel(block_S):
                        if left + j_s < seq_end_idx:
                            db[batch_idx, left + j_s, bh] = db_shared[j_s]
                else:
                    for j_s in T.Parallel(block_S):
                        db[batch_idx, left + j_s, bh] = db_shared[j_s]

            if store_dh0:
                if state_v_first:
                    T.copy(dh_fragment, dh0[bb, bh, 0:DV, 0:DK])
                else:
                    T.copy(dh_fragment, dh0[bb, bh, 0:DK, 0:DV])

            # Only the last sequence clears the full padding tail, one head per CTA.
            if is_varlen:
                if bb == batch_size - 1:
                    for i_p in T.serial(T.ceildiv(num_tokens - seq_end_idx, block_S)):
                        for j_s, j_k in T.Parallel(block_S, DK):
                            if seq_end_idx + i_p * block_S + j_s < num_tokens:
                                dq[0, seq_end_idx + i_p * block_S + j_s, bh, j_k] = 0
                                dk[0, seq_end_idx + i_p * block_S + j_s, bh, j_k] = 0
                        for j_s, j_v in T.Parallel(block_S, DV):
                            if seq_end_idx + i_p * block_S + j_s < num_tokens:
                                dv[0, seq_end_idx + i_p * block_S + j_s, bh, j_v] = 0
                        for j_s in T.Parallel(block_S):
                            if seq_end_idx + i_p * block_S + j_s < num_tokens:
                                dg[0, seq_end_idx + i_p * block_S + j_s, bh] = 0
                                db[0, seq_end_idx + i_p * block_S + j_s, bh] = 0

    if enable_aiu:
        return tilelang_fused_chunk_gdr_bwd_kernel.with_attr(
            "tilelang_pass_configs", {"tl.disable_aiu_lower": False}
        )
    return tilelang_fused_chunk_gdr_bwd_kernel

def fused_gdr_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    h: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    state_v_first: bool = False,
    output_dh0: bool = True,
    v_new: torch.Tensor | None = None,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64

    if cu_seqlens is None:
        real_batch_size = batch_size
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, _ = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        is_varlen = True

    use_dht = dht is not None
    if dht is None:
        dht = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    dq = torch.empty_like(v)
    dk = torch.empty_like(v)
    dv = torch.empty_like(v)
    dg = torch.empty_like(g)
    db = torch.empty_like(b)
    dh0 = torch.empty_like(dht) if output_dh0 else None

    tilelang_fused_chunk_gdr_bwd_kernel = tilelang_fused_chunk_gdr_bwd(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h_dtype=h.dtype,
        o_dtype=do.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        is_varlen=is_varlen,
        use_dht=use_dht,
        store_dh0=output_dh0,
        use_v_new=v_new is not None,
        state_v_first=state_v_first,
        # Enable AIU by default on the native 890P backend; apply per-config gating.
        enable_aiu=should_enable_aiu(tilelang_fused_chunk_gdr_bwd),
    )
    tilelang_fused_chunk_gdr_bwd_kernel(
        do,
        dht,
        q,
        k,
        v,
        a,
        g,
        b,
        h,
        v_new if v_new is not None else v,
        cu_seqlens,
        chunk_offsets,
        dq,
        dk,
        dv,
        dg,
        db,
        dh0 if output_dh0 else dht,
    )

    return dq, dk, dv, dg, db, dh0
