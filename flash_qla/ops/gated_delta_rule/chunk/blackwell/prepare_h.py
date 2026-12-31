# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets


MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count
TARGET_NUM_CTAS = int(MULTI_PROCESSOR_COUNT * 0.7)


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
    h_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    is_varlen,
    has_incomplete_tile,
    is_cp,
    state_v_first,
    block_DV=128,
    num_stages=2,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    # Producer warp layout for the 512-thread CTA.  Threads 0..383 are
    # consumers; the remaining four warps run tcgen, data staging, and store.
    WARP_SIZE = 32
    CONSUMER_WARP_COUNT = 12
    TCGEN_PRODUCER_END = (CONSUMER_WARP_COUNT + 1) * WARP_SIZE
    K_PRODUCER_BEGIN = TCGEN_PRODUCER_END
    K_PRODUCER_END = K_PRODUCER_BEGIN + WARP_SIZE
    VA_PRODUCER_BEGIN = K_PRODUCER_END
    VA_PRODUCER_END = VA_PRODUCER_BEGIN + WARP_SIZE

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

    @T.prim_func
    def tilelang_prepare_h_kernel(
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, H], dtype=seqlen_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype="float32"),
        mt: T.Tensor(m_shape, dtype="float32"),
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
            chunk_start_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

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

            k_shared = T.alloc_shared((num_stages, block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((num_stages, block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((num_stages, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared(
                (num_stages, block_S), dtype=accum_dtype, scope="shared"
            )
            b_shared = T.alloc_shared(
                (num_stages, block_S), dtype=accum_dtype, scope="shared"
            )
            h_shared = T.alloc_shared(
                (block_DV, DK) if state_v_first else (DK, block_DV),
                dtype=qkva_dtype,
            )
            x_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            y_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            if is_cp:
                # calc_mt only: M/Z live in TMEM, but tcgen05 wants B in SMEM
                # and TileLang has no TMEM->SMEM path -- hence bf16 restages.
                m_shared = T.alloc_shared((DK, DK), dtype=qkva_dtype)
                z_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            g_rev_exp_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )

            if block_DV == 128:
                h_fragment_L = T.alloc_fragment(
                    (64, DK) if state_v_first else (DK, 64),
                    dtype=accum_dtype,
                )
                h_fragment_R = T.alloc_fragment(
                    (64, DK) if state_v_first else (DK, 64),
                    dtype=accum_dtype,
                )
            else:
                h_fragment = T.alloc_fragment(
                    (block_DV, DK) if state_v_first else (DK, block_DV),
                    dtype=accum_dtype,
                )
            x_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            y_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            if is_cp:
                m_fragment_L = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
                m_fragment_R = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
                z_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
                g_last_local_X = T.alloc_local((1), dtype=accum_dtype)
                g_prod_X = T.alloc_fragment((1), dtype=accum_dtype)
                g_prod_Y = T.alloc_fragment((1), dtype=accum_dtype)
            g_last_local_S = T.alloc_local((1), dtype=accum_dtype)
            g_last_local_Y = T.alloc_local((1), dtype=accum_dtype)

            # TMEM allocation: up to 7 x 64 = 448 of 512 TMEM columns when is_cp.
            x_tmem = T.alloc_tmem((block_S, DK), dtype=accum_dtype)
            y_tmem = T.alloc_tmem((block_S, block_DV), dtype=accum_dtype)
            if block_DV == 128:
                h_tmem_L = T.alloc_tmem(
                    (64, DK) if state_v_first else (DK, 64),
                    dtype=accum_dtype,
                )
                h_tmem_R = T.alloc_tmem(
                    (64, DK) if state_v_first else (DK, 64),
                    dtype=accum_dtype,
                )
            else:
                h_tmem = T.alloc_tmem(
                    (block_DV, DK) if state_v_first else (DK, block_DV),
                    dtype=accum_dtype,
                )
            if is_cp:
                m_tmem_L = T.alloc_tmem((DK, DK // 2), dtype=accum_dtype)
                m_tmem_R = T.alloc_tmem((DK, DK // 2), dtype=accum_dtype)
                z_tmem = T.alloc_tmem((block_S, DK), dtype=accum_dtype)

            tcbar_0 = T.alloc_barrier(arrive_count=1)
            tcbar_1 = T.alloc_barrier(arrive_count=1)
            if block_DV == 128:
                tcbar_2a = T.alloc_barrier(arrive_count=1)
                tcbar_2b = T.alloc_barrier(arrive_count=1)
            else:
                tcbar_2 = T.alloc_barrier(arrive_count=1)
            if is_cp:
                tcbar_3 = T.alloc_barrier(arrive_count=1)
                tcbar_4a = T.alloc_barrier(arrive_count=1)
                tcbar_4b = T.alloc_barrier(arrive_count=1)

            data_is_ready = T.alloc_barrier(arrive_count=[64] * num_stages)
            data_is_free = T.alloc_barrier(arrive_count=[384] * num_stages)

            bar_h_ready = T.alloc_barrier(arrive_count=128)
            bar_h_free = T.alloc_barrier(arrive_count=32)
            bar_2 = T.alloc_barrier(arrive_count=384)
            if is_cp:
                # M chain (calc_mt only): bar_m = X+Y published bf16 M -> Z may
                # issue; bar_4 = X alone published bf16 Z -> M update may issue.
                bar_m = T.alloc_barrier(arrive_count=256)
                bar_4 = T.alloc_barrier(arrive_count=128)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            # Sum must be exactly 512.  When is_cp, the MMA warp keeps seven
            # gemm descriptors live and needs 152 regs; when not is_cp, only
            # 3-4 descriptors are live so we fund Consumer_S/X/Y spill-free.
            if is_cp:
                PRODUCER_NREG = 152
                CONSUMER_S_NREG = 152
                CONSUMER_X_NREG = 104
                CONSUMER_Y_NREG = 104
            else:
                PRODUCER_NREG = 88
                CONSUMER_S_NREG = 168
                CONSUMER_X_NREG = 128
                CONSUMER_Y_NREG = 128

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

                # Pre-publish initial S into h_shared so U = K @ S launches
                # immediately; steady state overlaps L-half with tcbar_2b.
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
                    T.barrier_wait(
                        data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                    )
                    # S = g_last * S
                    g_last_local_S[0] = T.exp2(
                        g_shared[i_s % num_stages, block_S - 1] * 1.442695
                    )
                    if block_DV == 128:
                        if state_v_first:
                            for j_v, j_k in T.Parallel(64, DK):
                                h_fragment_L[j_v, j_k] *= g_last_local_S[0]
                            for j_v, j_k in T.Parallel(64, DK):
                                h_fragment_R[j_v, j_k] *= g_last_local_S[0]
                        else:
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_fragment_L[j_k, j_v] *= g_last_local_S[0]
                            for j_k, j_v in T.Parallel(DK, 64):
                                h_fragment_R[j_k, j_v] *= g_last_local_S[0]
                        T.copy(h_fragment_L, h_tmem_L)
                        T.copy(h_fragment_R, h_tmem_R)
                    else:
                        if state_v_first:
                            for j_v, j_k in T.Parallel(block_DV, DK):
                                h_fragment[j_v, j_k] *= g_last_local_S[0]
                        else:
                            for j_k, j_v in T.Parallel(DK, block_DV):
                                h_fragment[j_k, j_v] *= g_last_local_S[0]
                        T.copy(h_fragment, h_tmem)
                    T.barrier_arrive(bar_2)

                    # Drain updated S from TMEM and pre-publish next h_shared
                    if block_DV == 128:
                        T.barrier_wait(tcbar_2a, i_s % 2)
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
                        T.barrier_wait(tcbar_2b, i_s % 2)
                        T.tcgen05_after_thread_sync()
                        T.barrier_arrive(data_is_free[i_s % num_stages])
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
                        T.barrier_wait(tcbar_2, i_s % 2)
                        T.tcgen05_after_thread_sync()
                        T.barrier_arrive(data_is_free[i_s % num_stages])
                        T.copy(h_tmem, h_fragment)
                        if i_s + 1 < num_iters:
                            if store_h:
                                T.barrier_wait(bar_h_free, i_s % 2)
                            T.copy(h_fragment, h_shared)
                            T.fence_proxy_async()
                            T.barrier_arrive(bar_h_ready)

                # Store final S
                if store_final_state:
                    T.sync_threads(100, 128)
                    if block_DV == 128:
                        if state_v_first:
                            T.copy(h_fragment_L, ht[bb, bh, :64, 0:DK])
                            T.copy(h_fragment_R, ht[bb, bh, 64:, 0:DK])
                        else:
                            T.copy(h_fragment_L, ht[bb, bh, 0:DK, :64])
                            T.copy(h_fragment_R, ht[bb, bh, 0:DK, 64:])
                    else:
                        if state_v_first:
                            T.copy(h_fragment, ht[bb, bh, DV_start:DV_end, 0:DK])
                        else:
                            T.copy(h_fragment, ht[bb, bh, 0:DK, DV_start:DV_end])

            elif tx < 256:
                if is_cp:
                    T.set_max_nreg(CONSUMER_X_NREG, 0)
                else:
                    T.set_max_nreg(CONSUMER_X_NREG, 1)

                if is_cp:
                    if calc_mt:
                        # M_R = I[:, DK//2:] -- seed TMEM and the bf16 restage
                        for j_k, j_v in T.Parallel(DK, DK // 2):
                            if j_k == j_v + DK // 2:
                                m_fragment_R[j_k, j_v] = 1
                            else:
                                m_fragment_R[j_k, j_v] = 0
                        T.copy(m_fragment_R, m_tmem_R)
                        for j_k, j_v in T.Parallel(DK, DK // 2):
                            m_shared[j_k, j_v + DK // 2] = m_fragment_R[j_k, j_v]
                        T.fence_proxy_async()
                        if num_iters > 0:
                            T.barrier_arrive(bar_m)
                        g_prod_X[0] = 0

                # Main Loop
                for i_s in T.serial(num_iters):
                    if is_cp:
                        if calc_mt and i_s > 0:
                            # Restage previous M_R immediately after tcbar_4b
                            # without waiting on data_is_ready or bar_0.
                            T.barrier_wait(tcbar_4b, (i_s + 1) % 2)
                            T.tcgen05_after_thread_sync()
                            T.copy(m_tmem_R, m_fragment_R)
                            for j_k, j_v in T.Parallel(DK, DK // 2):
                                m_shared[j_k, j_v + DK // 2] = m_fragment_R[j_k, j_v]
                            T.fence_proxy_async()
                            T.barrier_arrive(bar_m)

                    T.barrier_wait(
                        data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                    )
                    if is_cp:
                        if calc_mt:
                            g_prod_X[0] += g_shared[i_s % num_stages, block_S - 1]

                    T.barrier_wait(tcbar_0, i_s % 2)
                    T.tcgen05_after_thread_sync()
                    T.copy(x_tmem, x_fragment)
                    T.sync_threads(101, 128)
                    # X = - b * X
                    for j_s, j_k in T.Parallel(block_S, DK):
                        x_fragment[j_s, j_k] *= -b_shared[i_s % num_stages, j_s]
                    # S2[1] X
                    T.copy(x_fragment, x_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_2)

                    if is_cp:
                        if calc_mt:
                            # Z round-trips TMEM -> RF -> SMEM for M update.
                            T.barrier_wait(tcbar_3, i_s % 2)
                            T.tcgen05_after_thread_sync()
                            T.copy(z_tmem, z_fragment)
                            T.sync_threads(103, 128)
                            T.copy(z_fragment, z_shared)
                            T.fence_proxy_async()
                            T.barrier_arrive(bar_4)

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                if is_cp:
                    if calc_mt:
                        T.sync_threads(110, 128)
                        g_last_local_X[0] = T.exp2(g_prod_X[0] * 1.442695)
                        if num_iters > 0:
                            T.barrier_wait(tcbar_4b, (num_iters + 1) % 2)
                            T.tcgen05_after_thread_sync()
                        T.copy(m_tmem_R, m_fragment_R)
                        for j_k, j_v in T.Parallel(DK, DK // 2):
                            m_fragment_R[j_k, j_v] *= g_last_local_X[0]
                        T.copy(m_fragment_R, mt[bb, bh, 0:DK, DK // 2 :])
                    else:
                        T.clear(m_fragment_R)
                        T.copy(m_fragment_R, mt[bb, bh, 0:DK, DK // 2 :])

            elif tx < 384:
                if is_cp:
                    T.set_max_nreg(CONSUMER_Y_NREG, 0)
                else:
                    T.set_max_nreg(CONSUMER_Y_NREG, 1)

                if is_cp:
                    if calc_mt:
                        # M_L = I[:, :DK//2] -- seed TMEM and the bf16 restage
                        for j_k, j_v in T.Parallel(DK, DK // 2):
                            if j_k == j_v:
                                m_fragment_L[j_k, j_v] = 1
                            else:
                                m_fragment_L[j_k, j_v] = 0
                        T.copy(m_fragment_L, m_tmem_L)
                        for j_k, j_v in T.Parallel(DK, DK // 2):
                            m_shared[j_k, j_v] = m_fragment_L[j_k, j_v]
                        T.fence_proxy_async()
                        if num_iters > 0:
                            T.barrier_arrive(bar_m)
                        g_prod_Y[0] = 0

                # Main Loop
                for i_s in T.serial(num_iters):
                    if is_cp:
                        if calc_mt and i_s > 0:
                            # Restage bf16 M_L while X/U fly.
                            T.barrier_wait(tcbar_4a, (i_s + 1) % 2)
                            T.tcgen05_after_thread_sync()
                            T.copy(m_tmem_L, m_fragment_L)
                            for j_k, j_v in T.Parallel(DK, DK // 2):
                                m_shared[j_k, j_v] = m_fragment_L[j_k, j_v]
                            T.fence_proxy_async()
                            T.barrier_arrive(bar_m)

                    T.barrier_wait(
                        data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                    )
                    # Precompute g_last/g
                    g_last_local_Y[0] = g_shared[i_s % num_stages, block_S - 1]
                    for j_s in T.Parallel(block_S):
                        g_rev_exp_shared[j_s] = T.exp2(
                            (g_last_local_Y[0] - g_shared[i_s % num_stages, j_s])
                            * 1.442695
                        )
                    if is_cp:
                        if calc_mt:
                            g_prod_Y[0] += g_last_local_Y[0]
                    g_last_local_Y[0] = T.exp2(g_last_local_Y[0] * 1.442695)

                    T.barrier_wait(tcbar_1, i_s % 2)
                    T.tcgen05_after_thread_sync()
                    T.copy(y_tmem, y_fragment)
                    T.sync_threads(102, 128)
                    # Y = g_last * U - g_last/g * V
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        y_fragment[j_s, j_v] *= g_last_local_Y[0]
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        y_fragment[j_s, j_v] -= (
                            v_shared[i_s % num_stages, j_s, j_v] * g_rev_exp_shared[j_s]
                        )
                    # S2[2] Y
                    T.copy(y_fragment, y_shared)
                    T.fence_proxy_async()
                    T.barrier_arrive(bar_2)

                    T.barrier_arrive(data_is_free[i_s % num_stages])

                if is_cp:
                    if calc_mt:
                        T.sync_threads(112, 128)
                        g_last_local_Y[0] = T.exp2(g_prod_Y[0] * 1.442695)
                        if num_iters > 0:
                            T.barrier_wait(tcbar_4a, (num_iters + 1) % 2)
                            T.tcgen05_after_thread_sync()
                        T.copy(m_tmem_L, m_fragment_L)
                        for j_k, j_v in T.Parallel(DK, DK // 2):
                            m_fragment_L[j_k, j_v] *= g_last_local_Y[0]
                        T.copy(m_fragment_L, mt[bb, bh, 0:DK, : DK // 2])
                    else:
                        T.clear(m_fragment_L)
                        T.copy(m_fragment_L, mt[bb, bh, 0:DK, : DK // 2])

            else:
                if is_cp:
                    T.set_max_nreg(PRODUCER_NREG, 1)
                else:
                    T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < TCGEN_PRODUCER_END:
                    for i_s in T.serial(num_iters):
                        # Issue X = A^T @ K immediately on data_is_ready without
                        # waiting for h_shared or Consumer_Y.
                        T.barrier_wait(
                            data_is_ready[i_s % num_stages], (i_s // num_stages + 0) % 2
                        )
                        # X = A^T @ K
                        T.tcgen05_gemm(
                            a_shared[i_s % num_stages, :, :],
                            k_shared[i_s % num_stages, :, :],
                            x_tmem,
                            transpose_A=True,
                            clear_accum=True,
                            mbar=tcbar_0,
                            use_2cta=False,
                        )

                        T.barrier_wait(bar_h_ready, i_s % 2)
                        # U = K @ S
                        T.tcgen05_gemm(
                            k_shared[i_s % num_stages, :, :],
                            h_shared,
                            y_tmem,
                            transpose_B=state_v_first,
                            clear_accum=True,
                            mbar=tcbar_1,
                            use_2cta=False,
                        )

                        if is_cp:
                            if calc_mt:
                                # Z = K @ M once X/Y restaged bf16 M
                                T.barrier_wait(bar_m, i_s % 2)
                                T.tcgen05_gemm(
                                    k_shared[i_s % num_stages, :, :],
                                    m_shared,
                                    z_tmem,
                                    clear_accum=True,
                                    mbar=tcbar_3,
                                    use_2cta=False,
                                )

                        T.barrier_wait(bar_2, i_s % 2)
                        if block_DV == 128:
                            if state_v_first:
                                T.tcgen05_gemm(
                                    y_shared[:, :64],
                                    x_shared,
                                    h_tmem_L,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_2a,
                                    use_2cta=False,
                                )
                                T.tcgen05_gemm(
                                    y_shared[:, 64:],
                                    x_shared,
                                    h_tmem_R,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_2b,
                                    use_2cta=False,
                                )
                            else:
                                T.tcgen05_gemm(
                                    x_shared,
                                    y_shared[:, :64],
                                    h_tmem_L,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_2a,
                                    use_2cta=False,
                                )
                                T.tcgen05_gemm(
                                    x_shared,
                                    y_shared[:, 64:],
                                    h_tmem_R,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_2b,
                                    use_2cta=False,
                                )
                        else:
                            if state_v_first:
                                T.tcgen05_gemm(
                                    y_shared,
                                    x_shared,
                                    h_tmem,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_2,
                                    use_2cta=False,
                                )
                            else:
                                T.tcgen05_gemm(
                                    x_shared,
                                    y_shared,
                                    h_tmem,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_2,
                                    use_2cta=False,
                                )

                        if is_cp:
                            if calc_mt:
                                # M += X^T @ Z once X restaged bf16 Z
                                T.barrier_wait(bar_4, i_s % 2)
                                T.tcgen05_gemm(
                                    x_shared,
                                    z_shared[:, :DK // 2],
                                    m_tmem_L,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_4a,
                                    use_2cta=False,
                                )
                                T.tcgen05_gemm(
                                    x_shared,
                                    z_shared[:, DK // 2:],
                                    m_tmem_R,
                                    transpose_A=True,
                                    clear_accum=False,
                                    mbar=tcbar_4b,
                                    use_2cta=False,
                                )

                elif tx < K_PRODUCER_END:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2
                        )
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load K
                        if right <= seq_end_idx:
                            T.tma_copy(
                                k[batch_idx, left:right, bhg, 0:DK],
                                k_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        elif has_incomplete_tile:
                            # Packed-varlen tails cannot use an unpredicated
                            # TMA tile without reading the next sequence.
                            tail_lane = tx - K_PRODUCER_BEGIN
                            for i_copy in T.serial(block_S * DK // (WARP_SIZE * 8)):
                                copy_offset = (i_copy * WARP_SIZE + tail_lane) * 8
                                j_s = copy_offset // DK
                                j_k = copy_offset % DK
                                T.ptx_cp_async(
                                    T.access_ptr(k_shared[i_s % num_stages, j_s, j_k], "w", 8),
                                    T.access_ptr(k[batch_idx, left + j_s, bhg, j_k], "r", 8),
                                    8,
                                    left + j_s < seq_end_idx,
                                )
                            T.ptx_commit_group()

                        # Complete tiles keep the faster TMA path for V/A.
                        # The following producer warp owns incomplete tails.
                        if right <= seq_end_idx:
                            T.tma_copy(
                                v[batch_idx, left:right, bh, DV_start:DV_end],
                                v_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                            T.tma_copy(
                                a[batch_idx, left:right, bh, 0:block_S],
                                a_shared[i_s % num_stages, :, :],
                                barrier=data_is_ready[i_s % num_stages],
                            )
                        elif has_incomplete_tile:
                            T.ptx_wait_group(0)
                            T.fence_proxy_async()

                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                elif tx < VA_PRODUCER_END:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(
                            data_is_free[i_s % num_stages], (i_s // num_stages + 1) % 2
                        )
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        if has_incomplete_tile and right > seq_end_idx:
                            tail_lane = tx - VA_PRODUCER_BEGIN
                            for i_copy in T.serial(block_S * block_DV // (WARP_SIZE * 8)):
                                copy_offset = (i_copy * WARP_SIZE + tail_lane) * 8
                                j_s = copy_offset // block_DV
                                j_v = copy_offset % block_DV
                                T.ptx_cp_async(
                                    T.access_ptr(v_shared[i_s % num_stages, j_s, j_v], "w", 8),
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
                                    T.access_ptr(a_shared[i_s % num_stages, j_s, j_t], "w", 8),
                                    T.access_ptr(a[batch_idx, left + j_s, bh, j_t], "r", 8),
                                    8,
                                    left + j_s < seq_end_idx,
                                )
                            T.ptx_commit_group()

                        # Load gamma
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                g_shared[i_s % num_stages, j_s] = g[
                                    batch_idx, left + j_s, bh
                                ]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % num_stages, j_s] = g[
                                        batch_idx, left + j_s, bh
                                    ]
                                else:
                                    g_shared[i_s % num_stages, j_s] = g[
                                        batch_idx, seq_end_idx - 1, bh
                                    ]
                        # Load beta
                        if right <= seq_end_idx:
                            for j_s in T.Parallel(block_S):
                                b_shared[i_s % num_stages, j_s] = b[
                                    batch_idx, left + j_s, bh
                                ]
                        else:
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    b_shared[i_s % num_stages, j_s] = b[
                                        batch_idx, left + j_s, bh
                                    ]
                                else:
                                    b_shared[i_s % num_stages, j_s] = 0

                        # Scalar loads execute while tail V/A copies are in flight.
                        if has_incomplete_tile and right > seq_end_idx:
                            T.ptx_wait_group(0)
                            T.fence_proxy_async()

                        T.barrier_arrive(data_is_ready[i_s % num_stages])

                else:
                    if store_h:
                        for i_s in T.serial(num_iters):
                            T.barrier_wait(bar_h_ready, i_s % 2)
                            # Store S via TMA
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

    return tilelang_prepare_h_kernel


def fused_gdr_h(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    num_warmup_chunks: torch.LongTensor | None = None,
    state_v_first: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    chunk_size = a.shape[-1]
    assert K == V == 128
    assert chunk_size == 64
    output_final_state = output_final_state or False
    output_h = output_h or False

    if cu_seqlens is None:
        assert num_warmup_chunks is None
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
        has_incomplete_tile = num_tokens % chunk_size != 0
        is_cp = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        has_incomplete_tile = True
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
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
    # Keep ht/mt in fp32 to preserve long-memory CP correction precision.
    final_state = torch.empty(
        (real_batch_size, H, V, K)
        if state_v_first
        else (real_batch_size, H, K, V),
        dtype=torch.float32,
        device=k.device,
    )
    final_correction = (
        torch.zeros((real_batch_size, H, K, K), dtype=torch.float32, device=k.device)
        if (output_final_state and not is_cp)
        else torch.empty((real_batch_size, H, K, K), dtype=torch.float32, device=k.device)
    )

    grid_size = real_batch_size * H
    block_DV = 64 if (not is_cp and grid_size < TARGET_NUM_CTAS) else 128

    tilelang_prepare_h_kernel = tilelang_prepare_h(
        H,
        Hg,
        K,
        V,
        chunk_size,
        qkva_dtype=k.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        h_dtype=h.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        is_varlen=is_varlen,
        has_incomplete_tile=has_incomplete_tile,
        is_cp=is_cp,
        state_v_first=state_v_first,
        block_DV=block_DV,
    )
    tilelang_prepare_h_kernel(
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
