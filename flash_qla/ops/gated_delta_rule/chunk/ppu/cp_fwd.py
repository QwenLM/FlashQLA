# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
#
# CP preprocessing kernels for ppu (PPU M890P). Ported from the FlashQLA
# hopper cp_fwd (plain T.copy / T.Pipelined, no TMA / warp-specialization)
# with two interface adaptations to match the FLAV2 dispatcher:
#   - get_warmup_chunks_bidi accepts seq_map_r2c / force_inter_boundaries;
#   - tilelang_correct_h0 takes separate h/m buffer dtypes (the bwd scan
#     buffers are fp32 dh + bf16 M in production).

import torch
import tilelang
import tilelang.language as T

from .utils import should_enable_aiu


@tilelang.jit()
def tilelang_get_warmup_chunks(
    num_heads,
    chunk_size,
    threshold,
    accum_dtype,
    g_dtype,
    mask_dtype,
    seqlen_dtype,
    reverse: bool = False,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_threads = tilelang.cdiv(num_heads, 32) * 32

    @T.prim_func
    def tilelang_get_warmup_chunks_kernel(
        g: T.Tensor([1, num_tokens, num_heads], dtype=g_dtype),
        ht_mask: T.Tensor([batch_size], dtype=mask_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, num_heads], dtype=seqlen_dtype),
        fallback_mask: T.Tensor([batch_size, num_heads], dtype=mask_dtype),
    ):
        with T.Kernel(batch_size, threads=num_threads) as (bb,):
            if ht_mask[bb]:
                for i_h in T.Parallel(num_heads):
                    num_warmup_chunks[bb, i_h] = 0
            else:
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")
                num_iters = T.alloc_var("int32")
                seq_start_idx = cu_seqlens[bb]
                seq_end_idx = cu_seqlens[bb + 1]
                num_iters = (seq_end_idx - seq_start_idx) // chunk_size

                g_fragment = T.alloc_fragment((num_heads), dtype=accum_dtype)
                g_cumsum = T.alloc_fragment((num_heads), dtype=accum_dtype)
                n_fragment = T.alloc_fragment((num_heads), dtype=seqlen_dtype)
                f_fragment = T.alloc_fragment((num_heads), dtype=mask_dtype)
                T.clear(g_cumsum)
                T.fill(n_fragment, num_iters)
                T.fill(f_fragment, True)

                for i_s in T.serial(num_iters):
                    for i_h in T.Parallel(num_heads):
                        if reverse:
                            g_fragment[i_h] = g[
                                0,
                                seq_start_idx + (i_s + 1) * chunk_size - 1,
                                i_h,
                            ]
                        else:
                            g_fragment[i_h] = g[
                                0,
                                seq_end_idx - i_s * chunk_size - 1,
                                i_h,
                            ]
                    for i_h in T.Parallel(num_heads):
                        g_cumsum[i_h] += g_fragment[i_h]
                    for i_h in T.Parallel(num_heads):
                        if g_cumsum[i_h] < threshold and n_fragment[i_h] == num_iters:
                            n_fragment[i_h] = i_s + 1
                            f_fragment[i_h] = False

                for i_h in T.Parallel(num_heads):
                    num_warmup_chunks[bb, i_h] = n_fragment[i_h]
                for i_h in T.Parallel(num_heads):
                    fallback_mask[bb, i_h] = f_fragment[i_h]

    return tilelang_get_warmup_chunks_kernel


def get_warmup_chunks(
    g: torch.Tensor,  # [1, num_total_tokens, num_v_heads]
    cu_seqlens: torch.Tensor,  # [cp_real_batch_size + 1]
    ht_mask: torch.Tensor,  # [cp_real_batch_size]
    chunk_size: int = 64,
    threshold: float = -10.0,
    reverse: bool = False,
):
    batch_size, num_tokens, num_heads = g.shape
    real_batch_size = ht_mask.shape[0]
    assert cu_seqlens.shape[0] == real_batch_size + 1
    assert batch_size == 1
    assert chunk_size == 64

    tilelang_get_warmup_chunks_kernel = tilelang_get_warmup_chunks(
        num_heads=num_heads,
        chunk_size=chunk_size,
        threshold=threshold,
        accum_dtype="float32",
        g_dtype=g.dtype,
        mask_dtype=ht_mask.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        reverse=reverse,
    )
    num_warmup_chunks = torch.empty(
        [real_batch_size, num_heads], dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    fallback_mask = torch.empty(
        [real_batch_size, num_heads], dtype=ht_mask.dtype, device=cu_seqlens.device
    )
    tilelang_get_warmup_chunks_kernel(
        g, ht_mask, cu_seqlens, num_warmup_chunks, fallback_mask
    )

    return num_warmup_chunks, fallback_mask


@tilelang.jit()
def tilelang_get_warmup_chunks_bidi(
    num_heads,
    chunk_size,
    threshold,
    accum_dtype,
    g_dtype,
    mask_dtype,
    seqlen_dtype,
    force_inter_boundaries: bool = False,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    raw_batch_size = T.dynamic("raw_batch_size")
    num_threads = tilelang.cdiv(num_heads, 32) * 32

    @T.prim_func
    def tilelang_get_warmup_chunks_bidi_kernel(
        g: T.Tensor([1, num_tokens, num_heads], dtype=g_dtype),
        ht_mask_fwd: T.Tensor([batch_size], dtype=mask_dtype),
        ht_mask_bwd: T.Tensor([batch_size], dtype=mask_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
        num_warmup_h: T.Tensor([batch_size, num_heads], dtype=seqlen_dtype),
        num_warmup_bwd_out: T.Tensor([batch_size, num_heads], dtype=seqlen_dtype),
        fallback_fwd: T.Tensor([batch_size, num_heads], dtype=mask_dtype),
        fallback_bwd: T.Tensor([batch_size, num_heads], dtype=mask_dtype),
    ):
        with T.Kernel(batch_size, threads=num_threads) as (bb,):
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            num_iters = T.alloc_var("int32")
            seq_start_idx = cu_seqlens[bb]
            seq_end_idx = cu_seqlens[bb + 1]
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, chunk_size)

            bwd_g_idx = T.alloc_var("int32")

            g_fragment_fwd = T.alloc_fragment((num_heads), dtype=accum_dtype)
            g_fragment_bwd = T.alloc_fragment((num_heads), dtype=accum_dtype)
            g_cumsum_fwd = T.alloc_fragment((num_heads), dtype=accum_dtype)
            g_cumsum_bwd = T.alloc_fragment((num_heads), dtype=accum_dtype)
            n_fwd = T.alloc_fragment((num_heads), dtype=seqlen_dtype)
            n_bwd = T.alloc_fragment((num_heads), dtype=seqlen_dtype)
            f_fwd = T.alloc_fragment((num_heads), dtype=mask_dtype)
            f_bwd = T.alloc_fragment((num_heads), dtype=mask_dtype)

            T.clear(g_cumsum_fwd)
            T.clear(g_cumsum_bwd)

            if ht_mask_fwd[bb]:
                T.fill(n_fwd, 0)
                T.fill(f_fwd, False)
            else:
                T.fill(n_fwd, num_iters)
                T.fill(f_fwd, True)

            if ht_mask_bwd[bb]:
                T.fill(n_bwd, 0)
                T.fill(f_bwd, False)
            else:
                T.fill(n_bwd, num_iters)
                T.fill(f_bwd, True)

            for i_s in T.serial(num_iters):
                for i_h in T.Parallel(num_heads):
                    g_fragment_fwd[i_h] = g[
                        0,
                        seq_end_idx - i_s * chunk_size - 1,
                        i_h,
                    ]
                for i_h in T.Parallel(num_heads):
                    g_cumsum_fwd[i_h] += g_fragment_fwd[i_h]
                for i_h in T.Parallel(num_heads):
                    if g_cumsum_fwd[i_h] < threshold and n_fwd[i_h] == num_iters:
                        n_fwd[i_h] = i_s + 1
                        f_fwd[i_h] = False

                bwd_g_idx = seq_start_idx + (i_s + 1) * chunk_size - 1
                if bwd_g_idx >= seq_end_idx:
                    bwd_g_idx = seq_end_idx - 1
                for i_h in T.Parallel(num_heads):
                    g_fragment_bwd[i_h] = g[
                        0,
                        bwd_g_idx,
                        i_h,
                    ]
                for i_h in T.Parallel(num_heads):
                    g_cumsum_bwd[i_h] += g_fragment_bwd[i_h]
                for i_h in T.Parallel(num_heads):
                    if g_cumsum_bwd[i_h] < threshold and n_bwd[i_h] == num_iters:
                        n_bwd[i_h] = i_s + 1
                        f_bwd[i_h] = False

            if force_inter_boundaries:
                first_end = T.alloc_var("int32")
                last_start = T.alloc_var("int32")
                first_end = seq_map_r2c[1]
                last_start = seq_map_r2c[raw_batch_size - 1]
                if bb < first_end or bb >= last_start:
                    for i_h in T.Parallel(num_heads):
                        n_fwd[i_h] = num_iters
                        n_bwd[i_h] = num_iters
                        f_fwd[i_h] = True
                        f_bwd[i_h] = True

            for i_h in T.Parallel(num_heads):
                if n_fwd[i_h] > n_bwd[i_h]:
                    num_warmup_h[bb, i_h] = n_fwd[i_h]
                else:
                    num_warmup_h[bb, i_h] = n_bwd[i_h]
            for i_h in T.Parallel(num_heads):
                num_warmup_bwd_out[bb, i_h] = n_bwd[i_h]
            for i_h in T.Parallel(num_heads):
                fallback_fwd[bb, i_h] = f_fwd[i_h]
            for i_h in T.Parallel(num_heads):
                fallback_bwd[bb, i_h] = f_bwd[i_h]

    return tilelang_get_warmup_chunks_bidi_kernel


def get_warmup_chunks_bidi(
    g: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ht_mask_fwd: torch.Tensor,
    ht_mask_bwd: torch.Tensor,
    chunk_size: int = 64,
    threshold: float = -10.0,
    seq_map_r2c: torch.Tensor = None,
    force_inter_boundaries: bool = False,
):
    batch_size, num_tokens, num_heads = g.shape
    real_batch_size = ht_mask_fwd.shape[0]
    assert cu_seqlens.shape[0] == real_batch_size + 1
    assert batch_size == 1
    assert chunk_size == 64
    if force_inter_boundaries:
        assert seq_map_r2c is not None, "force_inter_boundaries requires seq_map_r2c"
    seq_map = seq_map_r2c if seq_map_r2c is not None else cu_seqlens.new_zeros(2)

    tilelang_kernel = tilelang_get_warmup_chunks_bidi(
        num_heads=num_heads,
        chunk_size=chunk_size,
        threshold=threshold,
        accum_dtype="float32",
        g_dtype=g.dtype,
        mask_dtype=ht_mask_fwd.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        force_inter_boundaries=force_inter_boundaries,
    )
    num_warmup_h = torch.empty(
        [real_batch_size, num_heads], dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    num_warmup_bwd = torch.empty(
        [real_batch_size, num_heads], dtype=cu_seqlens.dtype, device=cu_seqlens.device
    )
    fallback_fwd = torch.empty(
        [real_batch_size, num_heads], dtype=ht_mask_fwd.dtype, device=cu_seqlens.device
    )
    fallback_bwd = torch.empty(
        [real_batch_size, num_heads], dtype=ht_mask_fwd.dtype, device=cu_seqlens.device
    )
    tilelang_kernel(
        g, ht_mask_fwd, ht_mask_bwd, cu_seqlens, seq_map,
        num_warmup_h, num_warmup_bwd, fallback_fwd, fallback_bwd,
    )

    return num_warmup_h, num_warmup_bwd, fallback_fwd, fallback_bwd


@tilelang.jit()
def tilelang_correct_h0(
    H,
    DK,
    DV,
    res_dtype,
    accum_dtype,
    h_buffer_dtype,
    m_buffer_dtype,
    seqlen_dtype,
    mask_dtype,
    use_raw_h0,
    state_v_first,
    reverse: bool = False,
    transpose_m: bool = False,
    block_DV: int = 32,
    enable_aiu: bool = False,
    store_intra_h0: bool = True,
    store_inter_h: bool = False,
    compute_m: bool = False,
    use_slots: bool = False,
):
    cp_batch_size = T.dynamic("cp_batch_size")
    raw_batch_size = T.dynamic("raw_batch_size")
    state_shape = (
        (cp_batch_size, H, DV, DK)
        if state_v_first
        else (cp_batch_size, H, DK, DV)
    )
    raw_state_shape = (
        (raw_batch_size, H, DV, DK)
        if state_v_first
        else (raw_batch_size, H, DK, DV)
    )

    # A bf16 M buffer is exact as-is; fp32/fp16 operands split into bf16 hi+lo.
    m_exact = str(m_buffer_dtype) in ("torch.bfloat16", "bfloat16")

    @T.macro
    def precise_gemm(A, B, C, scratch, M: int, N: int, trans_A: bool,
                     trans_B: bool, clear_accum: bool, m_is_a: bool):
        # bf16x3: split each non-bf16 operand into a bf16 hi part and a bf16
        # residual, then accumulate hi*lo + lo*hi + hi*hi on the Tensor Cells.
        # A single-pass MMA rounds operands to bf16/tf32 and drifts over long
        # scans; the split keeps fp32-grade precision on the fast bf16 MMA
        # pipeline (hopper uses the same scheme with tf32 operands).
        A_hi, A_lo, B_hi, B_lo = scratch
        a_exact = m_exact if m_is_a else False
        b_exact = m_exact if not m_is_a else False
        if clear_accum:
            T.clear(C)
        for kb in T.serial(T.ceildiv(DK, 32)):
            for i, k in T.Parallel(M, 32):
                av = T.cast(A[kb * 32 + k, i] if trans_A else A[i, kb * 32 + k], "float32")
                hi = T.cast(av, "bfloat16")
                A_hi[i, k] = hi
                if not a_exact:
                    A_lo[i, k] = T.cast(av - T.cast(hi, "float32"), "bfloat16")
            for j, k in T.Parallel(N, 32):
                bv = T.cast(B[j, kb * 32 + k] if trans_B else B[kb * 32 + k, j], "float32")
                hi = T.cast(bv, "bfloat16")
                B_hi[j, k] = hi
                if not b_exact:
                    B_lo[j, k] = T.cast(bv - T.cast(hi, "float32"), "bfloat16")
            if not b_exact:
                T.gemm(A_hi[0:M, :], B_lo[0:N, :], C, transpose_B=True, clear_accum=False)
            if not a_exact:
                T.gemm(A_lo[0:M, :], B_hi[0:N, :], C, transpose_B=True, clear_accum=False)
            T.gemm(A_hi[0:M, :], B_hi[0:N, :], C, transpose_B=True, clear_accum=False)

    @T.macro
    def correct_body(bbhv, raw_h0, ht_buffer, mt_buffer, fallback_mask,
                     seq_map_r2c, cp_h0, h_slot, m_slot, out_slot):
        bbh, bv = (
            bbhv // T.ceildiv(DV, block_DV),
            bbhv % T.ceildiv(DV, block_DV),
        )
        bb, bh = bbh // H, bbh % H

        seq_start_idx = T.alloc_var("int32")
        seq_end_idx = T.alloc_var("int32")
        num_iters = T.alloc_var("int32")
        seq_start_idx = seq_map_r2c[bb]
        seq_end_idx = seq_map_r2c[bb + 1]
        num_iters = seq_end_idx - seq_start_idx

        h_fragment = T.alloc_fragment(
            (block_DV, DK) if state_v_first else (DK, block_DV),
            dtype=accum_dtype,
        )
        if not use_raw_h0:
            T.clear(h_fragment)
        elif state_v_first:
            T.copy(
                raw_h0[bb, bh, bv * block_DV : (bv + 1) * block_DV, 0:DK],
                h_fragment,
            )
        else:
            T.copy(
                raw_h0[bb, bh, 0:DK, bv * block_DV : (bv + 1) * block_DV],
                h_fragment,
            )

        h_shared = T.alloc_shared(
            (block_DV, DK) if state_v_first else (DK, block_DV),
            dtype=h_buffer_dtype,
        )
        # h_prev stays fp32: precise_gemm casts operands to fp32 before the
        # bf16 split, so rounding h_prev to the M buffer dtype would lose seed
        # precision.
        hd_shared = T.alloc_shared(
            (block_DV, DK) if state_v_first else (DK, block_DV),
            dtype=accum_dtype,
        )
        m_shared = T.alloc_shared((DK, DK), dtype=m_buffer_dtype)
        gemm_scratch = (
            T.alloc_shared((DK, 32), "bfloat16"),
            T.alloc_shared((DK, 32), "bfloat16"),
            T.alloc_shared((DK, 32), "bfloat16"),
            T.alloc_shared((DK, 32), "bfloat16"),
        )

        DV_start = bv * block_DV
        DV_end = (bv + 1) * block_DV

        for i_s in T.Pipelined(num_iters - 1, num_stages=2):
            idx = seq_start_idx + num_iters - 1 - i_s if reverse else seq_start_idx + i_s
            h_idx = T.cast(h_slot[idx], "int32") if use_slots else idx
            m_idx = T.cast(m_slot[idx], "int32") if use_slots else idx
            w_idx = T.cast(out_slot[idx], "int32") if use_slots else idx
            if w_idx >= 0:
                if state_v_first:
                    T.copy(h_fragment, cp_h0[w_idx, bh, DV_start:DV_end, 0:DK])
                else:
                    T.copy(h_fragment, cp_h0[w_idx, bh, 0:DK, DV_start:DV_end])
            if state_v_first:
                T.copy(
                    ht_buffer[h_idx, bh, DV_start:DV_end, 0:DK],
                    h_shared,
                )
            else:
                T.copy(
                    ht_buffer[h_idx, bh, 0:DK, DV_start:DV_end],
                    h_shared,
                )
            T.copy(mt_buffer[m_idx, bh, 0:DK, 0:DK], m_shared)
            if fallback_mask[h_idx, bh]:
                T.copy(h_fragment, hd_shared)
            T.copy(h_shared, h_fragment)
            if fallback_mask[h_idx, bh]:
                if state_v_first:
                    if transpose_m:
                        precise_gemm(hd_shared, m_shared, h_fragment, gemm_scratch, block_DV, DK, False, False, False, False)
                    else:
                        precise_gemm(hd_shared, m_shared, h_fragment, gemm_scratch, block_DV, DK, False, True, False, False)
                else:
                    if transpose_m:
                        precise_gemm(m_shared, hd_shared, h_fragment, gemm_scratch, DK, block_DV, True, False, False, True)
                    else:
                        precise_gemm(m_shared, hd_shared, h_fragment, gemm_scratch, DK, block_DV, False, False, False, True)

        last_idx = seq_start_idx if reverse else seq_start_idx + num_iters - 1
        w_last = T.cast(out_slot[last_idx], "int32") if use_slots else last_idx
        if w_last >= 0:
            if state_v_first:
                T.copy(h_fragment, cp_h0[w_last, bh, DV_start:DV_end, 0:DK])
            else:
                T.copy(h_fragment, cp_h0[w_last, bh, 0:DK, DV_start:DV_end])

    # Without slots the sequence map doubles as the three unused pointers.
    if use_slots:
        slot_size = T.dynamic("slot_size")
        output_rows = T.dynamic("output_rows")
        seed_rows = T.dynamic("seed_rows")

        @T.prim_func
        def tilelang_correct_h0_kernel(
            raw_h0: T.Tensor([seed_rows, H, DK, DV], dtype=res_dtype),
            ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
            mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
            fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
            seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            h_slot: T.Tensor([slot_size], dtype=seqlen_dtype),
            m_slot: T.Tensor([slot_size], dtype=seqlen_dtype),
            out_slot: T.Tensor([slot_size], dtype=seqlen_dtype),
            cp_h0: T.Tensor([output_rows, H, DK, DV], dtype=res_dtype),
        ):
            with T.Kernel(
                T.ceildiv(DV, block_DV) * H * raw_batch_size,
                threads=256 if enable_aiu else 128,
            ) as (bbhv,):
                correct_body(
                    bbhv, raw_h0, ht_buffer, mt_buffer, fallback_mask,
                    seq_map_r2c, cp_h0, h_slot, m_slot, out_slot,
                )

    elif use_raw_h0:

        @T.prim_func
        def tilelang_correct_h0_kernel(
            raw_h0: T.Tensor(raw_state_shape, dtype=res_dtype),
            ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
            mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
            fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
            seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            cp_h0: T.Tensor(state_shape, dtype=res_dtype),
        ):
            with T.Kernel(
                T.ceildiv(DV, block_DV) * H * raw_batch_size,
                threads=256 if enable_aiu else 128,
            ) as (bbhv,):
                correct_body(
                    bbhv, raw_h0, ht_buffer, mt_buffer, fallback_mask,
                    seq_map_r2c, cp_h0, seq_map_r2c, seq_map_r2c, seq_map_r2c,
                )

    else:

        @T.prim_func
        def tilelang_correct_h0_kernel(
            ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
            mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
            fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
            seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            cp_h0: T.Tensor(state_shape, dtype=res_dtype),
        ):
            with T.Kernel(
                T.ceildiv(DV, block_DV) * H * raw_batch_size,
                threads=256 if enable_aiu else 128,
            ) as (bbhv,):
                correct_body(
                    bbhv, cp_h0, ht_buffer, mt_buffer, fallback_mask,
                    seq_map_r2c, cp_h0, seq_map_r2c, seq_map_r2c, seq_map_r2c,
                )

    @T.macro
    def aggregate_body(
        bb,
        bh,
        bv,
        seq_start_idx,
        seq_end_idx,
        num_iters,
        ht_buffer,
        mt_buffer,
        fallback_mask,
        h_card,
        m_card,
        h_fragment,
    ):
        # Card-level scan for inter+intra CP: unlike the intra body it consumes every
        # chunk of the card range, so h_fragment exits with the card state and
        # mrun_shared with the M product over that range.
        h_shared = T.alloc_shared(
            (block_DV, DK) if state_v_first else (DK, block_DV),
            dtype=h_buffer_dtype,
        )
        hd_shared = T.alloc_shared(
            (block_DV, DK) if state_v_first else (DK, block_DV),
            dtype=accum_dtype,
        )
        m_shared = T.alloc_shared((DK, DK), dtype=m_buffer_dtype)
        mrun_shared = T.alloc_shared((DK, DK), dtype=accum_dtype)
        mrun_frag = T.alloc_fragment((DK, DK), dtype=accum_dtype)
        gemm_scratch = (
            T.alloc_shared((DK, 32), "bfloat16"),
            T.alloc_shared((DK, 32), "bfloat16"),
            T.alloc_shared((DK, 32), "bfloat16"),
            T.alloc_shared((DK, 32), "bfloat16"),
        )

        DV_start = bv * block_DV
        DV_end = (bv + 1) * block_DV

        if compute_m and bv == 0:
            for i, j in T.Parallel(DK, DK):  # M_running := identity
                if i == j:
                    mrun_frag[i, j] = 1.0
                else:
                    mrun_frag[i, j] = 0.0
            T.copy(mrun_frag, mrun_shared)

        # Serial scan: the compute_m branch writes mrun_shared inside the loop,
        # and pipelining that loop-carried buffer miscompiles the h update.
        for i_s in T.serial(num_iters):
            idx = seq_start_idx + num_iters - 1 - i_s if reverse else seq_start_idx + i_s
            if state_v_first:
                T.copy(
                    ht_buffer[idx, bh, DV_start:DV_end, 0:DK],
                    h_shared,
                )
            else:
                T.copy(
                    ht_buffer[idx, bh, 0:DK, DV_start:DV_end],
                    h_shared,
                )
            T.copy(mt_buffer[idx, bh, 0:DK, 0:DK], m_shared)
            if fallback_mask[idx, bh]:
                T.copy(h_fragment, hd_shared)
            T.copy(h_shared, h_fragment)
            if fallback_mask[idx, bh]:
                if state_v_first:
                    if transpose_m:
                        precise_gemm(hd_shared, m_shared, h_fragment, gemm_scratch, block_DV, DK, False, False, False, False)
                    else:
                        precise_gemm(hd_shared, m_shared, h_fragment, gemm_scratch, block_DV, DK, False, True, False, False)
                else:
                    if transpose_m:
                        precise_gemm(m_shared, hd_shared, h_fragment, gemm_scratch, DK, block_DV, True, False, False, True)
                    else:
                        precise_gemm(m_shared, hd_shared, h_fragment, gemm_scratch, DK, block_DV, False, False, False, True)
            if compute_m and bv == 0:
                if fallback_mask[idx, bh]:
                    precise_gemm(m_shared, mrun_shared, mrun_frag, gemm_scratch, DK, DK, False, False, True, True)
                    T.copy(mrun_frag, mrun_shared)
                else:
                    T.clear(mrun_shared)

            T.sync_threads()

        if state_v_first:
            T.copy(
                h_fragment,
                h_card[bb, bh, DV_start:DV_end, 0:DK],
            )
        else:
            T.copy(
                h_fragment,
                h_card[bb, bh, 0:DK, DV_start:DV_end],
            )
        if compute_m and bv == 0:
            T.copy(mrun_shared, m_card[bb, bh, 0:DK, 0:DK])

    if store_inter_h:
        # The raw_h0 slot is always present (ignored when use_raw_h0 is False), and
        # m_card is only read under compute_m, so h_card doubles as its placeholder.
        if compute_m:

            @T.prim_func
            def aggregate_card_state_kernel(
                raw_h0: T.Tensor(raw_state_shape, dtype=res_dtype),
                ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
                mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
                fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
                seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
                h_card: T.Tensor(raw_state_shape, dtype=res_dtype),
                m_card: T.Tensor([raw_batch_size, H, DK, DK], dtype=res_dtype),
            ):
                with T.Kernel(
                    T.ceildiv(DV, block_DV) * H * raw_batch_size,
                    threads=256 if enable_aiu else 128,
                ) as (bbhv):
                    bbh, bv = (
                        bbhv // T.ceildiv(DV, block_DV),
                        bbhv % T.ceildiv(DV, block_DV),
                    )
                    bb, bh = bbh // H, bbh % H

                    seq_start_idx = T.alloc_var("int32")
                    seq_end_idx = T.alloc_var("int32")
                    num_iters = T.alloc_var("int32")
                    seq_start_idx = seq_map_r2c[bb]
                    seq_end_idx = seq_map_r2c[bb + 1]
                    num_iters = seq_end_idx - seq_start_idx

                    h_fragment = T.alloc_fragment(
                        (block_DV, DK) if state_v_first else (DK, block_DV),
                        dtype=accum_dtype,
                    )
                    if use_raw_h0:
                        if state_v_first:
                            T.copy(
                                raw_h0[bb, bh, bv * block_DV : (bv + 1) * block_DV, 0:DK],
                                h_fragment,
                            )
                        else:
                            T.copy(
                                raw_h0[bb, bh, 0:DK, bv * block_DV : (bv + 1) * block_DV],
                                h_fragment,
                            )
                    else:
                        T.clear(h_fragment)

                    aggregate_body(
                        bb,
                        bh,
                        bv,
                        seq_start_idx,
                        seq_end_idx,
                        num_iters,
                        ht_buffer,
                        mt_buffer,
                        fallback_mask,
                        h_card,
                        m_card,
                        h_fragment,
                    )

        else:

            @T.prim_func
            def aggregate_card_state_kernel(
                raw_h0: T.Tensor(raw_state_shape, dtype=res_dtype),
                ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
                mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
                fallback_mask: T.Tensor([cp_batch_size, H], dtype=mask_dtype),
                seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
                h_card: T.Tensor(raw_state_shape, dtype=res_dtype),
            ):
                with T.Kernel(
                    T.ceildiv(DV, block_DV) * H * raw_batch_size,
                    threads=256 if enable_aiu else 128,
                ) as (bbhv):
                    bbh, bv = (
                        bbhv // T.ceildiv(DV, block_DV),
                        bbhv % T.ceildiv(DV, block_DV),
                    )
                    bb, bh = bbh // H, bbh % H

                    seq_start_idx = T.alloc_var("int32")
                    seq_end_idx = T.alloc_var("int32")
                    num_iters = T.alloc_var("int32")
                    seq_start_idx = seq_map_r2c[bb]
                    seq_end_idx = seq_map_r2c[bb + 1]
                    num_iters = seq_end_idx - seq_start_idx

                    h_fragment = T.alloc_fragment(
                        (block_DV, DK) if state_v_first else (DK, block_DV),
                        dtype=accum_dtype,
                    )
                    if use_raw_h0:
                        if state_v_first:
                            T.copy(
                                raw_h0[bb, bh, bv * block_DV : (bv + 1) * block_DV, 0:DK],
                                h_fragment,
                            )
                        else:
                            T.copy(
                                raw_h0[bb, bh, 0:DK, bv * block_DV : (bv + 1) * block_DV],
                                h_fragment,
                            )
                    else:
                        T.clear(h_fragment)

                    aggregate_body(
                        bb,
                        bh,
                        bv,
                        seq_start_idx,
                        seq_end_idx,
                        num_iters,
                        ht_buffer,
                        mt_buffer,
                        fallback_mask,
                        h_card,
                        h_card,
                        h_fragment,
                    )

        kernel = aggregate_card_state_kernel
    else:
        kernel = tilelang_correct_h0_kernel

    if enable_aiu:
        return kernel.with_attr(
            "tilelang_pass_configs", {"tl.disable_aiu_lower": False},
        )
    return kernel


def _correct_states(
    raw_state: torch.Tensor | None,
    h_buffer: torch.Tensor,
    m_buffer: torch.Tensor,
    fallback_mask: torch.Tensor | None,
    seq_map_r2c: torch.Tensor,
    state_v_first: bool,
    reverse: bool,
    *,
    h_slot: torch.Tensor | None,
    m_slot: torch.Tensor | None,
    out_slot: torch.Tensor | None,
    is_zigzag: bool,
):
    n_rows, num_heads, dim_2, dim_3 = h_buffer.shape
    if state_v_first:
        v_head_dim, k_head_dim = dim_2, dim_3
    else:
        k_head_dim, v_head_dim = dim_2, dim_3
    assert k_head_dim == v_head_dim == 128
    assert m_buffer.shape == (n_rows, num_heads, k_head_dim, k_head_dim)

    slots = (h_slot, m_slot, out_slot)
    use_slots = any(slot is not None for slot in slots)
    if use_slots:
        if not all(slot is not None for slot in slots):
            raise ValueError("h_slot, m_slot and out_slot must be supplied together")
        for slot in slots:
            assert slot.ndim == 1 and slot.shape == h_slot.shape
            assert slot.dtype == seq_map_r2c.dtype and slot.device == h_buffer.device
        # Zigzag owns two chunks per document; ordinary inter-CP needs one boundary.
        output_rows = 2 * (seq_map_r2c.numel() - 1) if is_zigzag else 1
    else:
        output_rows = n_rows

    if (use_slots and raw_state is None and fallback_mask is None
            and not state_v_first and h_buffer.dtype == m_buffer.dtype == torch.float32
            and all(t.is_contiguous() for t in (h_buffer, m_buffer, seq_map_r2c, *slots))):
        try:
            from .slot_scan import scan_slots
        except ModuleNotFoundError as exc:
            if exc.name != "triton":
                raise
        else:
            out = scan_slots(h_buffer, m_buffer, seq_map_r2c, *slots, output_rows, reverse)
            return out if is_zigzag else out[0]

    # Masks address physical h rows, including when h and M share a packed buffer.
    if fallback_mask is None:
        fallback_mask = torch.ones(
            (n_rows, num_heads), dtype=torch.bool, device=h_buffer.device,
        )
    else:
        assert fallback_mask.shape == (n_rows, num_heads)

    use_raw_h0 = raw_state is not None
    res_dtype = raw_state.dtype if use_raw_h0 else torch.float32
    kernel = tilelang_correct_h0(
        enable_aiu=reverse and should_enable_aiu(tilelang_correct_h0),
        H=num_heads,
        DK=k_head_dim,
        DV=v_head_dim,
        res_dtype=res_dtype,
        accum_dtype="float32",
        h_buffer_dtype=h_buffer.dtype,
        m_buffer_dtype=m_buffer.dtype,
        seqlen_dtype=seq_map_r2c.dtype,
        mask_dtype=fallback_mask.dtype,
        use_raw_h0=use_raw_h0,
        state_v_first=state_v_first,
        reverse=reverse,
        transpose_m=reverse,
        use_slots=use_slots,
    )
    out = torch.empty(
        (output_rows, num_heads, dim_2, dim_3),
        dtype=res_dtype, device=h_buffer.device,
    )
    args = [h_buffer, m_buffer, fallback_mask, seq_map_r2c]
    if use_slots:
        args.extend(slots)
    args.append(out)
    if use_raw_h0 or use_slots:
        # The slot kernel ignores the seed when use_raw_h0 is false.
        args.insert(0, raw_state if use_raw_h0 else out)
    kernel(*args)
    return out[0] if use_slots and not is_zigzag else out


def correct_initial_states(
    raw_h0: torch.Tensor | None,  # [raw_batch_size, H, K, V] (or [.., V, K])
    ht_buffer: torch.Tensor,  # [cp_batch_size, H, K, V] (or [.., V, K])
    mt_buffer: torch.Tensor,  # [cp_batch_size, H, K, K]
    fallback_mask: torch.Tensor | None,  # [cp_batch_size, H]; None means all True
    seq_map_r2c: torch.Tensor,  # [raw_batch_size + 1]
    state_v_first: bool = False,
    *,
    h_slot: torch.Tensor | None = None,
    m_slot: torch.Tensor | None = None,
    out_slot: torch.Tensor | None = None,
    is_zigzag: bool = False,
):
    """Forward correction in sequence order, optionally through slot maps.

    Supply all three maps together for indirect addressing. seq_map_r2c then
    partitions logical scan positions; h_slot/m_slot map each position to a
    physical input row, and out_slot maps it to an output row (-1 skips the write).
    Slot scans return one boundary state without a batch dimension, or a batch
    of two states per document when is_zigzag=True. Without slots, every input
    row has an output row and the batch dimension is retained.
    Maps share seq_map_r2c's dtype. fallback_mask always addresses physical h rows.
    Every output row must be mapped exactly once.
    """
    return _correct_states(
        raw_h0, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c,
        state_v_first=state_v_first, reverse=False,
        h_slot=h_slot, m_slot=m_slot, out_slot=out_slot, is_zigzag=is_zigzag,
    )


def correct_terminal_states(
    raw_dht: torch.Tensor | None,  # [raw_batch_size, H, K, V] (or [.., V, K])
    dht_buffer: torch.Tensor,  # [cp_batch_size, H, K, V] (or [.., V, K])
    mt_buffer: torch.Tensor,  # [cp_batch_size, H, K, K]
    fallback_mask: torch.Tensor | None,  # [cp_batch_size, H]; None means all True
    seq_map_r2c: torch.Tensor,  # [raw_batch_size + 1]
    state_v_first: bool = False,
    *,
    h_slot: torch.Tensor | None = None,
    m_slot: torch.Tensor | None = None,
    out_slot: torch.Tensor | None = None,
    is_zigzag: bool = False,
):
    """Reverse correction with transposed M; slots follow correct_initial_states."""
    return _correct_states(
        raw_dht, dht_buffer, mt_buffer, fallback_mask, seq_map_r2c,
        state_v_first=state_v_first, reverse=True,
        h_slot=h_slot, m_slot=m_slot, out_slot=out_slot, is_zigzag=is_zigzag,
    )


# ---------------------------------------------------------------------------
# card-level (h, M) aggregation for inter+intra CP
# ---------------------------------------------------------------------------
def aggregate_card_state(
    ht_buffer: torch.Tensor,  # [cp_batch_size, H, K, V] (or [.., V, K])
    mt_buffer: torch.Tensor,  # [cp_batch_size, H, K, K]
    fallback_mask: torch.Tensor,  # [cp_batch_size, H]
    seq_map_r2c: torch.Tensor,  # [raw_batch_size + 1]
    raw_h0: torch.Tensor | None = None,  # [raw_batch_size, H, K, V] (or [.., V, K])
    state_v_first: bool = False,
    reverse: bool = False,
    transpose_m: bool = False,
    compute_m: bool = True,
):
    """Collapse this card's per-chunk (h, M) into the per-seq card state / M product."""
    raw_batch_size = seq_map_r2c.shape[0] - 1
    _, num_heads, dim_2, dim_3 = ht_buffer.shape
    if state_v_first:
        v_head_dim, k_head_dim = dim_2, dim_3
    else:
        k_head_dim, v_head_dim = dim_2, dim_3
    assert k_head_dim == v_head_dim == 128

    res_dtype = ht_buffer.dtype
    use_raw_h0 = raw_h0 is not None
    if use_raw_h0:
        raw_h0 = raw_h0.to(res_dtype)

    state_kernel = tilelang_correct_h0(
        H=num_heads,
        DK=k_head_dim,
        DV=v_head_dim,
        res_dtype=res_dtype,
        accum_dtype="float32",
        h_buffer_dtype=ht_buffer.dtype,
        m_buffer_dtype=mt_buffer.dtype,
        seqlen_dtype=seq_map_r2c.dtype,
        mask_dtype=fallback_mask.dtype,
        use_raw_h0=use_raw_h0,
        state_v_first=state_v_first,
        reverse=reverse,
        transpose_m=transpose_m,
        store_intra_h0=False,
        store_inter_h=True,
        compute_m=compute_m,
        enable_aiu=should_enable_aiu(tilelang_correct_h0),
    )
    raw_state_shape = (
        (raw_batch_size, num_heads, v_head_dim, k_head_dim)
        if state_v_first
        else (raw_batch_size, num_heads, k_head_dim, v_head_dim)
    )
    h_card = torch.empty(raw_state_shape, dtype=res_dtype, device=ht_buffer.device)
    if not use_raw_h0:
        # Unused seed slot: the kernel clears h_fragment instead of reading it.
        raw_h0 = torch.empty(raw_state_shape, dtype=res_dtype, device=ht_buffer.device)
    if compute_m:
        m_card = torch.empty(
            (raw_batch_size, num_heads, k_head_dim, k_head_dim),
            dtype=res_dtype,
            device=mt_buffer.device,
        )
        state_kernel(raw_h0, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c, h_card, m_card)
        return h_card, m_card

    state_kernel(raw_h0, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c, h_card)
    return h_card, None
