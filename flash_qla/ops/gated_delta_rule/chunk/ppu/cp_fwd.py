# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
#
# CP preprocessing kernels for ppu (PPU M890P). Ported from the FlashQLA
# hopper cp_fwd (plain T.copy / T.Pipelined, no TMA / warp-specialization)
# with two interface adaptations to match the FLAV2 dispatcher:
#   - get_warmup_chunks_bidi accepts seq_map_r2c / force_inter_boundaries;
#   - tilelang_correct_h0 takes separate h/m buffer dtypes (the bwd scan
#     buffers are fp32 dh + bf16 M in production).

import os
from functools import lru_cache

import tilelang
import tilelang.language as T
import torch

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


# Applies only to contiguous, unmasked, zero-seed FP32 inter-CP slots.
SLOT_PRECISION = os.environ.get("FLASH_QLA_PPU_SLOT_PRECISION", "fp32").lower()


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
    precision: str | None = None,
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

    # Only the contiguous, zero-seed FP32 slot path omits the mask.
    register_scan = use_slots and mask_dtype is None
    if precision is None:
        precision = SLOT_PRECISION if register_scan else "bf16x3"
    if not register_scan and precision != "bf16x3":
        raise ValueError("Precision selection requires the FP32 register slot path")
    if precision not in ("bf16x3", "tf32x3", "fp32"):
        raise ValueError(f"Unsupported slot precision: {precision}")
    use_bf16 = precision == "bf16x3"
    tf32 = precision == "tf32x3"
    operand = "bfloat16" if use_bf16 else "float32"
    mma_type = "bf16" if use_bf16 else ("tf32" if tf32 else "fp32")
    mma_shape = "m16n16k16" if use_bf16 else "m16n16k8"
    stride = 8 if use_bf16 else 4
    # Fit both split operands or one full-width FP32 state in shared memory.
    tiles = 8 if precision == "fp32" else 4
    if register_scan:
        assert DK == DV == 128 and not state_v_first and not use_raw_h0
        assert h_buffer_dtype == m_buffer_dtype == res_dtype == torch.float32
        assert reverse == transpose_m and not enable_aiu
        assert store_intra_h0 and not store_inter_h and not compute_m

    @T.macro
    def mma_panel(left, right, acc, tile):
        for k in T.unroll(2):
            T.ptx_mma(
                "float32",
                mma_shape,
                "row",
                "col",
                mma_type,
                mma_type,
                "fp32",
                left.data,
                k * stride,
                right.data,
                k * stride,
                acc.data,
                tile * 8,
                T.bool(False),
            )

    @T.macro
    def split_tf32(x, high, low, q):
        # Round finite inputs to TF32 (nearest, ties away from zero) before
        # subtracting the high part. MMA alone cannot form the residual.
        bits = T.reinterpret(x, dtype="uint32")
        high[q] = T.reinterpret((bits + T.uint32(4096)) & T.uint32(0xffffe000), dtype="float32")
        rem = T.reinterpret(x - high[q], dtype="uint32")
        low[q] = T.reinterpret((rem + T.uint32(4096)) & T.uint32(0xffffe000), dtype="float32")

    @T.macro
    def register_body(pid, doc, h, m, seq, h_slot, m_slot, out_slot, out):
        tid = T.get_thread_binding()
        warp = tid // 32
        lane = tid % 32
        head = pid // (8 // tiles)
        v = pid % (8 // tiles) * tiles * 16
        start = T.cast(seq[doc], "int32")
        end = T.cast(seq[doc + 1], "int32")
        count = T.alloc_var("int32")
        count = end - start
        first = end - 1 if reverse else start
        step = -1 if reverse else 1
        # Exclusive scan: the last requested output needs only the
        # preceding updates, including in the reverse direction.
        while count > 1 and out_slot[first + step * (count - 1)] < 0:
            count = count - 1
        # Accumulate S transposed. The K=8 MMA needs a different lane layout
        # from BF16, so exchange the FP32 state before reading A fragments.
        state = T.alloc_local((tiles * 8,), "float32")
        ah = T.alloc_local((tiles * 8,), operand)
        al = T.alloc_local((tiles * 8,), operand)
        exchange = T.alloc_shared((tiles, 2 if use_bf16 or tf32 else 1, 8, 32, 8), operand)
        bh = T.alloc_local((2 * stride,), operand)
        bl = T.alloc_local((2 * stride,), operand)
        hi = T.alloc_local((2 * stride,), operand)
        lo = T.alloc_local((2 * stride,), operand)
        if count > 0:
            for u in T.unroll(tiles):
                for j in T.unroll(8):
                    r = v + u * 16 + lane // 4 + j // 2 % 2 * 8
                    c = warp * 16 + lane % 4 * 2 + j % 2 + j // 4 * 8
                    state[u * 8 + j] = h[h_slot[first], head, c, r]
                    if out_slot[first] >= 0:
                        out[out_slot[first], head, c, r] = 0.0
            for i in T.serial(1, count - 1):
                pos = first + step * i
                if use_bf16:
                    for u in T.unroll(tiles):
                        for j in T.unroll(8):
                            x = state[u * 8 + j]
                            ah[u * 8 + j] = T.cast(x, "bfloat16")
                            al[u * 8 + j] = T.cast(
                                x - T.cast(ah[u * 8 + j], "float32"), "bfloat16"
                            )
                T.sync_threads()
                for u in T.unroll(tiles):
                    if use_bf16:
                        for j in T.vectorized(8):
                            exchange[u, 0, warp, lane, j] = ah[u * 8 + j]
                            exchange[u, 1, warp, lane, j] = al[u * 8 + j]
                    else:
                        for j in T.unroll(8):
                            # Scatter C fragments into 32-lane rows for conflict-free
                            # K=8 A loads by each of the eight consumer warps.
                            dst = (
                                (j // 2 * 2 + lane % 4 // 2) * 32
                                + lane // 4 * 4 + lane % 2 * 2 + j % 2
                            )
                            if tf32:
                                split_tf32(state[u * 8 + j], ah, al, u * 8 + j)
                                exchange[u, 0, warp, dst // 8, dst % 8] = ah[u * 8 + j]
                                exchange[u, 1, warp, dst // 8, dst % 8] = al[u * 8 + j]
                            else:
                                exchange[u, 0, warp, dst // 8, dst % 8] = state[u * 8 + j]
                    for j in T.unroll(8):
                        r = v + u * 16 + lane // 4 + j // 2 % 2 * 8
                        c = warp * 16 + lane % 4 * 2 + j % 2 + j // 4 * 8
                        if out_slot[pos] >= 0:
                            out[out_slot[pos], head, c, r] = state[u * 8 + j]
                        state[u * 8 + j] = h[h_slot[pos], head, c, r]
                T.sync_threads()
                if use_bf16:
                    # Compute S^T M^T (reverse: S^T M). Preserve the original
                    # 32-wide panel order and BF16 products: M_hi*S_lo,
                    # M_lo*S_hi, M_hi*S_hi. Each product takes two K=16 MMAs.
                    for p in T.unroll(4):
                        for q in T.unroll(16):
                            r = warp * 16 + lane // 4 + q // 4 % 2 * 8
                            c = (
                                p * 32
                                + q // 8 * 16
                                + lane % 4 * 2
                                + q % 2
                                + q // 2 % 2 * 8
                            )
                            b = (
                                m[m_slot[pos], head, c, r]
                                if reverse
                                else m[m_slot[pos], head, r, c]
                            )
                            bh[q] = T.cast(b, "bfloat16")
                            bl[q] = T.cast(b - T.cast(bh[q], "float32"), "bfloat16")
                        for u in T.unroll(tiles):
                            for pair in T.unroll(2):
                                for z in T.vectorized(8):
                                    q = pair * 8 + z
                                    hi[q] = exchange[u, 0, p * 2 + q // 8, lane, q % 8]
                                    lo[q] = exchange[u, 1, p * 2 + q // 8, lane, q % 8]
                            mma_panel(lo, bh, state, u)
                            mma_panel(hi, bl, state, u)
                            mma_panel(hi, bh, state, u)
                else:
                    for p in T.unroll(8):
                        for q in T.unroll(8):
                            r = warp * 16 + lane // 4 + q // 2 % 2 * 8
                            c = p * 16 + lane % 4 + q % 2 * 4 + q // 4 * 8
                            b = (
                                m[m_slot[pos], head, c, r]
                                if reverse
                                else m[m_slot[pos], head, r, c]
                            )
                            if tf32:
                                split_tf32(b, bh, bl, q)
                            else:
                                bh[q] = b
                        for u in T.unroll(tiles):
                            for q in T.unroll(8):
                                idx = (q // 4 * 4 + q % 2 * 2 + q // 2 % 2) * 32 + lane
                                hi[q] = exchange[u, 0, p, idx // 8, idx % 8]
                                if tf32:
                                    lo[q] = exchange[u, 1, p, idx // 8, idx % 8]
                            if tf32:
                                mma_panel(lo, bh, state, u)
                                mma_panel(hi, bl, state, u)
                            mma_panel(hi, bh, state, u)
            last = first + step * (count - 1)
            if count > 1 and out_slot[last] >= 0:
                for u in T.unroll(tiles):
                    for j in T.unroll(8):
                        r = v + u * 16 + lane // 4 + j // 2 % 2 * 8
                        c = warp * 16 + lane % 4 * 2 + j % 2 + j // 4 * 8
                        out[out_slot[last], head, c, r] = state[u * 8 + j]

    # Without slots the sequence map doubles as the three unused pointers.
    if use_slots:
        slot_size = T.dynamic("slot_size")
        output_rows = T.dynamic("output_rows")
        seed_rows = T.dynamic("seed_rows")

        mask_shape = [slot_size] if register_scan else [cp_batch_size, H]
        mask_type = seqlen_dtype if register_scan else mask_dtype
        # Keep the generic grid flattened so document counts can exceed grid.y.
        grid_x = H * (8 // tiles) if register_scan else H * T.ceildiv(DV, block_DV) * raw_batch_size
        grid_y = raw_batch_size if register_scan else 1

        @T.prim_func
        def tilelang_correct_h0_kernel(
            raw_h0: T.Tensor([seed_rows, H, DK, DV], dtype=res_dtype),
            ht_buffer: T.Tensor(state_shape, dtype=h_buffer_dtype),
            mt_buffer: T.Tensor([cp_batch_size, H, DK, DK], dtype=m_buffer_dtype),
            fallback_mask: T.Tensor(mask_shape, dtype=mask_type),
            seq_map_r2c: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
            h_slot: T.Tensor([slot_size], dtype=seqlen_dtype),
            m_slot: T.Tensor([slot_size], dtype=seqlen_dtype),
            out_slot: T.Tensor([slot_size], dtype=seqlen_dtype),
            cp_h0: T.Tensor([output_rows, H, DK, DV], dtype=res_dtype),
        ):
            with T.Kernel(
                grid_x, grid_y,
                threads=256 if register_scan or enable_aiu else 128,
            ) as (pid, doc):
                if register_scan:
                    register_body(
                        pid, doc, ht_buffer, mt_buffer, seq_map_r2c,
                        h_slot, m_slot, out_slot, cp_h0,
                    )
                else:
                    correct_body(
                        pid, raw_h0, ht_buffer, mt_buffer, fallback_mask,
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

    if register_scan:
        # CP supplies valid input slots and register_body guards negative outputs.
        return kernel.with_attr(
            "tilelang_pass_configs", {"tl.disable_safe_memory_legalize": True},
        )
    if enable_aiu:
        return kernel.with_attr(
            "tilelang_pass_configs", {"tl.disable_aiu_lower": False},
        )
    return kernel


@lru_cache(maxsize=64)
def _cached_slot_correction(device, heads, dtype, reverse, precision):
    # Keep compiled launchers per device. Re-entering JIT dispatch is
    # measurable on short inter-CP scans.
    return tilelang_correct_h0(
        H=heads, DK=128, DV=128, res_dtype=torch.float32, accum_dtype="float32",
        h_buffer_dtype=torch.float32, m_buffer_dtype=torch.float32,
        seqlen_dtype=dtype, mask_dtype=None, use_raw_h0=False, state_v_first=False,
        reverse=reverse, transpose_m=reverse, use_slots=True, precision=precision,
    )


def scan_slots(h, m, seq_map, h_slot, m_slot, out_slot, output_rows, reverse):
    kernel = _cached_slot_correction(
        h.device, h.shape[1], seq_map.dtype, reverse, SLOT_PRECISION,
    )
    out = h.new_empty((output_rows, *h.shape[1:]))
    # Alias existing buffers for the unused seed and mask arguments.
    kernel(out, h, m, h_slot, seq_map, h_slot, m_slot, out_slot, out)
    return out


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

    use_slots = h_slot is not None or m_slot is not None or out_slot is not None
    if use_slots:
        if h_slot is None or m_slot is None or out_slot is None:
            raise ValueError("h_slot, m_slot and out_slot must be supplied together")
        assert h_slot.ndim == 1 and h_slot.shape == m_slot.shape == out_slot.shape
        assert h_slot.dtype == m_slot.dtype == out_slot.dtype == seq_map_r2c.dtype
        assert h_slot.device == m_slot.device == out_slot.device == h_buffer.device
        # Zigzag owns two chunks per document; ordinary inter-CP needs one boundary.
        output_rows = 2 * (seq_map_r2c.numel() - 1) if is_zigzag else 1
    else:
        output_rows = n_rows

    if (use_slots and raw_state is None and fallback_mask is None
            and not state_v_first and h_buffer.dtype == m_buffer.dtype == torch.float32
            and h_buffer.is_contiguous() and m_buffer.is_contiguous() and seq_map_r2c.is_contiguous()
            and h_slot.is_contiguous() and m_slot.is_contiguous() and out_slot.is_contiguous()):
        out = scan_slots(h_buffer, m_buffer, seq_map_r2c, h_slot, m_slot, out_slot, output_rows, reverse)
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
        args.extend((h_slot, m_slot, out_slot))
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
