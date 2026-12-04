# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

# SM120 GVA-grouped HMMA blockwise triangular inverse for chunk_size=32.
#
# Key design choices for SM120 (chunk_size=32):
#   1. K-head group sharing: Under GVA (H > Hg, e.g. G = H // Hg in {2, 3, 4}),
#      K @ K^T depends only on the K head (bhg). Each CTA loads K and computes
#      the FP32 Gram matrix K @ K^T once, then assigns one warp per V head to
#      scale by beta and invert independently.
#   2. Single-warp hierarchical inverse (zero CTA barriers during solve):
#      Each warp owns a 32x32 matrix in its private SMEM slice. All 32 lanes
#      first invert the four 8x8 diagonal blocks in FP32 registers via width-8
#      warp shuffles, then merge 8->16 and 16->32 off-diagonal blocks using
#      FP16 m16n8k8 / m16n8k16 HMMA (same blockwise formula as hopper/blackwell:
#      X10 = -X11 @ L10 @ X00). Only intra-warp __syncwarp() is required.
#   3. Overlapped beta load & 128-bit coalesced output store: beta loads are
#      issued before waiting on the K async copy, and the final store stages 8
#      elements per thread in registers for vectorized 128-bit global stores.

from typing import Optional

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_indices


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def tilelang_kkt_solve(
    H,
    Hg,
    DK,
    chunk_size,
    accum_dtype,
    qkva_dtype,
    b_dtype,
    seqlen_dtype,
    is_varlen,
):
    assert DK in (64, 128)
    assert chunk_size == 32
    assert accum_dtype == "float32"

    # Group up to 4 V heads that share the same K head into one CTA (1 warp/head).
    G = H // Hg
    G_PER_CTA = 4 if G % 4 == 0 else (3 if G % 3 == 0 else (2 if G % 2 == 0 else 1))
    NUM_SUBGROUPS = G // G_PER_CTA
    THREADS = 128 if G_PER_CTA >= 3 else (64 if G_PER_CTA == 2 else 32)

    data_batch_size = T.dynamic("data_batch_size")
    real_batch_size = T.dynamic("real_batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    k_shape = (data_batch_size, num_tokens, Hg, DK)
    a_shape = (data_batch_size, num_tokens, H, chunk_size)
    b_shape = (data_batch_size, num_tokens, H)

    @T.macro
    def warp_merge_blocks(a_shared, w, block_N, block_idx):
        # Single-warp blockwise merge: [D0, 0; L10, D1]^-1 has X10 = -X11 @ L10 @ X00.
        # Diagonal blocks in a_shared[w] already hold X00 and X11.
        lane_idx = T.get_thread_binding() % 32
        a_local = T.alloc_local((block_N // 2,), dtype="float16")
        b_local = T.alloc_local((block_N * block_N // 32,), dtype="float16")
        c_local = T.alloc_local((block_N // 2,), dtype=accum_dtype)

        # Load X11 in MMA A-operand lane/register layout.
        # For block_N=8, duplicate rows to fill the m16n8k8 instruction.
        for j_v in T.unroll(block_N // 2):
            j_s = (lane_idx // 4 + 8 * (j_v % 4 // 2)) % min(block_N, 16)
            j_t = lane_idx % 4 * 2 + j_v % 2 + 8 * (j_v // 4 % 2) + 16 * (j_v // 8)
            a_local[j_v] = a_shared[
                w,
                (2 * block_idx + 1) * block_N + j_s,
                (2 * block_idx + 1) * block_N + j_t,
            ]

        # Load L10 in MMA B-operand lane/register layout.
        for j_n in T.unroll(block_N // 8):
            for k_r in T.unroll(max(block_N // 16, 1)):
                for j_v in T.unroll(2 if block_N == 8 else 4):
                    j_s = lane_idx % 4 * 2 + j_v % 2 + 8 * (j_v // 2) + k_r * 16
                    j_t = lane_idx // 4 + j_n * 8
                    b_local[j_n * (block_N // 4) + k_r * 4 + j_v] = a_shared[
                        w,
                        (2 * block_idx + 1) * block_N + j_s,
                        2 * block_idx * block_N + j_t,
                    ]

        # First product: X11 @ L10.
        T.clear(c_local)
        for j_n in T.unroll(block_N // 8):
            for k_r in T.unroll(max(block_N // 16, 1)):
                T.ptx_mma(
                    "float32", "m16n8k8" if block_N == 8 else "m16n8k16",
                    "row", "col", "fp16", "fp16", "fp32",
                    a_local.data, k_r * 8,
                    b_local.data, j_n * (block_N // 4) + k_r * 4,
                    c_local.data, j_n * 4, T.bool(False),
                )

        # Accumulator layout matches the next A operand; negate/cast in registers.
        for j_v in T.unroll(block_N // 2):
            a_local[j_v] = -c_local[j_v]
        for j_n in T.unroll(block_N // 8):
            for k_r in T.unroll(max(block_N // 16, 1)):
                for j_v in T.unroll(2 if block_N == 8 else 4):
                    j_s = lane_idx % 4 * 2 + j_v % 2 + 8 * (j_v // 2) + k_r * 16
                    j_t = lane_idx // 4 + j_n * 8
                    b_local[j_n * (block_N // 4) + k_r * 4 + j_v] = a_shared[
                        w,
                        2 * block_idx * block_N + j_s,
                        2 * block_idx * block_N + j_t,
                    ]

        # Second product: -(X11 @ L10) @ X00.
        T.clear(c_local)
        for j_n in T.unroll(block_N // 8):
            for k_r in T.unroll(max(block_N // 16, 1)):
                T.ptx_mma(
                    "float32", "m16n8k8" if block_N == 8 else "m16n8k16",
                    "row", "col", "fp16", "fp16", "fp32",
                    a_local.data, k_r * 8,
                    b_local.data, j_n * (block_N // 4) + k_r * 4,
                    c_local.data, j_n * 4, T.bool(False),
                )

        # All lanes stay within one warp: finish reads of L10 before writing X10,
        # then publish X10 to the next merge stage or final store.
        T.call_extern("void", "__syncwarp")
        for j_v in T.unroll(block_N // 2):
            j_s = lane_idx // 4 + 8 * (j_v % 4 // 2)
            j_t = lane_idx % 4 * 2 + j_v % 2 + 8 * (j_v // 4)
            if j_s < block_N:
                a_shared[
                    w,
                    (2 * block_idx + 1) * block_N + j_s,
                    2 * block_idx * block_N + j_t,
                ] = c_local[j_v]
        T.call_extern("void", "__syncwarp")

    @T.macro
    def kernel_body(
        bb,
        bhg,
        bh_base,
        chunk_idx,
        seq_start_idx,
        seq_end_idx,
        k,
        b,
        a,
    ):
        left = seq_start_idx + chunk_idx * block_S
        right = left + block_S

        k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
        gram_frag = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
        gram_shared = T.alloc_shared((block_S, block_S + 1), dtype=accum_dtype)
        a_shared = T.alloc_shared((G_PER_CTA, block_S, block_S + 1), dtype=accum_dtype)
        a8i_row = T.alloc_local((8,), dtype=accum_dtype)
        a8i_scale = T.alloc_local((1,), dtype=accum_dtype)
        b_row = T.alloc_local((1,), dtype=accum_dtype)
        out_vec = T.alloc_local((8,), dtype=qkva_dtype)

        T.annotate_layout({
            gram_shared: tilelang.layout.make_linear_layout(gram_shared),
            a_shared: tilelang.layout.make_linear_layout(a_shared),
        })

        thread_idx = T.get_thread_binding()
        warp_idx = thread_idx // 32
        lane_idx = thread_idx % 32

        # 1. Load K once for all G_PER_CTA V heads; overlap beta loads with async copy.
        if right <= seq_end_idx:
            T.async_copy(k[bb, left:right, bhg, 0:DK], k_shared)
        else:
            for j_s, j_k in T.Parallel(block_S, DK):
                k_shared[j_s, j_k] = T.if_then_else(
                    left + j_s < seq_end_idx, k[bb, left + j_s, bhg, j_k], 0
                )

        if warp_idx < G_PER_CTA:
            bh_pre = bh_base + warp_idx
            b_row[0] = T.if_then_else(
                left + lane_idx < seq_end_idx, b[bb, left + lane_idx, bh_pre], 0.0
            )

        if right <= seq_end_idx:
            T.ptx_wait_group(0)

        # 2. Shared Gram matrix K @ K^T in FP32 accumulation.
        T.gemm(k_shared, k_shared, gram_frag, transpose_B=True, clear_accum=True)
        for j_s, j_t in T.Parallel(block_S, block_S):
            gram_shared[j_s, j_t] = gram_frag[j_s, j_t]
        T.sync_threads()

        # 3. One warp per V head: scale by beta, invert 8->16->32, store coalesced.
        if warp_idx < G_PER_CTA:
            bh = bh_base + warp_idx
            diag_base = (lane_idx // 8) * 8

            # Materialize L = I + StrictLower(diag(beta) @ K @ K^T) into a_shared[w],
            # keeping the 8x8 diagonal block directly in registers for elimination.
            for j_t in T.unroll(32):
                a_shared[warp_idx, lane_idx, j_t] = T.if_then_else(
                    lane_idx > j_t,
                    gram_shared[lane_idx, j_t] * b_row[0],
                    T.if_then_else(lane_idx == j_t, 1.0, 0.0),
                )
            for j_t in T.unroll(8):
                a8i_row[j_t] = T.if_then_else(
                    lane_idx > diag_base + j_t,
                    gram_shared[lane_idx, diag_base + j_t] * b_row[0],
                    T.if_then_else(lane_idx == diag_base + j_t, 1.0, 0.0),
                )

            # Invert the four 8x8 diagonal blocks in parallel (1 row per lane).
            # Keep shfl_sync outside the row predicate so all lanes participate.
            for k_s in T.unroll(7):
                a8i_scale[0] = -a8i_row[k_s]
                for j_t in T.unroll(k_s):
                    pivot_value = T.shfl_sync(a8i_row[j_t], k_s, width=8)
                    if lane_idx % 8 > k_s:
                        a8i_row[j_t] += a8i_scale[0] * pivot_value
                if lane_idx % 8 > k_s:
                    a8i_row[k_s] = a8i_scale[0]

            for j_t in T.unroll(8):
                a_shared[warp_idx, lane_idx, diag_base + j_t] = a8i_row[j_t]
            T.call_extern("void", "__syncwarp")

            # Hierarchical HMMA merges: 8 -> 16 -> 32.
            warp_merge_blocks(a_shared, warp_idx, 8, 0)
            warp_merge_blocks(a_shared, warp_idx, 8, 1)
            warp_merge_blocks(a_shared, warp_idx, 16, 0)

            # Register-staged 128-bit vectorized coalesced store (4 lanes/row x 8 elems).
            for r_step in T.unroll(4):
                r = r_step * 8 + lane_idx // 4
                c0 = (lane_idx % 4) * 8
                for j_v in T.unroll(8):
                    out_vec[j_v] = a_shared[warp_idx, r, c0 + j_v]
                if left + r < seq_end_idx:
                    for j_v in T.vectorized(8):
                        a[bb, left + r, bh, c0 + j_v] = out_vec[j_v]

    if is_varlen:

        @T.prim_func
        def tilelang_kkt_solve_kernel(
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            b: T.Tensor(b_shape, dtype=b_dtype),
            cu_seqlens: T.Tensor([real_batch_size + 1], dtype=seqlen_dtype),
            chunk_indices: T.Tensor([num_chunks, 2], dtype=seqlen_dtype),
            a: T.Tensor(a_shape, dtype=qkva_dtype),
        ):
            with T.Kernel(num_chunks * Hg * NUM_SUBGROUPS, threads=THREADS) as (bid,):
                sg_total = Hg * NUM_SUBGROUPS
                bc = bid // sg_total
                rem = bid % sg_total
                bhg = rem // NUM_SUBGROUPS
                sub = rem % NUM_SUBGROUPS
                bh_base = bhg * G + sub * G_PER_CTA

                bb = 0
                batch_idx = T.cast(chunk_indices[bc, 0], "int32")
                chunk_idx = T.cast(chunk_indices[bc, 1], "int32")
                seq_start_idx = T.cast(cu_seqlens[batch_idx], "int32")
                seq_end_idx = T.cast(cu_seqlens[batch_idx + 1], "int32")

                kernel_body(
                    bb, bhg, bh_base, chunk_idx, seq_start_idx, seq_end_idx, k, b, a
                )

    else:

        @T.prim_func
        def tilelang_kkt_solve_kernel(
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            b: T.Tensor(b_shape, dtype=b_dtype),
            a: T.Tensor(a_shape, dtype=qkva_dtype),
            num_chunks: T.int32,
        ):
            with T.Kernel(num_chunks * Hg * NUM_SUBGROUPS, threads=THREADS) as (bid,):
                sg_total = Hg * NUM_SUBGROUPS
                bc = bid // sg_total
                rem = bid % sg_total
                bhg = rem // NUM_SUBGROUPS
                sub = rem % NUM_SUBGROUPS
                bh_base = bhg * G + sub * G_PER_CTA

                bb = bc % data_batch_size
                chunk_idx = bc // data_batch_size
                seq_start_idx = 0
                seq_end_idx = num_tokens

                kernel_body(
                    bb, bhg, bh_base, chunk_idx, seq_start_idx, seq_end_idx, k, b, a
                )

    return tilelang_kkt_solve_kernel


def kkt_solve(
    k: torch.Tensor,
    b: torch.Tensor,
    chunk_size: int = 32,
    cu_seqlens: Optional[torch.LongTensor] = None,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H = b.shape
    assert K in (64, 128)
    assert chunk_size == 32
    assert num_tokens <= 2**31 - 1
    assert H % Hg == 0
    assert k.dtype in (torch.float16, torch.bfloat16)
    assert b.dtype in (torch.float32, k.dtype)

    if cu_seqlens is None:
        num_chunks = batch_size * tilelang.cdiv(num_tokens, chunk_size)
        seqlen_dtype = "int32"
        is_varlen = False
    else:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    a = torch.empty(
        (batch_size, num_tokens, H, chunk_size), dtype=k.dtype, device=k.device
    )
    tilelang_kkt_solve_kernel = tilelang_kkt_solve(
        H,
        Hg,
        K,
        chunk_size,
        qkva_dtype=k.dtype,
        b_dtype=b.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        is_varlen=is_varlen,
    )
    if is_varlen:
        tilelang_kkt_solve_kernel(k, b, cu_seqlens, chunk_indices, a)
    else:
        tilelang_kkt_solve_kernel(k, b, a, num_chunks)

    return a
