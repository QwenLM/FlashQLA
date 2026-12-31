# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from typing import Optional

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import compute_version, is_ppu, prepare_chunk_indices

from .utils import prefetch_scan_counts, prepare_scan_layout, should_enable_aiu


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
    enable_aiu=False,
    native_m16n16k16=True,
):
    data_batch_size = T.dynamic("data_batch_size")
    real_batch_size = T.dynamic("real_batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    k_shape = (data_batch_size, num_tokens, Hg, DK)
    a_shape = (data_batch_size, num_tokens, H, chunk_size)
    b_shape = (data_batch_size, num_tokens, H)

    @T.macro
    def kernel_body(
        bb,
        bc,
        bh,
        bhg,
        batch_idx,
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
        b_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
        a64_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)

        # fp32 workspace for register-shuffle diagonal elimination and MMA loads.
        a_shared = T.alloc_shared((block_S, block_S), dtype=accum_dtype)
        row_reg = T.alloc_local((16,), dtype=accum_dtype)
        scale_reg = T.alloc_local((1,), dtype=accum_dtype)
        # MMA operands must be fp16 to match the ptx_mma type below; using
        # qkva_dtype here misreads bf16 bits as fp16 on bf16 workloads.
        a_local = T.alloc_local((8,), dtype="float16")
        b_local = T.alloc_local((8,), dtype="float16")
        c_local = T.alloc_local((8,), dtype=accum_dtype)

        a32i0_shared = T.alloc_shared((32, 32), dtype=qkva_dtype)
        a32i1_shared = T.alloc_shared((32, 32), dtype=qkva_dtype)
        a32o_shared = T.alloc_shared((32, 32), dtype=qkva_dtype)
        a32o_fragment = T.alloc_fragment((32, 32), dtype=accum_dtype)

        T.annotate_layout(
            {
                a_shared: tilelang.layout.make_linear_layout(a_shared),
            }
        )
        thread_idx = T.get_thread_binding()

        # Load K
        if right <= seq_end_idx:
            T.copy(k[bb, left:right, bhg, 0:DK], k_shared)
        else:
            for j_s, j_k in T.Parallel(block_S, DK):
                if left + j_s < seq_end_idx:
                    k_shared[j_s, j_k] = k[bb, left + j_s, bhg, j_k]
                else:
                    k_shared[j_s, j_k] = 0

        # Load b
        if right <= seq_end_idx:
            for j_s in T.Parallel(block_S):
                b_shared[j_s] = b[bb, left + j_s, bh]
        else:
            for j_s in T.Parallel(block_S):
                if left + j_s < seq_end_idx:
                    b_shared[j_s] = b[bb, left + j_s, bh]
                else:
                    b_shared[j_s] = 0

        # A = K @ K^T
        if right <= seq_end_idx:
            T.ptx_wait_group(0)
        T.gemm(
            k_shared, k_shared, a64_fragment, transpose_B=True, clear_accum=True
        )

        # A = b * A
        for j_s, j_t in T.Parallel(block_S, block_S):
            a64_fragment[j_s, j_t] *= b_shared[j_s]

        # A = I + StrictLower(A)
        for j_s, j_t in T.Parallel(block_S, block_S):
            if j_s < j_t:
                a64_fragment[j_s, j_t] = 0
            elif j_s == j_t:
                a64_fragment[j_s, j_t] = 1

        # Publish the masked Gram matrix to the fp32 workspace.
        for j_s, j_t in T.Parallel(block_S, block_S):
            a_shared[j_s, j_t] = a64_fragment[j_s, j_t]
        T.sync_threads()

        # Diagonal 4x16x16 inverses: one row per thread, register shuffle
        # elimination (width=16 groups stay inside a warp). Shuffles execute
        # with all group lanes; only the row updates are predicated.
        if thread_idx < block_S:
            blk = thread_idx // 16
            row = thread_idx % 16
            for j_t in T.unroll(16):
                row_reg[j_t] = a_shared[blk * 16 + row, blk * 16 + j_t]
            # Column 0 is never hit by the pivot overwrite (k_s >= 1); negate
            # it here so the strict lower part carries the inverse sign.
            if row > 0:
                row_reg[0] = -row_reg[0]
            for k_s in T.unroll(1, 16):
                scale_reg[0] = -row_reg[k_s]
                for j_t in T.unroll(k_s):
                    pivot = T.shfl_sync(row_reg[j_t], k_s, width=16)
                    if row > k_s:
                        row_reg[j_t] += scale_reg[0] * pivot
                if row > k_s:
                    row_reg[k_s] = scale_reg[0]
            for j_t in T.unroll(16):
                a_shared[blk * 16 + row, blk * 16 + j_t] = row_reg[j_t]
        T.sync_threads()

        # First level 2x16x16: X10 = -(X11 @ L10) @ X00 via m16n16k16 MMA.
        # One warp per block pair; the accumulator layout doubles as the next
        # A operand, so the intermediate stays in registers (fp16 cast).
        # Non-PPU: m16n16k16 -> two m16n8k16 sharing A (offset 4 = 2nd N half).
        if thread_idx < 64:
            lane = thread_idx % 32
            pair = thread_idx // 32
            hi = (2 * pair + 1) * 16
            lo = 2 * pair * 16
            for j_v in T.unroll(8):
                j_s = (lane // 4 + 8 * (j_v % 4 // 2)) % 16
                j_t = lane % 4 * 2 + j_v % 2 + 8 * (j_v // 4 % 2)
                a_local[j_v] = a_shared[hi + j_s, hi + j_t]
            for j_n in T.unroll(2):
                for j_v in T.unroll(4):
                    j_s = lane % 4 * 2 + j_v % 2 + 8 * (j_v // 2)
                    j_t = lane // 4 + j_n * 8
                    b_local[j_n * 4 + j_v] = a_shared[hi + j_s, lo + j_t]
            T.clear(c_local)
            if native_m16n16k16:
                T.ptx_mma("float32", "m16n16k16", "row", "col",
                          "fp16", "fp16", "fp32",
                          a_local.data, 0, b_local.data, 0,
                          c_local.data, 0, T.bool(False))
            else:
                T.ptx_mma("float32", "m16n8k16", "row", "col",
                          "fp16", "fp16", "fp32",
                          a_local.data, 0, b_local.data, 0,
                          c_local.data, 0, T.bool(False))
                T.ptx_mma("float32", "m16n8k16", "row", "col",
                          "fp16", "fp16", "fp32",
                          a_local.data, 0, b_local.data, 4,
                          c_local.data, 4, T.bool(False))
            for j_v in T.unroll(8):
                a_local[j_v] = -c_local[j_v]
            for j_n in T.unroll(2):
                for j_v in T.unroll(4):
                    j_s = lane % 4 * 2 + j_v % 2 + 8 * (j_v // 2)
                    j_t = lane // 4 + j_n * 8
                    b_local[j_n * 4 + j_v] = a_shared[lo + j_s, lo + j_t]
            T.clear(c_local)
            if native_m16n16k16:
                T.ptx_mma("float32", "m16n16k16", "row", "col",
                          "fp16", "fp16", "fp32",
                          a_local.data, 0, b_local.data, 0,
                          c_local.data, 0, T.bool(False))
            else:
                T.ptx_mma("float32", "m16n8k16", "row", "col",
                          "fp16", "fp16", "fp32",
                          a_local.data, 0, b_local.data, 0,
                          c_local.data, 0, T.bool(False))
                T.ptx_mma("float32", "m16n8k16", "row", "col",
                          "fp16", "fp16", "fp32",
                          a_local.data, 0, b_local.data, 4,
                          c_local.data, 4, T.bool(False))
            for j_n in T.unroll(2):
                for j_v in T.unroll(4):
                    j_s = lane // 4 + 8 * (j_v % 4 // 2)
                    j_t = lane % 4 * 2 + j_v % 2 + 8 * (j_v // 4) + j_n * 8
                    a_shared[hi + j_s, lo + j_t] = c_local[j_n * 4 + j_v]
        T.sync_threads()

        # Second level 1x32x32 on fp16 tensor cores (fp32 accumulation).
        # Diagonal 32x32 blocks of a_shared already hold [X00,0;X10,X11].
        for k_s, k_t in T.Parallel(32, 32):
            a32i0_shared[k_s, k_t] = a_shared[k_s, k_t]
            a32i1_shared[k_s, k_t] = a_shared[32 + k_s, 32 + k_t]
            a32o_shared[k_s, k_t] = -a_shared[32 + k_s, k_t]
        T.gemm(a32i1_shared, a32o_shared, a32o_fragment, clear_accum=True)
        T.copy(a32o_fragment, a32o_shared)
        T.gemm(a32o_shared, a32i0_shared, a32o_fragment, clear_accum=True)

        # The final GEMM leaves both diagonal blocks intact in shared memory.
        T.copy(a32o_fragment, a32o_shared)
        for i, j in T.Parallel(32, 32):
            if left + i < seq_end_idx:
                a[bb, left + i, bh, j] = a32i0_shared[i, j]
                a[bb, left + i, bh, j + 32] = 0
            if left + i + 32 < seq_end_idx:
                a[bb, left + i + 32, bh, j] = a32o_shared[i, j]
                a[bb, left + i + 32, bh, j + 32] = a32i1_shared[i, j]

    if is_varlen:

        @T.prim_func
        def tilelang_kkt_solve_kernel(
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            b: T.Tensor(b_shape, dtype=b_dtype),
            cu_seqlens: T.Tensor([real_batch_size + 1], dtype=seqlen_dtype),
            chunk_indices: T.Tensor([num_chunks, 2], dtype=seqlen_dtype),
            a: T.Tensor(a_shape, dtype=qkva_dtype),
        ):
            with T.Kernel(num_chunks * H, threads=128) as (bch,):
                bc, bh = bch // H, bch % H
                bhg = bh // (H // Hg)

                batch_idx = T.alloc_var("int32")
                chunk_idx = T.alloc_var("int32")
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")

                bb = 0
                batch_idx = chunk_indices[bc, 0]
                chunk_idx = chunk_indices[bc, 1]
                seq_start_idx = cu_seqlens[batch_idx]
                seq_end_idx = cu_seqlens[batch_idx + 1]

                kernel_body(
                    bb,
                    bc,
                    bh,
                    bhg,
                    batch_idx,
                    chunk_idx,
                    seq_start_idx,
                    seq_end_idx,
                    k,
                    b,
                    a,
                )

    else:

        @T.prim_func
        def tilelang_kkt_solve_kernel(
            k: T.Tensor(k_shape, dtype=qkva_dtype),
            b: T.Tensor(b_shape, dtype=b_dtype),
            a: T.Tensor(a_shape, dtype=qkva_dtype),
            num_chunks: T.int32,
        ):
            with T.Kernel(num_chunks * H, threads=128) as (bch,):
                bc, bh = bch // H, bch % H
                bhg = bh // (H // Hg)

                batch_idx = T.alloc_var("int32")
                chunk_idx = T.alloc_var("int32")
                seq_start_idx = T.alloc_var("int32")
                seq_end_idx = T.alloc_var("int32")

                bb = bc % data_batch_size
                batch_idx = bb
                chunk_idx = bc // data_batch_size
                seq_start_idx = 0
                seq_end_idx = num_tokens

                kernel_body(
                    bb,
                    bc,
                    bh,
                    bhg,
                    batch_idx,
                    chunk_idx,
                    seq_start_idx,
                    seq_end_idx,
                    k,
                    b,
                    a,
                )

    if enable_aiu:
        return tilelang_kkt_solve_kernel.with_attr(
            "tilelang_pass_configs", {"tl.disable_aiu_lower": False}
        )
    return tilelang_kkt_solve_kernel


def kkt_solve(
    k: torch.Tensor,
    b: torch.Tensor,
    chunk_size: int = 64,
    cu_seqlens: Optional[torch.LongTensor] = None,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H = b.shape
    assert K == 128
    assert chunk_size == 64

    if cu_seqlens is None:
        num_chunks = batch_size * tilelang.cdiv(num_tokens, chunk_size)
        seqlen_dtype = "int32"
        is_varlen = False
    else:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        # Resolve offsets before the solve so the CPU can schedule scans
        # while the solve runs on the PPU.
        if (
            2 <= cu_seqlens.numel() - 1 <= 32
            and not torch.cuda.is_current_stream_capturing()
        ):
            offsets, _, counts = prepare_scan_layout(cu_seqlens, chunk_size)
            if not counts:
                prefetch_scan_counts(offsets)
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
        # Enable AIU by default on the native 890P backend; apply per-config gating.
        enable_aiu=should_enable_aiu(tilelang_kkt_solve),
        native_m16n16k16=is_ppu() and compute_version() == "8.9",
    )
    if is_varlen:
        tilelang_kkt_solve_kernel(k, b, cu_seqlens, chunk_indices, a)
    else:
        tilelang_kkt_solve_kernel(k, b, a, num_chunks)

    return a
