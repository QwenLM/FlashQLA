# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under the MIT License [see LICENSE for details]
"""Zero-seed M890P slot scan for packed or separate FP32 K-major rows."""

from functools import lru_cache

import tilelang
import tilelang.language as T


# The CP context supplies valid physical rows. Negative output slots are
# guarded explicitly, so avoid per-element bounds predicates in the MMA loop.
@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True})
def tilelang_scan_slots(H, dtype, reverse):
    # One block owns 64 value columns. Each of its eight warps handles
    # 16 key rows and reuses its M fragment across four 16-column tiles.
    tiles = 4
    rows = T.dynamic("rows")
    docs = T.dynamic("docs")
    slots = T.dynamic("slots")
    outputs = T.dynamic("outputs")

    @T.macro
    def mma32(left, right, acc, tile):
        for k in T.unroll(2):
            T.ptx_mma(
                "float32",
                "m16n16k16",
                "row",
                "col",
                "bf16",
                "bf16",
                "fp32",
                left.data,
                k * 8,
                right.data,
                k * 8,
                acc.data,
                tile * 8,
                T.bool(False),
            )

    @T.prim_func
    def scan(
        h: T.Tensor((rows, H, 128, 128), "float32"),
        m: T.Tensor((rows, H, 128, 128), "float32"),
        seq: T.Tensor((docs + 1,), dtype),
        h_slot: T.Tensor((slots,), dtype),
        m_slot: T.Tensor((slots,), dtype),
        out_slot: T.Tensor((slots,), dtype),
        out: T.Tensor((outputs, H, 128, 128), "float32"),
    ):
        with T.Kernel(H * (8 // tiles), docs, threads=256) as (pid, doc):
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
            # Keep S transposed: the m16n16k16 accumulator layout matches
            # the A operand of the next update. Share K slices across warps.
            state = T.alloc_local((tiles * 8,), "float32")
            ah = T.alloc_local((tiles * 8,), "bfloat16")
            al = T.alloc_local((tiles * 8,), "bfloat16")
            exchange = T.alloc_shared((tiles, 2, 8, 32, 8), "bfloat16")
            bh = T.alloc_local((16,), "bfloat16")
            bl = T.alloc_local((16,), "bfloat16")
            hi = T.alloc_local((16,), "bfloat16")
            lo = T.alloc_local((16,), "bfloat16")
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
                    for u in T.unroll(tiles):
                        for j in T.unroll(8):
                            x = state[u * 8 + j]
                            ah[u * 8 + j] = T.cast(x, "bfloat16")
                            al[u * 8 + j] = T.cast(
                                x - T.cast(ah[u * 8 + j], "float32"), "bfloat16"
                            )
                    T.sync_threads()
                    for u in T.unroll(tiles):
                        for j in T.vectorized(8):
                            exchange[u, 0, warp, lane, j] = ah[u * 8 + j]
                            exchange[u, 1, warp, lane, j] = al[u * 8 + j]
                        for j in T.unroll(8):
                            r = v + u * 16 + lane // 4 + j // 2 % 2 * 8
                            c = warp * 16 + lane % 4 * 2 + j % 2 + j // 4 * 8
                            if out_slot[pos] >= 0:
                                out[out_slot[pos], head, c, r] = state[u * 8 + j]
                            state[u * 8 + j] = h[h_slot[pos], head, c, r]
                    T.sync_threads()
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
                            mma32(lo, bh, state, u)
                            mma32(hi, bl, state, u)
                            mma32(hi, bh, state, u)
                last = first + step * (count - 1)
                if count > 1 and out_slot[last] >= 0:
                    for u in T.unroll(tiles):
                        for j in T.unroll(8):
                            r = v + u * 16 + lane // 4 + j // 2 % 2 * 8
                            c = warp * 16 + lane % 4 * 2 + j % 2 + j // 4 * 8
                            out[out_slot[last], head, c, r] = state[u * 8 + j]

    return scan


@lru_cache(maxsize=64)
def _get_scan(device, heads, dtype, reverse):
    # Keep compiled launchers per device. Re-entering JIT dispatch is
    # measurable on short inter-CP scans.
    return tilelang_scan_slots(heads, dtype, reverse)


def scan_slots(h, m, seq_map, h_slot, m_slot, out_slot, output_rows, reverse):
    kernel = _get_scan(h.device, h.shape[1], seq_map.dtype, reverse)
    out = h.new_empty((output_rows, *h.shape[1:]))
    kernel(h, m, seq_map, h_slot, m_slot, out_slot, out)
    return out
