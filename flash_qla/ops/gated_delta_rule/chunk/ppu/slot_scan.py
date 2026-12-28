# Licensed under the MIT License [see LICENSE for details]
"""M890P inter-card scan through the CP context slot maps."""

import triton
import triton.language as tl


@triton.jit
def _scan_slots(H, M, Out, Seq, HS, MS, OS, stride, REVERSE: tl.constexpr, ZIGZAG: tl.constexpr):
    # Each program carries 16 columns of one head through all remote ranks.
    pid = tl.program_id(0)
    head = pid // 8
    v = (pid % 8) * 16 + tl.arange(0, 16)
    k = tl.arange(0, 128)
    offset = head * 16384 + k[:, None] * 128 + v[None, :]
    doc = tl.program_id(1)
    start = tl.load(Seq + doc)
    end = tl.load(Seq + doc + 1)
    first = end - 1 if REVERSE else start
    step: tl.constexpr = -1 if REVERSE else 1
    count = end - start
    if ZIGZAG:
        # The tail past the last requested output cannot affect any owned state.
        # Inspect a window at the end in scan order, keeping the full scan if
        # neither owned chunk is in that window.
        distance = tl.arange(0, 128)
        tail = first + step * (count - 1 - distance)
        slots = tl.load(OS + tail, mask=distance < count, other=-1)
        skip = tl.min(tl.where(slots >= 0, distance, 128), axis=0)
        count -= tl.where(skip < 128, skip, 0)
    # Exclusive scan: the entering state for the first chunk is zero.
    dst = tl.load(OS + first)
    if dst >= 0:
        tl.store(Out + dst * stride + offset, tl.full((128, 16), 0, tl.float32))
    state = tl.load(H + tl.load(HS + first) * stride + offset)
    for i in range(1, count - 1):
        pos = first + step * i
        dst = tl.load(OS + pos)
        if dst >= 0:
            tl.store(Out + dst * stride + offset, state)
        h_row = tl.load(HS + pos)
        m_row = tl.load(MS + pos)
        acc = tl.load(H + h_row * stride + offset)
        # Split the register tile into four consecutive 32-row panels.
        even, odd = tl.split(
            tl.permute(tl.reshape(state, (2, 2, 32, 16)), (0, 2, 3, 1))
        )
        for panel in tl.static_range(4):
            rows = panel * 32 + tl.arange(0, 32)
            if REVERSE:
                indices = k[:, None] + rows[None, :] * 128
            else:
                indices = k[:, None] * 128 + rows[None, :]
            a = tl.load(M + m_row * stride + head * 16384 + indices)
            pair = even if panel % 2 == 0 else odd
            lo, hi = tl.split(tl.permute(pair, (1, 2, 0)))
            b = lo if panel < 2 else hi
            # Preserve the tile order and three BF16 products in precise_gemm.
            ah = a.to(tl.bfloat16)
            bh = b.to(tl.bfloat16)
            al = (a - ah.to(tl.float32)).to(tl.bfloat16)
            bl = (b - bh.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(ah, bl, acc)
            acc = tl.dot(al, bh, acc)
            acc = tl.dot(ah, bh, acc)
        state = acc
    last = first + step * (count - 1)
    dst = tl.load(OS + last)
    if (last != first) & (dst >= 0):
        tl.store(Out + dst * stride + offset, state)


def scan_slots(h, m, seq_map, h_slot, m_slot, out_slot, output_rows, reverse):
    """Zero-seed FP32 K-major fast path for ordinary and zigzag scans."""
    out = h.new_empty((output_rows, *h.shape[1:]))
    _scan_slots[(h.shape[1] * 8, seq_map.numel() - 1)](
        h, m, out, seq_map, h_slot, m_slot, out_slot, h.stride(0), reverse, output_rows > 1,
        num_warps=2, num_stages=1,
    )
    return out
