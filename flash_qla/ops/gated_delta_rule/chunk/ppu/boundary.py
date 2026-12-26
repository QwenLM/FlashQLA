# Licensed under the MIT License [see LICENSE for details]
"""M890P inter-card scan over the byte-packed (H, M) pairs from pack_hm."""

import torch
import triton
import triton.language as tl


@triton.jit
def _boundary(H, M, Out, count, stride, REVERSE: tl.constexpr):
    # Each program carries 16 columns of one head through all remote ranks.
    pid = tl.program_id(0)
    head = pid // 8
    v = (pid % 8) * 16 + tl.arange(0, 16)
    k = tl.arange(0, 128)
    offset = head * 16384 + k[:, None] * 128 + v[None, :]
    first = count - 1 if REVERSE else 0
    state = tl.load(H + first * stride + offset)
    for i in range(1, count):
        rank = count - 1 - i if REVERSE else i
        acc = tl.load(H + rank * stride + offset)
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
            a = tl.load(M + rank * stride + head * 16384 + indices)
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
    tl.store(Out + offset, state)


def scan_boundary(peers: torch.Tensor, heads: int, reverse: bool) -> torch.Tensor:
    """Fold only the remote ranks sharing this sequence, in rank order."""
    pairs = peers.view(torch.float32).view(len(peers), 2, heads, 128, 128)
    if len(peers) == 1:
        return pairs[0, 0].clone()
    out = torch.empty_like(pairs[0, 0])
    _boundary[(heads * 8,)](
        pairs[:, 0],
        pairs[:, 1],
        out,
        len(peers),
        pairs.stride(0),
        reverse,
        num_warps=2,
        num_stages=1,
    )
    return out
