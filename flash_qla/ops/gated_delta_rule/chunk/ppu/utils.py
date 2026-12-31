# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from bisect import bisect_left, insort
from functools import lru_cache
from itertools import accumulate
from math import ceil

import torch
from tilelang.backend.target import determine_target
from tilelang.ppu.target import target_has_aiu_copy, target_is_ppu

from flash_qla.utils.index import prepare_chunk_layout, tensor_cache


def should_enable_aiu(jit) -> bool:
    target = determine_target(jit.target, return_object=True)
    return target_is_ppu(target) and target_has_aiu_copy(target)


def scan_kernels(jit):
    """Compile both indexing modes during the first eligible PPU warmup."""

    @lru_cache(maxsize=128)
    def variants(*args, can_reorder, **kwargs):
        direct = jit(*args, **kwargs)
        if not can_reorder:
            return (direct,)
        return direct, jit(*args, **kwargs, reordered=True)

    return variants


def _interleave_heads(
    counts: tuple[int, ...], sequences: list[int], heads: int, slots: int, limit: int
) -> tuple[int, ...]:
    """Try to fit each whole head scan in the smallest available gap."""
    # Group slots with the same remaining capacity to avoid a search per head.
    free = [(limit, slots)]
    runs = []
    for seq in sequences:
        size = counts[seq]
        first = seq * heads
        end = first + heads
        while first < end:
            i = bisect_left(free, (size,))
            if i == len(free):
                return ()
            space, available = free.pop(i)
            per_slot = min(space // size, end - first)
            n = min(available, (end - first) // per_slot)
            if available > n:
                insort(free, (space, available - n))
            if space > per_slot * size:
                insort(free, (space - per_slot * size, n))
            for step in range(per_slot):
                runs.append((limit - space + step * size, first, n))
                first += n

    # Issue scans by planned start time. The hardware assigns the actual CUs.
    return tuple(i for _, start, n in sorted(runs) for i in range(start, start + n))


@lru_cache(maxsize=128)
def _scan_order(counts: tuple[int, ...], heads: int, slots: int) -> tuple[int, ...]:
    """Return flattened (sequence, value head) IDs, or () for the default order."""
    if len(counts) * heads <= slots or min(counts) <= 0:
        return ()
    if min(counts) == max(counts):
        return ()

    from ..cp.autocp.utils import schedule_depth

    sequences = sorted(range(len(counts)), key=counts.__getitem__, reverse=True)
    original = schedule_depth(((n, 1) for n in counts), heads, slots)
    longest = original
    if sequences != list(range(len(counts))):
        longest = schedule_depth(((counts[i], 1) for i in sequences), heads, slots)

    # Try one packing with enough margin to pay for host planning. Depth is
    # measured in 64-token chunks. Skip it if even a perfect schedule cannot fit.
    best = int(min(original, longest))
    limit = best - max(3, ceil(0.02 * best))
    if max(counts) <= limit and sum(counts) * heads <= limit * slots:
        order = _interleave_heads(counts, sequences, heads, slots, limit)
        if order:
            return order
    if original - longest >= max(8, 0.02 * original):
        return tuple(i * heads + h for i in sequences for h in range(heads))
    return ()


@lru_cache(maxsize=16)
def _scan_slots(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@tensor_cache
def _packed_layout(cu_seqlens: torch.Tensor, chunk_size: int):
    # Compute the total and scan lengths with a single host transfer.
    bounds = cu_seqlens.cpu().tolist()
    counts = tuple(
        (b - a + chunk_size - 1) // chunk_size for a, b in zip(bounds, bounds[1:])
    )
    host = torch.tensor(
        [0, *accumulate(counts)], dtype=cu_seqlens.dtype, device="cpu", pin_memory=True
    )
    return host.to(cu_seqlens.device, non_blocking=True), sum(counts), counts


def prepare_scan_layout(cu_seqlens: torch.Tensor, chunk_size: int):
    # Prepared batches already own their offsets, including during capture.
    if 2 <= cu_seqlens.numel() - 1 <= 32 and not hasattr(
        cu_seqlens, "_flash_qla_prepared_varlen"
    ):
        return _packed_layout(cu_seqlens, chunk_size)
    return prepare_chunk_layout(cu_seqlens, chunk_size)


def prefetch_scan_counts(offsets: torch.Tensor) -> None:
    """Stage prepared offsets without blocking the solve or a later scan."""
    if (
        hasattr(offsets, "_flash_qla_scan_counts")
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    host = offsets.to("cpu", non_blocking=True)
    ready = torch.cuda.current_stream(offsets.device).record_event()
    offsets._flash_qla_scan_counts = (host, ready)


def _scan_counts(offsets: torch.Tensor) -> tuple[int, ...]:
    cached = getattr(offsets, "_flash_qla_scan_counts", None)
    if cached is None:
        return ()
    data, ready = cached
    if ready is None:
        return data
    if torch.cuda.is_current_stream_capturing() or not ready.query():
        return ()
    ends = data.tolist()
    counts = tuple(b - a for a, b in zip(ends, ends[1:]))
    offsets._flash_qla_scan_counts = (counts, None)
    return counts


def scan_offsets(
    offsets: torch.Tensor, counts: tuple[int, ...], heads: int
) -> tuple[torch.Tensor, bool]:
    """Append a permutation of the independent scans after the live chunk offsets."""
    if not counts:
        counts = _scan_counts(offsets)
    if not counts or max(counts) < 32:
        return offsets, False
    order = _scan_order(counts, heads, _scan_slots(offsets.device))
    if not order:
        return offsets, False

    # Keep the immutable permutation with its offsets for both scans and graph
    # replay. A prepared batch can enter capture without an eager warmup.
    stream = torch.cuda.current_stream(offsets.device)
    capturing = torch.cuda.is_current_stream_capturing()
    cached = getattr(offsets, "_flash_qla_scan_order", None)
    if cached is not None and cached[0] == order:
        _, producer, indices, ready = cached
        # Only eager calls can check the upload event. A later capture on
        # another stream may reuse the permutation once it is ready.
        if ready is not None and not capturing and ready.query():
            ready = None
            offsets._flash_qla_scan_order = (order, producer, indices, None)
        if producer != stream:
            if ready is not None:
                return offsets, False
            if not capturing:
                indices.record_stream(stream)
    else:
        if capturing:
            return offsets, False
        host = torch.tensor(order, dtype=offsets.dtype, device="cpu", pin_memory=True)
        indices = host.to(offsets.device, non_blocking=True)
        if cached is None:
            ready = stream.record_event()
            offsets._flash_qla_scan_order = (order, stream, indices, ready)
    return torch.cat((offsets, indices)), True
