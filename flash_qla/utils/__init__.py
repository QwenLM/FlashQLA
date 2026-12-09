# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from .pack import pad_and_reshape, pack, unpack, fill_last_chunk_of_g
from .math import l2norm, l2norm_fwd, l2norm_bwd
from .index import prepare_chunk_indices, prepare_chunk_offsets, tensor_cache
from .contiguous import input_guard


def compute_version() -> str:
    """CUDA-style compute version; PPU builds fall back to hgcc (ppu_15 == M890P)."""
    import tilelang
    try:
        return tilelang.contrib.nvcc.get_target_compute_version()
    except Exception:
        # The hgcc probe exists only on PPU builds; otherwise keep the original error.
        if not hasattr(tilelang.contrib, "hgcc"):
            raise
        ppu = tilelang.contrib.hgcc.get_target_compute_version()
    if ppu != "1.5":
        raise ValueError(f"Unsupported PPU compute version: {ppu}")
    return "8.9"


__all__ = [
    "pad_and_reshape",
    "pack",
    "unpack",
    "fill_last_chunk_of_g",
    "l2norm",
    "l2norm_fwd",
    "l2norm_bwd",
    "prepare_chunk_indices",
    "prepare_chunk_offsets",
    "tensor_cache",
    "input_guard",
    "compute_version",
]
