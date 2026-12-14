# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from .pack import pad_and_reshape, pack, unpack, fill_last_chunk_of_g
from .math import l2norm, l2norm_fwd, l2norm_bwd
from .index import prepare_chunk_indices, prepare_chunk_offsets, tensor_cache
from .contiguous import input_guard


def compute_version() -> str:
    """CUDA-style compute version; probes each vendor's toolchain in turn."""
    import tilelang
    try:
        return tilelang.contrib.nvcc.get_target_compute_version()
    except Exception:
        pass
    try:
        if tilelang.contrib.hgcc.get_target_compute_version() == "1.5":
            return "8.9"  # ppu_15 == Zhenwu 1.5 series
    except Exception:
        pass
    raise ValueError("FlashQLA found no supported device")


def is_ppu() -> bool:
    import torch
    return torch.cuda.is_available() and "ZW" in torch.cuda.get_device_name()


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
    "is_ppu",
]
