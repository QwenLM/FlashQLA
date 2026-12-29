# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
#
# PPU M890P backend: K == V == 128, chunk_size == 64.
# Auto intra-CP uses the calibrated M890P latency model.
# Combined inter+intra CP is supported through aggregate_card_state.

from .fused_fwd import fused_gdr_fwd, tilelang_fused_chunk_gdr_fwd
from .fused_bwd import fused_gdr_bwd, tilelang_fused_chunk_gdr_bwd
from .qk_grad import grouped_l2norm_bwd, tilelang_grouped_l2norm_bwd
from .prepare_h import fused_gdr_h, tilelang_prepare_h
from .cp_bwd import fused_gdr_dh, tilelang_prepare_dh
from .kkt_solve import kkt_solve, tilelang_kkt_solve
from .cp_fwd import (
    get_warmup_chunks,
    get_warmup_chunks_bidi,
    correct_initial_states,
    correct_terminal_states,
    aggregate_card_state,
    tilelang_get_warmup_chunks,
    tilelang_get_warmup_chunks_bidi,
    tilelang_correct_h0,
)

# Pin complete CUDA builds to sm_89; PPU builds use their native auto target.
# TileLang 0.1.12 requires target attributes as a dict.
_CUDA_PIPELINE_SENTINELS = ("LowerBlackwell2SM", "LowerLDGSTG", "PersistThreadblock")


def _resolve_ppu_target():
    from tilelang.cuda import _ffi_api as _cuda_ffi

    if all(hasattr(_cuda_ffi, _s) for _s in _CUDA_PIPELINE_SENTINELS):
        return {"kind": "cuda", "arch": "sm_89"}
    return "auto"


_PPU_TARGET = _resolve_ppu_target()
for _jit in (
    tilelang_fused_chunk_gdr_fwd,
    tilelang_fused_chunk_gdr_bwd,
    tilelang_prepare_h,
    tilelang_grouped_l2norm_bwd,
    tilelang_prepare_dh,
    tilelang_kkt_solve,
    tilelang_get_warmup_chunks,
    tilelang_get_warmup_chunks_bidi,
    tilelang_correct_h0,
):
    _jit.target = _PPU_TARGET
del _jit

__all__ = [
    "fused_gdr_fwd",
    "fused_gdr_bwd",
    "fused_gdr_h",
    "grouped_l2norm_bwd",
    "kkt_solve",
    "get_warmup_chunks",
    "get_warmup_chunks_bidi",
    "correct_initial_states",
    "correct_terminal_states",
    "fused_gdr_dh",
    "aggregate_card_state",
]
