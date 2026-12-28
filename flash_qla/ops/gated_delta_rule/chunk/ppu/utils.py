# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from tilelang.backend.target import determine_target
from tilelang.ppu.target import target_has_aiu_copy, target_is_ppu


def should_enable_aiu(jit) -> bool:
    target = determine_target(jit.target, return_object=True)
    return target_is_ppu(target) and target_has_aiu_copy(target)
