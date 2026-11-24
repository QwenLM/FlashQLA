# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch


def should_enable_aiu(jit, device) -> bool:
    return jit.target == "auto" and torch.cuda.get_device_name(device) == "ZW-M890P"
