# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
import torch

from flash_qla.utils import input_guard


def test_input_guard_accepts_a_cpu_tensor():
    x = torch.randn(4)

    y = input_guard(lambda t: t * 2)(x)

    assert torch.equal(y, x * 2)
