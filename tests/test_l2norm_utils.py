# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
import pytest
import torch

from flash_qla.utils import l2norm, l2norm_fwd

DEV = "cuda:0"


@pytest.mark.gpu
def test_l2norm_fwd_accepts_a_vector():
    x = torch.randn(8, device=DEV, dtype=torch.float32)

    y, rstd = l2norm_fwd(x)

    assert y.shape == x.shape
    assert rstd.shape == ()
    assert torch.allclose(y, x / x.norm().clamp_min(1e-6), atol=1e-5)


@pytest.mark.gpu
def test_l2norm_autograd_accepts_a_vector():
    x = torch.randn(8, device=DEV, dtype=torch.float32, requires_grad=True)

    y = l2norm(x)
    assert y.shape == x.shape

    y.sum().backward()
    assert x.grad is not None
    assert x.grad.shape == x.shape
