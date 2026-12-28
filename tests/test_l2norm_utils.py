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


@pytest.mark.gpu
@pytest.mark.hopper
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("group_size", [2, 4])
def test_group_l2norm_bwd(dtype, group_size):
    from flash_qla.ops.gated_delta_rule.chunk import _finish_qk_grad
    from flash_qla.ops.utils import group_reduce_vector
    from flash_qla.utils import l2norm_bwd

    # Cross batch boundaries and leave a partial block of flattened rows.
    x = torch.randn(2, 65, 3, 128, dtype=dtype, device=DEV)
    x[:, 0] = 0
    y, rstd = l2norm_fwd(x)
    grad = torch.randn(2, 65, 3 * group_size, 128, dtype=dtype, device=DEV)

    reduced = group_reduce_vector(grad, 3)
    expected = l2norm_bwd(y, rstd, reduced).to(dtype)
    actual = _finish_qk_grad(y, rstd, grad)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=torch.finfo(dtype).eps)
    torch.testing.assert_close(_finish_qk_grad(y, None, grad), reduced, atol=0, rtol=0)
