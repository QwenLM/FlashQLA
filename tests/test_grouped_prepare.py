"""Check opt-in SM120 preparation through the public inference entry point."""

import pytest
import torch

from flash_qla.ops.gated_delta_rule import chunk_gated_delta_rule
from gdr_common import assert_relative, chunk_gated_delta_rule_fwd_ref, make_inputs


@pytest.mark.gpu
@pytest.mark.sm120
@pytest.mark.parametrize("offsets, hv, use_h0", [
    ([0, 64, 192], 8, True),
    ([0, 1, 32, 65, 130], 8, False),
    ([0, 64, 192], 4, True),
])
def test_grouped_prepare(offsets, hv, use_h0, monkeypatch):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Grouped preparation targets SM120")
    pytest.importorskip("cuda.bindings.nvrtc")
    from flash_qla.ops.gated_delta_rule.chunk.blackwell_sm120 import grouped_prepare as backend

    q, k, v, g, beta, _, h0, _, _, _, cu, scale = make_inputs(
        1, offsets[-1], 2, hv, True, offsets, use_h0, False,
    )
    _, expected, _, _, state = chunk_gated_delta_rule_fwd_ref(
        q.double(), k.double(), v.double(), g.double(), beta.double(),
        cu_seqlens=cu, initial_state=h0.double() if use_h0 else None,
        scale=scale, chunk_size=32,
    )
    original = backend.try_grouped_prepare
    dispatched = []

    def track(*args):
        result = original(*args)
        dispatched.append(result is not None)
        return result

    monkeypatch.setattr(backend, "try_grouped_prepare", track)
    args = dict(initial_state=h0, cu_seqlens=cu, output_final_state=True)
    baseline = chunk_gated_delta_rule(q, k, v, g, beta, **args)
    assert not dispatched
    out, ht = chunk_gated_delta_rule(q, k, v, g, beta, use_grouped_prepare=True, **args)
    assert dispatched == [hv == 8]
    assert_relative(out, expected, "output")
    assert_relative(ht, state, "final state")
    if hv != 8:
        assert torch.equal(out, baseline[0])
        assert torch.equal(ht, baseline[1])


@pytest.mark.gpu
@pytest.mark.sm120
def test_grouped_prepare_training_fallback(monkeypatch):
    from flash_qla.ops.gated_delta_rule.chunk.blackwell_sm120 import grouped_prepare as backend

    def reject_inference_kernel(*args):
        pytest.fail("training must keep the original KKT solve")

    monkeypatch.setattr(backend, "try_grouped_prepare", reject_inference_kernel)
    q, k, v, g, beta, do, _, _, h0, dht, cu, _ = make_inputs(
        1, 192, 2, 8, True, [0, 64, 192], True, False,
    )
    q.requires_grad_()
    out, ht = chunk_gated_delta_rule(
        q, k, v, g, beta, initial_state=h0, cu_seqlens=cu,
        output_final_state=True, use_grouped_prepare=True,
    )
    dq, = torch.autograd.grad((out, ht), q, (do, dht))
    assert torch.isfinite(dq).all()
