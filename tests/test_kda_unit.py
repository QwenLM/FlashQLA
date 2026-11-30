# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
"""Correctness of ``chunk_kda`` (forward and backward) against a float64 token-by-token reference."""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ref_kda import chunk_kda_ref

RTOL = 0.02
REF_DTYPE = torch.float64
DEVICE = "cuda"

pytestmark = [pytest.mark.gpu, pytest.mark.hopper]

# (B, T, Hk, Hv, D, cu_seqlens, gate_scale, use_h0, state_v_first, dtype)
# gate_scale < 0: safe_gate=True with gates clamped to [-5, 0]
CONFIGS = [
    pytest.param(
        2, 1024, 4, 4, 128, None, 1.0, True, False, torch.bfloat16, id="dense-H4"
    ),
    pytest.param(
        2, 1000, 4, 4, 128, None, 1.0, True, False, torch.bfloat16, id="dense-unaligned"
    ),
    pytest.param(
        1, 2048, 2, 8, 128, None, 1.0, True, False, torch.bfloat16, id="dense-Hk2Hv8"
    ),
    pytest.param(
        2, 1024, 2, 2, 256, None, 1.0, True, False, torch.bfloat16, id="dense-K256"
    ),
    pytest.param(
        2, 1024, 4, 4, 128, None, 1.0, True, True, torch.float16, id="dense-fp16-vk"
    ),
    pytest.param(
        2,
        1024,
        4,
        4,
        128,
        None,
        20.0,
        False,
        False,
        torch.bfloat16,
        id="dense-strong-decay",
    ),
    pytest.param(
        2,
        1000,
        4,
        4,
        128,
        None,
        -1.0,
        True,
        False,
        torch.bfloat16,
        id="dense-safe-gate",
    ),
    pytest.param(
        1,
        2048,
        2,
        2,
        256,
        [0, 100, 1200, 2048],
        -1.0,
        True,
        False,
        torch.bfloat16,
        id="vl-K256-safe-gate",
    ),
    pytest.param(
        1,
        128,
        4,
        4,
        128,
        [0, 47, 128],
        1.0,
        True,
        False,
        torch.bfloat16,
        id="vl-subchunk",
    ),
    pytest.param(
        1,
        4096,
        4,
        4,
        128,
        [0, 517, 883, 1010, 3767, 4096],
        1.0,
        True,
        False,
        torch.bfloat16,
        id="vl-disparate",
    ),
    pytest.param(
        1,
        256,
        4,
        4,
        128,
        [0, 73, 115, 209],
        1.0,
        True,
        False,
        torch.bfloat16,
        id="vl-padded",
    ),
    pytest.param(
        1,
        2048,
        2,
        2,
        256,
        [0, 64, 64, 1100, 2048],
        1.0,
        True,
        False,
        torch.bfloat16,
        id="vl-K256-empty",
    ),
]


def _assert_relative(actual, expected, name, rtol=RTOL):
    error = torch.linalg.vector_norm(actual.double() - expected.double()).item()
    reference = torch.linalg.vector_norm(expected.double()).item()
    assert error <= reference * rtol, (
        f"{name}: error={error:.6f}, reference={reference:.6f}, relative={error / reference:.6f} > rtol={rtol}"
    )


@pytest.mark.parametrize(
    "B, T, Hk, Hv, D, cu_seqlens, gate_scale, use_h0, state_v_first, dtype", CONFIGS
)
def test_chunk_kda(
    B, T, Hk, Hv, D, cu_seqlens, gate_scale, use_h0, state_v_first, dtype
):
    from flash_qla import chunk_kda

    torch.manual_seed(42)
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    q = torch.randn(B, T, Hk, D, device=DEVICE, dtype=dtype)
    k = torch.randn(B, T, Hk, D, device=DEVICE, dtype=dtype)
    v = torch.randn(B, T, Hv, D, device=DEVICE, dtype=dtype)
    g = F.logsigmoid(
        torch.randn(B, T, Hv, D, device=DEVICE, dtype=torch.float32)
    ) * abs(gate_scale)
    safe_gate = gate_scale < 0
    if safe_gate:
        g = g.clamp(-5, 0)
    beta = torch.rand(B, T, Hv, device=DEVICE, dtype=torch.float32)
    h0 = (
        torch.randn(N, Hv, D, D, device=DEVICE, dtype=torch.float32) if use_h0 else None
    )
    do = torch.randn_like(v)
    dht = torch.randn(N, Hv, D, D, device=DEVICE, dtype=torch.float32) / 8
    cu = (
        torch.tensor(cu_seqlens, device=DEVICE, dtype=torch.int32)
        if cu_seqlens is not None
        else None
    )
    leaves = [q, k, v, g, beta] + ([h0] if use_h0 else [])

    inputs = [x.clone().requires_grad_(True) for x in leaves]
    o, ht = chunk_kda(
        *inputs[:5],
        initial_state=(inputs[5].transpose(-1, -2) if state_v_first else inputs[5])
        if use_h0
        else None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        state_v_first=state_v_first,
        safe_gate=safe_gate,
    )
    if state_v_first:
        ht = ht.transpose(-1, -2)
    ((o * do).sum() + (ht * dht).sum()).backward()

    ref_inputs = [x.to(REF_DTYPE, copy=True).requires_grad_(True) for x in leaves]
    rq, rk, rv, rg, rb = ref_inputs[:5]
    rep = Hv // Hk
    o_ref, ht_ref = chunk_kda_ref(
        F.normalize(rq.repeat_interleave(rep, 2), dim=-1),
        F.normalize(rk.repeat_interleave(rep, 2), dim=-1),
        rv,
        rg,
        rb,
        D**-0.5,
        initial_state=ref_inputs[5] if use_h0 else None,
        cu_seqlens=cu,
    )
    do_ref = do[:, : o_ref.shape[1]].to(REF_DTYPE)
    ((o_ref * do_ref).sum() + (ht_ref * dht.to(REF_DTYPE)).sum()).backward()

    if cu is not None and cu_seqlens[-1] < T:
        assert torch.all(o[:, cu_seqlens[-1] :] == 0), (
            "o: tokens after the last sequence must be zero"
        )
        o = o[:, : cu_seqlens[-1]]
    _assert_relative(o, o_ref, "o")
    _assert_relative(ht, ht_ref, "ht")
    for name, x, r in zip(("dq", "dk", "dv", "dg", "dbeta", "dh0"), inputs, ref_inputs):
        if cu is not None and cu_seqlens[-1] < T and name != "dh0":
            assert torch.all(x.grad[:, cu_seqlens[-1] :] == 0), (
                f"{name}: grad after the last sequence must be zero"
            )
            _assert_relative(
                x.grad[:, : cu_seqlens[-1]], r.grad[:, : cu_seqlens[-1]], name
            )
        else:
            _assert_relative(x.grad, r.grad, name)
