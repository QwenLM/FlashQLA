# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

"""CPU-runnable regression tests for AutoCP latency clamping and batched gates."""

from __future__ import annotations

import os
import sys
import types

import pytest
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def autocp_mods():
    """Import `autocp.{decision,utils}` on GPU or CPU-only hosts without leaking modules."""
    before_modules = set(sys.modules)
    try:
        from flash_qla.ops.gated_delta_rule.chunk.cp.autocp import decision, utils

        yield decision, utils
        return
    except (ImportError, ValueError, RuntimeError):
        pass

    added_sys_path = _REPO_ROOT not in sys.path
    if added_sys_path:
        sys.path.insert(0, _REPO_ROOT)

    stubs = [
        ("flash_qla", "flash_qla"),
        ("flash_qla.utils", "flash_qla/utils"),
        ("flash_qla.ops", "flash_qla/ops"),
        ("flash_qla.ops.gated_delta_rule", "flash_qla/ops/gated_delta_rule"),
        (
            "flash_qla.ops.gated_delta_rule.chunk",
            "flash_qla/ops/gated_delta_rule/chunk",
        ),
        (
            "flash_qla.ops.gated_delta_rule.chunk.cp",
            "flash_qla/ops/gated_delta_rule/chunk/cp",
        ),
    ]
    saved: dict[str, object] = {}
    for pkg_name, rel in stubs:
        if pkg_name in before_modules and pkg_name in sys.modules:
            saved[pkg_name] = sys.modules[pkg_name]
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [os.path.join(_REPO_ROOT, rel)]
        sys.modules[pkg_name] = pkg

    try:
        from flash_qla.ops.gated_delta_rule.chunk.cp.autocp import decision, utils

        yield decision, utils
    finally:
        for name in list(sys.modules):
            if name not in before_modules and name.startswith("flash_qla"):
                sys.modules.pop(name, None)
        for name, mod in saved.items():
            sys.modules[name] = mod
        if added_sys_path and _REPO_ROOT in sys.path:
            sys.path.remove(_REPO_ROOT)


@pytest.mark.parametrize(
    "num_chunks, num_v_heads, P, is_train",
    [
        ([10], 4, 39, False),
        ([5], 32, 39, False),
        ([10, 10], 2, 39, False),
        ([4, 10], 4, 39, False),
    ],
)
def test_decide_predictions_nonnegative_and_never_invert_margin(
    autocp_mods, num_chunks, num_v_heads, P, is_train
):
    decision, _ = autocp_mods
    res = decision.decide(
        num_chunks=num_chunks,
        num_v_heads=num_v_heads,
        P=P,
        arch="m890p",
        is_train=is_train,
        debug=True,
    )
    assert res["nocp_pred_ms"] >= 0.0
    assert res["best_cp_ms"] >= 0.0
    if res["use_cp"]:
        assert res["nocp_pred_ms"] > 0.0
        assert res["best_cp_ms"] < res["nocp_pred_ms"]


def test_predict_kernel_clamps_negative_intercept(autocp_mods):
    decision, utils = autocp_mods
    coefs = utils.load_coefs(arch="m890p")
    feat = utils.struct_features(
        [5],
        S=5,
        H=32,
        P=39,
        warmup_per_head=[float("inf")] * 32,
        is_train=False,
        backend="ppu",
    )
    for kernel in utils.INFER_KERNELS:
        assert utils.predict_kernel(coefs, feat, kernel) >= 0.0

    # Synthetic negative-intercept coefficients stay exercised even if CSVs are refitted.
    synth_coefs = {
        **coefs,
        "kernels": {row: {"a": 1e-4, "b": 0.0, "c": -1.0} for row in coefs["kernels"]},
    }
    for kernel in utils.INFER_KERNELS:
        assert utils.predict_kernel(synth_coefs, feat, kernel) == 0.0
    res = decision.decide(
        num_chunks=[10],
        num_v_heads=4,
        P=39,
        coefs=synth_coefs,
        is_train=False,
        debug=True,
    )
    assert res["nocp_pred_ms"] == 0.0
    assert res["best_cp_ms"] == 0.0
    assert res["use_cp"] is False


def test_decide_accepts_batched_2d_and_1d_gate_tensors(autocp_mods):
    decision, _ = autocp_mods
    # Distinct per-head averages with varying batch/time values (same mean per head).
    per_head = torch.tensor([-0.01, -0.05, -0.2, -1.0], dtype=torch.float32)
    b0 = per_head.view(1, 1, 4).expand(1, 128, 4) - 0.005
    b1 = per_head.view(1, 1, 4).expand(1, 128, 4) + 0.005
    g_batched = torch.cat([b0, b1], dim=0)  # (2, 128, 4)
    g_varlen = g_batched.reshape(1, 256, 4)  # (1, 256, 4)
    g_2d = g_batched.reshape(256, 4)  # (256, 4)
    g_1d = per_head  # (4,)

    kw = dict(seq_lens=[8192, 8192], num_v_heads=4, P=39, arch="m890p", is_train=True)
    r_batched = decision.decide(**kw, g=g_batched, debug=True)
    r_varlen = decision.decide(**kw, g=g_varlen, debug=True)
    r_2d = decision.decide(**kw, g=g_2d, debug=True)
    r_1d = decision.decide(**kw, g=g_1d, debug=True)
    r_none = decision.decide(**kw, g=None, debug=True)

    assert len(r_batched["sweep"]) > 0
    for r in (r_varlen, r_2d, r_1d):
        assert r["use_cp"] == r_batched["use_cp"]
        assert r["lcp"] == r_batched["lcp"]
        assert r["best_cp_ms"] == pytest.approx(r_batched["best_cp_ms"])
        assert [s for s, _ in r["sweep"]] == [s for s, _ in r_batched["sweep"]]
        for (_, t1), (_, t2) in zip(r["sweep"], r_batched["sweep"]):
            assert t1 == pytest.approx(t2)
    # Confirm gate-derived warmup actually influenced the CP prediction.
    assert r_batched["best_cp_ms"] != pytest.approx(r_none["best_cp_ms"])


def test_decide_accepts_generator_candidates(autocp_mods):
    decision, _ = autocp_mods
    res = decision.decide(
        num_chunks=[64],
        num_v_heads=4,
        P=39,
        arch="m890p",
        candidates=(s for s in (8, 4, 8)),
        debug=True,
    )
    assert [s for s, _ in res["sweep"]] == [4, 8]


def test_decide_preserves_long_sequence_cp_selection(autocp_mods):
    decision, _ = autocp_mods
    use_cp, lcp = decision.decide(
        num_chunks=[1024], num_v_heads=4, P=39, arch="m890p", is_train=True
    )
    assert use_cp is True
    assert lcp is not None and lcp >= 4
