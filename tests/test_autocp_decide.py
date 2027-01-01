# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
"""CPU unit tests for AutoCP's negative-latency guard and decide() inputs.

The repo's top-level package imports TileLang and probes the local GPU at import
time, so CPU-only hosts mount lightweight package containers and load the real
autocp modules directly.
"""
from __future__ import annotations

import importlib
import math
import os
import sys
import types

import pytest
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_autocp():
    try:
        decision = importlib.import_module(
            "flash_qla.ops.gated_delta_rule.chunk.cp.autocp.decision")
        utils = importlib.import_module(
            "flash_qla.ops.gated_delta_rule.chunk.cp.autocp.utils")
        return decision, utils
    except (ImportError, ValueError, RuntimeError):
        for name in list(sys.modules):
            if name == "flash_qla" or name.startswith("flash_qla."):
                del sys.modules[name]

        packages = [
            ("flash_qla", "flash_qla"),
            ("flash_qla.utils", "flash_qla/utils"),
            ("flash_qla.ops", "flash_qla/ops"),
            ("flash_qla.ops.gated_delta_rule", "flash_qla/ops/gated_delta_rule"),
            ("flash_qla.ops.gated_delta_rule.chunk", "flash_qla/ops/gated_delta_rule/chunk"),
            ("flash_qla.ops.gated_delta_rule.chunk.cp", "flash_qla/ops/gated_delta_rule/chunk/cp"),
        ]
        try:
            for name, rel in packages:
                pkg = types.ModuleType(name)
                pkg.__path__ = [os.path.join(_REPO_ROOT, rel)]
                sys.modules[name] = pkg
            decision = importlib.import_module(
                "flash_qla.ops.gated_delta_rule.chunk.cp.autocp.decision")
            utils = importlib.import_module(
                "flash_qla.ops.gated_delta_rule.chunk.cp.autocp.utils")
            return decision, utils
        finally:
            for name in list(sys.modules):
                if name == "flash_qla" or name.startswith("flash_qla."):
                    del sys.modules[name]


DECISION, UTILS = _load_autocp()


def test_predict_kernel_clamps_negative_intercept():
    coefs = UTILS.load_coefs(arch="m890p")
    for row in coefs["kernels"].values():
        row["c"] = -1000.0
    chunks, H, P = [10], 4, 39
    feat = UTILS.struct_features(
        chunks, max(chunks), H, P, [math.inf] * H,
        is_train=False, backend=coefs["backend"],
    )
    row = UTILS.launch_config(coefs["backend"], "prepare_h", feat.shape).row
    k = coefs["kernels"][row]
    raw = k["a"] * feat.depth["prepare_h"] + k["b"] * feat.u + k["c"]
    assert raw < 0.0
    assert UTILS.predict_kernel(coefs, feat, "prepare_h") == 0.0
    assert DECISION.predict(coefs, feat, is_train=False) == 0.0


@pytest.mark.parametrize(("chunks", "num_v_heads"), [([10], 4), ([5], 32)])
def test_reported_negative_intercept_cases_do_not_enable_cp(chunks, num_v_heads):
    result = DECISION.decide(
        num_chunks=chunks, num_v_heads=num_v_heads, P=39,
        arch="m890p", is_train=False, debug=True,
    )
    assert result["nocp_pred_ms"] >= 0.0
    assert result["best_cp_ms"] >= 0.0
    assert all(t >= 0.0 for _, t in result["sweep"])
    assert result["use_cp"] is False
    assert result["lcp"] is None


def test_zero_latency_model_does_not_enable_cp():
    coefs = UTILS.load_coefs(arch="m890p")
    for row in coefs["kernels"].values():
        row.update(a=0.0, b=0.0, c=0.0)
    result = DECISION.decide(
        num_chunks=[128], num_v_heads=48, P=39, coefs=coefs,
        is_train=False, debug=True,
    )
    assert result["nocp_pred_ms"] == 0.0
    assert result["best_cp_ms"] >= 0.0
    assert result["use_cp"] is False
    assert result["lcp"] is None


def test_clamping_preserves_cp_when_genuinely_faster():
    result = DECISION.decide(
        num_chunks=[128], num_v_heads=48, P=39, arch="m890p", debug=True,
    )
    assert result["best_cp_ms"] >= 0.0
    assert result["use_cp"] is True
    assert result["lcp"] == result["best_cp_lcp"]
    assert result["best_cp_ms"] < result["nocp_pred_ms"] * (1.0 - 0.05)


def test_batched_gate_tensor_is_averaged_per_head():
    # Leading batch dimension must be averaged together with time: -0.1 and
    # -0.3 average to -0.2 per head, which yields warmup=1 for chunk=64.
    g = torch.stack([
        torch.full((8192, 4), -0.1),
        torch.full((8192, 4), -0.3),
    ])
    got = DECISION.decide(
        seq_lens=[8192, 8192], num_v_heads=4, arch="m890p",
        g=g, is_train=False, debug=True,
    )
    expected = DECISION.decide(
        seq_lens=[8192, 8192], num_v_heads=4, arch="m890p",
        warmup_per_head=[1, 1, 1, 1], is_train=False, debug=True,
    )
    assert got == expected


def test_gate_tensor_averaging_supports_2d_and_1d_shapes():
    expected = DECISION.decide(
        seq_lens=[8192, 8192], num_v_heads=4, arch="m890p",
        warmup_per_head=[2, 2, 2, 2], is_train=False, debug=True,
    )
    for g in (
        torch.full((16384, 4), -0.1),  # flattened [T_total, H]
        torch.full((4,), -0.1),        # per-head [H]
    ):
        got = DECISION.decide(
            seq_lens=[8192, 8192], num_v_heads=4, arch="m890p",
            g=g, is_train=False, debug=True,
        )
        assert got == expected


def test_generator_candidates_are_materialized():
    got = DECISION.decide(
        num_chunks=[10], num_v_heads=4, P=39, arch="m890p",
        is_train=False, candidates=(s for s in (5, 4, 4)), debug=True,
    )
    expected = DECISION.decide(
        num_chunks=[10], num_v_heads=4, P=39, arch="m890p",
        is_train=False, candidates=[4, 5], debug=True,
    )
    assert got == expected
    assert [s for s, _ in got["sweep"]] == [4, 5]
