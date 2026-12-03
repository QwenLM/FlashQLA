# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
"""The SM count behind the launch heuristics is read for the device in use, when it is
used: importing flash_qla neither needs nor initializes a CUDA device."""
import os
import subprocess
import sys
import types

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(code, **env):
    return subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env={**os.environ, **env},
        capture_output=True, text=True,
    )


@pytest.mark.gpu
def test_import_does_not_initialize_cuda():
    result = _run(
        "import torch, flash_qla\n"
        "assert not torch.cuda.is_initialized()\n"
    )
    assert result.returncode == 0, result.stderr


def test_import_for_an_explicit_target_without_a_gpu():
    result = _run(
        "import tilelang\n"
        "from tvm.target import Target\n"
        "with Target({'kind': 'cuda', 'arch': 'sm_90a'}):\n"
        "    import flash_qla\n",
        CUDA_VISIBLE_DEVICES="",
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.gpu
def test_intra_cp_decision_uses_the_sm_count_of_the_sequences_device(monkeypatch):
    from flash_qla.ops.gated_delta_rule.chunk.cp import context

    cu_seqlens = torch.tensor([0, 4096], dtype=torch.int32, device="cuda")
    get_device_properties = torch.cuda.get_device_properties

    def fake_properties(device=None):
        if device == cu_seqlens.device:
            return types.SimpleNamespace(multi_processor_count=7)
        return get_device_properties(device)

    decision_inputs = {}

    def decide(**kwargs):
        decision_inputs.update(kwargs)
        return False, None

    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_properties)
    monkeypatch.setattr(context, "AUTOCP_MODEL", True)
    monkeypatch.setattr(context, "autocp_decide", decide)
    context._calc_intra_cp_seqs(
        raw_cu_seqlens=cu_seqlens, chunk_size=context.CHUNK_SIZE, num_v_heads=4,
    )

    assert decision_inputs["P"] == 7
