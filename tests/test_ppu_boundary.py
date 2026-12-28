# Licensed under the MIT License [see LICENSE for details]
"""Compare the M890P inter-card boundary with the full TileLang scan."""

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.m890p]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("heads,world", [(4, 5), (32, 64)])
def test_packed_boundary(heads, world, reverse):
    from flash_qla.ops.gated_delta_rule.chunk.ppu import (
        correct_initial_states,
        correct_terminal_states,
    )

    gen = torch.Generator(device="cuda").manual_seed(283)
    hm = torch.randn(world, 2, heads, 128, 128, device="cuda", generator=gen) * 0.06
    gathered = hm.flatten(0, 1)
    mask = torch.ones(world, heads, dtype=torch.bool, device="cuda")
    seq_map = torch.tensor([0, world], dtype=torch.int32, device="cuda")
    reference = correct_terminal_states if reverse else correct_initial_states
    expected = reference(
        None, hm[:, 0].contiguous(), hm[:, 1].contiguous(), mask, seq_map
    )
    h_slot = torch.arange(world, dtype=torch.int32, device="cuda") * 2
    m_slot = h_slot + 1
    for rank in range(world):
        out_slot = torch.full_like(h_slot, -1)
        out_slot[rank] = 0
        actual = reference(
            None, gathered, gathered, None, seq_map,
            h_slot=h_slot, m_slot=m_slot, out_slot=out_slot,
        )
        torch.testing.assert_close(actual, expected[rank], atol=0, rtol=0)


@pytest.mark.parametrize("reverse", [False, True])
def test_partial_rank_range(monkeypatch, reverse):
    from flash_qla.ops.gated_delta_rule import chunk
    from flash_qla.ops.gated_delta_rule.chunk.cp import preprocess as cp
    from flash_qla.ops.gated_delta_rule.chunk.cp.context import FlashQLACPContext

    # A document spans ranks 1..4 inside a larger group. Neither the local
    # slot nor slots belonging to the two other documents may enter the fold.
    gen = torch.Generator(device="cuda").manual_seed(792)
    hm = torch.randn(6, 2, 8, 128, 128, device="cuda", generator=gen) * 0.05
    ctx = FlashQLACPContext(
        is_inter=True,
        cu_seqlens=torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32),
        is_first_rank=False,
        is_last_rank=False,
        pre_num_ranks=2,
        post_num_ranks=2,
    )
    monkeypatch.setattr(cp.dist, "get_rank", lambda group: 2 if reverse else 3)
    monkeypatch.setattr(
        cp,
        "all_gather_into_tensor",
        lambda t, group: (hm.view(t.dtype).view(6, *t.shape), None),
    )
    fn = cp._inter_correct_bwd if reverse else cp._inter_correct_fwd
    m = hm[0, 1] if reverse else hm[:2, 1]
    args = (hm[:2, 0], m, torch.ones_like(hm[:2, 0]), ctx, False)
    actual = fn(*args)
    assert chunk._CP_SUPPORTS_SLOT_SCAN
    monkeypatch.setattr(chunk, "_CP_SUPPORTS_SLOT_SCAN", False)
    expected = fn(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_full_chunks_prepare_dh():
    from flash_qla.ops.gated_delta_rule.chunk.ppu import fused_gdr_dh

    gen = torch.Generator(device="cuda").manual_seed(81)

    def tensor(width):
        return (
            torch.randn(
                1, 1024, 32, width, device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.03
        )

    counts = torch.arange(32, device="cuda", dtype=torch.int32).remainder(17)[None, :]
    kwargs = {
        "q": tensor(128),
        "k": tensor(128),
        "a": tensor(64),
        "do": tensor(128),
        "g": -torch.rand((1, 1024, 32), device="cuda", generator=gen),
        "b": torch.rand((1, 1024, 32), device="cuda", generator=gen),
        "output_dh": False,
        "cu_seqlens": torch.tensor([0, 1024], device="cuda", dtype=torch.int32),
        "num_warmup_chunks": counts,
    }
    _, expected = fused_gdr_dh(**kwargs)
    _, actual = fused_gdr_dh(**kwargs, full_chunks=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("reverse", [False, True])
def test_sparse_slot_tail(reverse):
    """Neither write falls in the final 128 positions in scan order."""
    from flash_qla.ops.gated_delta_rule.chunk.ppu import (
        correct_initial_states,
        correct_terminal_states,
    )

    scan = correct_terminal_states if reverse else correct_initial_states
    n = 131
    h = torch.randn(n, 1, 128, 128, device="cuda")
    m = torch.zeros_like(h)
    seq = torch.tensor([0, n], device="cuda", dtype=torch.int64)
    rows = torch.arange(n, device="cuda")
    out = torch.full_like(rows, -1)
    first, second = (n - 1, n - 2) if reverse else (0, 1)
    out[first], out[second] = 1, 0
    actual = scan(
        None, h, m, None, seq,
        h_slot=rows, m_slot=rows, out_slot=out, is_zigzag=True,
    )
    torch.testing.assert_close(actual[0], h[first], atol=0, rtol=0)
    torch.testing.assert_close(actual[1], torch.zeros_like(h[first]), atol=0, rtol=0)
    with pytest.raises(ValueError, match="supplied together"):
        scan(None, h, m, None, seq, h_slot=rows)
