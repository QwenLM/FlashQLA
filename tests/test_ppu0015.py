# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
"""PPU dispatch, forced CP training, padding and float16 checks."""
import pytest
import torch

from gdr_common import (
    HEAD_DIM_K,
    HEAD_DIM_V,
    CHUNK_SIZE,
    REF_DTYPE,
    DEVICE,
    chunk_gated_delta_rule_fwd_qla,
    chunk_gated_delta_rule_bwd_qla,
    chunk_gated_delta_rule_fwd_ref,
    chunk_gated_delta_rule_bwd_ref,
    make_inputs,
    assert_relative,
)
from flash_qla.utils import l2norm

pytestmark = [pytest.mark.gpu, pytest.mark.m890p]


def test_dispatch_m890p():
    import flash_qla.ops.gated_delta_rule.chunk as chunk_mod

    assert CHUNK_SIZE == 64
    assert chunk_mod.CHUNK_SIZE == 64
    assert chunk_mod.fused_gdr_dh.__module__.endswith("ppu.cp_bwd")
    assert chunk_mod.aggregate_card_state.__module__.endswith("ppu.cp_fwd")
    assert chunk_mod.fused_gdr_fwd.__module__.endswith("ppu.fused_fwd")
    assert chunk_mod.fused_gdr_bwd.__module__.endswith("ppu.fused_bwd")
    assert chunk_mod.fused_gdr_h.__module__.endswith("ppu.prepare_h")
    assert chunk_mod.kkt_solve.__module__.endswith("ppu.kkt_solve")
    assert chunk_mod.correct_initial_states.__module__.endswith("ppu.cp_fwd")
    # codegen target: cuda/sm_89 pin on NVIDIA Ada; tilelang's native
    # auto-detected ppu target on PPU M890P (its cuda pipeline is unavailable).
    from flash_qla.ops.gated_delta_rule.chunk.ppu import (
        tilelang_fused_chunk_gdr_fwd, tilelang_fused_chunk_gdr_bwd,
        tilelang_prepare_dh, _PPU_TARGET,
    )
    assert tilelang_fused_chunk_gdr_fwd.target == _PPU_TARGET
    assert tilelang_fused_chunk_gdr_bwd.target == _PPU_TARGET
    assert tilelang_prepare_dh.target == _PPU_TARGET


# T=1000 leaves a 40-row tail tile across block_DV 64/64/128; fp64 reference plus 20 bitwise repeats.
@pytest.mark.parametrize(
    "num_v_heads", [8, 16, 32], ids=["hv8", "hv16", "hv32"]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
def test_fwd_partial_tile_layout(num_v_heads, dtype, state_v_first):
    (
        q,
        k,
        v,
        g,
        beta,
        _,
        h0_ref,
        _,
        h0_qla,
        _,
        cu_seqlens,
        scale,
    ) = make_inputs(
        1,
        1000,
        4,
        num_v_heads,
        True,
        [0, 1000],
        True,
        state_v_first,
    )
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    _, o_ref, _, h_ref, s_ref = chunk_gated_delta_rule_fwd_ref(
        q=q.double(),
        k=k.double(),
        v=v.double(),
        g=g.double(),
        beta=beta.double(),
        scale=scale,
        initial_state=h0_ref,
        cu_seqlens=cu_seqlens,
        chunk_size=CHUNK_SIZE,
    )
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=h0_qla,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        output_h=True,
        auto_cp=False,
        state_v_first=state_v_first,
    )
    _, _, o_qla, h_qla, s_qla, _ = chunk_gated_delta_rule_fwd_qla(**kwargs)
    assert_relative(o_qla, o_ref, "o_qla (partial tile)")
    assert_relative(
        h_qla.transpose(-1, -2) if state_v_first else h_qla,
        h_ref,
        "h_qla (partial tile)",
    )
    assert_relative(
        s_qla.transpose(-1, -2) if state_v_first else s_qla,
        s_ref,
        "s_qla (partial tile)",
    )
    expected = tuple(t.clone() for t in (o_qla, h_qla, s_qla))
    torch.cuda.synchronize()
    for _ in range(20):
        _, _, o_repeat, h_repeat, s_repeat, _ = chunk_gated_delta_rule_fwd_qla(**kwargs)
        torch.cuda.synchronize()
        assert all(
            torch.equal(first, repeat)
            for first, repeat in zip(expected, (o_repeat, h_repeat, s_repeat))
        )


# Zero-length segment must pass h0 through (or zeros); branchless prefix views make it a zero-row view.
@pytest.mark.parametrize("num_v_heads", [16, 32], ids=["hv16", "hv32"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("use_h0", [False, True], ids=["no_h0", "h0"])
@pytest.mark.parametrize(
    "empty_first", [False, True], ids=["empty_last", "empty_first"]
)
def test_fwd_empty_sequence(num_v_heads, dtype, state_v_first, use_h0, empty_first):
    from flash_qla.ops.gated_delta_rule.chunk.ppu import fused_gdr_fwd

    torch.manual_seed(42)
    q = l2norm(torch.randn(1, 64, 4, HEAD_DIM_K, device=DEVICE, dtype=dtype))
    k = l2norm(torch.randn_like(q))
    v = torch.randn(1, 64, num_v_heads, HEAD_DIM_V, device=DEVICE, dtype=dtype)
    a = torch.randn(1, 64, num_v_heads, CHUNK_SIZE, device=DEVICE, dtype=dtype) * 0.01
    g = -torch.rand(1, 64, num_v_heads, device=DEVICE)
    beta = torch.rand_like(g)
    h0 = (
        torch.randn(2, num_v_heads, HEAD_DIM_K, HEAD_DIM_V, device=DEVICE)
        if use_h0
        else None
    )
    cu_seqlens = torch.tensor(
        [0, 0, 64] if empty_first else [0, 64, 64], device=DEVICE, dtype=torch.int32
    )
    o, _, final_state = fused_gdr_fwd(
        q=q,
        k=k,
        v=v,
        a=a,
        g=g,
        b=beta,
        initial_state=h0,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        state_v_first=state_v_first,
    )
    empty_index = 0 if empty_first else 1
    expected = h0[empty_index] if use_h0 else torch.zeros_like(final_state[empty_index])
    assert torch.equal(final_state[empty_index], expected)
    assert torch.isfinite(o).all()
    assert torch.isfinite(final_state).all()


# Tail-gate publication race on 7-row and 63/127-row tails: 20 bitwise repeats; hv8 reaches block_DV=64.
@pytest.mark.parametrize("num_v_heads", [8, 16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("tail_length", [63, 127])
def test_fwd_tail_gate_publication(num_v_heads, dtype, state_v_first, tail_length):
    from flash_qla.ops.gated_delta_rule.chunk.ppu import fused_gdr_fwd

    q, k, v, g, beta, _, h0_ref, _, h0, _, cu_seqlens, scale = make_inputs(
        1, 7 + tail_length, 4, num_v_heads, True,
        [0, 7, 7 + tail_length], True, state_v_first,
    )
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    g = torch.nn.functional.logsigmoid(torch.randn_like(g)) / 16
    _, o_ref, _, h_ref, s_ref = chunk_gated_delta_rule_fwd_ref(
        q=q.double(), k=k.double(), v=v.double(), g=g.double(), beta=beta.double(),
        scale=scale, initial_state=h0_ref, cu_seqlens=cu_seqlens,
        chunk_size=CHUNK_SIZE,
    )
    cumulative_g, a, o, h, final_state, _ = chunk_gated_delta_rule_fwd_qla(
        q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=h0,
        cu_seqlens=cu_seqlens, output_final_state=True, output_h=True,
        auto_cp=False, state_v_first=state_v_first,
    )
    assert_relative(o, o_ref, "o (tail gate)")
    assert_relative(h.transpose(-1, -2) if state_v_first else h, h_ref, "h (tail gate)")
    canonical_state = final_state.transpose(-1, -2) if state_v_first else final_state
    for sequence in range(2):
        assert_relative(canonical_state[sequence], s_ref[sequence], "state (tail gate)")
    expected = tuple(t.clone() for t in (o, h, final_state))
    a, cumulative_g = a.clone(), cumulative_g.clone()
    torch.cuda.synchronize()
    for _ in range(20):
        actual = fused_gdr_fwd(
            q=q, k=k, v=v, a=a, g=cumulative_g, b=beta, scale=scale,
            initial_state=h0, cu_seqlens=cu_seqlens,
            output_final_state=True, output_h=True, state_v_first=state_v_first,
        )
        torch.cuda.synchronize()
        assert all(torch.equal(first, repeat) for first, repeat in zip(expected, actual))


@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
def test_auto_cp_calibrated(varlen):
    """Auto CP follows the fitted M890P latency model: small-H long single-seq
    training splits (CP fills waves), large-H short inference stays off (natural
    parallelism already saturates the CUs); forcing always splits."""
    from flash_qla.ops.gated_delta_rule.chunk import _auto_intra_cp_context

    def cu_for(T):
        return torch.tensor([0, T], dtype=torch.int32, device=DEVICE) if varlen else None

    # H=4, long single seq: under-fills the CUs -> auto CP on.
    T = 16384
    k4 = torch.randn(1, T, 4, HEAD_DIM_K, dtype=torch.bfloat16, device=DEVICE)
    v4 = torch.randn(1, T, 4, HEAD_DIM_V, dtype=torch.bfloat16, device=DEVICE)
    ctx = _auto_intra_cp_context(k4, v4, cu_for(T), auto_cp=True, is_train=True, force_intra_cp=False)
    assert ctx.is_intra and not ctx.is_inter
    # H=32, short single seq inference: Be*H saturates the CUs -> auto CP off.
    T = 2048
    k32 = torch.randn(1, T, 32, HEAD_DIM_K, dtype=torch.bfloat16, device=DEVICE)
    v32 = torch.randn(1, T, 32, HEAD_DIM_V, dtype=torch.bfloat16, device=DEVICE)
    ctx = _auto_intra_cp_context(k32, v32, cu_for(T), auto_cp=True, is_train=False, force_intra_cp=False)
    assert not ctx.is_intra and not ctx.is_inter
    # forcing splits regardless of the model verdict.
    T = 16384
    k32 = torch.randn(1, T, 32, HEAD_DIM_K, dtype=torch.bfloat16, device=DEVICE)
    v32 = torch.randn(1, T, 32, HEAD_DIM_V, dtype=torch.bfloat16, device=DEVICE)
    ctx = _auto_intra_cp_context(k32, v32, cu_for(T), auto_cp=True, is_train=True, force_intra_cp=True)
    assert ctx.is_intra and not ctx.is_inter


def test_explicit_intra_cp_training():
    """Explicit intra CP forward and all six gradients match float64."""
    from flash_qla.ops.gated_delta_rule.chunk.cp import build_cp_context

    (
        q, k, v, g, beta, do,
        h0_ref, dht_ref, h0_qla, dht_qla,
        cu_seqlens, scale,
    ) = make_inputs(
        1, 4096, 4, 4, True, [0, 4096], use_h0=True, state_v_first=False,
    )
    ctx = build_cp_context(
        cu_seqlens, enable_inter=False, enable_intra=True,
        num_v_heads=4, is_train=True, force_intra_cp=True,
    )
    assert ctx.is_intra, "force_intra_cp must still split for explicit contexts"

    g_ref, o_ref, A_ref, h_ref, s_ref = chunk_gated_delta_rule_fwd_ref(
        q=q.to(REF_DTYPE, copy=True),
        k=k.to(REF_DTYPE, copy=True),
        v=v.to(REF_DTYPE, copy=True),
        g=g.to(REF_DTYPE, copy=True),
        beta=beta.to(REF_DTYPE, copy=True),
        scale=scale,
        initial_state=h0_ref,
        cu_seqlens=cu_seqlens,
        chunk_size=CHUNK_SIZE,
    )
    g_qla, A_qla, o_qla, _, s_qla, _ = chunk_gated_delta_rule_fwd_qla(
        q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=h0_qla,
        cu_seqlens=cu_seqlens, output_final_state=True, output_h=False,
        cp_context=ctx,
    )
    assert_relative(o_qla, o_ref, "o_qla (explicit intra CP)")
    assert_relative(s_qla, s_ref, "s_qla (explicit intra CP)")

    expected = chunk_gated_delta_rule_bwd_ref(
        q.double(), k.double(), v.double(), g_ref, beta.double(), A_ref,
        scale, h0_ref, do.double(), dht_ref, cu_seqlens, chunk_size=CHUNK_SIZE,
    )
    actual = chunk_gated_delta_rule_bwd_qla(
        q, k, v, g_qla, beta, A_qla, do, dht_qla,
        scale, h0_qla, cu_seqlens, False, True, cp_context=ctx,
    )
    for name, got, ref in zip(("dq", "dk", "dv", "db", "dg", "dh0"), actual, expected):
        assert_relative(got, ref, name)


@pytest.mark.parametrize("force_cp", [False, True], ids=["noncp", "cp"])
@pytest.mark.parametrize("use_h0", [False, True], ids=["no_h0", "h0"])
def test_fp16_e2e_autograd(use_h0, force_cp):
    """Public autograd API in float16 (unit suite covers bfloat16 only)."""
    from flash_qla.ops.gated_delta_rule import chunk_gated_delta_rule

    torch.manual_seed(42)
    B, T, Hk, Hv = 1, 1024, 2, 4
    dtype = torch.float16
    cu_seqlens = torch.tensor([0, 500, 1024], dtype=torch.int32, device=DEVICE)
    nseq = 2

    q = l2norm(torch.randn(B, T, Hk, HEAD_DIM_K, dtype=dtype, device=DEVICE))
    k = l2norm(torch.randn(B, T, Hk, HEAD_DIM_K, dtype=dtype, device=DEVICE))
    v = torch.randn(B, T, Hv, HEAD_DIM_V, dtype=dtype, device=DEVICE)
    g = -torch.rand(B, T, Hv, dtype=torch.float32, device=DEVICE) * 0.5
    beta = torch.randn(B, T, Hv, dtype=torch.float32, device=DEVICE).sigmoid()
    do = torch.randn_like(v)
    h0 = (
        torch.randn(nseq, Hv, HEAD_DIM_K, HEAD_DIM_V, dtype=torch.float32, device=DEVICE)
        if use_h0 else None
    )
    dht = (
        torch.randn(nseq, Hv, HEAD_DIM_K, HEAD_DIM_V, dtype=torch.float32, device=DEVICE) / 8
        if use_h0 else None
    )
    scale = HEAD_DIM_K ** -0.5

    # float64 reference
    g_ref, o_ref, A_ref, _, s_ref = chunk_gated_delta_rule_fwd_ref(
        q=q.to(REF_DTYPE, copy=True),
        k=k.to(REF_DTYPE, copy=True),
        v=v.to(REF_DTYPE, copy=True),
        g=g.to(REF_DTYPE, copy=True),
        beta=beta.to(REF_DTYPE, copy=True),
        scale=scale,
        initial_state=h0,
        cu_seqlens=cu_seqlens,
        chunk_size=CHUNK_SIZE,
    )
    dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dh0_ref = chunk_gated_delta_rule_bwd_ref(
        q.to(REF_DTYPE, copy=True),
        k.to(REF_DTYPE, copy=True),
        v.to(REF_DTYPE, copy=True),
        g_ref,
        beta.to(REF_DTYPE, copy=True),
        A_ref.to(REF_DTYPE, copy=True),
        scale, h0,
        do.to(REF_DTYPE, copy=True),
        dht, cu_seqlens,
        chunk_size=CHUNK_SIZE,
    )

    # fp16 autograd through the public API
    q_g = q.detach().clone().requires_grad_(True)
    k_g = k.detach().clone().requires_grad_(True)
    v_g = v.detach().clone().requires_grad_(True)
    g_g = g.detach().clone().requires_grad_(True)
    b_g = beta.detach().clone().requires_grad_(True)
    h0_g = h0.detach().clone().requires_grad_(True) if use_h0 else None

    o, ht = chunk_gated_delta_rule(
        q_g, k_g, v_g, g_g, b_g,
        scale=scale,
        initial_state=h0_g,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        force_intra_cp=force_cp,
    )
    assert o.dtype == dtype
    loss = (o.float() * do.float()).sum()
    if use_h0:
        loss = loss + (ht * dht).sum()
    loss.backward()

    assert_relative(o, o_ref, "o (fp16)")
    if use_h0:
        assert_relative(ht, s_ref, "ht (fp16)")
    assert_relative(q_g.grad, dq_ref, "dq (fp16)")
    assert_relative(k_g.grad, dk_ref, "dk (fp16)")
    assert_relative(v_g.grad, dv_ref, "dv (fp16)")
    assert_relative(g_g.grad, dg_ref, "dg (fp16)")
    assert_relative(b_g.grad, db_ref, "db (fp16)")
    if use_h0:
        assert_relative(h0_g.grad, dh0_ref, "dh0 (fp16)")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize(
    "num_tokens, boundaries",
    [
        (128, [0, 1, 64, 128]),
        (256, [0, 73, 115, 209]),
        (256, [0, 73, 115, 192]),
        (1024, [0, 73, 115, 209]),
    ],
    ids=["short-aligned", "tail-partial", "tail-aligned", "tail-long"],
)
def test_varlen_dg_and_padding(dtype, state_v_first, num_tokens, boundaries, monkeypatch):
    """Check deterministic dg and zero padding with NaN-poisoned allocations."""
    from test_gdr_unit import _run_fwd, _run_bwd

    (
        q, k, v, g, beta, do,
        h0_ref, dht_ref, h0_qla, dht_qla, cu_seqlens, scale,
    ) = make_inputs(
        1, num_tokens, 2, 4, True, boundaries, True, state_v_first,
    )
    q, k, v, do = (x.to(dtype) for x in (q, k, v, do))
    empty_like = torch.empty_like

    def poisoned_empty_like(*args, **kwargs):
        return empty_like(*args, **kwargs).fill_(float("nan"))

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty_like", poisoned_empty_like)
        (
            g_ref, o_ref, A_ref, _, _, g_qla, A_qla, o_qla, _, _,
        ) = _run_fwd(
            q, k, v, g, beta, scale, h0_ref, h0_qla, cu_seqlens,
            state_v_first, False, output_h=False,
        )
        results = _run_bwd(
            q, k, v, g_ref, g_qla, beta, A_ref, A_qla, do,
            h0_ref, h0_qla, dht_ref, dht_qla, cu_seqlens, scale,
            state_v_first, False,
        )
        assert_relative(o_qla, o_ref, "o")
        for name, actual, expected in zip(
            ("dq", "dk", "dv", "db", "dg"), results[6:11], results[:5],
        ):
            assert_relative(actual, expected, name)
        for actual in (o_qla, *results[6:11]):
            assert torch.count_nonzero(actual[:, boundaries[-1]:]).item() == 0
        dg_previous = results[10].clone()
        for _ in range(16):
            dg = chunk_gated_delta_rule_bwd_qla(
                q, k, v, g_qla, beta, A_qla, do, dht_qla,
                scale, h0_qla, cu_seqlens, state_v_first, False,
            )[4]
            assert torch.equal(dg, dg_previous), "dg must be bitwise deterministic"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("use_dht", [False, True])
@pytest.mark.parametrize("mode", ["dense", "ragged", "warmup"])
def test_cp_dh(dtype, state_v_first, use_dht, mode, record_property):
    """Check dh/dh0 against the independent w/dv recurrence, including zero warmup."""
    from flash_qla.ops.gated_delta_rule.chunk import fused_gdr_dh
    from ref_gdr import torch_w_u_fwd, torch_chunk_dv_bwd, torch_chunk_gdr_bwd

    boundaries = None if mode == "dense" else [0, 1, 74, 268]
    data = make_inputs(2 if mode == "dense" else 1, 320, 2, 4,
                       mode != "dense", boundaries, True, state_v_first)
    q, k, v, g, beta, do, h0_ref, dht_ref, h0, dht, cu, scale = data
    q, k, v, do = (x.to(dtype) for x in (q, k, v, do))
    g[:] = -0.001
    g[:, :, 0] = 0
    g_ref, _, A_ref, _, _ = chunk_gated_delta_rule_fwd_ref(
        q.double(), k.double(), v.double(), g.double(), beta.double(),
        scale=scale, initial_state=h0_ref, cu_seqlens=cu, chunk_size=CHUNK_SIZE,
    )
    g_qla, A, _, _, _, _ = chunk_gated_delta_rule_fwd_qla(
        q, k, v, g, beta, scale, h0, cu, auto_cp=False,
    )
    warm = None
    if mode == "warmup":
        warm = torch.tensor([[0, 1, 1, 1], [0, 1, 2, 2], [0, 1, 2, 4]],
                            device=DEVICE, dtype=torch.int64)
    dh, dh0 = fused_gdr_dh(q, k, A, g_qla, beta, do, dht if use_dht else None,
                           scale=scale, cu_seqlens=cu, num_warmup_chunks=warm,
                           state_v_first=state_v_first)
    if state_v_first:
        dh, dh0 = dh.transpose(-1, -2), dh0.transpose(-1, -2)
    assert dh0.dtype == torch.float32 and dh.dtype == dtype
    expected_dh, expected_dh0 = torch.zeros_like(dh).double(), torch.zeros_like(dh0).double()
    w, _ = torch_w_u_fwd(k.double(), v.double(), g_ref, beta.double(), A_ref, cu)
    qh = q.double().repeat_interleave(2, dim=2)
    kh = k.double().repeat_interleave(2, dim=2)
    lengths = [320, 320] if mode == "dense" else [1, 73, 194]
    offset, chunk_offset = 0, 0
    for seq, length in enumerate(lengths):
        batch = seq if mode == "dense" else 0
        start = 0 if mode == "dense" else offset
        nchunks = (length + 63) // 64
        for head in range(4):
            count = nchunks if warm is None else min(nchunks, int(warm[seq, head]))
            terminal = dht_ref[seq:seq + 1, head:head + 1].double() if use_dht else None
            if count == 0:
                if terminal is not None:
                    expected_dh0[seq, head] = terminal[0, 0]
                continue
            stop = start + min(length, count * 64)
            sl = (slice(batch, batch + 1), slice(start, stop), slice(head, head + 1))
            qs, ks, gs, dos, ws = (x[sl] for x in (qh, kh, g_ref, do.double(), w))
            dvs = torch_chunk_dv_bwd(qs, ks, gs, dos, scale=scale)
            ref_dh, ref_dh0, _ = torch_chunk_gdr_bwd(
                qs, ks, ws, gs, dos, dvs, h0=torch.zeros_like(terminal) if use_dht
                else torch.zeros((1, 1, 128, 128), device=DEVICE, dtype=REF_DTYPE),
                dht=terminal, scale=scale,
            )
            dest = 0 if mode == "dense" else chunk_offset
            expected_dh[batch, dest:dest + count, head] = ref_dh[0, :, 0]
            expected_dh0[seq, head] = ref_dh0[0, 0]
        offset += length
        chunk_offset += nchunks
    assert_relative(dh, expected_dh, "dh")
    assert_relative(dh0, expected_dh0, "dh0")
    for name, got, ref in (("dh", dh, expected_dh), ("dh0", dh0, expected_dh0)):
        record_property("rel_" + name, (got.double() - ref).norm().item() / max(ref.norm().item(), 1e-30))
    _, only_dh0 = fused_gdr_dh(q, k, A, g_qla, beta, do, dht if use_dht else None,
                              output_dh=False, scale=scale, cu_seqlens=cu,
                              num_warmup_chunks=warm, state_v_first=state_v_first)
    assert torch.equal(only_dh0, dh0.transpose(-1, -2) if state_v_first else dh0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("cache", [False, True], ids=["recompute", "cached"])
@pytest.mark.parametrize("use_h0", [False, True])
@pytest.mark.parametrize("boundaries", [None, [0, 8192], [0, 1, 74, 4169, 8177]],
                         ids=["dense", "aligned", "ragged-padded"])
def test_forced_cp_gradients(dtype, state_v_first, cache, use_h0, boundaries, record_property):
    """Cover forced CP, GQA, cache on/off, weak/full-history heads and padded tails."""
    from flash_qla.ops.gated_delta_rule.chunk import _auto_intra_cp_context

    data = make_inputs(1, 8192, 2, 4, boundaries is not None, boundaries, use_h0, state_v_first)
    q, k, v, g, beta, do, h0_ref, dht_ref, h0, dht, cu, scale = data
    q, k, v, do = (x.to(dtype) for x in (q, k, v, do))
    g[:, :, 0] = 0
    g[:, :, 1] = -0.001
    g[:, :, 2] = -0.05
    ctx = _auto_intra_cp_context(k, v, cu, True, True, force_intra_cp=True)
    assert ctx.is_intra
    gr, ore, ar, _, sre = chunk_gated_delta_rule_fwd_ref(
        q.double(), k.double(), v.double(), g.double(), beta.double(),
        scale=scale, initial_state=h0_ref, cu_seqlens=cu, chunk_size=CHUNK_SIZE,
    )
    gq, aq, oq, _, sq, cp_cache = chunk_gated_delta_rule_fwd_qla(
        q, k, v, g, beta, scale, h0, cu, state_v_first=state_v_first,
        enable_fwd_cp_cache=cache, cp_context=ctx, is_train=True,
    )
    assert (cp_cache is not None) == cache
    actual = chunk_gated_delta_rule_bwd_qla(
        q, k, v, gq, beta, aq, do, dht, scale, h0, cu, state_v_first,
        cp_context=ctx, cp_cache=cp_cache,
    )
    expected = chunk_gated_delta_rule_bwd_ref(
        q.double(), k.double(), v.double(), gr, beta.double(), ar, scale,
        h0_ref, do.double(), dht_ref, cu, chunk_size=CHUNK_SIZE,
    )
    assert_relative(oq, ore, "CP o")
    assert_relative(sq.transpose(-1, -2) if state_v_first else sq, sre, "CP ht")
    for name, got, ref in zip(("dq", "dk", "dv", "db", "dg", "dh0"), actual, expected):
        if ref is not None:
            got = got.transpose(-1, -2) if name == "dh0" and state_v_first else got
            assert_relative(got, ref, name)
            got = got[:, :ref.shape[1]]
            record_property("rel_" + name, (got.double() - ref.double()).norm().item()
                            / max(ref.double().norm().item(), 1e-30))
        else:
            assert got is None
    if boundaries is not None:
        for tensor in (oq, *actual[:5]):
            assert torch.count_nonzero(tensor[:, boundaries[-1]:]).item() == 0


@pytest.mark.slow
def test_warmup_smoke():
    """Warm all PPU variants, including CP backward preprocessing."""
    from flash_qla.ops.gated_delta_rule.chunk import warmup

    warmup(
        num_v_heads=8, num_qk_heads=8,
        dtype=torch.bfloat16,
        training=True,
        is_varlen=True,
        enable_intra=True,
        enable_inter=False,
    )
