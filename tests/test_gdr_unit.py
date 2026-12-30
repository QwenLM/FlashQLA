# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import pytest
import torch

from arch_utils import ARCH, caps
from gdr_common import (
    RTOL,
    HEAD_DIM_K,
    HEAD_DIM_V,
    CHUNK_SIZE,
    REF_DTYPE,
    DATA_DTYPES,
    DATA_DTYPE_IDS,
    DEVICE,
    chunk_gated_delta_rule_fwd_qla,
    chunk_gated_delta_rule_bwd_qla,
    chunk_gated_delta_rule_fwd_ref,
    chunk_gated_delta_rule_bwd_ref,
    make_inputs,
    assert_relative,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DETERMINISM_ITERS = 1000

# (B, T, Hk, Hv, varlen, cu_seqlens, check_h, long_memory)
CONFIGS = [
    # dense
    pytest.param(1, 4096, 4, 4, False, None, True, False, id="dense-H4"),
    pytest.param(1, 4096, 2, 8, False, None, True, False, id="dense-Hk2Hv8"),
    pytest.param(2, 2049, 4, 12, False, None, True, False, id="dense-B2-Hk4Hv12", marks=pytest.mark.m890p),
    pytest.param(1, 4096, 4, 16, False, None, True, False, id="dense-Hk4Hv16"),
    # varlen: explicit segments, chunk-unaligned boundaries, sub-chunk, padding, GQA
    pytest.param(1, 128, 4, 4, True, [0, 47, 128], True, False, id="vl-subchunk"),
    pytest.param(1, 4096, 4, 4, True, [0, 517, 883, 1010, 3767, 4096], True, False, id="vl-disparate"),
    pytest.param(1, 4096, 16, 32, True, [0, 410, 841, 1135, 2126, 2512, 4096], True, False, id="vl-gqa"),
    pytest.param(
        1,
        4096,
        16,
        32,
        True,
        [0, 63, 190, 445, 1020, 1787, 4088],
        True,
        False,
        id="vl-scan-order",
        marks=pytest.mark.m890p,
    ),
    pytest.param(
        1,
        5760,
        16,
        32,
        True,
        [0, 2299, 3889, 5348, 5727],
        True,
        False,
        id="vl-interleaved-heads",
        marks=pytest.mark.m890p,
    ),
    pytest.param(1, 256, 4, 4, True, [0, 73, 115, 209], True, False, id="vl-padded"),
    pytest.param(1, 128, 4, 4, True, [0, 64, 64, 128], True, False, id="vl-empty-doc"),
    # T=1000 leaves a 40-row tail tile across block_DV 64/64/128
    pytest.param(1, 1000, 4, 16, True, [0, 1000], True, False, id="vl-partial-tile"),
    # long stress: no h compare (o/s only)
    pytest.param(1, 16384, 4, 4, True, [0, 4096, 6893, 7665, 8192, 12288, 16384], False, False, id="vl-long"),
    pytest.param(1, 32768, 16, 16, False, None, False, False, id="dense-long"),
    # Long sequences with weak decay and weak beta, using normal AutoCP selection.
    *[
        pytest.param(1, T, 4, 4, True, [0, T], False, True,
                     id=f"long-memory-{T // 1024}k", marks=pytest.mark.slow)
        for T in (16384, 65536, 131072)
    ],
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_fwd(q, k, v, g, beta, scale, h0_ref, h0_qla, cu_seqlens,
             state_v_first, auto_cp, output_h=True):
    # Reference forward (float64)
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

    # QLA forward
    g_qla, A_qla, o_qla, h_qla, s_qla, _ = chunk_gated_delta_rule_fwd_qla(
        q=q, k=k, v=v, g=g, beta=beta,
        scale=scale,
        initial_state=h0_qla,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
        output_h=output_h,
        auto_cp=auto_cp,
        state_v_first=state_v_first,
    )

    return (
        g_ref, o_ref, A_ref, h_ref, s_ref,
        g_qla, A_qla, o_qla, h_qla, s_qla,
    )


def _run_bwd(q, k, v, g_ref, g_qla, beta, A_ref, A_qla, do,
             h0_ref, h0_qla, dht_ref, dht_qla, cu_seqlens, scale,
             state_v_first, auto_cp):
    # Reference backward (float64)
    dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dh0_ref = chunk_gated_delta_rule_bwd_ref(
        q.to(REF_DTYPE, copy=True),
        k.to(REF_DTYPE, copy=True),
        v.to(REF_DTYPE, copy=True),
        g_ref,
        beta.to(REF_DTYPE, copy=True),
        A_ref.to(REF_DTYPE, copy=True),
        scale,
        h0_ref,
        do.to(REF_DTYPE, copy=True),
        dht_ref,
        cu_seqlens,
        chunk_size=CHUNK_SIZE,
    )

    # QLA backward
    dq_qla, dk_qla, dv_qla, db_qla, dg_qla, dh0_qla = chunk_gated_delta_rule_bwd_qla(
        q, k, v, g_qla, beta, A_qla, do, dht_qla,
        scale, h0_qla, cu_seqlens, state_v_first, auto_cp,
    )

    return (
        dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dh0_ref,
        dq_qla, dk_qla, dv_qla, db_qla, dg_qla, dh0_qla,
    )


# ---------------------------------------------------------------------------
# Forward tests
# ---------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize(
    "batch_size, num_tokens, num_k_heads, num_v_heads, varlen, cu_seqlens_list, check_h, long_memory",
    CONFIGS,
)
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("use_h0", [False, True], ids=["no_h0", "h0"])
def test_fwd(
    batch_size, num_tokens, num_k_heads, num_v_heads,
    varlen, cu_seqlens_list, check_h, long_memory, dtype, state_v_first, use_h0,
):
    (
        q, k, v, g, beta, do,
        h0_ref, dht_ref, h0_qla, dht_qla,
        cu_seqlens, scale,
    ) = make_inputs(
        batch_size, num_tokens, num_k_heads, num_v_heads,
        varlen, cu_seqlens_list, use_h0, state_v_first,
        dtype=dtype, long_memory=long_memory,
    )

    (
        g_ref, o_ref, A_ref, h_ref, s_ref,
        g_qla, A_qla, o_qla, h_qla, s_qla,
    ) = _run_fwd(q, k, v, g, beta, scale, h0_ref, h0_qla, cu_seqlens,
                 state_v_first, auto_cp=True, output_h=check_h)

    assert_relative(o_qla, o_ref, "o_qla")
    if check_h:
        h_qla_cmp = h_qla.transpose(-1, -2) if state_v_first else h_qla
        assert_relative(h_qla_cmp, h_ref, "h_qla")
    if h0_ref is not None or long_memory:
        s_qla_cmp = s_qla.transpose(-1, -2) if state_v_first else s_qla
        assert_relative(s_qla_cmp, s_ref, "s_qla")


# ---------------------------------------------------------------------------
# Backward tests
# ---------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize(
    "batch_size, num_tokens, num_k_heads, num_v_heads, varlen, cu_seqlens_list, check_h, long_memory",
    CONFIGS,
)
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("use_h0", [False, True], ids=["no_h0", "h0"])
def test_bwd(
    batch_size, num_tokens, num_k_heads, num_v_heads,
    varlen, cu_seqlens_list, check_h, long_memory, dtype, state_v_first, use_h0,
):
    (
        q, k, v, g, beta, do,
        h0_ref, dht_ref, h0_qla, dht_qla,
        cu_seqlens, scale,
    ) = make_inputs(
        batch_size, num_tokens, num_k_heads, num_v_heads,
        varlen, cu_seqlens_list, use_h0, state_v_first,
        dtype=dtype, long_memory=long_memory,
    )

    (
        g_ref, o_ref, A_ref, h_ref, s_ref,
        g_qla, A_qla, o_qla, h_qla, s_qla,
    ) = _run_fwd(q, k, v, g, beta, scale, h0_ref, h0_qla, cu_seqlens,
                 state_v_first, auto_cp=True, output_h=False)

    (
        dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dh0_ref,
        dq_qla, dk_qla, dv_qla, db_qla, dg_qla, dh0_qla,
    ) = _run_bwd(q, k, v, g_ref, g_qla, beta, A_ref, A_qla, do,
                 h0_ref, h0_qla, dht_ref, dht_qla, cu_seqlens, scale,
                 state_v_first, auto_cp=True)

    assert_relative(dq_qla, dq_ref, "dq_qla")
    assert_relative(dk_qla, dk_ref, "dk_qla")
    assert_relative(dv_qla, dv_ref, "dv_qla")
    assert_relative(db_qla, db_ref, "db_qla")
    assert_relative(dg_qla, dg_ref, "dg_qla")
    if dht_ref is not None:
        dh0_qla_cmp = (
            dh0_qla.transpose(-1, -2)
            if state_v_first else dh0_qla
        )
        assert_relative(dh0_qla_cmp, dh0_ref, "dh0_qla")


# ---------------------------------------------------------------------------
# Backward dg precision under strong decay
# ---------------------------------------------------------------------------
# Regression guard for the lossless fp32 transpose in fused_bwd (6e5d2ea).
# With all heads decaying hard, M = dPg*Pg and M = dAb*Ab are nearly diagonal,
# so dg = rowsum(M - M^T) is near zero and a lossy bf16 transpose breaks the
# exact diagonal cancellation, leaving absolute noise that the mixed-decay
# gate in make_inputs cannot expose (its g=0 head dominates the L2 norm).
STRONG_DECAY_CONFIGS = [
    pytest.param(1, 4096, 4, 4, False, None, id="dense-H4"),
    pytest.param(1, 256, 4, 4, True, [0, 73, 115, 209], id="vl-padded"),
]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "batch_size, num_tokens, num_k_heads, num_v_heads, varlen, cu_seqlens_list",
    STRONG_DECAY_CONFIGS,
)
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("use_h0", [False, True], ids=["no_h0", "h0"])
def test_bwd_dg_strong_decay(
    batch_size, num_tokens, num_k_heads, num_v_heads,
    varlen, cu_seqlens_list, dtype, state_v_first, use_h0,
):
    (
        q, k, v, g, beta, do,
        h0_ref, dht_ref, h0_qla, dht_qla,
        cu_seqlens, scale,
    ) = make_inputs(
        batch_size, num_tokens, num_k_heads, num_v_heads,
        varlen, cu_seqlens_list, use_h0, state_v_first,
        dtype=dtype, strong_decay=True,
    )

    (
        g_ref, o_ref, A_ref, h_ref, s_ref,
        g_qla, A_qla, o_qla, h_qla, s_qla,
    ) = _run_fwd(q, k, v, g, beta, scale, h0_ref, h0_qla, cu_seqlens,
                 state_v_first, auto_cp=True, output_h=False)

    (
        dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dh0_ref,
        dq_qla, dk_qla, dv_qla, db_qla, dg_qla, dh0_qla,
    ) = _run_bwd(q, k, v, g_ref, g_qla, beta, A_ref, A_qla, do,
                 h0_ref, h0_qla, dht_ref, dht_qla, cu_seqlens, scale,
                 state_v_first, auto_cp=True)

    assert_relative(dg_qla, dg_ref, "dg_qla")
    assert_relative(dq_qla, dq_ref, "dq_qla")
    assert_relative(dk_qla, dk_ref, "dk_qla")
    assert_relative(dv_qla, dv_ref, "dv_qla")
    assert_relative(db_qla, db_ref, "db_qla")
    if dht_ref is not None:
        dh0_qla_cmp = (
            dh0_qla.transpose(-1, -2)
            if state_v_first else dh0_qla
        )
        # Under strong decay exp(g[0]) attenuates dh0 elements to ~1e-8 (below
        # fp16's 2^-24 ~= 6e-8 subnormal quantum), so fp16 needs a tiny L2 atol.
        assert_relative(
            dh0_qla_cmp, dh0_ref, "dh0_qla",
            atol=1e-5 if dtype == torch.float16 else 0.0,
        )


@pytest.mark.gpu
@pytest.mark.m890p
def test_dg_pair_precision():
    from flash_qla import chunk_gated_delta_rule

    # A single update at t=3 is read at t=7. Only the intervening gates contribute.
    value = 1 + 2**-7
    q = torch.zeros(1, 9, 2, 128, device=DEVICE, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.zeros(1, 9, 4, 128, device=DEVICE, dtype=torch.bfloat16)
    do = torch.zeros_like(v)
    g = torch.zeros(1, 9, 4, device=DEVICE, requires_grad=True)
    k[:, 3, :, 0] = v[:, 3, :, 0] = 1
    q[:, 7, :, 0] = do[:, 7, :, 0] = value
    o, _ = chunk_gated_delta_rule(q, k, v, g, torch.ones_like(g), scale=1.0, auto_cp=False)
    dg, = torch.autograd.grad(o, g, do)
    expected = torch.zeros_like(g)
    expected[:, 4:8] = value * value
    torch.testing.assert_close(dg, expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Forward CP cache
# ---------------------------------------------------------------------------
# The cache only exists once intra CP has run, so force it on. e2e drives the cache
# multi-card through the public API (on by default there); the tests above run cache-off;
# this is the single-GPU cover for the cache-on path.
CP_CACHE_CONFIGS = [
    pytest.param(1, 8192, 4, 4, False, None, id="cache-dense"),
    pytest.param(1, 8192, 4, 4, True, [0, 2048, 4096, 6144, 8192], id="cache-varlen"),
]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "batch_size, num_tokens, num_k_heads, num_v_heads, varlen, cu_seqlens_list",
    CP_CACHE_CONFIGS,
)
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
def test_cp_cache(
    batch_size, num_tokens, num_k_heads, num_v_heads,
    varlen, cu_seqlens_list, dtype, state_v_first,
):
    """Forward with enable_fwd_cp_cache fed straight into the backward must match the
    float64 reference on both halves -- stronger than a cache-on==cache-off diff."""
    (
        q, k, v, g, beta, do,
        h0_ref, dht_ref, h0_qla, dht_qla,
        cu_seqlens, scale,
    ) = make_inputs(
        batch_size, num_tokens, num_k_heads, num_v_heads,
        varlen, cu_seqlens_list, use_h0=True, state_v_first=state_v_first,
        dtype=dtype,
    )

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
    dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dh0_ref = chunk_gated_delta_rule_bwd_ref(
        q.to(REF_DTYPE, copy=True),
        k.to(REF_DTYPE, copy=True),
        v.to(REF_DTYPE, copy=True),
        g_ref,
        beta.to(REF_DTYPE, copy=True),
        A_ref.to(REF_DTYPE, copy=True),
        scale, h0_ref,
        do.to(REF_DTYPE, copy=True),
        dht_ref, cu_seqlens,
        chunk_size=CHUNK_SIZE,
    )

    g_qla, A_qla, o_qla, _, s_qla, cp_cache = chunk_gated_delta_rule_fwd_qla(
        q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=h0_qla,
        cu_seqlens=cu_seqlens, output_final_state=True, output_h=False,
        state_v_first=state_v_first, force_intra_cp=True, enable_fwd_cp_cache=True,
    )
    assert cp_cache is not None, "enable_fwd_cp_cache=True produced no cache"

    dq_qla, dk_qla, dv_qla, db_qla, dg_qla, dh0_qla = chunk_gated_delta_rule_bwd_qla(
        q, k, v, g_qla, beta, A_qla, do, dht_qla,
        scale, h0_qla, cu_seqlens, state_v_first, True,
        cp_cache=cp_cache, force_intra_cp=True,
    )

    assert_relative(o_qla, o_ref, "o_qla")
    s_qla_cmp = s_qla.transpose(-1, -2) if state_v_first else s_qla
    assert_relative(s_qla_cmp, s_ref, "s_qla")
    assert_relative(dq_qla, dq_ref, "dq_qla")
    assert_relative(dk_qla, dk_ref, "dk_qla")
    assert_relative(dv_qla, dv_ref, "dv_qla")
    assert_relative(db_qla, db_ref, "db_qla")
    assert_relative(dg_qla, dg_ref, "dg_qla")
    if dht_ref is not None:
        dh0_qla_cmp = dh0_qla.transpose(-1, -2) if state_v_first else dh0_qla
        assert_relative(dh0_qla_cmp, dh0_ref, "dh0_qla")


# ---------------------------------------------------------------------------
# Deterministic tests (run kernel many times, ensure no flaky results)
# ---------------------------------------------------------------------------

DETERMINISM_CONFIGS = [
    pytest.param(1, 4096, 2, 8, False, None, id="fixed-H8G2"),
    pytest.param(3, 4096, 4, 4, True, None, id="varlen-H4"),
    pytest.param(32, 1024, 2, 4, False, None, id="varlen-H4G2"),
]


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize(
    "batch_size, num_tokens, num_k_heads, num_v_heads, varlen, cu_seqlens_list",
    DETERMINISM_CONFIGS,
)
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
def test_fwd_deterministic(
    batch_size, num_tokens, num_k_heads, num_v_heads,
    varlen, cu_seqlens_list, dtype,
):
    (
        q, k, v, g, beta, do,
        h0_ref, dht_ref, h0_qla, dht_qla,
        cu_seqlens, scale,
    ) = make_inputs(
        batch_size, num_tokens, num_k_heads, num_v_heads,
        varlen, cu_seqlens_list, use_h0=True, state_v_first=False,
        dtype=dtype,
    )

    (
        g_ref, o_ref, A_ref, h_ref, s_ref,
        g_qla, A_qla, o_qla, h_qla, s_qla,
    ) = _run_fwd(q, k, v, g, beta, scale, h0_ref, h0_qla, cu_seqlens,
                 state_v_first=False, auto_cp=True)

    for i in range(DETERMINISM_ITERS):
        _, _, o_qla_i, _, s_qla_i, _ = chunk_gated_delta_rule_fwd_qla(
            q, k, v, g, beta, scale, h0_qla, cu_seqlens,
            True, False, True, False,
        )
        assert_relative(o_qla_i, o_ref, f"o_qla iter {i}")
        assert_relative(s_qla_i, s_ref, f"s_qla iter {i}")


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize(
    "batch_size, num_tokens, num_k_heads, num_v_heads, varlen, cu_seqlens_list",
    DETERMINISM_CONFIGS,
)
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
def test_bwd_deterministic(
    batch_size, num_tokens, num_k_heads, num_v_heads,
    varlen, cu_seqlens_list, dtype,
):
    (
        q, k, v, g, beta, do,
        h0_ref, dht_ref, h0_qla, dht_qla,
        cu_seqlens, scale,
    ) = make_inputs(
        batch_size, num_tokens, num_k_heads, num_v_heads,
        varlen, cu_seqlens_list, use_h0=True, state_v_first=False,
        dtype=dtype,
    )

    (
        g_ref, o_ref, A_ref, h_ref, s_ref,
        g_qla, A_qla, o_qla, h_qla, s_qla,
    ) = _run_fwd(q, k, v, g, beta, scale, h0_ref, h0_qla, cu_seqlens,
                 state_v_first=False, auto_cp=True)

    (
        dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dh0_ref,
        _, _, _, _, _, _,
    ) = _run_bwd(q, k, v, g_ref, g_qla, beta, A_ref, A_qla, do,
                 h0_ref, h0_qla, dht_ref, dht_qla, cu_seqlens, scale,
                 state_v_first=False, auto_cp=True)

    for i in range(DETERMINISM_ITERS):
        dq_i, dk_i, dv_i, db_i, dg_i, dh0_i = chunk_gated_delta_rule_bwd_qla(
            q, k, v, g_qla, beta, A_qla, do, dht_qla,
            scale, h0_qla, cu_seqlens, False, True,
        )
        assert_relative(dq_i, dq_ref, f"dq iter {i}")
        assert_relative(dk_i, dk_ref, f"dk iter {i}")
        assert_relative(dv_i, dv_ref, f"dv iter {i}")
        assert_relative(dg_i, dg_ref, f"dg iter {i}")
        assert_relative(db_i, db_ref, f"db iter {i}")
        if dht_ref is not None:
            assert_relative(dh0_i, dh0_ref, f"dh0 iter {i}")


@pytest.mark.gpu
@pytest.mark.m890p
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_ppu_scan_layout(dtype):
    from flash_qla.ops.gated_delta_rule.chunk.ppu.utils import (
        prefetch_scan_counts,
        prepare_scan_layout,
        scan_offsets,
    )
    from flash_qla.utils.index import prepare_varlen_metadata

    bounds = torch.tensor([0, 63, 190, 445, 1020, 1787, 4088], dtype=dtype)
    cu = bounds.to(DEVICE)
    offsets, total, counts = prepare_scan_layout(cu, 64)
    assert offsets.tolist() == [0, 1, 3, 7, 16, 28, 64]
    assert total == 64 and counts == (1, 2, 4, 9, 12, 36)

    prepare_varlen_metadata(cu, bounds)
    prepared, prepared_total, _ = prepare_scan_layout(cu, 64)
    assert prepared_total == total
    prefetch_scan_counts(prepared)
    torch.cuda.current_stream().synchronize()
    scheduled, used = scan_offsets(prepared, (), 32)
    assert used
    torch.testing.assert_close(scheduled, scan_offsets(offsets, counts, 32)[0])

    # Warm the permutation on one stream and capture on another.
    torch.cuda.current_stream().synchronize()
    scan_offsets(prepared, (), 32)
    cold = prepared.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        direct, cold_used = scan_offsets(cold, counts, 32)
        replay, warm_used = scan_offsets(prepared, (), 32)
    assert direct is cold and not cold_used
    assert warm_used
    graph.replay()
    torch.testing.assert_close(replay, scheduled)


@pytest.mark.gpu
@pytest.mark.m890p
def test_packed_scan_order():
    from flash_qla.ops.gated_delta_rule.chunk.ppu.utils import (
        _scan_order,
        scan_offsets,
    )

    counts = (1, 2, 4, 9, 12, 36)
    offsets = torch.tensor([0, 1, 3, 7, 16, 28, 64], dtype=torch.int32, device=DEVICE)
    scans, reordered = scan_offsets(offsets, counts, 32)
    assert reordered
    assert torch.equal(scans[: len(offsets)], offsets)
    assert scans[len(offsets) :].tolist() == [
        seq * 32 + h for seq in reversed(range(len(counts))) for h in range(32)
    ]
    assert not _scan_order((1, 2, 5, 512), 32, 39)  # small relative gain
    assert not _scan_order((1, 2, 3, 4), 32, 39)  # one chunk saved
    assert not _scan_order((113, 111, 215, 75), 32, 39)  # longer final wave
    assert not _scan_order((1, 0, 5, 24), 32, 39)


@pytest.mark.m890p
@pytest.mark.parametrize("counts, heads", [((36, 25, 23, 6), 32), ((41, 37, 19), 48)])
def test_packed_head_interleaving(counts, heads):
    from flash_qla.ops.gated_delta_rule.chunk.cp.autocp.utils import schedule_depth
    from flash_qla.ops.gated_delta_rule.chunk.ppu.utils import _scan_order

    # Both packs are already longest first. A shorter schedule requires
    # interleaving heads without dropping or duplicating any state scan.
    slots = 39
    order = _scan_order(counts, heads, slots)
    assert sorted(order) == list(range(len(counts) * heads))
    original = schedule_depth(((n, 1) for n in counts), heads, slots)
    planned = schedule_depth(((counts[i // heads], 1) for i in order), 1, slots)
    assert planned < original


@pytest.mark.gpu
def test_prepare_chunk_indices_preserves_empty_documents():
    from flash_qla.utils import prepare_chunk_indices
    from flash_qla.utils.index import prepare_varlen_metadata

    cu = torch.tensor([0, 64, 64, 128], device=DEVICE, dtype=torch.int32)
    indices = prepare_chunk_indices(cu, CHUNK_SIZE)
    assert indices.tolist() == [[0, 0], [2, 0]]

    cu2 = cu.clone()
    prepare_varlen_metadata(cu2, cu2.cpu(), is_train=False)
    assert cu2._flash_qla_prepared_varlen.chunk_indices.tolist() == [[0, 0], [2, 0]]
# ---------------------------------------------------------------------------
# Partial-tile layouts: fp16 + block_DV sweep + bitwise repeats
# ---------------------------------------------------------------------------
# T=1000 leaves a 40-row tail tile; hv 8/16/32 sweep the block_DV 64/64/128
# variants. fp64 reference plus 20 bitwise repeats (the determinism tests above
# only assert relative error).
@pytest.mark.gpu
@pytest.mark.parametrize("num_v_heads", [8, 16, 32], ids=["hv8", "hv16", "hv32"])
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
def test_fwd_partial_tile_bitwise(num_v_heads, dtype, state_v_first):
    (
        q, k, v, g, beta, _,
        h0_ref, _, h0_qla, _, cu_seqlens, scale,
    ) = make_inputs(
        1, 1000, 4, num_v_heads, True, [0, 1000], True, state_v_first,
        dtype=dtype,
    )
    _, o_ref, _, h_ref, s_ref = chunk_gated_delta_rule_fwd_ref(
        q=q.double(), k=k.double(), v=v.double(), g=g.double(), beta=beta.double(),
        scale=scale, initial_state=h0_ref, cu_seqlens=cu_seqlens, chunk_size=CHUNK_SIZE,
    )
    kwargs = dict(
        q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=h0_qla,
        cu_seqlens=cu_seqlens, output_final_state=True, output_h=True,
        auto_cp=False, state_v_first=state_v_first,
    )
    _, _, o_qla, h_qla, s_qla, _ = chunk_gated_delta_rule_fwd_qla(**kwargs)
    assert_relative(o_qla, o_ref, "o_qla (partial tile)")
    assert_relative(
        h_qla.transpose(-1, -2) if state_v_first else h_qla,
        h_ref, "h_qla (partial tile)",
    )
    assert_relative(
        s_qla.transpose(-1, -2) if state_v_first else s_qla,
        s_ref, "s_qla (partial tile)",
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


# ---------------------------------------------------------------------------
# Tail-gate publication race
# ---------------------------------------------------------------------------
# 7-row head plus 63/127-row tails: 20 bitwise repeats of the raw fused forward;
# hv8 reaches block_DV=64. General varlen precision is covered by test_fwd.
@pytest.mark.gpu
@pytest.mark.parametrize("num_v_heads", [8, 16, 32], ids=["hv8", "hv16", "hv32"])
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("tail_length", [63, 127])
def test_fwd_tail_gate_bitwise(num_v_heads, dtype, state_v_first, tail_length):
    from flash_qla.ops.gated_delta_rule.chunk import fused_gdr_fwd

    q, k, v, g, beta, _, _, _, h0, _, cu_seqlens, scale = make_inputs(
        1, 7 + tail_length, 4, num_v_heads, True,
        [0, 7, 7 + tail_length], True, state_v_first, dtype=dtype,
    )
    g = torch.nn.functional.logsigmoid(torch.randn_like(g)) / 16
    cumulative_g, a, o, h, final_state, _ = chunk_gated_delta_rule_fwd_qla(
        q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=h0,
        cu_seqlens=cu_seqlens, output_final_state=True, output_h=True,
        auto_cp=False, state_v_first=state_v_first,
    )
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


# ---------------------------------------------------------------------------
# NaN-poisoned allocations: zero padding + bitwise-deterministic dg
# ---------------------------------------------------------------------------
# Precision on these boundaries is covered by test_fwd/test_bwd (vl-padded);
# this guards against reads of uninitialized memory and non-deterministic dg.
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize(
    "num_tokens, boundaries",
    [
        (128, [0, 1, 64, 128]),
        (256, [0, 73, 115, 209]),
        (256, [0, 73, 115, 192]),
        (1024, [0, 73, 115, 209]),
        # padding (126) exactly equals the chunk-rounding slack (63+63):
        # num_chunks*64 == num_tokens must not hide the partial tails.
        (256, [0, 65, 130]),
    ],
    ids=["short-aligned", "tail-partial", "tail-aligned", "tail-long", "tail-slack-match"],
)
def test_varlen_padding_nan_poison(dtype, state_v_first, num_tokens, boundaries, monkeypatch):
    """Zero padding and bitwise-deterministic dg with NaN-poisoned allocations."""
    (
        q, k, v, g, beta, do,
        h0_ref, dht_ref, h0_qla, dht_qla, cu_seqlens, scale,
    ) = make_inputs(
        1, num_tokens, 2, 4, True, boundaries, True, state_v_first, dtype=dtype,
    )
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
        for actual in (o_qla, *results[6:11]):
            assert torch.isfinite(actual).all()
            assert torch.count_nonzero(actual[:, boundaries[-1]:]).item() == 0
        dg_previous = results[10].clone()
        for _ in range(16):
            dg = chunk_gated_delta_rule_bwd_qla(
                q, k, v, g_qla, beta, A_qla, do, dht_qla,
                scale, h0_qla, cu_seqlens, state_v_first, False,
            )[4]
            assert torch.equal(dg, dg_previous), "dg must be bitwise deterministic"


# ---------------------------------------------------------------------------
# Forced CP gradients: GQA, weak/full-history heads, ragged padded tails
# ---------------------------------------------------------------------------
# The cache-on path is covered by test_cp_cache; this adds fp16, GQA (Hk2/Hv4),
# weak/full-history heads (g=0/-0.001/-0.05) and ragged padded boundaries.
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("use_h0", [False, True], ids=["no_h0", "h0"])
@pytest.mark.parametrize("boundaries", [None, [0, 8192], [0, 1, 74, 4169, 8177]],
                         ids=["dense", "aligned", "ragged-padded"])
def test_forced_cp_gradients(dtype, state_v_first, use_h0, boundaries):
    """Forced CP with GQA, weak/full-history heads and padded tails matches fp64."""
    data = make_inputs(
        1, 8192, 2, 4, boundaries is not None, boundaries, use_h0, state_v_first,
        dtype=dtype,
    )
    q, k, v, g, beta, do, h0_ref, dht_ref, h0, dht, cu, scale = data
    g[:, :, 0] = 0
    g[:, :, 1] = -0.001
    g[:, :, 2] = -0.05
    gr, ore, ar, _, sre = chunk_gated_delta_rule_fwd_ref(
        q.double(), k.double(), v.double(), g.double(), beta.double(),
        scale=scale, initial_state=h0_ref, cu_seqlens=cu, chunk_size=CHUNK_SIZE,
    )
    gq, aq, oq, _, sq, _ = chunk_gated_delta_rule_fwd_qla(
        q, k, v, g, beta, scale, h0, cu, state_v_first=state_v_first,
        force_intra_cp=True, is_train=True,
    )
    actual = chunk_gated_delta_rule_bwd_qla(
        q, k, v, gq, beta, aq, do, dht, scale, h0, cu, state_v_first,
        force_intra_cp=True,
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
        else:
            assert got is None
    if boundaries is not None:
        for tensor in (oq, *actual[:5]):
            assert torch.count_nonzero(tensor[:, boundaries[-1]:]).item() == 0



@pytest.mark.gpu
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("force_cp", [False, True], ids=["noncp", "cp"])
@pytest.mark.parametrize("use_h0", [False, True], ids=["no_h0", "h0"])
@pytest.mark.parametrize("use_dht", [False, True], ids=["no_dht", "dht"])
def test_e2e_autograd(dtype, use_h0, force_cp, use_dht):
    """Public autograd API end-to-end across dtypes."""
    from flash_qla.utils import l2norm
    from flash_qla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule

    torch.manual_seed(42)
    B, T, Hk, Hv = 1, 1024, 2, 4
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
        if use_dht else None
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

    # autograd through the public API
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
        output_final_state=use_dht,
        cu_seqlens=cu_seqlens,
        auto_cp=force_cp,
        force_intra_cp=force_cp,
    )
    assert o.dtype == dtype
    loss = (o.float() * do.float()).sum()
    if use_dht:
        loss = loss + (ht * dht).sum()
    loss.backward()

    tag = str(dtype).split(".")[-1]
    assert_relative(o, o_ref, f"o ({tag})")
    if use_dht:
        assert_relative(ht, s_ref, f"ht ({tag})")
    assert_relative(q_g.grad, dq_ref, f"dq ({tag})")
    assert_relative(k_g.grad, dk_ref, f"dk ({tag})")
    assert_relative(v_g.grad, dv_ref, f"dv ({tag})")
    assert_relative(g_g.grad, dg_ref, f"dg ({tag})")
    assert_relative(b_g.grad, db_ref, f"db ({tag})")
    if use_h0:
        assert_relative(h0_g.grad, dh0_ref, f"dh0 ({tag})")


@pytest.fixture
def checkpoint_inputs():
    q, k, v, g, beta, *_ = make_inputs(1, 4096, 4, 16, False, None, False, False)
    # Asymmetric decay makes the forward and backward warmup lengths differ.
    g.zero_()
    g[:, 2 * CHUNK_SIZE::3 * CHUNK_SIZE] = -11
    return q, k, v, g, beta


@pytest.mark.gpu
def test_training_fwd_without_cp_cache(checkpoint_inputs):
    from flash_qla import chunk_gated_delta_rule_fwd

    _, _, ref, _, ht_ref, _ = chunk_gated_delta_rule_fwd(
        *checkpoint_inputs, enable_fwd_cp_cache=True,
    )
    _, _, out, _, ht, cache = chunk_gated_delta_rule_fwd(*checkpoint_inputs, is_train=True)
    assert cache is None
    torch.testing.assert_close((out, ht), (ref, ht_ref), rtol=0, atol=0)


@pytest.mark.gpu
def test_cp_cache_with_inference_policy(checkpoint_inputs):
    *_, cache = chunk_gated_delta_rule_fwd_qla(
        *checkpoint_inputs, force_intra_cp=True, is_train=False, enable_fwd_cp_cache=True,
    )
    assert cache is not None
    assert cache.num_warmup_bwd is not None
    assert cache.fallback_bwd is not None


@pytest.mark.gpu
@torch.no_grad()
def test_no_grad_defaults_to_inference(checkpoint_inputs):
    from flash_qla import chunk_gated_delta_rule

    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(False)
        ref = chunk_gated_delta_rule(*checkpoint_inputs, output_final_state=True, is_train=False)
        torch.use_deterministic_algorithms(True)
        for kwargs in ({}, {"is_train": False}):
            actual = chunk_gated_delta_rule(*checkpoint_inputs, output_final_state=True, **kwargs)
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.gpu
@pytest.mark.needs_bwd
@pytest.mark.parametrize("cache", [False, True])
def test_checkpoint_training_mode(checkpoint_inputs, cache):
    from torch.utils.checkpoint import checkpoint
    from flash_qla import chunk_gated_delta_rule

    q, k, v, g, beta = checkpoint_inputs

    def block(x, is_train=None):
        # Like a projection inside the checkpoint, x * 0.5 has no grad on the first pass.
        return chunk_gated_delta_rule(
            q, k, x * 0.5, g, beta, enable_fwd_cp_cache=cache, is_train=is_train,
        )[0]

    def run(recompute):
        x = v.detach().requires_grad_()
        out = checkpoint(block, x, True, use_reentrant=True) if recompute else block(x)
        out.float().square().sum().backward()
        return out, x.grad

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.needs_bwd
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
def test_initial_state_grad_without_final_state(state_v_first):
    from flash_qla import chunk_gated_delta_rule

    q, k, v, g, beta, do, _, _, h0, _, _, _ = make_inputs(
        1, 129, 2, 4, False, None, True, state_v_first,
    )
    h0.requires_grad_()
    grads = []
    for final in (True, False):
        o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta, initial_state=h0, output_final_state=final, auto_cp=False,
            state_v_first=state_v_first,
        )
        assert (ht is not None) == final
        grads.append(torch.autograd.grad(o, h0, do)[0])
    assert torch.count_nonzero(grads[0]) > 0
    torch.testing.assert_close(grads[1], grads[0], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Backend dispatch, empty sequences, and warmup smoke
# ---------------------------------------------------------------------------

_ARCH_TO_BACKEND = {
    "M890P": "ppu",
    "SM90": "hopper",
    "SM100": "blackwell",
    "SM103": "blackwell",
    "SM120": "blackwell_sm120",
    "SM121": "blackwell_sm120",
}


@pytest.mark.gpu
def test_backend_dispatch():
    """Verify chunk module dispatches every kernel to the active architecture backend."""
    import flash_qla.ops.gated_delta_rule.chunk as chunk_mod

    backend = _ARCH_TO_BACKEND.get(ARCH)
    assert backend is not None, f"unrecognized arch: {ARCH}"
    expected_prefix = f"flash_qla.ops.gated_delta_rule.chunk.{backend}."

    assert CHUNK_SIZE == caps()["chunk_size"]
    assert chunk_mod.CHUNK_SIZE == CHUNK_SIZE
    for attr in (
        "fused_gdr_fwd",
        "fused_gdr_bwd",
        "fused_gdr_h",
        "fused_gdr_dh",
        "kkt_solve",
        "correct_initial_states",
        "correct_terminal_states",
        "aggregate_card_state",
    ):
        fn = getattr(chunk_mod, attr)
        assert fn.__module__.startswith(expected_prefix), (
            f"{attr} dispatched to {fn.__module__}, expected prefix {expected_prefix}"
        )

    if ARCH == "M890P":
        from flash_qla.ops.gated_delta_rule.chunk.ppu import (
            tilelang_fused_chunk_gdr_fwd,
            tilelang_fused_chunk_gdr_bwd,
            tilelang_prepare_dh,
            _PPU_TARGET,
        )
        assert tilelang_fused_chunk_gdr_fwd.target == _PPU_TARGET
        assert tilelang_fused_chunk_gdr_bwd.target == _PPU_TARGET
        assert tilelang_prepare_dh.target == _PPU_TARGET


# Zero-length segment must pass h0 through (or zeros) without NaN/Inf.
@pytest.mark.gpu
@pytest.mark.parametrize("num_v_heads", [16, 32], ids=["hv16", "hv32"])
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
@pytest.mark.parametrize("use_h0", [False, True], ids=["no_h0", "h0"])
@pytest.mark.parametrize(
    "empty_first", [False, True], ids=["empty_last", "empty_first"]
)
def test_fwd_empty_sequence(num_v_heads, dtype, state_v_first, use_h0, empty_first):
    from flash_qla.ops.gated_delta_rule.chunk import fused_gdr_fwd
    from flash_qla.utils import l2norm

    torch.manual_seed(42)
    q = l2norm(torch.randn(1, CHUNK_SIZE, 4, HEAD_DIM_K, device=DEVICE, dtype=dtype))
    k = l2norm(torch.randn_like(q))
    v = torch.randn(1, CHUNK_SIZE, num_v_heads, HEAD_DIM_V, device=DEVICE, dtype=dtype)
    a = torch.randn(1, CHUNK_SIZE, num_v_heads, CHUNK_SIZE, device=DEVICE, dtype=dtype) * 0.01
    g = -torch.rand(1, CHUNK_SIZE, num_v_heads, device=DEVICE)
    beta = torch.rand_like(g)
    h0 = (
        torch.randn(2, num_v_heads, HEAD_DIM_K, HEAD_DIM_V, device=DEVICE)
        if use_h0
        else None
    )
    cu_seqlens = torch.tensor(
        [0, 0, CHUNK_SIZE] if empty_first else [0, CHUNK_SIZE, CHUNK_SIZE],
        device=DEVICE,
        dtype=torch.int32,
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


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("dtype", DATA_DTYPES, ids=DATA_DTYPE_IDS)
def test_warmup_smoke(dtype):
    """Warm all kernel variants for the active architecture, including CP backward."""
    from flash_qla.ops.gated_delta_rule.chunk import warmup

    warmup(
        num_v_heads=8,
        num_qk_heads=8,
        dtype=dtype,
        training=True,
        is_varlen=True,
        enable_intra=True,
        enable_inter=False,
    )
