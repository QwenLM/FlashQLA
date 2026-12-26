# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

# Built-in kernel warmup (ahead-of-time JIT precompilation).
from __future__ import annotations

import math
import warnings

import torch


def _idx(x: list[int], device, dtype=torch.int64) -> torch.Tensor:
    return torch.tensor(x, dtype=dtype, device=device)


def _io(nseq, S, H, Hg, K, V, chunk_size, dtype, gate_dtype, beta_dtype, device):
    T = nseq * S
    q = torch.randn(1, T, Hg, K, dtype=dtype, device=device)
    k = torch.randn(1, T, Hg, K, dtype=dtype, device=device)
    v = torch.randn(1, T, H, V, dtype=dtype, device=device)
    a = torch.randn(1, T, H, chunk_size, dtype=dtype, device=device)
    g = torch.randn(1, T, H, dtype=gate_dtype, device=device)
    b = torch.randn(1, T, H, dtype=beta_dtype, device=device)
    do = torch.randn(1, T, H, V, dtype=dtype, device=device)
    return q, k, v, a, g, b, do


def _h0(nseq, H, K, V, state_v_first, device):
    return torch.randn(
        (nseq, H, V, K) if state_v_first else (nseq, H, K, V),
        dtype=torch.float32, device=device,
    )


def _cp_meta(P, S, H, device, idtype):
    cu = _idx([i * S for i in range(P + 1)], device, idtype)  # [P+1] partition bounds
    cp_seq_map = _idx([0] * P, device, idtype)                # [P] every partition -> raw seq 0
    raw_cu = _idx([0, P * S], device, idtype)                 # [2] single raw sequence
    seq_map_r2c = _idx([0, P], device, idtype)                # [raw_batch+1]
    ht_mask = torch.zeros(P, dtype=torch.bool, device=device)
    ht_mask[-1] = True
    ht_mask_bwd = torch.zeros(P, dtype=torch.bool, device=device)
    ht_mask_bwd[0] = True
    return cu, cp_seq_map, raw_cu, seq_map_r2c, ht_mask, ht_mask_bwd


# ---------------------------------------------------------------------------
# non-CP path
# ---------------------------------------------------------------------------
def _layout(cfg, rb, S, is_varlen):
    """Build dummy inputs for ``rb`` sequences/partitions of ``S`` tokens, in the
    requested layout. Returns (q, k, v, a, g, b, do, cu, h0)."""
    H, Hg, K, V, cs = cfg.H, cfg.Hg, cfg.K, cfg.V, cfg.chunk_size
    q, k, v, a, g, b, do = _io(rb, S, H, Hg, K, V, cs, cfg.dtype,
                               cfg.gate_dtype, cfg.beta_dtype, cfg.device)
    h0 = _h0(rb, H, K, V, cfg.state_v_first, cfg.device) if cfg.use_initial_state else None
    if is_varlen:
        cu = _idx([i * S for i in range(rb + 1)], cfg.device, cfg.cu_seqlens_dtype)
    else:
        # dense [rb, S, ...]; cu=None makes the dispatcher build an int32 cu.
        cu = None
        q = q.view(rb, S, Hg, K)
        k = k.view(rb, S, Hg, K)
        v = v.view(rb, S, H, V)
        a = a.view(rb, S, H, cs)
        g = g.view(rb, S, H)
        b = b.view(rb, S, H)
        do = do.view(rb, S, H, V)
    return q, k, v, a, g, b, do, cu, h0


def _warm_main(cfg, rb, q, k, v, a, g, b, do, cu, h0, cp_seq_map=None, raw_cu=None):
    from flash_qla.ops.gated_delta_rule.chunk import fused_gdr_fwd, fused_gdr_h, fused_gdr_bwd

    fwd = dict(
        q=q, k=k, v=v, a=a, g=g, b=b, scale=cfg.scale,
        output_final_state=cfg.output_final_state, output_o=True, cu_seqlens=cu,
        cp_seq_map=cp_seq_map, raw_cu_seqlens=raw_cu, state_v_first=cfg.state_v_first,
    )
    seeds = (h0,)
    if cfg.disable_recompute and cfg.enable_inter and cu is not None and h0 is None:
        # Pure inter CP supplies a corrected state on ranks that continue a document.
        seeds = (None, _h0(rb, cfg.H, cfg.K, cfg.V, cfg.state_v_first, cfg.device))
    cached = {"v_new": torch.empty_like(v)} if cfg.disable_recompute else {}
    for seed in seeds:
        # Reentrant checkpoint runs the no-grad forward before the cached replay.
        fused_gdr_fwd(**fwd, initial_state=seed)
        if cfg.disable_recompute:
            _, h, _ = fused_gdr_fwd(**fwd, initial_state=seed, output_h=True, **cached)

    # Only forward sweeps block_DV. Warm backward on the matching representative.
    if not cfg.training or rb != cfg.rb_rep:
        return
    if not cfg.disable_recompute:
        h, _, _ = fused_gdr_h(
            k=k, v=v, a=a, g=g, b=b, initial_state=h0, output_final_state=False,
            output_h=True, cu_seqlens=cu, state_v_first=cfg.state_v_first,
        )
    dht = _h0(rb, cfg.H, cfg.K, cfg.V, cfg.state_v_first, cfg.device)
    # Intra CP always supplies a corrected terminal gradient.
    for d in ((dht,) if cp_seq_map is not None else (dht, None)):
        fused_gdr_bwd(
            q=q, k=k, v=v, a=a, g=g, b=b, do=do, dht=d, h=h, scale=cfg.scale,
            cu_seqlens=cu, chunk_size=cfg.chunk_size, state_v_first=cfg.state_v_first,
            output_dh0=cfg.use_initial_state, **cached,
        )


def _warm_non_cp(cfg, is_varlen):
    from flash_qla.ops.gated_delta_rule.chunk import kkt_solve

    for S in cfg.S_list:
        for rb in cfg.rb_sweep:
            q, k, v, a, g, b, do, cu, h0 = _layout(cfg, rb, S, is_varlen)
            if rb == cfg.rb_rep:
                kkt_solve(k=k, b=b, chunk_size=cfg.chunk_size, cu_seqlens=cu)
            _warm_main(cfg, rb, q, k, v, a, g, b, do, cu, h0)


# ---------------------------------------------------------------------------
# CP path (intra / inter / combined). is_cp=True main kernel comes from intra only;
# inter contributes preprocessing-kernel variants.
# ---------------------------------------------------------------------------
def _warm_correction(cfg):
    """Compile reachable choices for the independent grid and each scan mode."""
    major, _ = torch.cuda.get_device_capability(cfg.device)
    if major == 9:
        from .hopper.cp_fwd import (
            tilelang_correct_h0, select_correction_config, tilelang_aggregate_hm,
        )
    elif major == 10:
        from .blackwell.cp_fwd import (
            tilelang_correct_h0, select_correction_config, tilelang_aggregate_hm,
        )
    else:
        return  # SM120 keeps its existing correction kernels.

    num_sms = torch.cuda.get_device_properties(cfg.device).multi_processor_count
    combined = cfg.enable_intra and cfg.enable_inter
    seeds = {False, True} if cfg.use_initial_state else {False}
    # The second-level scan receives a card state even without a user seed.
    scan_seeds = {False, True} if combined else seeds
    modes = [(False, False, True, False, False, scan_seeds)]
    if combined:
        # Both Hopper and Blackwell pair h/M columns in a dedicated scan.
        for use_raw in sorted(seeds):
            tilelang_aggregate_hm(
                H=cfg.H, h_dtype=torch.float32, m_dtype=torch.float32,
                seqlen_dtype=cfg.cu_seqlens_dtype, mask_dtype=torch.bool,
                state_v_first=cfg.state_v_first, use_raw_h0=use_raw,
            )
    if cfg.training:
        bwd_seeds = {False, True} if cfg.output_final_state else {False}
        bwd_scan_seeds = {False, True} if combined else bwd_seeds
        modes.append((True, True, True, False, False, bwd_scan_seeds))
        if combined:
            modes.append((True, True, False, True, False, bwd_seeds))

    for reverse, transpose, store_intra, store_inter, compute_m, use_seeds in modes:
        # Only Hopper's generic scan still supports a running M product.
        aggregate_kw = {"compute_m": compute_m} if major == 9 else {}
        variants = {
            select_correction_config(
                cfg.H, rb, cfg.V, num_sms=num_sms,
                **aggregate_kw,
            )
            for rb in range(1, num_sms + 1)
        }
        for use_raw in sorted(use_seeds):
            for precision, block_dv in sorted(variants):
                for use_slots in ((False, True) if cfg.enable_inter and store_intra else (False,)):
                    tilelang_correct_h0(
                        H=cfg.H, DK=cfg.K, DV=cfg.V,
                        res_dtype=torch.float32, accum_dtype="float32",
                        h_buffer_dtype=torch.float32, m_buffer_dtype=torch.float32,
                        seqlen_dtype=torch.int32 if use_slots else cfg.cu_seqlens_dtype,
                        mask_dtype=torch.bool,
                        use_raw_h0=use_raw, state_v_first=cfg.state_v_first,
                        reverse=reverse, transpose_m=transpose,
                        store_intra_h0=store_intra, store_inter_h=store_inter,
                        precision=precision, **aggregate_kw,
                        block_DV=block_dv, use_slots=use_slots,
                    )


def _warm_cp(cfg):
    from flash_qla.ops.gated_delta_rule.chunk import (
        fused_gdr_h, fused_gdr_dh, correct_initial_states,
        correct_terminal_states, get_warmup_chunks, get_warmup_chunks_bidi,
    )
    try:
        from flash_qla.ops.gated_delta_rule.chunk import aggregate_card_state
    except ImportError:
        aggregate_card_state = None

    H, K, V = cfg.H, cfg.K, cfg.V
    cs, dtype, device, svf = cfg.chunk_size, cfg.dtype, cfg.device, cfg.state_v_first
    combined = cfg.enable_intra and cfg.enable_inter and aggregate_card_state is not None

    _warm_correction(cfg)

    def io(P, S):
        return _io(P, S, H, cfg.Hg, K, V, cs, dtype, cfg.gate_dtype, cfg.beta_dtype, device)

    # (1) Exercise preprocessing / correction / dh at a
    # two-partition representative; other correction widths were compiled above.
    P = 2
    for S in cfg.S_list:
        q, k, v, a, g, b, do = io(P, S)
        cu, _, _, seq_map_r2c, ht_mask, ht_mask_bwd = _cp_meta(P, S, H, device, cfg.cu_seqlens_dtype)
        raw_h0 = _h0(1, H, K, V, svf, device) if cfg.use_initial_state else None

        # --- warmup-chunk kernels ---
        num_warmup, fallback = get_warmup_chunks(
            g=g, cu_seqlens=cu, ht_mask=ht_mask, chunk_size=cs,
        )
        # bidi: force_inter_boundaries False (intra) and/or True (inter).
        for fib in ({False} if cfg.enable_intra else set()) | ({True} if cfg.enable_inter else set()):
            get_warmup_chunks_bidi(
                g=g, cu_seqlens=cu, ht_mask_fwd=ht_mask, ht_mask_bwd=ht_mask_bwd,
                chunk_size=cs, seq_map_r2c=seq_map_r2c, force_inter_boundaries=fib,
            )

        # --- prepare_h (is_cp=True): intra uses initial_state=None (uis=F);
        #     inter uses the caller's initial_state (uis per config). ---
        uis_variants = set()
        if cfg.enable_intra:
            uis_variants.add(False)
        if cfg.enable_inter and cfg.use_initial_state:
            uis_variants.add(True)
        ht = mt = None
        for uis in uis_variants:
            h0_in = raw_h0.expand(P, *raw_h0.shape[1:]).contiguous() if uis else None
            _, ht_i, mt_i = fused_gdr_h(
                k=k, v=v, a=a, g=g, b=b, initial_state=h0_in,
                output_final_state=True, output_h=False, cu_seqlens=cu,
                num_warmup_chunks=num_warmup, state_v_first=svf,
            )
            if ht is None:
                ht, mt = ht_i, mt_i
        if ht is None:  # inter-only without initial_state still needs ht/mt below
            _, ht, mt = fused_gdr_h(
                k=k, v=v, a=a, g=g, b=b, initial_state=None,
                output_final_state=True, output_h=False, cu_seqlens=cu,
                num_warmup_chunks=num_warmup, state_v_first=svf,
            )

        # --- correction (fwd): use_raw_h0 False always; True when h0 present. ---
        correct_initial_states(
            raw_h0=None, ht_buffer=ht, mt_buffer=mt, fallback_mask=fallback,
            seq_map_r2c=seq_map_r2c, state_v_first=svf,
        )
        if cfg.use_initial_state:
            correct_initial_states(
                raw_h0=raw_h0, ht_buffer=ht, mt_buffer=mt, fallback_mask=fallback,
                seq_map_r2c=seq_map_r2c, state_v_first=svf,
            )
        if combined:
            aggregate_card_state(
                ht, mt, fallback, seq_map_r2c, raw_h0=None,
                state_v_first=svf, compute_m=True,
            )
            if cfg.use_initial_state:
                aggregate_card_state(
                    ht, mt, fallback, seq_map_r2c, raw_h0=raw_h0,
                    state_v_first=svf, compute_m=True,
                )

        # --- backward CP preprocessing ---
        if cfg.training and fused_gdr_dh is not None:
            dht_variants = {None}
            if cfg.enable_inter and cfg.output_final_state:
                dht_variants.add("dht")  # pure-inter dh gets a real dht (use_dht=T)
            dh = None
            for dv in dht_variants:
                dht = _h0(P, H, K, V, svf, device) if dv == "dht" else None
                _, dh_i = fused_gdr_dh(
                    q=q, k=k, a=a, g=g, b=b, do=do, dht=dht,
                    output_dh0=True, output_dh=False, scale=cfg.scale, cu_seqlens=cu,
                    num_warmup_chunks=num_warmup, state_v_first=svf,
                )
                if dh is None:
                    dh = dh_i
            correct_terminal_states(
                raw_dht=None, dht_buffer=dh, mt_buffer=mt, fallback_mask=fallback,
                seq_map_r2c=seq_map_r2c, state_v_first=svf,
            )
            if cfg.output_final_state:
                correct_terminal_states(
                    raw_dht=_h0(1, H, K, V, svf, device), dht_buffer=dh, mt_buffer=mt,
                    fallback_mask=fallback, seq_map_r2c=seq_map_r2c, state_v_first=svf,
                )
            if combined:
                aggregate_card_state(
                    dh, mt, fallback, seq_map_r2c, raw_h0=None,
                    state_v_first=svf, reverse=True, transpose_m=True, compute_m=False,
                )
                if cfg.output_final_state:
                    aggregate_card_state(
                        dh, mt, fallback, seq_map_r2c, raw_h0=_h0(1, H, K, V, svf, device),
                        state_v_first=svf, reverse=True, transpose_m=True, compute_m=False,
                    )

    # (2) CP main forward (is_cp=True, intra only): block_DV depends on grid, so sweep
    #     real_batch_size (partition count) and let the dispatcher pick+cache block_DV.
    if cfg.enable_intra:
        for S in cfg.S_list:
            for rb in cfg.rb_sweep:
                q, k, v, a, g, b, do = io(rb, S)
                cu, cp_seq_map, raw_cu, *_ = _cp_meta(rb, S, H, device, cfg.cu_seqlens_dtype)
                cp_h0 = _h0(rb, H, K, V, svf, device)  # dummy; CP main fwd uis=True always
                _warm_main(cfg, rb, q, k, v, a, g, b, do, cu, cp_h0, cp_seq_map, raw_cu)


# ---------------------------------------------------------------------------
# auxiliary tilelang ops on the chunk op's path
# ---------------------------------------------------------------------------
def _warm_aux(cfg):
    from flash_qla.ops.utils import chunk_local_cumsum, group_reduce_vector

    H, Hg, K = cfg.H, cfg.Hg, cfg.K
    cs, dtype, device = cfg.chunk_size, cfg.dtype, cfg.device
    S = cfg.S_list[0]
    nseq = 2
    T = nseq * S
    # Only the configured layout (varlen cu / dense cu=None), matching is_varlen.
    if cfg.is_varlen:
        cu = _idx([i * S for i in range(nseq + 1)], device, cfg.cu_seqlens_dtype)
        g_shape = (1, T, H)
    else:
        cu = None
        g_shape = (nseq, S, H)

    # forward cumsum: g in the gate dtype, reverse=False, zero_last_chunk=False.
    g_fwd = torch.randn(*g_shape, dtype=cfg.gate_dtype, device=device)
    chunk_local_cumsum(g=g_fwd, chunk_size=cs, cu_seqlens=cu)
    # backward cumsum: dg in fp32, reverse=True, zero_last_chunk=True.
    dg = torch.randn(*g_shape, dtype=torch.float32, device=device)
    chunk_local_cumsum(g=dg, chunk_size=cs, cu_seqlens=cu, reverse=True, zero_last_chunk=True)

    # group reduce only runs for GVA (Hg < H), on dq/dk-shaped buffers.
    if cfg.training and Hg < H:
        buf = torch.randn(1, T, H, K, dtype=dtype, device=device)
        group_reduce_vector(buf, Hg)


def _warm_l2norm(cfg):
    from flash_qla.utils import l2norm_fwd, l2norm_bwd

    S = cfg.S_list[0]
    x = torch.randn(1, 2 * S, cfg.Hg, cfg.K, dtype=cfg.dtype, device=cfg.device)
    y, rstd = l2norm_fwd(x)
    if cfg.training:
        l2norm_bwd(x, rstd, torch.randn_like(y))


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
class _Cfg:
    __slots__ = (
        "H", "Hg", "K", "V", "chunk_size", "dtype", "gate_dtype", "beta_dtype",
        "cu_seqlens_dtype", "device", "scale", "state_v_first", "use_initial_state",
        "output_final_state", "training", "is_varlen", "enable_intra", "enable_inter",
        "rb_sweep", "rb_rep", "S_list", "disable_recompute",
    )


def warmup(
    num_v_heads: int,
    num_qk_heads: int,
    *,
    head_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    gate_dtype: torch.dtype = torch.float32,
    beta_dtype: torch.dtype = torch.float32,
    cu_seqlens_dtype: torch.dtype = torch.int64,
    device: torch.device | int | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    use_initial_state: bool = True,
    output_final_state: bool = True,
    training: bool = True,
    is_varlen: bool = True,
    enable_intra: bool = True,
    enable_inter: bool = True,
    use_qk_l2norm_in_kernel: bool = False,
    disable_recompute: bool = False,
) -> None:
    """Precompile the CP and non-CP kernels for a given model config.

    Drives every kernel dispatcher once per static-arg combination the config
    will hit (``is_cp``, ``is_varlen``, ``has_incomplete_tile``, all forward
    ``block_DV`` buckets, and the CP preprocessing/correction kernels), populating
    tilelang's JIT cache so the first real step does not stall on compilation.

    This is compilation warmup; it is unrelated to the CP "warmup chunks"
    (``get_warmup_chunks``), which are an algorithmic quantity.

    Args:
        num_v_heads: number of value heads ``H``.
        num_qk_heads: number of query/key heads ``Hg`` (``Hg < H`` enables GVA).
        head_dim: ``K == V`` head dim (must be 128 on sm90/sm100/sm103).
        dtype: q/k/v/a dtype — ``bfloat16`` or ``float16``, must match the model.
        gate_dtype: dtype of ``g`` (and thus of ``dg``). Training requires ``float32``
            (the backward asserts an fp32 ``dg``); it is a compile key.
        beta_dtype: dtype of ``beta``; also a compile key (fp32 in the reference setup).
        cu_seqlens_dtype: dtype of ``cu_seqlens`` for the varlen/CP paths — a compile key.
            Defaults to ``int64`` to match the ``LongTensor`` API contract. (The dense,
            non-varlen path always uses an internally-built int32 and is unaffected.)
        device: CUDA device (defaults to the current one).
        scale: softmax scale; ``None`` -> ``head_dim ** -0.5`` (the production default).
        state_v_first / use_initial_state / output_final_state / training:
            must match the production call; only the hit variants are compiled.
        is_varlen: the non-CP layout — ``True`` for packed/varlen inputs with
            ``cu_seqlens`` (the usual training layout; fixed per run), ``False`` for
            a dense ``[B, T, ...]`` batch. CP always runs varlen regardless.
        enable_intra / enable_inter: which CP paths to precompile. The non-CP path
            is always precompiled; ``enable_intra and enable_inter`` additionally
            compiles the inter+intra ``aggregate_card_state`` variants (where the
            architecture provides them).
        use_qk_l2norm_in_kernel: also warm the l2norm ``torch.compile`` helpers.
        disable_recompute: compile the PPU training path that saves chunk states
            and corrected values, including the matching backward kernel.
    """
    from flash_qla.ops.gated_delta_rule.chunk import CHUNK_SIZE, _require_cache_support

    assert dtype in (torch.bfloat16, torch.float16), (
        "FlashQLA only supports bfloat16 and float16."
    )
    assert num_v_heads % num_qk_heads == 0, "num_v_heads must be divisible by num_qk_heads."
    if device is None:
        device = torch.cuda.current_device()
    device = torch.device(device) if not isinstance(device, torch.device) else device

    cfg = _Cfg()
    cfg.H, cfg.Hg = num_v_heads, num_qk_heads
    cfg.K = cfg.V = head_dim
    cfg.chunk_size = CHUNK_SIZE
    cfg.dtype, cfg.device, cfg.scale = dtype, device, scale
    cfg.gate_dtype, cfg.beta_dtype = gate_dtype, beta_dtype
    cfg.cu_seqlens_dtype = cu_seqlens_dtype
    cfg.state_v_first = state_v_first
    cfg.use_initial_state = use_initial_state
    cfg.output_final_state = output_final_state
    cfg.training = training
    cfg.disable_recompute = training and disable_recompute
    if cfg.disable_recompute:
        _require_cache_support()
    cfg.is_varlen = is_varlen
    cfg.enable_intra, cfg.enable_inter = enable_intra, enable_inter

    sm = torch.cuda.get_device_properties(device).multi_processor_count
    rb_max = max(1, math.ceil(sm / num_v_heads))
    cfg.rb_sweep = list(range(1, rb_max + 1))
    cfg.rb_rep = min(2, rb_max)
    base = 2 * CHUNK_SIZE
    cfg.S_list = [base, base + CHUNK_SIZE // 2]

    _warm_non_cp(cfg, cfg.is_varlen)
    if cfg.disable_recompute and enable_inter and not cfg.is_varlen:
        # Inter CP uses the varlen main kernel even when non-CP inputs are dense.
        _warm_non_cp(cfg, True)
    if enable_intra or enable_inter:
        if cfg.chunk_size != 64:
            warnings.warn(
                f"CP warmup skipped: the CP warmup-chunk kernels require chunk_size==64 "
                f"but this architecture uses chunk_size={cfg.chunk_size}.",
                RuntimeWarning, stacklevel=2,
            )
        else:
            _warm_cp(cfg)
    _warm_aux(cfg)
    if use_qk_l2norm_in_kernel:
        _warm_l2norm(cfg)
    torch.cuda.synchronize(device)
