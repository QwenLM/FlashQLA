# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from __future__ import annotations

import csv
import functools
import math
import os
from itertools import islice

import torch

from flash_qla.utils.copy import copy_to_host

from .launch import current_arch
from .utils import (
    COEFS_DIR,
    CP_ONLY_KERNELS,
    INFER_KERNELS,
    MIN_LCP,
    TRAIN_KERNELS,
    StructFeatures,
    load_coefs,
    predict_kernel,
    seq_chunks,
    struct_features,
    warmup_from_gate_avg,
)

MAX_EVALS = 3
LADDER_BASE = 8


@functools.lru_cache(maxsize=4)
def _default_coefs(path: str | None, arch: str) -> dict:
    return load_coefs(path, arch=arch)


@functools.lru_cache(maxsize=4)
def _winners(arch: str) -> dict:
    # Measured best S per (mode, H, chunk layout) from coefs/{arch}_winners.csv;
    # empty when that arch has no table, so the decision stays purely model-based.
    path = os.path.join(COEFS_DIR, f"{arch}_winners.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {(r["mode"], int(r["H"]), r["chunks"]): int(r["S"])
                for r in csv.DictReader(f)}


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def predict(coefs: dict, feat: StructFeatures, is_train: bool = True,
            baseline: bool = False) -> float:
    priced = TRAIN_KERNELS if is_train else INFER_KERNELS
    return sum(predict_kernel(coefs, feat, k) for k in priced
               if not (baseline and k in CP_ONLY_KERNELS))


def wave_candidates(chunks, H: int, P: int, min_S: int = MIN_LCP):
    cmax, total = max(chunks), sum(chunks)
    if min_S > cmax:
        return
    last = None  # consecutive waves can share an S once the steps get small
    for w in range(1, max(1, math.ceil(total * H / (min_S * P))) + 1):
        s = min(cmax, max(min_S, math.ceil(total * H / (w * P))))
        if last is None or s < last:
            last = s
            yield s
        if s <= min_S:
            return


def ladder_candidates(chunks, min_S: int = MIN_LCP, ratio: float = 1.5):
    # S = 8 * 1.5^k (iteratively rounded) up to cmax: a shape-independent ladder, so
    # distinct S values (and their compiled kernels) are shared across shapes.
    cmax = max(chunks)
    if min_S > cmax:
        return
    out, s = {cmax}, LADDER_BASE
    while s < cmax:
        if s >= min_S:
            out.add(s)
        s = max(s + 1, round(s * ratio))
    yield from sorted(out)


def decide(cu_seqlens=None, seq_lens=None, num_chunks=None, num_v_heads=None,
           coefs=None, coefs_path=None, P=None, chunk=None, margin=0.05,
           is_train=True, min_S=MIN_LCP, max_evals=MAX_EVALS, candidates=None, ladder=None,
           prune=True, debug=False, warmup_per_head=None, g=None, arch=None):
    winners = {}
    if coefs is None:
        arch = arch or current_arch()
        coefs = _default_coefs(coefs_path, arch)
        winners = _winners(arch)
    if P is None:
        P = coefs["P"]
    if chunk is None:
        chunk = coefs["chunk"]
    if num_v_heads is None:
        raise ValueError("num_v_heads is required")

    if num_chunks is not None:
        if isinstance(num_chunks, torch.Tensor):
            num_chunks = copy_to_host(num_chunks).tolist()
        chunks = [int(c) for c in num_chunks]
    elif cu_seqlens is not None:
        chunks = seq_chunks(cu_seqlens, chunk)
    elif seq_lens is not None:
        if isinstance(seq_lens, torch.Tensor):
            seq_lens = copy_to_host(seq_lens).tolist()
        chunks = [math.ceil(int(x) / chunk) for x in seq_lens]
    else:
        raise ValueError("provide one of cu_seqlens / seq_lens / num_chunks")
    if not chunks or min(chunks) <= 0:
        raise ValueError(f"invalid sequence lengths: {chunks}")

    H, cmax = int(num_v_heads), max(chunks)
    # A measured optimum for exactly this (mode, H, chunk layout) beats the model.
    if winners and candidates is None and not debug:
        S = winners.get(("train" if is_train else "infer", H, "-".join(map(str, chunks))))
        if S is not None:
            return S > 0, S or None
    if warmup_per_head is None:
        if g is not None:
            avg_per_head = copy_to_host(g.detach().float().mean(dim=1).reshape(-1)).tolist()
            warmup_per_head = warmup_from_gate_avg(avg_per_head, chunk)
        else:
            warmup_per_head = [math.inf] * H
    elif isinstance(warmup_per_head, torch.Tensor):
        warmup_per_head = copy_to_host(warmup_per_head).tolist()
    feat_kw = dict(warmup_per_head=warmup_per_head, is_train=is_train,
                   backend=coefs["backend"])
    base_feat = struct_features(chunks, cmax, H, P, **feat_kw)
    base_t = predict(coefs, base_feat, is_train=is_train, baseline=True)

    if candidates is not None:
        cands, budget = sorted(set(candidates)), len(candidates)
    elif ladder:
        # Measured T(S) optima live at a per-part sweet spot the wave grid cannot
        # reach for small H (e.g. H=8 at 64k chunks needs w~190), so sweep S itself
        # down a fixed ladder and keep the first three wave points for the
        # under-filled regime. Truncation drops the largest S, i.e. the nearest
        # no-split layouts, which the baseline prices anyway.
        cands = set(islice(wave_candidates(chunks, H, P, min_S), 3))
        cands.update(ladder_candidates(chunks, min_S, ladder))
        cands, budget = sorted(cands), max(1, max_evals)
    else:
        cands, budget = wave_candidates(chunks, H, P, min_S), max(1, max_evals)

    sweep, best_feat, best_t = [], None, float("inf")
    for S in cands:
        feat = struct_features(chunks, S, H, P, **feat_kw)
        t = predict(coefs, feat, is_train=is_train, baseline=not feat.enable_cp)
        sweep.append((S, t))
        if feat.enable_cp and t < best_t:
            best_feat, best_t = feat, t
        if best_feat is None:
            continue
        if len(sweep) >= budget:
            break
    sweep.sort()

    if best_feat is None:
        use_cp, best_lcp = False, None
    else:
        use_cp, best_lcp = best_t < base_t * (1.0 - margin), int(best_feat.S)
    lcp = best_lcp if use_cp else None

    if not debug:
        return use_cp, lcp
    return {
        "use_cp": use_cp,
        "lcp": lcp,
        "best_cp_lcp": best_lcp,
        "best_cp_ms": best_t,  # inf when no CP point exists
        "nocp_pred_ms": base_t,
        "sweep": sweep,
    }
