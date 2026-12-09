# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
#
# Re-measure the shipped autocp winners table: for every (mode, H, chunk layout)
# row, time the end-to-end step over an S candidate grid and keep the fastest.
# Run on the target device after any kernel change that moves step times:
#
#   python -m tools.autocp.step_fit_winners \
#       --winners flash_qla/ops/gated_delta_rule/chunk/cp/autocp/coefs/m890p_winners.csv \
#       --out tmp/m890p_winners_new.csv

from __future__ import annotations

import argparse
import csv

import torch

from flash_qla.ops.gated_delta_rule.chunk import (
    CHUNK_SIZE,
    chunk_gated_delta_rule_fwd,
    chunk_gated_delta_rule_bwd,
    _auto_intra_cp_context,
)
from flash_qla.ops.gated_delta_rule.chunk.cp.context import _build_intra_cp_context


def candidates(cmax: int, keep: int) -> list[int]:
    grid = {0, keep}
    s = 4
    while s <= cmax:
        grid.add(s)
        s *= 2
    s = 8.0
    while s <= cmax:
        grid.add(max(4, round(s)))
        s *= 1.5
    return sorted(v for v in grid if v == 0 or 4 <= v <= cmax)


def make_inputs(chunks: list[int], H: int, swa_ratio: float = 0.75):
    T = sum(chunks) * CHUNK_SIZE
    cu = torch.tensor([0] + list(torch.tensor(chunks).cumsum(0) * CHUNK_SIZE),
                      dtype=torch.int32, device="cuda")
    torch.manual_seed(42)
    q = torch.randn(1, T, H, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, T, H, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, T, H, 128, device="cuda", dtype=torch.bfloat16)
    g = torch.zeros(1, T, H, device="cuda", dtype=torch.float32)
    n_decay = max(1, round(H * swa_ratio))
    g[:, :, :n_decay] = torch.log(torch.sigmoid(
        torch.randn(1, T, n_decay, device="cuda", dtype=torch.float32)))
    beta = torch.randn(1, T, H, device="cuda", dtype=torch.float32).sigmoid()
    do = torch.randn(1, T, H, 128, device="cuda", dtype=torch.bfloat16)
    return q, k, v, g, beta, do, cu


def time_step(q, k, v, g, beta, do, cu, ctx, is_train: bool,
              warmup: int = 5, reps: int = 20) -> float:
    scale = 128 ** -0.5

    def step():
        g2, A, o, h, ht, cache = chunk_gated_delta_rule_fwd(
            q, k, v, g, beta, scale=scale, cu_seqlens=cu,
            output_final_state=True, auto_cp=False, cp_context=ctx,
            is_train=is_train,
        )
        if is_train:
            chunk_gated_delta_rule_bwd(
                q, k, v, g2, beta, A, do, scale=scale, cu_seqlens=cu,
                auto_cp=False, cp_cache=cache, cp_context=ctx,
            )

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        step()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--winners", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()

    with open(args.winners, newline="") as f:
        rows = list(csv.DictReader(f))

    out = []
    for r in rows:
        mode, H = r["mode"], int(r["H"])
        chunks = [int(c) for c in r["chunks"].split("-")]
        s_old = int(r["S"])
        q, k, v, g, beta, do, cu = make_inputs(chunks, H)
        is_train = mode == "train"
        best_s, best_t = None, None
        for S in candidates(max(chunks), s_old):
            if S == 0:
                ctx = _auto_intra_cp_context(k, v, cu, False, is_train)
            else:
                ctx = _build_intra_cp_context(cu, CHUNK_SIZE, chunks, S)
            t = time_step(q, k, v, g, beta, do, cu, ctx, is_train, reps=args.reps)
            if best_t is None or t < best_t:
                best_s, best_t = S, t
        out.append({"mode": mode, "H": H, "chunks": r["chunks"], "S": best_s})
        flag = "" if best_s == s_old else f"  (was {s_old})"
        print(f"{mode:5} H={H:<3} {r['chunks']:<32} S={best_s:<4} "
              f"{best_t:.3f} ms{flag}", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "H", "chunks", "S"])
        w.writeheader()
        w.writerows(out)
    print("saved:", args.out)


if __name__ == "__main__":
    main()
