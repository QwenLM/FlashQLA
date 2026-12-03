# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
#
# Benchmark Script for FlashQLA chunk_kda (per-channel gate) vs FLA chunk_kda, with FlashQLA GDN for reference

import argparse
from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

import tilelang

from flash_qla import chunk_kda as qla_kda
from flash_qla import chunk_gated_delta_rule as qla_gdn

try:
    from fla.ops.kda import chunk_kda as fla_kda

    HAS_FLA = True
except ImportError:
    HAS_FLA = False


@dataclass
class Case:
    heads: int
    head_dim: int
    seqlens: List[int]

    @property
    def label(self):
        if len(set(self.seqlens)) == 1:
            return f"{len(self.seqlens)}x{self.seqlens[0]}"
        return "+".join(str(s) for s in self.seqlens)


CASES = [
    Case(h, d, s)
    for h, d in [(6, 128), (3, 256), (16, 128), (32, 128)]
    for s in [
        [1024] * 32,
        [4096] * 8,
        [8192] * 4,
        [1024] * 4,
        [8192],
        [5000, 3000, 2192, 7000, 1000, 14376],
    ]
]


def make_inputs(case, dtype=torch.bfloat16, requires_grad=False, device="cuda"):
    T = sum(case.seqlens)
    H, D = case.heads, case.head_dim
    varlen = len(set(case.seqlens)) > 1
    B, Tb = (1, T) if varlen else (len(case.seqlens), case.seqlens[0])
    q = torch.randn(B, Tb, H, D, device=device, dtype=dtype)
    k = torch.randn(B, Tb, H, D, device=device, dtype=dtype)
    v = torch.randn(B, Tb, H, D, device=device, dtype=dtype)
    g = F.logsigmoid(
        torch.randn(B, Tb, H, D, device=device, dtype=torch.float32)
    ).clamp_min(-5)
    beta = torch.rand(B, Tb, H, device=device, dtype=dtype)
    cu = None
    if varlen:
        cu = torch.tensor(
            [0] + torch.tensor(case.seqlens).cumsum(0).tolist(),
            device=device,
            dtype=torch.int32,
        )
    xs = [x.requires_grad_(requires_grad) for x in (q, k, v, g, beta)]
    return xs, cu


def bench(fn, warmup, repeats):
    return tilelang.profiler.do_bench(fn, warmup=warmup, rep=repeats, backend="event")


def run_case(case, mode, warmup, repeats):
    train = mode == "fwdbwd"
    (q, k, v, g, beta), cu = make_inputs(case, requires_grad=train)
    do = torch.randn_like(v)
    g_gdn = g[..., 0].detach().clone().requires_grad_(train)
    impls = {
        "qla_kda": lambda: qla_kda(
            q,
            k,
            v,
            g,
            beta,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            safe_gate=True,
        )[0],
        "fla_kda": (
            lambda: fla_kda(
                q,
                k,
                v,
                g,
                beta,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu,
                safe_gate=True,
                lower_bound=-5,
            )[0]
        )
        if HAS_FLA
        else None,
        "qla_gdn": (
            lambda: qla_gdn(
                q, k, v, g_gdn, beta, use_qk_l2norm_in_kernel=True, cu_seqlens=cu
            )[0]
        )
        if case.head_dim == 128
        else None,
    }
    out = {}
    for name, f in impls.items():
        if f is None:
            out[name] = float("nan")
            continue

        def step(f=f):
            o = f()
            if train:
                o.backward(do)

        try:
            out[name] = bench(step, warmup, repeats)
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] {name} failed on {case.label}: {e}")
            out[name] = float("nan")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["fwd", "fwdbwd"])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()

    versions = f"torch: {torch.__version__} | tilelang: {getattr(tilelang, '__version__', '?')}"
    if HAS_FLA:
        import fla

        versions += f" | fla: {fla.__version__}"
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Library Versions: {versions}")
    print(
        "Inputs: bf16, per-channel log gate in [-5, 0), q/k L2 norm in kernel; both with safe_gate=True"
    )
    for mode in args.modes:
        print(f"\n>>> {mode.upper()} (ms)")
        print(
            f"{'H x D':<9}{'Seqlens':<34}{'qla kda':>10}{'fla kda':>10}{'qla gdn':>10}{'vs FLA':>9}"
        )
        for case in CASES:
            r = run_case(case, mode, args.warmup, args.repeats)
            print(
                f"{f'{case.heads}x{case.head_dim}':<9}{case.label:<34}{r['qla_kda']:>10.3f}{r['fla_kda']:>10.3f}"
                f"{r['qla_gdn']:>10.3f}{r['fla_kda'] / r['qla_kda']:>8.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
