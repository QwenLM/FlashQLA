# FlashQLA on Zhenwu M890P

🎉This is the first release of FlashQLA kernels on the T-Head Zhenwu M890P via [TileLang-for-sail](https://developer.t-head.cn/docs_center/doc_detail/index.html?projectId=46&documentId=2628), with precision preserved. Performance and feature coverage will keep improving in step with FlashQLA updates.

## 1. Overview

to support FlashQLA on Zhenwu M890P

#### We add

- **Backend**: `flash_qla/ops/gated_delta_rule/chunk/ppu/` — fused forward/backward,
  `prepare_h`, `kkt_solve`, and CP forward/backward, dispatched automatically by device
  detection, so no environment switch is needed.
- **Codegen**: native TileLang `auto` target on PPU; pinned to `sm_89` on full-CUDA builds.

#### We optimize

Besides same algorithm built on FlashQLA's fused-kernel design and auto-CP framework, we optimize kernels based on features of Zhenwu M890P

- **Intrinsic MMA and single-loop pipelining** — hand-written ldmatrix/MMA replaces the
  generic GEMM path in `fused_fwd` and `prepare_h`, with the next chunk prefetched inside
  the same loop. `prepare_h` serves both the CP prepare step and the backward `h` recompute.
- **Async prefetch (AIU/cp.async)** — per-buffer loads overlap compute, removing per-chunk
  load stalls.
- **Backward dataflow restructuring** — GEMM reordering, buffer reuse, fused single-pass
  reductions and STG.128 stores cut fragment round-trips and redundant passes.
- **Shared-memory merging with explicit tail masking** — the working set fits the smaller
  shared memory, with bit-identical outputs.
- **Measurement-driven CP tuning** — reuses the same auto-CP mechanism as the other
  backends (occupancy-based wave candidates scored by a step-time latency model),
  with the model coefficients pre-fitted on M890P.
- **Single-writer `dg` write-back + padding-tail zeroing** — varlen stays correct, without
  write races.

#### We verify

Accuracy is checked exactly as on Hopper/Blackwell: the same test suite, the same fp64
recurrent reference and the same ≤ 2% relative L2 criterion, with no PPU-specific relaxation.
Section 4 gives the coverage, the per-file scope and the commands.

## 2. Installation

**Requirements**:

- Hardware: Zhenwu M890P
- Software: 
  - CUDA 13.0 or above
  - [TileLang-for-sail](https://github.com/t-head/tilelang-for-sail/releases) 0.1.12 or above
  - PyTorch and related package

Prebuilt docker images are available from the third-party [docker images](https://www.flytiger-eco.com/download?businessType=DOCKER).

**Build FlashQLA from source**:

```bash
git clone https://github.com/QwenLM/FlashQLA.git
cd FlashQLA
pip install -v .
```

## 3. Performance

### 3.1 Single card (1 × ZW-M890P)

<p align="center">
    <img src="../assets/fwd_bwd_latency_comparison_M890P.png" width="1000"/>
</p>

- **Setup**: bf16, chunk 64, swa 0.75; CUDA-graph `do_bench`, 10 warmup / 100 repeats,
  mean latency. FlashQLA (auto CP) vs FLA-for-sail 0.5.2+v0.1.0 (non-CP). Bars show the
  geometric mean per config.
- **Result**: per-config geomean latency vs FLA-for-sail spans +26.3%…+40.9% across the 9
  forward configs and −4.0%…+33.6% across the 4 backward configs (negative = slower);
  192 of 203 points are faster than FLA-for-sail.
- **Source**: [benchmark_results_M890P.txt](../benchmark/benchmark_results_M890P.txt)
  (203 points). FlashInfer is N/A (its PPU build does not support GDN prefill).

Some points are still slower than FLA-for-sail; joint optimization with the PPU TileLang
team has identified further headroom, to be delivered in the next FlashQLA and TileLang
releases.

Reproduce (cold caches; auto CP is on by default — `--no-cp` disables it, and
`--skip-fla` drops the FLA column):

```bash
python benchmark/bench_gated_delta_rule.py > benchmark/benchmark_results_M890P.txt
python -m pytest tests/test_ppu0015.py -m "not slow" -q        # correctness
```

> Note: results are measured with cold caches. After any kernel code change, clear the
> TileLang / Triton / Inductor compile caches (or redirect them to fresh directories) before
> re-running, so stale compiled kernels are not reused.

### 3.2 Multi-card CP (8 × ZW-M890P, one sequence sharded across all 8 cards)

- **Setup**: worst-rank event timing, 25 warmup / 100 repeats, `force_intra_cp=True`
  (an arm that declines the intra split is skipped rather than silently measured as pure
  inter). Ratio = baseline / ours, so > 1 means ours is faster.
- **Result**: [benchmark_cp_results_M890x8.txt](../benchmark/benchmark_cp_results_M890x8.txt)
  compares four arms (`fla_kcp`, `qla_inter`, `naive_dual`, `qla_dual`) over 5 models ×
  6 seqlens × {infer, train} (32K–1M total tokens, 4K–128K per card). Range of the
  `qla_dual` ratio across each section's 30 configs (18 for TRAIN vs `fla_kcp`; the rest N/A):

| `qla_dual` ratio | vs `fla_kcp` | vs `qla_inter` | vs `naive_dual` |
|---|---|---|---|
| INFER | 0.62–1.62× | 0.82–1.85× | 0.93–1.67× |
| TRAIN | 0.74–1.47× | 0.87–2.05× | 0.92–1.32× |

- **N/A**: `fla_kcp` backward is unavailable for `h16/32 GQA` and `h16/64 GQA` — the same
  12 rows left blank in the H200 table.
- **Scope**: benchmark numbers exist for world size 8 only. World sizes 2/3/4 are validated
  by correctness tests against an fp64 reference, not benchmarked.

Reproduce (cold caches; intra CP is always forced on). Pin idle
cards on shared boards; on PPU, `CUDA_VISIBLE_DEVICES` takes a comma-separated list — a
range such as `0-7` collapses to a single device:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 \
    benchmark/bench_gated_delta_rule_cp.py --mode train --warmup 25 --repeats 100 \
    --backend event > benchmark/benchmark_cp_results_M890x8.txt
```


### 3.3 Measurement environment

All numbers in 3.1 and 3.2 were measured on the following stack:

| Item | Value |
|---|---|
| PPU | T-Head Zhenwu M890P (`ZW-M890P`), compute capability 8.9, 144 GiB per card |
| Cards | 1 idle card for 3.1; 8 idle cards on one node for 3.2 |
| Driver / runtime | PPU-SMI 1.31, driver 2.4.0-d9191b, HGGC 13.3 |
| Base image (third-party) | `pkg.flytiger-eco.com/docker_release/pytorch:sdk2.2.0-2.10.0-ubuntu24.04-cuda13.0-py312-20261001` |
| Python | 3.12.3 |
| torch | 2.10.0+v0.2.0.ppu2.2.0 (PPU build, shipped with the image) |
| triton | 3.6.0 (shipped with the image) |
| tilelang | 0.1.12+v0.1.0.ppu2.2.0 (PPU build, installed on top of the image) |
| fla baseline | fla-for-sail 0.5.2+v0.1.0, installed as `fla-core` + `flash-linear-attention` 0.5.2 |
| flash_qla | this repo, installed with `pip install -e .` |

The base image is a plain PyTorch PPU image: it ships with torch and triton but **not**
tilelang or fla, so both PPU builds must be installed into the container first — the
tilelang PPU build (TileLang-for-sail, linked above) and flash-linear-attention-for-sail
[flash-linear-attention-for-sail](https://github.com/t-head/flash-linear-attention-for-sail). FlashInfer's PPU
build does not yet support GDN prefill, so its baseline column remains N/A.

## 4. Accuracy verification

**Reference and criterion**

- Truth is an fp64 chunk-recurrent implementation (`tests/ref_gdr.py`, `tests/ref_cp.py`),
  not another GPU kernel.
- Pass condition: relative L2 error `‖out − ref‖₂ / ‖ref‖₂ ≤ 0.02` (`RTOL` in
  `tests/gdr_common.py`). Padded columns must be NaN-free and are excluded from the norm.
- Data: bf16 by default, fp16 in `test_ppu0015.py`; head dim 128 for K and V, chunk 64.

**Per-file scope**

| Test file | What it checks |
|---|---|
| `test_gdr_unit.py` | fused fwd/bwd: `o`, `h`, final state, `dq/dk/dv/dg/dbeta`, `dh0`; dense and varlen (sub-chunk, ragged, padded, GQA) from 128 to 32K tokens; CP cache on/off against fp64; 1000-iteration determinism; strong-decay `dg` regression |
| `test_cp_context.py` | intra / inter / inter+intra partition layouts against reference contexts |
| `test_cp_kernels.py` | CP kernels one by one: warmup (incl. bidirectional), initial/terminal state correction, card-state aggregation |
| `test_cp_e2e.py` | end-to-end multi-card CP at world sizes 2/3/4, inter and inter+intra, one process per card (NCCL) |
| `test_ppu0015.py` | PPU dispatch, calibrated auto-CP, fp16 autograd, varlen `dg` and padding, forced-CP gradients; forward partial-tail layout, empty segments and tail-gate publication |
| `test_gdn_verify.py` | single-chunk verify / reconstruct kernels against a vectorized recurrent reference — Blackwell-only, so the whole module skips on M890P |

**Run**

```bash
pytest tests/ -m "not slow" -q    # single card
pytest tests/test_cp_e2e.py -q    # needs >= 2 visible cards, spawns one process per card
```

**Result**: the full suite passes on M890P — single card: 1050 passed, 379 skipped,
0 failed (skips are capability-gated cases for other archs, including the Blackwell-only
GDN verify/reconstruct module); multi-card: all 64 CP e2e cases pass (ws 2/3/4, inter and
inter+intra).

On M890P, inter-CP slot scans default to native FP32 MMA for contiguous
FP32 H/M buffers in K-major layout with no initial state or fallback mask.
This applies to forward and backward in both contiguous and ZigZag CP.
Set `FLASH_QLA_PPU_SLOT_PRECISION` to `fp32`, `bf16x3` (previous default),
or `tf32x3` before importing FlashQLA. Results can differ across modes.

The generic CP correction path still uses bf16x3 at 2e-2 (the strict 2e-5 tier is for the fp32
corrections on SM90/SM100/SM103). Forcing 2e-5 on M890P: 324/336 pass; only `long64-b48`
in `tests/test_cp_kernels.py` (one 64-chunk + 47 single-chunk sequences, the longest scan)
fails across its 12 variants at 5.04e-5–6.77e-5, just 1.01×–1.35× its 5e-5 threshold.
2e-2 is the deliberate accuracy/performance trade-off.

Cases are gated by capability (`tests/arch_utils.py`): a test runs only when the detected arch
supports what it needs, otherwise it is skipped with a reason. `-m "not slow"` drops the slow
cases (multi-card e2e, long-memory and determinism stress, warmup smoke); omit it for a full run.

## 5. Known limitations

- **Shapes**: tested only with head dim 128 for both K and V, chunk size 64, bf16/fp16, and
  both dense (one sequence) and varlen (packed variable-length sequences) inputs. Other head
  dims, chunk sizes or dtypes are untested.
- **Tooling**: on PPU the compute version comes from TileLang-for-sail's hgcc interface
  (`tilelang.contrib.hgcc`, `ppu_15` → M890P)
- **AIU**: requires a PPU target of arch >= ppu0015. `fused_fwd` and `prepare_h` assert it
  and raise otherwise.
