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

Besides same algorithm built on FlashQLA's fused-kernel design and auto-CP framework, we optimzie kernels based on features of Zhenwu M890P

- **Async prefetch (AIU/cp.async)** — per-buffer loads overlap compute, removing per-chunk
  load stalls.
- **Backward dataflow restructuring** — GEMM reordering, buffer reuse, fused single-pass
  reductions and STG.128 stores cut fragment round-trips and redundant passes.
- **Shared-memory merging with explicit tail masking** — the working set fits the smaller
  shared memory, with bit-identical outputs.
- **Measurement-driven CP tuning** — a step-time-fitted model, a winners table and a
  shared-kernel S ladder find split optima the model search misses, with no per-shape
  recompilation.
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
    <img src="../benchmark/fwd_bwd_latency_comparison_M890P.png" width="1000"/>
</p>

- **Setup**: bf16, chunk 64, swa 0.75; CUDA-graph `do_bench`, 10 warmup / 100 repeats,
  mean latency. FlashQLA (auto CP) vs FLA-for-sail 0.5.2+v0.1.0 (non-CP). Bars show the
  geometric mean per config.
- **Result**: geomean latency is 4–17% lower across the 9 forward configs and 11–41%
  lower across the 4 backward configs; 187 of 203 points are faster than FLA-for-sail.
- **Source**: [benchmark_results_M890P.txt](../benchmark/benchmark_results_M890P.txt)
  (203 points). The FLA column is reused from an earlier run; FlashInfer is N/A (no PPU
  package).

Reproduce (cold caches; auto CP is on by default — `--no-cp` / `--force-intra-cp` override
it, and `--skip-fla` drops the FLA column):

```bash
python benchmark/bench_gated_delta_rule.py > benchmark/benchmark_results_M890P.txt
python benchmark/plot_latency_comparison.py                  # regenerate the figure
python -m pytest tests/test_sm89_ppu.py -m "not slow" -q      # correctness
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
| INFER | 0.95–1.77× | 0.94–2.02× | 0.94–1.77× |
| TRAIN | 1.05–1.61× | 1.01–2.19× | 0.94–1.38× |

- **N/A**: `fla_kcp` backward is unavailable for `h16/32 GQA` and `h16/64 GQA` — the same
  12 rows left blank in the H200 table.
- **Scope**: benchmark numbers exist for world size 8 only. World sizes 2/3/4 are validated
  by correctness tests against an fp64 reference, not benchmarked.

Reproduce (cold caches; intra CP is forced on unless `--auto-intra-cp` is given). Pin idle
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
| Driver / runtime | PPU-SMI 1.31, driver 2.2.1-rc0f8b, HGGC 13.3 |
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
- Data: bf16 by default, fp16 in `test_sm89_ppu.py`; head dim 128 for K and V, chunk 64.

**Per-file scope**

| Test file | What it checks |
|---|---|
| `test_gdr_unit.py` | fused fwd/bwd: `o`, `h`, final state, `dq/dk/dv/dg/dbeta`, `dh0`; dense and varlen (sub-chunk, ragged, padded, GQA) from 128 to 32K tokens; CP cache on/off against fp64; 1000-iteration determinism |
| `test_cp_context.py` | intra / inter / inter+intra partition layouts against reference contexts |
| `test_cp_kernels.py` | CP kernels one by one: warmup (incl. bidirectional), initial/terminal state correction, card-state aggregation |
| `test_cp_e2e.py` | end-to-end multi-card CP at world sizes 2/3/4, inter and inter+intra, one process per card (NCCL) |
| `test_sm89_ppu.py` | PPU dispatch, calibrated auto-CP, fp16 autograd, varlen `dg` and padding, forced-CP gradients |
| `test_gdn_verify.py` | single-chunk verify / reconstruct kernels against a vectorized recurrent reference — Blackwell-only, so the whole module skips on sm89 |

**Run**

```bash
pytest tests/ -m "not slow" -q    # single card
pytest tests/test_cp_e2e.py -q    # needs >= 2 visible cards, spawns one process per card
```

**Result**: the full suite passes on M890P — 639 passed, 0 failed. Single card: 587 passed,
76 skipped (the Blackwell-only GDN verify/reconstruct module); multi-card: all 52 cases pass
on 4 cards (ws 2/3/4, inter and inter+intra).

Cases are gated by capability (`tests/arch_utils.py`): a test runs only when the detected arch
supports what it needs, otherwise it is skipped with a reason. `-m "not slow"` drops the two
1000-iteration determinism tests; omit it for a full run.

## 5. Known limitations

- **Shapes**: tested only with head dim 128 for both K and V, chunk size 64, bf16/fp16, and
  both dense (one sequence) and varlen (packed variable-length sequences) inputs. Other head
  dims, chunk sizes or dtypes are untested.
- **Tooling**: on PPU the compute version comes from TileLang-for-sail's hgcc interface
  (`tilelang.contrib.hgcc`, `ppu_15` → sm89)
- **AIU**: active only under the native `auto` target; forced targets disable it.