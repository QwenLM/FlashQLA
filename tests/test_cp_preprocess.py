# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
"""CPU unit tests for inter-card CP preprocessing (`cp_preprocess_fwd/bwd`).

Exercises the real `cp_preprocess_fwd` and `cp_preprocess_bwd` orchestration
across multiple simulated ranks on CPU using exact fp64 linear-algebra mocks
for the device kernels and an in-process barrier-backed `all_gather`.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import types

import pytest
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_context import ref_inter_context

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module_from_file(monkeypatch, name: str, rel_path: str):
    path = os.path.join(_REPO_ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _exact_affine_segment_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    g_raw: torch.Tensor,
    beta: torch.Tensor,
    h0: torch.Tensor | None,
    *,
    state_v_first: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 segment end-state and transition matrix M in canonical [H, K, K]."""
    T, H, K = k.shape
    V = v.shape[-1]
    M = torch.eye(K, dtype=torch.float64).unsqueeze(0).expand(H, K, K).clone()
    if h0 is None:
        S = torch.zeros(H, K, V, dtype=torch.float64)
    else:
        S = h0.double().transpose(-1, -2).clone() if state_v_first else h0.double().clone()

    for t in range(T):
        decay = g_raw[t].double().exp()
        kt = k[t].double()
        vt = v[t].double()
        bt = beta[t].double()
        S = S * decay[:, None, None]
        v_pred = torch.einsum("hk,hkv->hv", kt, S)
        delta = (vt - v_pred) * bt[:, None]
        S = S + torch.einsum("hk,hv->hkv", kt, delta)

        M = M * decay[:, None, None]
        ktM = torch.einsum("hk,hkm->hm", kt, M)
        M = M - torch.einsum("hk,hm->hkm", kt * bt[:, None], ktM)

    if state_v_first:
        S = S.transpose(-1, -2).contiguous()
    return S, M


def _exact_affine_segment_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    g_raw: torch.Tensor,
    beta: torch.Tensor,
    do: torch.Tensor,
    scale: float,
    dht: torch.Tensor | None,
    *,
    state_v_first: bool,
) -> torch.Tensor:
    """Exact fp64 reverse recurrence computing segment entering state gradient dh0."""
    T, H, K = k.shape
    V = do.shape[-1]
    if dht is None:
        dS = torch.zeros(H, K, V, dtype=torch.float64)
    else:
        dS = dht.double().transpose(-1, -2).clone() if state_v_first else dht.double().clone()

    for t in reversed(range(T)):
        decay = g_raw[t].double().exp()
        kt = k[t].double()
        bt = beta[t].double()
        qt = q[t].double() * scale
        dot = do[t].double()
        dS = dS + torch.einsum("hk,hv->hkv", qt, dot)
        kdS = torch.einsum("hk,hkv->hv", kt, dS)
        dS = (dS - torch.einsum("hk,hv->hkv", kt * bt[:, None], kdS)) * decay[:, None, None]

    if state_v_first:
        dS = dS.transpose(-1, -2).contiguous()
    return dS


def _mock_correct_states(
    raw_state: torch.Tensor | None,
    h_buffer: torch.Tensor,
    m_buffer: torch.Tensor,
    fallback_mask: torch.Tensor | None,
    seq_map_r2c: torch.Tensor,
    *,
    state_v_first: bool = False,
    reverse: bool = False,
    h_slot: torch.Tensor | None = None,
    m_slot: torch.Tensor | None = None,
    out_slot: torch.Tensor | None = None,
    is_zigzag: bool = False,
) -> torch.Tensor:
    """Reference implementation matching hopper/blackwell/ppu `correct_*_states`."""
    use_slots = h_slot is not None
    n_rows, H, dim2, dim3 = h_buffer.shape
    out_rows = (2 * (seq_map_r2c.numel() - 1) if is_zigzag else 1) if use_slots else n_rows
    out_dtype = raw_state.dtype if raw_state is not None else torch.float32
    out = torch.zeros((out_rows, H, dim2, dim3), dtype=out_dtype, device=h_buffer.device)

    for bb in range(seq_map_r2c.numel() - 1):
        lo, hi = int(seq_map_r2c[bb].item()), int(seq_map_r2c[bb + 1].item())
        order = range(hi - 1, lo - 1, -1) if reverse else range(lo, hi)
        state = (
            raw_state[bb].double().clone()
            if raw_state is not None
            else torch.zeros((H, dim2, dim3), dtype=torch.float64)
        )
        for p in order:
            h_idx = int(h_slot[p].item()) if use_slots else p
            m_idx = int(m_slot[p].item()) if use_slots else p
            dst = int(out_slot[p].item()) if use_slots else p
            if dst >= 0:
                out[dst] = state.to(out_dtype)

            h_val = h_buffer[h_idx].double()
            m_val = m_buffer[m_idx].double()
            fb = None if fallback_mask is None else fallback_mask[h_idx]
            prev = state
            state = h_val.clone()
            if state_v_first:
                # Forward: prev @ M^T; backward (transpose_m=True): prev @ M
                term = (
                    torch.einsum("hvm,hmk->hvk", prev, m_val)
                    if reverse
                    else torch.einsum("hvm,hkm->hvk", prev, m_val)
                )
            else:
                # Forward: M @ prev; backward (transpose_m=True): M^T @ prev
                term = (
                    torch.einsum("hmk,hmv->hkv", m_val, prev)
                    if reverse
                    else torch.einsum("hkm,hmv->hkv", m_val, prev)
                )
            if fb is None:
                state = state + term
            else:
                state = torch.where(fb[:, None, None], state + term, state)

    return out[0] if use_slots and not is_zigzag else out


class _SimGroup:
    """In-process threaded collective group simulating `torch.distributed`."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.barrier = threading.Barrier(world_size, timeout=10.0)
        self.slots: list[torch.Tensor | None] = [None] * world_size
        self.tls = threading.local()


class _CPUInterContext:
    """Pure-inter CP context built directly from `ref_inter_context` on CPU."""

    def __init__(self, cu_global: list[int], world_size: int, rank: int, group: _SimGroup):
        ref = ref_inter_context(cu_global, world_size, rank)
        self.is_inter = True
        self.is_intra = False
        self.is_zigzag = False
        self.group = group
        self.cu_seqlens_cpu = torch.tensor(ref["local_cu"], dtype=torch.int32)
        self.cu_seqlens = self.cu_seqlens_cpu.clone()
        self.is_first_rank = ref["is_first_rank"]
        self.is_last_rank = ref["is_last_rank"]
        self.pre_num_ranks = ref["pre_num_ranks"]
        self.post_num_ranks = ref["post_num_ranks"]

    @property
    def num_seqs(self) -> int:
        return len(self.cu_seqlens) - 1

    def get_fwd_scan_tensors(self, num_v_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.pre_num_ranks + 1
        return torch.tensor([0, n], dtype=torch.int32), torch.ones((n, num_v_heads), dtype=torch.bool)

    def get_bwd_scan_tensors(self, num_v_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.post_num_ranks + 1
        return torch.tensor([0, n], dtype=torch.int32), torch.ones((n, num_v_heads), dtype=torch.bool)

    def get_inter_fold_tensors(self, reverse: bool, packed: bool):
        n_ranks = 1 + (self.post_num_ranks if reverse else self.pre_num_ranks)
        rows = torch.arange(n_ranks, dtype=torch.int32)
        h_slot = rows * 2 if packed else rows
        m_slot = h_slot + 1 if packed else rows
        out_slot = torch.full((n_ranks,), -1, dtype=torch.int32)
        out_slot[0 if reverse else -1] = 0
        seq_map = torch.tensor([0, n_ranks], dtype=torch.int32)
        return seq_map, h_slot, m_slot, out_slot


@pytest.fixture
def cp_preprocess_env(monkeypatch):
    """Import real `cp.preprocess` on GPU or CPU-only hosts and patch kernels/dist."""
    try:
        import flash_qla.ops.gated_delta_rule.chunk as chunk_mod
        import flash_qla.ops.gated_delta_rule.chunk.cp.preprocess as prep_mod
    except (ImportError, ValueError, RuntimeError):
        # CPU-only host without tilelang or CUDA GPU: mount lightweight package
        # containers and load the real `comm.py` and `preprocess.py` modules.
        for pkg_name, rel in [
            ("flash_qla", "flash_qla"),
            ("flash_qla.ops", "flash_qla/ops"),
            ("flash_qla.ops.gated_delta_rule", "flash_qla/ops/gated_delta_rule"),
            ("flash_qla.ops.gated_delta_rule.chunk", "flash_qla/ops/gated_delta_rule/chunk"),
            ("flash_qla.ops.gated_delta_rule.chunk.cp", "flash_qla/ops/gated_delta_rule/chunk/cp"),
        ]:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [os.path.join(_REPO_ROOT, rel)]
            monkeypatch.setitem(sys.modules, pkg_name, pkg)

        _load_module_from_file(
            monkeypatch,
            "flash_qla.ops.gated_delta_rule.chunk.cp.comm",
            "flash_qla/ops/gated_delta_rule/chunk/cp/comm.py",
        )
        prep_mod = _load_module_from_file(
            monkeypatch,
            "flash_qla.ops.gated_delta_rule.chunk.cp.preprocess",
            "flash_qla/ops/gated_delta_rule/chunk/cp/preprocess.py",
        )
        chunk_mod = sys.modules["flash_qla.ops.gated_delta_rule.chunk"]

    def configure(*, slot_scan: bool):
        captured: dict[str, dict[int, torch.Tensor | None]] = {"h0_in": {}, "dht_in": {}}
        lock = threading.Lock()

        def mock_fused_gdr_h(
            k, v, a, g, b, initial_state, output_final_state, output_h,
            cu_seqlens, num_warmup_chunks, state_v_first,
        ):
            _, _, H, V = v.shape
            K = k.shape[-1]
            N = len(cu_seqlens) - 1
            rank = getattr(active_group.tls, "rank", -1)
            with lock:
                captured["h0_in"][rank] = None if initial_state is None else initial_state.clone()
            state_shape = (N, H, V, K) if state_v_first else (N, H, K, V)
            ht = torch.zeros(state_shape, dtype=torch.float32)
            mt = torch.zeros((N, H, K, K), dtype=torch.float32)
            for s in range(N):
                lo, hi = int(cu_seqlens[s].item()), int(cu_seqlens[s + 1].item())
                if int(num_warmup_chunks[s].max().item()) == 0:
                    continue
                h0_s = None if initial_state is None else initial_state[s]
                hs, ms = _exact_affine_segment_fwd(
                    k[0, lo:hi], v[0, lo:hi], g[0, lo:hi], b[0, lo:hi],
                    h0_s, state_v_first=state_v_first,
                )
                ht[s] = hs.float()
                mt[s] = ms.float()
            return None, ht, mt

        def mock_fused_gdr_dh(
            q, k, a, g, b, do, dht, output_dh0, output_dh, scale,
            cu_seqlens, num_warmup_chunks, state_v_first,
        ):
            _, _, H, V = do.shape
            K = k.shape[-1]
            N = len(cu_seqlens) - 1
            rank = getattr(active_group.tls, "rank", -1)
            with lock:
                captured["dht_in"][rank] = None if dht is None else dht.clone()
            state_shape = (N, H, V, K) if state_v_first else (N, H, K, V)
            dh = torch.zeros(state_shape, dtype=torch.float32)
            for s in range(N):
                lo, hi = int(cu_seqlens[s].item()), int(cu_seqlens[s + 1].item())
                if int(num_warmup_chunks[s].max().item()) == 0:
                    continue
                dht_s = None if dht is None else dht[s]
                dh[s] = _exact_affine_segment_bwd(
                    q[0, lo:hi], k[0, lo:hi], g[0, lo:hi], b[0, lo:hi],
                    do[0, lo:hi], scale, dht_s, state_v_first=state_v_first,
                ).float()
            return None, dh

        def mock_correct_initial_states(
            raw_h0, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c,
            state_v_first=False, *, h_slot=None, m_slot=None, out_slot=None, is_zigzag=False,
        ):
            return _mock_correct_states(
                raw_h0, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c,
                state_v_first=state_v_first, reverse=False,
                h_slot=h_slot, m_slot=m_slot, out_slot=out_slot, is_zigzag=is_zigzag,
            )

        def mock_correct_terminal_states(
            raw_dht, dht_buffer, mt_buffer, fallback_mask, seq_map_r2c,
            state_v_first=False, *, h_slot=None, m_slot=None, out_slot=None, is_zigzag=False,
        ):
            return _mock_correct_states(
                raw_dht, dht_buffer, mt_buffer, fallback_mask, seq_map_r2c,
                state_v_first=state_v_first, reverse=True,
                h_slot=h_slot, m_slot=m_slot, out_slot=out_slot, is_zigzag=is_zigzag,
            )

        monkeypatch.setattr(chunk_mod, "_CP_SUPPORTS_SLOT_SCAN", slot_scan, raising=False)
        monkeypatch.setattr(chunk_mod, "_CP_SUPPORTS_FULL_CHUNKS", False, raising=False)
        monkeypatch.setattr(chunk_mod, "aggregate_card_state", object(), raising=False)
        monkeypatch.setattr(chunk_mod, "fused_gdr_h", mock_fused_gdr_h, raising=False)
        monkeypatch.setattr(chunk_mod, "fused_gdr_dh", mock_fused_gdr_dh, raising=False)
        monkeypatch.setattr(chunk_mod, "correct_initial_states", mock_correct_initial_states, raising=False)
        monkeypatch.setattr(chunk_mod, "correct_terminal_states", mock_correct_terminal_states, raising=False)
        monkeypatch.setattr(chunk_mod, "get_warmup_chunks", None, raising=False)
        monkeypatch.setattr(chunk_mod, "get_warmup_chunks_bidi", None, raising=False)

        active_group = _SimGroup(1)

        def fake_get_rank(group=None):
            return group.tls.rank

        def fake_get_world_size(group=None):
            return group.world_size

        def fake_all_gather(out, inp, group=None, async_op=False):
            r = group.tls.rank
            group.slots[r] = inp.clone()
            group.barrier.wait()
            for i in range(group.world_size):
                out[i].copy_(group.slots[i])
            group.barrier.wait()

        monkeypatch.setattr(dist, "get_rank", fake_get_rank)
        monkeypatch.setattr(dist, "get_world_size", fake_get_world_size)
        monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather)

        def run_ranks(
            cu_global: list[int],
            world_size: int,
            *,
            state_v_first: bool = False,
            state_dtype: torch.dtype = torch.float32,
            use_h0: bool = True,
            use_dht: bool = True,
            poison_non_owned_nan: bool = False,
            seed: int = 7,
        ):
            nonlocal active_group
            active_group = _SimGroup(world_size)
            captured["h0_in"].clear()
            captured["dht_in"].clear()

            T = cu_global[-1]
            part = T // world_size
            H, K, V, chunk_size = 2, 16, 16, 64
            scale = K ** -0.5

            gen = torch.Generator().manual_seed(seed)
            q = torch.nn.functional.normalize(torch.randn((1, T, H, K), generator=gen), dim=-1)
            k = torch.nn.functional.normalize(torch.randn((1, T, H, K), generator=gen), dim=-1)
            v = torch.randn((1, T, H, V), generator=gen)
            # Slow decay and small beta preserve cross-card state so any leaked
            # initial_state / dht term shows up with O(1) magnitude.
            g = torch.full((1, T, H), -1e-3, dtype=torch.float32)
            beta = torch.full((1, T, H), 0.05, dtype=torch.float32)
            do = torch.randn((1, T, H, V), generator=gen)

            num_docs = len(cu_global) - 1
            st_shape = (num_docs, H, V, K) if state_v_first else (num_docs, H, K, V)
            h0_global = (
                torch.randn(st_shape, generator=gen).to(state_dtype) if use_h0 else None
            )
            dht_global = (
                torch.randn(st_shape, generator=gen).to(state_dtype) if use_dht else None
            )

            # Compute exact ground-truth entering state h0 and exiting grad dht
            # for every rank's local segments directly from the global sequence.
            expected_h0: list[torch.Tensor | None] = [None] * world_size
            expected_dht: list[torch.Tensor | None] = [None] * world_size
            cu_t = torch.tensor(cu_global, dtype=torch.int64)
            ctxs = [_CPUInterContext(cu_global, world_size, r, active_group) for r in range(world_size)]

            for r in range(world_size):
                lo_r = r * part
                start_seq = int(torch.searchsorted(cu_t[1:], lo_r, side="right").item())
                n_local = ctxs[r].num_seqs
                loc_cu = ctxs[r].cu_seqlens_cpu.tolist()

                h0_exp = torch.zeros((n_local, H, V, K) if state_v_first else (n_local, H, K, V), dtype=torch.float64)
                dht_exp = torch.zeros_like(h0_exp)
                for si in range(n_local):
                    gs = start_seq + si
                    doc_s, doc_e = cu_global[gs], cu_global[gs + 1]
                    seg_global_s = lo_r + loc_cu[si]
                    seg_global_e = lo_r + loc_cu[si + 1]
                    # Entering state at seg_global_s from doc_s:
                    doc_h0 = None if h0_global is None else h0_global[gs]
                    if seg_global_s == doc_s:
                        h_enter = (
                            torch.zeros_like(h0_exp[0])
                            if doc_h0 is None
                            else doc_h0.double()
                        )
                    else:
                        h_enter, _ = _exact_affine_segment_fwd(
                            k[0, doc_s:seg_global_s], v[0, doc_s:seg_global_s],
                            g[0, doc_s:seg_global_s], beta[0, doc_s:seg_global_s],
                            doc_h0, state_v_first=state_v_first,
                        )
                    h0_exp[si] = h_enter

                    # Exiting gradient at seg_global_e back from doc_e:
                    doc_dht = None if dht_global is None else dht_global[gs]
                    if seg_global_e == doc_e:
                        d_exit = (
                            torch.zeros_like(dht_exp[0])
                            if doc_dht is None
                            else doc_dht.double()
                        )
                    else:
                        d_exit = _exact_affine_segment_bwd(
                            q[0, seg_global_e:doc_e], k[0, seg_global_e:doc_e],
                            g[0, seg_global_e:doc_e], beta[0, seg_global_e:doc_e],
                            do[0, seg_global_e:doc_e], scale, doc_dht,
                            state_v_first=state_v_first,
                        )
                    dht_exp[si] = d_exit

                expected_h0[r] = None if (h0_global is None and ctxs[r].is_first_rank) else h0_exp
                expected_dht[r] = None if (dht_global is None and ctxs[r].is_last_rank) else dht_exp

            actual_h0: list[torch.Tensor | None] = [None] * world_size
            actual_dht: list[torch.Tensor | None] = [None] * world_size
            caller_h0_before: list[torch.Tensor | None] = [None] * world_size
            caller_h0_after: list[torch.Tensor | None] = [None] * world_size
            caller_dht_before: list[torch.Tensor | None] = [None] * world_size
            caller_dht_after: list[torch.Tensor | None] = [None] * world_size
            errors: list[BaseException] = []

            def worker(r: int):
                try:
                    active_group.tls.rank = r
                    ctx = ctxs[r]
                    lo_r, hi_r = r * part, (r + 1) * part
                    start_seq = int(torch.searchsorted(cu_t[1:], lo_r, side="right").item())
                    n_local = ctx.num_seqs

                    # Mirrors tests/test_cp_e2e.py: every rank passes its local slice
                    # of h0 and receives a non-zero local dht when output_final_state=True.
                    h0_loc = None if h0_global is None else h0_global[start_seq: start_seq + n_local].clone()
                    dht_loc = None if dht_global is None else dht_global[start_seq: start_seq + n_local].clone()
                    if poison_non_owned_nan:
                        if h0_loc is not None and not ctx.is_first_rank:
                            h0_loc[0].fill_(float("nan"))
                        if dht_loc is not None and not ctx.is_last_rank:
                            dht_loc[-1].fill_(float("nan"))

                    caller_h0_before[r] = None if h0_loc is None else h0_loc.clone()
                    caller_dht_before[r] = None if dht_loc is None else dht_loc.clone()

                    a_dummy = torch.empty(1, part, H, chunk_size)
                    cp_h0, cp_cache = prep_mod.cp_preprocess_fwd(
                        ctx,
                        k=k[:, lo_r:hi_r], v=v[:, lo_r:hi_r], a=a_dummy,
                        g=g[:, lo_r:hi_r], beta=beta[:, lo_r:hi_r],
                        initial_state=h0_loc, state_v_first=state_v_first,
                        enable_fwd_cp_cache=True,
                    )
                    _, cp_dht = prep_mod.cp_preprocess_bwd(
                        ctx,
                        q=q[:, lo_r:hi_r], k=k[:, lo_r:hi_r], v=v[:, lo_r:hi_r], a=a_dummy,
                        g=g[:, lo_r:hi_r], beta=beta[:, lo_r:hi_r], do=do[:, lo_r:hi_r],
                        dht=dht_loc, scale=scale, initial_state=h0_loc,
                        state_v_first=state_v_first, cp_cache=cp_cache,
                    )
                    actual_h0[r] = cp_h0
                    actual_dht[r] = cp_dht
                    caller_h0_after[r] = h0_loc
                    caller_dht_after[r] = dht_loc
                except Exception as exc:  # pragma: no cover  # noqa: BLE001
                    with lock:
                        errors.append(exc)
                    active_group.barrier.abort()

            threads = [threading.Thread(target=worker, args=(r,)) for r in range(world_size)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            if errors:
                root = next(
                    (e for e in errors if not isinstance(e, threading.BrokenBarrierError)),
                    errors[0],
                )
                raise root

            return {
                "ctxs": ctxs,
                "actual_h0": actual_h0,
                "expected_h0": expected_h0,
                "actual_dht": actual_dht,
                "expected_dht": expected_dht,
                "caller_h0_before": caller_h0_before,
                "caller_h0_after": caller_h0_after,
                "caller_dht_before": caller_dht_before,
                "caller_dht_after": caller_dht_after,
                "captured": captured,
            }

        return run_ranks

    return configure


_INTER_LAYOUTS = [
    pytest.param([0, 192], 3, id="single-ws3"),
    pytest.param([0, 256], 4, id="single-ws4"),
    pytest.param([0, 32, 160, 192], 3, id="multi-doc-interior-ws3"),
    pytest.param([0, 96, 192], 3, id="shared-middle-split-ws3"),
    pytest.param([0, 64, 128, 192], 3, id="per-card-ws3"),
]


@pytest.mark.parametrize("cu_global, world_size", _INTER_LAYOUTS)
@pytest.mark.parametrize("slot_scan", [False, True], ids=["unpack", "slot-scan"])
@pytest.mark.parametrize("state_v_first", [False, True], ids=["kv", "vk"])
def test_pure_inter_fwd_and_bwd_zero_non_boundary_states(
    cp_preprocess_env, cu_global, world_size, slot_scan, state_v_first,
):
    """Pure-inter preprocessing must zero non-owned boundary slots (`initial_state[0]`
    on non-first ranks and `dht[-1]` on non-last ranks) just like inter+intra, so
    interior ranks do not inject duplicate initial states or spurious terminal grads."""
    run_ranks = cp_preprocess_env(slot_scan=slot_scan)
    res = run_ranks(cu_global, world_size, state_v_first=state_v_first, use_h0=True, use_dht=True)

    for r in range(world_size):
        torch.testing.assert_close(
            res["actual_h0"][r].double(), res["expected_h0"][r],
            rtol=1e-5, atol=1e-5,
            msg=f"rank {r}/{world_size} forward entering state mismatch",
        )
        torch.testing.assert_close(
            res["actual_dht"][r].double(), res["expected_dht"][r],
            rtol=1e-5, atol=1e-5,
            msg=f"rank {r}/{world_size} backward terminal grad mismatch",
        )
        # Caller tensors must not be mutated in place.
        assert torch.equal(res["caller_h0_after"][r], res["caller_h0_before"][r])
        assert torch.equal(res["caller_dht_after"][r], res["caller_dht_before"][r])


@pytest.mark.parametrize("cu_global, world_size", [
    pytest.param([0, 192], 3, id="single-ws3"),
    pytest.param([0, 32, 160, 192], 3, id="multi-doc-interior-ws3"),
])
@pytest.mark.parametrize("slot_scan", [False, True], ids=["unpack", "slot-scan"])
def test_pure_inter_ignores_nan_in_non_owned_boundary_slots(
    cp_preprocess_env, cu_global, world_size, slot_scan,
):
    """Non-owned slots (`initial_state[0]` when not first rank, `dht[-1]` when not
    last rank) must be completely ignored even if they contain NaNs."""
    run_ranks = cp_preprocess_env(slot_scan=slot_scan)
    res = run_ranks(
        cu_global, world_size, use_h0=True, use_dht=True, poison_non_owned_nan=True,
    )

    for r in range(world_size):
        assert not torch.isnan(res["actual_h0"][r]).any(), f"rank {r}: NaN in cp_h0"
        assert not torch.isnan(res["actual_dht"][r]).any(), f"rank {r}: NaN in cp_dht"
        torch.testing.assert_close(
            res["actual_h0"][r].double(), res["expected_h0"][r], rtol=1e-5, atol=1e-5,
        )
        torch.testing.assert_close(
            res["actual_dht"][r].double(), res["expected_dht"][r], rtol=1e-5, atol=1e-5,
        )


@pytest.mark.parametrize("use_h0, use_dht", [
    pytest.param(False, False, id="none-none"),
    pytest.param(True, False, id="h0-none"),
    pytest.param(False, True, id="none-dht"),
])
@pytest.mark.parametrize("slot_scan", [False, True], ids=["unpack", "slot-scan"])
def test_pure_inter_optional_states(cp_preprocess_env, use_h0, use_dht, slot_scan):
    """None initial_state / dht combinations must succeed and match the reference."""
    run_ranks = cp_preprocess_env(slot_scan=slot_scan)
    res = run_ranks([0, 192], 3, use_h0=use_h0, use_dht=use_dht)

    for r in range(3):
        if res["expected_h0"][r] is None:
            assert res["actual_h0"][r] is None
        else:
            torch.testing.assert_close(
                res["actual_h0"][r].double(), res["expected_h0"][r], rtol=1e-5, atol=1e-5,
            )
        if res["expected_dht"][r] is None:
            assert res["actual_dht"][r] is None
        else:
            torch.testing.assert_close(
                res["actual_dht"][r].double(), res["expected_dht"][r], rtol=1e-5, atol=1e-5,
            )


@pytest.mark.parametrize("slot_scan", [False, True], ids=["unpack", "slot-scan"])
def test_pure_inter_preserves_bf16_state_dtype(cp_preprocess_env, slot_scan):
    """Cloning and zeroing non-owned boundary slots must preserve non-fp32 state dtypes."""
    run_ranks = cp_preprocess_env(slot_scan=slot_scan)
    res = run_ranks(
        [0, 192], 3, state_dtype=torch.bfloat16, use_h0=True, use_dht=True,
    )

    for r in range(3):
        assert res["captured"]["h0_in"][r].dtype == torch.bfloat16
        assert res["captured"]["dht_in"][r].dtype == torch.bfloat16
        torch.testing.assert_close(
            res["actual_h0"][r].double(), res["expected_h0"][r], rtol=2e-2, atol=2e-2,
        )
        torch.testing.assert_close(
            res["actual_dht"][r].double(), res["expected_dht"][r], rtol=2e-2, atol=2e-2,
        )


def test_pure_inter_zeroes_only_non_owned_slots_passed_to_kernels(cp_preprocess_env):
    """Directly verify what `fused_gdr_h` and `fused_gdr_dh` receive on every rank."""
    run_ranks = cp_preprocess_env(slot_scan=False)
    # Rank 1 has N=2 (doc 0 tail + doc 1 head): h0_in[0]==0, h0_in[1]!=0; dht_in[0]!=0, dht_in[1]==0.
    res = run_ranks([0, 96, 192], 3, use_h0=True, use_dht=True)
    ctxs = res["ctxs"]
    for r in range(3):
        h0_in = res["captured"]["h0_in"][r]
        dht_in = res["captured"]["dht_in"][r]
        if ctxs[r].is_first_rank:
            assert torch.equal(h0_in, res["caller_h0_before"][r])
        else:
            assert torch.equal(h0_in[0], torch.zeros_like(h0_in[0]))
            if h0_in.shape[0] > 1:
                assert torch.equal(h0_in[1:], res["caller_h0_before"][r][1:])
        if ctxs[r].is_last_rank:
            assert torch.equal(dht_in, res["caller_dht_before"][r])
        else:
            assert torch.equal(dht_in[-1], torch.zeros_like(dht_in[-1]))
            if dht_in.shape[0] > 1:
                assert torch.equal(dht_in[:-1], res["caller_dht_before"][r][:-1])


@pytest.mark.parametrize("supports_full_chunks", [False, True], ids=["non-ppu-sm89", "ppu-m890p"])
def test_cp_bwd_full_chunks_requires_ppu_capability_flag(
    cp_preprocess_env, monkeypatch, supports_full_chunks
):
    """`cp_preprocess_bwd` must gate `full_chunks=True` on `_CP_SUPPORTS_FULL_CHUNKS`,
    not on `compute_version == '8.9'` (which breaks CPU tests and non-PPU SM89)."""
    cp_preprocess_env(slot_scan=False)
    import flash_qla.ops.gated_delta_rule.chunk as chunk_mod
    import flash_qla.ops.gated_delta_rule.chunk.cp.preprocess as prep_mod

    # Simulate non-PPU SM89 when supports_full_chunks=False: bare compute_version=="8.9"
    # must NOT leak PPU-only `full_chunks=True` to fused_gdr_dh.
    monkeypatch.setattr(chunk_mod, "compute_version", "8.9", raising=False)
    monkeypatch.setattr(chunk_mod, "_CP_SUPPORTS_FULL_CHUNKS", supports_full_chunks, raising=False)

    seen_kwargs = {}

    def spy_fused_gdr_dh(
        q, k, a, g, b, do, dht, output_dh0, output_dh, scale,
        cu_seqlens, num_warmup_chunks, state_v_first, **kwargs,
    ):
        seen_kwargs.update(kwargs)
        N = len(cu_seqlens) - 1
        return None, torch.zeros((N, do.shape[2], k.shape[-1], do.shape[-1]), dtype=torch.float32)

    monkeypatch.setattr(chunk_mod, "fused_gdr_dh", spy_fused_gdr_dh, raising=False)

    T, H, D = 64, 2, 128
    cu = torch.tensor([0, T], dtype=torch.int32)
    q = torch.randn(1, T, H, D)
    k = torch.randn(1, T, H, D)
    v = torch.randn(1, T, H, D)
    a = torch.randn(1, T, H, 64)
    g = torch.randn(1, T, H)
    beta = torch.randn(1, T, H)
    do = torch.randn(1, T, H, D)
    h0 = torch.zeros(1, H, D, D)
    m_first = torch.eye(D).view(1, 1, D, D).expand(1, H, D, D).clone()
    ctx = types.SimpleNamespace(
        is_inter=True,
        is_intra=False,
        is_zigzag=False,
        is_first_rank=True,
        is_last_rank=True,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu,
    )
    cp_cache = types.SimpleNamespace(h0=h0, m_first=m_first)
    monkeypatch.setattr(
        prep_mod, "_inter_correct_bwd", lambda dh_seq, *args, **kwargs: dh_seq
    )

    prep_mod.cp_preprocess_bwd(
        cp_context=ctx, q=q, k=k, v=v, a=a, g=g, beta=beta, do=do,
        dht=None, scale=1.0, initial_state=None, state_v_first=False, cp_cache=cp_cache,
    )

    if supports_full_chunks:
        assert seen_kwargs == {"full_chunks": True}
    else:
        assert "full_chunks" not in seen_kwargs
