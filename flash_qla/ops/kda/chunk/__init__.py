# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

"""Chunked KDA (Kimi Delta Attention: delta rule with a per-channel gate), forward and backward, Hopper only.

The kernels work on 64-token chunks of equal-length sequences, or of variable-length sequences each padded to whole
chunks. ``chunk_kda`` maps any input onto that layout with differentiable PyTorch ops (zero padding, GVA head
expansion, V-first state transpose), so autograd handles their gradients. Zero-padded tokens are exact no-ops:
``k = 0`` adds nothing to the state and ``g = 0`` decays nothing.

Gate numerics: the diagonal 16x16 blocks of the intra-chunk matrices are factored around their first row so that
they run on tensor cores. With ``safe_gate=True`` (log gates in ``[-5, 0]``) whole blocks are used and the guard clamp
(``-5.3``) never triggers. Otherwise 8x8 sub-blocks clamp the per-token log gate at ``-10``
(``hopper.intra_fwd.GATE_CLAMP_LOG2``), and rows 8..15 against keys 0..7 are computed exactly. For gates in
``[-10, 0]`` the result is the exact KDA recurrence. Otherwise only pairs ``(i, j)`` of one sub-block with a token
between them whose log gate is below ``-10`` are affected; their true and computed weights are then both below
``e^-10``, so the absolute error per weight is below ``4.6e-5``. All gate references are causal: outputs of a prefix
do not depend on later tokens.
"""

import torch
import torch.nn.functional as F
import tilelang
import triton
import triton.language as tl

from flash_qla.utils import input_guard, tensor_cache

if tilelang.contrib.nvcc.get_target_compute_version() == "9.0":
    from .hopper import kda_intra_fwd, fused_kda_fwd, fused_kda_dhu, fused_kda_bwd

    _HAS_KDA = True
else:
    _HAS_KDA = False

CHUNK_SIZE = 64


class ChunkKDAFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        safe_gate,
        chunk_offsets,
    ):
        G, Aqk, Ainv, qg, kg, kd, egl, q, k, q_rstd, k_rstd = kda_intra_fwd(
            q, k, g, beta, scale, use_qk_l2norm_in_kernel, safe_gate=safe_gate
        )
        o, h, ht = fused_kda_fwd(
            qg,
            kg,
            kd,
            v,
            Ainv,
            Aqk,
            egl,
            beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_offsets=chunk_offsets,
        )
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            G,
            beta,
            Aqk,
            Ainv,
            h,
            qg,
            kg,
            kd,
            egl,
            initial_state,
            chunk_offsets,
        )
        ctx.scale = scale
        ctx.safe_gate = safe_gate
        ctx.g_dtype = g.dtype
        ctx.num_seqs = (
            chunk_offsets.shape[0] - 1 if chunk_offsets is not None else q.shape[0]
        )
        return o, ht

    @staticmethod
    @input_guard
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, do, dht):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            G,
            beta,
            Aqk,
            Ainv,
            h,
            qg,
            kg,
            kd,
            egl,
            initial_state,
            chunk_offsets,
        ) = ctx.saved_tensors
        dh, dv, dh0 = fused_kda_dhu(
            qg,
            kg,
            kd,
            do,
            Ainv,
            Aqk,
            egl,
            beta,
            dht,
            ctx.num_seqs,
            chunk_offsets=chunk_offsets,
        )
        dq, dk, dg, db = fused_kda_bwd(
            q,
            k,
            G,
            kg,
            kd,
            v,
            do,
            dv,
            Ainv,
            Aqk,
            egl,
            beta,
            h,
            dh,
            ctx.scale,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            safe_gate=ctx.safe_gate,
        )
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv,
            dg.to(ctx.g_dtype),
            db.to(beta.dtype),
            None,
            dh0 if initial_state is not None else None,
            None,
            None,
            None,
            None,
        )


@triton.jit
def _gather_rows_kernel(x, y, idx, D, BD: tl.constexpr):
    i_r, i_d = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_src = tl.load(idx + i_r).to(tl.int64)
    o_d = i_d * BD + tl.arange(0, BD)
    m_d = o_d < D
    b_x = tl.load(x + i_src * D + o_d, mask=m_d & (i_src >= 0), other=0)
    tl.store(y + i_r * D + o_d, b_x, mask=m_d)


def _gather_rows(x, idx):
    """``y[0, r] = x[0, idx[r]]`` for ``idx[r] >= 0`` and zero otherwise."""
    D = x[0].numel() // x.shape[1]
    y = x.new_empty(1, idx.shape[0], *x.shape[2:])
    BD = min(triton.next_power_of_2(D), 4096)
    _gather_rows_kernel[(idx.shape[0], triton.cdiv(D, BD))](
        x, y, idx, D, BD=BD, num_warps=4
    )
    return y


class _VarlenPad(torch.autograd.Function):
    """Moves token ``t`` to position ``dst[t]`` of a zero-filled ``[1, T_pad, ...]`` tensor (``src`` is the inverse map)."""

    @staticmethod
    def forward(ctx, x, src, dst):
        ctx.save_for_backward(src, dst)
        return _gather_rows(x.contiguous(), src)

    @staticmethod
    def backward(ctx, dy):
        src, dst = ctx.saved_tensors
        return _gather_rows(dy.contiguous(), dst), None, None


class _VarlenUnpad(torch.autograd.Function):
    """The inverse of `_VarlenPad`."""

    @staticmethod
    def forward(ctx, x, src, dst):
        ctx.save_for_backward(src, dst)
        return _gather_rows(x.contiguous(), dst)

    @staticmethod
    def backward(ctx, dy):
        src, dst = ctx.saved_tensors
        return _gather_rows(dy.contiguous(), src), None, None


@tensor_cache
def _prepare_varlen_layout(cu_seqlens):
    """Chunk offsets and token maps of the per-sequence chunk-padded layout, cached per ``cu_seqlens`` so that the
    host sync happens once per batch rather than once per layer."""
    cu_cpu = cu_seqlens.cpu().long()
    lens = cu_cpu[1:] - cu_cpu[:-1]
    chunk_offsets_cpu = F.pad(((lens + CHUNK_SIZE - 1) // CHUNK_SIZE).cumsum(0), (1, 0))
    T_pad = int(chunk_offsets_cpu[-1]) * CHUNK_SIZE
    T_real = int(cu_cpu[-1])
    chunk_offsets = chunk_offsets_cpu.to(device=cu_seqlens.device, dtype=torch.int32)
    src, dst = None, None
    if bool((lens % CHUNK_SIZE != 0).any()):
        src, dst = _build_varlen_maps(cu_seqlens, T_real, T_pad)
    return chunk_offsets, T_pad, T_real, src, dst


def _build_varlen_maps(cu_seqlens, T_real, T_pad):
    """``dst[t]``: padded position of token ``t``; ``src``: the inverse map, -1 on padding positions."""
    t = torch.arange(T_real, device=cu_seqlens.device)
    cu = cu_seqlens.long()
    seq_id = torch.searchsorted(cu[1:], t, right=True)
    padded_start = (
        F.pad(((cu[1:] - cu[:-1] + CHUNK_SIZE - 1) // CHUNK_SIZE).cumsum(0), (1, 0))[
            :-1
        ]
        * CHUNK_SIZE
    )
    dst = t - cu[seq_id] + padded_start[seq_id]
    src = torch.full((T_pad,), -1, dtype=torch.long, device=cu.device).index_copy_(
        0, dst, t
    )
    return src, dst


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    state_v_first: bool = False,
    safe_gate: bool = False,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`, `K` in {128, 256}.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]` with `V == K`.
            GVA (Grouped Value Attention) is applied if `HV > H`, where `HV` must be divisible by `H`.
        g (torch.Tensor):
            per-channel (forget) gate of shape `[B, T, HV, K]` in log space (pre-computed decay, `<= 0`).
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        scale (Optional[float]):
            Scale factor for the attention scores. If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, HV, K, V]` (float32) for `N` input sequences. Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, HV, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool):
            Whether to apply L2norm to the q/k tensor internally. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API. Requires `B == 1`.
        state_v_first (Optional[bool]):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        safe_gate (Optional[bool]):
            Promise that every per-token log gate is in ``[-5, 0]`` (e.g. a lower-bounded gate); enables a faster
            evaluation of the diagonal intra-chunk blocks. Default: ``False``.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from flash_qla import chunk_kda
        >>> B, T, H, K = 4, 2048, 8, 128
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> v = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> g = F.logsigmoid(torch.randn(B, T, H, K, dtype=torch.float32, device='cuda'))
        >>> beta = torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_kda(q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
    """
    if not _HAS_KDA:
        raise NotImplementedError(
            f"chunk_kda supports sm90 only. Found compute version: {tilelang.contrib.nvcc.get_target_compute_version()}"
        )
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype == torch.bfloat16 or q.dtype == torch.float16, (
        "FlashQLA only supports bfloat16 and float16."
    )
    H, K, HV, V = q.shape[2], q.shape[3], v.shape[2], v.shape[3]
    assert K == V and K in (128, 256), (
        f"chunk_kda supports K == V in (128, 256), got K={K}, V={V}."
    )
    assert q.shape == k.shape and HV % H == 0, (
        "num_qk_heads must be divisible to num_v_heads."
    )
    assert g.shape == (*v.shape[:3], K) and beta.shape == v.shape[:3]
    if initial_state is not None:
        assert initial_state.dtype == torch.float32, "initial_state must be float32."
    if scale is None:
        scale = K**-0.5
    if HV != H:
        q = q.repeat_interleave(HV // H, dim=2)
        k = k.repeat_interleave(HV // H, dim=2)
    if initial_state is not None and state_v_first:
        initial_state = initial_state.transpose(-1, -2)

    BT = CHUNK_SIZE
    T = q.shape[1]
    src, dst, chunk_offsets = None, None, None
    if cu_seqlens is None:
        T_pad = (T + BT - 1) // BT * BT
    else:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        chunk_offsets, T_pad, T_real, src, dst = _prepare_varlen_layout(cu_seqlens)
        if T_real != T:
            if dst is None:
                src, dst = _build_varlen_maps(cu_seqlens, T_real, T_pad)
            # tokens after the last sequence are not attended to: their output is zero
            q, k, v, g, beta = (x[:, :T_real] for x in (q, k, v, g, beta))
    needs_pad = T_pad != T or dst is not None
    if needs_pad:
        if dst is None:
            q, k, v, g, beta = (
                F.pad(x, (0, 0) * (x.ndim - 2) + (0, T_pad - T))
                for x in (q, k, v, g, beta)
            )
        else:
            q, k, v, g, beta = (
                _VarlenPad.apply(x, src, dst) for x in (q, k, v, g, beta)
            )

    o, ht = ChunkKDAFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        safe_gate,
        chunk_offsets,
    )
    if needs_pad:
        o = o[:, :T] if dst is None else _VarlenUnpad.apply(o, src, dst)
        if o.shape[1] != T:
            # tokens after the last sequence are not attended to
            o = F.pad(o, (0, 0, 0, 0, 0, T - o.shape[1]))
    if ht is not None and state_v_first:
        ht = ht.transpose(-1, -2)
    return o, ht
