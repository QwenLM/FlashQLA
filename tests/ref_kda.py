# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
"""Token-by-token KDA reference (delta rule with a per-channel gate), differentiable, any dtype."""

import torch


def recurrent_kda_ref(q, k, v, g, beta, scale, initial_state=None):
    """q, k: [B, T, H, K] (already L2-normalised), v: [B, T, H, V], g: [B, T, H, K] log decay, beta: [B, T, H].

    S_t = diag(exp(g_t)) S_{t-1};  S_t += beta_t k_t (v_t - k_t^T S_t)^T;  o_t = scale q_t^T S_t.
    Returns (o [B, T, H, V], S_T [B, H, K, V]).
    """
    B, T, H, K = q.shape
    V = v.shape[-1]
    S = q.new_zeros(B, H, K, V) if initial_state is None else initial_state.to(q.dtype)
    o = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None]
        kt = k[:, t]
        u = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)
        S = S + torch.einsum("bhk,bhv->bhkv", kt * beta[:, t, :, None], u)
        o.append(torch.einsum("bhk,bhkv->bhv", q[:, t] * scale, S))
    if not o:
        return v.new_zeros(B, 0, H, V), S
    return torch.stack(o, 1), S


def chunk_kda_ref(q, k, v, g, beta, scale, initial_state=None, cu_seqlens=None):
    """Same as recurrent_kda_ref, per sequence of ``cu_seqlens`` (batch 1) when given."""
    if cu_seqlens is None:
        return recurrent_kda_ref(q, k, v, g, beta, scale, initial_state)
    os_, ss = [], []
    cu = cu_seqlens.tolist()
    for n in range(len(cu) - 1):
        sl = slice(cu[n], cu[n + 1])
        h0 = None if initial_state is None else initial_state[n : n + 1]
        o_n, s_n = recurrent_kda_ref(
            q[:, sl], k[:, sl], v[:, sl], g[:, sl], beta[:, sl], scale, h0
        )
        os_.append(o_n)
        ss.append(s_n)
    return torch.cat(os_, 1), torch.cat(ss, 0)
