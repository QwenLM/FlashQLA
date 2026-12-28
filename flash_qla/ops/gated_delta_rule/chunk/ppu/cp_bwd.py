# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets

from .utils import should_enable_aiu


@tilelang.jit(
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
)
def tilelang_prepare_dh(
    H, Hg, DK, DV, chunk_size, scale, accum_dtype, qkva_dtype,
    g_dtype, b_dtype, dht_dtype, dh_dtype, o_dtype, seqlen_dtype,
    use_dht, store_dh0, store_dh, is_varlen, is_cp, state_v_first,
    enable_aiu: bool = False, full_chunks: bool = False,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size
    batch = 1 if is_varlen else batch_size
    q_shape = (batch, num_tokens, Hg, DK)
    a_shape = (batch, num_tokens, H, block_S)
    g_shape = (batch, num_tokens, H)
    do_shape = (batch, num_tokens, H, DV)
    state_shape = (DV, DK) if state_v_first else (DK, DV)
    dht_shape = (batch_size, H, *state_shape)
    dh_shape = (batch, num_chunks, H, *state_shape)

    @T.prim_func
    def kernel(
        q: T.Tensor(q_shape, qkva_dtype),
        k: T.Tensor(q_shape, qkva_dtype),
        a: T.Tensor(a_shape, qkva_dtype),
        g: T.Tensor(g_shape, g_dtype),
        b: T.Tensor(g_shape, b_dtype),
        do: T.Tensor(do_shape, o_dtype),
        dht: T.Tensor(dht_shape, dht_dtype),
        cu_seqlens: T.Tensor((batch_size + 1,), seqlen_dtype),
        chunk_offsets: T.Tensor((batch_size + 1,), seqlen_dtype),
        num_warmup_chunks: T.Tensor((batch_size, H), seqlen_dtype),
        dh: T.Tensor(dh_shape, dh_dtype),
        dh0: T.Tensor(dht_shape, accum_dtype),
    ):
        with T.Kernel(batch_size * H, threads=512) as (bbh,):
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)
            batch_idx = T.alloc_var("int32")
            seq_start = T.alloc_var("int32")
            seq_end = T.alloc_var("int32")
            chunk_start = T.alloc_var("int32")
            num_iters = T.alloc_var("int32")
            batch_idx = 0 if is_varlen else bb
            seq_start = cu_seqlens[bb] if is_varlen else 0
            seq_end = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start = chunk_offsets[bb] if is_varlen else 0
            num_iters = T.ceildiv(seq_end - seq_start, block_S)
            if is_cp:
                num_iters = T.min(num_iters, T.max(num_warmup_chunks[bb, bh], 0))

            q_shared = T.alloc_shared((block_S, DK), qkva_dtype)
            k_shared = T.alloc_shared((block_S, DK), qkva_dtype)
            a_shared = T.alloc_shared((block_S, block_S), qkva_dtype)
            do_shared = T.alloc_shared((block_S, DV), o_dtype)
            g_shared = T.alloc_shared((block_S,), accum_dtype)
            b_shared = T.alloc_shared((block_S,), accum_dtype)
            dh_shared = T.alloc_shared(state_shape, qkva_dtype)
            x_shared = T.alloc_shared((block_S, DK), qkva_dtype)
            y_shared = T.alloc_shared((block_S, DV), qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), qkva_dtype)
            dh_fragment = T.alloc_fragment(state_shape, accum_dtype)
            x_fragment = T.alloc_fragment((block_S, DK), accum_dtype)
            y_fragment = T.alloc_fragment((block_S, DV), accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), accum_dtype)
            r_fragment = T.alloc_fragment((block_S, DK), accum_dtype)
            g_last = T.alloc_local((1,), accum_dtype)
            T.use_swizzle(10)

            if use_dht:
                T.copy(dht[bb, bh, :, :], dh_fragment)
            else:
                T.clear(dh_fragment)

            # Backward warmup visits the partition prefix in reverse order.
            for i_s in T.serial(num_iters):
                chunk_idx = num_iters - 1 - i_s
                left = seq_start + chunk_idx * block_S
                right = left + block_S
                if full_chunks and enable_aiu:
                    # Commit the four independent input tiles together. The gate
                    # loads and dh staging do not depend on any of them.
                    T.copy(q[batch_idx, left:right, bhg, :], q_shared,
                           prefer_instruction="aiu", annotations={"no_implicit_async_commit_wait": 1})
                    T.copy(k[batch_idx, left:right, bhg, :], k_shared,
                           prefer_instruction="aiu", annotations={"no_implicit_async_commit_wait": 1})
                    T.copy(a[batch_idx, left:right, bh, :], a_shared,
                           prefer_instruction="aiu", annotations={"no_implicit_async_commit_wait": 1})
                    T.copy(do[batch_idx, left:right, bh, :], do_shared,
                           prefer_instruction="aiu", annotations={"no_implicit_async_commit_wait": 1})
                    T.ptx_commit_group()
                elif right <= seq_end:
                    T.copy(q[batch_idx, left:right, bhg, :], q_shared)
                    T.copy(k[batch_idx, left:right, bhg, :], k_shared)
                    T.copy(a[batch_idx, left:right, bh, :], a_shared)
                    T.copy(do[batch_idx, left:right, bh, :], do_shared)
                else:
                    for j_s, j_k in T.Parallel(block_S, DK):
                        if left + j_s < seq_end:
                            q_shared[j_s, j_k] = q[batch_idx, left + j_s, bhg, j_k]
                            k_shared[j_s, j_k] = k[batch_idx, left + j_s, bhg, j_k]
                        else:
                            q_shared[j_s, j_k] = 0
                            k_shared[j_s, j_k] = 0
                    for j_s, j_t in T.Parallel(block_S, block_S):
                        a_shared[j_s, j_t] = T.if_then_else(
                            left + j_s < seq_end, a[batch_idx, left + j_s, bh, j_t], 0,
                        )
                    for j_s, j_v in T.Parallel(block_S, DV):
                        do_shared[j_s, j_v] = T.if_then_else(
                            left + j_s < seq_end, do[batch_idx, left + j_s, bh, j_v], 0,
                        )
                for j_s in T.Parallel(block_S):
                    if full_chunks:
                        g_shared[j_s] = T.exp2(g[batch_idx, left + j_s, bh] * 1.442695)
                        b_shared[j_s] = b[batch_idx, left + j_s, bh]
                    else:
                        g_shared[j_s] = T.exp2(
                            g[batch_idx, T.min(left + j_s, seq_end - 1), bh] * 1.442695,
                        )
                        b_shared[j_s] = T.if_then_else(
                            left + j_s < seq_end, b[batch_idx, left + j_s, bh], 0,
                        )
                T.copy(dh_fragment, dh_shared)
                if full_chunks and enable_aiu:
                    T.ptx_wait_group(0)
                T.sync_threads()
                if store_dh:
                    T.copy(dh_shared, dh[batch_idx, chunk_start + chunk_idx, bh, :, :])

                # X = A diag(beta) K; P = -tril(Q K^T).
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_shared[j_s, j_t] *= b_shared[j_t]
                T.sync_threads()
                T.gemm(a_shared, k_shared, x_fragment, clear_accum=True)
                T.copy(x_fragment, x_shared)
                T.gemm(q_shared, k_shared, p_fragment, transpose_B=True, clear_accum=True)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_fragment[j_s, j_t] = T.if_then_else(j_s >= j_t, -p_fragment[j_s, j_t], 0)
                T.copy(p_fragment, p_shared)
                T.sync_threads()

                # Rg = scale exp(g) (Q + P X).
                T.copy(q_shared, r_fragment)
                T.gemm(p_shared, x_shared, r_fragment, clear_accum=False)
                for j_s, j_k in T.Parallel(block_S, DK):
                    r_fragment[j_s, j_k] *= scale * g_shared[j_s]
                if full_chunks and enable_aiu:
                    T.sync_threads()
                T.copy(r_fragment, q_shared)
                g_last[0] = g_shared[block_S - 1]
                if state_v_first:
                    T.gemm(k_shared, dh_shared, y_fragment, transpose_B=True, clear_accum=True)
                else:
                    T.gemm(k_shared, dh_shared, y_fragment, clear_accum=True)
                for j_s, j_v in T.Parallel(block_S, DV):
                    y_fragment[j_s, j_v] *= -g_last[0]
                T.copy(y_fragment, y_shared)
                for j_0, j_1 in T.Parallel(*state_shape):
                    dh_fragment[j_0, j_1] *= g_last[0]
                T.sync_threads()

                # dh = exp(g_last) dh + Rg^T dO + X^T Y.
                if state_v_first:
                    T.gemm(do_shared, q_shared, dh_fragment, transpose_A=True, clear_accum=False)
                    T.gemm(y_shared, x_shared, dh_fragment, transpose_A=True, clear_accum=False)
                else:
                    T.gemm(q_shared, do_shared, dh_fragment, transpose_A=True, clear_accum=False)
                    T.gemm(x_shared, y_shared, dh_fragment, transpose_A=True, clear_accum=False)
                T.sync_threads()
            if store_dh0:
                T.copy(dh_fragment, dh0[bb, bh, :, :])
    if enable_aiu:
        return kernel.with_attr(
            "tilelang_pass_configs", {"tl.disable_aiu_lower": False},
        )
    return kernel


def fused_gdr_dh(
    q: torch.Tensor, k: torch.Tensor, a: torch.Tensor, g: torch.Tensor,
    b: torch.Tensor, do: torch.Tensor, dht: torch.Tensor | None = None,
    output_dh0: bool = True, output_dh: bool = True, scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    num_warmup_chunks: torch.Tensor | None = None, state_v_first: bool = False,
    full_chunks: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    H, V = do.shape[-2:]
    chunk_size = a.shape[-1]
    assert K == V == 128 and chunk_size == 64
    assert H % Hg == 0
    scale = K ** -0.5 if scale is None else scale
    is_varlen = cu_seqlens is not None
    is_cp = num_warmup_chunks is not None
    if not is_varlen:
        assert not is_cp
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size)
        cu_seqlens = torch.empty(batch_size + 1, dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty_like(cu_seqlens)
    else:
        assert batch_size == 1
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
    if num_warmup_chunks is None:
        num_warmup_chunks = torch.empty(
            (real_batch_size, H), dtype=cu_seqlens.dtype, device=k.device,
        )
    else:
        assert num_warmup_chunks.shape == (real_batch_size, H)
        num_warmup_chunks = num_warmup_chunks.to(cu_seqlens.dtype).contiguous()
    state_shape = (V, K) if state_v_first else (K, V)
    use_dht = dht is not None
    if dht is None:
        dht = torch.empty((real_batch_size, H, *state_shape), dtype=torch.float32, device=k.device)
    # Unvisited warmup slots have a defined zero value.
    allocator = torch.zeros if is_cp and output_dh else torch.empty
    dh = allocator(
        (batch_size, num_chunks if output_dh else 0, H, *state_shape), dtype=k.dtype, device=k.device,
    )
    dh0 = torch.empty((real_batch_size, H, *state_shape), dtype=torch.float32, device=k.device)
    compiled = tilelang_prepare_dh(
        H, Hg, K, V, chunk_size, scale, accum_dtype="float32", qkva_dtype=k.dtype,
        g_dtype=g.dtype, b_dtype=b.dtype, dht_dtype=dht.dtype, dh_dtype=dh.dtype,
        o_dtype=do.dtype, seqlen_dtype=cu_seqlens.dtype, use_dht=use_dht,
        store_dh0=output_dh0, store_dh=output_dh, is_varlen=is_varlen,
        is_cp=is_cp, state_v_first=state_v_first,
        enable_aiu=should_enable_aiu(tilelang_prepare_dh), full_chunks=full_chunks,
    )
    compiled(q, k, a, g, b, do, dht, cu_seqlens, chunk_offsets, num_warmup_chunks, dh, dh0)
    return dh if output_dh else None, dh0 if output_dh0 else None
