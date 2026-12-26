# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T
from tilelang.layout import make_ppu_swizzled_layout
from tilelang.ppu.intrinsics.macro.mma_macro_generator import PPUTensorCoreIntrinEmitter

from flash_qla.utils.index import prepare_chunk_layout

from .utils import should_enable_aiu


MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def tilelang_fused_chunk_gdr_fwd(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    store_o,
    is_varlen,
    is_cp,
    state_v_first,
    block_DV=128,
    enable_aiu=False,
    store_v_new=False,
):
    assert enable_aiu, "PPU fwd intrinsic path requires AIU copy (arch >= ppu0015)"
    assert qkva_dtype in (torch.float16, torch.bfloat16), "intrinsic path requires fp16/bf16"

    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    raw_batch_size = T.dynamic("raw_batch_size")
    block_S = chunk_size

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK) if state_v_first else (1, num_chunks, H, DK, DV)
        )
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    h0_shape = (batch_size, H, DV, DK) if state_v_first else (batch_size, H, DK, DV)
    ht_shape = (
        (raw_batch_size, H, DV, DK) if state_v_first else (raw_batch_size, H, DK, DV)
    )

    dtype = "float16" if qkva_dtype == torch.float16 else "bfloat16"
    emitter_params = dict(
        a_dtype=dtype,
        b_dtype=dtype,
        accum_dtype="float32",
        block_row_warps=4,
        block_col_warps=4,
    )
    emitter_p = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=True,
        warp_row_tiles=16,
        warp_col_tiles=16,
        chunk=DK,
        **emitter_params,
    )
    emitter_u = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=state_v_first,
        warp_row_tiles=16,
        warp_col_tiles=block_DV // 4,
        chunk=DK,
        **emitter_params,
    )
    emitter_o = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=state_v_first,
        warp_row_tiles=16,
        warp_col_tiles=block_DV // 4,
        chunk=DK,
        **emitter_params,
    )
    emitter_v = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=False,
        warp_row_tiles=16,
        warp_col_tiles=block_DV // 4,
        chunk=block_S,
        **emitter_params,
    )
    emitter_op = PPUTensorCoreIntrinEmitter(
        a_transposed=False,
        b_transposed=False,
        warp_row_tiles=16,
        warp_col_tiles=block_DV // 4,
        chunk=block_S,
        **emitter_params,
    )
    emitter_s = PPUTensorCoreIntrinEmitter(
        a_transposed=True,
        b_transposed=False,
        warp_row_tiles=DK // 4,
        warp_col_tiles=block_DV // 4,
        chunk=block_S,
        **emitter_params,
    )
    emitter_sv = PPUTensorCoreIntrinEmitter(
        a_transposed=True,
        b_transposed=False,
        warp_row_tiles=block_DV // 4,
        warp_col_tiles=DK // 4,
        chunk=block_S,
        **emitter_params,
    )
    emitter_state = emitter_sv if state_v_first else emitter_s

    @T.prim_func
    def tilelang_fused_chunk_gdr_fwd_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
        raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
        v_new: T.Tensor(v_shape, dtype=qkva_dtype),
    ):
        with T.Kernel(T.ceildiv(DV, block_DV) * batch_size * H, threads=512) as (bbhv,):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            DV_start = bv * block_DV
            DV_end = (bv + 1) * block_DV

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            seq_split_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            raw_batch_idx = T.alloc_var("int32")
            raw_seq_end_idx = T.alloc_var("int32")
            need_store_final_state = T.alloc_var("bool")
            raw_batch_idx = cp_seq_map[bb] if is_cp else bb
            raw_seq_end_idx = (
                raw_cu_seqlens[raw_batch_idx + 1] if is_cp else seq_end_idx
            )
            need_store_final_state = store_final_state & (
                raw_seq_end_idx == seq_end_idx
            )

            num_iters = T.alloc_var("int32")
            roff = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            batch_token_base = T.alloc_var("int32")
            seq_end_row = T.alloc_var("int32")
            copy_left_row = T.alloc_var("int32")
            batch_token_base = batch_idx * num_tokens
            seq_end_row = batch_token_base + seq_end_idx
            # Prefix bounds make AIU pad at the sequence end, not the tensor end.
            q_view = T.Tensor(
                (seq_end_row, Hg * DK),
                dtype,
                data=q.data,
            )
            k_view = T.Tensor(
                (seq_end_row, Hg * DK),
                dtype,
                data=k.data,
            )
            v_view = T.Tensor(
                (seq_end_row, H * DV),
                dtype,
                data=v.data,
            )
            a_view = T.Tensor(
                (seq_end_row, H * block_S),
                dtype,
                data=a.data,
            )
            b_view = T.Tensor(
                (seq_end_row, H),
                b_dtype,
                data=b.data,
            )
            g_view = T.Tensor(
                (seq_end_row, H),
                g_dtype,
                data=g.data,
            )

            q_shared = T.alloc_shared((2 * block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((2 * block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((2 * block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((2 * block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((2 * block_S,), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((2 * block_S,), dtype=accum_dtype, scope="shared")

            # Repack MMA output for coalesced 16-byte-per-lane full-tile stores.
            o_shared = T.alloc_shared((block_S, block_DV), dtype=o_dtype)
            h_shared = T.alloc_shared(
                (block_DV, DK) if state_v_first else (DK, block_DV),
                dtype=qkva_dtype,
            )
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            vn_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared(
                (block_S), dtype=accum_dtype, scope="shared"
            )

            h_fragment = T.alloc_fragment(
                (block_DV, DK) if state_v_first else (DK, block_DV),
                dtype=accum_dtype,
            )
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            v_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_last_local = T.alloc_local((1), dtype=accum_dtype)
            # MMA operand registers; lengths count dtype elements per thread.
            p_lhs_regs = T.alloc_local(
                (emitter_p.warp_rows * emitter_p.local_size_a,), qkva_dtype
            )
            p_rhs_regs = T.alloc_local(
                (emitter_p.warp_cols * emitter_p.local_size_b,), qkva_dtype
            )
            u_lhs_regs = T.alloc_local(
                (emitter_u.warp_rows * emitter_u.local_size_a,), qkva_dtype
            )
            u_rhs_regs = T.alloc_local(
                (emitter_u.warp_cols * emitter_u.local_size_b,), qkva_dtype
            )
            o_lhs_regs = T.alloc_local(
                (emitter_o.warp_rows * emitter_o.local_size_a,), qkva_dtype
            )
            o_rhs_regs = T.alloc_local(
                (emitter_o.warp_cols * emitter_o.local_size_b,), qkva_dtype
            )
            v_lhs_regs = T.alloc_local(
                (emitter_v.warp_rows * emitter_v.local_size_a,), qkva_dtype
            )
            v_rhs_regs = T.alloc_local(
                (emitter_v.warp_cols * emitter_v.local_size_b,), qkva_dtype
            )
            op_lhs_regs = T.alloc_local(
                (emitter_op.warp_rows * emitter_op.local_size_a,), qkva_dtype
            )
            op_rhs_regs = T.alloc_local(
                (emitter_op.warp_cols * emitter_op.local_size_b,), qkva_dtype
            )
            s_lhs_regs = T.alloc_local(
                (emitter_state.warp_rows * emitter_state.local_size_a,), qkva_dtype
            )
            s_rhs_regs = T.alloc_local(
                (emitter_state.warp_cols * emitter_state.local_size_b,), qkva_dtype
            )
            T.annotate_layout(
                {
                    q_shared: make_ppu_swizzled_layout(q_shared, k_major=True),
                    k_shared: make_ppu_swizzled_layout(k_shared, k_major=True),
                    a_shared: make_ppu_swizzled_layout(a_shared, k_major=True),
                    p_shared: make_ppu_swizzled_layout(p_shared, k_major=True),
                    v_shared: make_ppu_swizzled_layout(v_shared, k_major=False),
                    h_shared: make_ppu_swizzled_layout(h_shared, k_major=state_v_first),
                    vd_shared: make_ppu_swizzled_layout(vd_shared, k_major=False),
                    vn_shared: make_ppu_swizzled_layout(vn_shared, k_major=False),
                    o_shared: make_ppu_swizzled_layout(o_shared, k_major=False),
                    p_fragment: emitter_p.make_mma_store_layout(p_fragment),
                    u_fragment: emitter_u.make_mma_store_layout(u_fragment),
                    o_fragment: emitter_o.make_mma_store_layout(o_fragment),
                    v_fragment: emitter_v.make_mma_store_layout(v_fragment),
                    h_fragment: emitter_state.make_mma_store_layout(h_fragment),
                }
            )

            T.use_swizzle(10)

            # Initialize S
            if use_initial_state:
                if state_v_first:
                    T.copy(
                        h0[bb, bh, DV_start:DV_end, 0:DK],
                        h_fragment,
                    )
                else:
                    T.copy(
                        h0[bb, bh, 0:DK, DV_start:DV_end],
                        h_fragment,
                    )
            else:
                T.clear(h_fragment)

            if num_iters > 0:
                left0 = seq_start_idx
                copy_left_row = batch_token_base + left0
                T.copy(
                    q_view[
                        copy_left_row : copy_left_row + block_S,
                        bhg * DK : (bhg + 1) * DK,
                    ],
                    q_shared[0:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    k_view[
                        copy_left_row : copy_left_row + block_S,
                        bhg * DK : (bhg + 1) * DK,
                    ],
                    k_shared[0:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    v_view[
                        copy_left_row : copy_left_row + block_S,
                        bh * DV + DV_start : bh * DV + DV_end,
                    ],
                    v_shared[0:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    b_view[
                        copy_left_row : copy_left_row + block_S,
                        bh : bh + 1,
                    ],
                    b_shared[0:block_S],
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    a_view[
                        copy_left_row : copy_left_row + block_S,
                        bh * block_S : (bh + 1) * block_S,
                    ],
                    a_shared[0:block_S, :],
                    prefer_instruction="aiu",
                    annotations={"no_implicit_async_commit_wait": 1},
                )
                T.copy(
                    g_view[
                        copy_left_row : copy_left_row + block_S,
                        bh : bh + 1,
                    ],
                    g_shared[0:block_S],
                    annotations={"no_implicit_async_commit_wait": 1},
                )

                T.ptx_commit_group()

            # Main Loop
            for i_s in T.serial(num_iters):
                left = seq_start_idx + i_s * block_S
                right = left + block_S
                par = i_s % 2
                nxt = 1 - par
                roff = par * block_S
                noff = nxt * block_S
                T.copy(h_fragment, h_shared)
                T.ptx_wait_group(0)
                for j_s in T.Parallel(block_S):
                    # Overwrite async zero-fill only after wait, on the consuming thread.
                    if left + j_s >= seq_end_idx:
                        g_shared[roff + j_s] = g[batch_idx, seq_end_idx - 1, bh]
                    g_exp_shared[j_s] = T.exp2(g_shared[roff + j_s] * 1.442695)
                T.sync_threads()
                if i_s + 1 < num_iters:
                    left_n = seq_start_idx + (i_s + 1) * block_S
                    copy_left_row = batch_token_base + left_n
                    T.copy(
                        q_view[
                            copy_left_row : copy_left_row + block_S,
                            bhg * DK : (bhg + 1) * DK,
                        ],
                        q_shared[noff : noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        k_view[
                            copy_left_row : copy_left_row + block_S,
                            bhg * DK : (bhg + 1) * DK,
                        ],
                        k_shared[noff : noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        v_view[
                            copy_left_row : copy_left_row + block_S,
                            bh * DV + DV_start : bh * DV + DV_end,
                        ],
                        v_shared[noff : noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        b_view[
                            copy_left_row : copy_left_row + block_S,
                            bh : bh + 1,
                        ],
                        b_shared[noff : noff + block_S],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        a_view[
                            copy_left_row : copy_left_row + block_S,
                            bh * block_S : (bh + 1) * block_S,
                        ],
                        a_shared[noff : noff + block_S, :],
                        prefer_instruction="aiu",
                        annotations={"no_implicit_async_commit_wait": 1},
                    )
                    T.copy(
                        g_view[
                            copy_left_row : copy_left_row + block_S,
                            bh : bh + 1,
                        ],
                        g_shared[noff : noff + block_S],
                        annotations={"no_implicit_async_commit_wait": 1},
                    )

                    T.ptx_commit_group()
                # Gamma = tril(exp(g[:, None] - g[None, :])), with cumulative log-gates g.
                for j_s, j_t in T.Parallel(block_S, block_S):
                    g_fragment[j_s, j_t] = g_shared[roff + j_s] - g_shared[roff + j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    if j_s >= j_t:
                        g_fragment[j_s, j_t] = T.exp2(g_fragment[j_s, j_t] * 1.442695)
                    else:
                        g_fragment[j_s, j_t] = 0
                T.clear(p_fragment)
                for ki in T.serial(DK // 16):
                    emitter_p.ldmatrix_a(
                        p_lhs_regs, q_shared[roff : roff + block_S, :], ki
                    )
                    emitter_p.ldmatrix_b(
                        p_rhs_regs, k_shared[roff : roff + block_S, :], ki
                    )
                    emitter_p.mma(p_lhs_regs, p_rhs_regs, p_fragment, ki)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] = a_shared[roff + j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= g_fragment[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= b_shared[roff + j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_shared[roff + j_s, j_t] = a_fragment[j_s, j_t]

                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_fragment[j_s, j_t] *= scale * g_fragment[j_s, j_t]
                T.copy(p_fragment, p_shared)
                T.clear(u_fragment)
                for ki in T.serial(DK // 16):
                    emitter_u.ldmatrix_a(
                        u_lhs_regs, k_shared[roff : roff + block_S, :], ki
                    )
                    emitter_u.ldmatrix_b(u_rhs_regs, h_shared, ki)
                    emitter_u.mma(u_lhs_regs, u_rhs_regs, u_fragment, ki)
                T.clear(o_fragment)
                for ki in T.serial(DK // 16):
                    emitter_o.ldmatrix_a(
                        o_lhs_regs, q_shared[roff : roff + block_S, :], ki
                    )
                    emitter_o.ldmatrix_b(o_rhs_regs, h_shared, ki)
                    emitter_o.mma(o_lhs_regs, o_rhs_regs, o_fragment, ki)
                    if ki == 0:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            u_fragment[j_s, j_v] *= -g_exp_shared[j_s]
                    if ki == 1:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            u_fragment[j_s, j_v] += v_shared[roff + j_s, j_v]
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    v_shared[roff + j_s, j_v] = u_fragment[j_s, j_v]
                for j_s, j_k in T.Parallel(block_S, block_DV):
                    o_fragment[j_s, j_k] *= scale * g_exp_shared[j_s]

                T.sync_threads()
                for j_s in T.Parallel(block_S):
                    g_rev_exp_shared[j_s] = T.if_then_else(
                        seq_start_idx + i_s * block_S + j_s < seq_end_idx,
                        T.exp2(
                            (g_shared[roff + block_S - 1] - g_shared[roff + j_s])
                            * 1.442695
                        ),
                        0.0,
                    )
                T.clear(v_fragment)
                for ki in T.serial(block_S // 16):
                    emitter_v.ldmatrix_a(
                        v_lhs_regs, a_shared[roff : roff + block_S, :], ki
                    )
                    emitter_v.ldmatrix_b(
                        v_rhs_regs, v_shared[roff : roff + block_S, :], ki
                    )
                    emitter_v.mma(v_lhs_regs, v_rhs_regs, v_fragment, ki)
                T.copy(v_fragment, vd_shared)
                g_last_local[0] = g_exp_shared[block_S - 1]
                if state_v_first:
                    for j_v, j_k in T.Parallel(block_DV, DK):
                        h_fragment[j_v, j_k] *= g_last_local[0]
                else:
                    for j_k, j_v in T.Parallel(DK, block_DV):
                        h_fragment[j_k, j_v] *= g_last_local[0]
                T.sync_threads()
                for ki in T.serial(block_S // 16):
                    emitter_op.ldmatrix_a(op_lhs_regs, p_shared, ki)
                    emitter_op.ldmatrix_b(op_rhs_regs, vd_shared, ki)
                    emitter_op.mma(op_lhs_regs, op_rhs_regs, o_fragment, ki)
                T.copy(o_fragment, o_shared)
                if store_v_new:
                    # Backward needs the corrected values before the state-update decay.
                    if right <= seq_end_idx:
                        T.copy(vd_shared, v_new[batch_idx, left:right, bh, DV_start:DV_end])
                    else:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if left + j_s < seq_end_idx:
                                v_new[batch_idx, left + j_s, bh, DV_start + j_v] = vd_shared[j_s, j_v]

                for j_s, j_v in T.Parallel(block_S, block_DV):
                    v_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]
                T.copy(v_fragment, vn_shared)

                T.sync_threads()
                if state_v_first:
                    for ki in T.serial(block_S // 16):
                        emitter_sv.ldmatrix_a(s_lhs_regs, vn_shared, ki)
                        emitter_sv.ldmatrix_b(
                            s_rhs_regs, k_shared[roff : roff + block_S, :], ki
                        )
                        emitter_sv.mma(s_lhs_regs, s_rhs_regs, h_fragment, ki)
                        if ki == 3:
                            if i_s != num_iters - 1:
                                if store_o:
                                    T.copy(
                                        o_shared,
                                        o[batch_idx, left:right, bh, DV_start:DV_end],
                                    )
                else:
                    for ki in T.serial(block_S // 16):
                        emitter_s.ldmatrix_a(
                            s_lhs_regs, k_shared[roff : roff + block_S, :], ki
                        )
                        emitter_s.ldmatrix_b(s_rhs_regs, vn_shared, ki)
                        emitter_s.mma(s_lhs_regs, s_rhs_regs, h_fragment, ki)
                        if ki == 3:
                            if i_s != num_iters - 1:
                                if store_o:
                                    T.copy(
                                        o_shared,
                                        o[batch_idx, left:right, bh, DV_start:DV_end],
                                    )

                if i_s == num_iters - 1:
                    seq_split_idx = seq_start_idx + (num_iters - 1) * block_S
                    if store_o:
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if seq_split_idx + j_s < seq_end_idx:
                                o[
                                    batch_idx, seq_split_idx + j_s, bh, DV_start + j_v
                                ] = o_shared[j_s, j_v]
                if store_h:
                    if state_v_first:
                        T.copy(
                            h_shared,
                            h[
                                batch_idx,
                                chunk_start_idx + i_s,
                                bh,
                                DV_start:DV_end,
                                0:DK,
                            ],
                        )
                    else:
                        T.copy(
                            h_shared,
                            h[
                                batch_idx,
                                chunk_start_idx + i_s,
                                bh,
                                0:DK,
                                DV_start:DV_end,
                            ],
                        )

                T.sync_threads()

            # Store final S
            if need_store_final_state:
                if state_v_first:
                    T.copy(
                        h_fragment,
                        ht[raw_batch_idx, bh, DV_start:DV_end, 0:DK],
                    )
                else:
                    T.copy(
                        h_fragment,
                        ht[raw_batch_idx, bh, 0:DK, DV_start:DV_end],
                    )

            # Clear the full padding tail, not just the last chunk's remaining rows.
            if store_o:
                if bb == batch_size - 1:
                    for i_p in T.serial(T.ceildiv(num_tokens - seq_end_idx, block_S)):
                        for j_s, j_v in T.Parallel(block_S, block_DV):
                            if seq_end_idx + i_p * block_S + j_s < num_tokens:
                                o[
                                    batch_idx,
                                    seq_end_idx + i_p * block_S + j_s,
                                    bh,
                                    DV_start + j_v,
                                ] = 0
                                if store_v_new:
                                    v_new[batch_idx, seq_end_idx + i_p * block_S + j_s, bh, DV_start + j_v] = 0

    return tilelang_fused_chunk_gdr_fwd_kernel.with_attr(
        "tilelang_pass_configs", {"tl.disable_aiu_lower": False}
    )


def fused_gdr_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    output_o: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    cp_seq_map: torch.LongTensor | None = None,
    raw_cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    state_v_first: bool = False,
    v_new: torch.Tensor | None = None,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64
    output_final_state = output_final_state or False
    output_h = output_h or False
    output_o = output_o if output_o is not None else True

    from ..cp.autocp.launch import ppu_fwd_dv

    if cu_seqlens is None:
        real_batch_size = batch_size
        chunks_per_seq = tilelang.cdiv(num_tokens, chunk_size)
        num_chunks = chunks_per_seq if output_h else 0
        runs = ((chunks_per_seq, real_batch_size),)
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        seqlen_dtype = torch.int32
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks, chunk_counts = prepare_chunk_layout(cu_seqlens, chunk_size)
        runs = ((num_chunks, 1),) if real_batch_size == 1 else tuple((n, 1) for n in chunk_counts)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    if cp_seq_map is None:
        cp_seq_map = torch.empty(
            (real_batch_size,), dtype=seqlen_dtype, device=k.device
        )
        is_cp = False
    else:
        is_cp = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    h = torch.empty(
        (batch_size, num_chunks, H, V, K)
        if state_v_first
        else (batch_size, num_chunks, H, K, V),
        dtype=k.dtype,
        device=k.device,
    )
    if raw_cu_seqlens is None:
        raw_cu_seqlens = torch.empty(
            (real_batch_size + 1,), dtype=seqlen_dtype, device=k.device
        )
        final_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    else:
        final_state = torch.empty(
            (raw_cu_seqlens.shape[0] - 1, H, V, K)
            if state_v_first
            else (raw_cu_seqlens.shape[0] - 1, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    o = torch.empty_like(v)

    block_DV = ppu_fwd_dv(H, real_batch_size, MULTI_PROCESSOR_COUNT, runs)

    tilelang_fused_chunk_gdr_fwd_kernel = tilelang_fused_chunk_gdr_fwd(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        o_dtype=o.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        store_v_new=v_new is not None,
        store_o=output_o,
        is_varlen=is_varlen,
        is_cp=is_cp,
        state_v_first=state_v_first,
        block_DV=block_DV,
        # Enable AIU by default on the native 890P backend; apply per-config gating.
        enable_aiu=should_enable_aiu(tilelang_fused_chunk_gdr_fwd),
    )
    tilelang_fused_chunk_gdr_fwd_kernel(
        q,
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        cp_seq_map,
        raw_cu_seqlens,
        o,
        h,
        final_state,
        v_new if v_new is not None else v,
    )

    if not output_final_state:
        final_state = None
    if not output_h:
        h = None
    if not output_o:
        o = None

    return o, h, final_state
