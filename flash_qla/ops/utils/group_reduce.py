# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import compute_version, is_ppu

_IS_M890P = is_ppu() and compute_version() == "8.9"


@tilelang.jit(
    # out_idx=[-1],
)
def tilelang_group_reduce_vector(
    H,
    Hg,
    DK,
    accum_dtype,
    qkva_dtype,
    block_size: int = 8 if is_ppu() else 16,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")

    group_size = H // Hg

    buffer_shape = (batch_size, num_tokens, H, DK)
    dqk_shape = (batch_size, num_tokens, Hg, DK)

    @T.prim_func
    def tilelang_group_reduce_vector_kernel(
        buffer: T.Tensor(buffer_shape, dtype=qkva_dtype),
        result: T.Tensor(dqk_shape, dtype=qkva_dtype),
    ):
        with T.Kernel(
            tilelang.cdiv(num_tokens, block_size), Hg, batch_size, threads=128
        ) as (bt, bhg, bb):
            result_fragment = T.alloc_fragment((block_size, DK), dtype=accum_dtype)

            T.clear(result_fragment)
            for i in T.serial(group_size):
                # Predicated direct accumulation avoids OOB zero-fill broadcasts
                # (which trigger a TileLang sm100 pack_float16x4(__half) bug on
                # fp16 256-bit T.copy) while preserving vectorized global loads/stores
                # and avoiding any shared-memory staging.
                for j, k in T.Parallel(block_size, DK):
                    if bt * block_size + j < num_tokens:
                        result_fragment[j, k] += buffer[
                            bb,
                            bt * block_size + j,
                            bhg * group_size + i,
                            k,
                        ]
            for j, k in T.Parallel(block_size, DK):
                if bt * block_size + j < num_tokens:
                    result[bb, bt * block_size + j, bhg, k] = result_fragment[j, k]

    return tilelang_group_reduce_vector_kernel


def group_reduce_vector(
    buffer: torch.Tensor,
    Hg: int,
):
    batch_size, num_tokens, H, K = buffer.shape

    result = torch.empty(
        (batch_size, num_tokens, Hg, K), dtype=buffer.dtype, device=buffer.device
    )

    output = result
    if (
        _IS_M890P
        and buffer.dtype == torch.bfloat16
        and Hg == 16
        and H in (32, 48)
        and K == 128
        and buffer.is_contiguous()
    ):
        # Tile adjacent head groups while preserving the order of FP32 additions.
        buffer = buffer.view(batch_size, num_tokens * Hg, H // Hg, K)
        output = result.view(batch_size, num_tokens * Hg, 1, K)
        H, Hg = H // Hg, 1

    tilelang_group_reduce_vector_kernel = tilelang_group_reduce_vector(
        H,
        Hg,
        K,
        qkva_dtype=buffer.dtype,
        accum_dtype="float32",
    )
    tilelang_group_reduce_vector_kernel(buffer, output)

    return result
