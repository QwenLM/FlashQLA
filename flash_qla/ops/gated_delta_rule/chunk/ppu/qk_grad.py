# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import tilelang
import tilelang.language as T
import torch


@tilelang.jit
def tilelang_grouped_l2norm_bwd(group_size):
    rows = T.dynamic("rows")
    block_rows, width = 16, 128

    @T.prim_func
    def kernel(
        y: T.Tensor((rows, width), "bfloat16"),
        rstd: T.Tensor((rows,), "float32"),
        dy: T.Tensor((rows, group_size, width), "bfloat16"),
        dx: T.Tensor((rows, width), "bfloat16"),
    ):
        with T.Kernel(tilelang.cdiv(rows, block_rows), threads=256) as bt:
            start = bt * block_rows
            acc = T.alloc_fragment((block_rows, width), "float32")
            reduced = T.alloc_fragment((block_rows, width), "bfloat16")
            normalized = T.alloc_fragment((block_rows, width), "bfloat16")
            dot = T.alloc_fragment((block_rows,), "float32")

            # Reduce each 128-element dot product across 16 lanes.
            T.annotate_layout(
                {
                    acc: T.Fragment(
                        (block_rows, width),
                        forward_thread_fn=lambda i, j: i * 16 + j // 8,
                        forward_index_fn=lambda i, j: j % 8,
                    )
                }
            )
            # Load the normalized input and inverse norm independently of the head sum.
            scale = T.alloc_fragment((block_rows, width), "float32")
            for i, k in T.Parallel(block_rows, width):
                normalized[i, k] = T.if_then_else(start + i < rows, y[start + i, k], 0)
            for i, k in T.Parallel(block_rows, width):
                scale[i, k] = T.if_then_else(start + i < rows, rstd[start + i], 0)
            T.clear(acc)
            for g in T.serial(group_size):
                for i, k in T.Parallel(block_rows, width):
                    if start + i < rows:
                        acc[i, k] += dy[start + i, g, k]

            # The separate group reduction rounds to BF16 before normalization.
            for i, k in T.Parallel(block_rows, width):
                reduced[i, k] = acc[i, k]
            for i, k in T.Parallel(block_rows, width):
                acc[i, k] = T.cast(reduced[i, k], "float32") * T.cast(
                    normalized[i, k], "float32"
                )
            T.reduce_sum(acc, dot, dim=1)
            for i, k in T.Parallel(block_rows, width):
                if start + i < rows:
                    dx[start + i, k] = (
                        T.cast(reduced[i, k], "float32")
                        - dot[i] * T.cast(normalized[i, k], "float32")
                    ) * scale[i, k]

    return kernel


def grouped_l2norm_bwd(y: torch.Tensor, rstd: torch.Tensor, dy: torch.Tensor):
    """Reduce BF16 value-head gradients and differentiate Q/K normalization."""
    dx = torch.empty_like(y, memory_format=torch.contiguous_format)
    # Each (batch, token, Q/K head) row owns a contiguous group of value heads.
    group_size = dy.shape[-2] // y.shape[-2]
    tilelang_grouped_l2norm_bwd(group_size)(
        y.flatten(0, 2),
        rstd.flatten(),
        dy.reshape(-1, group_size, dy.shape[-1]),
        dx.flatten(0, 2),
    )
    return dx
