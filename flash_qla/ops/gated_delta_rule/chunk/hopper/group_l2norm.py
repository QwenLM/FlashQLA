# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def _group_l2norm_bwd_kernel(group_size, dtype):
    rows = T.dynamic("rows")
    D = 128
    R = 16

    @T.prim_func
    def kernel(
        grad: T.Tensor((rows, group_size, D), dtype),
        y: T.Tensor((rows, D), dtype),
        rstd: T.Tensor((rows,), "float32"),
        out: T.Tensor((rows, D), dtype),
    ):
        with T.Kernel(T.ceildiv(rows, R), threads=128) as bx:
            acc = T.alloc_fragment((R, D), "float32")
            norm = T.alloc_fragment((R, D), "float32")
            prod = T.alloc_fragment((R, D), "float32")
            dot = T.alloc_fragment((R,), "float32")
            T.clear(acc)
            for g in T.serial(group_size):
                for i, j in T.Parallel(R, D):
                    if bx * R + i < rows:
                        acc[i, j] += T.cast(grad[bx * R + i, g, j], "float32")
            for i, j in T.Parallel(R, D):
                norm[i, j] = T.if_then_else(
                    bx * R + i < rows, T.cast(y[bx * R + i, j], "float32"), 0.0
                )
                # Preserve rounding at the original group reduction boundary.
                acc[i, j] = T.cast(T.cast(acc[i, j], dtype), "float32")
                prod[i, j] = acc[i, j] * norm[i, j]
            T.reduce_sum(prod, dot, dim=1)
            for i, j in T.Parallel(R, D):
                if bx * R + i < rows:
                    out[bx * R + i, j] = (acc[i, j] - dot[i] * norm[i, j]) * rstd[
                        bx * R + i
                    ]

    return kernel


def group_l2norm_bwd(grad: torch.Tensor, y: torch.Tensor, rstd: torch.Tensor):
    """Reduce consecutive value heads and backpropagate through L2Norm in one pass."""
    group_size = grad.shape[2] // y.shape[2]
    out = torch.empty_like(y)
    kernel = _group_l2norm_bwd_kernel(group_size, y.dtype)
    kernel(
        grad.view(-1, group_size, 128),
        y.view(-1, 128),
        rstd.view(-1),
        out.view(-1, 128),
    )
    return out
