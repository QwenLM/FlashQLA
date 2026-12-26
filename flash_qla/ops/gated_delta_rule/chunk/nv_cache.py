# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import tilelang.language as T


@T.macro
def store_v_new_tile(tile, v_new, batch, head, left, end, col):
    # The next packed sequence may start inside this tile.
    for i, j in T.Parallel(tile.shape[0], tile.shape[1]):
        if left + i < end:
            v_new[batch, left + i, head, col + j] = tile[i, j]


@T.macro
def zero_v_new_padding(v_new, batch, head, end, col, width):
    # SM100 codegen cannot broadcast FP16 zeros to a 256-bit vector.
    for i, j in T.Parallel(v_new.shape[1] - end, width // 8):
        for lane in T.vectorized(8):
            v_new[batch, end + i, head, col + j * 8 + lane] = 0


@T.macro
def load_v_new_tile(tile, v_new, batch, head, left, end):
    # Keep masked loads at 128 bits for the same FP16 zero-fill constraint.
    for i, j in T.Parallel(tile.shape[0], tile.shape[1], coalesced_width=T.int32(8)):
        if left + i < end:
            tile[i, j] = v_new[batch, left + i, head, j]
        else:
            tile[i, j] = 0
