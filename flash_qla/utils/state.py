# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch


def _memory_range(x: torch.Tensor) -> tuple[int, int]:
    start = x.data_ptr()
    return start, start + x.numel() * x.element_size()


def check_final_state_out(
    final_state_out: torch.Tensor,
    initial_state: torch.Tensor | None,
    shared_initial_state: bool,
) -> None:
    """Reject a ``final_state_out`` the forward can't write while it reads
    ``initial_state``.

    ``final_state_out`` may be ``initial_state`` itself: each CTA reads its slice of
    its sequence's initial state before it writes the same slice of the final state.
    Any other overlap would let one sequence overwrite the initial state of another,
    and so would any overlap with an initial state shared by every sequence."""
    if not final_state_out.is_contiguous():
        raise ValueError("final_state_out must be contiguous")
    if initial_state is None or not initial_state.is_contiguous():
        return  # a non-contiguous initial state is copied before the kernel reads it
    out_range, in_range = _memory_range(final_state_out), _memory_range(initial_state)
    if out_range[0] >= in_range[1] or in_range[0] >= out_range[1]:
        return
    if shared_initial_state:
        raise ValueError("final_state_out can't overlap a shared initial state")
    if out_range != in_range:
        raise ValueError(
            "final_state_out can be initial_state itself, but can't partially overlap it"
        )


def final_state_buffer(
    final_state_out: torch.Tensor | None,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Where the forward kernel writes the final state: ``final_state_out`` if
    given, else a new tensor."""
    if final_state_out is None:
        return torch.empty(shape, dtype=torch.float32, device=device)
    if (
        final_state_out.dtype != torch.float32
        or tuple(final_state_out.shape) != tuple(shape)
        or final_state_out.device != device
        or not final_state_out.is_contiguous()
    ):
        raise ValueError(
            f"final_state_out must be a contiguous float32 tensor of shape {tuple(shape)} "
            f"on {device}, not {final_state_out.dtype} {tuple(final_state_out.shape)} "
            f"on {final_state_out.device}"
        )
    return final_state_out
