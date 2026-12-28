# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import contextlib
import functools
from collections.abc import Callable

import torch


def input_guard(
    fn: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """
    A decorator to make sure all input tensors are contiguous and set the device based on input tensors.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        contiguous_args = (
            i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args
        )
        contiguous_kwargs = {
            k: (v if not isinstance(v, torch.Tensor) else v.contiguous())
            for k, v in kwargs.items()
        }

        tensor = None
        for arg in args:
            if isinstance(arg, torch.Tensor):
                tensor = arg
                break
        if tensor is None:
            for value in kwargs.values():
                if isinstance(value, torch.Tensor):
                    tensor = value
                    break

        device = tensor.device.index if tensor is not None and tensor.is_cuda else None
        ctx = (
            torch.cuda.device(device)
            if device is not None
            else contextlib.nullcontext()
        )

        with ctx:
            return fn(*contiguous_args, **contiguous_kwargs)

    return wrapper
