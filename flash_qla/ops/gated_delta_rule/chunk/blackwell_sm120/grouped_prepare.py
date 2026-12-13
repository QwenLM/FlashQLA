"""Optional SM120 prefill preparation for four value heads per key head."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch

from flash_qla.utils import prepare_chunk_indices


def _check(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"SM120 grouped preparation failed: {status}")
    return values


@lru_cache(maxsize=None)
def _load_kernel(device_index):
    # CUDA modules belong to the current device's context. Retain the module
    # alongside the function for as long as captured graphs can reference it.
    from cuda.bindings import driver, nvrtc

    source = Path(__file__).with_suffix(".cu").read_bytes()
    program, = _check(nvrtc.nvrtcCreateProgram(source, b"grouped_prepare.cu", 0, [], []))
    try:
        status, = nvrtc.nvrtcCompileProgram(program, 1, [b"--gpu-architecture=sm_120"])
        if int(status):
            size, = _check(nvrtc.nvrtcGetProgramLogSize(program))
            log = bytes(size)
            _check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace"))
        size, = _check(nvrtc.nvrtcGetCUBINSize(program))
        cubin = bytes(size)
        _check(nvrtc.nvrtcGetCUBIN(program, cubin))
    finally:
        _check(nvrtc.nvrtcDestroyProgram(program))
    module, = _check(driver.cuModuleLoadData(cubin))
    kernel, = _check(driver.cuModuleGetFunction(module, b"grouped_prepare"))
    return module, kernel


def try_grouped_prepare(k, beta, g, offsets):
    """Return (gate prefixes, inverse blocks), or None for the usual two kernels."""
    if offsets is None or not k.is_cuda or k.ndim != 4 or k.dtype != torch.bfloat16:
        return None
    batch, tokens, key_heads, width = k.shape
    if (batch != 1 or not tokens or not key_heads or width != 128
            or g.shape != (1, tokens, 4 * key_heads) or beta.shape != g.shape
            or beta.dtype != torch.float32 or g.dtype != torch.float32
            or offsets.dtype != torch.int32 or offsets.ndim != 1
            or any(t.device != k.device or not t.is_contiguous() for t in (k, beta, g, offsets))
            or any(t.data_ptr() % 16 for t in (k, beta, g))
            or torch.cuda.get_device_capability(k.device) != (12, 0)):
        return None
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401
    except ImportError:
        return None

    with torch.cuda.device(k.device):
        # Reuse the same packed chunk mapping as the ordinary KKT solve.
        chunks = prepare_chunk_indices(offsets, 32)
        if not chunks.numel() or chunks.dtype != torch.int32 or not chunks.is_contiguous():
            return None
        _, kernel = _load_kernel(k.device.index)
        sums = torch.empty_like(g)
        inverse = k.new_empty((*g.shape, 32))
        tensors = (k, beta, g, inverse, sums, offsets, chunks)
        args = (tuple(t.data_ptr() for t in tensors) + (key_heads,),
                (ctypes.c_void_p,) * len(tensors) + (ctypes.c_int,))
        _check(driver.cuLaunchKernel(
            kernel, chunks.shape[0] * key_heads, 1, 1, 256, 1, 1, 0,
            torch.cuda.current_stream().cuda_stream, args, 0,
        ))
    return sums, inverse
