###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of grouped_gemm/gfx1250/mxfp8_nt_grouped_m_triton, ``run``: check the call against the contract, then
launch main's kernel. See ``contract`` in the manifest."""

import functools

import torch

from .kernel import grouped_gemm_mxfp8_triton_kernel
from .supports import fits

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_E8M0 = (torch.float8_e8m0fnu, torch.uint8)
_OUT = (torch.bfloat16, torch.float16)
_NAMES = ("a", "a_scale", "b", "b_scale", "group_offs", "group_offs_out", "out")
K_STEP = 128  # k is a multiple of it (the contract's)
ALIGNMENT = 16  # bytes: the kernel declares the rows of a and b to start at a multiple of it
ARCH = (12, 5)  # gfx1250


@functools.lru_cache(maxsize=None)
def _arch(device_index: int) -> tuple:
    return tuple(torch.cuda.get_device_capability(device_index))


def run(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    group_offs_out: torch.Tensor,
    out: torch.Tensor,
    *,
    cap_cu: int = 0,
) -> None:
    """The harness's call: ``out[rows of i] = (a * a_scale)[rows of i] @ (b[i] * b_scale[i]).T``, the rows of group
    ``i`` read from ``group_offs[i]`` in ``a`` and written from ``group_offs_out[i]`` in ``out``.

    Raises ValueError for a call outside the contract; nothing is written then."""
    if isinstance(cap_cu, bool) or not isinstance(cap_cu, int) or cap_cu < 0:
        raise ValueError(f"cap_cu is a CU count, 0 for no limit, not {cap_cu!r}")
    _check(a, a_scale, b, b_scale, group_offs, group_offs_out, out)
    if out.shape[0] == 0:
        return
    g, n, k = b.shape
    grouped_gemm_mxfp8_triton_kernel(
        a,
        a_scale,
        b,
        b_scale,
        group_offs,
        n,
        k,
        group_offs_out=group_offs_out,
        out_dtype=out.dtype,
        num_cu=cap_cu or None,
        out=out,
    )


def _check(a, a_scale, b, b_scale, group_offs, group_offs_out, out):
    # Written out, without loops or generators: it runs on every call, and the small shapes take tens of us.
    tensors = (a, a_scale, b, b_scale, group_offs, group_offs_out, out)
    try:
        devices = (
            a.get_device(),
            a_scale.get_device(),
            b.get_device(),
            b_scale.get_device(),
            group_offs.get_device(),
            group_offs_out.get_device(),
            out.get_device(),
        )
        a_shape, b_shape, out_shape = a.shape, b.shape, out.shape
    except AttributeError as e:
        raise ValueError("the operands, the offsets and out are torch tensors") from e
    if len(a_shape) != 2 or len(b_shape) != 3 or len(out_shape) != 2 or a_shape[1] != b_shape[2]:
        raise ValueError(
            f"a is [m_pad, k], b [g, n, k] and out [m, n]; got {tuple(a_shape)}, {tuple(b_shape)}, {tuple(out_shape)}"
        )
    (g, n, k), rows = b_shape, a_shape[0]
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"a and b are float8_e4m3fn or float8_e5m2, got {a.dtype} and {b.dtype}")
    if g < 1 or n < 1 or k < K_STEP or k % K_STEP:
        raise ValueError(f"g and n are at least 1 and k is a positive multiple of {K_STEP}, got {(g, n, k)}")
    if a_scale.dtype not in _E8M0 or b_scale.dtype not in _E8M0:
        raise ValueError(
            f"the scales are E8M0 (float8_e8m0fnu or uint8), got {a_scale.dtype} and {b_scale.dtype}"
        )
    if a_scale.shape != (rows, k // 32) or b_scale.shape != (g, n, k // 32):
        raise ValueError(
            f"the scales are [{rows}, {k // 32}] and [{g}, {n}, {k // 32}], got {tuple(a_scale.shape)} and "
            f"{tuple(b_scale.shape)}"
        )
    if group_offs.dtype != torch.int64 or group_offs.shape != (g + 1,):
        raise ValueError(f"group_offs is int64 [{g + 1}], got {group_offs.dtype} {tuple(group_offs.shape)}")
    if group_offs_out.dtype != torch.int64 or group_offs_out.shape != (g + 1,):
        raise ValueError(
            f"group_offs_out is int64 [{g + 1}], got {group_offs_out.dtype} {tuple(group_offs_out.shape)}"
        )
    if out.dtype not in _OUT or out_shape[1] != n:
        raise ValueError(f"out is bfloat16 or float16 [m, {n}], got {out.dtype} {tuple(out_shape)}")
    if not fits(n, k):
        raise ValueError(f"n * k is below 2^31, got n = {n} and k = {k}")
    device = devices[0]
    if device < 0 or devices.count(device) != len(devices):
        raise ValueError("every tensor is on one GPU")
    dense = (
        a.is_contiguous()
        and a_scale.is_contiguous()
        and b.is_contiguous()
        and b_scale.is_contiguous()
        and group_offs.is_contiguous()
        and group_offs_out.is_contiguous()
        and out.is_contiguous()
    )
    if not dense or device != torch.cuda.current_device():
        here = device == torch.cuda.current_device()
        name = next(what for what, t in zip(_NAMES, tensors) if not (here and t.is_contiguous()))
        raise ValueError(f"every tensor is contiguous and on the current device, not {name}")
    if (a.data_ptr() | b.data_ptr()) % ALIGNMENT:
        raise ValueError(f"a and b start at a multiple of {ALIGNMENT} bytes")
    if _arch(device) != ARCH:
        raise RuntimeError("grouped_gemm/gfx1250/mxfp8_nt_grouped_m_triton runs on gfx1250 only")
