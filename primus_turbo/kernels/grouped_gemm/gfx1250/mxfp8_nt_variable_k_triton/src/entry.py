###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of grouped_gemm/gfx1250/mxfp8_nt_variable_k_triton, ``run``: check the call against the contract, then
launch main's kernel. See ``contract`` in the manifest."""

import functools

import torch

from .kernel import grouped_gemm_mxfp8_variable_k_triton_kernel
from .supports import fits

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_E8M0 = (torch.float8_e8m0fnu, torch.uint8)
_OUT = (torch.bfloat16, torch.float16, torch.float32)
_NAMES = ("a", "a_scale", "b", "b_scale", "group_offs", "out")
_BETA = {"overwrite": 0.0, "add": 1.0}
K_STEP = 128  # k and every group are multiples of it (the contract's)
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
    out: torch.Tensor,
    *,
    write: str = "overwrite",
) -> None:
    """The harness's call: ``out[i] = (a * a_scale)[:, cols of i] @ (b * b_scale)[:, cols of i].T``; ``write="add"``:
    ``out = round(out + product)``.

    Raises ValueError for a call outside the contract; nothing is written then."""
    beta = _BETA.get(write) if isinstance(write, str) else None
    if beta is None:
        raise ValueError(f"write is overwrite or add, not {write!r}")
    _check(a, a_scale, b, b_scale, group_offs, out)
    g, m, n = out.shape
    grouped_gemm_mxfp8_variable_k_triton_kernel(
        a,
        a_scale,
        b,
        b_scale,
        group_offs,
        m,
        n,
        g,
        out_dtype=out.dtype,
        beta=beta,
        out=out,
    )


def _check(a, a_scale, b, b_scale, group_offs, out):
    tensors = (a, a_scale, b, b_scale, group_offs, out)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise ValueError("the operands, the offsets and out are torch tensors")
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"a is [m, k] and b [n, k], got {tuple(a.shape)} and {tuple(b.shape)}")
    (m, k), n = a.shape, b.shape[0]
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"a and b are float8_e4m3fn or float8_e5m2, got {a.dtype} and {b.dtype}")
    if min(m, n) < 1 or k % K_STEP:
        raise ValueError(f"m and n are at least 1 and k is a multiple of {K_STEP}, got {(m, n, k)}")
    if a_scale.dtype not in _E8M0 or b_scale.dtype not in _E8M0:
        raise ValueError(
            f"the scales are E8M0 (float8_e8m0fnu or uint8), got {a_scale.dtype} and {b_scale.dtype}"
        )
    if tuple(a_scale.shape) != (m, k // 32) or tuple(b_scale.shape) != (n, k // 32):
        raise ValueError(
            f"the scales are [{m}, {k // 32}] and [{n}, {k // 32}], got {tuple(a_scale.shape)} and "
            f"{tuple(b_scale.shape)}"
        )
    if group_offs.dtype != torch.int64 or group_offs.dim() != 1 or group_offs.shape[0] < 2:
        raise ValueError(f"group_offs is int64 [g + 1], got {group_offs.dtype} {tuple(group_offs.shape)}")
    g = group_offs.shape[0] - 1
    if out.dtype not in _OUT or tuple(out.shape) != (g, m, n):
        raise ValueError(f"out is bf16, fp16 or fp32 [{g}, {m}, {n}], got {out.dtype} {tuple(out.shape)}")
    if not fits(m, n, k):
        raise ValueError(f"m * k, n * k and m * n are below 2^31, got m = {m}, n = {n} and k = {k}")
    if not all(t.is_cuda for t in tensors):
        raise ValueError("every tensor is on the GPU")
    device = torch.cuda.current_device()
    for name, t in zip(_NAMES, tensors):
        if t.get_device() != device or not t.is_contiguous():
            raise ValueError(
                f"every tensor is contiguous and on the current device cuda:{device}, not {name}"
            )
    if (a.data_ptr() | b.data_ptr()) % ALIGNMENT:
        raise ValueError(f"a and b start at a multiple of {ALIGNMENT} bytes")
    if _arch(device) != ARCH:
        raise RuntimeError("grouped_gemm/gfx1250/mxfp8_nt_variable_k_triton runs on gfx1250 only")
