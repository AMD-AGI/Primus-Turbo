###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of gemm/gfx950/mxfp8_nt_8wave_flydsl, ``run``: check the call against the contract, then launch the
scale preshuffle and the GEMM of ``kernel.py`` into the caller's ``out``. See ``contract`` in the manifest."""

import functools

import torch

from .kernel import gemm_mxfp8_flydsl_kernel

DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
OUT_DTYPES = (torch.bfloat16, torch.float16)
MAX_MN = 65536  # the upper end of m and n in the manifest's shapes
K_MIN, MAX_K, K_MULTIPLE = 256, 65536, 128  # K blocks of 128, and the software pipeline needs two
WRITES = {"overwrite": 0.0, "add": 1.0}  # write -> beta of the kernel


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def run(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    *,
    write: str = "overwrite",
) -> None:
    """``out[m, n] = (a * a_scale) @ (b * b_scale).T`` on torch's current stream, or with ``write="add"`` that
    product added to ``out``.

    Raises ValueError for a call outside the contract, RuntimeError on a GPU that is not gfx950; nothing is written
    then."""
    beta = WRITES.get(write)
    if beta is None:
        raise ValueError(f"write must be one of {list(WRITES)}, not {write!r}")
    if not _taken(a, a_scale, b, b_scale, out):
        _check(a, a_scale, b, b_scale, out)
        raise ValueError("a call outside the contract")  # not reached: _check names what is wrong
    a_scale, b_scale = a_scale.view(torch.uint8), b_scale.view(torch.uint8)
    gemm_mxfp8_flydsl_kernel(a, a_scale, b, b_scale, out_dtype=out.dtype, beta=beta, out=out)


def _taken(a, sa, b, sb, out):
    """Whether the call is one the Cell runs: ``_check``'s conditions, with as few tensor queries as each takes (the
    host time of every call). False for a call that ``_check`` refuses; RuntimeError on a GPU that is not gfx950."""
    tensor, e8m0 = torch.Tensor, torch.float8_e8m0fnu
    if not (
        isinstance(a, tensor)
        and isinstance(b, tensor)
        and isinstance(out, tensor)
        and isinstance(sa, tensor)
        and isinstance(sb, tensor)
        and a.ndim == 2
        and b.ndim == 2
        and out.ndim == 2
        and sa.ndim == 2
        and sb.ndim == 2
        and a.dtype in DTYPES
        and b.dtype in DTYPES
        and out.dtype in OUT_DTYPES
        and sa.dtype == e8m0
        and sb.dtype == e8m0
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
        and sa.is_contiguous()
        and sb.is_contiguous()
    ):
        return False
    gpu = a.get_device()
    if (
        gpu < 0
        or b.get_device() != gpu
        or out.get_device() != gpu
        or sa.get_device() != gpu
        or sb.get_device() != gpu
    ):
        return False
    (m, k), (n, b_k) = a.shape, b.shape
    if not (
        b_k == k
        and out.shape == (m, n)
        and 1 <= m <= MAX_MN
        and 1 <= n <= MAX_MN
        and K_MIN <= k <= MAX_K
        and not k % K_MULTIPLE
        and sa.shape == (m, k // 32)
        and sb.shape == (n, k // 32)
        and not (sa.data_ptr() | sb.data_ptr()) % 4
    ):
        return False
    if not _is_gfx950(gpu):
        raise RuntimeError("gemm/gfx950/mxfp8_nt_8wave_flydsl runs on gfx950 only")
    return True


def _check(a, a_scale, b, b_scale, out):
    """Raise ValueError naming what puts a call outside the contract."""
    tensors = (("a", a), ("a_scale", a_scale), ("b", b), ("b_scale", b_scale), ("out", out))
    for name, t in tensors:
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    device = a.device
    if device.type != "cuda" or any(t.device != device for _, t in tensors):
        raise ValueError(f"every tensor must be on the GPU of a, {device}")
    if a.dtype not in DTYPES or b.dtype not in DTYPES:
        raise ValueError(f"a and b must be FP8 ({DTYPES}), not {a.dtype} and {b.dtype}")
    if a_scale.dtype != torch.float8_e8m0fnu or b_scale.dtype != torch.float8_e8m0fnu:
        raise ValueError(f"the scales must be float8_e8m0fnu, not {a_scale.dtype} and {b_scale.dtype}")
    if out.dtype not in OUT_DTYPES:
        raise ValueError(f"out must be one of {OUT_DTYPES}, not {out.dtype}")
    (m, k), (n, b_k) = a.shape, b.shape
    if b_k != k or tuple(out.shape) != (m, n):
        raise ValueError(
            f"shapes must be a [m, k], b [n, k], out [m, n]; got a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"out {tuple(out.shape)}"
        )
    if not (1 <= m <= MAX_MN and 1 <= n <= MAX_MN and K_MIN <= k <= MAX_K) or k % K_MULTIPLE:
        raise ValueError(
            f"m and n must be in [1, {MAX_MN}] and k a multiple of {K_MULTIPLE} in [{K_MIN}, {MAX_K}]; "
            f"got m={m}, n={n}, k={k}"
        )
    if tuple(a_scale.shape) != (m, k // 32) or tuple(b_scale.shape) != (n, k // 32):
        raise ValueError(
            f"the scales must be [m, k / 32] and [n, k / 32]; got {tuple(a_scale.shape)} and {tuple(b_scale.shape)}"
        )
    if (a_scale.data_ptr() | b_scale.data_ptr()) % 4:
        raise ValueError(
            "the scales must start at a multiple of 4 bytes: the kernel reads them as 32-bit words"
        )
    if not _is_gfx950(device.index):
        raise RuntimeError("gemm/gfx950/mxfp8_nt_8wave_flydsl runs on gfx950 only")
