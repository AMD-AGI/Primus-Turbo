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
    _check(a, a_scale, b, b_scale, out)
    a_scale, b_scale = a_scale.view(torch.uint8), b_scale.view(torch.uint8)
    gemm_mxfp8_flydsl_kernel(a, a_scale, b, b_scale, out_dtype=out.dtype, beta=beta, out=out)


def _check(a, a_scale, b, b_scale, out):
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
