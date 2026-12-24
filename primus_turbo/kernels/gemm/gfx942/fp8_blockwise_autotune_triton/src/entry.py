###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entries of the Cell: check the operands against the contract, then launch."""

import torch

from .gemm_kernel import launch

E4M3 = torch.float8_e4m3fnuz  # the matrix instructions of gfx942 read fnuz, not OCP
DTYPES = (E4M3, torch.float8_e5m2fnuz)  # of gemm_fp8_into
OUT_DTYPES = (torch.bfloat16, torch.float16)  # of gemm_fp8_into
MAX_DIM = 16777216  # the upper end of m, n and k for gemm_fp8_into
MAX_CLAIMED = 16384  # the same for the manifest's shapes
BLOCK = 128  # the scale block along k, and along n of a weight


def gemm_fp8_nt(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[m, n]`` is the sum over blocks of 128 along k of ``a[m, k] @ b[n, k].T``, each block times its scales on torch's current stream.
    See ``contract`` in the manifest.

    Raises ValueError for operands outside the contract; nothing is written then."""
    _launch_e4m3(a, a_scale_inv, b, b_scale_inv, out, False, True)


def gemm_fp8_nn(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[m, n]`` is the sum over blocks of 128 along k of ``a[m, k] @ b[k, n]``, each block times its scales.
    Otherwise as ``gemm_fp8_nt``."""
    _launch_e4m3(a, a_scale_inv, b, b_scale_inv, out, False, False)


def gemm_fp8_tn(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[m, n]`` is the sum over blocks of 128 along k of ``a[k, m].T @ b[k, n]``, each block times its scales.
    Otherwise as ``gemm_fp8_nt``."""
    _launch_e4m3(a, a_scale_inv, b, b_scale_inv, out, True, False)


def gemm_fp8_into(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = True,
) -> None:
    """The same product written to ``out`` for any transpositions: NT, NN and TN only, operands of E4M3 or
    E5M2, also one of each, and an ``out`` of bfloat16 or float16. Otherwise as ``gemm_fp8_nt``."""
    _check(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b)
    launch(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b)


def _launch_e4m3(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b):
    _check(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b)
    if a.dtype != E4M3 or b.dtype != E4M3:
        raise ValueError(f"a and b must be {E4M3}, not {a.dtype} and {b.dtype}")
    if out.dtype != torch.bfloat16:
        raise ValueError(f"out must be bfloat16, not {out.dtype}")
    if max(*out.shape, *a.shape) > MAX_CLAIMED:
        raise ValueError(f"m, n and k must be in [1, {MAX_CLAIMED}]")
    launch(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b)


def _check(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b):
    if trans_a and trans_b:
        raise ValueError("a and b must not both be transposed")
    for name, t in (("a", a), ("b", b), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
    device = a.device
    if device.type != "cuda" or b.device != device or out.device != device:
        raise ValueError(f"a, b and out must be on one GPU, not on {device}, {b.device} and {out.device}")
    if a.dtype not in DTYPES or b.dtype not in DTYPES:
        raise ValueError(f"a and b must be FP8 ({DTYPES}), not {a.dtype} and {b.dtype}")
    if out.dtype not in OUT_DTYPES:
        raise ValueError(f"out must be one of {OUT_DTYPES}, not {out.dtype}")
    k, m = a.shape if trans_a else a.shape[::-1]
    n, b_k = b.shape if trans_b else b.shape[::-1]
    if b_k != k or tuple(out.shape) != (m, n):
        raise ValueError(
            f"shapes must be op(a) [m, k], op(b) [k, n], out [m, n]; got a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"out {tuple(out.shape)} with trans_a={trans_a}, trans_b={trans_b}"
        )
    if min(m, n, k) < 1 or max(m, n, k) > MAX_DIM:
        raise ValueError(f"m, n and k must be in [1, {MAX_DIM}]; got m={m}, n={n}, k={k}")
    kb, nb = (k + BLOCK - 1) // BLOCK, (n + BLOCK - 1) // BLOCK
    want_a = (kb, m) if trans_a else (m, kb)
    want_b = (kb, n) if trans_a else (nb, kb) if trans_b else (kb, nb)
    for name, t, want in (("a_scale_inv", a_scale_inv, want_a), ("b_scale_inv", b_scale_inv, want_b)):
        if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.device != device:
            raise ValueError(f"{name} must be a float32 torch tensor on {device}")
        if tuple(t.shape) != want:
            raise ValueError(f"{name} must be of shape {want}, not {tuple(t.shape)}")
    for name, t in (("a", a), ("b", b)):  # the kernel steps through an operand stored with K last by 1
        if t.shape[1] > 1 and t.stride(1) != 1:
            raise ValueError(f"the rows of {name} must be contiguous (its strides are {tuple(t.stride())})")
    if min(out.stride()) <= 0:
        raise ValueError("out must not be an expanded tensor: every element is written")
