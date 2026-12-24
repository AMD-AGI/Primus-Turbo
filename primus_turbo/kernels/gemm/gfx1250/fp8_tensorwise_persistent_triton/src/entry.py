###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entries of the Cell: check the operands against the contract, then launch."""

import torch

from .gemm_kernel import launch

E4M3 = torch.float8_e4m3fn
DTYPES = (E4M3, torch.float8_e5m2)  # of gemm_fp8_into
OUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)  # of gemm_fp8_into
MAX_DIM = 16777216  # the upper end of m and n in the manifest's shapes, and of k for gemm_fp8_into
MAX_K = 262144  # the upper end of k in the manifest's shapes


def gemm_fp8_nt(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[m, n] = a_scale_inv * b_scale_inv * (a[m, k] @ b[n, k].T)`` on torch's current stream.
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
    """``out[m, n] = a_scale_inv * b_scale_inv * (a[m, k] @ b[k, n])``.
    Otherwise as ``gemm_fp8_nt``."""
    _launch_e4m3(a, a_scale_inv, b, b_scale_inv, out, False, False)


def gemm_fp8_tn(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[m, n] = a_scale_inv * b_scale_inv * (a[k, m].T @ b[k, n])``.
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
    beta: float = 0.0,
) -> None:
    """The same product added to ``beta * out`` for any transpositions: ``op`` a transposition where its
    flag is set (both may be), ``beta`` 0 or 1, operands of E4M3 or E5M2, also one of each, and an
    ``out`` of bfloat16, float16 or float32. Otherwise as ``gemm_fp8_nt``."""
    _check(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b)
    if beta not in (0.0, 1.0):
        raise ValueError(f"beta must be 0 (overwrite) or 1 (accumulate), not {beta}")
    launch(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b, accumulate=beta == 1.0)


def _launch_e4m3(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b):
    _check(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b)
    if a.dtype != E4M3 or b.dtype != E4M3:
        raise ValueError(f"a and b must be {E4M3}, not {a.dtype} and {b.dtype}")
    if out.dtype != torch.bfloat16:
        raise ValueError(f"out must be bfloat16, not {out.dtype}")
    if a.shape[0 if trans_a else 1] > MAX_K:
        raise ValueError(f"k must be in [1, {MAX_K}], where the bfloat16 accuracy bound holds")
    launch(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b)


def _check(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b):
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
    for name, t in (("a_scale_inv", a_scale_inv), ("b_scale_inv", b_scale_inv)):
        if not isinstance(t, torch.Tensor) or t.numel() != 1 or t.dtype != torch.float32:
            raise ValueError(f"{name} must be a float32 torch tensor with one element")
        if t.device != device:
            raise ValueError(f"{name} must be on the same GPU as a (it is on {t.device})")
    if min(out.stride()) <= 0:
        raise ValueError("out must not be an expanded tensor: every element is written")
