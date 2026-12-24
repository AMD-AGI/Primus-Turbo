###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entries of the Cell: check the operands against the contract, then launch."""

import torch

from .gemm_kernel import launch

DTYPES = (torch.bfloat16, torch.float16)
OUT_DTYPES = (*DTYPES, torch.float32)  # of gemm_into
MAX_DIM = 16777216  # the upper end of every range in the manifest's shapes


def gemm_nt(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``out[m, n] = a[m, k] @ b[n, k].T`` on torch's current stream. See ``contract`` in the manifest.

    Raises ValueError for operands outside the contract; nothing is written then."""
    _launch_same_dtype(a, b, out, False, True)


def gemm_nn(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``out[m, n] = a[m, k] @ b[k, n]``. Otherwise as ``gemm_nt``."""
    _launch_same_dtype(a, b, out, False, False)


def gemm_tn(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``out[m, n] = a[k, m].T @ b[k, n]``. Otherwise as ``gemm_nt``."""
    _launch_same_dtype(a, b, out, True, False)


def gemm_into(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    trans_a: bool = False,
    trans_b: bool = True,
    beta: float = 0.0,
) -> None:
    """``out = beta * out + op(a) @ op(b)``, ``op`` a transposition where its flag is set (both may
    be), with ``beta`` 0 or 1, and an ``out`` of bfloat16, float16 or float32 whatever the dtype of
    ``a`` and ``b``. Otherwise as ``gemm_nt``."""
    _check(a, b, out, trans_a, trans_b)
    if beta not in (0.0, 1.0):
        raise ValueError(f"beta must be 0 (overwrite) or 1 (accumulate), not {beta}")
    launch(a, b, out, trans_a, trans_b, accumulate=beta == 1.0)


def _launch_same_dtype(a, b, out, trans_a, trans_b):
    _check(a, b, out, trans_a, trans_b)
    if out.dtype != a.dtype:
        raise ValueError(f"out is {out.dtype} but a is {a.dtype}: one dtype for a, b and out")
    launch(a, b, out, trans_a, trans_b)


def _check(a, b, out, trans_a, trans_b):
    for name, t in (("a", a), ("b", b), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
    device, dtype = a.device, a.dtype
    if device.type != "cuda" or b.device != device or out.device != device:
        raise ValueError(f"a, b and out must be on one GPU, not on {device}, {b.device} and {out.device}")
    if dtype not in DTYPES or b.dtype != dtype:  # Triton multiplies operands of one dtype only
        raise ValueError(f"a and b must both be bfloat16 or both float16, not {dtype} and {b.dtype}")
    if out.dtype not in OUT_DTYPES:
        raise ValueError(f"out must be one of {OUT_DTYPES}, not {out.dtype}")
    k, m = a.shape if trans_a else a.shape[::-1]
    n, b_k = b.shape if trans_b else b.shape[::-1]
    out_m, out_n = out.shape
    if b_k != k or out_m != m or out_n != n:
        raise ValueError(
            f"shapes must be op(a) [m, k], op(b) [k, n], out [m, n]; got a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"out {tuple(out.shape)} with trans_a={trans_a}, trans_b={trans_b}"
        )
    if min(m, n, k) < 1 or max(m, n, k) > MAX_DIM:
        raise ValueError(f"m, n and k must be in [1, {MAX_DIM}]; got m={m}, n={n}, k={k}")
    if min(out.stride()) <= 0:
        raise ValueError("out must not be an expanded tensor: every element is written")
