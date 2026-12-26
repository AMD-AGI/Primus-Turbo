###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of the Cell, ``run``: check the call against the contract, then launch."""

import torch

from .gemm_kernel import arch, launch

DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
FNUZ_DTYPES = (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)  # the matrix instructions of gfx942 read fnuz
OUT_DTYPES = (torch.bfloat16, torch.float16)
MAX_DIM = 16777216  # of m, n and k; the manifest claims up to 16384, the range the tests cover
BLOCK = 128  # the scale block along k, and along n of a weight
TRANSPOSED = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}  # whether a, b are


def run(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
    *,
    layout: str,
    trans_c: bool = False,
) -> None:
    """``out[m, n]`` is the sum over blocks of 128 along k of ``op(a) @ op(b)``, each block times its scales, on torch's
    current stream, ``op`` a transposition where ``layout`` has a T; with ``trans_c``, ``out`` is ``[n, m]`` and holds the
    product transposed. See ``contract`` in the manifest.

    Raises ValueError for a call outside the contract; nothing is written then."""
    flags = TRANSPOSED.get(layout)
    if flags is None or trans_c not in (False, True):
        raise ValueError(
            f"layout must be one of {list(TRANSPOSED)} and trans_c a bool, not {layout!r} and {trans_c!r}"
        )
    if trans_c:
        if not isinstance(out, torch.Tensor) or out.ndim != 2:
            raise ValueError("out must be a 2-D torch tensor")
        out = out.T
    _check(a, a_scale_inv, b, b_scale_inv, out, *flags)
    launch(a, a_scale_inv, b, b_scale_inv, out, *flags)


def _check(a, a_scale_inv, b, b_scale_inv, out, trans_a, trans_b):
    if trans_a and trans_b:
        raise ValueError("a and b must not both be transposed")
    for name, t in (("a", a), ("b", b), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
    device = a.device
    if device.type != "cuda" or b.device != device or out.device != device:
        raise ValueError(f"a, b and out must be on one GPU, not on {device}, {b.device} and {out.device}")
    fp8 = FNUZ_DTYPES if arch(device.index) == "gfx942" else DTYPES
    if a.dtype not in fp8 or b.dtype not in fp8:
        raise ValueError(f"a and b must be FP8 ({fp8}) on {arch(device.index)}, not {a.dtype} and {b.dtype}")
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
