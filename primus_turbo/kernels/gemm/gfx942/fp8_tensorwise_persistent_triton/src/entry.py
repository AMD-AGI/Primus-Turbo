###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of the Cell, ``run``: check the call against the contract, then launch."""

import torch

from .gemm_kernel import launch

DTYPES = (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)  # the matrix instructions of gfx942 read fnuz
OUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
MAX_DIM = 16777216  # the upper end of every range in the manifest's shapes
TRANSPOSED = {"NT": (False, True), "NN": (False, False), "TN": (True, False), "TT": (True, True)}  # a, b
WRITES = ("overwrite", "add")


def run(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
    *,
    layout: str,
    write: str = "overwrite",
) -> None:
    """``out[m, n] = a_scale_inv * b_scale_inv * (op(a) @ op(b))`` on torch's current stream, ``op`` a transposition
    where ``layout`` has a T, or with ``write="add"`` that product added to ``out``. See ``contract`` in the manifest.

    Raises ValueError for a call outside the contract; nothing is written then."""
    flags = TRANSPOSED.get(layout)
    if flags is None or write not in WRITES:
        raise ValueError(
            f"layout must be one of {list(TRANSPOSED)} and write one of {list(WRITES)}, not {layout!r} and {write!r}"
        )
    _check(a, a_scale_inv, b, b_scale_inv, out, *flags)
    launch(a, a_scale_inv, b, b_scale_inv, out, *flags, accumulate=write == "add")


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
