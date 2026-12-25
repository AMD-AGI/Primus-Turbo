###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of the Cell, ``run``: check the call against the contract, then launch."""

import torch

from .gemm_kernel import launch

DTYPES = (torch.bfloat16, torch.float16)
OUT_DTYPES = (*DTYPES, torch.float32)
MAX_DIM = 16777216  # the upper end of every range in the manifest's shapes
TRANSPOSED = {"NT": (False, True), "NN": (False, False), "TN": (True, False), "TT": (True, True)}  # a, b
WRITES = ("overwrite", "add")


def run(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, *, layout: str, write: str = "overwrite"
) -> None:
    """``out[m, n] = op(a) @ op(b)`` on torch's current stream, ``op`` a transposition where ``layout`` has a T, or with
    ``write="add"`` ``out = round(out + op(a) @ op(b))``. ``out`` is bfloat16, float16 or float32 whatever the dtype of
    ``a`` and ``b``. See ``contract`` in the manifest.

    Raises ValueError for a call outside the contract; nothing is written then."""
    flags = TRANSPOSED.get(layout)
    if flags is None or write not in WRITES:
        raise ValueError(
            f"layout must be one of {list(TRANSPOSED)} and write one of {list(WRITES)}, not {layout!r} and {write!r}"
        )
    _check(a, b, out, *flags)
    launch(a, b, out, *flags, accumulate=write == "add")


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
