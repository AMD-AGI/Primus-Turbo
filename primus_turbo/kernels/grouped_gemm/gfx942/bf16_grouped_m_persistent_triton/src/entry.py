###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of the Cell, ``run``: check the call against the contract, then launch."""

import torch

from .grouped_gemm_kernel import launch
from .supports import MAX_ELEMENTS, MAX_FIELD, NN_N_MULTIPLE

DTYPES = (torch.bfloat16, torch.float16)


def _readable(t):
    """``t`` itself when the kernel can read it as it is (contiguous, starting at a multiple of 16 bytes), else a
    contiguous copy: the kernel declares its loads aligned, and an expanded operand (a zero stride) made the original
    crash the GPU process."""
    if t.is_contiguous() and t.data_ptr() % 16 == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _check(a, b, group_offs, out, layout, cap_cu):
    if layout not in ("NT", "NN"):
        raise ValueError(f"layout {layout!r} is not NT or NN")
    for name, t, rank in (("a", a, 2), ("b", b, 3), ("group_offs", group_offs, 1), ("out", out, 2)):
        if not isinstance(t, torch.Tensor) or t.ndim != rank:
            raise ValueError(f"{name} is a {rank}-D torch tensor")
    device = torch.device("cuda", torch.cuda.current_device())
    if any(t.device != device for t in (a, b, group_offs, out)):
        raise ValueError(f"a, b, group_offs and out are on the current GPU {device}")
    if a.dtype not in DTYPES or b.dtype != a.dtype or out.dtype != a.dtype:
        raise ValueError(
            f"a, b and out are all bfloat16 or all float16, not {a.dtype}, {b.dtype}, {out.dtype}"
        )
    g, n, k = (b.shape[0], b.shape[1], b.shape[2]) if layout == "NT" else (b.shape[0], b.shape[2], b.shape[1])
    m = a.shape[0]
    if a.shape[1] != k or tuple(out.shape) != (m, n):
        raise ValueError(
            f"a [m, {k}] and out [m, {n}] for b {tuple(b.shape)} ({layout}), not {tuple(a.shape)}, {tuple(out.shape)}"
        )
    if (
        group_offs.dtype != torch.int64
        or tuple(group_offs.shape) != (g + 1,)
        or not group_offs.is_contiguous()
    ):
        raise ValueError(
            f"group_offs is int64 [{g + 1}], contiguous, not {group_offs.dtype} {tuple(group_offs.shape)}"
        )
    for field, value in (("g", g), ("m", m), ("n", n), ("k", k)):
        if not 1 <= value <= MAX_FIELD[field]:
            raise ValueError(f"{field} is in [1, {MAX_FIELD[field]}], not {value}")
    if max(m * k, m * n, n * k) > MAX_ELEMENTS:
        raise ValueError(
            f"m * k, m * n and n * k are at most {MAX_ELEMENTS} (the kernel indexes a group in 32 bits); "
            f"got m={m}, n={n}, k={k}"
        )
    if layout == "NN" and n % NN_N_MULTIPLE:
        raise ValueError(
            f"NN takes n a multiple of {NN_N_MULTIPLE}, not {n}: the kernel computes the others wrong"
        )
    if not out.is_contiguous():
        raise ValueError("out is contiguous")
    if not isinstance(cap_cu, int) or cap_cu < 0:
        raise ValueError(f"cap_cu is an int >= 0, not {cap_cu!r}")


def run(a, b, group_offs, out, *, layout, cap_cu=0):
    """``out[rows of i] = a[rows of i] @ op(b[i])`` for every group on torch's current stream, ``op`` a transposition
    for NT; on at most ``cap_cu`` CUs when it is above 0. See ``contract`` in the manifest.

    Raises ValueError for a call outside the contract; nothing is written then."""
    _check(a, b, group_offs, out, layout, cap_cu)
    launch(_readable(a), _readable(b), group_offs, out, layout == "NT", cap_cu or None)
