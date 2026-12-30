###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of the Cell, ``run``: check the call against the contract, then launch. The checks are written for a
short host time: a small call is bound by it."""

import torch

from .grouped_gemm_kernel import launch
from .supports import MAX_ELEMENTS, MAX_FIELD, NN_N_MULTIPLE

DTYPES = (torch.bfloat16, torch.float16)
TRANS_B = {"NT": True, "NN": False}
G_MAX, M_MAX, N_MAX, K_MAX = (MAX_FIELD[f] for f in "gmnk")


def _readable(t):
    """``t`` itself when the kernel can read it as it is (contiguous, starting at a multiple of 16 bytes), else a
    contiguous copy: the kernel declares its loads aligned, and an expanded operand (a zero stride) made the original
    hang the GPU."""
    if t.is_contiguous() and t.data_ptr() % 16 == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _check(a, b, group_offs, out, layout, cap_cu):
    trans_b = TRANS_B.get(layout)
    if trans_b is None:
        raise ValueError(f"layout {layout!r} is not NT or NN")
    tensors = (a, b, group_offs, out)
    if not (
        isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and isinstance(group_offs, torch.Tensor)
        and isinstance(out, torch.Tensor)
    ):
        raise ValueError("a, b, group_offs and out are torch tensors")
    if a.dim() != 2 or b.dim() != 3 or group_offs.dim() != 1 or out.dim() != 2:
        raise ValueError(f"a is 2-D, b 3-D, group_offs 1-D and out 2-D, not {[t.dim() for t in tensors]}")
    index = torch.cuda.current_device()
    if not a.get_device() == b.get_device() == group_offs.get_device() == out.get_device() == index:
        raise ValueError(f"a, b, group_offs and out are on the current GPU {index}")
    dtype = a.dtype
    if dtype not in DTYPES or b.dtype != dtype or out.dtype != dtype:
        raise ValueError(
            f"a, b and out are all bfloat16 or all float16, not {a.dtype}, {b.dtype}, {out.dtype}"
        )
    m, k = a.shape
    g, n, b_k = b.shape if trans_b else (b.shape[0], b.shape[2], b.shape[1])
    if b_k != k or out.shape != (m, n):
        raise ValueError(
            f"a [m, {k}] and out [m, {n}] for b {tuple(b.shape)} ({layout}), not {tuple(a.shape)}, {tuple(out.shape)}"
        )
    if group_offs.dtype != torch.int64 or group_offs.shape[0] != g + 1 or not group_offs.is_contiguous():
        raise ValueError(
            f"group_offs is int64 [{g + 1}], contiguous, not {group_offs.dtype} {tuple(group_offs.shape)}"
        )
    if not (1 <= g <= G_MAX and 1 <= m <= M_MAX and 1 <= n <= N_MAX and 1 <= k <= K_MAX):
        raise ValueError(f"g, m, n and k are in [1, {MAX_FIELD}], not {g}, {m}, {n}, {k}")
    if m * k > MAX_ELEMENTS or m * n > MAX_ELEMENTS or n * k > MAX_ELEMENTS:
        raise ValueError(
            f"m * k, m * n and n * k are at most {MAX_ELEMENTS} (the kernel indexes a group in 32 bits); "
            f"got m={m}, n={n}, k={k}"
        )
    if not trans_b and n % NN_N_MULTIPLE:
        raise ValueError(
            f"NN takes n a multiple of {NN_N_MULTIPLE}, not {n}: the kernel computes the others wrong"
        )
    if not out.is_contiguous():
        raise ValueError("out is contiguous")
    if type(cap_cu) is not int or cap_cu < 0:
        raise ValueError(f"cap_cu is an int >= 0, not {cap_cu!r}")
    return trans_b


def run(a, b, group_offs, out, *, layout, cap_cu=0):
    """``out[rows of i] = a[rows of i] @ op(b[i])`` for every group on torch's current stream, ``op`` a transposition
    for NT; on at most ``cap_cu`` CUs when it is above 0. See ``contract`` in the manifest.

    Raises ValueError for a call outside the contract; nothing is written then."""
    trans_b = _check(a, b, group_offs, out, layout, cap_cu)
    launch(_readable(a), _readable(b), group_offs, out, trans_b, cap_cu or None)
