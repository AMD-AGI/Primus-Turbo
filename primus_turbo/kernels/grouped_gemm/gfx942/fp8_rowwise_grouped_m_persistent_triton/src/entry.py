###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of the Cell, ``run``: check the call against the contract, then launch. The checks are written for a
short host time: a small call is bound by it."""

import torch

from .grouped_gemm_kernel import launch
from .supports import K_MULTIPLE, MAX_ELEMENTS, MAX_FIELD, MIN_K, NN_N_MULTIPLE

FP8 = (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)  # the formats the matrix instructions of gfx942 read
OUT_DTYPES = (torch.bfloat16, torch.float16)
TRANS_B = {"NT": True, "NN": False}
G_MAX, M_MAX, N_MAX, K_MAX = (MAX_FIELD[f] for f in "gmnk")


def _readable(t):
    """``t`` itself when the kernel can read it as it is (contiguous, starting at a multiple of 16 bytes), else a
    contiguous copy: the kernel declares its loads aligned, and an expanded operand (a zero stride) made the original
    hang the GPU."""
    if t.is_contiguous() and t.data_ptr() % 16 == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _check(a, a_scale_inv, b, b_scale_inv, group_offs, out, layout):
    trans_b = TRANS_B.get(layout)
    if trans_b is None:
        raise ValueError(f"layout {layout!r} is not NT or NN")
    tensors = (a, a_scale_inv, b, b_scale_inv, group_offs, out)
    if not (
        isinstance(a, torch.Tensor)
        and isinstance(a_scale_inv, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and isinstance(b_scale_inv, torch.Tensor)
        and isinstance(group_offs, torch.Tensor)
        and isinstance(out, torch.Tensor)
    ):
        raise ValueError("the operands, their scales, group_offs and out are torch tensors")
    if a.dim() != 2 or b.dim() != 3 or group_offs.dim() != 1 or out.dim() != 2:
        raise ValueError(f"a is 2-D, b 3-D, group_offs 1-D and out 2-D, not {[t.dim() for t in tensors]}")
    index = torch.cuda.current_device()
    if not (
        a.get_device()
        == a_scale_inv.get_device()
        == b.get_device()
        == b_scale_inv.get_device()
        == group_offs.get_device()
        == out.get_device()
        == index
    ):
        raise ValueError(f"the operands, their scales, group_offs and out are on the current GPU {index}")
    if a.dtype not in FP8 or b.dtype not in FP8:
        raise ValueError(f"a and b are one of {FP8}, not {a.dtype} and {b.dtype}")
    if out.dtype not in OUT_DTYPES:
        raise ValueError(f"out is bfloat16 or float16, not {out.dtype}")
    m, k = a.shape
    g, n, b_k = b.shape if trans_b else (b.shape[0], b.shape[2], b.shape[1])
    if b_k != k or out.shape != (m, n):
        raise ValueError(
            f"a [m, {k}] and out [m, {n}] for b {tuple(b.shape)} ({layout}), not {tuple(a.shape)}, {tuple(out.shape)}"
        )
    if a_scale_inv.shape != (m,) or b_scale_inv.shape != (g, n):
        raise ValueError(
            f"a_scale_inv is ({m},) and b_scale_inv ({g}, {n}), not {tuple(a_scale_inv.shape)}, {tuple(b_scale_inv.shape)}"
        )
    if a_scale_inv.dtype != torch.float32 or b_scale_inv.dtype != torch.float32:
        raise ValueError(f"the scales are float32, not {a_scale_inv.dtype} and {b_scale_inv.dtype}")
    if group_offs.dtype != torch.int64 or group_offs.shape[0] != g + 1 or not group_offs.is_contiguous():
        raise ValueError(
            f"group_offs is int64 [{g + 1}], contiguous, not {group_offs.dtype} {tuple(group_offs.shape)}"
        )
    if not (1 <= g <= G_MAX and 1 <= m <= M_MAX and 1 <= n <= N_MAX and MIN_K <= k <= K_MAX):
        raise ValueError(f"g, m, n and k are in [1, {MAX_FIELD}], k at least {MIN_K}, not {g}, {m}, {n}, {k}")
    if k % K_MULTIPLE:
        raise ValueError(
            f"k is a multiple of {K_MULTIPLE}, not {k}: the kernel declares 16-byte aligned rows of a"
        )
    if m * k > MAX_ELEMENTS or m * n > MAX_ELEMENTS or n * k > MAX_ELEMENTS:
        raise ValueError(
            f"m * k, m * n and n * k are at most {MAX_ELEMENTS} (the kernel indexes a group in 32 bits); "
            f"got m={m}, n={n}, k={k}"
        )
    if NN_N_MULTIPLE and not trans_b and n % NN_N_MULTIPLE:
        raise ValueError(
            f"NN takes n a multiple of {NN_N_MULTIPLE}, not {n}: the kernel computes the others wrong"
        )
    if not out.is_contiguous():
        raise ValueError("out is contiguous")
    return trans_b


def run(a, a_scale_inv, b, b_scale_inv, group_offs, out, *, layout):
    """``out[rows of i] = a[rows of i] @ op(b[i])``, scaled, for every group on torch's current stream, ``op`` a
    transposition for NT. See ``contract`` in the manifest.

    Raises ValueError for a call outside the contract; nothing is written then."""
    trans_b = _check(a, a_scale_inv, b, b_scale_inv, group_offs, out, layout)
    launch(
        _readable(a),
        _readable(b),
        a_scale_inv if a_scale_inv.is_contiguous() else a_scale_inv.contiguous(),
        b_scale_inv if b_scale_inv.is_contiguous() else b_scale_inv.contiguous(),
        group_offs,
        out,
        trans_b,
    )
