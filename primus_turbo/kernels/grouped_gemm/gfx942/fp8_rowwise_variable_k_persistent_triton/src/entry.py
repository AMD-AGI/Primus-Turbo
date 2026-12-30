###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of the Cell, ``run``: check the call against the contract, then launch. The checks are written for a
short host time: a small call is bound by it."""

import torch

from .grouped_gemm_kernel import launch
from .supports import ADD_N_MULTIPLE, MAX_ELEMENTS, MAX_FIELD

FP8 = (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)  # the formats the matrix instructions of gfx942 read
OUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
WRITES = ("overwrite", "add")
G_MAX, M_MAX, N_MAX, K_MAX = (MAX_FIELD[f] for f in "gmnk")


def _readable(t):
    """``t`` itself when the kernel can read it as it is (contiguous, starting at a multiple of 16 bytes), else a
    contiguous copy: the kernel declares its loads aligned, and an expanded operand (a zero stride) made the original
    hang the GPU."""
    if t.is_contiguous() and t.data_ptr() % 16 == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _check(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, write):
    tensors = (a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out)
    if not (
        isinstance(a, torch.Tensor)
        and isinstance(a_scale_inv, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and isinstance(b_scale_inv, torch.Tensor)
        and isinstance(group_offs, torch.Tensor)
        and isinstance(group_lens, torch.Tensor)
        and isinstance(out, torch.Tensor)
    ):
        raise ValueError("the operands, their scales, the offsets and out are torch tensors")
    if a.dim() != 2 or b.dim() != 2 or group_offs.dim() != 1 or group_lens.dim() != 1 or out.dim() != 3:
        raise ValueError(f"a and b are 2-D, the offsets 1-D and out 3-D, not {[t.dim() for t in tensors]}")
    index = torch.cuda.current_device()
    if not (
        a.get_device()
        == a_scale_inv.get_device()
        == b.get_device()
        == b_scale_inv.get_device()
        == group_offs.get_device()
        == group_lens.get_device()
        == out.get_device()
        == index
    ):
        raise ValueError(f"the operands, their scales, the offsets and out are on the current GPU {index}")
    if a.dtype not in FP8 or b.dtype not in FP8:
        raise ValueError(f"a and b are one of {FP8}, not {a.dtype} and {b.dtype}")
    if out.dtype not in OUT_DTYPES:
        raise ValueError(f"out is bfloat16, float16 or float32, not {out.dtype}")
    k, m = a.shape
    n = b.shape[1]
    g = group_lens.shape[0]
    if b.shape[0] != k or out.shape != (g, m, n):
        raise ValueError(
            f"a [k, m], b [k, n] and out [g, m, n], not {tuple(a.shape)}, {tuple(b.shape)}, {tuple(out.shape)}"
        )
    if a_scale_inv.shape != (m,) or b_scale_inv.shape != (n,):
        raise ValueError(
            f"a_scale_inv is ({m},) and b_scale_inv ({n},), not {tuple(a_scale_inv.shape)}, {tuple(b_scale_inv.shape)}"
        )
    if a_scale_inv.dtype != torch.float32 or b_scale_inv.dtype != torch.float32:
        raise ValueError(f"the scales are float32, not {a_scale_inv.dtype} and {b_scale_inv.dtype}")
    if group_offs.dtype != torch.int64 or group_offs.shape[0] != g + 1 or not group_offs.is_contiguous():
        raise ValueError(
            f"group_offs is int64 [{g + 1}], contiguous, not {group_offs.dtype} {tuple(group_offs.shape)}"
        )
    if group_lens.dtype != torch.int64 or not group_lens.is_contiguous():
        raise ValueError(f"group_lens is int64 [g], contiguous, not {group_lens.dtype}")
    if not (1 <= g <= G_MAX and 1 <= m <= M_MAX and 1 <= n <= N_MAX and 1 <= k <= K_MAX):
        raise ValueError(f"g, m, n and k are in [1, {MAX_FIELD}], not {g}, {m}, {n}, {k}")
    if m * n > MAX_ELEMENTS:
        raise ValueError(
            f"m * n is at most {MAX_ELEMENTS} (the kernel indexes a group's out in 32 bits), not {m * n}"
        )
    if not out.is_contiguous() or out.data_ptr() % 16:
        raise ValueError("out is contiguous and starts at a multiple of 16 bytes")
    if write not in WRITES:
        raise ValueError(f"write is one of {WRITES}, not {write!r}")
    if ADD_N_MULTIPLE and write == "add" and n % ADD_N_MULTIPLE:
        raise ValueError(
            f"write='add' takes n a multiple of {ADD_N_MULTIPLE}, not {n}: the kernel needs more LDS"
        )


def run(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, *, write="overwrite"):
    """``out[i] = a[rows of i].T @ b[rows of i]``, scaled, for every group on torch's current stream, or with
    ``write="add"`` ``out[i] = round(out[i] + product)``. See ``contract`` in the manifest.

    Raises ValueError for a call outside the contract; nothing is written then."""
    _check(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, write)
    launch(
        _readable(a),
        _readable(b),
        a_scale_inv if a_scale_inv.is_contiguous() else a_scale_inv.contiguous(),
        b_scale_inv if b_scale_inv.is_contiguous() else b_scale_inv.contiguous(),
        group_offs,
        group_lens,
        out,
        write == "add",
    )
