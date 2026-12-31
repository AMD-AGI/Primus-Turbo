###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of grouped_gemm_glu/gfx950/mxfp8_nt_dglu_flydsl: checks, then the two launches of main's
``grouped_gemm_mxfp8_epi_dglu_quant_flydsl_kernel``, unchanged. See ``contract`` in the manifest.

The fc2 dgrad in two phases, as on main: the grouped MXFP8 NT GEMM (``grouped_gemm_mxfp8_kernel.py``) writes ``dact``
in bfloat16 at the tight rows of a workspace kept per shape and stream; then the gradient of the GLU is applied to it
and quantized in both directions, and the gradient of ``probs`` left as partials (``glu_kernel.py``).
"""

import functools

import torch

from .gemm_epilogue_helper import SUPPORTED_ACTIVATIONS
from .glu_kernel import (
    dglu_epi_quant_supported,
    epi_dglu_quant_flydsl_kernel,
    grouped_gemm_mxfp8_dglu_grad_probs_partial_spec,
)
from .grouped_gemm_mxfp8_kernel import grouped_gemm_mxfp8_flydsl_kernel

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_E8M0 = (torch.float8_e8m0fnu, torch.uint8)
FORMATS = ("row_major", "b_k_blocked")
ROW_PAD, COL_PAD = 64, 128  # a group's rows in the row-wise copies, its columns in the col-wise ones
# The claimed range (manifest shapes); what is outside was not run.
G_MAX, M_MAX, I_MAX, K_MAX = 256, 262144, 16384, 16384
WORKSPACES: dict = {}  # (m, i, device, stream) -> dglu's dact


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def _ceil(x, n):
    return -(-x // n) * n


def _check(name, a, a_scale, b, b_scale, probs, group_offs, group_offs_out, intermediate, copies, extra, i, n_out,
           activation, clamp_limit, operand_format):
    """``copies``: (row, row_scale, col, col_scale) of the quantized result, ``n_out`` columns wide."""
    if a.dim() != 2 or b.dim() != 3 or a.shape[1] != b.shape[2]:
        raise ValueError(f"{name}: a is [m_pad, k] and b [g, ., k], got {tuple(a.shape)} and {tuple(b.shape)}")
    (m_pad, k), g = a.shape, b.shape[0]
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"{name}: a and b are float8_e4m3fn or float8_e5m2, got {a.dtype} and {b.dtype}")
    if a_scale.dtype not in _E8M0 or b_scale.dtype not in _E8M0:
        raise ValueError(f"{name}: the scales are E8M0 bytes, got {a_scale.dtype} and {b_scale.dtype}")
    if k % 32 or tuple(a_scale.shape) != (m_pad, k // 32) or tuple(b_scale.shape) != (*b.shape[:2], k // 32):
        raise ValueError(
            f"{name}: one scale per row and 32 elements of k, got {tuple(a_scale.shape)} for a {tuple(a.shape)} and "
            f"{tuple(b_scale.shape)} for b {tuple(b.shape)}"
        )
    if intermediate.dtype != torch.bfloat16 or intermediate.dim() != 2 or intermediate.shape[1] != 2 * i:
        raise ValueError(f"{name}: intermediate is bfloat16 [m, {2 * i}], got {intermediate.dtype} {tuple(intermediate.shape)}")
    m = intermediate.shape[0]
    if not (1 <= g <= G_MAX and 1 <= m <= M_MAX and 1 <= i <= I_MAX and k <= K_MAX):
        raise ValueError(
            f"{name}: (g, m, i, k) = {(g, m, i, k)} is outside the claimed range g [1, {G_MAX}], m [1, {M_MAX}], "
            f"i [64, {I_MAX}], k [256, {K_MAX}]"
        )
    if not dglu_epi_quant_supported(k, i, intermediate.dtype):
        raise ValueError(f"{name}: k is a multiple of 128 from 256 and i of 64, got k={k} i={i}")
    if probs.dtype != torch.float32 or tuple(probs.shape) != (m,):
        raise ValueError(f"{name}: probs is float32 [{m}], got {probs.dtype} {tuple(probs.shape)}")
    for label, offs in (("group_offs", group_offs), ("group_offs_out", group_offs_out)):
        if offs.dtype != torch.int64 or tuple(offs.shape) != (g + 1,):
            raise ValueError(f"{name}: {label} is int64 [{g + 1}], got {offs.dtype} {tuple(offs.shape)}")
    if m_pad % ROW_PAD or m_pad < m + (ROW_PAD - 1) * g:
        raise ValueError(
            f"{name}: a has m_pad rows, a multiple of {ROW_PAD} and at least m + {ROW_PAD - 1} g = "
            f"{m + (ROW_PAD - 1) * g}, so that every group padded to {ROW_PAD} rows fits; got {m_pad}"
        )
    row, row_scale, col, col_scale = copies
    if row.dtype not in _FP8 or col.dtype != row.dtype or row_scale.dtype not in _E8M0 or col_scale.dtype not in _E8M0:
        raise ValueError(f"{name}: the quantized copies are one FP8 format with E8M0 scales")
    n_pad, m_col = _ceil(n_out, 128), (col.shape[1] if col.dim() == 2 else -1)
    if tuple(row.shape) != (m_pad, n_pad) or tuple(row_scale.shape) != (m_pad, n_pad // 32):
        raise ValueError(
            f"{name}: the row-wise copy is [{m_pad}, {n_pad}] with scales [{m_pad}, {n_pad // 32}], got "
            f"{tuple(row.shape)} and {tuple(row_scale.shape)}"
        )
    if m_col % COL_PAD or m_col < m + (COL_PAD - 1) * g or tuple(col.shape) != (n_out, m_col):
        raise ValueError(
            f"{name}: the col-wise copy is [{n_out}, m_col], m_col a multiple of {COL_PAD} and at least "
            f"m + {COL_PAD - 1} g = {m + (COL_PAD - 1) * g}; got {tuple(col.shape)}"
        )
    if tuple(col_scale.shape) != (n_out, m_col // 32):
        raise ValueError(f"{name}: the col-wise scales are [{n_out}, {m_col // 32}], got {tuple(col_scale.shape)}")
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"{name}: activation is one of {SUPPORTED_ACTIVATIONS}, not {activation!r}")
    if clamp_limit is not None and not (isinstance(clamp_limit, (int, float)) and float(clamp_limit) > 0.0):
        raise ValueError(f"{name}: clamp_limit is None or a positive number, not {clamp_limit!r}")
    if operand_format not in FORMATS:
        raise ValueError(f"{name}: operand_format is one of {FORMATS}, not {operand_format!r}")
    tensors = (a, a_scale, b, b_scale, probs, group_offs, group_offs_out, intermediate, *copies, *extra)
    cur = torch.cuda.current_device()
    for t in tensors:
        if not t.is_cuda or t.get_device() != cur or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError(
                f"{name}: every tensor is contiguous, on the current device cuda:{cur} and aligned to 16 bytes"
            )
    if not _is_gfx950(cur):
        raise RuntimeError("grouped_gemm_glu/gfx950/mxfp8_nt_dglu_flydsl runs on gfx950 only")
    return m


def _fill_row_padding(row, row_scale, n_out):
    """The columns of the row-wise copy past ``n_out``, as main's allocation leaves them: codes 0, scales 127 (2^0),
    which is what the standalone quantizer gives a block of zeros. No tile of the kernel writes them."""
    if row.shape[1] != n_out:
        row.view(torch.uint8)[:, n_out:].zero_()
        row_scale.view(torch.uint8)[:, n_out // 32 :].fill_(127)


def _dact(m, i, device):
    key = (m, i, device, torch.cuda.current_stream(device).cuda_stream)
    found = WORKSPACES.get(key)
    if found is None:
        found = WORKSPACES[key] = torch.empty((m, i), dtype=torch.bfloat16, device=device)
    return found


def run(
    a, a_scale, b, b_scale, probs, group_offs, group_offs_out, intermediate, grad_row, grad_row_scale, grad_col,
    grad_col_scale, grad_probs, *, activation="silu", clamp_limit=None, operand_format="row_major",
):
    """fc2 dgrad. ``a`` [m_pad, k] MXFP8 (the gradient of fc2's output) and ``b`` [g, i, k] MXFP8 (fc2's weight in
    the copy quantized along its rows), rows placed as in ``glu``; ``intermediate`` [m, 2i] is what ``glu`` wrote. The
    gradient of ``intermediate`` goes into ``grad_row`` [m_pad, ceil128(2i)] and ``grad_col`` [2i, m_col] with their
    scales, and the gradient of ``probs`` into ``grad_probs`` [m] float32."""
    if b.dim() != 3:
        raise ValueError(f"dglu: b is [g, i, k], got {tuple(b.shape)}")
    i = b.shape[1]
    copies = (grad_row, grad_row_scale, grad_col, grad_col_scale)
    m = _check("dglu", a, a_scale, b, b_scale, probs, group_offs, group_offs_out, intermediate, copies, (grad_probs,),
               i, 2 * i, activation, clamp_limit, operand_format)
    if grad_probs.dtype != torch.float32 or tuple(grad_probs.shape) != (m,):
        raise ValueError(f"dglu: grad_probs is float32 [{m}], got {grad_probs.dtype} {tuple(grad_probs.shape)}")
    k = a.shape[1]
    spec = grouped_gemm_mxfp8_dglu_grad_probs_partial_spec(a, b)
    partial = (torch.zeros if spec.needs_zero else torch.empty)(spec.shape, device=a.device, dtype=torch.float32)
    dact = _dact(m, i, a.device)
    grouped_gemm_mxfp8_flydsl_kernel(
        a, a_scale, b, b_scale, group_offs, i, k, group_offs_out=group_offs_out, out_dtype=intermediate.dtype,
        out=dact, b_k_blocked=operand_format == "b_k_blocked",
    )
    _fill_row_padding(grad_row, grad_row_scale, 2 * i)
    epi_dglu_quant_flydsl_kernel(
        dact, intermediate, probs, group_offs_out, partial, grad_row, grad_row_scale, grad_col, grad_col_scale,
        activation=activation, clamp_limit=clamp_limit,
    )
    # The partials are allocated over the padded rows of a and written at the tight ones, as main folds them.
    torch.sum(partial[:, :m], dim=0, out=grad_probs)
