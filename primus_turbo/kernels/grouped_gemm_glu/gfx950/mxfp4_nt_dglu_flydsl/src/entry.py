###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of grouped_gemm_glu/gfx950/mxfp4_nt_dglu_flydsl: checks, then the launcher of ``glu_kernel.py``. See
``contract`` in the manifest.

One launch: the grouped MXFP4 NT GEMM whose epilogue applies the gradient of the GLU, quantizes it to MXFP4 in both
directions, the col-wise copy after the 16-point Hadamard rotation (RHT) along its contraction, and leaves the
gradient of ``probs`` as partials. The stochastic-rounding seed is an argument (main draws it from ``sr_next_seed`` of
the package's binding at every call).
"""

import functools

import torch

from .gemm_epilogue_helper import SUPPORTED_ACTIVATIONS
from .glu_kernel import (
    dglu_epi_quant_supported,
    grouped_gemm_mxfp4_dglu_grad_probs_partial_spec,
    grouped_gemm_mxfp4_epi_dglu_quant_flydsl_kernel,
)

_FP4 = (torch.float4_e2m1fn_x2, torch.uint8)
_E8M0 = (torch.float8_e8m0fnu, torch.uint8)
COL_PAD = 256  # a group's columns in the col-wise copies
# The claimed range (manifest shapes); what is outside was not run.
G_MAX, M_MAX, I_MAX, K_MAX = 256, 262144, 16384, 16256


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def _ceil(x, n):
    return -(-x // n) * n


def _check(name, a, a_scale, b, b_scale, probs, group_offs, intermediate, copies, extra, i, n_out, activation,
           clamp_limit, row_sr, col_sr, sr_seed, scale_rounding):
    if a.dim() != 2 or b.dim() != 3 or a.shape[1] != b.shape[2]:
        raise ValueError(f"{name}: a is [m, k / 2] and b [g, ., k / 2], got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.dtype not in _FP4 or b.dtype not in _FP4:
        raise ValueError(f"{name}: a and b are float4_e2m1fn_x2 (or its bytes), got {a.dtype} and {b.dtype}")
    if a_scale.dtype not in _E8M0 or b_scale.dtype not in _E8M0:
        raise ValueError(f"{name}: the scales are E8M0 bytes, got {a_scale.dtype} and {b_scale.dtype}")
    (m, k2), g = a.shape, b.shape[0]
    k = 2 * k2
    if k % 128 or tuple(a_scale.shape) != (m, k // 32) or tuple(b_scale.shape) != (*b.shape[:2], k // 32):
        raise ValueError(
            f"{name}: k is a multiple of 128, one scale per row and 32 elements of k; got {tuple(a_scale.shape)} for a "
            f"{tuple(a.shape)} and "
            f"{tuple(b_scale.shape)} for b {tuple(b.shape)}"
        )
    if not (1 <= g <= G_MAX and 1 <= m <= M_MAX and 1 <= i <= I_MAX and k <= K_MAX):
        raise ValueError(
            f"{name}: (g, m, i, k) = {(g, m, i, k)} is outside the claimed range g [1, {G_MAX}], m [1, {M_MAX}], "
            f"i [32, {I_MAX}], k [128, {K_MAX}]"
        )
    if intermediate.dtype != torch.bfloat16 or tuple(intermediate.shape) != (m, 2 * i):
        raise ValueError(
            f"{name}: intermediate is bfloat16 [{m}, {2 * i}], got {intermediate.dtype} {tuple(intermediate.shape)}"
        )
    if not dglu_epi_quant_supported(k, i, intermediate.dtype):
        want = "i a multiple of 32"
        raise ValueError(f"{name}: the fused epilogue needs {want}, got k={k} i={i}")
    if probs.dtype != torch.float32 or tuple(probs.shape) != (m,):
        raise ValueError(f"{name}: probs is float32 [{m}], got {probs.dtype} {tuple(probs.shape)}")
    if group_offs.dtype != torch.int64 or tuple(group_offs.shape) != (g + 1,):
        raise ValueError(f"{name}: group_offs is int64 [{g + 1}], got {group_offs.dtype} {tuple(group_offs.shape)}")
    row, row_scale, col, col_scale = copies
    if any(t.dtype not in _FP4 for t in (row, col)) or any(t.dtype not in _E8M0 for t in (row_scale, col_scale)):
        raise ValueError(f"{name}: the quantized copies are float4_e2m1fn_x2 (or bytes) with E8M0 scales")
    n_pad = _ceil(n_out, 128)
    if tuple(row.shape) != (m, n_pad // 2) or tuple(row_scale.shape) != (m, n_pad // 32):
        raise ValueError(
            f"{name}: the row-wise copy is [{m}, {n_pad // 2}] with scales [{m}, {n_pad // 32}], got "
            f"{tuple(row.shape)} and {tuple(row_scale.shape)}"
        )
    m_col = 2 * col.shape[1] if col.dim() == 2 else -1
    if m_col % COL_PAD or m_col < m + (COL_PAD - 1) * g or tuple(col.shape) != (n_out, m_col // 2):
        raise ValueError(
            f"{name}: the col-wise copy is [{n_out}, m_col / 2], m_col a multiple of {COL_PAD} and at least "
            f"m + {COL_PAD - 1} g = {m + (COL_PAD - 1) * g}; got {tuple(col.shape)}"
        )
    if tuple(col_scale.shape) != (n_out, m_col // 32):
        raise ValueError(f"{name}: the col-wise scales are [{n_out}, {m_col // 32}], got {tuple(col_scale.shape)}")
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"{name}: activation is one of {SUPPORTED_ACTIVATIONS}, not {activation!r}")
    if clamp_limit is not None and not (isinstance(clamp_limit, (int, float)) and float(clamp_limit) > 0.0):
        raise ValueError(f"{name}: clamp_limit is None or a positive number, not {clamp_limit!r}")
    if not isinstance(row_sr, bool) or not isinstance(col_sr, bool):
        raise ValueError(f"{name}: row_sr and col_sr are bools")
    if not isinstance(sr_seed, int) or isinstance(sr_seed, bool) or not -(1 << 31) <= sr_seed < (1 << 31):
        raise ValueError(f"{name}: sr_seed is an int32, not {sr_seed!r}")
    if scale_rounding not in (0, 1, 2) or isinstance(scale_rounding, bool):
        raise ValueError(f"{name}: scale_rounding is 0, 1 or 2 (Float4QuantConfig.scale_rounding_mode), not {scale_rounding!r}")
    tensors = (a, a_scale, b, b_scale, probs, group_offs, intermediate, *copies, *extra)
    cur = torch.cuda.current_device()
    for t in tensors:
        if not t.is_cuda or t.get_device() != cur or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError(
                f"{name}: every tensor is contiguous, on the current device cuda:{cur} and aligned to 16 bytes"
            )
    if not _is_gfx950(cur):
        raise RuntimeError("grouped_gemm_glu/gfx950/mxfp4_nt_dglu_flydsl runs on gfx950 only")
    return m, k


def _zero_row_padding(row, row_scale, n_out):
    """The columns of the row-wise copy past ``n_out``, as main's allocation leaves them: zero codes and scale bytes.
    No tile of the kernel writes them."""
    if 2 * row.shape[1] != n_out:
        row.view(torch.uint8)[:, n_out // 2 :].zero_()
        row_scale.view(torch.uint8)[:, n_out // 32 :].zero_()


def run(
    a, a_scale, b, b_scale, probs, group_offs, intermediate, grad_row, grad_row_scale, grad_col, grad_col_scale,
    grad_probs, *, activation="silu", clamp_limit=None, row_sr=False, col_sr=False, sr_seed=0, scale_rounding=0,
):
    """fc2 dgrad. ``a`` [m, k / 2] MXFP4 (the gradient of fc2's output) and ``b`` [g, i, k / 2] MXFP4 (fc2's weight
    quantized along its rows); ``intermediate`` [m, 2i] is what ``glu`` wrote. The gradient of ``intermediate`` goes
    into ``grad_row`` [m, ceil128(2i) / 2] and the col-wise (RHT) ``grad_col`` [2i, m_col / 2] with their scales, the
    gradient of ``probs`` into ``grad_probs`` [m] float32."""
    if b.dim() != 3:
        raise ValueError(f"dglu: b is [g, i, k / 2], got {tuple(b.shape)}")
    i = b.shape[1]
    copies = (grad_row, grad_row_scale, grad_col, grad_col_scale)
    m, k = _check("dglu", a, a_scale, b, b_scale, probs, group_offs, intermediate, copies, (grad_probs,), i, 2 * i,
                  activation, clamp_limit, row_sr, col_sr, sr_seed, scale_rounding)
    if grad_probs.dtype != torch.float32 or tuple(grad_probs.shape) != (m,):
        raise ValueError(f"dglu: grad_probs is float32 [{m}], got {grad_probs.dtype} {tuple(grad_probs.shape)}")
    spec = grouped_gemm_mxfp4_dglu_grad_probs_partial_spec(a, b)
    partial = (torch.zeros if spec.needs_zero else torch.empty)(spec.shape, device=a.device, dtype=torch.float32)
    _zero_row_padding(grad_row, grad_row_scale, 2 * i)
    grouped_gemm_mxfp4_epi_dglu_quant_flydsl_kernel(
        a, a_scale, b, b_scale, intermediate, group_offs, probs, partial, grad_row, grad_row_scale, grad_col,
        grad_col_scale, i, k, activation=activation, clamp_limit=clamp_limit, row_use_sr=row_sr, col_use_sr=col_sr,
        scale_rounding_mode=scale_rounding, out_dtype=intermediate.dtype, sr_seed=sr_seed,
    )
    torch.sum(partial, dim=0, out=grad_probs)
