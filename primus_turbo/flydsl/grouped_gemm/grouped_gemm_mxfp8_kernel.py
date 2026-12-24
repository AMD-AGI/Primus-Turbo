###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""The MXFP8 grouped GEMMs of gfx950 as their callers call them: the grouped GEMM backends and the grouped GLU
kernels. The kernels are two Kernel Cells; here is what the callers need around them: an output, contiguous operands."""

import torch

from primus_turbo.kernels.grouped_gemm.gfx950.mxfp8_nt_grouped_m_flydsl.src.entry import (
    grouped_gemm_nt_into as _grouped_m,
)
from primus_turbo.kernels.grouped_gemm.gfx950.mxfp8_nt_variable_k_flydsl.src.entry import (
    grouped_gemm_nt_into as _variable_k,
)


def grouped_gemm_mxfp8_flydsl_kernel(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    N: int,
    K: int,
    group_offs_out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    num_cu: int | None = -1,
    out: torch.Tensor | None = None,
    b_k_blocked: bool = False,
) -> torch.Tensor:
    """The forward / dgrad: ``C = a[M_pad, K] @ b[G, N, K]^T`` per group, with E8M0 scales per row and 32 elements.

    ``group_offs`` places the groups in ``a``, ``group_offs_out`` (default: the same) in the output: ``out``, or a new
    [M_pad, N] tensor. ``num_cu`` > 0 runs persistent workgroups. ``b_k_blocked``: ``b`` keeps its shape but each
    group's bytes are laid out [K/128, N, 128] (see ``quant_mxfp8_raw_batched(kblk=True)``)."""
    if tuple(b.shape[1:]) != (N, K):
        raise ValueError(f"b is [G, {N}, {K}], got {tuple(b.shape)}")
    if out is None:
        out = torch.empty((a.shape[0], N), dtype=out_dtype, device=a.device)
    elif out.dtype != out_dtype:
        raise ValueError(f"out is {out.dtype}, not {out_dtype}")
    offs_out = group_offs if group_offs_out is None else group_offs_out
    _grouped_m(
        a.contiguous(),
        a_scale.contiguous(),
        b.contiguous(),
        b_scale.contiguous(),
        group_offs.to(torch.int64),
        offs_out.to(torch.int64),
        out,
        num_cu,
        b_k_blocked,
    )
    return out


def grouped_gemm_mxfp8_variable_k_flydsl_kernel(
    lhs: torch.Tensor,
    lhs_scale: torch.Tensor,
    rhs: torch.Tensor,
    rhs_scale: torch.Tensor,
    group_offs: torch.Tensor,
    OUT_M: int,
    OUT_N: int,
    G: int,
    out_dtype: torch.dtype = torch.bfloat16,
    num_cu: int | None = -1,
    beta: float = 0.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The wgrad: ``C[g] = lhs[:, cols of g] @ rhs[:, cols of g]^T``, [G, OUT_M, OUT_N]. ``beta=1.0`` adds it to
    ``out``, which it needs. ``num_cu`` is not used."""
    if beta not in (0.0, 1.0) or (beta == 1.0 and out is None):
        raise ValueError(f"beta is 0, or 1 with an out to add to, got {beta}")
    if (lhs.shape[0], rhs.shape[0]) != (OUT_M, OUT_N):
        raise ValueError(
            f"the operands have {OUT_M} and {OUT_N} rows, got {tuple(lhs.shape)}, {tuple(rhs.shape)}"
        )
    if out is None:
        out = torch.empty((G, OUT_M, OUT_N), dtype=out_dtype, device=lhs.device)
    elif out.dtype != out_dtype:
        raise ValueError(f"out is {out.dtype}, not {out_dtype}")
    _variable_k(
        lhs.contiguous(),
        lhs_scale.contiguous(),
        rhs.contiguous(),
        rhs_scale.contiguous(),
        group_offs.to(torch.int64),
        out,
        accumulate=beta == 1.0,
    )
    return out
