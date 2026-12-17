###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Gated-residual linear:  out = resid + gate * (a @ W^T + b)  as one op whose backward does not need  y = a @ W^T + b.

WHY:
  In an adaLN-gated MLP block under full activation checkpointing the down-projection's output ``y`` is read in the
  backward only to form ``dgate = sum_t g * y``; recomputing ``y`` costs one full GEMM per block. With this op the block
  output (the op's result, which is also the next block's checkpoint input, so the same storage) is what a selective
  checkpoint policy keeps, and the backward gets ``dgate`` and ``dW`` from per-batch weight-gradient GEMMs instead:

      P_b      = g_b^T a_b                                (per batch element b, ``wgrad_dtype``, [D, F])
      dW       = sum_b gate_b[:, None] * P_b              (replaces the usual  dW = (gate*g)^T a  GEMM)
      dgate_b  = rowsum(W * P_b) + b * sum_t g_{b,t}      (= sum_t g * y without forming y)
      db       = sum (gate * g)
      da       = (gate * g) @ W
      dresid   = g

  The GEMM count of the block's backward + recompute drops from three (y, dgrad, wgrad) to two (dgrad, per-batch wgrad).

Layouts: a [B, S, F] bf16, W [D, F] bf16, b [D] bf16 or None, resid [B, S, D] bf16, gate [B, 1, D] fp32 (or [B, D]);
the result is bf16 [B, S, D]. Rounding matches the unfused sequence  (resid.float() + y.float() * gate).to(bf16)  with
y rounded to bf16 first; dy = bf16(g.float() * gate) as in autograd of that sequence.
"""

from __future__ import annotations

from typing import Optional

import torch

from primus_turbo.pytorch.kernels.gated_residual.ffn_down_gated_residual_impl import (
    ffn_down_gated_residual_op,
)

__all__ = ["ffn_down_gated_residual"]


def ffn_down_gated_residual(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    resid: torch.Tensor,
    gate: torch.Tensor,
    wgrad_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """resid + gate * (a @ weight^T + bias), bf16; see the module docstring. ``gate`` is [B, 1, D] (or [B, D]) fp32.

    ``wgrad_dtype``: dtype of the backward's per-batch weight-gradient products P_b, ``torch.float32`` (default) or
    ``torch.bfloat16`` (a smaller intermediate; dW and dgate then stay within a bf16 GEMM's output error)."""
    if wgrad_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"ffn_down_gated_residual: wgrad_dtype must be torch.float32 or torch.bfloat16, got {wgrad_dtype}"
        )
    if a.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or resid.dtype != torch.bfloat16:
        raise ValueError("ffn_down_gated_residual: a, weight and resid must be bf16")
    if (
        resid.dim() != 3
        or a.dim() != 3
        or a.shape[:2] != resid.shape[:2]
        or weight.shape != (resid.shape[2], a.shape[2])
    ):
        raise ValueError(
            f"ffn_down_gated_residual: bad shapes a={tuple(a.shape)} W={tuple(weight.shape)} resid={tuple(resid.shape)}"
        )
    if gate.numel() != resid.shape[0] * resid.shape[2]:
        raise ValueError(
            "ffn_down_gated_residual: gate must be [B, 1, D] (one gate per batch element and channel)"
        )
    return ffn_down_gated_residual_op(
        a, weight, bias, resid, gate.reshape(resid.shape[0], 1, resid.shape[2]), wgrad_dtype
    )
