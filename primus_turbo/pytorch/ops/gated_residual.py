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

``gated_bias_residual`` (end of this module) is the same gated residual,  out = resid + gate[:, None] * (y + bias),  for a
``y`` that comes out of a GEMM this op does not own (an MXFP6 GEMM, say): ``ffn_down_gated_residual`` multiplies
``a @ W^T`` in bf16 itself, so it cannot take such a ``y``. A DiT block ends its MLP / projection this way, on [B, S, H]
tensors with ``y`` the bias-free GEMM output. Under torch.compile the backward of that expression is three kernels over
activation-sized tensors (the gradient of ``y``, the gate gradient reduction, the bias-gradient partial sums), and the
forward saves an extra activation, ``y + bias``, written by its own elementwise kernel. Here

  * the forward is plain torch ops (Inductor keeps them fused with the neighbours) and saves ``y`` itself, so no ``y + bias``
    kernel runs;
  * the backward is one Triton pass that reads dy and y once and writes  g = gate * dy  (the gradient of ``y``) together
    with dgate = sum_s dy * (y + bias) and dbias = sum_{b, s} gate * dy (fp32 accumulation, fixed order). It is an opaque
    operator: a compiler cannot fuse it with its neighbours, so measure the whole compiled block.

``split`` returns the result as two fresh tensors ``out[:, :split]`` and ``out[:, split:]`` (the two outputs of a single
block, text and image tokens); the backward then takes the two gradients as they are, without concatenating them first.

Numerics: the forward is plain torch ops, so its rounding is that of the compiler that fuses it (Inductor keeps the
chain in fp32 and rounds once at the output; eager rounds each step). The backward's sums are fp32 and regrouped, so dgate /
dbias differ from the compiled two-kernel path at the level of fp32 summation order plus the avoided bf16 roundings.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from primus_turbo.pytorch.kernels.gated_residual.ffn_down_gated_residual_impl import (
    ffn_down_gated_residual_op,
)
from primus_turbo.pytorch.kernels.gated_residual.gated_bias_residual_impl import (
    gated_bias_residual_shape_error,
)

__all__ = ["ffn_down_gated_residual", "gated_bias_residual", "gated_bias_residual_shape_error"]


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


class GatedBiasResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, resid, y, gate, bias, split, resid2):
        batch, _, hidden = y.shape
        gate_b1h = gate.reshape(batch, 1, hidden) if gate.dim() == 2 else gate
        ctx.save_for_backward(y, gate, bias)
        ctx.split = split
        ctx.pair = resid2 is not None
        if resid2 is not None:  # the residual as two parts: each output is its part's expression, fresh
            y0, y1 = y[:, :split], y[:, split:]
            return tuple(
                (r + gate_b1h * (yy + bias if bias is not None else yy)).to(r.dtype)
                for r, yy in ((resid, y0), (resid2, y1))
            )
        out = (resid + gate_b1h * (y + bias if bias is not None else y)).to(resid.dtype)
        if split is None:
            return out
        return out[:, :split].clone(), out[:, split:].clone()

    @staticmethod
    def backward(ctx, *dys):
        y, gate, bias = ctx.saved_tensors
        dy0 = dys[0]
        dy1 = dys[1] if ctx.split is not None else None
        g, dgate, dbias = torch.ops.primus_turbo.gated_bias_residual_bwd(dy0, dy1, y, gate, bias)
        if gate.dim() == 3:
            dgate = dgate.unsqueeze(1)
        dbias = dbias if bias is not None else None
        if ctx.pair:  # the two parts' residual gradients are the two output gradients, as they are
            return dy0, g, dgate, dbias, None, dy1
        dresid = dy0 if dy1 is None else torch.cat((dy0, dy1), dim=1)
        return dresid, g, dgate, dbias, None, None


def gated_bias_residual(
    resid: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    split: Optional[int] = None,
    resid2: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """``resid + gate[:, None] * (y + bias)`` for bf16 ``[B, S, H]`` ``resid`` / ``y``, saving ``y`` without the bias.

    Args:
        resid: ``[B, S, H]`` bf16 CUDA tensor (the residual stream).
        y: ``[B, S, H]`` contiguous bf16 CUDA tensor, the bias-free output of the projection. It is saved for the backward.
        gate: ``[B, H]`` (or ``[B, 1, H]``) bf16 or fp32, unit stride along H (a view into a modulation chunk is fine); its
            gradient has the same shape and dtype.
        bias: optional ``[H]`` bf16 / fp32 tensor added to ``y``; its gradient comes back in its dtype.
        split: optional ``0 < split < S``; the result is returned as the pair ``(out[:, :split], out[:, split:])`` (fresh,
            contiguous tensors), and the backward takes the pair of gradients.
        resid2: with ``split``, the residual as two parts: ``resid`` ``[B, split, H]`` (the rows before ``split``) and ``resid2``
            ``[B, S - split, H]`` (the rest), as the two views ``x[:, :split]`` and ``x[:, split:]`` of one stream. The pair of
            outputs is the same; the backward hands the two output gradients back as the two residual gradients, as they
            are, where one whole ``resid`` makes it concatenate them (a [B, S, H] tensor) first.

    The operands must be CUDA tensors (see ``gated_bias_residual_shape_error`` for the exact conditions); operands that do not
    fit raise ``ValueError``."""
    err = gated_bias_residual_shape_error(resid, y, gate, bias, split, resid2)
    if err is not None:
        raise ValueError(f"gated_bias_residual: {err}")
    return GatedBiasResidual.apply(resid, y, gate, bias, split, resid2)
