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

FP8 (``config=``): the same identities with the tensorwise FP8 GEMMs of ``linear_fp8`` (dynamic scales only); P_b are
FP8 GEMMs too, so dW is computed from g in FP8 where the unfused FP8 block quantizes gate * g. y, da and dresid are the
unfused FP8 block's.

Layouts: a [B, S, F] bf16, W [D, F] bf16, b [D] bf16 or None, resid [B, S, D] bf16, gate [B, 1, D] fp32 (or [B, D]);
the result is bf16 [B, S, D]. Rounding matches the unfused sequence  (resid.float() + y.float() * gate).to(bf16)  with
y rounded to bf16 first; dy = bf16(g.float() * gate) as in autograd of that sequence.
"""

from __future__ import annotations

from typing import Optional

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig
from primus_turbo.pytorch.kernels.gated_residual.ffn_down_gated_residual_impl import (
    ffn_down_gated_residual_fp8_op,
    ffn_down_gated_residual_op,
)
from primus_turbo.pytorch.kernels.gemm.linear_fp8_impl import (
    linear_fp8_check,
    linear_fp8_use_nt_layout_in_bwd,
)
from primus_turbo.pytorch.ops.utils import _get_fp8_dtype

__all__ = ["ffn_down_gated_residual", "FFN_DOWN_GATED_RESIDUAL_KEPT_OPS"]

# Keep list for selective activation checkpointing: the operators of ``ffn_down_gated_residual`` (bf16 and FP8) in
# torch's ``namespace::name`` form. Their output is the block output, so a policy that keeps it recomputes neither the
# FFN down-projection's GEMM nor the gated residual.
FFN_DOWN_GATED_RESIDUAL_KEPT_OPS = (
    "primus_turbo::ffn_down_gated_residual",
    "primus_turbo::ffn_down_gated_residual_fp8",
)


def ffn_down_gated_residual(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    resid: torch.Tensor,
    gate: torch.Tensor,
    wgrad_dtype: Optional[torch.dtype] = None,
    *,
    config: Optional[Float8QuantConfig] = None,
    input_grad_layout: Optional[str] = None,
) -> torch.Tensor:
    """resid + gate * (a @ weight^T + bias), bf16; see the module docstring. ``gate`` is [B, 1, D] (or [B, D]) fp32.

    ``wgrad_dtype``: dtype of the backward's per-batch weight-gradient products P_b, ``torch.float32`` (the default
    without ``config``) or ``torch.bfloat16`` (a smaller intermediate; dW and dgate then stay within a bf16 GEMM's output
    error). With ``config`` the products are FP8 GEMMs, which write bf16: ``torch.bfloat16`` (the default) only.

    ``config``: run the GEMMs in FP8, as ``linear_fp8`` runs them: TENSORWISE granularity with the DYNAMIC strategy
    and FP32 scales, the forward operands in ``format``'s forward dtype and the gradients in its backward dtype,
    ``default_backend`` for every GEMM (hipBLASLt when unset). Any other granularity or strategy raises, a
    delayed-scaling one included, and the op takes no stored scales. y = linear_fp8(a, W, b) and da = bf16(gate * g) @ W
    are the unfused FP8 block's; dW and dgate come from FP8 products P_b = g_b^T a_b, so dW is computed from g in FP8
    rather than from gate * g as in the unfused block, and dgate carries the FP8 cast of g, which the unfused block's
    dgate (from the bf16 g and y) does not.

    ``input_grad_layout`` (with ``config`` only): the layout of the FP8 input-gradient GEMM, ``"nn"``, or ``"nt"``
    against the transposed FP8 weight, for a caller whose own FP8 linears run in a fixed layout (``linear_fp8``'s
    ``backward_layouts``). The two are different kernels: the gradient may differ in rounding. None: ``gemm_fp8``'s
    layout for the device. The products P_b are TN GEMMs in either case.

    The FP8 mode is meant for a selective activation-checkpoint policy that keeps its output
    (``FFN_DOWN_GATED_RESIDUAL_KEPT_OPS``). Without checkpointing it holds less memory between the forward and the
    backward (no FFN-down output), but the unfused FP8 block (``linear_fp8`` and the gated residual) can be faster.

    The FP8 backward runs only what the needed gradients ask for: the per-batch products and their reduce when the
    weight or the gate needs a gradient, the input-gradient GEMM when ``a`` does."""
    fp8 = config is not None
    if wgrad_dtype is None:
        wgrad_dtype = torch.bfloat16 if fp8 else torch.float32
    if wgrad_dtype not in ((torch.bfloat16,) if fp8 else (torch.float32, torch.bfloat16)):
        raise ValueError(
            "ffn_down_gated_residual: wgrad_dtype must be "
            + (
                "torch.bfloat16 with config (the FP8 GEMMs write bf16)"
                if fp8
                else "torch.float32 or torch.bfloat16"
            )
            + f", got {wgrad_dtype}"
        )
    if fp8 and not config.tensorwise_scaling():
        raise ValueError(
            "ffn_down_gated_residual: config must be TENSORWISE with the DYNAMIC strategy and FP32 scales, got "
            f"granularity={config.granularity}, strategy={config.strategy}, scale_dtype={config.scale_dtype}"
        )
    if input_grad_layout is not None and (not fp8 or input_grad_layout not in ("nn", "nt")):
        raise ValueError(
            'ffn_down_gated_residual: input_grad_layout must be None, or with config "nn" or "nt", got '
            f"{input_grad_layout!r}" + ("" if fp8 else " without config")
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
    if bias is not None and (not isinstance(bias, torch.Tensor) or bias.shape != (resid.shape[2],)):
        raise ValueError(
            f"ffn_down_gated_residual: bias must be None or [{resid.shape[2]}], got "
            + (f"{tuple(bias.shape)}" if isinstance(bias, torch.Tensor) else type(bias).__name__)
        )
    gate = gate.reshape(resid.shape[0], 1, resid.shape[2])
    if not fp8:
        return ffn_down_gated_residual_op(a, weight, bias, resid, gate, wgrad_dtype)
    # the checks of linear_fp8, whose GEMMs this mode runs: operand types, dtypes, shapes, bias, devices
    try:
        linear_fp8_check(a, weight, bias, (None, None, None))
    except ValueError as e:
        raise ValueError(f"ffn_down_gated_residual: {e}") from None
    if any(not t.is_cuda or t.device != a.device for t in (a, resid, gate)):
        raise ValueError(
            "ffn_down_gated_residual: with config, a, weight, bias, resid and gate must be on one GPU"
        )
    return ffn_down_gated_residual_fp8_op(
        a,
        weight,
        bias,
        resid,
        gate,
        _get_fp8_dtype(config.format, True),
        _get_fp8_dtype(config.format, False),
        (config.default_backend or BackendType.HIPBLASLT).value,
        linear_fp8_use_nt_layout_in_bwd() if input_grad_layout is None else input_grad_layout == "nt",
    )
