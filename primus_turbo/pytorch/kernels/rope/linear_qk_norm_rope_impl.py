###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The QKV projection of ``linear_qk_norm_rope`` as a registered operator, and its input check.

``primus_turbo::linear_qk_norm_rope_proj`` is ``F.linear`` (the stock GEMM, the bias in its epilogue) as an operator of
its own rather than a call inside the autograd Function, so a compiled block calls it through the dispatcher and a
selective activation-checkpoint policy can keep its output (``LINEAR_QK_NORM_ROPE_KEPT_OPS``): a GEMM Inductor lowers
to an ``out=`` extern kernel cannot be kept.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from primus_turbo.pytorch.kernels.rope.qk_rmsnorm_rope_across_heads_impl import (
    qk_rmsnorm_rope_across_heads_check,
)


def linear_qk_norm_rope_check(x, weight, bias, gamma_q, gamma_k, freqs_cos, freqs_sin, eps):
    """Raises ``ValueError`` for inputs ``linear_qk_norm_rope`` does not take, before the GEMM runs."""
    for name, t in (("x", x), ("weight", weight)):
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"linear_qk_norm_rope: {name} must be a tensor")
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise ValueError("linear_qk_norm_rope: bias must be a tensor or None")
    # A user tensor subclass or a traceable wrapper (DTensor, torchao) is a quantized or sharded weight: the op runs the
    # stock GEMM only. Under tracing the subclasses are the tracer's own, so the check runs eagerly only.
    if not torch.compiler.is_compiling():
        for name, t in (("x", x), ("weight", weight), ("bias", bias)):
            if t is not None and (
                not type(t).__module__.startswith("torch") or hasattr(type(t), "__tensor_flatten__")
            ):
                raise ValueError(
                    f"linear_qk_norm_rope: {name} is a {type(t).__name__}, not a plain tensor (quantized or sharded "
                    "weights are not supported: run the projection yourself and call qk_rmsnorm_rope_across_heads)"
                )
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or (bias is not None and bias.dtype != x.dtype):
        raise ValueError(
            f"linear_qk_norm_rope: x, weight and bias must be bfloat16, got {x.dtype}, {weight.dtype}"
            + ("" if bias is None else f", {bias.dtype}")
        )
    if x.dim() < 2 or weight.dim() != 2 or weight.shape[1] != x.shape[-1] or weight.shape[0] % 3:
        raise ValueError(
            f"linear_qk_norm_rope: expected x [..., K] and weight [3 * N, K], got {tuple(x.shape)} and "
            f"{tuple(weight.shape)}"
        )
    if x.shape[-1] == 0:
        raise ValueError(f"linear_qk_norm_rope: K = 0 (x {tuple(x.shape)}): there is nothing to project")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise ValueError(f"linear_qk_norm_rope: bias must be [{weight.shape[0]}], got {tuple(bias.shape)}")
    if weight.device != x.device or (bias is not None and bias.device != x.device):
        raise ValueError("linear_qk_norm_rope: x, weight and bias must be on one device")
    # The norm + RoPE checks on a one-row stand-in of the projection's output (same device, dtype and [T, 3 * N]
    # shape, unit channel stride), so a bad gamma or table raises before the GEMM.
    T = x.numel() // x.shape[-1]
    qkv_like = x.new_empty((1, weight.shape[0])).expand(T, weight.shape[0])
    qk_rmsnorm_rope_across_heads_check(qkv_like, gamma_q, gamma_k, freqs_cos, freqs_sin, eps)
    # Rows are taken batch-major (row t has position t % S), so an x with a sequence axis must have it second to last:
    # a sequence-major [S, B, K] input would pass the row-count check and get the wrong RoPE positions.
    if x.dim() >= 3 and x.shape[-2] != freqs_cos.shape[1]:
        raise ValueError(
            f"linear_qk_norm_rope: x.shape[-2] must be the sequence length S = {freqs_cos.shape[1]} (x is [..., S, K], "
            f"batch-major), got x {tuple(x.shape)}"
        )


@torch.library.custom_op("primus_turbo::linear_qk_norm_rope_proj", mutates_args=(), device_types="cuda")
def linear_qk_norm_rope_proj(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    """``x @ weight.T + bias`` by ``F.linear``: the bias is added in the GEMM's epilogue, so the output holds it."""
    return F.linear(x, weight, bias)


@linear_qk_norm_rope_proj.register_fake
def _proj_fake(x, weight, bias):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))
