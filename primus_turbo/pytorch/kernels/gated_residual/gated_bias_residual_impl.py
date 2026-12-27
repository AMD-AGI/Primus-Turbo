###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch helpers, the ``torch.library`` operator ``primus_turbo::gated_bias_residual_bwd`` (with a fake implementation, so
torch.compile traces through it) and the operand checks of ``gated_bias_residual``. See ``primus_turbo.pytorch.ops.gated_residual``."""

from typing import Optional, Tuple

import torch
import triton

from primus_turbo.triton.gated_residual.gated_bias_residual_bwd_kernel import (
    gated_bias_residual_bwd_kernel,
)
from primus_turbo.triton.reduce.colsum_kernel import colsum_kernel, sample_colsum_kernel

__all__ = [
    "gated_bias_residual_shape_error",
    "gated_bias_residual_bwd_operand_error",
    "gated_bias_residual_bwd",
]

# Tuned launch defaults of the backward (rows per tile, columns per program, warps, slices of the sequence, pipeline stages): one
# program per (batch element, slice of the sequence, column strip).
BLOCK_S = 64
BLOCK_C = 128
NUM_WARPS = 4
NS = 1
NUM_STAGES = 2
# Finishing column sum of the per-sample bias partials, over the batch.
_FINISH_BLOCK_R = 32
_FINISH_BLOCK_C = 64


def gated_bias_residual_shape_error(
    resid: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    split: Optional[int] = None,
    resid2: Optional[torch.Tensor] = None,
) -> Optional[str]:
    """Why ``gated_bias_residual`` does not take these operands (``None``: it takes them).

    ``resid`` and ``y`` are bf16 CUDA ``[B, S, H]`` tensors (``y`` contiguous), ``gate`` a ``[B, H]`` (or ``[B, 1, H]``) tensor with unit
    column stride, ``bias`` an optional ``[H]`` tensor, ``split`` an optional position ``0 < split < S`` along the sequence, all
    on one CUDA device. With ``resid2`` (needs ``split``) the residual is two bf16 CUDA parts, ``resid`` ``[B, split, H]`` and
    ``resid2`` ``[B, S - split, H]``."""
    if resid2 is not None:
        return _pair_shape_error(resid, resid2, y, gate, bias, split)
    for name, t in (("resid", resid), ("y", y)):
        if t.dim() != 3:
            return f"{name} must be a [B, S, H] tensor, got shape {tuple(t.shape)}"
        if t.dtype != torch.bfloat16:
            return f"{name} must be bf16, got {t.dtype}"
    if resid.shape != y.shape:
        return f"resid {tuple(resid.shape)} and y {tuple(y.shape)} must have the same shape"
    if resid.device != y.device:
        return f"resid is on {resid.device} but y is on {y.device}"
    if not y.is_contiguous():
        return "y must be contiguous"
    batch, _, hidden = y.shape
    if gate.dim() == 3 and gate.shape[1] == 1:
        gate = gate[:, 0]
    if gate.dim() != 2 or tuple(gate.shape) != (batch, hidden):
        return f"gate must be a [B, H] = [{batch}, {hidden}] tensor (or [B, 1, H]), got shape {tuple(gate.shape)}"
    if gate.dtype not in (torch.bfloat16, torch.float32):
        return f"gate must be bf16 or fp32, got {gate.dtype}"
    if gate.stride(1) != 1:
        return "gate must have unit stride along H"
    if gate.device != y.device:
        return f"gate is on {gate.device} but y is on {y.device}"
    if bias is not None:
        if tuple(bias.shape) != (hidden,):
            return f"bias must have shape ({hidden},), got {tuple(bias.shape)}"
        if bias.dtype not in (torch.bfloat16, torch.float32):
            return f"bias must be bf16 or fp32, got {bias.dtype}"
        if bias.device != y.device:
            return f"bias is on {bias.device} but y is on {y.device}"
    if split is not None and (
        isinstance(split, bool) or not isinstance(split, int) or not 0 < split < y.shape[1]
    ):
        return f"split must be an int with 0 < split < S = {y.shape[1]}, got {split!r}"
    for name, t in (("resid", resid), ("y", y), ("gate", gate), ("bias", bias)):
        if t is not None and not t.is_cuda:
            return f"{name} must be a CUDA tensor, got device {t.device}"
    return None


def _pair_shape_error(resid, resid2, y, gate, bias, split) -> Optional[str]:
    """``gated_bias_residual_shape_error`` for a residual given as two parts: the parts' shapes and dtype (a part may be a view),
    the checks of the whole case (``y`` standing in for the whole residual), then the parts' device."""
    if split is None:
        return "resid2 (the second part of the residual) needs split"
    if y.dim() == 3 and not isinstance(split, bool) and isinstance(split, int) and 0 < split < y.shape[1]:
        batch, seq, hidden = y.shape
        for name, t, rows in (("resid", resid, split), ("resid2", resid2, seq - split)):
            if tuple(t.shape) != (batch, rows, hidden):
                return f"{name} must be [B, {rows}, H] = [{batch}, {rows}, {hidden}] for split {split}, got shape {tuple(t.shape)}"
            if t.dtype != torch.bfloat16:
                return f"{name} must be bf16, got {t.dtype}"
    error = gated_bias_residual_shape_error(y, y, gate, bias, split)
    if error is not None:
        return error
    for name, t in (("resid", resid), ("resid2", resid2)):
        if t.device != y.device:
            return f"{name} is on {t.device} but y is on {y.device}"
    return None


def gated_bias_residual_bwd_operand_error(
    dy0: torch.Tensor,
    dy1: Optional[torch.Tensor],
    y: torch.Tensor,
    gate: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> Optional[str]:
    """Why the registered op ``primus_turbo::gated_bias_residual_bwd`` does not take these operands (``None``: it takes them).

    The op body and its fake both call it (metadata only). ``y`` is a bf16 ``[B, S, H]`` tensor; the output gradient is bf16, whole
    (``dy0`` ``[B, S, H]``, ``dy1`` ``None``) or in two pieces along the sequence (``dy0`` ``[B, T, H]``, ``dy1`` ``[B, S - T, H]``);
    ``gate`` is a bf16 or fp32 ``[B, H]`` (or ``[B, 1, H]``) tensor with unit stride along H; ``bias`` is an optional bf16 or fp32
    ``[H]`` tensor; every tensor is on ``y``'s device. The op itself is registered for CUDA tensors only, so the dispatcher refuses
    other devices."""
    if y.dim() != 3:
        return f"y must be a [B, S, H] tensor, got shape {tuple(y.shape)}"
    if y.dtype != torch.bfloat16:
        return f"y must be bf16, got {y.dtype}"
    batch, seq, hidden = y.shape
    for name, dy in (("dy0", dy0), ("dy1", dy1)):
        if dy is not None and dy.dtype != torch.bfloat16:
            return f"{name} must be bf16, got {dy.dtype}"
    if dy1 is not None:
        ok = (
            dy0.dim() == dy1.dim() == 3
            and dy0.shape[0] == dy1.shape[0] == batch
            and dy0.shape[2] == dy1.shape[2] == hidden
        )
        if not ok or dy0.shape[1] + dy1.shape[1] != seq:
            return (
                f"the two output gradients {tuple(dy0.shape)} and {tuple(dy1.shape)} must split "
                f"y {tuple(y.shape)} along the sequence"
            )
    elif dy0.shape != y.shape:
        return f"dy {tuple(dy0.shape)} must have y's shape {tuple(y.shape)}"
    if gate.dim() == 3 and gate.shape[1] == 1:
        gate = gate[:, 0]
    if gate.dim() != 2 or tuple(gate.shape) != (batch, hidden):
        return f"gate must be a [B, H] = [{batch}, {hidden}] tensor (or [B, 1, H]), got shape {tuple(gate.shape)}"
    if gate.dtype not in (torch.bfloat16, torch.float32):
        return f"gate must be bf16 or fp32, got {gate.dtype}"
    if gate.stride(1) != 1:
        return "gate must have unit stride along H"
    if bias is not None:
        if tuple(bias.shape) != (hidden,):
            return f"bias must have shape ({hidden},), got {tuple(bias.shape)}"
        if bias.dtype not in (torch.bfloat16, torch.float32):
            return f"bias must be bf16 or fp32, got {bias.dtype}"
    for name, t in (("dy0", dy0), ("dy1", dy1), ("gate", gate), ("bias", bias)):
        if t is not None and t.device != y.device:
            return f"{name} is on {t.device} but y is on {y.device}"
    return None


def _as_b_h(gate: torch.Tensor, batch: int, hidden: int) -> torch.Tensor:
    return gate.reshape(batch, hidden) if gate.dim() == 3 else gate


@torch.library.custom_op("primus_turbo::gated_bias_residual_bwd", mutates_args=(), device_types="cuda")
def gated_bias_residual_bwd(
    dy0: torch.Tensor,
    dy1: Optional[torch.Tensor],
    y: torch.Tensor,
    gate: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of ``out = resid + gate[:, None] * (y + bias)`` for an output gradient ``dy`` given whole (``dy0`` ``[B, S, H]``,
    ``dy1`` ``None``) or as two pieces along the sequence (``dy0`` ``[B, T, H]``, ``dy1`` ``[B, S - T, H]``).

    Returns ``(g, dgate, dbias)``: ``g = gate * dy`` ``[B, S, H]`` bf16 (the gradient of ``y``), ``dgate = sum_s dy * (y + bias)``
    ``[B, H]`` in ``gate``'s dtype, and ``dbias = sum_{b, s} gate * dy`` ``[H]`` in ``bias``'s dtype (empty without a bias). The sums run in fp32,
    in a fixed order. The residual's gradient is ``dy`` itself and is not formed here."""
    error = gated_bias_residual_bwd_operand_error(dy0, dy1, y, gate, bias)
    if error is not None:
        raise ValueError(f"gated_bias_residual_bwd: {error}")
    batch, seq, hidden = y.shape
    two_pieces = dy1 is not None
    split = dy0.shape[1] if two_pieces else 0
    gate2 = _as_b_h(gate, batch, hidden)
    if bias is not None:
        # the kernel reads the bias as Bias + column: a strided view of an [H] tensor would be read wrongly
        bias = bias.contiguous()
    dy0 = dy0.contiguous()
    dy1 = dy1.contiguous() if two_pieces else dy0
    y = y.contiguous()
    g = torch.empty_like(y)
    ns = max(1, min(NS, seq))  # slices of the sequence, one program each
    has_bias = bias is not None
    # NS == 1: the kernel writes the final gate gradient; NS > 1: fp32 per-slice partials, finished below in a fixed order
    dgate = torch.empty((batch, hidden), dtype=gate.dtype, device=y.device)
    dgate_p = dgate if ns == 1 else torch.empty((batch, ns, hidden), dtype=torch.float32, device=y.device)
    dbias_p = torch.empty((batch * ns, hidden) if has_bias else (1,), dtype=torch.float32, device=y.device)
    gated_bias_residual_bwd_kernel[(batch, ns, triton.cdiv(hidden, BLOCK_C))](
        dy0,
        dy1,
        y,
        gate2,
        bias if has_bias else y,
        g,
        dgate_p,
        dbias_p,
        seq,
        split,
        hidden,
        gate2.stride(0),
        ns,
        BLOCK_S=BLOCK_S,
        BLOCK_C=BLOCK_C,
        HAS_BIAS=has_bias,
        SPLIT=two_pieces,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )
    if ns > 1:
        sample_colsum_kernel[(batch, triton.cdiv(hidden, _FINISH_BLOCK_C))](
            dgate_p,
            dgate,
            ns,
            hidden,
            BLOCK_P=triton.next_power_of_2(ns),
            BLOCK_C=_FINISH_BLOCK_C,
            num_warps=4,
        )
    if has_bias:
        dbias = torch.empty((hidden,), dtype=bias.dtype, device=y.device)
        colsum_kernel[(triton.cdiv(hidden, _FINISH_BLOCK_C),)](
            dbias_p,
            dbias,
            batch * ns,
            hidden,
            BLOCK_R=_FINISH_BLOCK_R,
            BLOCK_C=_FINISH_BLOCK_C,
            num_warps=4,
        )
    else:
        dbias = torch.empty((0,), dtype=y.dtype, device=y.device)
    return g, dgate, dbias


@gated_bias_residual_bwd.register_fake
def _gated_bias_residual_bwd_fake(dy0, dy1, y, gate, bias):
    error = gated_bias_residual_bwd_operand_error(dy0, dy1, y, gate, bias)
    if error is not None:
        raise ValueError(f"gated_bias_residual_bwd: {error}")
    batch, _, hidden = y.shape
    return (
        y.new_empty(y.shape),
        y.new_empty((batch, hidden), dtype=gate.dtype),
        y.new_empty(
            (hidden,) if bias is not None else (0,), dtype=bias.dtype if bias is not None else y.dtype
        ),
    )
