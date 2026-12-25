###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Operator behind ``primus_turbo.pytorch.ops.flat_adamw_``: one fused AdamW step over a flat fp32 shard, with the
bf16 gradient read and the bf16 rounding of the updated weights written in the same pass (the HIP kernel is
``csrc/kernels/optimizer/flat_adamw.cu``)."""

import math
from typing import Optional

import torch

_FLOAT_OPERANDS = ("master_fp32", "exp_avg", "exp_avg_sq")
_BF16_OPERANDS = ("grad_bf16", "out_bf16")


def _span(t: torch.Tensor):
    """The byte range [start, end) of a contiguous tensor."""
    start = t.data_ptr()
    return start, start + t.numel() * t.element_size()


def check_flat_adamw_operands(
    master_fp32: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    grad_bf16: torch.Tensor,
    out_bf16: torch.Tensor,
    step: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    grad_scale: Optional[torch.Tensor],
    found_inf: Optional[torch.Tensor],
    *,
    real: bool,
) -> None:
    """Refuse an operand the kernel cannot take. ``real`` is False for the registered fake: tensors without memory (meta,
    fake) have no device pointer to compare, so the checks that need one (CUDA tensors, no overlap) are skipped."""
    operands = {
        "master_fp32": master_fp32,
        "exp_avg": exp_avg,
        "exp_avg_sq": exp_avg_sq,
        "grad_bf16": grad_bf16,
        "out_bf16": out_bf16,
    }
    for name in _FLOAT_OPERANDS:
        if operands[name].dtype != torch.float32:
            raise ValueError(f"{name} must be float32, got {operands[name].dtype}")
    for name in _BF16_OPERANDS:
        if operands[name].dtype != torch.bfloat16:
            raise ValueError(f"{name} must be bfloat16, got {operands[name].dtype}")
    for name, t in operands.items():
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if t.device != master_fp32.device:
            raise ValueError(f"{name} is on {t.device}, master_fp32 on {master_fp32.device}")
        if t.numel() != master_fp32.numel():
            raise ValueError(
                f"{name} has {t.numel()} elements, master_fp32 has {master_fp32.numel()}: every operand covers the "
                f"same shard"
            )
    if real and not master_fp32.is_cuda:
        raise ValueError(f"the operands must be CUDA tensors, got {master_fp32.device}")
    scalars = {"step": step, "grad_scale": grad_scale, "found_inf": found_inf}
    for name, t in scalars.items():
        if t is None:
            continue
        if t.dtype != torch.float32 or t.numel() != 1:
            raise ValueError(
                f"{name} must be a float32 tensor with one element, got {t.dtype} {tuple(t.shape)}"
            )
        if t.device != master_fp32.device:
            raise ValueError(f"{name} is on {t.device}, master_fp32 on {master_fp32.device}")
    # out_bf16 is a chunk (a view) of the buffer an all-gather fills: the view must lie inside the storage it came from
    storage_elems = out_bf16.untyped_storage().nbytes() // out_bf16.element_size()
    if out_bf16.storage_offset() + out_bf16.numel() > storage_elems:
        raise ValueError(
            f"out_bf16 (offset {out_bf16.storage_offset()}, {out_bf16.numel()} elements) does not lie inside its "
            f"storage of {storage_elems} elements"
        )
    if real:
        spans = {name: _span(t) for name, t in operands.items() if t.numel() > 0}
        names = list(spans)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                if spans[a][0] < spans[b][1] and spans[b][0] < spans[a][1]:
                    raise ValueError(f"{a} and {b} overlap in memory")
        # the scalars are read while the shard is written: none of them may lie inside an operand
        for name, t in scalars.items():
            if t is None:
                continue
            lo, hi = _span(t)
            for other, (other_lo, other_hi) in spans.items():
                if lo < other_hi and other_lo < hi:
                    raise ValueError(f"{name} and {other} overlap in memory")
    if not (math.isfinite(lr) and lr >= 0):
        raise ValueError(f"lr must be finite and non-negative, got {lr}")
    if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError(f"beta1 and beta2 must be in [0, 1), got ({beta1}, {beta2})")
    if not (math.isfinite(eps) and eps >= 0):
        raise ValueError(f"eps must be finite and non-negative, got {eps}")
    if not (math.isfinite(weight_decay) and weight_decay >= 0):
        raise ValueError(f"weight_decay must be finite and non-negative, got {weight_decay}")


@torch.library.custom_op(
    "primus_turbo::flat_adamw_impl",
    mutates_args=("master_fp32", "exp_avg", "exp_avg_sq", "out_bf16"),
    device_types="cuda",
)
def flat_adamw_impl(
    master_fp32: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    grad_bf16: torch.Tensor,
    out_bf16: torch.Tensor,
    step: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    grad_scale: Optional[torch.Tensor],
    found_inf: Optional[torch.Tensor],
) -> None:
    check_flat_adamw_operands(
        master_fp32,
        exp_avg,
        exp_avg_sq,
        grad_bf16,
        out_bf16,
        step,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        grad_scale,
        found_inf,
        real=True,
    )
    torch.ops.primus_turbo_cpp_extension.flat_adamw(
        master_fp32,
        exp_avg,
        exp_avg_sq,
        grad_bf16,
        out_bf16,
        step,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        grad_scale,
        found_inf,
    )


@flat_adamw_impl.register_fake
def _flat_adamw_impl_fake(
    master_fp32,
    exp_avg,
    exp_avg_sq,
    grad_bf16,
    out_bf16,
    step,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    grad_scale,
    found_inf,
):
    check_flat_adamw_operands(
        master_fp32,
        exp_avg,
        exp_avg_sq,
        grad_bf16,
        out_bf16,
        step,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        grad_scale,
        found_inf,
        real=False,
    )
    return None
