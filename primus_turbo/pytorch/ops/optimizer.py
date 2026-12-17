###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional

import torch

from primus_turbo.pytorch.kernels.optimizer.flat_adamw_impl import flat_adamw_impl

__all__ = ["flat_adamw_"]


def flat_adamw_(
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
    grad_scale: Optional[torch.Tensor] = None,
    found_inf: Optional[torch.Tensor] = None,
) -> None:
    """One fused AdamW step over a flat fp32 shard, in place (eager; no autograd).

    Updates ``master_fp32``, ``exp_avg`` and ``exp_avg_sq`` and writes the bf16 rounding (round to nearest even) of the
    updated ``master_fp32`` to ``out_bf16``, in one pass: 28 bytes per element (fp32 master, both moments, a bf16
    gradient in; the same three fp32 tensors and a bf16 copy out) instead of the 40 of a bf16 -> fp32 gradient cast, the
    fp32 AdamW and an fp32 -> bf16 cast. ``out_bf16`` is typically the rank's chunk of the buffer an all-gather fills,
    so the gather can start right after this call.

    The arithmetic is torch's fused AdamW (``torch._fused_adamw_`` on fp32 tensors, ``amsgrad=False``,
    ``maximize=False``), operation for operation, with ``grad_bf16`` read as fp32: the results equal those of
    ``torch._fused_adamw_`` on ``grad_bf16.float()`` followed by ``master_fp32.to(torch.bfloat16)``.

    Args:
        master_fp32, exp_avg, exp_avg_sq: contiguous float32, updated in place.
        grad_bf16: contiguous bfloat16 gradient of the shard, read only. Unlike ``torch._fused_adamw_`` the op does not
            write ``grad / grad_scale`` back into the gradient.
        out_bf16: contiguous bfloat16, written. A view into a larger buffer is fine as long as it lies inside its storage.
        step: float32 device scalar, the step count of this update (already incremented: torch's kernel reads the count
            the same way). Not modified.
        lr, beta1, beta2, eps, weight_decay: AdamW hyper-parameters (decoupled weight decay, as ``torch.optim.AdamW``).
            They are rounded to float32 as torch's kernel does.
        grad_scale: optional float32 device scalar: the gradient is divided by it (a folded clip, or AMP scaling).
        found_inf: optional float32 device scalar: when it equals 1 the call changes nothing (a dropped step): the master,
            the moments and ``out_bf16`` all keep what they held, so a gather buffer used as ``out_bf16`` still carries the
            previous step's copy.

    ``lr`` and the other hyper-parameters are host floats, passed to the kernel as launch arguments: a CUDA graph that
    captures the call replays the values it was captured with, so a changing learning rate needs a call outside the
    graph or one capture per value. ``step``, ``grad_scale`` and ``found_inf`` are read on the device at replay.

    All operands have the same number of elements and live on one CUDA device; ``master_fp32``, ``exp_avg``,
    ``exp_avg_sq``, ``grad_bf16`` and ``out_bf16`` do not overlap each other or ``step``, ``grad_scale`` and
    ``found_inf``. Anything else raises ``ValueError``.
    """
    flat_adamw_impl(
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
