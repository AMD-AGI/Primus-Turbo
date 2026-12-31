###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Sequence, Tuple

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig
from primus_turbo.pytorch.kernels.gemm.linear_fp8_impl import (
    linear_fp8_backward_layouts,
    linear_fp8_check,
    linear_fp8_impl,
)
from primus_turbo.pytorch.ops.utils import _get_fp8_dtype

__all__ = ["linear_fp8", "LINEAR_FP8_KEPT_OPS"]

# Keep list for selective activation checkpointing: ``linear_fp8``'s operator in torch's ``namespace::name`` form. A
# policy that keeps its output (the linear's output, bias included) recomputes none of the linear's casts or its GEMM.
LINEAR_FP8_KEPT_OPS = ("primus_turbo::linear_fp8_impl",)


def linear_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    config: Optional[Float8QuantConfig] = None,
    *,
    scales: Optional[Sequence[Optional[torch.Tensor]]] = None,
    plain_scaled_casts: bool = False,
    backward_layouts: Optional[Tuple[str, str]] = None,
) -> torch.Tensor:
    """``x @ weight.T + bias`` with tensorwise FP8 GEMMs, as one operator whose output an activation-checkpoint
    policy can keep (``LINEAR_FP8_KEPT_OPS``).

    It is meant for a linear in such a keep list. It saves ``x`` and ``weight`` in their own dtype, not FP8, casts
    both again in every backward, and has no fused weight-gradient accumulation (``fuse_bgrad_accum_pattern``). A
    linear that is not kept is better served by ``gemm_fp8`` (which saves the FP8 operands) or the ``Float8Linear``
    module.

    Args:
        x: ``[..., K]``, bfloat16 or float16.
        weight: ``[N, K]``, ``x``'s dtype.
        bias: ``[N]`` or None, ``x``'s dtype. It is added inside the operator, after the GEMM, in ``x``'s dtype, so
            the kept output is the linear's output.
        config: TENSORWISE granularity with the DYNAMIC strategy and FP32 scales (the default). Any other
            granularity or strategy raises, a delayed-scaling one included: stored scales come through ``scales``
            instead. ``format`` gives the forward operands' FP8 dtype and the output
            gradient's (E4M3, E5M2, or HYBRID: E4M3 forward, E5M2 gradient). ``default_backend`` is the backend
            every GEMM tries first (hipBLASLt when unset), as for ``gemm_fp8``.
        scales: the low-level form of stored scales, ``(scale_x, scale_w, scale_grad)``, each None or a one-element
            float32 tensor on ``x``'s device. An operand with a scale is cast with it (``quantize_fp8(scale=)``: no
            amax pass; values beyond the FP8 range saturate); one without is cast dynamically. The operator keeps no
            scaling state: it records no amax and returns no scale (a returned scale would be an output of a kept
            operator that nothing else reads), so choosing, measuring and storing the scales is the caller's. The
            config's strategy stays DYNAMIC. None: every operand dynamic.
        plain_scaled_casts: write the backward's scaled casts (and the transposes of the NT layout) as plain tensor
            ops with the same bytes, which Inductor can fuse into the kernels that produce the operands under
            ``torch.compile``. The forward's casts run inside the operator and are not affected.
        backward_layouts: the layouts of the input-gradient GEMM (``"nn"`` or ``"nt"``) and of the weight-gradient
            GEMM (``"tn"`` or ``"nt"``), for a caller that has chosen its own, for example to keep the results or the
            speed of an existing linear. NT runs against transposed FP8 operands. Layouts are different kernels: the
            gradients may differ in rounding. None: ``gemm_fp8``'s layouts for this device.

    Returns:
        ``[..., N]`` in ``x``'s dtype.

    Without ``backward_layouts``, the backward GEMMs take ``gemm_fp8``'s layouts for this device (NT against
    transposed FP8 operands, or NN and TN); with the same scales the gradients are then those of ``gemm_fp8`` followed
    by the bias.
    """
    if config is None:
        config = Float8QuantConfig()
    if not config.tensorwise_scaling():
        raise ValueError(
            "linear_fp8 supports TENSORWISE granularity with the DYNAMIC strategy and FP32 scales only, got "
            f"granularity={config.granularity}, strategy={config.strategy}, scale_dtype={config.scale_dtype}"
        )
    scales = (None, None, None) if scales is None else tuple(scales)
    if len(scales) != 3:
        raise ValueError(
            f"linear_fp8: scales must be (scale_x, scale_w, scale_grad), got {len(scales)} entries"
        )
    grad_x_nt, grad_w_nt = linear_fp8_backward_layouts(backward_layouts)
    linear_fp8_check(x, weight, bias, scales)
    default_backend = (config.default_backend or BackendType.HIPBLASLT).value
    return linear_fp8_impl(
        x,
        weight,
        bias,
        *scales,
        _get_fp8_dtype(config.format, True),
        _get_fp8_dtype(config.format, False),
        default_backend,
        bool(plain_scaled_casts),
        grad_x_nt,
        grad_w_nt,
    )
