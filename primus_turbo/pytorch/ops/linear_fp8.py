###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Sequence

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig
from primus_turbo.pytorch.kernels.gemm.linear_fp8_impl import (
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
    dgrad_nt: bool = False,
    plain_scaled_casts: bool = False,
) -> torch.Tensor:
    """``x @ weight.T + bias`` with tensorwise FP8 GEMMs, as one operator whose output an activation-checkpoint
    policy can keep (``LINEAR_FP8_KEPT_OPS``).

    Args:
        x: ``[..., K]``, bfloat16 or float16.
        weight: ``[N, K]``, ``x``'s dtype.
        bias: ``[N]`` or None, ``x``'s dtype. It is added inside the operator, after the GEMM, in ``x``'s dtype, so
            the kept output is the linear's output.
        config: TENSORWISE granularity with the DYNAMIC strategy and FP32 scales (the default). ``format`` gives the
            forward operands' FP8 dtype and the output gradient's (E4M3, E5M2, or HYBRID: E4M3 forward, E5M2
            gradient). ``default_backend`` is the backend every GEMM tries first (hipBLASLt when unset), as for
            ``gemm_fp8``.
        scales: ``(scale_x, scale_w, scale_grad)``, each None or a one-element float32 tensor on ``x``'s device. An
            operand with a scale is cast with it (``quantize_fp8(scale=)``: no amax pass; values beyond the FP8 range
            saturate); one without is cast dynamically. For a caller that keeps scales across steps (delayed
            scaling): measuring and storing them is the caller's, and the operator returns none, since a returned
            scale would be an output of a kept operator that nothing else reads. None: every operand dynamic.
        dgrad_nt: run the input-gradient GEMM as NT against a transpose of the FP8 weight made in the backward
            (default: NN). The weight-gradient GEMM is TN either way.
        plain_scaled_casts: write the backward's scaled casts as plain tensor ops (the same bytes), which Inductor
            can fuse into the kernels that produce the operands under ``torch.compile``. The forward's casts run
            inside the operator and are not affected.

    Returns:
        ``[..., N]`` in ``x``'s dtype.

    The backward casts ``x`` and ``weight`` again (with the forward's scales) rather than saving FP8 copies: a kept
    operator does not run in the recompute. It saves ``x`` and ``weight`` in their own dtype.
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
        bool(dgrad_nt),
        bool(plain_scaled_casts),
    )
