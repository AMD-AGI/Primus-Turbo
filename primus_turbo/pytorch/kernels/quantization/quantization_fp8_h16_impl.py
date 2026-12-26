###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The pack of the tensorwise FP8 forward with an MXFP4 H16 backward (``Float8QuantConfig`` TENSORWISE with an ``E2M1_X2``
``dgrad_format`` / ``wgrad_format``; the "h16_all" backward recipe): an operand ``x [R, C]`` is packed twice, as its
FP8 row pack, which the forward GEMM reads, and as its MXFP4 column pack on the 16-point Hadamard, which the backward reads
(the activation's for the weight gradient, the weight's for the data gradient; ``gemm_mxfp4_h16_bwd_impl``)::

    x_fp8 [R, C] e4m3 = cast(x, scale)            tensorwise: one scale for the tensor, ``scale_inv = amax / 448``
    x_col [C, R/2], x_col_s [C, R/32]             = pack4(x^T): H16 along R, 1x32 blocks, E8M0, round to nearest

``quantize_fp8_mxfp4_h16_dual_impl`` is one functional custom op with two ways to find the scale:

  - ``delayed=False``: the scale is the tensor's own, found as the dynamic ``gemm_fp8`` finds it (``quantize_fp8``
    TENSORWISE, which computes ``1 / (448 / amax)``). The row pack is that cast and the column pack is
    ``flydsl_quant_mxfp4_h16_col``: today's bits, from two kernels.
  - ``delayed=True``: ``scale_inv`` is the scale an earlier call left (``primed``), or, for an operand that has none yet
    (``primed=False``), the tensor's own ``amax.float().clamp(min=1e-12) / 448`` measured first. One fused kernel
    (``flydsl_quant_fp8_mxfp4_dual_delayed``) casts with that scale, writes the column pack and reduces this tensor's amax,
    and the op returns the scale it used and the next one (``amax.float().clamp(min=1e-12) / 448`` again).

The op writes nothing it was given: the caller stores the next scale. ``delayed=True`` is update-on-use, the protocol of the
fused kernel (the scale an earlier call left in, the next one out); it is not the protocol of ``DelayedScaling`` (a scale in,
an amax raised in place, a scale found once per ``step()``), so a caller that keeps its scales in a ``DelayedScalingState``
casts and packs the column with the two kernels one after the other until the op takes that protocol. The packers load when
the op first runs: importing this module loads no FlyDSL kernel, and no environment variable selects one.
"""

from typing import Optional, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import float4_e2m1fn_x2, float8_e4m3
from primus_turbo.pytorch.kernels.quantization.quantization_impl import (
    quantize_fp8_tensorwise_pad_impl,
)

__all__ = [
    "FP8_H16_COL_ALIGN",
    "FP8_H16_ROW_ALIGN",
    "fp8_h16_dual_shape_error",
    "fp8_h16_operands_error",
    "quantize_fp8_mxfp4_h16_dual_impl",
]

#: Rows of an operand must be a multiple of this (the fused kernel's tiling).
FP8_H16_ROW_ALIGN = 128
#: Columns of an operand must be a multiple of this (the fused kernel's tile width).
FP8_H16_COL_ALIGN = 256


def fp8_h16_dual_shape_error(
    x: torch.Tensor, scale_inv: Optional[torch.Tensor] = None, delayed: bool = False
) -> Optional[str]:
    """Why ``x [R, C]`` (and the scale of a delayed call) do not fit ``quantize_fp8_mxfp4_h16_dual_impl``, or None."""
    if x.ndim != 2:
        return f"x must be 2D [R, C], got {x.ndim}D"
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        return f"x must be a contiguous bf16 tensor, got {x.dtype} (contiguous: {x.is_contiguous()})"
    r, c = x.shape
    if r % FP8_H16_ROW_ALIGN or c % FP8_H16_COL_ALIGN:
        return (
            f"R must be a multiple of {FP8_H16_ROW_ALIGN} and C of {FP8_H16_COL_ALIGN} (the fused packer's tiles), "
            f"got R={r} C={c}"
        )
    if delayed != (scale_inv is not None):
        return f"scale_inv is given with delayed=True and only then, got delayed={delayed} and scale_inv={scale_inv!r}"
    if scale_inv is not None and (
        scale_inv.numel() != 1 or scale_inv.dtype != torch.float32 or scale_inv.device != x.device
    ):
        return (
            "scale_inv must be a one-element float32 tensor on x's device, got "
            f"shape={tuple(scale_inv.shape)}, dtype={scale_inv.dtype}, device={scale_inv.device}"
        )
    return None


def fp8_h16_operands_error(x: torch.Tensor, w: torch.Tensor) -> Optional[str]:
    """Why ``x [M, K]`` and ``w [N, K]`` do not fit the tensorwise FP8 forward with the H16 MXFP4 backward, or None: bf16
    on one device, ``K`` equal, ``N`` and ``K`` multiples of 256 (the packers' tiles and the backward GEMMs'); ``M`` may be
    anything positive (it is zero-padded to 256 rows)."""
    if x.ndim != 2 or w.ndim != 2:
        return f"expected 2D x [M, K] and w [N, K], got {x.ndim}D and {w.ndim}D"
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        return f"operands must be bf16, got x={x.dtype} and w={w.dtype}"
    if x.device != w.device:
        return f"operands must share one device, got x on {x.device} and w on {w.device}"
    if x.shape[1] != w.shape[1]:
        return f"K mismatch: x is {tuple(x.shape)} and w is {tuple(w.shape)} (expected [N, K])"
    m, k = x.shape
    n = w.shape[0]
    if m <= 0:
        return f"M must be positive, got M={m}"
    if n % FP8_H16_COL_ALIGN or k % FP8_H16_COL_ALIGN:
        return (
            f"N and K must be multiples of {FP8_H16_COL_ALIGN} (the packers' and the backward GEMMs' tiles), "
            f"got N={n} K={k}"
        )
    return None


def _check(x: torch.Tensor, scale_inv: Optional[torch.Tensor], delayed: bool) -> None:
    err = fp8_h16_dual_shape_error(x, scale_inv, delayed)
    if err is not None:
        raise ValueError(f"FP8 + MXFP4 H16 pack (Float8QuantConfig TENSORWISE, E2M1_X2 backward): {err}")


def _scale_inv_from_amax(amax: torch.Tensor) -> torch.Tensor:
    """``amax`` -> ``scale_inv`` of the delayed recipe: ``amax.float().clamp(min=1e-12) / 448``, the arithmetic of
    ``flydsl_quant_fp8_mxfp4_dual_delayed``. It is not the dynamic cast's ``1 / (448 / amax)``
    (``quantize_fp8_tensorwise``), which is not the same float in general.

    ``.float()`` before the divide is load-bearing: the ``amax()`` of a bf16 tensor is bf16, so dividing first would round
    the quotient to bf16's 8 significant bits and move the scale of the whole tensor (many FP8 codes flip).

    448 is the E4M3 maximum, the ``_FP8_SAT`` of the fused kernel (this path is gfx950 only, ``is_gfx950_device``): the
    literal keeps this scale bit-identical to the kernel's own."""
    return amax.float().clamp(min=1e-12) / 448.0


def _fp8_h16_dual(
    x: torch.Tensor, scale_inv: Optional[torch.Tensor], primed: bool, delayed: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _check(x, scale_inv, delayed)
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    fp4, fp8 = float4_e2m1fn_x2, float8_e4m3
    if not delayed:
        x_fp8, used = quantize_fp8_tensorwise_pad_impl(x, fp8, k_align=1)
        col, col_s = h16.flydsl_quant_mxfp4_h16_col(x, fp4)
        return (
            x_fp8,
            used,
            col.view(torch.uint8),
            col_s.view(torch.uint8),
            x.new_empty((0,), dtype=torch.float32),
        )
    # The kernel reads the scale it casts with and reduces this tensor's amax into the next one; ``used`` is the scale
    # that applied, which the op returns (a copy: an op does not return its input).
    used = scale_inv.clone() if primed else _scale_inv_from_amax(x.abs().amax())
    x_fp8, col, col_s, nxt = h16.flydsl_quant_fp8_mxfp4_dual_delayed(x, fp4, fp8, used.reshape(1))
    return x_fp8, used.reshape(()), col.view(torch.uint8), col_s.view(torch.uint8), nxt.reshape(())


@torch.library.custom_op(
    "primus_turbo::quantize_fp8_mxfp4_h16_dual_impl", mutates_args=(), device_types="cuda"
)
def quantize_fp8_mxfp4_h16_dual_impl(
    x: torch.Tensor, scale_inv: Optional[torch.Tensor], primed: bool, delayed: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x [R, C]`` (bf16) -> ``(x_fp8, used_scale_inv, x_col, x_col_s, next_scale_inv)`` (module docstring).

    ``x_fp8 [R, C]`` is E4M3; ``used_scale_inv`` is the 0-d float32 ``scale_inv`` the cast used, which the GEMM needs for
    the dequantization; ``x_col [C, R/2]`` and ``x_col_s [C, R/32]`` are the uint8 bytes of the MXFP4 column pack and its
    E8M0 scales. ``delayed=True`` takes the ``scale_inv`` of an earlier call (``primed``) or measures one first (not
    ``primed``; ``scale_inv`` is then not read) and returns ``next_scale_inv``, this tensor's
    ``amax.float().clamp(min=1e-12) / 448``, as a 0-d float32 tensor for the caller to store; ``delayed=False`` takes no
    ``scale_inv`` and returns an empty ``next_scale_inv``.
    ``R`` a multiple of 128, ``C`` of 256."""
    return _fp8_h16_dual(x, scale_inv, primed, delayed)


@quantize_fp8_mxfp4_h16_dual_impl.register_fake
def _quantize_fp8_mxfp4_h16_dual_impl_fake(
    x: torch.Tensor, scale_inv: Optional[torch.Tensor], primed: bool, delayed: bool
):
    _check(x, scale_inv, delayed)
    r, c = x.shape
    return (
        x.new_empty((r, c), dtype=float8_e4m3),
        x.new_empty((), dtype=torch.float32),
        x.new_empty((c, r // 2), dtype=torch.uint8),
        x.new_empty((c, r // 32), dtype=torch.uint8),
        x.new_empty(() if delayed else (0,), dtype=torch.float32),
    )
