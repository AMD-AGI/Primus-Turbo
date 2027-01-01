###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The pack of the tensorwise FP8 forward with an MXFP4 H16 backward (``Float8QuantConfig`` TENSORWISE with an ``E2M1_X2``
``dgrad_format`` / ``wgrad_format``; the "h16_all" backward recipe): an operand ``x [R, C]`` is packed twice, as its
FP8 row pack, which the forward GEMM reads, and as its MXFP4 column pack on the 16-point Hadamard, which the backward reads
(the activation's for the weight gradient, the weight's for the data gradient; ``gemm_mxfp4_h16_bwd_impl``)::

    x_fp8 [R, C] e4m3 = cast(x, scale)            tensorwise: one scale for the tensor, ``scale_inv = 1 / scale``
    x_col [C, R/2], x_col_s [C, R/32]             = pack4(x^T): H16 along R, 1x32 blocks, E8M0, round to nearest

``quantize_fp8_mxfp4_h16_dual_impl`` is one custom op with the argument convention of ``quantize_fp8`` TENSORWISE in
``DelayedScaling`` (``quantize_fp8_tensorwise``: a scale in, the amax raised in place, ``scale_inv`` out), so a caller that
holds a ``DelayedScalingState`` hands it ``scale`` and ``amax`` as they are and no scale is kept in the op:

  - ``scale`` given (a ready operand): the cast multiplies by ``scale``. With ``pack_col`` one FlyDSL kernel reads ``x`` once and
    writes the row pack and the column pack; in the same launch each block raises ``amax`` with one atomic max (signed, on the
    abs bit patterns, so a NaN or an Inf lands in it) and one thread writes ``scale_inv = 1 / scale``, with the layout of the HIP
    cast of ``quantize_fp8`` (``quant_fp8_mxfp4_dual_amax_fold``). Without ``pack_col`` it is ``quantize_fp8`` TENSORWISE with ``amax_out``, as
    ``gemm_fp8`` casts an operand that needs no column pack.
  - ``scale`` None (an operand that is not ready, or a state that belongs to no recipe): the tensor's own scale, as the dynamic
    ``gemm_fp8`` finds it (``1 / (448 / amax)``); the row pack is that cast and the column pack is
    ``flydsl_quant_mxfp4_h16_col``: today's bits, from two kernels.
  - ``amax`` given: raised to the abs-max of ``x`` (before scaling) in every case, as the cast of ``quantize_fp8`` does; the
    buffer is never lowered, and its owner resets it to +0 (``DelayedScaling.step()``). It must start at +0 or above: the fused
    launch takes a signed max on the abs bit patterns, where the HIP cast takes an unsigned one, so the two differ only for a
    start with the sign bit set (the fused launch raises it, the HIP cast leaves it). None records nothing.

The FP8 codes of the fused path are the codes ``quantize_fp8(x, scale=scale)`` gives (the same multiply, the same saturation
to +-448, the same conversion) for every element but a NaN: both casts saturate a NaN, the HIP one to +448 (0x7e) and the FlyDSL
one to -448 (0xfe). That NaN reaches ``amax`` either way, and ``DelayedScaling.step()`` keeps the previous scale for a non-finite
amax. The column pack does not depend on the scale: it is the bytes of ``flydsl_quant_mxfp4_h16_col(x)``. Only ``amax`` is written. The packers load when the op first runs: importing this module
loads no FlyDSL kernel, and no environment variable selects one.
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


def _one_float(t: torch.Tensor, device: torch.device) -> bool:
    return t.numel() == 1 and t.dtype == torch.float32 and t.device == device and t.is_contiguous()


def fp8_h16_dual_shape_error(
    x: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    amax: Optional[torch.Tensor] = None,
    pack_col: bool = True,
) -> Optional[str]:
    """Why ``x [R, C]``, ``scale`` and ``amax`` do not fit ``quantize_fp8_mxfp4_h16_dual_impl``, or None."""
    if x.ndim != 2:
        return f"x must be 2D [R, C], got {x.ndim}D"
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        return f"x must be a contiguous bf16 tensor, got {x.dtype} (contiguous: {x.is_contiguous()})"
    r, c = x.shape
    if r <= 0 or c <= 0:
        return f"x must not be empty, got R={r} C={c}"
    if pack_col and (r % FP8_H16_ROW_ALIGN or c % FP8_H16_COL_ALIGN):
        return (
            f"R must be a multiple of {FP8_H16_ROW_ALIGN} and C of {FP8_H16_COL_ALIGN} (the column packer's tiles), "
            f"got R={r} C={c}"
        )
    for name, t in (("scale", scale), ("amax", amax)):
        if t is not None and not _one_float(t, x.device):
            return (
                f"{name} must be a one-element contiguous float32 tensor on x's device (or None), got "
                f"shape={tuple(t.shape)}, dtype={t.dtype}, device={t.device}"
            )
    return None


def fp8_h16_operands_error(x: torch.Tensor, w: torch.Tensor) -> Optional[str]:
    """Why ``x [M, K]`` and ``w [N, K]`` do not fit the tensorwise FP8 forward with the H16 MXFP4 backward, or None: bf16
    on one device, ``K`` equal, ``N`` and ``K`` positive multiples of 256 (the packers' tiles and the backward GEMMs'); ``M`` may be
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
    if n <= 0 or k <= 0:
        return (
            f"N and K must be positive multiples of {FP8_H16_COL_ALIGN} (the packers' and the backward GEMMs' tiles), "
            f"got N={n} K={k}"
        )
    if n % FP8_H16_COL_ALIGN or k % FP8_H16_COL_ALIGN:
        return (
            f"N and K must be multiples of {FP8_H16_COL_ALIGN} (the packers' and the backward GEMMs' tiles), "
            f"got N={n} K={k}"
        )
    return None


def _check(
    x: torch.Tensor, scale: Optional[torch.Tensor], amax: Optional[torch.Tensor], pack_col: bool
) -> None:
    err = fp8_h16_dual_shape_error(x, scale, amax, pack_col)
    if err is not None:
        raise ValueError(f"FP8 + MXFP4 H16 pack (Float8QuantConfig TENSORWISE, E2M1_X2 backward): {err}")


def _fp8_h16_dual(
    x: torch.Tensor, scale: Optional[torch.Tensor], amax: Optional[torch.Tensor], pack_col: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _check(x, scale, amax, pack_col)
    fp4, fp8 = float4_e2m1fn_x2, float8_e4m3
    no_col = x.new_empty((0,), dtype=torch.uint8)
    if scale is not None and pack_col:
        from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

        # One read of x and one launch: the FP8 row pack with ``scale`` (the multiplier of the cast), the MXFP4 column pack,
        # ``amax`` raised by an atomic max of each block's abs-max on the bit patterns (so a NaN or an Inf in x lands in amax as
        # such, as in the cast of ``quantize_fp8``, and ``step()`` refuses it), and ``1 / scale`` written as ``scale_inv``, as
        # the cast kernel of ``quantize_fp8`` writes it: a new tensor, 0-d.
        x_fp8, scale_inv, col, col_s = h16.quant_fp8_mxfp4_dual_amax_fold(x, fp4, fp8, scale, amax)
        return x_fp8, scale_inv, col.view(torch.uint8), col_s.view(torch.uint8)
    if scale is not None:
        x_fp8, scale_inv = quantize_fp8_tensorwise_pad_impl(x, fp8, k_align=1, scale=scale, amax_out=amax)
        return x_fp8, scale_inv, no_col, no_col.clone()
    x_fp8, scale_inv = quantize_fp8_tensorwise_pad_impl(x, fp8, k_align=1)
    if amax is not None:
        # An operand that is not ready casts dynamically and records its amax beside the cast, as ``gemm_fp8`` does.
        torch.maximum(amax, x.abs().amax().float(), out=amax)
    if not pack_col:
        return x_fp8, scale_inv, no_col, no_col.clone()
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    col, col_s = h16.flydsl_quant_mxfp4_h16_col(x, fp4)
    return x_fp8, scale_inv, col.view(torch.uint8), col_s.view(torch.uint8)


@torch.library.custom_op(
    "primus_turbo::quantize_fp8_mxfp4_h16_dual_impl", mutates_args=("amax",), device_types="cuda"
)
def quantize_fp8_mxfp4_h16_dual_impl(
    x: torch.Tensor, scale: Optional[torch.Tensor], amax: Optional[torch.Tensor], pack_col: bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x [R, C]`` (bf16) -> ``(x_fp8, scale_inv, x_col, x_col_s)`` (module docstring); ``amax`` is raised in place.

    ``x_fp8 [R, C]`` is E4M3 and ``scale_inv`` the 0-d float32 ``1 / scale`` the GEMM needs for the dequantization (the
    tensor's own scale when ``scale`` is None). ``x_col [C, R/2]`` and ``x_col_s [C, R/32]`` are the uint8 bytes of the MXFP4
    H16 column pack and its E8M0 scales, empty when ``pack_col`` is False. ``scale`` and ``amax`` are one-element float32
    tensors on ``x``'s device (a 0-d view of a ``DelayedScalingState`` is one); ``amax`` is only ever raised, to the abs-max
    of ``x``. ``R`` a multiple of 128 and ``C`` of 256 with ``pack_col``."""
    return _fp8_h16_dual(x, scale, amax, pack_col)


@quantize_fp8_mxfp4_h16_dual_impl.register_fake
def _quantize_fp8_mxfp4_h16_dual_impl_fake(
    x: torch.Tensor, scale: Optional[torch.Tensor], amax: Optional[torch.Tensor], pack_col: bool
):
    _check(x, scale, amax, pack_col)
    r, c = x.shape
    return (
        x.new_empty((r, c), dtype=float8_e4m3),
        x.new_empty((), dtype=torch.float32),
        x.new_empty((c, r // 2) if pack_col else (0,), dtype=torch.uint8),
        x.new_empty((c, r // 32) if pack_col else (0,), dtype=torch.uint8),
    )
