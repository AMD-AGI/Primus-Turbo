###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Tuple

import jax
import jax.numpy as jnp

from primus_turbo.jax.core.low_precision import ScalingGranularity

from ..primitive.quantization import (
    dequantize_fp8_tensorwise_p,
    quantize_fp8_rowwise_p,
    quantize_fp8_tensorwise_p,
    quantize_fp8_tensorwise_rows_p,
)

__all__ = ["quantize_fp8", "dequantize_fp8", "quantize_fp8_tensorwise_rows"]


def quantize_fp8(
    x: jax.Array,
    out_dtype: jnp.dtype,
    granularity: ScalingGranularity,
    *,
    axis: Optional[int] = None,
    scale: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array]:
    """FP8 Quantize. Returns: (x_q, scale_inv)"""
    scale_opt = jnp.empty((0,), dtype=jnp.float32) if scale is None else scale

    if granularity == ScalingGranularity.TENSORWISE:
        x_q, scale_inv, _ = quantize_fp8_tensorwise_p.bind(x, scale_opt, out_dtype=out_dtype)
        return x_q, scale_inv

    elif granularity == ScalingGranularity.ROWWISE:
        if axis is None:
            raise ValueError("axis must be specified for rowwise FP8 quantization")
        x_q, scale_inv, _ = quantize_fp8_rowwise_p.bind(x, scale_opt, out_dtype=out_dtype, axis=axis)
        return x_q, scale_inv

    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def quantize_fp8_tensorwise_rows(
    x: jax.Array, group_lens: jax.Array, out_dtype: jnp.dtype = jnp.float8_e4m3fn
) -> Tuple[jax.Array, jax.Array]:
    """Per-tensor FP8 quantize of the rows of ``x`` [M, K] (bf16/fp16, K % 8 == 0) below
    ``n = clamp(sum(group_lens), 0, M)``. Returns (x_q [M, K], scale_inv f32 [1]).

    Bit-identical to::

        xm = where(row < n, x, 0)
        scale = FP8_MAX / max(max(abs(xm)).astype(f32), 1e-12)
        x_q, scale_inv = (xm.astype(f32) * scale).astype(out_dtype), (1 / scale).reshape(1)

    with FP8_MAX the largest finite ``out_dtype`` value, but rows >= n of ``x`` are never read (they may hold
    NaN / Inf); x_q rows >= n are zero. A NaN in the valid rows makes scale_inv and the valid rows of x_q NaN
    (the reference would also turn the zero rows into NaN). Not differentiable (no JVP / transpose rule).
    """
    x_q, _, ws = quantize_fp8_tensorwise_rows_p.bind(
        x, group_lens.astype(jnp.int32), out_dtype=jnp.dtype(out_dtype)
    )
    # scale_inv from the kernel's amax (workspace bytes [8, 12)) with XLA's own ops, so that it is
    # bit-identical to the reference (the kernel's 1 / scale can differ from XLA's by one ulp)
    amax = jax.lax.bitcast_convert_type(ws[8:12], jnp.float32)
    scale = float(jnp.finfo(out_dtype).max) / jnp.maximum(amax, 1e-12)
    return x_q, (1.0 / scale).reshape(1)


def dequantize_fp8(
    x: jax.Array,
    out_dtype: jnp.dtype,
    granularity: ScalingGranularity,
    *,
    axis: Optional[int] = None,
    scale_inv: jax.Array,
) -> jax.Array:
    """FP8 DeQuantize. Returns: x_dq"""
    if granularity == ScalingGranularity.TENSORWISE:
        return dequantize_fp8_tensorwise_p.bind(x, scale_inv, out_dtype=out_dtype)
    elif granularity == ScalingGranularity.ROWWISE:
        if axis is None:
            raise ValueError("axis must be specified for rowwise FP8 de-quantization")
        raise NotImplementedError("Rowwise dequantization not implemented")
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")
