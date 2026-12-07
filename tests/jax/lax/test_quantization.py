###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import jax
import jax.numpy as jnp
import pytest

from primus_turbo.jax.core.low_precision import (
    ScalingGranularity,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.jax.lax.quantization import (
    dequantize_fp8,
    quantize_fp8,
    quantize_fp8_tensorwise_rows,
)
from tests.jax.ref.quantization_ref import dequantize_fp8_ref, quantize_fp8_ref
from tests.jax.test_utils import assert_allclose, get_tolerances


@pytest.mark.parametrize("orig_dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("dest_dtype", [float8_e4m3, float8_e5m2])
@pytest.mark.parametrize("numel", [6 * 1 * 7168 * 8192])
@pytest.mark.parametrize("dynamic_quantize", [True, False])
@pytest.mark.parametrize("use_jit", [True, False])
@pytest.mark.parametrize("granularity", [ScalingGranularity.TENSORWISE])
def test_quantize_fp8_tensorwise(orig_dtype, dest_dtype, numel, dynamic_quantize, use_jit, granularity):
    key = jax.random.PRNGKey(42)

    x = jax.random.uniform(key, (numel,), dtype=orig_dtype)
    x_ref = jnp.array(x)
    x_fp8_ref, x_scale_ref, x_scale_inv_ref = quantize_fp8_ref(x_ref, dest_dtype, granularity)

    # Quantize
    scale = None
    if dynamic_quantize == False:
        scale = jnp.array(x_scale_ref)

    if use_jit is True:
        quantize_fn = jax.jit(lambda t: quantize_fp8(t, dest_dtype, granularity=granularity, scale=scale))
        x_fp8, x_scale_inv = quantize_fn(x)
    else:
        x_fp8, x_scale_inv = quantize_fp8(x, dest_dtype, granularity=granularity, scale=scale)

    assert_allclose(x_scale_inv_ref, x_scale_inv, **get_tolerances(jnp.float32))
    assert_allclose(
        x_fp8_ref.astype(jnp.float32) * x_scale_inv_ref,
        x_fp8.astype(jnp.float32) * x_scale_inv,
        **get_tolerances(dest_dtype),
    )

    # DeQuantize
    x_dq = dequantize_fp8(x_fp8, orig_dtype, granularity, scale_inv=x_scale_inv)
    x_dq_ref = dequantize_fp8_ref(x_fp8_ref, orig_dtype, granularity, scale_inv=x_scale_inv_ref)
    assert_allclose(x_dq, x_dq_ref, **get_tolerances(dest_dtype))


@pytest.mark.parametrize("orig_dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
@pytest.mark.parametrize("dest_dtype", [float8_e4m3, float8_e5m2])
@pytest.mark.parametrize("axis", [-1, -2, -3, 0, 1, 2])
@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("M", [1, 111, 7168])
@pytest.mark.parametrize("N", [1, 111, 4096])
@pytest.mark.parametrize("dynamic_quantize", [True, False])
@pytest.mark.parametrize("use_jit", [True, False])
@pytest.mark.parametrize("granularity", [ScalingGranularity.ROWWISE])
def test_quantize_fp8_rowwise(orig_dtype, dest_dtype, axis, B, M, N, dynamic_quantize, use_jit, granularity):
    key = jax.random.PRNGKey(42)

    x = jax.random.uniform(key, (B, M, N), dtype=orig_dtype)
    x_ref = jnp.array(x)
    x_fp8_ref, x_scale_ref, x_scale_inv_ref = quantize_fp8_ref(x_ref, dest_dtype, granularity, axis)

    scale = None
    if dynamic_quantize == False:
        scale = jnp.array(x_scale_ref)

    if use_jit is True:
        quantize_fn = jax.jit(
            lambda t: quantize_fp8(t, dest_dtype, granularity=granularity, axis=axis, scale=scale)
        )
        x_fp8, x_scale_inv = quantize_fn(x)
    else:
        x_fp8, x_scale_inv = quantize_fp8(x, dest_dtype, granularity=granularity, axis=axis, scale=scale)

    assert_allclose(x_scale_inv_ref, x_scale_inv, **get_tolerances(jnp.float32))
    assert_allclose(
        x_fp8_ref.astype(jnp.float32) * x_scale_inv_ref,
        x_fp8.astype(jnp.float32) * x_scale_inv,
        **get_tolerances(dest_dtype),
    )


# ----------------------------------------
# Row-bounded tensorwise quantization
# ----------------------------------------
def _quantize_rows_ref(x, group_lens, out_dtype):
    """The masked XLA path of grouped_gemm_flydsl_fp8 (where + per-tensor quantize)."""
    rows = jax.lax.broadcasted_iota(jnp.int32, (x.shape[0], 1), 0)
    xm = jnp.where(rows < jnp.sum(group_lens.astype(jnp.int32)), x, jnp.zeros_like(x))
    amax = jnp.max(jnp.abs(xm)).astype(jnp.float32)
    scale = float(jnp.finfo(out_dtype).max) / jnp.maximum(amax, 1e-12)
    return (xm.astype(jnp.float32) * scale).astype(out_dtype), (1.0 / scale).reshape(1)


def _rows_group_lens(M, kind):
    """int32 [8] group sizes (some empty) summing to 0, M // 2 + 3 (<= M), M, or 2M + 5."""
    total = {"zero": 0, "partial": min(M, M // 2 + 3), "full": M, "over": 2 * M + 5}[kind]
    lens = [0] * 8
    for g, share in zip((0, 2, 3, 6), (0.4, 0.1, 0.3, 0.2)):
        lens[g] = int(total * share)
    lens[7] = total - sum(lens)
    return jnp.array(lens, dtype=jnp.int32)


def _rows_input(M, K, dtype, n, seed=0):
    """Values over a wide dynamic range (fp8 subnormals and rounding ties), padding rows NaN / +-Inf / huge."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    mag = jnp.exp2(jax.random.uniform(k2, (M, K), minval=-12.0, maxval=6.0))
    x = (jax.random.normal(k1, (M, K)) * mag).astype(dtype)
    pad = jax.random.choice(k3, jnp.array([jnp.nan, jnp.inf, -jnp.inf, 6.0e4], dtype=jnp.float32), (M, K))
    pad = pad.astype(dtype)
    rows = jnp.arange(M)[:, None]
    return jnp.where(rows < n, x, pad)


def _bits(x):
    return jax.lax.bitcast_convert_type(x, jnp.uint8 if x.dtype.itemsize == 1 else jnp.uint32)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("M", [1, 1000, 4097])
@pytest.mark.parametrize("K", [768, 2048, 520])
@pytest.mark.parametrize("kind", ["zero", "partial", "full", "over"])
@pytest.mark.parametrize("use_jit", [True, False])
def test_quantize_fp8_tensorwise_rows(dtype, M, K, kind, use_jit):
    out_dtype = float8_e4m3
    group_lens = _rows_group_lens(M, kind)
    n = min(M, int(jnp.sum(group_lens)))
    x = _rows_input(M, K, dtype, n)
    fn = lambda t, g: quantize_fp8_tensorwise_rows(t, g, out_dtype)
    if use_jit:
        fn = jax.jit(fn)
    x_q, scale_inv = fn(x, group_lens)
    # reference evaluated the same way (XLA may fold 1 / (c / amax) differently in a fused jit)
    ref = jax.jit(_quantize_rows_ref, static_argnums=2) if use_jit else _quantize_rows_ref
    x_q_ref, scale_inv_ref = ref(x, group_lens, out_dtype)

    assert x_q.shape == (M, K) and x_q.dtype == out_dtype
    assert scale_inv.shape == (1,) and scale_inv.dtype == jnp.float32
    assert jnp.array_equal(_bits(x_q), _bits(x_q_ref))
    assert jnp.array_equal(_bits(scale_inv), _bits(scale_inv_ref))
    assert not jnp.any(_bits(x_q)[n:])


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_quantize_fp8_tensorwise_rows_non_finite_valid_rows(dtype):
    """Inf in the valid rows: scale 0, scale_inv inf, Inf * 0 = NaN elements, as in the reference. NaN in the
    valid rows: scale_inv and every valid element NaN (the reference also makes the padding rows NaN, the
    kernel keeps them zero; the NaN byte may differ from XLA's in its sign bit)."""
    out_dtype = float8_e4m3
    M, K, n = 300, 256, 200
    group_lens = jnp.array([120, 80], dtype=jnp.int32)
    x = _rows_input(M, K, dtype, n, seed=1)

    x_inf = x.at[17, 5].set(jnp.inf).at[150, 9].set(-jnp.inf)
    x_q, scale_inv = quantize_fp8_tensorwise_rows(x_inf, group_lens, out_dtype)
    x_q_ref, scale_inv_ref = _quantize_rows_ref(x_inf, group_lens, out_dtype)
    assert jnp.array_equal(_bits(scale_inv), _bits(scale_inv_ref))
    nan_ref = jnp.isnan(x_q_ref.astype(jnp.float32))
    assert jnp.array_equal(jnp.isnan(x_q.astype(jnp.float32)), nan_ref)
    assert jnp.array_equal(jnp.where(nan_ref, 0, _bits(x_q)), jnp.where(nan_ref, 0, _bits(x_q_ref)))

    x_nan = x.at[42, 7].set(jnp.nan)
    x_q, scale_inv = quantize_fp8_tensorwise_rows(x_nan, group_lens, out_dtype)
    assert jnp.isnan(scale_inv[0])
    assert jnp.all(jnp.isnan(x_q[:n].astype(jnp.float32)))
    assert not jnp.any(_bits(x_q)[n:])
