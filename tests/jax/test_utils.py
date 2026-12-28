###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

from primus_turbo.jax.core.low_precision import is_fp8_dtype


@functools.cache
def hipblaslt_grouped_gemm_skip_reason(fn, dtype, trans_b=None):
    """Why the hipBLASLt grouped GEMM `fn` cannot run with `dtype` inputs on this GPU, or None.

    hipBLASLt ships grouped GEMM kernels per GPU architecture and data type; where none takes arbitrary
    group sizes, the FFI handler raises. One small forward and backward pass finds that out; any other
    error propagates.
    """
    groups, M, N, K = 2, 256, 2048, 1024
    kwargs = {} if trans_b is None else {"transB": trans_b}
    a = jnp.ones((groups * M, K), dtype)
    b = jnp.ones((groups, N, K) if trans_b else (groups, K, N), dtype)
    group_lens = jnp.full((groups,), M, jnp.int32)

    def loss(a, b):
        return jnp.sum(fn(a, b, group_lens, **kwargs).astype(jnp.float32))

    try:
        jax.block_until_ready(jax.grad(loss, argnums=(0, 1))(a, b))
    except jax.errors.JaxRuntimeError as e:
        if "no algorithm supports arbitrary group sizes" not in str(e):
            raise
        return (
            f"hipBLASLt has no grouped GEMM kernel for arbitrary group sizes that {fn.__name__} needs "
            f"with {jnp.dtype(dtype).name} inputs on {jax.devices()[0].device_kind}"
        )
    return None


def get_tolerances(dtype):
    """Get relative and absolute tolerances for different dtypes."""
    if dtype == jnp.float32:
        return dict(rtol=1e-4, atol=1e-4)
    elif dtype == jnp.float16:
        return dict(rtol=1e-2, atol=1e-2)
    elif dtype == jnp.bfloat16:
        return dict(rtol=1e-2, atol=1e-2)
    elif is_fp8_dtype(dtype):
        return dict(rtol=1e-1, atol=1e-1)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


###################################################################


# Relative Error
# Note: x is ref
def relative_error(x: jnp.ndarray, y: jnp.ndarray):
    """Compute relative error between two arrays."""
    x, y = x.astype(jnp.float32), y.astype(jnp.float32)
    return float(jnp.linalg.norm(x - y) / jnp.linalg.norm(x))


# MSE Error
def mean_squared_error(x: jnp.ndarray, y: jnp.ndarray):
    """Compute mean squared error between two arrays."""
    x, y = x.astype(jnp.float32), y.astype(jnp.float32)
    return float(jnp.mean((x - y) ** 2))


# Max Abs Error
def max_abs_error(x: jnp.ndarray, y: jnp.ndarray):
    """Compute maximum absolute error between two arrays."""
    x, y = x.astype(jnp.float32), y.astype(jnp.float32)
    return float(jnp.max(jnp.abs(x - y)))


# Cosine Similarity
def cosine_similarity(x: jnp.ndarray, y: jnp.ndarray):
    """Compute cosine similarity between two arrays."""
    x, y = x.flatten().astype(jnp.float32), y.flatten().astype(jnp.float32)
    dot_product = jnp.dot(x, y)
    norm_x = jnp.linalg.norm(x)
    norm_y = jnp.linalg.norm(y)
    return float(dot_product / (norm_x * norm_y))


# Symmetric Similarity
def symmetric_similarity_diff(x: jnp.ndarray, y: jnp.ndarray):
    """Compute symmetric similarity difference between two arrays."""
    x, y = x.astype(jnp.float64), y.astype(jnp.float64)
    denominator = jnp.sum(x * x + y * y)
    sim = 2 * jnp.sum(x * y) / denominator
    return float(1 - sim)


# SNR
# Note: x is ref
def compute_snr(x: jnp.ndarray, y: jnp.ndarray):
    """Compute Signal-to-Noise Ratio in dB. x is reference."""
    x, y = x.astype(jnp.float32), y.astype(jnp.float32)
    signal_power = jnp.linalg.norm(x) ** 2
    noise_power = jnp.linalg.norm(x - y) ** 2
    snr = 10 * jnp.log10(signal_power / (noise_power + 1e-12))
    return float(snr)


def assert_allclose(actual, expected, rtol=1e-5, atol=1e-8):
    """Assert two arrays are close. Auto-converts to float32 for numpy compatibility."""
    actual = np.asarray(actual, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
