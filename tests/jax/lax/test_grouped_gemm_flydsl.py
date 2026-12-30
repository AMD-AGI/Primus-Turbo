###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The bf16 grouped GEMM that JAX runs on gfx950's FlyDSL Cells (jax/lax/grouped_gemm_flydsl.py): forward, dA and dW
against the reference, the rows past sum(group_lens), and jax.lax.ragged_dot for shapes the kernels do not take.
Nothing in the package calls it; models (MaxText) do."""

import jax
import jax.numpy as jnp
import pytest

from tests.jax.ref.gemm_ref import (
    generate_grouped_gemm_group_lens,
    grouped_gemm_ref_fwd_bwd,
)
from tests.jax.test_utils import assert_allclose, compute_snr, get_tolerances


def _is_gfx950():
    try:
        return (
            "gfx950" in jax.devices()[0].device_kind.lower()
            or "mi355" in jax.devices()[0].device_kind.lower()
        )
    except Exception:  # pylint: disable=broad-except
        return False


pytestmark = pytest.mark.skipif(not _is_gfx950(), reason="the FlyDSL grouped GEMM Cells are gfx950's")


@pytest.fixture
def grouped_gemm_flydsl():
    pytest.importorskip("torch", reason="the kernels are compiled through torch")
    pytest.importorskip("flydsl")
    from primus_turbo.jax.lax.grouped_gemm_flydsl import grouped_gemm_flydsl

    return grouped_gemm_flydsl


def _fwd_bwd(fn, a, b, group_lens):
    out = fn(a, b, group_lens)
    grad_a, grad_b = jax.grad(lambda a, b: jnp.sum(fn(a, b, group_lens)), argnums=(0, 1))(a, b)
    return out, grad_a, grad_b


def _operands(M, K, N, G, seed=0):
    key_a, key_b = jax.random.split(jax.random.PRNGKey(seed))
    a = jax.random.normal(key_a, (M, K), dtype=jnp.bfloat16)
    b = jax.random.normal(key_b, (G, K, N), dtype=jnp.bfloat16)
    return a, b


@pytest.mark.parametrize("B, N_K", [(8, (2048, 1408)), (4, (1408, 2048))])
@pytest.mark.parametrize("balance", [True, False])
def test_grouped_gemm_flydsl(grouped_gemm_flydsl, B, N_K, balance):
    N, K = N_K
    group_lens = generate_grouped_gemm_group_lens(B, 512, balance=balance)
    a, b = _operands(B * 512, K, N, B)
    got = _fwd_bwd(grouped_gemm_flydsl, a, b, group_lens)
    ref = grouped_gemm_ref_fwd_bwd(a, b, group_lens, trans_b=False)
    for x, x_ref in zip(got, ref):
        assert_allclose(x, x_ref, **get_tolerances(jnp.bfloat16))
        assert compute_snr(x_ref, x) > 45


def test_empty_groups_and_padding(grouped_gemm_flydsl):
    """Empty groups and rows past sum(group_lens): those output and input-gradient rows are zero."""
    lens = [300, 0, 700, 0, 512, 400]
    valid, M = sum(lens), 2048
    group_lens = jnp.array(lens, dtype=jnp.int32)
    a, b = _operands(M, 1024, 768, len(lens), seed=1)
    out, grad_a, grad_b = _fwd_bwd(grouped_gemm_flydsl, a, b, group_lens)
    ref = grouped_gemm_ref_fwd_bwd(a[:valid], b, group_lens, trans_b=False)
    for x, x_ref in zip((out[:valid], grad_a[:valid], grad_b), ref):
        assert compute_snr(x_ref, x) > 45
    assert not jnp.any(out[valid:])
    assert not jnp.any(grad_a[valid:])
    for g, n in enumerate(lens):
        if n == 0:
            assert not jnp.any(grad_b[g])


def test_shapes_the_kernels_do_not_take(grouped_gemm_flydsl):
    """K and N are multiples of 64 from 128 up for the kernels; others run jax.lax.ragged_dot, with a warning."""
    group_lens = jnp.array([40, 0, 88], dtype=jnp.int32)
    a, b = _operands(128, 96, 200, 3, seed=2)
    with pytest.warns(UserWarning, match="ragged_dot"):
        got = _fwd_bwd(grouped_gemm_flydsl, a, b, group_lens)
    ref = grouped_gemm_ref_fwd_bwd(a, b, group_lens, trans_b=False)
    for x, x_ref in zip(got, ref):
        assert compute_snr(x_ref, x) > 45
