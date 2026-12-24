###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``Float4QuantConfig.default_backend``: the backend ``gemm_fp4`` tries first, forward and backward."""

import dataclasses

import pytest
import torch

from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.low_precision import Float4QuantConfig
from primus_turbo.pytorch.ops.gemm_fp4 import _fp4_gemm_backend, gemm_fp4
from primus_turbo.pytorch.ops.grouped_gemm_fp4 import grouped_gemm_fp4
from primus_turbo.pytorch.ops.grouped_mlp_fp4 import grouped_mlp_fp4
from primus_turbo.pytorch.ops.mlp_fp4 import mlp_fp4
from tests.pytorch.ops.determinism_helper import require_gfx950, require_mxfp4

_SHAPE = (512, 1024, 1024)  # M, N, K
# FlyDSL MXFP4 tiles 64-aligned M, N and K; N = 352 and K = 160 are not, but AITER serves them.
_FLYDSL_REFUSED_SHAPE = (256, 352, 160)


# ---------------------------------------------------------------------------
# CPU: the config
# ---------------------------------------------------------------------------
def test_default_backend_is_none_and_is_the_last_field():
    assert Float4QuantConfig().default_backend is None
    assert [f.name for f in dataclasses.fields(Float4QuantConfig)][-1] == "default_backend"


@pytest.mark.parametrize("backend", [BackendType.AITER, BackendType.HIPBLASLT, BackendType.FLYDSL])
def test_accepts_the_registered_backends(backend):
    assert Float4QuantConfig(default_backend=backend).default_backend == backend


@pytest.mark.parametrize("bad", ["flydsl", 3, BackendType.TRITON, BackendType.CK, BackendType.TURBO])
def test_rejects_anything_else(bad):
    with pytest.raises(ValueError, match="default_backend"):
        Float4QuantConfig(default_backend=bad)


@pytest.mark.parametrize("backend", [BackendType.HIPBLASLT, BackendType.FLYDSL])
def test_preshuffle_with_a_backend_that_refuses_it_is_refused(backend):
    """The preshuffled scales are AITER's layout: hipBLASLt and FlyDSL always refuse them, so the
    config is rejected up front instead of falling back on every GEMM."""
    with pytest.raises(ValueError, match="preshuffle"):
        Float4QuantConfig(default_backend=backend, use_preshuffle=True)
    assert Float4QuantConfig(default_backend=backend).default_backend == backend


def test_preshuffle_with_aiter_or_no_backend_is_accepted():
    for backend in (BackendType.AITER, None):
        assert Float4QuantConfig(default_backend=backend, use_preshuffle=True).use_preshuffle


def _one_by_one():
    return torch.zeros(1, 1), torch.zeros(1, 1), torch.zeros(1, 1)


@pytest.mark.parametrize("backend", [BackendType.AITER, BackendType.HIPBLASLT, BackendType.FLYDSL])
def test_ops_that_pick_their_own_backends_reject_default_backend(backend):
    """grouped_gemm_fp4, mlp_fp4 and grouped_mlp_fp4 do not read the field: a shared config must
    not silently ignore it (the grouped FP8 ops reject Float8QuantConfig.default_backend alike)."""
    config = Float4QuantConfig(default_backend=backend)
    x, w1, w2 = _one_by_one()
    lens = torch.ones(1, dtype=torch.int64)
    with pytest.raises(ValueError, match="grouped_gemm_fp4"):
        grouped_gemm_fp4(x, w1.unsqueeze(0), lens, config=config)
    with pytest.raises(ValueError, match="mlp_fp4"):
        mlp_fp4(x, w1, w2, config=config)
    with pytest.raises(ValueError, match="grouped_mlp_fp4"):
        grouped_mlp_fp4(x, w1.unsqueeze(0), w2.unsqueeze(0), lens, torch.ones(1), config=config)


def test_fx_repr_hash_and_equality():
    configs = [Float4QuantConfig()] + [
        Float4QuantConfig(default_backend=b)
        for b in (BackendType.AITER, BackendType.HIPBLASLT, BackendType.FLYDSL)
    ]
    for config in configs:
        source, globals_ = config.__fx_repr__()
        assert eval(source, dict(globals_)) == config
        assert hash(config) == hash(dataclasses.replace(config))
    assert len(set(configs)) == len(configs)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, BackendType.HIPBLASLT),
        ({"use_preshuffle": True}, BackendType.AITER),
        ({"default_backend": BackendType.FLYDSL}, BackendType.FLYDSL),
        ({"default_backend": BackendType.AITER}, BackendType.AITER),
        ({"default_backend": BackendType.AITER, "use_preshuffle": True}, BackendType.AITER),
    ],
)
def test_backend_resolution(kwargs, expected):
    assert _fp4_gemm_backend(Float4QuantConfig(**kwargs)) == expected.value


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------
@pytest.fixture
def dispatch_state():
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield
    GlobalBackendManager.reset()
    reset_dispatch_report()


def _fp4_gemm_choices():
    """``{(backend, source): calls}`` for the dense MXFP4 GEMMs since the last reset."""
    return {
        (r["backend"], r["source"]): r["calls"]
        for r in dispatch_report()
        if r["dispatcher"] == "GEMMFP4KernelDispatcher"
    }


def _run_nt_fwd_bwd(config, seed=0, shape=_SHAPE):
    m, n, k = shape
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda", generator=gen).requires_grad_(True)
    b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda", generator=gen).requires_grad_(True)
    grad = torch.randn(m, n, dtype=torch.bfloat16, device="cuda", generator=gen)
    out = gemm_fp4(a, b, trans_b=True, out_dtype=torch.bfloat16, config=config)
    out.backward(grad)
    return out.detach(), a.grad, b.grad


def _assert_bitwise_equal(got, expected):
    for name, x, y in zip(("out", "a.grad", "b.grad"), got, expected):
        assert torch.equal(x, y), f"{name} differs"


@pytest.mark.parametrize("preshuffle, builtin", [(False, BackendType.HIPBLASLT), (True, BackendType.AITER)])
def test_none_keeps_the_builtin_default(dispatch_state, preshuffle, builtin):
    """``None`` runs all three GEMMs on the backend ``gemm_fp4`` always chose, and naming that
    backend explicitly changes no byte."""
    require_mxfp4()
    default = _run_nt_fwd_bwd(Float4QuantConfig(use_preshuffle=preshuffle))
    assert _fp4_gemm_choices() == {(builtin.name, "default"): 3}

    reset_dispatch_report()
    named = _run_nt_fwd_bwd(Float4QuantConfig(use_preshuffle=preshuffle, default_backend=builtin))
    assert _fp4_gemm_choices() == {(builtin.name, "default"): 3}
    _assert_bitwise_equal(named, default)


@pytest.mark.parametrize("backend", [BackendType.HIPBLASLT, BackendType.AITER, BackendType.FLYDSL])
def test_each_backend_is_selectable(dispatch_state, backend):
    """The config's backend runs forward, dgrad and wgrad, as the kernels a pinned backend runs."""
    require_mxfp4()
    if backend == BackendType.FLYDSL:
        require_gfx950("FlyDSL MXFP4 GEMM")
    got = _run_nt_fwd_bwd(Float4QuantConfig(default_backend=backend))
    assert _fp4_gemm_choices() == {(backend.name, "default"): 3}

    GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP4)
    _assert_bitwise_equal(got, _run_nt_fwd_bwd(Float4QuantConfig()))


def test_user_backend_overrides_the_config_default(dispatch_state):
    require_mxfp4()
    GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, PrecisionType.FP4)
    _run_nt_fwd_bwd(Float4QuantConfig(default_backend=BackendType.AITER))
    assert _fp4_gemm_choices() == {("HIPBLASLT", "user"): 3}


def test_a_default_backend_that_cannot_run_the_shape_falls_back(dispatch_state):
    """A default is not a pin: a FlyDSL default on a layout it refuses (a shape FlyDSL cannot tile)
    falls back to another backend, and the dispatch report shows the fallback."""
    require_mxfp4()
    require_gfx950("FlyDSL MXFP4 GEMM")
    _run_nt_fwd_bwd(Float4QuantConfig(default_backend=BackendType.FLYDSL), shape=_FLYDSL_REFUSED_SHAPE)
    choices = _fp4_gemm_choices()
    assert sum(choices.values()) == 3
    assert any(source == "fallback" for _, source in choices), choices
    assert not any(backend == "FLYDSL" for backend, _ in choices), choices
