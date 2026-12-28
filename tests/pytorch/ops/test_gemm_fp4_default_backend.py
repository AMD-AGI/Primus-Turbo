###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``Float4QuantConfig.default_backend``: the backend ``gemm_fp4`` tries first, forward and backward."""

import dataclasses

import pytest
import torch

from primus_turbo.dispatch.gemm import _fp4 as fp4
from primus_turbo.dispatch.gemm import api as dispatch
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.low_precision import Float4QuantConfig
from primus_turbo.pytorch.ops.gemm_fp4 import _config_backend, _preferred, gemm_fp4
from tests.pytorch.ops.determinism_helper import require_mxfp4

_SHAPE = (512, 1024, 1024)  # M, N, K


# ---------------------------------------------------------------------------
# CPU: the config
# ---------------------------------------------------------------------------
def test_default_backend_is_none_and_is_the_last_field():
    assert Float4QuantConfig().default_backend is None
    assert [f.name for f in dataclasses.fields(Float4QuantConfig)][-1] == "default_backend"


@pytest.mark.parametrize("backend", [BackendType.AITER, BackendType.HIPBLASLT])
def test_accepts_the_registered_backends(backend):
    assert Float4QuantConfig(default_backend=backend).default_backend == backend


@pytest.mark.parametrize(
    "bad", ["aiter", 3, BackendType.TRITON, BackendType.CK, BackendType.TURBO, BackendType.FLYDSL]
)
def test_rejects_anything_else(bad):
    with pytest.raises(ValueError, match="default_backend"):
        Float4QuantConfig(default_backend=bad)


@pytest.mark.parametrize("backend", [BackendType.HIPBLASLT])
def test_preshuffle_with_a_backend_that_refuses_it_is_refused(backend):
    """The preshuffled scales are AITER's layout: hipBLASLt always refuses them, so the
    config is rejected up front instead of falling back on every GEMM."""
    with pytest.raises(ValueError, match="preshuffle"):
        Float4QuantConfig(default_backend=backend, use_preshuffle=True)
    assert Float4QuantConfig(default_backend=backend).default_backend == backend


def test_preshuffle_with_aiter_or_no_backend_is_accepted():
    for backend in (BackendType.AITER, None):
        assert Float4QuantConfig(default_backend=backend, use_preshuffle=True).use_preshuffle


def _one_by_one():
    return torch.zeros(1, 1), torch.zeros(1, 1), torch.zeros(1, 1)


def test_fx_repr_hash_and_equality():
    configs = [Float4QuantConfig()] + [
        Float4QuantConfig(default_backend=b) for b in (BackendType.AITER, BackendType.HIPBLASLT)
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
        ({"default_backend": BackendType.HIPBLASLT}, BackendType.HIPBLASLT),
        ({"default_backend": BackendType.AITER}, BackendType.AITER),
        ({"default_backend": BackendType.AITER, "use_preshuffle": True}, BackendType.AITER),
    ],
)
def test_backend_resolution(kwargs, expected, monkeypatch):
    """The config's backend, else the default of ``defaults/gfx950.py`` for the operands' layout."""
    config = Float4QuantConfig(**kwargs)
    preferred = _preferred(_config_backend(config))
    assert preferred == kwargs.get("default_backend")
    monkeypatch.setattr(dispatch, "arch_of", lambda index: "gfx950")
    contract = fp4.contract_of(config.use_preshuffle)
    assert dispatch._default(contract, torch.empty(0), preferred) == expected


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


def _run_nt_fwd_bwd(config, seed=0, dtype=torch.bfloat16):
    m, n, k = _SHAPE
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(m, k, dtype=dtype, device="cuda", generator=gen).requires_grad_(True)
    b = torch.randn(n, k, dtype=dtype, device="cuda", generator=gen).requires_grad_(True)
    grad = torch.randn(m, n, dtype=dtype, device="cuda", generator=gen)
    out = gemm_fp4(a, b, trans_b=True, out_dtype=dtype, config=config)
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


@pytest.mark.parametrize("backend", [BackendType.HIPBLASLT, BackendType.AITER])
def test_each_backend_is_selectable(dispatch_state, backend):
    """The config's backend runs forward, dgrad and wgrad, as the kernels a pinned backend runs."""
    require_mxfp4()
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
    """A default is not a pin: AITER writes bf16 only, so with fp16 operands an AITER default falls back to
    hipBLASLt, and the dispatch report shows the fallback."""
    require_mxfp4()
    _run_nt_fwd_bwd(Float4QuantConfig(default_backend=BackendType.AITER), dtype=torch.float16)
    assert _fp4_gemm_choices() == {("HIPBLASLT", "fallback"): 3}
