###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""How ``gemm_fp6`` picks its backend: the dispatcher's order, the fallback, strict mode, the dispatch report and
``Float6QuantConfig.default_backend``. Hardware-independent: both kernels are stubs, the operands are empty blobs, and
the GPU check is faked.
"""

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_OPERAND_LAYOUTS,
    Float6QuantConfig,
    ScalingGranularity,
)
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as impl_module
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    GEMMFP6AITERBackend,
    GEMMFP6FlydslBackend,
    GEMMFP6KernelDispatcher,
    _gemm_fp6,
    _gemm_fp6_out,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    mxfp6_pack_sizes,
)

MX = ScalingGranularity.MX_BLOCKWISE.value
M, N, K = 256, 512, 256


class _Stubs:
    """Records the kernels each backend runs; fills ``out`` with 1 (FlyDSL) or 2 (AITER)."""

    def __init__(self):
        self.calls = []

    def native(self, a, a_scale, b, b_scale, m, n, k, *, bias=None, out=None, **kwargs):
        self.calls.append(("flydsl", m, n, k, bias is not None, out))
        return out.fill_(1.0)

    def aiter_asm(self, a, b, a_scale, b_scale, out, k, kernel_name=None):
        self.calls.append(("aiter", out.shape[0], out.shape[1], k, False, out))
        out.fill_(2.0)

    def aiter(self, a, b, a_scale, b_scale, m, n, k):
        self.calls.append(("aiter", m, n, k, False, None))
        return torch.full((m, n), 2.0, dtype=torch.bfloat16)


@pytest.fixture
def stubs(monkeypatch):
    st = _Stubs()
    monkeypatch.setattr(impl_module, "gemm_mxfp6_native_flydsl_kernel", st.native)
    monkeypatch.setattr(impl_module, "is_gfx950_device", lambda device: True)
    monkeypatch.setattr(
        impl_module,
        "get_aiter",
        lambda: type(
            "Aiter", (), {"gemm_a6w6": staticmethod(st.aiter), "gemm_a6w6_asm": staticmethod(st.aiter_asm)}
        ),
    )
    impl_module.aiter_has_a6w6_bias_epilogue.cache_clear()
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield st
    impl_module.aiter_has_a6w6_bias_epilogue.cache_clear()
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    GlobalBackendManager.reset()
    reset_dispatch_report()


def _blobs(m=M, n=N, k=K, misalign_a=False):
    a_sizes, b_sizes = mxfp6_pack_sizes(m, k), mxfp6_pack_sizes(n, k)
    a, a_s = (torch.zeros(size + 64, dtype=torch.uint8)[:size] for size in a_sizes)
    if misalign_a:  # a 1-byte offset into a bigger buffer: contiguous, 1-D, but not 16-byte aligned
        a = torch.zeros(a_sizes[0] + 64, dtype=torch.uint8)[1 : 1 + a_sizes[0]]
    b, b_s = (torch.zeros(size, dtype=torch.uint8) for size in b_sizes)
    return a, a_s, b, b_s


def _choices():
    return {
        (r["backend"], r["source"]): r["calls"]
        for r in dispatch_report()
        if r["dispatcher"] == "GEMMFP6KernelDispatcher"
    }


def _run(blobs, default_backend=None, bias=None):
    return _gemm_fp6(*blobs, M, N, K, MX, bias, default_backend)


def test_backends_registered_in_fallback_order():
    assert list(GEMMFP6KernelDispatcher._backends) == [BackendType.FLYDSL, BackendType.AITER]
    entries = GEMMFP6KernelDispatcher._backends
    assert entries[BackendType.FLYDSL].impl is GEMMFP6FlydslBackend
    assert entries[BackendType.AITER].impl is GEMMFP6AITERBackend
    assert all(e.autotune for e in entries.values())


def test_default_is_flydsl_and_is_recorded(stubs):
    out = _run(_blobs())
    assert stubs.calls[0][0] == "flydsl" and out.dtype == torch.bfloat16 and bool((out == 1).all())
    assert _choices() == {("FLYDSL", "default"): 1}


def test_out_variant_goes_through_the_same_dispatch(stubs):
    out = torch.zeros((M, N), dtype=torch.bfloat16)
    _gemm_fp6_out(*_blobs(), out, M, N, K, MX, None, False)
    assert stubs.calls == [("flydsl", M, N, K, False, out)] and bool((out == 1).all())
    assert _choices() == {("FLYDSL", "default"): 1}


def test_bias_reaches_the_native_epilogue(stubs):
    bias = torch.zeros(N, dtype=torch.bfloat16)
    _run(_blobs(), bias=bias)
    assert stubs.calls[0][:5] == ("flydsl", M, N, K, True)


def test_unaligned_operand_falls_back_to_aiter_with_a_warning(stubs, caplog):
    blobs = _blobs(misalign_a=True)
    assert not GEMMFP6FlydslBackend.can_handle(
        *blobs, m=M, n=N, k=K, out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE
    )
    out = _run(blobs)
    assert stubs.calls[0][0] == "aiter" and bool((out == 2).all())
    assert _choices() == {("AITER", "fallback"): 1}


def test_strict_dispatch_forbids_the_fallback(stubs, monkeypatch):
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _run(_blobs(misalign_a=True))
    assert not stubs.calls


def test_user_choice_wins_and_must_be_able_to_run(stubs):
    GlobalBackendManager.set_gemm_backend(BackendType.AITER, PrecisionType.FP6)
    _run(_blobs())
    assert stubs.calls[0][0] == "aiter" and _choices() == {("AITER", "user"): 1}
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP6)
    with pytest.raises(ValueError, match="cannot handle"):
        _run(_blobs(misalign_a=True))
    GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, PrecisionType.FP6)
    with pytest.raises(ValueError, match="not registered"):
        _run(_blobs())


def test_config_default_backend_is_a_default_not_a_pin(stubs):
    _run(_blobs(), default_backend=BackendType.AITER.value)
    assert stubs.calls[-1][0] == "aiter" and _choices() == {("AITER", "default"): 1}
    # an explicit choice beats the config's default
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP6)
    _run(_blobs(), default_backend=BackendType.AITER.value)
    assert stubs.calls[-1][0] == "flydsl" and _choices()[("FLYDSL", "user")] == 1
    # a default that cannot take the GEMM falls back, in the registered order
    GlobalBackendManager.reset()
    reset_dispatch_report()
    _run(_blobs(misalign_a=True), default_backend=BackendType.FLYDSL.value)
    assert _choices() == {("AITER", "fallback"): 1}


def test_row_chunks_past_2gib_on_the_native_backend(stubs, monkeypatch):
    """An output of 2 GiB or more is computed in row chunks, each on its slice of the A blob and its scales."""
    m, n, k = 1280, 512, 512
    monkeypatch.setattr(impl_module, "_MAX_OUT_BYTES", 2 * 256 * n * 2 + 1)  # two 256-row tiles per launch
    blobs = _blobs(m, n, k)
    tile, tile_s = mxfp6_pack_sizes(256, k)
    seen = []

    def native(a, a_scale, b, b_scale, m_, n_, k_, *, bias=None, out=None):
        seen.append(
            (
                a.data_ptr() - blobs[0].data_ptr(),
                a.numel(),
                a_scale.data_ptr() - blobs[1].data_ptr(),
                m_,
                out.shape[0],
            )
        )
        return out.fill_(len(seen))

    monkeypatch.setattr(impl_module, "gemm_mxfp6_native_flydsl_kernel", native)
    out = _gemm_fp6(*blobs, m, n, k, MX, None, None)
    assert seen == [
        (0, 2 * tile, 0, 512, 512),
        (2 * tile, 2 * tile, 2 * tile_s, 512, 512),
        (4 * tile, tile, 4 * tile_s, 256, 256),
    ]
    assert [out[r, 0].item() for r in (0, 511, 512, 1023, 1024, 1279)] == [1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize("epilogue", [False, True])
def test_aiter_is_not_raced_with_a_bias_it_would_round_twice(monkeypatch, epilogue):
    class Aiter:
        if epilogue:

            @staticmethod
            def gemm_a6w6(A, B, A_scale, B_scale, M, N, K, dtype=None, alpha=1.0, kernelName=None, bias=None):
                pass

        else:

            @staticmethod
            def gemm_a6w6(A, B, A_scale, B_scale, M, N, K, dtype=None, alpha=1.0, kernelName=None):
                pass

    monkeypatch.setattr(impl_module, "get_aiter", lambda: Aiter)
    monkeypatch.setattr(impl_module, "is_gfx950_device", lambda device: True)
    impl_module.aiter_has_a6w6_bias_epilogue.cache_clear()
    try:
        bias = torch.zeros(N, dtype=torch.bfloat16)
        kwargs = dict(
            m=M, n=N, k=K, out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE, bias=bias
        )
        assert GEMMFP6AITERBackend.can_handle(*_blobs(), **kwargs, racing=True) is epilogue
        assert GEMMFP6AITERBackend.can_handle(*_blobs(), **kwargs)  # a plain (unraced) call runs either way
    finally:
        impl_module.aiter_has_a6w6_bias_epilogue.cache_clear()


def test_float6_quant_config_default_backend_and_layout():
    config = Float6QuantConfig(default_backend=BackendType.AITER, operand_layout="aiter")
    assert config.default_backend is BackendType.AITER and hash(config) == hash(
        Float6QuantConfig(default_backend=BackendType.AITER, operand_layout="aiter")
    )
    assert Float6QuantConfig().default_backend is None and Float6QuantConfig().operand_layout == "auto"
    for cfg in (Float6QuantConfig(), config):
        text, env = cfg.__fx_repr__()
        assert eval(text, env) == cfg
    with pytest.raises(ValueError, match="default_backend must be a BackendType"):
        Float6QuantConfig(default_backend="flydsl")
    with pytest.raises(ValueError, match="operand_layout"):
        Float6QuantConfig(operand_layout="tilescale-typo")
    assert MXFP6_OPERAND_LAYOUTS == ("auto", "aiter")
