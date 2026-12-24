###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""How ``gemm_fp6`` picks its backend: AITER, the only one registered, as the default; an explicit choice that
must be able to run; autotune with nothing to race; the dispatch report; ``Float6QuantConfig``'s fields; the
pack-layout tags. Hardware-independent: the kernels are stubs, the operands empty blobs, the GPU check faked.
"""

import dataclasses
import inspect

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
    Float6QuantConfig,
    Format,
    ScalingGranularity,
)
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as impl_module
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    GEMMFP6AITERBackend,
    GEMMFP6KernelDispatcher,
    _gemm_fp6,
    _gemm_fp6_out,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    mxfp6_pack_layout,
    mxfp6_pack_sizes,
    tag_mxfp6_pack,
)

MX = ScalingGranularity.MX_BLOCKWISE.value
M, N, K = 256, 512, 512
AITER = BackendType.AITER


class _Stubs:
    """Records the AITER kernels run; they fill ``out`` with 3."""

    def __init__(self):
        self.calls = []

    def aiter_asm(self, a, b, a_scale, b_scale, out, k, kernel_name=None):
        self.calls.append(("aiter", out.shape[0], out.shape[1], k, False, out))
        out.fill_(3.0)

    def aiter(self, a, b, a_scale, b_scale, m, n, k):
        self.calls.append(("aiter", m, n, k, False, None))
        return torch.full((m, n), 3.0, dtype=torch.bfloat16)


@pytest.fixture
def stubs(monkeypatch):
    st = _Stubs()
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
    GlobalBackendManager.reset()
    reset_dispatch_report()


def _blobs(m=M, n=N, k=K, offset=0):
    """Blobs of the AITER layout; with ``offset`` each starts that many bytes into a larger buffer, i.e. contiguous
    but not 16-byte aligned."""
    return tuple(
        torch.zeros(size + offset + 64, dtype=torch.uint8)[offset : offset + size]
        for size in (*mxfp6_pack_sizes(m, k), *mxfp6_pack_sizes(n, k))
    )


def _choices():
    return {
        (r["backend"], r["source"]): r["calls"]
        for r in dispatch_report()
        if r["dispatcher"] == "GEMMFP6KernelDispatcher"
    }


def _run(blobs, bias=None, m=M, n=N, k=K):
    return _gemm_fp6(*blobs, m, n, k, torch.bfloat16, MX, bias, "aiter")


def test_aiter_is_registered_alone_and_is_the_default():
    assert list(GEMMFP6KernelDispatcher._backends) == [AITER]
    entry = GEMMFP6KernelDispatcher._backends[AITER]
    assert entry.impl is GEMMFP6AITERBackend and not entry.autotune
    assert impl_module._DEFAULT_BACKEND.backend == AITER


def test_default_is_aiter_and_is_recorded(stubs):
    out = _run(_blobs())
    assert stubs.calls[0][0] == "aiter" and out.dtype == torch.bfloat16 and bool((out == 3).all())
    assert _choices() == {("AITER", "default"): 1}


def test_out_variant_goes_through_the_same_dispatch(stubs):
    out = torch.zeros((M, N), dtype=torch.bfloat16)
    _gemm_fp6_out(*_blobs(), out, M, N, K, MX, None, False)
    assert stubs.calls == [("aiter", M, N, K, False, out)] and bool((out == 3).all())
    assert _choices() == {("AITER", "default"): 1}


def test_a_bias_without_an_epilogue_is_added_afterwards(stubs):
    bias = torch.arange(N, dtype=torch.bfloat16)
    out = _run(_blobs(), bias=bias)
    assert stubs.calls[-1][0] == "aiter" and torch.equal(out, (3.0 + bias).expand(M, N))


def test_unaligned_operands_run_on_aiter(stubs):
    out = _run(_blobs(offset=8))
    assert stubs.calls[0][0] == "aiter" and bool((out == 3).all())
    assert _choices() == {("AITER", "default"): 1}


def test_user_choice_must_be_registered(stubs):
    GlobalBackendManager.set_gemm_backend(AITER, PrecisionType.FP6)
    _run(_blobs())
    assert stubs.calls[-1][0] == "aiter" and _choices()[("AITER", "user")] == 1
    for backend in (BackendType.FLYDSL, BackendType.HIPBLASLT):
        GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP6)
        with pytest.raises(ValueError, match="not registered"):
            _run(_blobs())


def test_names_parse_wherever_a_backend_is_named(monkeypatch):
    monkeypatch.setenv("PRIMUS_TURBO_GEMM_BACKEND", "fp6:aiter,fp8:turbo")
    GlobalBackendManager.reset()
    try:
        assert GlobalBackendManager.get_gemm_backend(PrecisionType.FP6).backend == AITER
    finally:
        GlobalBackendManager.reset()


def test_autotune_has_nothing_to_race_and_runs_the_default(stubs):
    a, a_s, b_, b_s = _blobs()
    kwargs = dict(
        a=a, a_scale=a_s, b=b_, b_scale=b_s, m=M, n=N, k=K, out_dtype=torch.bfloat16,
        granularity=ScalingGranularity.MX_BLOCKWISE,
    )  # fmt: skip
    assert GEMMFP6KernelDispatcher._tune_candidates(**kwargs) == []
    GlobalBackendManager.set_auto_tune(True)
    _run(_blobs())
    assert stubs.calls[-1][0] == "aiter" and _choices() == {("AITER", "default"): 1}


def test_the_by_shape_report_has_the_pick(stubs, monkeypatch, tmp_path):
    monkeypatch.setenv("PRIMUS_TURBO_DISPATCH_REPORT", str(tmp_path / "unused.json"))
    envs.reset_cache("PRIMUS_TURBO_DISPATCH_REPORT")
    try:
        _run(_blobs())
        rows = dispatch_report(by_shape=True)
        assert len(rows) == 1 and rows[0]["backend"] == "AITER" and rows[0]["calls"] == 1
    finally:
        envs.reset_cache("PRIMUS_TURBO_DISPATCH_REPORT")


def test_aiter_reads_only_aiters_layout(stubs):
    kwargs = dict(m=M, n=N, k=K, out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE)
    assert GEMMFP6AITERBackend.can_handle(*_blobs(), **kwargs)
    assert not GEMMFP6AITERBackend.can_handle(*_blobs(), layout="fp4", **kwargs)


def test_gemm_fp6_signatures_and_config_fields():
    """Both custom ops end with ``layout``; the config has exactly these fields."""
    for op in (impl_module.gemm_fp6_impl, impl_module.gemm_fp6_out_impl):
        names = list(inspect.signature(op._init_fn).parameters)
        assert names[-1] == "layout", names
    assert [f.name for f in dataclasses.fields(Float6QuantConfig)] == [
        "format",
        "granularity",
        "strategy",
        "scale_dtype",
        "block_size",
        "dgrad_format",
        "wgrad_format",
    ]
    config = Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)
    assert config.dgrad_format is Format.E2M1_X2
    assert hash(config) == hash(Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2))
    for cfg in (Float6QuantConfig(), config):
        text, env = cfg.__fx_repr__()
        assert eval(text, env) == cfg
    with pytest.raises(ValueError, match="dgrad_format must be E2M3 or E2M1_X2"):
        Float6QuantConfig(dgrad_format=Format.E4M3)


# ── the pack-layout tag ─────────────────────────────────────────────────────────────────────────────────────────


def _can_handle(backend, blobs, **extra):
    a, a_s, b, b_s = blobs
    return backend.can_handle(
        a, a_s, b, b_s, M, N, K, torch.bfloat16, ScalingGranularity.MX_BLOCKWISE, layout="aiter", **extra
    )


def test_untagged_and_aiter_tagged_blobs_are_accepted(stubs):
    blobs = _blobs()
    assert _can_handle(GEMMFP6AITERBackend, blobs)
    tag_mxfp6_pack("aiter", *blobs)
    assert [mxfp6_pack_layout(t) for t in blobs] == ["aiter"] * 4
    assert _can_handle(GEMMFP6AITERBackend, blobs)


@pytest.mark.parametrize("which", [0, 1, 2, 3])
def test_aiter_rejects_a_blob_tagged_for_another_layout(stubs, which):
    blobs = _blobs()
    tag_mxfp6_pack("aiter", *blobs)
    tag_mxfp6_pack("fp4", blobs[which])
    assert not _can_handle(GEMMFP6AITERBackend, blobs)


def test_a_mismatched_tag_makes_dispatch_raise_instead_of_misreading(stubs):
    blobs = _blobs()
    tag_mxfp6_pack("fp4", blobs[2])  # B packed for an MXFP4 GEMM, read as AITER's
    with pytest.raises(ValueError, match="packed as 'fp4'"):
        _run(blobs)
    out = torch.zeros((M, N), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="packed as 'fp4'"):
        _gemm_fp6_out(*blobs, out, M, N, K, MX, None, False)
    assert stubs.calls == []  # no kernel saw the data


def test_a_pinned_backend_raises_on_a_mismatched_tag_through_the_dispatcher(stubs):
    blobs = _blobs()
    tag_mxfp6_pack("fp4", blobs[0])
    GlobalBackendManager.set_gemm_backend(AITER, PrecisionType.FP6)
    with pytest.raises(ValueError, match="cannot handle"):
        GEMMFP6KernelDispatcher.dispatch(
            impl_module._DEFAULT_BACKEND,
            GlobalBackendManager.get_gemm_backend(PrecisionType.FP6),
            a=blobs[0], a_scale=blobs[1], b=blobs[2], b_scale=blobs[3], m=M, n=N, k=K,
            out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE, layout="aiter",
        )  # fmt: skip
    assert stubs.calls == []


def test_the_tag_does_not_travel_while_compiling(monkeypatch):
    blob = torch.zeros(4, dtype=torch.uint8)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    tag_mxfp6_pack("aiter", blob)
    assert mxfp6_pack_layout(blob) is None
