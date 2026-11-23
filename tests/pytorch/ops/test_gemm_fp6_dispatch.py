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
    Format,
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
    mxfp6_pack_layout,
    mxfp6_pack_sizes,
    tag_mxfp6_pack,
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
    # AITER is only chosen explicitly or as the warned fallback, as in the MXFP4 GEMM: autotune races no AITER kernel.
    assert entries[BackendType.FLYDSL].autotune and not entries[BackendType.AITER].autotune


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


def test_autotune_candidates_are_the_native_kernel_only(monkeypatch):
    """With a bias or without, the dispatcher's autotune candidates are FLYDSL alone: no AITER kernel is raced, so the
    tuned bits are the untuned ones whatever the installed aiter does with a bias."""
    monkeypatch.setattr(impl_module, "is_gfx950_device", lambda device: True)
    bias = torch.zeros(N, dtype=torch.bfloat16)
    for b in (None, bias):
        kwargs = dict(
            m=M, n=N, k=K, out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE, bias=b
        )
        candidates = [
            t
            for t, entry in GEMMFP6KernelDispatcher._backends.items()
            if entry.autotune and entry.impl.can_handle(*_blobs(), **kwargs)
        ]
        assert candidates == [BackendType.FLYDSL]
        assert GEMMFP6AITERBackend.can_handle(
            *_blobs(), **kwargs
        )  # still runs when chosen or as the fallback


def test_gemm_fp6_signatures_are_final():
    """``layout`` precedes ``default_backend`` in both custom ops, and the config's fields are in their final order."""
    import dataclasses
    import inspect

    for op in (impl_module.gemm_fp6_impl, impl_module.gemm_fp6_out_impl):
        names = list(inspect.signature(op._init_fn).parameters)
        assert names[-2:] == ["layout", "default_backend"], names
    assert [f.name for f in dataclasses.fields(Float6QuantConfig)] == [
        "format",
        "granularity",
        "strategy",
        "scale_dtype",
        "block_size",
        "dgrad_format",
        "wgrad_format",
        "operand_layout",
        "default_backend",
    ]
    with pytest.raises(ValueError, match="operand layout must be 'aiter'"):
        _gemm_fp6(*_blobs(), M, N, K, MX, None, None, layout="tilescale")
    with pytest.raises(ValueError, match="dgrad_format must be E2M3"):
        Float6QuantConfig(dgrad_format=Format.E2M1_X2)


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


def test_default_backend_is_one_of_the_fp6_backends():
    for ok in (BackendType.FLYDSL, BackendType.AITER):
        assert Float6QuantConfig(default_backend=ok).default_backend is ok
    with pytest.raises(ValueError, match="one of"):
        Float6QuantConfig(
            default_backend=BackendType.HIPBLASLT
        )  # no MXFP6 kernel: always the warned fallback


def test_tune_key_carries_the_alignment_of_every_buffer(stubs):
    """A cache hit skips ``can_handle``, and FLYDSL needs 16-byte buffers where AITER does not: the key differs for an
    unaligned buffer, so a FLYDSL winner tuned on aligned operands is not replayed on unaligned ones."""

    def key(blobs, **kw):
        a, a_s, b, b_s = blobs
        return GEMMFP6KernelDispatcher.make_key(
            m=M, n=N, k=K, out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE,
            a=a, a_scale=a_s, b=b, b_scale=b_s, **kw,
        )  # fmt: skip

    aligned, misaligned = key(_blobs()), key(_blobs(misalign_a=True))
    assert aligned != misaligned and hash(aligned) is not None
    out = torch.zeros(M * N + 16, dtype=torch.bfloat16)
    assert key(_blobs(), out=out[:-8].view(-1)[: M * N].view(M, N)) != key(
        _blobs(), out=out[1 : 1 + M * N].view(M, N)
    )


def test_the_by_shape_report_builds_the_dispatch_arguments_lazily(stubs, monkeypatch, tmp_path):
    """The default pick's fast path records the pick without building the dispatcher's argument dict unless the
    by-shape report is on."""
    _run(_blobs())
    assert _choices() == {("FLYDSL", "default"): 1}
    assert dispatch_report(by_shape=True) == []
    monkeypatch.setenv("PRIMUS_TURBO_DISPATCH_REPORT", str(tmp_path / "unused.json"))
    envs.reset_cache("PRIMUS_TURBO_DISPATCH_REPORT")
    try:
        _run(_blobs())
        rows = dispatch_report(by_shape=True)
        assert len(rows) == 1 and rows[0]["backend"] == "FLYDSL" and rows[0]["calls"] == 1
    finally:
        envs.reset_cache("PRIMUS_TURBO_DISPATCH_REPORT")


# ── the pack-layout tag ─────────────────────────────────────────────────────────────────────────────────────────


def _can_handle(backend, blobs, **extra):
    a, a_s, b, b_s = blobs
    return backend.can_handle(
        a, a_s, b, b_s, M, N, K, torch.bfloat16, ScalingGranularity.MX_BLOCKWISE, layout="aiter", **extra
    )


def test_untagged_and_aiter_tagged_blobs_are_accepted(stubs):
    blobs = _blobs()
    assert _can_handle(GEMMFP6FlydslBackend, blobs) and _can_handle(GEMMFP6AITERBackend, blobs)
    tag_mxfp6_pack("aiter", *blobs)
    assert [mxfp6_pack_layout(t) for t in blobs] == ["aiter"] * 4
    assert _can_handle(GEMMFP6FlydslBackend, blobs) and _can_handle(GEMMFP6AITERBackend, blobs)


@pytest.mark.parametrize("which", [0, 1, 2, 3])
def test_every_backend_rejects_a_blob_tagged_for_another_layout(stubs, which):
    blobs = _blobs()
    tag_mxfp6_pack("aiter", *blobs)
    tag_mxfp6_pack("ts_a", blobs[which])
    assert not _can_handle(GEMMFP6FlydslBackend, blobs)
    assert not _can_handle(GEMMFP6AITERBackend, blobs)


def test_a_mismatched_tag_makes_dispatch_raise_instead_of_misreading(stubs):
    blobs = _blobs()
    tag_mxfp6_pack("ts_b", blobs[2])  # B packed for a tilescale GEMM, read as AITER's
    with pytest.raises(ValueError, match="packed as 'ts_b'"):
        _run(blobs)
    out = torch.zeros((M, N), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="packed as 'ts_b'"):
        _gemm_fp6_out(*blobs, out, M, N, K, MX, None, False)
    assert stubs.calls == []  # no kernel saw the data


def test_a_pinned_backend_raises_on_a_mismatched_tag_through_the_dispatcher(stubs):
    blobs = _blobs()
    tag_mxfp6_pack("ts_a", blobs[0])
    for backend in (BackendType.FLYDSL, BackendType.AITER):
        GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP6)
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
