###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""How ``gemm_fp6`` picks its backend: the dispatcher's order (FLYDSL_HYBRID, FLYDSL, AITER), the fallbacks, strict
mode, the dispatch report, ``Float6QuantConfig.default_backend`` and the layout plan keyed on the backend that will
run the GEMMs. Hardware-independent: the kernels are stubs, the operands empty blobs, the GPU check faked.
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
    GEMMFP6FlydslHybridBackend,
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
HYBRID, NATIVE, AITER = BackendType.FLYDSL_HYBRID, BackendType.FLYDSL, BackendType.AITER


class _Stubs:
    """Records the kernels each backend runs; fills ``out`` with 1 (hybrid), 2 (native) or 3 (AITER)."""

    def __init__(self):
        self.calls = []

    def hybrid(self, a, a_scale, b, b_scale, *, m, n, k, bias=None, out=None):
        self.calls.append(("hybrid", m, n, k, bias is not None, out))
        return (out if out is not None else torch.empty((m, n), dtype=torch.bfloat16)).fill_(1.0)

    def hybrid_launch(self, a, a_scale, b, b_scale, out, m, n, k, bias, device):
        self.calls.append(("hybrid", m, n, k, bias is not None, None))
        self.launch_out = out

    def native(self, a, a_scale, b, b_scale, m, n, k, *, bias=None, out=None):
        self.calls.append(("flydsl", m, n, k, bias is not None, out))
        return out.fill_(2.0)

    def aiter_asm(self, a, b, a_scale, b_scale, out, k, kernel_name=None):
        self.calls.append(("aiter", out.shape[0], out.shape[1], k, False, out))
        out.fill_(3.0)

    def aiter(self, a, b, a_scale, b_scale, m, n, k):
        self.calls.append(("aiter", m, n, k, False, None))
        return torch.full((m, n), 3.0, dtype=torch.bfloat16)


@pytest.fixture
def stubs(monkeypatch):
    st = _Stubs()
    monkeypatch.setattr(impl_module, "gemm_mxfp6_hybrid_flydsl_kernel", st.hybrid)
    monkeypatch.setattr(impl_module, "gemm_mxfp6_aiter_launch", st.hybrid_launch)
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


def _run(blobs, default_backend=None, bias=None, m=M, n=N, k=K):
    return _gemm_fp6(*blobs, m, n, k, torch.bfloat16, MX, bias, "aiter", default_backend)


def test_backends_registered_in_fallback_order():
    assert list(GEMMFP6KernelDispatcher._backends) == [NATIVE, AITER, HYBRID]
    entries = GEMMFP6KernelDispatcher._backends
    assert entries[HYBRID].impl is GEMMFP6FlydslHybridBackend
    assert entries[NATIVE].impl is GEMMFP6FlydslBackend
    assert entries[AITER].impl is GEMMFP6AITERBackend
    # AITER is only chosen explicitly or as the warned fallback, as in the MXFP4 GEMM: autotune races no AITER kernel.
    # The hybrid is opt-in: the process-wide autotune tunes the native kernel alone, and an opted-in call adds the
    # hybrid to its race (``_tune_candidates``).
    assert entries[NATIVE].autotune and not entries[AITER].autotune and not entries[HYBRID].autotune
    # opt-in: the native kernel is the default, the hybrid last in the fallback order
    assert impl_module._DEFAULT_BACKEND.backend == NATIVE


def test_default_is_the_native_backend_and_is_recorded(stubs):
    out = _run(_blobs())
    assert stubs.calls[0][0] == "flydsl" and out.dtype == torch.bfloat16
    assert _choices() == {("FLYDSL", "default"): 1}


def test_the_hybrid_is_opt_in_and_a_default_that_cannot_take_the_call_falls_back(stubs):
    """``default_backend=FLYDSL_HYBRID`` (``Float6QuantConfig.default_backend``) runs it, recorded as the default; a
    pin runs it as a USER pick."""
    _run(_blobs(), default_backend=HYBRID.value)
    assert stubs.calls[-1][0] == "hybrid" and _choices() == {("FLYDSL_HYBRID", "default"): 1}
    reset_dispatch_report()
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    _run(_blobs())
    assert stubs.calls[-1][0] == "hybrid" and _choices() == {("FLYDSL_HYBRID", "user"): 1}


def test_shortcut_records_its_pick(stubs, monkeypatch):
    """With every argument check passed (``_args_ok`` faked: the common case on a GPU) the shortcut runs the default
    backend without the dispatcher, and the dispatch report still has the pick."""
    monkeypatch.setattr(impl_module, "_args_ok", lambda *a, **k: True)
    _run(_blobs(), default_backend=HYBRID.value)
    assert stubs.calls[-1][:2] == ("hybrid", M) and _choices() == {("FLYDSL_HYBRID", "default"): 1}
    reset_dispatch_report()
    _run(_blobs())
    assert stubs.calls[-1][0] == "flydsl" and _choices() == {("FLYDSL", "default"): 1}


def test_out_variant_goes_through_the_same_dispatch(stubs):
    out = torch.zeros((M, N), dtype=torch.bfloat16)
    _gemm_fp6_out(*_blobs(), out, M, N, K, MX, None, False)
    assert stubs.calls == [("flydsl", M, N, K, False, out)] and bool((out == 2).all())
    assert _choices() == {("FLYDSL", "default"): 1}


def test_bias_reaches_the_epilogues(stubs):
    bias = torch.zeros(N, dtype=torch.bfloat16)
    _run(_blobs(), bias=bias, default_backend=HYBRID.value)
    assert stubs.calls[-1][:5] == ("hybrid", M, N, K, True)
    _run(_blobs(), bias=bias)
    assert stubs.calls[-1][:5] == ("flydsl", M, N, K, True)


def test_k_the_hybrid_entry_cannot_take_falls_back_to_the_native_kernel(stubs):
    """K = 384: the hybrid aiter entry needs K padded to 128 a multiple of 256; the native FLYDSL GEMM takes it (the
    same op, the same bits), as the default, or as the warned fallback of a hybrid default."""
    out = _run(_blobs(k=384), k=384)
    assert stubs.calls[0][0] == "flydsl" and bool((out == 2).all())
    assert _choices() == {("FLYDSL", "default"): 1}
    reset_dispatch_report()
    out = _run(_blobs(k=384), default_backend=HYBRID.value, k=384)
    assert stubs.calls[-1][0] == "flydsl" and _choices() == {("FLYDSL", "fallback"): 1}


def test_unaligned_operand_falls_back_to_aiter(stubs):
    blobs = _blobs(offset=8)
    for backend in (GEMMFP6FlydslHybridBackend, GEMMFP6FlydslBackend):
        assert not backend.can_handle(
            *blobs, m=M, n=N, k=K, out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE
        )
    out = _run(blobs)
    assert stubs.calls[0][0] == "aiter" and bool((out == 3).all())
    assert _choices() == {("AITER", "fallback"): 1}


def test_strict_dispatch_forbids_the_fallback(stubs, monkeypatch):
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _run(_blobs(offset=8))
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _run(_blobs(k=384), default_backend=HYBRID.value, k=384)
    assert not stubs.calls


def test_user_choice_wins_and_must_be_able_to_run(stubs):
    for backend, tag in ((AITER, "aiter"), (NATIVE, "flydsl"), (HYBRID, "hybrid")):
        GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP6)
        _run(_blobs())
        assert stubs.calls[-1][0] == tag and _choices()[(backend.name, "user")] == 1
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    with pytest.raises(ValueError, match="cannot handle"):
        _run(_blobs(k=384), k=384)
    GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, PrecisionType.FP6)
    with pytest.raises(ValueError, match="not registered"):
        _run(_blobs())


def test_names_parse_wherever_a_backend_is_named(monkeypatch):
    monkeypatch.setenv("PRIMUS_TURBO_GEMM_BACKEND", "fp6:flydsl_hybrid,fp8:turbo")
    GlobalBackendManager.reset()
    try:
        assert GlobalBackendManager.get_gemm_backend(PrecisionType.FP6).backend == HYBRID
        monkeypatch.setenv("PRIMUS_TURBO_GEMM_BACKEND", "fp6:flydsl")
        GlobalBackendManager.reset()
        assert GlobalBackendManager.get_gemm_backend(PrecisionType.FP6).backend == NATIVE
    finally:
        GlobalBackendManager.reset()


def test_config_default_backend_is_a_default_not_a_pin(stubs):
    _run(_blobs(), default_backend=AITER.value)
    assert stubs.calls[-1][0] == "aiter" and _choices() == {("AITER", "default"): 1}
    # an explicit choice beats the config's default
    GlobalBackendManager.set_gemm_backend(NATIVE, PrecisionType.FP6)
    _run(_blobs(), default_backend=AITER.value)
    assert stubs.calls[-1][0] == "flydsl" and _choices()[("FLYDSL", "user")] == 1
    # a default that cannot take the GEMM falls back, in the registered order
    GlobalBackendManager.reset()
    reset_dispatch_report()
    _run(_blobs(k=384), default_backend=HYBRID.value, k=384)
    assert _choices() == {("FLYDSL", "fallback"): 1}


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
    out = _run(blobs, default_backend=NATIVE.value, m=m, n=n, k=k)
    assert seen == [
        (0, 2 * tile, 0, 512, 512),
        (2 * tile, 2 * tile, 2 * tile_s, 512, 512),
        (4 * tile, tile, 4 * tile_s, 256, 256),
    ]
    assert [out[r, 0].item() for r in (0, 511, 512, 1023, 1024, 1279)] == [1, 1, 2, 2, 3, 3]


def test_autotune_candidates_never_include_aiter(stubs):
    """With a bias or without, the dispatcher's autotune candidates are the FlyDSL backends only (the native kernel, and
    the hybrid for a call that opted into it), so the tuned bits are the untuned ones whatever the installed aiter does
    with a bias."""
    bias = torch.zeros(N, dtype=torch.bfloat16)
    a, a_s, b_, b_s = _blobs()
    for b in (None, bias):
        kwargs = dict(
            a=a, a_scale=a_s, b=b_, b_scale=b_s, m=M, n=N, k=K, out_dtype=torch.bfloat16,
            granularity=ScalingGranularity.MX_BLOCKWISE, bias=b,
        )  # fmt: skip
        tune_candidates = GEMMFP6KernelDispatcher._tune_candidates
        # no opt-in (the process-wide switch alone): the native kernel; the hybrid only where the call opted in
        assert tune_candidates(**kwargs) == [GEMMFP6FlydslBackend]
        assert tune_candidates(hybrid_opt_in=True, **kwargs) == [
            GEMMFP6FlydslBackend,
            GEMMFP6FlydslHybridBackend,
        ]
        assert tune_candidates(hybrid_opt_in=False, **kwargs) == [GEMMFP6FlydslBackend]
        assert GEMMFP6AITERBackend.can_handle(**kwargs)  # still runs when chosen or as the fallback


def test_flydsl_hybrid_is_appended_to_backend_type():
    """``BackendType.value`` travels as an int through ``default_backend``: a new member must not shift the others."""
    assert [(b.name, b.value) for b in BackendType][:9] == [
        ("CK", 1),
        ("HIPBLASLT", 2),
        ("AITER", 3),
        ("TRITON", 4),
        ("DEEP_EP", 5),
        ("TURBO", 6),
        ("FLYDSL", 7),
        ("HIPKITTENS", 8),
        ("GLUON", 9),
    ]
    assert BackendType.FLYDSL_HYBRID.value == 10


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
        "fprop_weight_format",
    ]
    assert (
        Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2).dgrad_format
        is Format.E2M1_X2
    )
    with pytest.raises(ValueError, match="dgrad_format must be E2M3 or E2M1_X2"):
        Float6QuantConfig(dgrad_format=Format.E4M3)


def test_native_reads_only_aiters_layout(stubs):
    """The tilescale layout has one reader, FLYDSL_HYBRID: the native backend refuses it, which is why the plan
    packs AITER's layout unless the hybrid is the backend the dispatcher resolves for the GEMM (``mxfp6_gemm_layout``)."""
    kwargs = dict(m=M, n=N, k=K, out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE)
    assert GEMMFP6FlydslBackend.can_handle(*_blobs(), **kwargs)
    assert not GEMMFP6FlydslBackend.can_handle(*_blobs(), layout="tilescale", **kwargs)
    assert not GEMMFP6FlydslBackend.can_handle(*_blobs(), layout="fp4", **kwargs)


def test_float6_quant_config_default_backend_and_layout():
    config = Float6QuantConfig(default_backend=AITER, operand_layout="aiter")
    assert config.default_backend is AITER
    assert hash(config) == hash(Float6QuantConfig(default_backend=AITER, operand_layout="aiter"))
    assert Float6QuantConfig().default_backend is None and Float6QuantConfig().operand_layout == "auto"
    for cfg in (Float6QuantConfig(), config, Float6QuantConfig(default_backend=HYBRID)):
        text, env = cfg.__fx_repr__()
        assert eval(text, env) == cfg
    with pytest.raises(ValueError, match="default_backend must be a BackendType"):
        Float6QuantConfig(default_backend="flydsl")
    with pytest.raises(ValueError, match="operand_layout"):
        Float6QuantConfig(operand_layout="kblk")
    assert MXFP6_OPERAND_LAYOUTS == ("auto", "aiter", "tilescale")


def test_default_backend_is_one_of_the_fp6_backends():
    for ok in (HYBRID, NATIVE, AITER):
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

    aligned, misaligned = key(_blobs()), key(_blobs(offset=8))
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
