###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP6 operand layout as a quant-config field, Turbo's layout plan, and one FLYDSL backend for both layouts.

Host only (stubbed kernels, a pretend gfx950): ``Float6QuantConfig.operand_layout``; the plan rule
(``mxfp6_gemm_layout``, which resolves the dispatcher's backend and picks the layout from it, and
``mxfp6_shared_pack_layout``); the dispatcher (the native FLYDSL backend the default on AITER's layout, FLYDSL_HYBRID
opt-in and the reader of both, AITER the warned fallback and AITER's layout only, the tune key on the layout); biased
races without the candidates that round twice; the kernel-level choice on tilescale packs (its candidates, its
base when the switch is off or under capture, its margin); the byte maps that let the ``kblk`` entry read
tilescale packs. gfx950: FLYDSL on tilescale packs (both kernels, forced through the kernel-level race) against
AITER-layout bits; autotune on and off give the same bits; ``torch.compile`` of ``gemm_fp6`` without graph breaks
under each layout; CUDA-graph capture after an eager warm-up.
"""

import collections
import importlib

import pytest
import torch

import primus_turbo.pytorch.core.backend as backend_module
import primus_turbo.pytorch.core.tilescale as TS
from primus_turbo.flydsl.autotune import runtime as autotune_runtime
from primus_turbo.flydsl.gemm.tilescale import ts_gemm_hybrid_op
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_OPERAND_LAYOUTS,
    Float6QuantConfig,
    Format,
    ScalingGranularity,
    check_mxfp4_support,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    mxfp6_pack_sizes,
    tag_mxfp6_pack,
)

gemm_fp6_module = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp6")

MX = ScalingGranularity.MX_BLOCKWISE
requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 GEMMs require gfx950"
)
_MXFP4_OK, _MXFP4_REASON = check_mxfp4_support()
# The fp4 host-logic tests view bytes as torch.float4_e2m1fn_x2, which Primus-Turbo aliases to None without MXFP4.
requires_mxfp4 = pytest.mark.skipif(not _MXFP4_OK, reason=_MXFP4_REASON)


HYBRID, NATIVE = BackendType.FLYDSL_HYBRID, BackendType.FLYDSL
# The plan of a call that opts into the hybrid (``Float6QuantConfig.default_backend``).
OPT_IN = dict(default_backend=HYBRID)


@pytest.fixture(autouse=True)
def _clean_backend_state(monkeypatch):
    """A pretend gfx950: the plan resolves the dispatcher's backend on placeholder operands, which every backend's
    ``can_handle`` accepts only on that device."""
    monkeypatch.setattr(impl, "is_gfx950_device", lambda device: True)
    impl._PLAN_BACKEND.clear()
    GlobalBackendManager.reset()
    yield
    GlobalBackendManager.reset()
    impl._PLAN_BACKEND.clear()
    autotune_runtime.force(None)


@pytest.fixture
def fp4_tile(monkeypatch):
    """Pin the tile the FlyDSL MXFP4 GEMM would pick, as the plan reads it (``mxfp4_packed_scale_tile``), so a host
    test does not depend on the device's CU count. Returns a setter taking ``f(m, n, k) -> (block_m, block_n,
    b_ilv)``; the default pins the packers' 256 x 256 tile everywhere."""

    def pin(f=lambda m, n, k: (256, 256, TS.ts_b_ilv(k))):
        monkeypatch.setattr(impl, "mxfp4_packed_scale_tile", lambda m, n, k, **kw: f(m, n, k))
        impl._flydsl_reads_tilescale.cache_clear()

    pin()
    yield pin
    impl._flydsl_reads_tilescale.cache_clear()


# ── the config field ─────────────────────────────────────────────────────────────────────────────────────────


def test_operand_layout_values():
    assert MXFP6_OPERAND_LAYOUTS == ("auto", "aiter", "tilescale")
    assert Float6QuantConfig().operand_layout == "auto"
    for v in MXFP6_OPERAND_LAYOUTS:
        cfg = Float6QuantConfig(operand_layout=v)
        assert cfg == Float6QuantConfig(operand_layout=v) and hash(cfg) == hash(
            Float6QuantConfig(operand_layout=v)
        )
        text, globals_ = cfg.__fx_repr__()
        assert eval(text, globals_) == cfg  # noqa: S307 - the FX codegen round trip of an opaque value
    for bad in ("kblk", "ts_a", "AITER", ""):
        with pytest.raises(ValueError, match="operand_layout"):
            Float6QuantConfig(operand_layout=bad)


# ── the plan ─────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "mnk,auto,explicit_ts",
    [
        ((8192, 3072, 3072), "tilescale", True),  # on the table (K class 0)
        ((16384, 3072, 12288), "tilescale", True),
        ((8192, 3072, 1024), "tilescale", True),  # K below every class minimum: kblk
        ((8192, 3072, 3328), "tilescale", True),  # K not a multiple of 512: kblk
        ((768, 3072, 3072), "tilescale", True),
        ((8192, 3072, 3200), "aiter", False),  # K not a multiple of 256: nothing reads tilescale
        ((8192, 3000, 3072), "aiter", False),
        ((131072, 16384, 3072), "tilescale", True),  # a 4 GiB output: kblk in row chunks
    ],
)
def test_gemm_layout_rule(mnk, auto, explicit_ts):
    m, n, k = mnk
    # by default the native FLYDSL backend runs every GEMM, and it reads AITER's layout only
    assert impl.mxfp6_gemm_layout(m, n, k) == "aiter"
    assert impl.mxfp6_gemm_layout(m, n, k, bias=True) == "aiter"
    # opted into the hybrid: tilescale wherever it reads that layout
    assert impl.mxfp6_gemm_layout(m, n, k, **OPT_IN) == auto
    assert impl.mxfp6_gemm_layout(m, n, k, bias=True, **OPT_IN) == auto  # every K class has a bias kernel
    assert impl.mxfp6_gemm_layout(m, n, k, operand_layout="aiter", **OPT_IN) == "aiter"
    assert impl.mxfp6_hybrid_reads_tilescale(m, n, k) == explicit_ts
    if explicit_ts:
        assert impl.mxfp6_gemm_layout(m, n, k, operand_layout="tilescale", **OPT_IN) == "tilescale"
        with pytest.raises(ValueError, match="needs the FLYDSL_HYBRID backend.*resolves to FLYDSL"):
            impl.mxfp6_gemm_layout(m, n, k, operand_layout="tilescale")
    else:
        with pytest.raises(ValueError, match="reads tilescale"):
            impl.mxfp6_gemm_layout(m, n, k, operand_layout="tilescale", **OPT_IN)


def test_gemm_layout_off_table_switch(monkeypatch):
    """The off-table rule is one switch: off, ``auto`` packs tilescale only where a tilescale kernel serves the GEMM."""
    assert impl._AUTO_TILESCALE_OFF_TABLE
    monkeypatch.setattr(impl, "_AUTO_TILESCALE_OFF_TABLE", False)
    assert impl.mxfp6_gemm_layout(8192, 3072, 1024, **OPT_IN) == "aiter"
    assert impl.mxfp6_gemm_layout(8192, 3072, 3328, **OPT_IN) == "aiter"
    assert impl.mxfp6_gemm_layout(8192, 3072, 3072, **OPT_IN) == "tilescale"


def test_gemm_layout_fp4_and_bad_arguments():
    assert impl.mxfp6_gemm_layout(4096, 1024, 3072, precision="fp4") == "fp4"
    with pytest.raises(ValueError, match="no MXFP4 GEMM"):
        impl.mxfp6_gemm_layout(4096, 1024, 3200, precision="fp4")
    with pytest.raises(ValueError, match="precision"):
        impl.mxfp6_gemm_layout(4096, 1024, 3072, precision="fp8")
    with pytest.raises(ValueError, match="operand_layout"):
        impl.mxfp6_gemm_layout(4096, 1024, 3072, operand_layout="kblk")


def test_the_layout_is_planned_from_the_resolved_backend_setting():
    """``resolve`` first: a pinned backend decides, then autotune, then the default (``default_backend``, FLYDSL)."""
    m, n, k = 8192, 3072, 3072
    assert impl.mxfp6_resolved_backend(m, n, k) == NATIVE
    assert impl.mxfp6_resolved_backend(m, n, k, default_backend=HYBRID) == HYBRID
    # a pin beats the config's default, as in the dispatcher: the layout follows it
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    assert impl.mxfp6_gemm_layout(m, n, k) == "tilescale"
    assert impl.mxfp6_gemm_layout(m, n, k, default_backend=BackendType.AITER) == "tilescale"
    # the backends that read only AITER's layout: "auto" plans it, "tilescale" has no reader
    for backend in (BackendType.AITER, NATIVE):
        GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP6)
        assert impl.mxfp6_gemm_layout(m, n, k, **OPT_IN) == "aiter"
        assert impl.mxfp6_gemm_layout(m, n, k, operand_layout="aiter", **OPT_IN) == "aiter"
        with pytest.raises(ValueError, match=f"needs the FLYDSL_HYBRID backend.*resolves to {backend.name}"):
            impl.mxfp6_gemm_layout(m, n, k, operand_layout="tilescale", **OPT_IN)


def test_the_plan_follows_the_configs_default_backend():
    """``Float6QuantConfig.default_backend`` is the plan's default: only the hybrid reads tilescale."""
    m, n, k = 8192, 3072, 3072
    for backend in (BackendType.AITER, NATIVE, None):
        assert impl.mxfp6_gemm_layout(m, n, k, default_backend=backend) == "aiter"
    assert impl.mxfp6_linear_plan(m, n, k, config=Float6QuantConfig())[:3] == ("aiter",) * 3
    cfg = Float6QuantConfig(default_backend=HYBRID)
    assert impl.mxfp6_linear_plan(m, n, k, config=cfg)[:3] == ("tilescale",) * 3
    assert (
        impl.mxfp6_linear_plan(
            m, n, k, config=Float6QuantConfig(default_backend=HYBRID, operand_layout="aiter")
        )[:3]
        == ("aiter",) * 3
    )
    with pytest.raises(ValueError, match="needs the FLYDSL_HYBRID backend"):
        impl.mxfp6_linear_plan(m, n, k, config=Float6QuantConfig(operand_layout="tilescale"))


def _stub_profile(monkeypatch, times, raced):
    """``GEMMFP6KernelDispatcher.profile`` replaced by a table: ``times[(backend, layout)]``, recording what was raced."""

    def profile(cls, backend, **kwargs):
        raced.append((backend, kwargs["layout"]))
        return times[(backend, kwargs["layout"])]

    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "profile", classmethod(profile))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "_cache", impl.TuneCache(16))


def test_autotune_races_what_runs_hybrid_on_tilescale_against_native_on_aiters_layout(monkeypatch):
    """Autotune on and the hybrid opted in (``default_backend``; the process-wide switch alone does not opt in, see
    ``test_the_process_wide_autotune_alone_neither_plans_nor_races_the_hybrid``): the layout is planned by one race
    of the kernels that would run, FLYDSL_HYBRID on the tilescale layout against FLYDSL on AITER's (bit-identical;
    AITER is ``autotune=False``): tilescale where the hybrid wins, AITER's layout where it does not. The hybrid is
    never timed on its aiter entry to plan a tilescale GEMM."""
    backend_module.reset_dispatch_report()
    raced, times = [], {}
    _stub_profile(monkeypatch, times, raced)
    hybrid, native = impl.GEMMFP6FlydslHybridBackend, impl.GEMMFP6FlydslBackend
    m, n, k = 8192, 3072, 3072
    GlobalBackendManager.set_auto_tune(True)
    # (hybrid on tilescale, hybrid on aiter, native on aiter) -> the layout, and the backend the GEMM's dispatch picks
    cases = [
        ((1.0, 9.0, 2.0), "tilescale"),  # the tilescale kernel wins
        ((2.0, 9.0, 1.0), "aiter"),  # native wins on both layouts
        # the review's case: the hybrid's aiter entry beats native but its tilescale kernel does not: a race on the
        # aiter entry would plan tilescale and run the slower kernel
        ((3.0, 1.0, 2.0), "aiter"),
        ((2.0, 3.0, 2.0), "aiter"),  # a tie goes to the native kernel
    ]
    for (ts_time, aiter_time, native_time), layout in cases:
        times.clear()
        times.update(
            {(hybrid, "tilescale"): ts_time, (hybrid, "aiter"): aiter_time, (native, "aiter"): native_time}
        )
        raced.clear()
        impl._PLAN_BACKEND.clear()
        impl.GEMMFP6KernelDispatcher._cache.clear()
        assert impl.mxfp6_gemm_layout(m, n, k, **OPT_IN) == layout, (ts_time, aiter_time, native_time)
        # the first race is the plan's: what would run, each on its own layout; AITER is never raced
        assert set(raced[:4]) == {(hybrid, "tilescale"), (native, "aiter")}
        assert impl.GEMMFP6AITERBackend not in {b for b, _ in raced}
        # the plan's answer is the one race, not a second one on the same operands for the same shape
        raced.clear()
        assert impl.mxfp6_gemm_layout(m, n, k, **OPT_IN) == layout and raced == []
    # the plan is not a dispatch: it leaves nothing in the dispatch report
    assert [r for r in backend_module.dispatch_report() if r["dispatcher"] == "GEMMFP6KernelDispatcher"] == []
    # a per-op autotune request (``fp6:autotune``) is an opt-in and races as the global switch does with the default
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)
    times.update({(hybrid, "tilescale"): 1.0, (hybrid, "aiter"): 9.0, (native, "aiter"): 2.0})
    raced.clear()
    impl._PLAN_BACKEND.clear()
    impl.GEMMFP6KernelDispatcher._cache.clear()
    assert impl.mxfp6_gemm_layout(m, n, k) == "tilescale"
    assert set(raced[:4]) == {(hybrid, "tilescale"), (native, "aiter")}


def test_the_joined_pack_errors_remedy_holds_only_with_autotune_off(monkeypatch):
    """A joined pack (``mlp_proj_fp6`` over ``[o | act]``, ``linear_act_fp6``'s gradient) refuses AITER's layouts and its error tells
    the caller what plans the tilescale ones: the hybrid as ``default_backend``, no other backend pinned, and autotune off.
    Under autotune the plan takes the tilescale layouts only where the hybrid wins its race, so a caller that followed the
    first two and left autotune on can plan AITER's layouts and get the error again."""
    from primus_turbo.pytorch.kernels.gemm import fp6_a6w6_kernel_set as kernel_set
    from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import join_mlp_fp6_layouts

    hybrid, native = impl.GEMMFP6FlydslHybridBackend, impl.GEMMFP6FlydslBackend
    raced, times = [], collections.defaultdict(lambda: 1.0)
    _stub_profile(monkeypatch, times, raced)
    config = Float6QuantConfig(default_backend=HYBRID)
    m, n, k = 8192, 3072, 3072

    def error():
        impl._PLAN_BACKEND.clear()
        impl.GEMMFP6KernelDispatcher._cache.clear()
        layouts = join_mlp_fp6_layouts(impl.mxfp6_linear_plan(m, n, k, config=config))
        return layouts, kernel_set.joined_pack_error(layouts, m, 1536, 1536)

    layouts, why = error()  # autotune off: the opt-in alone plans tilescale
    assert "aiter" not in layouts and why is None
    times.update({(hybrid, "tilescale"): 2.0, (native, "aiter"): 1.0})  # the hybrid loses its race
    for turn_autotune_on in (
        lambda: GlobalBackendManager.set_auto_tune(True),
        lambda: GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True),
    ):
        GlobalBackendManager.reset()
        turn_autotune_on()
        layouts, why = error()
        assert layouts == "aiter,aiter,aiter" and why is not None
        assert (
            "with autotune off (set_auto_tune, PRIMUS_TURBO_AUTO_TUNE, an MXFP6 autotune request)" in why
            and "only where the hybrid wins its race" in why
        )
    GlobalBackendManager.reset()
    assert error()[1] is None  # the remedy, followed entirely, works


def test_a_candidate_that_raises_loses_the_plans_race(monkeypatch):
    hybrid = impl.GEMMFP6FlydslHybridBackend

    def profile(cls, backend, **kwargs):
        if backend is hybrid and kwargs["layout"] == "tilescale":
            raise RuntimeError("compile failed")
        return 1.0

    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "profile", classmethod(profile))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "_cache", impl.TuneCache(16))
    GlobalBackendManager.set_auto_tune(True)
    assert impl.mxfp6_gemm_layout(8192, 3072, 3072, **OPT_IN) == "aiter"


def test_the_plan_does_not_race_where_nothing_is_chosen_by_time(monkeypatch):
    """A pinned backend, autotune off and a graph capture all skip the race, as ``dispatch`` does."""
    raced = []
    _stub_profile(monkeypatch, collections.defaultdict(lambda: 1.0), raced)
    m, n, k = 8192, 3072, 3072
    assert impl.mxfp6_gemm_layout(m, n, k, **OPT_IN) == "tilescale"  # autotune off: the default decides
    GlobalBackendManager.set_auto_tune(True)
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)  # a pin beats autotune
    assert impl.mxfp6_gemm_layout(m, n, k) == "tilescale"
    GlobalBackendManager.set_gemm_backend(NATIVE, PrecisionType.FP6)
    assert impl.mxfp6_gemm_layout(m, n, k, **OPT_IN) == "aiter"
    GlobalBackendManager.reset()
    GlobalBackendManager.set_auto_tune(True)
    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "_is_graph_capturing", staticmethod(lambda: True))
    assert impl.mxfp6_gemm_layout(m, n, k, **OPT_IN) == "tilescale"  # captured: no race, the opted-in default
    assert impl.mxfp6_gemm_layout(m, n, k) == "aiter"  # captured: no race, the built-in default
    assert raced == []


def _forbid_the_hybrid(monkeypatch):
    """The hybrid must not be raced or planned: its plan race, its ``can_handle`` and any timing fail the test."""

    def fail(*a, **kw):
        raise AssertionError("FLYDSL_HYBRID was raced or planned without an opt-in")

    monkeypatch.setattr(impl, "_hybrid_on_tilescale_wins", fail)
    monkeypatch.setattr(impl.GEMMFP6FlydslHybridBackend, "can_handle", staticmethod(fail))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    raced = []
    monkeypatch.setattr(
        impl.GEMMFP6KernelDispatcher,
        "profile",
        classmethod(lambda cls, backend, **kw: raced.append(backend) or 1.0),
    )
    return raced


def test_the_process_wide_autotune_alone_neither_plans_nor_races_the_hybrid(monkeypatch):
    """``PRIMUS_TURBO_AUTO_TUNE=1`` with nothing MXFP6-specific is no opt-in: the plan answers AITER's layout (the native
    FLYDSL kernel's) for every shape, without the plan's race, without asking the hybrid anything, without a resolve."""
    raced = _forbid_the_hybrid(monkeypatch)
    GlobalBackendManager.set_auto_tune(True)
    for m, n, k in ((8192, 3072, 3072), (16384, 3072, 12288), (8192, 3072, 1024), (768, 3072, 3072)):
        assert impl.mxfp6_gemm_layout(m, n, k) == "aiter"
        assert impl.mxfp6_gemm_layout(m, n, k, bias=True) == "aiter"
    cfg = Float6QuantConfig()
    assert impl.mxfp6_linear_plan(8192, 3072, 3072, config=cfg)[:3] == ("aiter",) * 3
    assert impl._PLAN_BACKEND == collections.OrderedDict() and raced == []
    # the answer the dispatcher gives, and the layout of an explicit request, are the native kernel's as well
    assert impl.mxfp6_resolved_backend(8192, 3072, 3072) == NATIVE
    with pytest.raises(ValueError, match="needs the FLYDSL_HYBRID backend.*resolves to FLYDSL"):
        impl.mxfp6_gemm_layout(8192, 3072, 3072, operand_layout="tilescale")
    assert set(raced) <= {impl.GEMMFP6FlydslBackend}  # only the native kernel was ever timed


def test_the_default_plan_allocates_nothing_and_caches_nothing(monkeypatch):
    """No opt-in (autotune off, default config, or a pin to another backend): ``"auto"`` answers AITER's layout before
    resolving, so no operand blobs are allocated to ask ``can_handle`` and the plan cache gets no entry. An explicit
    ``operand_layout="tilescale"`` still resolves."""
    asked = []

    def forbidden(*a, **kw):
        asked.append(a[:4])
        raise AssertionError("the plan allocated operand blobs without an opt-in")

    monkeypatch.setattr(impl, "_plan_kwargs", forbidden)
    huge = (8192, 12288, 131072)  # a K = 131072 wgrad: about 1.2 GB per operand blob if it were allocated
    shapes = ((8192, 3072, 3072), (16384, 3072, 12288), (8192, 3072, 1024), (768, 3072, 3072), huge)
    for setup in (None, NATIVE, BackendType.AITER):
        GlobalBackendManager.reset()
        if setup is not None:
            GlobalBackendManager.set_gemm_backend(setup, PrecisionType.FP6)
        for m, n, k in shapes:
            assert impl.mxfp6_gemm_layout(m, n, k) == "aiter"
            assert impl.mxfp6_gemm_layout(m, n, k, bias=True, default_backend=NATIVE) == "aiter"
            assert impl.mxfp6_gemm_layout(m, n, k, default_backend=BackendType.AITER) == "aiter"
        assert impl.mxfp6_linear_plan(*huge, config=Float6QuantConfig())[:3] == ("aiter",) * 3
        assert len(impl._PLAN_BACKEND) == 0 and asked == []
    GlobalBackendManager.reset()
    with pytest.raises(AssertionError, match="allocated operand blobs"):  # the explicit request resolves
        impl.mxfp6_gemm_layout(8192, 3072, 3072, operand_layout="tilescale")
    assert len(asked) == 1
    with pytest.raises(AssertionError, match="allocated operand blobs"):  # and so does an opt-in
        impl.mxfp6_gemm_layout(8192, 3072, 3072, **OPT_IN)
    assert len(asked) == 2


def test_the_plan_cache_gets_an_entry_only_where_the_hybrid_is_opted_in():
    m, n, k = 8192, 3072, 3072
    impl.mxfp6_gemm_layout(m, n, k)
    GlobalBackendManager.set_gemm_backend(NATIVE, PrecisionType.FP6)
    impl.mxfp6_gemm_layout(m, n, k, **OPT_IN)  # a pin to another backend decides on its own: no opt-in
    assert len(impl._PLAN_BACKEND) == 0
    GlobalBackendManager.reset()
    impl.mxfp6_gemm_layout(m, n, k, **OPT_IN)
    assert len(impl._PLAN_BACKEND) == 1


def _set_env(monkeypatch, key, value):
    import primus_turbo.common.envs as envs

    monkeypatch.setenv(key, value)
    envs.reset_cache(key)
    GlobalBackendManager._clear_env_cache()


@pytest.mark.parametrize(
    "setting,default,opted_in",
    [
        ("none", None, False),
        ("none", NATIVE, False),
        ("none", BackendType.AITER, False),
        ("none", 0, False),
        ("none", HYBRID, True),  # Float6QuantConfig.default_backend
        ("none", HYBRID.value, True),  # the same, as the int the custom op carries
        ("process_wide", None, False),  # PRIMUS_TURBO_AUTO_TUNE=1 / set_auto_tune(True) alone
        ("process_wide", NATIVE, False),
        ("process_wide", HYBRID, True),
        ("pin_hybrid", None, True),
        ("pin_hybrid", NATIVE, True),  # a pin beats the default
        ("pin_native", None, False),
        ("pin_native", HYBRID, False),  # a pin to another backend decides alone: the hybrid cannot run
        ("pin_aiter", HYBRID, False),
        ("fp6_autotune", None, True),  # fp6:autotune
        ("fp6_autotune", NATIVE, True),
        ("fp8_autotune", None, False),  # another precision's slot
        ("fp8_autotune", HYBRID, True),
        ("env_pin_hybrid", None, True),
        ("env_fp6_autotune", None, True),
        ("env_fp8_autotune", None, False),
        ("env_process_wide", None, False),
    ],
)
def test_the_opt_in_predicate(monkeypatch, setting, default, opted_in):
    """One rule, read from the MXFP6 setting: the hybrid is pinned, or the FP6 slot asks for autotune, or
    ``default_backend`` is the hybrid. The process-wide autotune switch is not part of it."""
    set_backend = GlobalBackendManager.set_gemm_backend
    pins = {"pin_hybrid": HYBRID, "pin_native": NATIVE, "pin_aiter": BackendType.AITER}
    if setting == "process_wide":
        GlobalBackendManager.set_auto_tune(True)
    elif setting in pins:
        set_backend(pins[setting], PrecisionType.FP6)
    elif setting == "fp6_autotune":
        set_backend(None, PrecisionType.FP6, auto_tune=True)
    elif setting == "fp8_autotune":
        set_backend(None, PrecisionType.FP8, auto_tune=True)
    elif setting == "env_pin_hybrid":
        _set_env(monkeypatch, "PRIMUS_TURBO_GEMM_BACKEND", "fp6:flydsl_hybrid")
    elif setting == "env_fp6_autotune":
        _set_env(monkeypatch, "PRIMUS_TURBO_GEMM_BACKEND", "fp6:autotune")
    elif setting == "env_fp8_autotune":
        _set_env(monkeypatch, "PRIMUS_TURBO_GEMM_BACKEND", "fp8:autotune,fp6:flydsl")
    elif setting == "env_process_wide":
        _set_env(monkeypatch, "PRIMUS_TURBO_AUTO_TUNE", "1")
    assert impl._fp6_hybrid_opted_in(default) is opted_in


@pytest.mark.parametrize("setting", ["default_backend", "pin", "fp6_autotune", "fp6_autotune+process_wide"])
def test_an_opted_in_setting_plans_the_hybrid_as_before(monkeypatch, stubs, setting):
    """Every way to opt in plans tilescale where the hybrid takes the shape, and the GEMM then dispatches to the hybrid
    on the packs the plan asked for: the pick is FLYDSL_HYBRID by the setting that chose it (USER for a pin, DEFAULT for
    the config's default, AUTOTUNE for an autotune request), with the hybrid (``autotune=False``) as the autotune's
    candidate or the dispatcher's fallback where nothing else reads tilescale."""
    m, n, k = 512, 768, 3072
    default = None
    if setting == "default_backend":
        default = HYBRID
    elif setting == "pin":
        GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    else:
        GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)
        GlobalBackendManager.set_auto_tune("process_wide" in setting)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
        monkeypatch.setattr(  # the hybrid on tilescale is the fastest of everything timed
            impl.GEMMFP6KernelDispatcher,
            "profile",
            classmethod(
                lambda cls, backend, **kw: 1.0 if backend is impl.GEMMFP6FlydslHybridBackend else 2.0
            ),
        )
    backend_module.reset_dispatch_report()
    planned = impl.mxfp6_gemm_layout(m, n, k, default_backend=default)
    assert planned == "tilescale" and _picks() == {}
    blobs = _tagged(_ts_blobs(m, n, k), "ts_a", "ts_b")
    impl._gemm_fp6(
        *blobs, m, n, k, torch.bfloat16, MX.value, None, planned, None if default is None else default.value
    )
    source = {"default_backend": "default", "pin": "user"}.get(setting, "autotune")
    assert _picks() == {("FLYDSL_HYBRID", source): 1} and stubs == [("flydsl_ts", m, n, k, 0)]


def test_the_plan_compiles_and_the_opt_in_setting_is_guarded():
    """The opt-in is plain Python on the MXFP6 setting (``_fp6_hybrid_opted_in``), so ``torch.compile`` traces the plan
    without a graph break and recompiles when the setting changes: one compiled plan answers the setting in force."""
    cfg = Float6QuantConfig()
    torch._dynamo.reset()
    plan = torch.compile(
        lambda: impl.mxfp6_linear_plan(8192, 3072, 3072, config=cfg), backend="eager", fullgraph=True
    )
    try:
        assert plan()[:3] == ("aiter",) * 3
        GlobalBackendManager.set_auto_tune(True)  # the process-wide switch is not an opt-in
        assert plan()[:3] == ("aiter",) * 3
        GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
        assert plan()[:3] == ("tilescale",) * 3
        GlobalBackendManager.set_gemm_backend(NATIVE, PrecisionType.FP6)
        assert plan()[:3] == ("aiter",) * 3
        GlobalBackendManager.reset()
        assert plan()[:3] == ("aiter",) * 3
    finally:
        torch._dynamo.reset()


def test_the_plan_cache_is_a_bounded_lru(monkeypatch):
    monkeypatch.setattr(impl, "_PLAN_CACHE_SIZE", 3)
    shapes = [(256 * i, 3072, 3072) for i in range(1, 6)]
    for shape in shapes[:3]:
        impl.mxfp6_gemm_layout(*shape, **OPT_IN)
    assert len(impl._PLAN_BACKEND) == 3
    impl.mxfp6_gemm_layout(*shapes[0], **OPT_IN)  # most recently used again
    impl.mxfp6_gemm_layout(*shapes[3], **OPT_IN)  # evicts the least recently used: shapes[1]
    assert len(impl._PLAN_BACKEND) == 3
    kept = {key[:3] for key in impl._PLAN_BACKEND}
    assert kept == {shapes[0], shapes[2], shapes[3]}
    impl.mxfp6_gemm_layout(*shapes[4], **OPT_IN)
    assert len(impl._PLAN_BACKEND) == 3
    impl.clear_mxfp6_plan_cache()
    assert len(impl._PLAN_BACKEND) == 0


def test_clearing_the_dispatchers_caches_clears_the_plan():
    """``AutoKernelDispatcher.clear_all_caches()`` (what a re-tune calls) forgets the plan, whose race result would
    otherwise keep the old layout."""
    impl.mxfp6_gemm_layout(256, 3072, 3072, **OPT_IN)
    assert len(impl._PLAN_BACKEND) == 1
    backend_module.AutoKernelDispatcher.clear_all_caches()
    assert len(impl._PLAN_BACKEND) == 0


def test_the_plan_cache_survives_concurrent_threads(monkeypatch):
    """A ``get`` and an eviction of the same key in two threads must not raise (no ``get`` + ``move_to_end`` pair)."""
    import threading

    monkeypatch.setattr(impl, "_PLAN_CACHE_SIZE", 4)
    errors = []

    def hammer(offset):
        try:
            for i in range(3000):
                key = ((i + offset) % 9,)
                if impl._plan_cache_get(key) is None:
                    impl._plan_cache_put(key, (1, False, "FLYDSL"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(j,)) for j in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(impl._PLAN_BACKEND) <= 4 + len(
        threads
    )  # a put may overshoot by one per thread before it trims


def test_the_aiter_entry_takes_every_shape_the_tilescale_kernels_take():
    """A pinned FLYDSL_HYBRID is resolved on AITER's layout (``_plan_resolve_const``): every shape a tilescale kernel
    serves must also be one its aiter entry takes, or a pin would raise at plan time on a GEMM the kernel can run."""
    from primus_turbo.pytorch.kernels.gemm.gemm_tilescale_utils import (
        TILESCALE_KERNELS,
        tilescale_kernel_for,
    )

    checked = 0
    for kern in TILESCALE_KERNELS:
        k = kern.kmin
        while not kern.serves(256, 256, k):
            k += 128
        for k_step in range(4):  # the K class repeats every 12 K128 steps = 1536
            kk = k + 1536 * k_step
            for m in (256, 768, 8192, 16384):
                for n in (256, 3072, 12288):
                    if tilescale_kernel_for(m, n, kk, bias=kern.bias) is None:
                        continue
                    assert impl._hybrid_aiter_shape_ok(m, n, kk), (m, n, kk)
                    checked += 1
    assert checked > 100


def test_the_plan_resolves_once_per_shape_and_setting(monkeypatch):
    calls = []
    real = impl.GEMMFP6KernelDispatcher.resolve
    monkeypatch.setattr(
        impl.GEMMFP6KernelDispatcher,
        "resolve",
        classmethod(lambda cls, *a, **kw: calls.append(kw.get("record")) or real(*a, **kw)),
    )
    for _ in range(3):
        impl.mxfp6_gemm_layout(8192, 3072, 3072, **OPT_IN)
    assert calls == [False]  # not recorded in the dispatch report
    impl.mxfp6_gemm_layout(8192, 3072, 3072)  # no opt-in: AITER's layout, nothing resolved
    assert calls == [False]
    GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)  # another opted-in setting
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "profile", classmethod(lambda cls, backend, **kw: 1.0))
    impl.mxfp6_gemm_layout(8192, 3072, 3072)
    assert calls == [False] * 2
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)  # another one: a pin
    impl.mxfp6_gemm_layout(8192, 3072, 3072)
    impl.mxfp6_gemm_layout(8192, 3072, 3072)
    assert calls == [False] * 3


def test_a_hybrid_default_that_cannot_take_the_shape_plans_aiters_layout_and_warns_or_raises(monkeypatch):
    """A K the hybrid's aiter entry cannot take (384: padded K must be a multiple of 256) falls back to FLYDSL through
    the dispatcher at plan time: a warning, STRICT_DISPATCH raises, AITER's layout."""
    import primus_turbo.common.envs as envs

    warnings = []
    monkeypatch.setattr(backend_module.logger, "warning", lambda msg, *a, **kw: warnings.append(msg))
    assert (
        impl.mxfp6_gemm_layout(8192, 3072, 384, **OPT_IN) == "aiter"
    )  # not a tilescale shape: nothing to resolve
    assert warnings == []
    monkeypatch.setattr(impl, "_AUTO_TILESCALE_OFF_TABLE", True)
    monkeypatch.setattr(
        impl, "_auto_tilescale", lambda *a: True
    )  # force a resolve on a shape the hybrid rejects
    assert impl.mxfp6_gemm_layout(8192, 3072, 384, **OPT_IN) == "aiter"
    assert len(warnings) == 1 and "fallback backend FLYDSL" in warnings[0]
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    try:
        impl._PLAN_BACKEND.clear()
        with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
            impl.mxfp6_gemm_layout(8192, 3072, 384, **OPT_IN)
    finally:
        monkeypatch.delenv("PRIMUS_TURBO_STRICT_DISPATCH")
        envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")


def test_a_pinned_backend_that_cannot_take_the_gemm_raises_at_plan_time(monkeypatch):
    """A pin to the hybrid (an opt-in) resolves, so a GEMM it cannot take raises in the plan; so does an explicit
    ``operand_layout="tilescale"`` under any pin. A pin to another backend is no opt-in: ``"auto"`` plans AITER's layout
    without resolving it (the GEMM's own dispatch raises for a backend that is not registered)."""
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    monkeypatch.setattr(impl.GEMMFP6FlydslHybridBackend, "can_handle", staticmethod(lambda *a, **kw: False))
    with pytest.raises(ValueError, match="User specified backend FLYDSL_HYBRID cannot handle"):
        impl.mxfp6_gemm_layout(8192, 3072, 3072)
    GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, PrecisionType.FP6)
    assert impl.mxfp6_gemm_layout(8192, 3072, 3072) == "aiter"
    with pytest.raises(ValueError, match="not registered"):
        impl.mxfp6_gemm_layout(8192, 3072, 3072, operand_layout="tilescale")


def test_the_plan_from_env(monkeypatch):
    m, n, k = 8192, 3072, 3072
    for setting, layout in (
        ("fp6:aiter", "aiter"),
        ("fp6:flydsl", "aiter"),
        ("fp6:flydsl_hybrid", "tilescale"),
    ):
        monkeypatch.setenv("PRIMUS_TURBO_GEMM_BACKEND", setting)
        GlobalBackendManager.reset()
        impl._PLAN_BACKEND.clear()
        assert impl.mxfp6_gemm_layout(m, n, k) == layout, setting


def test_linear_plan_backward_precision_and_roles(fp4_tile):
    cfg = Float6QuantConfig(dgrad_format=Format.E2M1_X2, default_backend=HYBRID)
    fwd, dgrad, wgrad, packs = impl.mxfp6_linear_plan(8192, 3072, 3072, config=cfg)
    assert (fwd, dgrad, wgrad) == ("tilescale", "fp4", "tilescale")
    assert packs == {
        "a_k": "ts_a",
        "b_k": "ts_b",
        "b_n": "fp4_b",
        "g_n": "fp4_a",
        "g_m": "ts_a",
        "a_m": "ts_b",
    }


@requires_mxfp4
def test_fp4_gemms_use_the_contention_aware_n_tile(monkeypatch):
    """The ``layout="fp4"`` GEMMs launch without the 192-wide N tile (``allow_narrow_n_tile=False``, the launch
    ``Float4QuantConfig.use_contention_aware_launch`` asks for): the plan's tile check, the dispatch and the replay
    all carry it. On 256 CUs 3072 x 3072 x 8192 is a shape the default launch tiles 192 wide, so without the
    option this backward GEMM would raise in the plan (no backend reads the slabs there); with it FlyDSL reads
    the packers' 256 x 256 slabs."""
    from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel_stock as G

    monkeypatch.setattr(G, "_MXFP4_NCU", [256])
    impl._flydsl_reads_tilescale.cache_clear()
    try:
        m, n, k = 3072, 3072, 8192
        assert G.mxfp4_packed_scale_tile(m, n, k)[1] == 192
        assert G.mxfp4_packed_scale_tile(m, n, k, allow_narrow_n_tile=False)[1] == 256
        assert impl._flydsl_reads_tilescale(m, n, k)
    finally:
        impl._flydsl_reads_tilescale.cache_clear()
    a = torch.empty(m * k // 2, dtype=torch.uint8)
    out = torch.empty((m, n), dtype=torch.bfloat16)
    assert impl._fp4_kwargs(a, a, a, a, out, m, n, k)["allow_narrow_n_tile"] is False


def test_linear_plan_raises_where_flydsl_tiles_an_mxfp4_backward_narrower(fp4_tile, monkeypatch):
    """An MXFP4 backward GEMM whose shape the FlyDSL MXFP4 GEMM would tile 256 x 192 (no backend reads the
    packers' 256 x 256 MXFP4 slabs there) raises in the plan, whatever ``PRIMUS_TURBO_STRICT_DISPATCH`` says:
    running it in MXFP6 would change its precision, which is not a backend fallback. The message names the
    GEMM, the 256 x 256 layout and the two ways out. ``E2M3`` for that GEMM plans as ever, and nothing
    warns."""
    import primus_turbo.common.envs as envs

    warned = []
    monkeypatch.setattr(backend_module.logger, "warning", lambda msg, *a, **kw: warned.append(msg))
    f4, f6 = Format.E2M1_X2, Format.E2M3
    both = Float6QuantConfig(dgrad_format=f4, wgrad_format=f4, default_backend=HYBRID)
    fp4_tile(lambda m, n, k: (256, 192, 0))
    # dgrad is the 8192 x 4096 x 3072 GEMM, wgrad the 3072 x 4096 x 8192 one: the dgrad raises first
    with pytest.raises(ValueError) as exc:
        impl.mxfp6_linear_plan(8192, 3072, 4096, config=both)
    msg = str(exc.value)
    assert "dgrad GEMM 8192x4096x3072" in msg and "dgrad_format" in msg and "E2M1_X2" in msg
    assert "256 x 256 tilescale layout" in msg and "E2M3" in msg
    # both tiles: the one FlyDSL reads here and the one the packers wrote (they can differ in b_ilv alone)
    assert "(256, 192, 0)" in msg and f"(256, 256, {TS.ts_b_ilv(3072)})" in msg
    # only the wgrad narrow: it raises and names the wgrad
    fp4_tile(lambda m, n, k: (256, 192, 0) if m == 3072 else (256, 256, TS.ts_b_ilv(k)))
    with pytest.raises(ValueError, match=r"wgrad GEMM 3072x4096x8192 .*wgrad_format"):
        impl.mxfp6_linear_plan(8192, 3072, 4096, config=both)
    # E2M3 is unchanged: no MXFP4 GEMM, no tile read, the plan every other config gets, no warning
    fp4_tile(lambda m, n, k: (256, 192, 0))
    want = impl.mxfp6_linear_plan(8192, 3072, 4096, config=Float6QuantConfig(default_backend=HYBRID))
    for cfg in (
        Float6QuantConfig(dgrad_format=f6, wgrad_format=f6, default_backend=HYBRID),
        Float6QuantConfig(default_backend=HYBRID),
    ):
        assert impl.mxfp6_linear_plan(8192, 3072, 4096, config=cfg) == want
    assert want[1:3] == ("tilescale", "tilescale")
    # only the affected GEMM is MXFP4: the other one stays E2M3 and plans, the narrow one raises
    only_dgrad = Float6QuantConfig(dgrad_format=f4, default_backend=HYBRID)
    with pytest.raises(ValueError, match="dgrad GEMM"):
        impl.mxfp6_linear_plan(8192, 3072, 4096, config=only_dgrad)
    only_wgrad = Float6QuantConfig(wgrad_format=f4, default_backend=HYBRID)
    # only the dgrad GEMM (m == 8192) tiles narrow
    fp4_tile(lambda m, n, k: (256, 192, 0) if m == 8192 else (256, 256, TS.ts_b_ilv(k)))
    assert impl.mxfp6_linear_plan(8192, 3072, 4096, config=only_wgrad)[1:3] == ("tilescale", "fp4")
    # the same under STRICT_DISPATCH: the same error, not a different one
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    try:
        with pytest.raises(ValueError, match="E2M3"):
            impl.mxfp6_linear_plan(8192, 3072, 4096, config=both)
        fp4_tile()  # 256 x 256 everywhere: the MXFP4 GEMMs are served, nothing raises
        assert impl.mxfp6_linear_plan(8192, 3072, 4096, config=both)[1:3] == ("fp4", "fp4")
    finally:
        monkeypatch.delenv("PRIMUS_TURBO_STRICT_DISPATCH")
        envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    assert warned == []
    # a shape the MXFP4 GEMM cannot take at all still raises its own error (unchanged)
    with pytest.raises(ValueError, match="no MXFP4 GEMM"):
        impl.mxfp6_linear_plan(8192, 3072, 3200, config=both)


def test_a_refused_plan_leaves_the_weight_unflagged_for_main_grad(fp4_tile, monkeypatch):
    """``gemm_fp6`` plans before it flags the weight for the fused ``main_grad`` path (``grad_added_to_main_grad``), as
    ``mlp_fp6`` does: a plan that raises (here an MXFP4 backward GEMM no backend can read) leaves ``b`` as it was, for
    a caller that catches the error and carries on."""
    op = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp6")
    monkeypatch.setattr(op, "check_mxfp6_support", lambda device: (True, ""))
    f4 = Format.E2M1_X2
    cfg = Float6QuantConfig(dgrad_format=f4, wgrad_format=f4)
    a = torch.empty(512, 1024, dtype=torch.bfloat16)
    b = torch.empty(768, 1024, dtype=torch.bfloat16)
    b.main_grad = torch.empty_like(b)
    b.grad_added_to_main_grad = False
    fp4_tile(lambda m, n, k: (256, 192, 0))
    with pytest.raises(ValueError, match="E2M3"):
        op.FP6GemmMXFunction.forward(None, a, b, False, True, torch.bfloat16, cfg, "megatron")
    assert b.grad_added_to_main_grad is False


def test_mlp_fp6_raises_before_claiming_main_grad(fp4_tile, monkeypatch):
    """``mlp_fp6`` plans both linears before it claims the weights' ``main_grad`` (``grad_added_to_main_grad``): an
    MXFP4 backward GEMM no backend can read raises in the plan, names the GEMM, and leaves ``w1`` and ``w2`` as
    they were."""
    op = importlib.import_module("primus_turbo.pytorch.ops.mlp_fp6")
    monkeypatch.setattr(op, "check_mxfp6_support", lambda device: (True, ""))
    f4 = Format.E2M1_X2
    cfg = Float6QuantConfig(dgrad_format=f4, wgrad_format=f4)
    x = torch.empty(512, 1024, dtype=torch.bfloat16)
    w1 = torch.empty(768, 1024, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.empty(1024, 768, dtype=torch.bfloat16, requires_grad=True)
    for w in (w1, w2):
        w.main_grad = torch.empty_like(w)
        w.grad_added_to_main_grad = False
    fp4_tile(lambda m, n, k: (256, 192, 0))
    # fc1 is the 512 x 768 x 1024 linear: its dgrad is the 512 x 1024 x 768 GEMM
    with pytest.raises(ValueError, match=r"(?s)dgrad GEMM 512x1024x768 .*dgrad_format.*E2M3"):
        op.mlp_fp6(x, w1, None, w2, config=cfg, fuse_bgrad_accum_pattern="megatron")
    assert w1.grad_added_to_main_grad is False and w2.grad_added_to_main_grad is False


def test_fp4_replay_is_recorded_in_the_dispatch_report(monkeypatch):
    """A repeat ``layout="fp4"`` GEMM replays FLYDSL's launch without the dispatcher; the report still counts it, as the
    first dispatch did (the MXFP4 dispatcher's default pick)."""
    m, n, k = 512, 768, 3072
    a, a_s = (torch.empty(x, dtype=torch.uint8) for x in mxfp6_pack_sizes(m, k, "fp4_a"))
    b, b_s = (torch.empty(x, dtype=torch.uint8) for x in mxfp6_pack_sizes(n, k, "fp4_b"))
    out = torch.empty((m, n), dtype=torch.bfloat16)
    monkeypatch.setattr(impl, "gemm_mxfp4_prepacked_out", lambda *a, **kw: True)
    impl._FP4_ON_FLYDSL.add((a.get_device(), m, n, k))
    GlobalBackendManager.reset()
    backend_module.reset_dispatch_report()
    try:
        assert impl._fp4_replay(a, a_s, b, b_s, out, m, n, k)
        rows = [r for r in backend_module.dispatch_report() if r["dispatcher"] == "GEMMFP4KernelDispatcher"]
        assert [(r["backend"], r["source"], r["calls"]) for r in rows] == [("FLYDSL", "default", 1)]
        monkeypatch.setattr(
            impl, "gemm_mxfp4_prepacked_out", lambda *a, **kw: False
        )  # no recorded launch yet
        assert not impl._fp4_replay(a, a_s, b, b_s, out, m, n, k)
        assert sum(r["calls"] for r in backend_module.dispatch_report()) == 1
    finally:
        impl._FP4_ON_FLYDSL.discard((a.get_device(), m, n, k))
        backend_module.reset_dispatch_report()


@pytest.mark.parametrize("via_env", [False, True])
@pytest.mark.parametrize("backend", [BackendType.HIPBLASLT, BackendType.AITER])
def test_explicit_fp4_backend_that_cannot_read_the_packs_raises(fp4_tile, monkeypatch, backend, via_env):
    """An MXFP4 GEMM backend set explicitly (env or code) to one that cannot read the packers' MXFP4 directions makes
    an E2M1_X2 backward raise when it is planned, naming the setting; no silent fallback to MXFP6. A shape FlyDSL tiles
    narrower (no setting) raises too, with its own message (the test above); FLYDSL set explicitly is unchanged."""
    import primus_turbo.common.envs as envs

    f4 = Format.E2M1_X2
    cfg = Float6QuantConfig(dgrad_format=f4, wgrad_format=f4, default_backend=HYBRID)
    if via_env:
        monkeypatch.setenv("PRIMUS_TURBO_GEMM_BACKEND", f"fp4:{backend.name.lower()}")
        envs.reset_cache("PRIMUS_TURBO_GEMM_BACKEND")
    else:
        GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP4)
    try:
        with pytest.raises(ValueError, match=f"MXFP4 GEMM backend is set to {backend.name}.*FLYDSL"):
            impl.mxfp6_linear_plan(8192, 3072, 3072, config=cfg)
        # on a shape the tile check would refuse as well, the backend setting is what is reported (it is checked first)
        fp4_tile(lambda m, n, k: (256, 192, 0))
        with pytest.raises(ValueError, match=f"MXFP4 GEMM backend is set to {backend.name}.*FLYDSL"):
            impl.mxfp6_linear_plan(8192, 3072, 3072, config=cfg)
        # an MXFP6 backward does not read the MXFP4 setting
        assert (
            impl.mxfp6_linear_plan(8192, 3072, 3072, config=Float6QuantConfig(default_backend=HYBRID))[1:3]
            == ("tilescale",) * 2
        )
    finally:
        monkeypatch.delenv("PRIMUS_TURBO_GEMM_BACKEND", raising=False)
        envs.reset_cache("PRIMUS_TURBO_GEMM_BACKEND")
    fp4_tile()
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP4)
    assert impl.mxfp6_linear_plan(8192, 3072, 3072, config=cfg)[1:3] == ("fp4", "fp4")
    GlobalBackendManager.reset()
    GlobalBackendManager.set_auto_tune(True)
    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "profile", classmethod(lambda cls, backend, **kw: 1.0))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    assert impl.mxfp6_linear_plan(8192, 3072, 3072, config=cfg)[1:3] == ("fp4", "fp4")


def test_fp4_blobs_must_be_aligned():
    m, n, k = 256, 512, 1024
    sizes = (*mxfp6_pack_sizes(m, k, "fp4_a"), *mxfp6_pack_sizes(n, k, "fp4_b"))
    blobs = [torch.zeros(x, dtype=torch.uint8) for x in sizes]
    impl._validate_blobs(*blobs, m, n, k, layout="fp4")
    shifted = torch.zeros(blobs[1].numel() + 16, dtype=torch.uint8)[4 : 4 + blobs[1].numel()]
    with pytest.raises(ValueError, match="a_scale must start 16-byte aligned"):
        impl._validate_blobs(blobs[0], shifted, *blobs[2:], m, n, k, layout="fp4")


def test_pack_roles_and_shared_packs():
    assert impl.mxfp6_pack_role("aiter", True) == impl.mxfp6_pack_role("aiter", False) == "aiter"
    assert (impl.mxfp6_pack_role("tilescale", True), impl.mxfp6_pack_role("tilescale", False)) == (
        "ts_a",
        "ts_b",
    )
    assert (impl.mxfp6_pack_role("fp4", True), impl.mxfp6_pack_role("fp4", False)) == ("fp4_a", "fp4_b")
    with pytest.raises(ValueError, match="layout"):
        impl.mxfp6_pack_role("kblk", True)
    assert impl.mxfp6_shared_pack_layout(["tilescale", "tilescale"], True) == "ts_a"
    assert impl.mxfp6_shared_pack_layout(["fp4", "fp4"], False) == "fp4_b"
    assert impl.mxfp6_shared_pack_layout(["tilescale", "aiter"], True) is None
    assert impl.mxfp6_shared_pack_layout(["tilescale", "fp4"], True) is None


# ── the dispatcher (stubbed kernels) ─────────────────────────────────────────────────────────────────────────


def _ts_blobs(m, n, k, offset=0):
    return tuple(
        torch.empty(size + offset, dtype=torch.uint8)[offset:]
        for size in (*mxfp6_pack_sizes(m, k, "ts_a"), *mxfp6_pack_sizes(n, k, "ts_b"))
    )


def _aiter_blobs(m, n, k):
    return tuple(
        torch.empty(size, dtype=torch.uint8) for size in (*mxfp6_pack_sizes(m, k), *mxfp6_pack_sizes(n, k))
    )


@pytest.fixture
def stubs(monkeypatch):
    """Every kernel replaced by a recorder, on a pretend gfx950: ``hybrid`` is FLYDSL_HYBRID's aiter entry,
    ``flydsl`` the native FLYDSL GEMM."""
    calls = []

    class _Aiter:
        @staticmethod
        def gemm_a6w6(a, b, a_scale, b_scale, m, n, k, bias=None):
            calls.append(("aiter", m, n, k))
            return torch.zeros((m, n), dtype=torch.bfloat16)

        @staticmethod
        def gemm_a6w6_asm(a, b, a_scale, b_scale, out, k, kernel_name=None, bias=None):
            calls.append(("aiter_out", *out.shape, k))
            out.zero_()

    def hybrid(a, a_scale, b, b_scale, *, m, n, k, bias=None, out=None):
        calls.append(("hybrid", m, n, k))
        return (out if out is not None else torch.empty((m, n), dtype=torch.bfloat16)).zero_()

    def native(a, a_scale, b, b_scale, m, n, k, *, bias=None, out=None):
        calls.append(("flydsl", m, n, k))
        return out.zero_()

    def hybrid_ts(a, a_scale, b, b_scale, out, k, *, ts_kcls, bias=None):
        calls.append(("flydsl_ts", *out.shape, k, ts_kcls))
        out.zero_()

    monkeypatch.setattr(impl, "get_aiter", lambda: _Aiter)
    monkeypatch.setattr(impl, "gemm_mxfp6_hybrid_flydsl_kernel", hybrid)
    monkeypatch.setattr(impl, "gemm_mxfp6_native_flydsl_kernel", native)
    monkeypatch.setattr(impl, "gemm_mxfp6_tilescale_flydsl_kernel", hybrid_ts)
    monkeypatch.setattr(impl, "is_gfx950_device", lambda device: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    impl.aiter_has_a6w6_bias_epilogue.cache_clear()
    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "_cache", impl.TuneCache(16))
    yield calls
    getattr(impl.aiter_has_a6w6_bias_epilogue, "cache_clear", lambda: None)()


def test_tilescale_layout_runs_on_the_hybrid_backend(stubs):
    m, n, k = 512, 768, 3072
    out = impl._gemm_fp6(*_ts_blobs(m, n, k), m, n, k, torch.bfloat16, MX.value, None, "tilescale")
    assert out.shape == (m, n) and stubs == [("flydsl_ts", m, n, k, 0)]
    stubs.clear()
    impl._gemm_fp6(*_ts_blobs(m, n, 1024), m, n, 1024, torch.bfloat16, MX.value, None, "tilescale")
    assert stubs == [("flydsl_ts", m, n, 1024, None)]  # off the tilescale table: kblk


def test_a_tilescale_gemm_the_hybrid_refuses_at_run_time_says_why(stubs):
    """The plan packs tilescale only where the hybrid takes the GEMM, but ``out`` is not known then: a tilescale call the
    hybrid refuses (here a blob that is not 16-byte aligned) has no other reader, and the error says so."""
    m, n, k = 512, 768, 3072
    for default in (None, HYBRID.value):
        with pytest.raises(ValueError, match="nothing can read the operands"):
            impl._gemm_fp6(
                *_ts_blobs(m, n, k, offset=8), m, n, k, torch.bfloat16, MX.value, None, "tilescale", default
            )
    assert stubs == []


def test_the_refusal_explanation_is_keyed_on_the_dispatchers_message(stubs):
    """``_dispatch`` explains a refused tilescale GEMM by recognising the base dispatcher's "No compatible backend"
    error. The base message itself must keep that prefix: if it is reworded, the explanation would silently drop."""
    m, n, k = 512, 768, 3072
    kw = impl._dispatch_kwargs(*_ts_blobs(m, n, k, offset=8), m, n, k, None, None, "tilescale")  # unaligned
    for call in (
        lambda: impl.GEMMFP6KernelDispatcher.dispatch(impl._DEFAULT_BACKEND, None, **kw),
        lambda: impl.GEMMFP6KernelDispatcher.resolve(NATIVE, None, **kw),
    ):
        with pytest.raises(ValueError) as base:
            call()
        assert str(base.value).startswith(impl._NO_COMPATIBLE_BACKEND), str(base.value)[:80]
    with pytest.raises(ValueError, match="nothing can read the operands"):
        impl._dispatch(**kw)
    assert stubs == []


def test_aiter_reads_only_its_own_layout(stubs):
    m, n, k = 512, 768, 3072
    kw = dict(m=m, n=n, k=k, out_dtype=torch.bfloat16, granularity=MX)
    aiter, flydsl = impl.GEMMFP6AITERBackend, impl.GEMMFP6FlydslHybridBackend
    assert not aiter.can_handle(*_ts_blobs(m, n, k), layout="tilescale", **kw)
    assert not aiter.can_handle(*_aiter_blobs(m, n, k), layout="tilescale", **kw)
    assert flydsl.can_handle(*_ts_blobs(m, n, k), layout="tilescale", **kw)
    # the sizes identify the layout: AITER blobs handed as tilescale, and the reverse, are refused
    assert not flydsl.can_handle(*_aiter_blobs(m, n, k), layout="tilescale", **kw)
    assert not flydsl.can_handle(*_ts_blobs(m, n, k), layout="aiter", **kw)
    assert not flydsl.can_handle(*_ts_blobs(m, n, k, offset=8), layout="tilescale", **kw)  # unaligned
    GlobalBackendManager.set_gemm_backend(BackendType.AITER, PrecisionType.FP6)
    with pytest.raises(ValueError, match="AITER cannot handle"):
        impl._gemm_fp6(*_ts_blobs(m, n, k), m, n, k, torch.bfloat16, MX.value, None, "tilescale")
    assert stubs == []


def test_can_handle_checks_bias_out_and_empty_shapes(stubs):
    """Both backends refuse (rather than raise on) a bias or out the op bodies would reject, and empty dims."""
    m, n, k = 512, 768, 3072
    kw = dict(m=m, n=n, k=k, out_dtype=torch.bfloat16, granularity=MX)
    bias = torch.zeros(n, dtype=torch.bfloat16)
    out = torch.empty((m, n), dtype=torch.bfloat16)
    for backend, blobs, layout in (
        (impl.GEMMFP6AITERBackend, _aiter_blobs, "aiter"),
        (impl.GEMMFP6FlydslHybridBackend, _aiter_blobs, "aiter"),
        (impl.GEMMFP6FlydslHybridBackend, _ts_blobs, "tilescale"),
    ):

        def ok(mnk=(m, n, k), backend=backend, blobs=blobs, layout=layout, **extra):
            return backend.can_handle(*blobs(*mnk), layout=layout, **{**kw, **dict(zip("mnk", mnk))}, **extra)

        assert ok(bias=bias, out=out), (backend, layout)
        bad = [
            ok(bias=bias.float()),
            ok(bias=bias[:-1]),
            ok(bias=bias.view(1, n)),
            ok(out=out.float()),
            ok(out=out[:256]),
            ok(out=torch.empty((n, m), dtype=torch.bfloat16).t()),
            ok(mnk=(m, 0, k)),
            ok(mnk=(0, n, k)),
        ]
        assert not any(bad), (backend, layout, bad)


def test_aiter_layout_default_and_warned_fallback(stubs, monkeypatch):
    warnings = []
    monkeypatch.setattr(backend_module.logger, "warning", lambda msg, *a, **kw: warnings.append(msg))
    # the default is the native FLYDSL GEMM; the hybrid is opt-in
    impl._gemm_fp6(*_aiter_blobs(256, 512, 512), 256, 512, 512, torch.bfloat16, MX.value, None)
    assert stubs == [("flydsl", 256, 512, 512)] and warnings == []
    stubs.clear()
    impl._gemm_fp6(
        *_aiter_blobs(256, 512, 512), 256, 512, 512, torch.bfloat16, MX.value, None, "aiter", HYBRID.value
    )
    assert stubs == [("hybrid", 256, 512, 512)] and warnings == []
    stubs.clear()
    # K = 384: the hybrid aiter entry needs K padded to 128 a multiple of 256, so a hybrid default falls back to the
    # native FLYDSL GEMM (the same op's fallback, same bits), with a warning
    impl._gemm_fp6(
        *_aiter_blobs(256, 512, 384), 256, 512, 384, torch.bfloat16, MX.value, None, "aiter", HYBRID.value
    )
    assert stubs == [("flydsl", 256, 512, 384)]
    assert len(warnings) == 1 and "fallback backend FLYDSL" in warnings[0]
    stubs.clear()
    # an operand no FlyDSL backend can read (not 16-byte aligned): AITER, with a warning
    blobs = tuple(
        torch.empty(x + 64, dtype=torch.uint8)[8 : 8 + x]
        for x in (*mxfp6_pack_sizes(256, 512), *mxfp6_pack_sizes(512, 512))
    )
    impl._gemm_fp6(*blobs, 256, 512, 512, torch.bfloat16, MX.value, None)
    assert stubs == [("aiter", 256, 512, 512)]
    assert len(warnings) == 2 and "fallback backend AITER" in warnings[1]


# ── the layout tag, and the dispatch report of the plan's choices ────────────────────────────────────────────


def _tagged(blobs, a_role, b_role):
    tag_mxfp6_pack(a_role, *blobs[:2])
    tag_mxfp6_pack(b_role, *blobs[2:])
    return blobs


def test_tags_follow_the_roles_and_every_backend_checks_them(stubs):
    m, n, k = 512, 768, 3072
    kw = dict(m=m, n=n, k=k, out_dtype=torch.bfloat16, granularity=MX)
    aiter, native, hybrid = (
        impl.GEMMFP6AITERBackend,
        impl.GEMMFP6FlydslBackend,
        impl.GEMMFP6FlydslHybridBackend,
    )
    ts = _tagged(_ts_blobs(m, n, k), "ts_a", "ts_b")
    ai = _tagged(_aiter_blobs(m, n, k), "aiter", "aiter")
    # tilescale-tagged operands: only the hybrid reads them; the native and AITER backends reject them whatever
    # ``layout`` says (a mismatch makes dispatch raise instead of misreading the bytes)
    assert hybrid.can_handle(*ts, layout="tilescale", **kw)
    for backend in (aiter, native):
        assert not backend.can_handle(*ts, layout="tilescale", **kw)
        assert not backend.can_handle(*ts, layout="aiter", **kw)
        assert backend.can_handle(*ai, layout="aiter", **kw)
    assert hybrid.can_handle(*ai, layout="aiter", **kw)
    assert not hybrid.can_handle(*ts, layout="aiter", **kw)  # the right bytes, claimed as AITER's
    # the roles matter: a ts_a pack in the B slot (same size) is rejected by every backend
    swapped = (*ts[:2], *_tagged(_ts_blobs(m, n, k)[:2], "ts_a", "ts_a")[:2])
    assert not hybrid.can_handle(*swapped, layout="tilescale", **kw)
    # a blob with no tag is judged by its size, as before
    assert hybrid.can_handle(*_ts_blobs(m, n, k), layout="tilescale", **kw)
    # a pin that cannot read the tag raises through the dispatcher, no kernel runs
    for backend in (BackendType.AITER, NATIVE):
        GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP6)
        with pytest.raises(ValueError, match=f"{backend.name} cannot handle"):
            impl._gemm_fp6(*ts, m, n, k, torch.bfloat16, MX.value, None, "tilescale")
    assert stubs == []
    GlobalBackendManager.reset()
    with pytest.raises(ValueError, match="packed as 'ts_a', but layout 'tilescale' reads 'ts_b' there"):
        impl._gemm_fp6(*swapped, m, n, k, torch.bfloat16, MX.value, None, "tilescale")


def _picks():
    return {
        (r["backend"], r["source"]): r["calls"]
        for r in backend_module.dispatch_report()
        if r["dispatcher"] == "GEMMFP6KernelDispatcher"
    }


@pytest.mark.parametrize(
    "setup,default_backend,layout,expect",
    [
        ("none", None, "aiter", ("FLYDSL", "default")),  # the built-in default: native, AITER's layout
        ("none", HYBRID, "tilescale", ("FLYDSL_HYBRID", "default")),  # the soft opt-in
        ("pin", None, "tilescale", ("FLYDSL_HYBRID", "user")),  # a pin
        ("pin", NATIVE, "tilescale", ("FLYDSL_HYBRID", "user")),  # a pin beats the config's default
    ],
)
def test_planned_layout_then_dispatch_report(stubs, setup, default_backend, layout, expect):
    """The plan resolves, the packs are written in its layout, the GEMM then dispatches: the report has the GEMM's
    pick once (the plan records nothing), as FLYDSL by default and FLYDSL_HYBRID where opted in."""
    m, n, k = 512, 768, 3072
    if setup == "pin":
        GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    backend_module.reset_dispatch_report()
    planned = impl.mxfp6_gemm_layout(m, n, k, default_backend=default_backend)
    assert planned == layout and _picks() == {}
    blobs = _ts_blobs(m, n, k) if planned == "tilescale" else _aiter_blobs(m, n, k)
    _tagged(blobs, *impl.MXFP6_GEMM_LAYOUTS[planned])
    dv = None if default_backend is None else default_backend.value
    impl._gemm_fp6(*blobs, m, n, k, torch.bfloat16, MX.value, None, planned, dv)
    assert _picks() == {expect: 1}


def test_autotune_dispatch_report_has_the_autotune_source(stubs, monkeypatch):
    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "profile", classmethod(lambda cls, backend, **kw: {
        impl.GEMMFP6FlydslHybridBackend: 1.0}.get(backend, 2.0)))  # fmt: skip
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    GlobalBackendManager.set_auto_tune(True)
    m, n, k = 512, 768, 3072
    backend_module.reset_dispatch_report()
    planned = impl.mxfp6_gemm_layout(m, n, k, **OPT_IN)
    assert planned == "tilescale" and _picks() == {}
    blobs = _tagged(_ts_blobs(m, n, k), "ts_a", "ts_b")
    impl._gemm_fp6(*blobs, m, n, k, torch.bfloat16, MX.value, None, planned, HYBRID.value)
    assert _picks() == {("FLYDSL_HYBRID", "autotune"): 1}


def test_tune_key_carries_the_layout():
    key = impl.GEMMFP6KernelDispatcher.make_key
    args = dict(m=256, n=256, k=256, out_dtype=torch.bfloat16, granularity=MX)
    assert key(**args) != key(layout="tilescale", **args)
    assert key(**args) == key(layout="aiter", **args)


def _race(stubs, monkeypatch, bias, epilogue, times, into_out=False, setting="default_backend"):
    """Run one autotuned AITER-layout GEMM with the timings ``times`` per backend; returns the raced backends
    and the winner's calls. ``setting``: what the MXFP6 setting says about the hybrid, on top of the process-wide
    switch (on in every case but ``"slot"``): ``"none"``, ``"default_backend"`` (the config's default is the hybrid) or
    ``"slot"`` (``fp6:autotune``, the per-op request)."""
    raced = []

    def profile(cls, backend, **kwargs):
        raced.append(backend)
        return times[backend]

    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "profile", classmethod(profile))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(impl, "aiter_has_a6w6_bias_epilogue", lambda entry="gemm_a6w6": epilogue)
    GlobalBackendManager.reset()
    GlobalBackendManager.set_auto_tune(setting != "slot")
    if setting == "slot":
        GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)
    default = HYBRID.value if setting == "default_backend" else None
    m, n, k = 256, 512, 512
    b = torch.zeros(n, dtype=torch.bfloat16) if bias else None
    out = torch.empty((m, n), dtype=torch.bfloat16) if into_out else None
    impl.GEMMFP6KernelDispatcher._cache.clear()
    stubs.clear()
    if into_out:
        impl._gemm_fp6_out(*_aiter_blobs(m, n, k), out, m, n, k, MX.value, b, False, "aiter", default)
    else:
        impl._gemm_fp6(*_aiter_blobs(m, n, k), m, n, k, torch.bfloat16, MX.value, b, "aiter", default)
    return set(raced), [c[0] for c in stubs]


@pytest.mark.parametrize("into_out", [False, True])
@pytest.mark.parametrize("setting", ["default_backend", "slot"])
def test_autotune_never_races_aiter(stubs, monkeypatch, into_out, setting):
    """AITER is registered with ``autotune=False`` (the MXFP4 GEMM's precedent): whatever the installed aiter does with a
    bias, and however fast it is, autotune races the two FlyDSL backends only (where the setting opted into the
    hybrid), so the tuned bits are the untuned ones."""
    aiter, hybrid, native = (
        impl.GEMMFP6AITERBackend,
        impl.GEMMFP6FlydslHybridBackend,
        impl.GEMMFP6FlydslBackend,
    )
    fast_aiter = {aiter: 1.0, hybrid: 2.0, native: 3.0}
    for bias, epilogue in ((False, False), (True, False), (True, True)):
        raced, ran = _race(stubs, monkeypatch, bias, epilogue, fast_aiter, into_out, setting)
        assert raced == {hybrid, native} and ran[-1] == "hybrid", (bias, epilogue)
    # the two FlyDSL kernels give the same bits, so they are raced against each other freely
    raced, ran = _race(
        stubs, monkeypatch, True, False, {hybrid: 3.0, native: 2.0, aiter: 1.0}, into_out, setting
    )
    assert ran[-1] == "flydsl"


@pytest.mark.parametrize("into_out", [False, True])
def test_the_process_wide_autotune_alone_races_the_native_kernel_only(stubs, monkeypatch, into_out):
    """``PRIMUS_TURBO_AUTO_TUNE=1`` with no MXFP6 setting is not an opt-in: FLYDSL_HYBRID is not a candidate, however
    fast it is (as before it existed, AITER registered ``autotune=False`` made the native kernel the only one)."""
    aiter, hybrid, native = (
        impl.GEMMFP6AITERBackend,
        impl.GEMMFP6FlydslHybridBackend,
        impl.GEMMFP6FlydslBackend,
    )
    for bias in (False, True):
        raced, ran = _race(
            stubs, monkeypatch, bias, False, {aiter: 1.0, hybrid: 0.5, native: 3.0}, into_out, "none"
        )
        assert raced == {native} and ran[-1] == "flydsl", bias


def test_a_tuned_choice_is_not_shared_between_calls_that_opted_in_and_calls_that_did_not(stubs, monkeypatch):
    """The tune key carries the opt-in: the hybrid won the opted-in call's race, and the same shape without the opt-in
    then runs the native kernel instead of replaying that winner from the cache."""
    hybrid, native = impl.GEMMFP6FlydslHybridBackend, impl.GEMMFP6FlydslBackend
    times = {hybrid: 1.0, native: 2.0, impl.GEMMFP6AITERBackend: 9.0}
    raced, ran = _race(stubs, monkeypatch, False, False, times, setting="default_backend")
    assert raced == {hybrid, native} and ran[-1] == "hybrid"
    m, n, k = 256, 512, 512
    for opt_in, expect in ((True, "hybrid"), (False, "flydsl")):
        stubs.clear()
        default = HYBRID.value if opt_in else None
        impl._gemm_fp6(*_aiter_blobs(m, n, k), m, n, k, torch.bfloat16, MX.value, None, "aiter", default)
        assert [c[0] for c in stubs] == [expect], opt_in
    key = impl.GEMMFP6KernelDispatcher.make_key
    args = dict(m=m, n=n, k=k, out_dtype=torch.bfloat16, granularity=MX)
    assert key(hybrid_opt_in=True, **args) != key(**args) and key(hybrid_opt_in=False, **args) == key(**args)


def test_tilescale_layout_races_nothing_but_flydsl(stubs, monkeypatch):
    """Where the hybrid is opted in, a tilescale GEMM's autotune has the hybrid as its only candidate (only it reads
    that layout): timed, and picked as the autotune choice."""
    raced = []
    monkeypatch.setattr(
        impl.GEMMFP6KernelDispatcher,
        "profile",
        classmethod(lambda cls, backend, **kw: raced.append(backend) or 1.0),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    GlobalBackendManager.set_auto_tune(True)
    impl._gemm_fp6(
        *_ts_blobs(512, 768, 3072), 512, 768, 3072, torch.bfloat16, MX.value, None, "tilescale", HYBRID.value
    )
    assert set(raced) == {impl.GEMMFP6FlydslHybridBackend}


def test_a_tilescale_gemm_without_the_opt_in_reaches_the_hybrid_as_the_warned_fallback(stubs, monkeypatch):
    """Nothing timed (no autotune candidate reads tilescale operands without the opt-in), the native default cannot read
    them, so the dispatcher's fallback runs the hybrid, the only reader: with a warning, as with autotune off, and an
    error under strict dispatch."""
    import primus_turbo.common.envs as envs

    raced, warnings = [], []
    monkeypatch.setattr(
        impl.GEMMFP6KernelDispatcher,
        "profile",
        classmethod(lambda cls, backend, **kw: raced.append(backend) or 1.0),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(backend_module.logger, "warning", lambda msg, *a, **kw: warnings.append(msg))
    GlobalBackendManager.set_auto_tune(True)
    backend_module.reset_dispatch_report()
    m, n, k = 512, 768, 3072
    impl._gemm_fp6(*_ts_blobs(m, n, k), m, n, k, torch.bfloat16, MX.value, None, "tilescale")
    assert raced == [] and stubs == [("flydsl_ts", m, n, k, 0)]
    assert len(warnings) == 1 and "fallback backend FLYDSL_HYBRID" in warnings[0]
    assert _picks() == {("FLYDSL_HYBRID", "fallback"): 1}
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    try:
        with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
            impl._gemm_fp6(*_ts_blobs(m, n, k), m, n, k, torch.bfloat16, MX.value, None, "tilescale")
    finally:
        monkeypatch.delenv("PRIMUS_TURBO_STRICT_DISPATCH")
        envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")


# ── the kernel choice on tilescale packs ─────────────────────────────────────────────────────────────────────


def test_kernel_candidates():
    cands = ts_gemm_hybrid_op.gemm_mxfp6_tilescale_candidates
    assert cands(8192, 3072, 3072, 0) == ("tilescale", "kblk")  # the tilescale kernel is the base
    assert cands(8192, 3072, 1024, None) == ("kblk",)
    # kblk takes no operand of 2 GiB or more (its offsets are 32-bit); the tilescale kernels go to 4 GiB
    assert not ts_gemm_hybrid_op.kblk_takes(256, 262144, 12288) and cands(256, 262144, 12288, 0) == (
        "tilescale",
    )
    assert cands(256, 256, 3200, None) == ()


def test_kernel_race_margin_and_check():
    """A challenger must match the base's bits and beat it by 2%; no tiles-per-workgroup variant races."""
    race = ts_gemm_hybrid_op._RACE
    assert isinstance(race.check, ts_gemm_hybrid_op._SameBits)
    pick = race.select.pick
    assert pick([[1.0], [0.99]], ["tilescale", "kblk"])[0] == 0
    assert pick([[1.0], [0.97]], ["tilescale", "kblk"])[0] == 1


def _record_runs(monkeypatch):
    ran = []
    monkeypatch.setattr(
        ts_gemm_hybrid_op,
        "_RUN",
        {name: (lambda *a, _n=name: ran.append(_n)) for name in ("tilescale", "kblk")},
    )
    autotune_runtime.clear()
    return ran


def _ts_args(m, n, k):
    a, a_s, b, b_s = _ts_blobs(m, n, k)
    return a, a_s, b, b_s, torch.empty((m, n), dtype=torch.bfloat16), k


def test_kernel_choice_is_the_base_with_the_switch_off(monkeypatch):
    ran = _record_runs(monkeypatch)
    autotune_runtime.force(False)
    for _ in range(3):
        ts_gemm_hybrid_op.gemm_mxfp6_tilescale_flydsl_kernel(*_ts_args(512, 768, 3072), ts_kcls=0)
        ts_gemm_hybrid_op.gemm_mxfp6_tilescale_flydsl_kernel(*_ts_args(512, 768, 1024), ts_kcls=None)
    assert ran == ["tilescale", "kblk"] * 3 and autotune_runtime.report() == []


def test_kernel_choice_under_capture_is_the_provisional_base(monkeypatch):
    """The switch on but the stream capturing: the base runs, nothing is timed or cached as final."""
    ran = _record_runs(monkeypatch)
    autotune_runtime.force(True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    ts_gemm_hybrid_op.gemm_mxfp6_tilescale_flydsl_kernel(*_ts_args(512, 768, 3072), ts_kcls=0)
    assert ran == ["tilescale"] and autotune_runtime.report() == []
    entry = next(iter(ts_gemm_hybrid_op._GEMM_MXFP6_TILESCALE.entries.values()))
    assert entry.config == "tilescale" and entry.tuned is None


# ── the byte maps kblk reads tilescale packs through ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("K", [256, 512, 768, 1024, 1280, 2048, 3072, 3328, 6144, 12288])
def test_tilescale_scale_slab_is_the_kblk_packed_layout(K):
    """``ts_scale_byte`` (role A; role B at interleave 0 and 4) equals the MXFP4 kernel's packed scale byte at the
    256 tile (``b_nt = a_nt = 4``), which is what the kblk entry reads (interleave 0 for both roles)."""
    from primus_turbo.flydsl.utils.gemm_helper_stock import mxfp4_packed_scale_byte

    rows = list(range(0, 512, 3)) + [255, 256, 511]
    kblks = list(range(K // 32))
    r = torch.tensor(rows).view(-1, 1)
    kb = torch.tensor(kblks).view(1, -1)
    for is_b, ilv in ((False, 0), (True, 0), (True, 4)):
        ts = TS.ts_scale_byte(r, kb, is_b=is_b, K=K, ilv=ilv)
        ref = torch.tensor(
            [
                [mxfp4_packed_scale_byte(i, j, k128=K // 128, b_ilv=ilv, is_b=is_b) for j in kblks]
                for i in rows
            ]
        )
        assert torch.equal(ts, ref), (is_b, ilv)


@pytest.mark.parametrize("rows,K", [(256, 256), (512, 1024), (256, 3328)])
def test_tilescale_codes_are_the_kblk_planes(rows, K):
    from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_kernel import kblk_planes

    g = torch.Generator().manual_seed(rows + K)
    codes = torch.randint(0, 64, (rows, K), dtype=torch.uint8, generator=g)
    c = codes.to(torch.int32).view(rows, K // 4, 4)
    w = c[..., 0] | c[..., 1] << 6 | c[..., 2] << 12 | c[..., 3] << 18
    by = torch.stack((w & 255, (w >> 8) & 255, (w >> 16) & 255), -1).to(torch.uint8).view(rows, K // 32, 24)
    c0, c1 = kblk_planes(by[..., :16].reshape(rows, K // 2), by[..., 16:].reshape(rows, K // 4))
    assert torch.equal(TS.pack_fp6_codes(codes), torch.cat((c0.reshape(-1), c1.reshape(-1))))


# ── gfx950 ───────────────────────────────────────────────────────────────────────────────────────────────────


def _x(rows, cols, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn(rows, cols, device="cuda", generator=g)
        * torch.rand(rows, 1, device="cuda", generator=g)
        * 4
    ).to(torch.bfloat16)


def _packs(m, n, k, seed=0):
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import quantize_mxfp6_row

    x, w = _x(m, k, seed + 1), _x(n, k, seed + 2)
    return quantize_mxfp6_row(x) + quantize_mxfp6_row(w), quantize_mxfp6_row(x, "ts_a") + quantize_mxfp6_row(
        w, "ts_b"
    )


@requires_gfx950
@pytest.mark.parametrize("m,n,k", [(1024, 768, 3072), (512, 3072, 2048), (2048, 1024, 2560)])
@pytest.mark.parametrize("bias", [False, True])
def test_both_kernels_on_tilescale_packs_give_aiter_layout_bits(m, n, k, bias):
    """Each candidate alone (the tilescale kernel, kblk) and the kernel-level race give the bits of FLYDSL's
    aiter entry on the AITER blobs of the same values."""
    blobs, ts = _packs(m, n, k)
    bv = torch.randn(n, device="cuda").to(torch.bfloat16) if bias else None
    ref = impl.gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX.value, bv)
    kcls = impl._ts_kcls(m, n, k, bias)
    assert kcls is not None
    for name in ("tilescale", "kblk"):
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
        ts_gemm_hybrid_op._RUN[name](*ts, out, k, bv, kcls)
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), name
    autotune_runtime.clear()
    autotune_runtime.force(True)
    got = impl.gemm_fp6_impl(*ts, m, n, k, torch.bfloat16, MX.value, bv, layout="tilescale")
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    recs = [r for r in autotune_runtime.report() if r["op"] == "gemm_mxfp6_tilescale"]
    assert len(recs) == 1 and recs[0]["candidates"] == 2 and recs[0]["config"] in ("tilescale", "kblk")


@requires_gfx950
@pytest.mark.parametrize("bias", [False, True])
def test_autotune_on_and_off_give_the_same_bits(bias):
    """Backend level (FLYDSL against AITER on AITER's layout, with a bias only where AITER rounds once) and kernel
    level (on tilescale packs): a tuned run has the untuned bits."""
    m, n, k = 1024, 1536, 3072
    blobs, ts = _packs(m, n, k, seed=10)
    bv = torch.randn(n, device="cuda").to(torch.bfloat16) if bias else None
    off = [impl.gemm_fp6_impl(*p, m, n, k, torch.bfloat16, MX.value, bv, layout=lay)
           for p, lay in ((blobs, "aiter"), (ts, "tilescale"))]  # fmt: skip
    GlobalBackendManager.set_auto_tune(True)
    autotune_runtime.clear()
    on = [impl.gemm_fp6_impl(*p, m, n, k, torch.bfloat16, MX.value, bv, layout=lay)
          for p, lay in ((blobs, "aiter"), (ts, "tilescale"))]  # fmt: skip
    for a, b in zip(off, on):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@requires_gfx950
@pytest.mark.parametrize("timing", ["tilescale_wins", "native_wins", "measured"])
def test_the_plans_race_result_is_the_kernel_that_runs(monkeypatch, timing):
    """Autotune on for MXFP6 (``fp6:autotune``, the opt-in; the process-wide switch alone would plan AITER's layout),
    real kernels: the plan's race names the layout, the packs are written in it, and the GEMM then runs
    the kernel the race timed. Forced timings (the tilescale kernel fastest, then the native one) and the measured ones:
    a tilescale plan runs the tilescale kernel, an AITER-layout plan runs the native kernel or the hybrid's aiter entry
    (what ``resolve``'s own race picks there), and the bits are the reference's either way."""
    hybrid, native = impl.GEMMFP6FlydslHybridBackend, impl.GEMMFP6FlydslBackend
    m, n, k = 1024, 768, 3072
    blobs, ts = _packs(m, n, k, seed=40)
    ref = impl.gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX.value, None)
    ran, timing_run = [], []

    def spy(real, name):
        def run(*a, **kw):
            (timing_run if profiling else ran).append(name)
            return real(*a, **kw)

        return run

    profiling = False
    for name, fn in (
        ("tilescale", "gemm_mxfp6_tilescale_flydsl_kernel"),
        ("native", "gemm_mxfp6_native_flydsl_kernel"),
        ("hybrid_aiter_entry", "gemm_mxfp6_hybrid_flydsl_kernel"),
    ):
        monkeypatch.setattr(impl, fn, spy(getattr(impl, fn), name))
    fast = {"tilescale_wins": (hybrid, "tilescale"), "native_wins": (native, "aiter")}.get(timing)
    real_profile = impl.GEMMFP6KernelDispatcher.profile.__func__

    def profile(cls, backend, **kwargs):
        nonlocal profiling
        profiling = True
        try:
            t = real_profile(cls, backend, **kwargs)  # the kernel really runs, so a compile failure shows
        finally:
            profiling = False
        return t if fast is None else (1.0 if (backend, kwargs["layout"]) == fast else 2.0)

    monkeypatch.setattr(impl.GEMMFP6KernelDispatcher, "profile", classmethod(profile))
    # the MXFP6 autotune slot opts in (plan and dispatch); the autouse fixture resets it after the test
    GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)
    impl.GEMMFP6KernelDispatcher._cache.clear()
    layout = impl.mxfp6_gemm_layout(m, n, k)
    packs = {"aiter": blobs, "tilescale": ts}[layout]
    ran.clear()
    got = impl.gemm_fp6_impl(*packs, m, n, k, torch.bfloat16, MX.value, None, layout=layout)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    assert len(ran) == 1, ran
    if timing == "tilescale_wins":
        assert layout == "tilescale" and ran == ["tilescale"]
    elif timing == "native_wins":
        assert layout == "aiter" and ran == ["native"]
    else:
        assert ran[0] == "tilescale" if layout == "tilescale" else ran[0] in ("native", "hybrid_aiter_entry")


@requires_gfx950
@pytest.mark.parametrize("layout", MXFP6_OPERAND_LAYOUTS)
@pytest.mark.parametrize("default_backend", [None, BackendType.FLYDSL_HYBRID])
def test_gemm_fp6_compiles_without_graph_breaks(layout, default_backend):
    """The plan resolves the dispatcher's backend eagerly at trace time (``assume_constant_result``): no graph break,
    on AITER's layout by default and on the tilescale layout where the hybrid is opted in. The tilescale policy needs
    the hybrid."""
    if layout == "tilescale" and default_backend is None:
        pytest.skip("operand_layout='tilescale' needs the hybrid backend (it raises otherwise)")
    m, n, k = 1024, 768, 3072
    a = _x(m, k, 21).requires_grad_(True)
    b = _x(n, k, 22).requires_grad_(True)
    cfg = Float6QuantConfig(operand_layout=layout, default_backend=default_backend)

    def fn(x, y):
        return gemm_fp6_module.gemm_fp6(x, y, trans_b=True, config=cfg)

    torch._dynamo.reset()
    explained = torch._dynamo.explain(fn)(a, b)
    assert explained.graph_break_count == 0, explained.break_reasons
    torch._dynamo.reset()
    out = torch.compile(fn, fullgraph=True)(a, b)
    out.backward(torch.ones_like(out))
    a2, b2 = a.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)
    ref = gemm_fp6_module.gemm_fp6(a2, b2, trans_b=True, config=cfg)
    ref.backward(torch.ones_like(ref))
    assert torch.equal(out, ref) and torch.equal(a.grad, a2.grad) and torch.equal(b.grad, b2.grad)


@requires_gfx950
@pytest.mark.parametrize("auto_tune", [False, True])
def test_cuda_graph_capture_after_warm_up(auto_tune):
    """After one eager call per shape (compiles, and the tune when on), a captured graph replays the same bits,
    and nothing is tuned or compiled inside the capture."""
    m, n, k = 1024, 768, 1024  # off the tilescale table: the kblk entry on tilescale packs
    blobs, ts = _packs(m, n, k, seed=30)
    GlobalBackendManager.set_auto_tune(auto_tune)
    autotune_runtime.clear()
    outs = [torch.empty((m, n), dtype=torch.bfloat16, device="cuda") for _ in range(3)]
    k2 = 3072
    blobs2, ts2 = _packs(m, n, k2, seed=31)

    def step():
        impl.gemm_fp6_out_impl(*blobs, outs[0], m, n, k, MX.value)
        impl.gemm_fp6_out_impl(*ts, outs[1], m, n, k, MX.value, layout="tilescale")
        impl.gemm_fp6_out_impl(*ts2, outs[2], m, n, k2, MX.value, layout="tilescale")

    step()
    torch.cuda.synchronize()
    want = [o.clone() for o in outs]
    tuned = len(autotune_runtime.report())
    for o in outs:
        o.zero_()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        step()
    torch.cuda.current_stream().wait_stream(s)
    g.replay()
    torch.cuda.synchronize()
    for o, w in zip(outs, want):
        assert torch.equal(o.view(torch.int16), w.view(torch.int16))
    assert len(autotune_runtime.report()) == tuned


# ── layout="fp4" through the MXFP4 dispatcher ────────────────────────────────────────────────────────────────


@requires_mxfp4
def test_fp4_layout_goes_through_the_mxfp4_dispatcher(monkeypatch):
    from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl_stock as fp4

    seen = []
    monkeypatch.setattr(
        fp4.GEMMFP4KernelDispatcher, "dispatch", classmethod(lambda cls, d, u, **kw: seen.append((d, u, kw)))
    )
    m, n, k = 512, 768, 3072
    a, a_s = (torch.empty(x, dtype=torch.uint8) for x in mxfp6_pack_sizes(m, k, "fp4_a"))
    b, b_s = (torch.empty(x, dtype=torch.uint8) for x in mxfp6_pack_sizes(n, k, "fp4_b"))
    out = torch.empty((m, n), dtype=torch.bfloat16)
    impl._fp4_gemm_out(a, a_s, b, b_s, out, m, n, k, None)
    ((default, user, kw),) = seen
    assert default.backend == BackendType.FLYDSL and user is None
    assert (
        kw["preshuffled"] is True
        and kw["out"] is out
        and kw["packed_scale_tile"] == (256, 256, TS.ts_b_ilv(k))
    )
    assert kw["a"].shape == (m, k // 2) and kw["a"].dtype == torch.float4_e2m1fn_x2
    assert kw["a_scale_inv"].dtype == torch.int32 and kw["a_scale_inv"].ndim == 1
    assert (kw["trans_a"], kw["trans_b"], kw["trans_c"]) == (False, True, False)
    seen.clear()
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP4)
    impl._fp4_gemm_out(a, a_s, b, b_s, out, m, n, k, None)
    assert seen[0][1].backend == BackendType.FLYDSL  # the MXFP4 setting applies
    seen.clear()
    GlobalBackendManager.set_gemm_backend(BackendType.AITER, PrecisionType.FP4)
    with pytest.raises(ValueError, match="MXFP4 GEMM backend is set to AITER"):  # AITER cannot read the slabs
        impl._fp4_gemm_out(a, a_s, b, b_s, out, m, n, k, None)
    assert seen == []


@requires_mxfp4
def test_only_flydsl_reads_a_tilescale_mxfp4_slab(monkeypatch):
    """Host logic on CPU tensors, with gfx950 and FlyDSL's tile choice pinned."""
    from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl_stock as fp4

    monkeypatch.setattr(fp4, "is_gfx950", lambda *a, **kw: True)
    m, n, k = 512, 768, 3072
    monkeypatch.setattr(fp4, "_flydsl_packed_tile", lambda *a: (256, 256, TS.ts_b_ilv(k)))
    out = torch.empty((m, n), dtype=torch.bfloat16)
    kw = dict(
        a=torch.empty((m, k // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        a_scale_inv=torch.empty(m * k // 128, dtype=torch.int32),
        trans_a=False,
        b=torch.empty((n, k // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        b_scale_inv=torch.empty(n * k // 128, dtype=torch.int32),
        trans_b=True,
        out_dtype=torch.bfloat16,
        trans_c=False,
        granularity=MX,
        preshuffled=True,
        out=out,
        packed_scale_tile=(256, 256, TS.ts_b_ilv(k)),
    )
    assert fp4.GEMMFP4FlyDSLBackend.can_handle(**kw)
    assert not fp4.GEMMFP4AITERBackend.can_handle(**kw)
    assert not fp4.GEMMFP4HipBLASLtBackend.can_handle(**kw)
    # a shape FlyDSL would tile narrower (or at another interleave) reads the slab differently: refused
    monkeypatch.setattr(fp4, "_flydsl_packed_tile", lambda *a: (256, 192, 0))
    assert not fp4.GEMMFP4FlyDSLBackend.can_handle(**kw)
    key = fp4.GEMMFP4KernelDispatcher.make_key
    assert key(**kw) != key(**{**kw, "packed_scale_tile": None}) != key(**{**kw, "out": None})


@requires_gfx950
@pytest.mark.parametrize("m,n,k", [(1024, 768, 3072), (512, 3072, 1024), (3072, 1024, 768)])
@pytest.mark.parametrize("auto_tune", [False, True])
def test_fp4_layout_bits_match_the_direct_kernel(m, n, k, auto_tune):
    """The dispatcher path stores what the FlyDSL MXFP4 kernel stores on the prepacked slabs (the direct call),
    autotune on or off, into a caller's buffer or a new one."""
    from primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock import gemm_mxfp4_flydsl_kernel
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import quantize_mxfp6_row

    ap, a_s = quantize_mxfp6_row(_x(m, k, 41), "fp4_a")
    bp, b_s = quantize_mxfp6_row(_x(n, k, 42), "fp4_b")
    ref = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    gemm_mxfp4_flydsl_kernel(ap.view(m, k // 2), a_s.view(torch.int32), bp.view(n, k // 2), b_s.view(torch.int32),
                             out_dtype=torch.bfloat16, out=ref, scales_prepacked=True, k=k)  # fmt: skip
    GlobalBackendManager.set_auto_tune(auto_tune)
    got = impl.gemm_fp6_impl(ap, a_s, bp, b_s, m, n, k, torch.bfloat16, MX.value, layout="fp4")
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    impl.gemm_fp6_out_impl(ap, a_s, bp, b_s, out, m, n, k, MX.value, layout="fp4")
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
