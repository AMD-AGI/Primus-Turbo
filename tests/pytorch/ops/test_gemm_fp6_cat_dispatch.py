###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""How ``gemm_fp6_cat_out_impl`` (the two-segment MXFP6 GEMM with the gated-residual epilogue) picks its backend:
FLYDSL (two native GEMMs, AITER's layout; the default), AITER (two AITER GEMMs, AITER's layout) and the opt-in
FLYDSL_HYBRID (the two-segment kernel, tilescale operands; its ``can_handle`` is False where the kernel cannot take the
call and it has no fallback of its own), never raced by autotune, a user pin, ``default_backend``, that every two-GEMM
entry runs the inner GEMMs of its own backend, the layout tags, and the epilogue's arithmetic and argument checks. The
settings follow ``gemm_fp6``'s rules: FLYDSL_HYBRID (a pin or ``default_backend``) on AITER's layout is the FLYDSL entry,
with no error and no fallback; tilescale operands go to the hybrid where the setting opted into it (a pin,
``default_backend``, ``fp6:autotune``) and are otherwise a warned FALLBACK to it, an error under strict dispatch.
Hardware independent: the kernels are stubs, the GPU check is faked.
"""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core import backend as backend_module
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_cat_impl as cat

HYBRID, NATIVE, AITER = BackendType.FLYDSL_HYBRID, BackendType.FLYDSL, BackendType.AITER
M, N, K, K2, B = 16, 8, 4, 6, 4


class _Stubs:
    def __init__(self):
        self.calls = []
        self.takes = True  # whether the two-segment kernel's validation accepts the call
        self.selects = 0

    def select(self, *args):
        self.selects += 1
        if not self.takes:
            raise ValueError("no tilescale cat kernel for this shape")

    def kernel(self, a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2):
        self.calls.append(("hybrid",))
        out.fill_(1.0)
        h.fill_(1.0)

    def gemm(
        self,
        a,
        a_scale,
        b,
        b_scale,
        m,
        n,
        k,
        out_dtype,
        granularity,
        bias=None,
        layout="aiter",
        default_backend=None,
    ):
        self.calls.append(("gemm", layout, k, bias, default_backend))
        return self.values[len(self.calls) % 2].clone()

    values = None


@pytest.fixture
def stubs(monkeypatch):
    st = _Stubs()
    monkeypatch.setattr(cat, "_select_cat", st.select)
    monkeypatch.setattr(cat, "_gemm_tilescale_cat_out", st.kernel)
    monkeypatch.setattr(cat, "gemm_fp6_impl", st.gemm)
    monkeypatch.setattr(cat, "is_gfx950_device", lambda device: True)
    g = torch.Generator().manual_seed(0)
    st.values = [torch.randn(M, N, generator=g).bfloat16(), torch.randn(M, N, generator=g).bfloat16()]
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield st
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    GlobalBackendManager.reset()
    reset_dispatch_report()


def _operands():
    z = lambda *s: torch.zeros(*s, dtype=torch.uint8)  # noqa: E731
    g = torch.Generator().manual_seed(1)
    bf = lambda *s: torch.randn(*s, generator=g).bfloat16()  # noqa: E731
    return dict(
        a=z(4), a_scale=z(4), b=z(4), b_scale=z(4), a2=z(4), a2_scale=z(4), b2=z(4), b2_scale=z(4),
        bias=bf(N), x=bf(M, N), gate=bf(B, N), out=torch.empty(M, N, dtype=torch.bfloat16),
        h=torch.empty(M, N, dtype=torch.bfloat16), k=K, k2=K2,
    )  # fmt: skip


def _run(layout="tilescale", default_backend=None, **over):
    ops = _operands()
    ops.update(over)
    default, user = cat._cat_choices(default_backend, layout)
    cat.GEMMFP6CatKernelDispatcher.dispatch(default, user, layout=layout, **ops)
    return ops


def _warned(monkeypatch):
    """The warnings the dispatcher's fallback logs (the logger is replaced, as ``test_gemm_fp6_operand_layout`` does)."""
    warnings = []
    monkeypatch.setattr(backend_module.logger, "warning", lambda msg, *a, **kw: warnings.append(msg))
    return warnings


def _strict(monkeypatch, on=True):
    if on:
        monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    else:
        monkeypatch.delenv("PRIMUS_TURBO_STRICT_DISPATCH", raising=False)
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")


def _choices():
    return {
        (r["backend"], r["source"]): r["calls"]
        for r in dispatch_report()
        if r["dispatcher"] == "GEMMFP6CatKernelDispatcher"
    }


def test_registered_in_order_and_never_raced():
    entries = cat.GEMMFP6CatKernelDispatcher._backends
    assert list(entries) == [NATIVE, AITER, HYBRID]
    assert entries[HYBRID].impl is cat.GEMMFP6CatHybridBackend
    assert entries[NATIVE].impl is cat.GEMMFP6CatTwoGemmBackend
    assert entries[AITER].impl is cat.GEMMFP6CatAITERBackend
    # The backends round differently: a race could change the result, so none is a candidate.
    assert not any(e.autotune for e in entries.values())
    assert cat._CAT_DEFAULT.backend == NATIVE


def test_default_is_the_flydsl_entry_on_aiters_layout(stubs):
    _run(layout="aiter")
    assert [c[:3] for c in stubs.calls] == [("gemm", "aiter", K), ("gemm", "aiter", K2)]
    assert all(c[4] == NATIVE.value for c in stubs.calls)  # native kernels, not the hybrid asm entry
    assert _choices() == {("FLYDSL", "default"): 1}
    assert stubs.selects == 0  # the two-segment kernel was never asked


def test_the_hybrid_entry_runs_the_kernel_once_validated(stubs):
    ops = _run(default_backend=HYBRID.value)
    assert stubs.calls == [("hybrid",)] and torch.all(ops["out"] == 1)
    assert _choices() == {("FLYDSL_HYBRID", "default"): 1}
    assert stubs.selects == 1  # the kernel's validation runs once in can_handle; execute has no other path


def test_the_default_follows_gemm_fp6s_opt_in_rule(stubs):
    """``_cat_default_choice`` is ``gemm_fp6``'s default (``default_backend``, else FLYDSL), except that FLYDSL_HYBRID
    on AITER's layout is the FLYDSL entry and, on tilescale operands, the setting's opt-in into the hybrid (a pin, a
    ``default_backend`` of FLYDSL_HYBRID, ``fp6:autotune``) makes the hybrid the default: nothing else does, the
    process-wide autotune switch included."""
    assert cat._cat_default_choice(None, "aiter").backend == NATIVE
    # the hybrid's aiter entry has the native kernel's bits
    assert cat._cat_default_choice(HYBRID.value, "aiter").backend == NATIVE
    assert cat._cat_default_choice(AITER.value, "aiter").backend == AITER
    # tilescale operands, no opt-in: the default is the one gemm_fp6 has, which cannot read them
    assert cat._cat_default_choice(None, "tilescale").backend == NATIVE
    assert cat._cat_default_choice(AITER.value, "tilescale").backend == AITER  # the config's default wins
    assert cat._cat_default_choice(HYBRID.value, "tilescale").backend == HYBRID  # opted in by the config
    GlobalBackendManager.set_auto_tune(True)  # PRIMUS_TURBO_AUTO_TUNE=1 alone is not an opt-in
    assert cat._cat_default_choice(None, "tilescale").backend == NATIVE
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)  # fp6:autotune opts in
    assert cat._cat_default_choice(None, "tilescale").backend == HYBRID
    assert cat._cat_default_choice(None, "aiter").backend == NATIVE
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)  # a pin
    assert cat._cat_default_choice(None, "tilescale").backend == HYBRID
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(NATIVE, PrecisionType.FP6)  # a pin to another backend decides alone
    assert cat._cat_default_choice(None, "tilescale").backend == NATIVE


def test_tilescale_operands_with_an_opt_in_run_the_hybrid_with_no_fallback(stubs, monkeypatch):
    """A pin, ``default_backend`` and ``fp6:autotune`` each put tilescale operands on the hybrid entry: no warning, no
    FALLBACK row, and no error under strict dispatch."""
    warnings = _warned(monkeypatch)
    _strict(monkeypatch)
    for source, setup, default_backend in (
        ("user", lambda: GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6), None),
        ("default", lambda: None, HYBRID.value),
        ("default", lambda: GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True), None),
    ):  # fmt: skip
        GlobalBackendManager.reset()
        setup()
        stubs.calls.clear()
        reset_dispatch_report()
        _run(layout="tilescale", default_backend=default_backend)
        assert stubs.calls == [("hybrid",)]
        assert _choices() == {("FLYDSL_HYBRID", source): 1}
    assert not warnings


def test_tilescale_operands_without_an_opt_in_are_a_warned_fallback_to_the_hybrid(stubs, monkeypatch):
    """No pin, no ``default_backend``, no ``fp6:autotune``: the default (FLYDSL) cannot read tilescale operands and
    the dispatcher's fallback runs the hybrid, the only reader, as it does for ``gemm_fp6``: one warning, a FALLBACK
    row, an error under PRIMUS_TURBO_STRICT_DISPATCH. The process-wide autotune switch alone is no opt-in."""
    warnings = _warned(monkeypatch)
    _run(layout="tilescale")
    assert stubs.calls == [("hybrid",)]
    assert _choices() == {("FLYDSL_HYBRID", "fallback"): 1}
    assert len(warnings) == 1 and "fallback backend FLYDSL_HYBRID" in warnings[0]
    GlobalBackendManager.set_auto_tune(True)
    stubs.calls.clear()
    reset_dispatch_report()
    _run(layout="tilescale")
    assert stubs.calls == [("hybrid",)] and _choices() == {("FLYDSL_HYBRID", "fallback"): 1}
    GlobalBackendManager.reset()
    _strict(monkeypatch)
    stubs.calls.clear()
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _run(layout="tilescale")
    assert not stubs.calls


def test_autotune_on_with_no_key_the_cat_op_follows_the_plan(stubs, monkeypatch):
    """FP6 autotune on and no ``default_backend``: the plan may pack tilescale (the hybrid won its race) or AITER's
    layout. Either way the cat op takes its entry without a fallback, under strict dispatch too, and is never raced.
    The process-wide switch alone is no opt-in: the plan never packs tilescale there, and a tilescale call is the
    warned fallback of ``test_tilescale_operands_without_an_opt_in_are_a_warned_fallback_to_the_hybrid``."""
    _strict(monkeypatch)
    GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)
    _run(layout="tilescale")
    _run(layout="aiter")
    assert [c[0] for c in stubs.calls] == ["hybrid", "gemm", "gemm"]
    assert _choices() == {("FLYDSL_HYBRID", "default"): 1, ("FLYDSL", "default"): 1}
    GlobalBackendManager.reset()
    GlobalBackendManager.set_auto_tune(True)
    stubs.calls.clear()
    reset_dispatch_report()
    _run(layout="aiter")
    assert [c[0] for c in stubs.calls] == ["gemm", "gemm"] and _choices() == {("FLYDSL", "default"): 1}
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _run(layout="tilescale")


def test_the_cat_is_not_asked_while_a_race_decides_the_layouts(stubs):
    """Cat or two GEMMs rounds differently, and each rank races alone: ``mxfp6_cat_supported`` is False while autotune
    decides the layouts, and the same on every rank otherwise."""
    from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as impl

    ts = ("tilescale", "tilescale")
    shape = (16384, 3072, 3072, 12288, 32)
    GlobalBackendManager.reset()
    assert impl.mxfp6_cat_supported(*shape, ts)
    GlobalBackendManager.set_auto_tune(True)
    assert not impl.mxfp6_cat_supported(*shape, ts)  # global autotune, no backend pinned
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)
    assert not impl.mxfp6_cat_supported(*shape, ts)  # FP6 autotune ("fp6:autotune"), no backend pinned
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    GlobalBackendManager.set_auto_tune(True)
    assert impl.mxfp6_cat_supported(*shape, ts)  # a pin: no race, the plan is the same on every rank
    GlobalBackendManager.reset()
    assert impl.mxfp6_cat_supported(*shape, ts)


def test_autotune_does_not_race(stubs):
    GlobalBackendManager.set_auto_tune(True)
    _run(layout="aiter")
    assert [c[0] for c in stubs.calls] == [
        "gemm",
        "gemm",
    ]  # no candidate: the dispatcher falls through to the default
    assert _choices() == {("FLYDSL", "default"): 1}


def test_the_hybrid_setting_on_aiters_layout_is_the_flydsl_entry(stubs, monkeypatch):
    """FLYDSL_HYBRID as ``default_backend`` or as a pin, on AITER's layout, is the FLYDSL entry, the way ``gemm_fp6``
    runs the hybrid's aiter entry there (bit-identical to the native kernel): no error, no fallback, no warning, and no
    strict error. The two-segment kernel is not asked (it reads tilescale operands only); the inner GEMMs are the
    entry's own, and the report names the FLYDSL entry."""
    warnings = _warned(monkeypatch)
    _strict(monkeypatch)
    ops = _run(layout="aiter", default_backend=HYBRID.value)
    assert [c[:3] for c in stubs.calls] == [("gemm", "aiter", K), ("gemm", "aiter", K2)]
    assert all(c[3] is None for c in stubs.calls)  # the bias belongs to the epilogue
    assert all(c[4] == NATIVE.value for c in stubs.calls)  # the inner GEMMs are the entry's own backend
    assert _choices() == {("FLYDSL", "default"): 1} and ops["out"].shape == (M, N)
    assert stubs.selects == 0  # the two-segment kernel's validation was never asked
    # the pin
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    stubs.calls.clear()
    reset_dispatch_report()
    _run(layout="aiter")
    assert [c[:3] for c in stubs.calls] == [("gemm", "aiter", K), ("gemm", "aiter", K2)]
    assert _choices() == {("FLYDSL", "user"): 1}
    assert stubs.selects == 0 and not warnings
    assert cat._cat_user_choice("aiter") == backend_module.BackendChoice(backend=NATIVE)
    # on tilescale operands the pin is the hybrid entry itself
    assert cat._cat_user_choice("tilescale").backend == HYBRID
    # the other pins are the user's as set
    GlobalBackendManager.set_gemm_backend(AITER, PrecisionType.FP6)
    assert cat._cat_user_choice("aiter").backend == AITER


def test_the_hybrid_pin_through_the_op_on_aiters_layout(stubs, monkeypatch):
    """The same through ``gemm_fp6_cat_out_impl`` itself, pin and ``default_backend``."""
    _strict(monkeypatch)
    ops = _operands()
    args = [ops[n] for n in _CAT_ARGS]
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    cat.gemm_fp6_cat_out_impl._init_fn(*args, layout="aiter")
    GlobalBackendManager.reset()
    cat.gemm_fp6_cat_out_impl._init_fn(*args, layout="aiter", default_backend=HYBRID.value)
    assert [c[0] for c in stubs.calls] == ["gemm"] * 4
    assert _choices() == {("FLYDSL", "user"): 1, ("FLYDSL", "default"): 1}


def test_strict_dispatch_forbids_the_fallback(stubs, monkeypatch):
    """Strict dispatch raises for the one fallback the op has -- tilescale operands the default cannot read, no opt-in
    -- and for nothing else: not for the hybrid setting on AITER's layout, nor for the defaults."""
    _strict(monkeypatch)
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _run(layout="tilescale")  # no opt-in: the FLYDSL default cannot read them
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _run(layout="tilescale", default_backend=AITER.value)
    assert not stubs.calls
    stubs.takes = (
        False  # nothing reads refused tilescale operands: no fallback exists, so it is not a strict error
    )
    with pytest.raises(ValueError, match="No compatible backend"):
        _run(layout="tilescale", default_backend=HYBRID.value)
    stubs.takes = True
    _run(layout="aiter")  # the default FLYDSL takes AITER's layout: no fallback
    _run(layout="aiter", default_backend=HYBRID.value)  # FLYDSL_HYBRID on AITER's layout is the FLYDSL entry
    _run(layout="tilescale", default_backend=HYBRID.value)  # the kernel takes it: no fallback
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    _run(layout="aiter")
    _run(layout="tilescale")
    assert [c[0] for c in stubs.calls] == ["gemm", "gemm", "gemm", "gemm", "hybrid", "gemm", "gemm", "hybrid"]


def test_tilescale_operands_the_kernel_refuses_have_no_reader_and_raise(stubs):
    """Tilescale packs are planned only where the two-segment kernel takes the shape. If a tilescale call is rejected
    anyway nothing can read its operands (the two-GEMM entries read AITER's layout only): the dispatcher raises, and the
    op says why."""
    stubs.takes = False
    # the base dispatcher's message starts with the prefix the op's explanation is keyed on (cat.py reads it)
    with pytest.raises(ValueError, match=r"^" + cat._NO_COMPATIBLE_BACKEND):
        _run(layout="tilescale", default_backend=HYBRID.value)
    with pytest.raises(ValueError, match=r"^" + cat._NO_COMPATIBLE_BACKEND):
        _run(layout="tilescale")  # the FLYDSL default cannot read them either
    assert not stubs.calls
    ops = _operands()
    with pytest.raises(ValueError, match="nothing can read the tilescale operands") as err:
        cat.gemm_fp6_cat_out_impl._init_fn(
            *(ops[n] for n in _CAT_ARGS), layout="tilescale", default_backend=HYBRID.value
        )
    # and carries the kernel's own reason (the stub's message), not only the advice to pack AITER's layout
    assert "no tilescale cat kernel for this shape" in str(err.value)
    # the same op call on AITER's layout runs the FLYDSL entry
    cat.gemm_fp6_cat_out_impl._init_fn(*(ops[n] for n in _CAT_ARGS), layout="aiter")
    assert [c[0] for c in stubs.calls] == ["gemm", "gemm"]


_CAT_ARGS = (
    "a",
    "a_scale",
    "b",
    "b_scale",
    "a2",
    "a2_scale",
    "b2",
    "b2_scale",
    "bias",
    "x",
    "gate",
    "out",
    "h",
    "k",
    "k2",
)


def test_the_refusal_reason_names_what_refused_the_call(stubs, monkeypatch):
    """``_hybrid_refusal`` is the reason ``can_handle`` said no: the layout, the device, a pack tag (with its segment)
    or the kernel's own rule; None where the kernel takes the call."""
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import tag_mxfp6_pack

    def why(layout="tilescale", **over):
        ops = _operands()
        ops.update(over)
        return cat._hybrid_refusal(layout=layout, **ops)

    assert why() is None and cat._hybrid_takes(layout="tilescale", **_operands())
    assert "tilescale layout" in why("aiter")
    stubs.takes = False
    assert why() == "no tilescale cat kernel for this shape"
    assert not cat._hybrid_takes(layout="tilescale", **_operands())
    stubs.takes = True
    # the tag check names a segment's operands a, a_scale, b, b_scale
    for name, seg, local in (("a", 0, "a"), ("b2_scale", 1, "b_scale")):
        tagged = _operands()
        tag_mxfp6_pack("aiter", tagged[name])
        assert why(**{name: tagged[name]}).startswith(f"segment {seg}: operand {local} is packed as 'aiter'")
    monkeypatch.setattr(cat, "is_gfx950_device", lambda device: False)
    assert "gfx950 only" in why()


def test_pack_tags_are_checked_by_every_entry(stubs):
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import tag_mxfp6_pack

    ops, ts = _operands(), _operands()  # tags are attributes of the tensors: two sets
    for name, role in (("a", "ts_a"), ("a_scale", "ts_a"), ("b", "ts_b"), ("b_scale", "ts_b"),
                       ("a2", "ts_a"), ("a2_scale", "ts_a"), ("b2", "ts_b"), ("b2_scale", "ts_b")):  # fmt: skip
        tag_mxfp6_pack(role, ts[name])
    kw = {k: v for k, v in ts.items()}
    # tilescale-tagged operands: the hybrid entry takes them; the two-GEMM entries reject them in either layout
    assert cat.GEMMFP6CatHybridBackend.can_handle(layout="tilescale", **kw)
    for entry in (cat.GEMMFP6CatTwoGemmBackend, cat.GEMMFP6CatAITERBackend):
        assert not entry.can_handle(layout="aiter", **kw) and not entry.can_handle(layout="tilescale", **kw)
        assert entry.can_handle(layout="aiter", **ops)  # untagged: by size, as before
    # the right bytes claimed as AITER's, and the reverse, are refused
    assert not cat.GEMMFP6CatHybridBackend.can_handle(layout="aiter", **kw)
    aiter_tagged = _operands()
    for name in ("a", "a_scale", "b", "b_scale", "a2", "a2_scale", "b2", "b2_scale"):
        tag_mxfp6_pack("aiter", aiter_tagged[name])
    assert not cat.GEMMFP6CatHybridBackend.can_handle(layout="tilescale", **aiter_tagged)
    assert cat.GEMMFP6CatTwoGemmBackend.can_handle(layout="aiter", **aiter_tagged)


def test_user_pins(stubs):
    GlobalBackendManager.set_gemm_backend(NATIVE, PrecisionType.FP6)
    _run(layout="aiter")
    assert stubs.calls[-1][0] == "gemm" and stubs.calls[-1][4] == NATIVE.value
    assert _choices()[("FLYDSL", "user")] == 1
    # FLYDSL cannot read tilescale operands: an explicit pin must be able to run
    with pytest.raises(ValueError, match="cannot handle"):
        _run(layout="tilescale")
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    n = len(stubs.calls)
    _run(layout="tilescale")
    assert stubs.calls[n:] == [("hybrid",)] and _choices()[("FLYDSL_HYBRID", "user")] == 1
    # on AITER's layout the pin is the FLYDSL entry (the way gemm_fp6 runs the hybrid's aiter entry): it runs, it does
    # not raise, and the report says FLYDSL (``test_the_hybrid_setting_on_aiters_layout_is_the_flydsl_entry``)
    n = len(stubs.calls)
    _run(layout="aiter")
    assert [c[0] for c in stubs.calls[n:]] == ["gemm", "gemm"] and _choices()[("FLYDSL", "user")] == 2
    stubs.takes = False  # a pin that cannot take the call raises: no fallback inside the entry
    with pytest.raises(ValueError, match="cannot handle"):
        _run(layout="tilescale")
    GlobalBackendManager.set_gemm_backend(AITER, PrecisionType.FP6)  # AITER's own entry, AITER's layout
    n = len(stubs.calls)
    _run(layout="aiter")
    assert [c[0] for c in stubs.calls[n:]] == ["gemm", "gemm"] and stubs.calls[-1][4] == AITER.value
    assert _choices()[("AITER", "user")] == 1
    with pytest.raises(ValueError, match="cannot handle"):
        _run(layout="tilescale")


def test_default_backend_of_the_config_is_tried_first(stubs):
    _run(layout="aiter", default_backend=NATIVE.value)
    assert [c[0] for c in stubs.calls] == ["gemm", "gemm"] and _choices() == {("FLYDSL", "default"): 1}
    assert all(c[4] == NATIVE.value for c in stubs.calls)  # the config's FLYDSL means the native GEMMs
    stubs.calls.clear()
    _run(layout="aiter", default_backend=AITER.value)  # Float6QuantConfig(default_backend=AITER) is valid
    assert all(c[4] == AITER.value for c in stubs.calls) and _choices()[("AITER", "default")] == 1
    stubs.calls.clear()
    _run(layout="tilescale", default_backend=HYBRID.value)
    assert stubs.calls == [("hybrid",)]


def test_two_gemm_epilogue_needs_m_divisible_by_the_gate_rows(stubs):
    ops = _operands()
    ops["gate"] = torch.zeros(
        3, N, dtype=torch.bfloat16
    )  # M % gate rows != 0: the two-GEMM epilogue cannot map rows
    stubs.takes = False
    with pytest.raises(ValueError, match="No compatible backend"):
        _run(layout="aiter", **{k: ops[k] for k in ("gate",)})


def test_two_gemm_paths_refuse_what_the_kernel_refuses(stubs):
    """Overlaps the kernel refuses are refused by the two-GEMM paths too: ``h`` is written before ``x``, ``gate`` and
    ``bias`` are read, and ``out`` is not ``x`` (no update in place: the sum would be safe, but one contract holds for
    the kernel and the fallback, and the callers pass a fresh ``out``)."""
    stubs.takes = False
    base = _operands()
    big = torch.zeros(M * N * 2, dtype=torch.bfloat16)
    for name, over in {
        "h overlaps x": dict(x=big[: M * N].view(M, N), h=big[M * N // 2 : M * N // 2 + M * N].view(M, N)),
        "out overlaps h": dict(out=big[: M * N].view(M, N), h=big[1 : M * N + 1].view(M, N)),
        "bias overlaps h": dict(h=big[: M * N].view(M, N), bias=big[:N]),
        "out overlaps x": dict(x=big[: M * N].view(M, N), out=big[M * N // 2 :][: M * N].view(M, N)),
        "out is x": dict(x=big[: M * N].view(M, N), out=big[: M * N].view(M, N)),
        "gate overlaps out": dict(out=big[: M * N].view(M, N), gate=big[:N].view(1, N)),
    }.items():
        ops = dict(base, **over)
        with pytest.raises(ValueError, match="No compatible backend"):
            _run(layout="aiter", **ops)
    assert not stubs.calls
    # the same call through the op says why (the dispatcher's own message does not)
    x = base["x"].clone()
    args = dict(base, x=x, out=x)
    with pytest.raises(ValueError, match="out, h and x must not overlap"):
        cat.gemm_fp6_cat_out_impl._init_fn(*(args[n] for n in _CAT_ARGS), layout="aiter")
    assert not stubs.calls
    # a fresh out beside x is served
    ops = _run(layout="aiter", x=x)
    assert [c[0] for c in stubs.calls] == ["gemm", "gemm"] and ops["out"] is not x
    # a non-contiguous x (a column slice) is served, not a RuntimeError after the pick
    wide = torch.randn(M, 2 * N).bfloat16()
    xs = wide[:, :N]
    stubs.calls.clear()
    ops = _run(layout="aiter", x=xs)
    want = _emulate(stubs.values, ops["bias"], xs, ops["gate"])
    assert torch.equal(ops["out"], want[1]) and torch.equal(ops["h"], want[0])


def test_two_gemm_paths_refuse_operands_on_another_device(stubs):
    """``x``, ``gate``, ``bias``, ``h`` and ``out`` must be on one device, as the kernel requires: on another device the
    torch epilogue would fail after both GEMMs ran and ``h`` was written. A meta tensor stands for the other device.
    (Strides need no check: the torch epilogue takes any.)"""
    stubs.takes = False
    base = _operands()
    for name in ("x", "gate", "bias", "h", "out"):
        ops = dict(base, **{name: torch.empty_like(base[name], device="meta")})
        with pytest.raises(ValueError, match="No compatible backend"):
            _run(layout="aiter", **ops)
        assert not stubs.calls, name  # no GEMM ran
        # the same call through the op says why (the dispatcher's own message does not)
        with pytest.raises(ValueError, match="must be on one device"):
            cat.gemm_fp6_cat_out_impl._init_fn(*(ops[n] for n in _CAT_ARGS), layout="aiter")
        assert not stubs.calls, name
    # on one device the same call is served
    _run(layout="aiter")
    assert [c[0] for c in stubs.calls] == ["gemm", "gemm"]


def _emulate(values, bias, x, gate):
    """The fallback's contract from the two GEMM outputs, written per row (row r uses gate row r % batch)."""
    h32 = (values[0].float() + values[1].float()).bfloat16().float() + bias.float()
    rows = torch.arange(x.shape[0]) % gate.shape[0]
    out = h32 * gate.float()[rows] + x.float()
    return h32.bfloat16(), out.bfloat16()


def test_two_gemm_epilogue_is_bitwise_its_contract(stubs):
    ops = _run(layout="aiter")
    want_h, want_out = _emulate(stubs.values, ops["bias"], ops["x"], ops["gate"])
    assert torch.equal(ops["h"], want_h) and torch.equal(ops["out"], want_out)


def _whole_epilogue(acc, acc2, bias, x, gate, out, h):
    """The two-GEMM epilogue as one expression over the whole output: how it was written before it worked in row
    chunks (its fp32 temporaries are several times ``out``'s size)."""
    m, n = out.shape
    batch = gate.shape[0]
    h32 = (acc.float() + acc2.float()).to(torch.bfloat16).float() + bias.float()
    h.copy_(h32)
    res = h32.view(m // batch, batch, n) * gate.float().unsqueeze(0) + x.float().reshape(m // batch, batch, n)
    out.copy_(res.view(m, n))


# ((m, n, gate rows), the budget in rows, the chunks the epilogue then makes). Every case but the last two runs two
# chunks or more, from one gate period a chunk (the budget is below a period) to two chunks; in some the chunks differ
# in size (10 periods in 3 chunks, 5 in 3, 48 in 10). The last two run one: M below the budget, and a period above it.
_CHUNK_CASES = [
    ((48, 8, 4), 1, 12),
    ((48, 8, 4), 12, 4),
    ((40, 8, 4), 16, 3),
    ((48, 8, 1), 5, 10),
    ((48, 8, 1), 47, 2),
    ((40, 6, 8), 16, 3),
    ((96, 4, 32), 32, 3),
    ((6, 5, 3), 3, 2),
    ((48, 8, 4), 10_000, 1),
    ((9, 3, 9), 1, 1),
]


@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
@pytest.mark.parametrize(
    "shape, chunk_rows, chunks",
    _CHUNK_CASES,
    ids=[f"m{c[0][0]}n{c[0][1]}b{c[0][2]}-rows{c[1]}-chunks{c[2]}" for c in _CHUNK_CASES],
)
def test_two_gemm_epilogue_in_row_chunks_is_bitwise_the_whole_output_epilogue(
    monkeypatch, shape, chunk_rows, chunks, strided
):
    """The epilogue works on chunks of rows (whole gate periods, near equal in size) so that its fp32 temporaries stay
    small: every step is elementwise, so the bits are those of the same expression over the whole output, for one
    chunk or many, chunks of unequal size, a strided ``x`` and gate, and strided ``out`` / ``h`` (a chunk is a view)."""
    m, n, batch = shape
    g = torch.Generator().manual_seed(7)
    bf = lambda *s: (torch.randn(*s, generator=g) * 3).bfloat16()  # noqa: E731
    acc, acc2, bias = bf(m, n), bf(m, n), bf(n)
    if strided:
        x, gate = bf(m, 2 * n)[:, :n], bf(batch, 3 * n)[:, 2 * n :]
        outs = [torch.zeros(m, 2 * n, dtype=torch.bfloat16)[:, :n] for _ in range(4)]
    else:
        x, gate = bf(m, n), bf(batch, n)
        outs = [torch.zeros(m, n, dtype=torch.bfloat16) for _ in range(4)]
    out, h, want_out, want_h = outs
    _whole_epilogue(acc, acc2, bias, x, gate, want_out, want_h)
    monkeypatch.setattr(cat, "_EPILOGUE_CHUNK_ELEMS", chunk_rows * n)
    assert len(list(cat._epilogue_chunks(m, batch, n))) == chunks
    results = [acc, acc2]
    monkeypatch.setattr(cat, "gemm_fp6_impl", lambda *a, **kw: results.pop(0))
    operands = (None,) * 8  # they go to the stubbed GEMMs
    cat._two_gemms(*operands, bias, x, gate, out, h, 0, 0, "aiter", BackendType.FLYDSL)
    assert torch.equal(out, want_out) and torch.equal(h, want_h)


def test_two_gemm_epilogue_chunks_tile_the_rows_in_whole_gate_periods_of_near_equal_size():
    budget = cat._EPILOGUE_CHUNK_ELEMS
    shapes = [  # (m, batch, n); the 2nd to 4th end in a short tail if every chunk but the last is as large as fits
        (4096, 32, 3072),
        (32768, 1, 3072),
        (16384, 8, 6144),
        (16384, 32, 3072),
        (32768, 64, 6144),
        (64, 4, 1 << 23),  # a period larger than the budget
        (12, 4, 1),
        (0, 4, 8),
    ]
    for m, batch, n in shapes:
        chunks = list(cat._epilogue_chunks(m, batch, n))
        sizes = [r1 - r0 for r0, r1 in chunks]
        assert sum(sizes) == m and all(size > 0 for size in sizes), (m, batch, n)
        assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:])), (m, batch, n)  # no gap, no overlap
        assert all(size % batch == 0 for size in sizes), (m, batch, n)  # whole gate periods
        if chunks:
            assert chunks[0][0] == 0 and chunks[-1][1] == m
            assert max(sizes) * n <= max(budget, batch * n), (m, batch, n)  # one period may exceed the budget
            assert max(sizes) - min(sizes) <= batch, (m, batch, n)  # no sliver at the end
            fewest = -(-(m // batch) // max(1, budget // n // batch))
            assert len(chunks) == fewest, (m, batch, n)


@pytest.mark.parametrize("m", [3, 10], ids=["below_one_period", "not_whole_periods"])
def test_two_gemm_epilogue_refuses_rows_that_are_not_whole_gate_periods(monkeypatch, m):
    """A row count that is not whole gate periods raises before anything is written, also below one period (where
    the chunk loop would otherwise run zero times and leave ``out`` and ``h`` untouched)."""
    n, batch = 8, 4
    nan = lambda *s: torch.full(s, float("nan")).bfloat16()  # noqa: E731
    results = [nan(m, n), nan(m, n)]
    monkeypatch.setattr(cat, "gemm_fp6_impl", lambda *a, **kw: results.pop(0))
    out, h = nan(m, n), nan(m, n)
    with pytest.raises(ValueError, match="not a multiple of the gate rows"):
        cat._two_gemms(
            *(None,) * 8, nan(n), nan(m, n), nan(batch, n), out, h, 0, 0, "aiter", BackendType.FLYDSL
        )
    assert out.isnan().all() and h.isnan().all()  # nothing was written


class _LargestFp32(TorchDispatchMode):
    """The element count of the largest fp32 tensor that any op under it returns."""

    def __init__(self):
        super().__init__()
        self.numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for t in result if isinstance(result, (tuple, list)) else (result,):
            if isinstance(t, torch.Tensor) and t.dtype == torch.float32:
                self.numel = max(self.numel, t.numel())
        return result


def test_two_gemm_epilogue_fp32_temporaries_stay_within_one_chunk(monkeypatch):
    """What the chunks are for: no fp32 tensor of the epilogue is larger than a chunk, whatever M is. Fails when the
    epilogue goes back to one expression over the whole output."""
    m, n, batch = 48, 8, 4
    monkeypatch.setattr(cat, "_EPILOGUE_CHUNK_ELEMS", 3 * batch * n)  # 12 rows a chunk, four chunks
    g = torch.Generator().manual_seed(0)
    bf = lambda *s: torch.randn(*s, generator=g).bfloat16()  # noqa: E731
    results = [bf(m, n), bf(m, n)]
    monkeypatch.setattr(cat, "gemm_fp6_impl", lambda *a, **kw: results.pop(0))
    bias, x, gate = bf(n), bf(m, n), bf(batch, n)
    out, h = torch.empty(m, n, dtype=torch.bfloat16), torch.empty(m, n, dtype=torch.bfloat16)
    chunk_rows = max(r1 - r0 for r0, r1 in cat._epilogue_chunks(m, batch, n))
    assert chunk_rows < m
    with _LargestFp32() as largest:
        cat._two_gemms(*(None,) * 8, bias, x, gate, out, h, 0, 0, "aiter", BackendType.FLYDSL)
    assert 0 < largest.numel <= chunk_rows * n


def _fp64_epilogue(acc, bias, x, gate):
    """The contract in fp64 from the exact accumulator ``acc``: ``h32 = acc + bias``; ``out = gate * h32 + x``."""
    h32 = acc.double() + bias.double()
    rows = gate.double().repeat(x.shape[0] // gate.shape[0], 1)
    return h32, rows * h32 + x.double()


def test_two_gemm_epilogue_matches_the_contract_within_rounding(stubs):
    """The fallback rounds each GEMM, then the sum: against the exact sum its h / out are within bf16 resolution of
    the two roundings (not bitwise to the two-segment kernel, by design); rows map to gate rows as ``row % batch``."""
    ops = _run(layout="aiter")
    exact = stubs.values[0].double() + stubs.values[1].double()
    want_h, want_out = _fp64_epilogue(exact, ops["bias"], ops["x"], ops["gate"])
    eps = 2.0**-8  # bf16 unit roundoff
    scale_h = want_h.abs().max().item()
    assert ((ops["h"].double() - want_h).abs().max().item()) <= 4 * eps * scale_h
    scale_o = want_out.abs().max().item()
    assert ((ops["out"].double() - want_out).abs().max().item()) <= 8 * eps * scale_o
    # a different gate row per row of the batch: swapping two gate rows changes exactly the rows that use them
    ops2 = _operands()
    ops2["gate"] = ops["gate"].flip(0).contiguous()
    stubs.calls.clear()
    out2 = _run(layout="aiter", **ops2)["out"]
    assert not torch.equal(out2, ops["out"])
