###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""How ``gemm_fp6_cat_out_impl`` (the two-segment MXFP6 GEMM with the gated-residual epilogue) picks its backend:
FLYDSL (two native GEMMs, AITER's layout; the default), AITER (two AITER GEMMs, AITER's layout) and the opt-in
FLYDSL_HYBRID (the two-segment kernel, tilescale operands; its ``can_handle`` is False where the kernel cannot take the
call and it has no fallback of its own, so the dispatcher's fallback, strict mode and dispatch report see it), never
raced by autotune, a user pin, ``default_backend``, that every two-GEMM entry runs the inner GEMMs of its own backend,
the layout tags, and the epilogue's arithmetic and argument checks. Hardware independent: the kernels are stubs, the
GPU check is faked.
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
    cat.GEMMFP6CatKernelDispatcher.dispatch(
        cat._cat_default_choice(default_backend, layout),
        GlobalBackendManager.get_gemm_backend(PrecisionType.FP6),
        layout=layout,
        **ops,
    )
    return ops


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


def test_tilescale_operands_default_to_the_hybrid_entry_the_plan_chose(stubs, caplog):
    """Without a ``default_backend`` the tilescale layout defaults to FLYDSL_HYBRID, its only reader: the plan packs
    tilescale only where it resolved the hybrid for the GEMMs (a pin, a default, or an autotune race it won), so the cat
    op follows instead of defaulting to FLYDSL, falling back with a warning, or raising under strict dispatch."""
    assert cat._cat_default_choice(None, "tilescale").backend == HYBRID
    assert cat._cat_default_choice(None, "aiter").backend == NATIVE
    assert cat._cat_default_choice(AITER.value, "tilescale").backend == AITER  # the config's default wins
    _run(layout="tilescale")
    assert stubs.calls == [("hybrid",)]
    assert _choices() == {("FLYDSL_HYBRID", "default"): 1}  # a DEFAULT row, no FALLBACK
    assert not caplog.records


def test_autotune_on_with_no_key_the_cat_op_follows_the_plan(stubs, monkeypatch):
    """FP6 autotune on and no ``default_backend``: the plan may pack tilescale (the hybrid won its race) or AITER's
    layout. Either way the cat op takes its entry without a fallback, under strict dispatch too, and is never raced."""
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    for choice in (lambda: GlobalBackendManager.set_auto_tune(True),
                   lambda: GlobalBackendManager.set_gemm_backend(None, PrecisionType.FP6, auto_tune=True)):  # fmt: skip
        GlobalBackendManager.reset()
        choice()
        stubs.calls.clear()
        reset_dispatch_report()
        _run(layout="tilescale")
        _run(layout="aiter")
        assert [c[0] for c in stubs.calls] == ["hybrid", "gemm", "gemm"]
        assert _choices() == {("FLYDSL_HYBRID", "default"): 1, ("FLYDSL", "default"): 1}


def test_the_cat_is_not_asked_while_a_race_decides_the_layouts(stubs):
    """Cat or two GEMMs rounds differently, and each rank races alone: ``mxfp6_cat_supported`` is False while autotune
    decides the layouts by timing, and the same on every rank otherwise."""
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


def test_a_call_the_kernel_cannot_take_falls_back_through_the_dispatcher(stubs, caplog):
    """FLYDSL_HYBRID's ``can_handle`` is False; the dispatcher falls back to the FLYDSL entry: warned, recorded as FALLBACK.
    The fallback needs AITER's layout (the other entry reads nothing else), so operands in that layout run on the two
    native GEMMs, with their different rounding."""
    stubs.takes = False
    ops = _run(layout="aiter", default_backend=HYBRID.value)
    assert [c[:3] for c in stubs.calls] == [("gemm", "aiter", K), ("gemm", "aiter", K2)]
    assert all(c[3] is None for c in stubs.calls)  # the bias belongs to the epilogue
    assert all(c[4] == NATIVE.value for c in stubs.calls)  # the inner GEMMs are the entry's own backend
    assert _choices() == {("FLYDSL", "fallback"): 1}
    assert ops["out"].shape == (M, N)
    assert not any(c[0] == "hybrid" for c in stubs.calls)  # nothing ran inside the hybrid's execute


def test_strict_dispatch_forbids_the_fallback(stubs, monkeypatch):
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _run(layout="aiter", default_backend=HYBRID.value)  # the hybrid takes tilescale operands only
    assert not stubs.calls
    stubs.takes = (
        False  # nothing reads refused tilescale operands: no fallback exists, so it is not a strict error
    )
    with pytest.raises(ValueError, match="No compatible backend"):
        _run(layout="tilescale", default_backend=HYBRID.value)
    stubs.takes = True
    _run(layout="aiter")  # the default FLYDSL takes AITER's layout: no fallback
    _run(layout="tilescale", default_backend=HYBRID.value)  # the kernel takes it: no fallback
    assert [c[0] for c in stubs.calls] == ["gemm", "gemm", "hybrid"]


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
    with pytest.raises(ValueError, match="nothing can read the tilescale operands"):
        cat.gemm_fp6_cat_out_impl._init_fn(
            *(ops[n] for n in _CAT_ARGS), layout="tilescale", default_backend=HYBRID.value
        )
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
    with pytest.raises(ValueError, match="cannot handle"):
        _run(layout="aiter")  # the hybrid entry reads the tilescale layout only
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
    ``bias`` are read. (``out`` is ``x`` itself is fine: the sum is formed before ``out`` is written.)"""
    stubs.takes = False
    base = _operands()
    big = torch.zeros(M * N * 2, dtype=torch.bfloat16)
    for name, over in {
        "h overlaps x": dict(x=big[: M * N].view(M, N), h=big[M * N // 2 : M * N // 2 + M * N].view(M, N)),
        "out overlaps h": dict(out=big[: M * N].view(M, N), h=big[1 : M * N + 1].view(M, N)),
        "bias overlaps h": dict(h=big[: M * N].view(M, N), bias=big[:N]),
    }.items():
        ops = dict(base, **over)
        with pytest.raises(ValueError, match="No compatible backend"):
            _run(layout="aiter", **ops)
    assert not stubs.calls
    x = base["x"].clone()
    ops = _run(layout="aiter", x=x, out=x)  # in place
    assert [c[0] for c in stubs.calls] == ["gemm", "gemm"]
    assert ops["out"] is x
    # a non-contiguous x (a column slice) is served, not a RuntimeError after the pick
    wide = torch.randn(M, 2 * N).bfloat16()
    xs = wide[:, :N]
    stubs.calls.clear()
    ops = _run(layout="aiter", x=xs)
    want = _emulate(stubs.values, ops["bias"], xs, ops["gate"])
    assert torch.equal(ops["out"], want[1]) and torch.equal(ops["h"], want[0])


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
