###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host tests (no GPU: the packers, the GEMMs and the Triton column sum are replaced by recorders) of the primitives of the
A6W6 kernel set: which kernel each one calls, with which arguments and in which layouts, what it hands back, what it refuses
before any kernel runs. The halves over a stub set are in ``test_fp6_halves.py``; the two A6W6 ops composed from the set
(launch order, saved tensors, fakes) are in ``test_mlp_fp6.py`` and ``test_mlp_proj_fp6.py``; the same ops on the GPU in
``test_fp6_fused_ops_gfx950.py``.
"""

import dataclasses

import pytest
import torch

import primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set as a6w6set
from primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set import A6W6KernelSet
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import (
    ActKind,
    ActLeg,
    Caps,
    Fprop,
    GradLeg,
    GradOperand,
    Packed,
    WeightOperand,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import MXFP6Prologue

BF16, U8 = torch.bfloat16, torch.uint8
GELU, NONE = ActKind.GELU_TANH, ActKind.NONE
M, K, N = 256, 512, 768
LAYOUTS = (
    "tilescale,fp4,aiter"  # three different roles: the pack layouts of the operands tell the calls apart
)


def _t(*shape, dtype=BF16):
    return torch.zeros(shape, dtype=dtype)


def _p(tag):
    return Packed(torch.full((4,), tag, dtype=U8), torch.full((2,), tag, dtype=U8))


class _Spy:
    """Recorders in the place of every kernel the set calls; each returns operands that carry the call's number."""

    def __init__(self, monkeypatch):
        self.calls = []
        for name in (
            "quantize_mxfp6_dual",
            "quantize_mxfp6_row",
            "quantize_mxfp6_fused_dual",
            "quantize_mxfp6_pair_dual",
            "quantize_mxfp6_joined_dual",
            "gemm_fp6_impl",
            "gemm_fp6_out_impl",
        ):
            monkeypatch.setattr(
                a6w6set, name, getattr(self, "_" + name.replace("quantize_mxfp6_", "q_")), raising=True
            )
        monkeypatch.setattr(a6w6set, "colsum_kernel", self)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def _log(self, name, args, kwargs):
        self.calls.append((name, args, kwargs))
        return len(self.calls)

    def _blobs(self, n, count):
        """The blobs of call ``n``: blob ``i`` is filled with ``10 * n + i``, so that two legs of one launch tell apart."""
        return tuple(torch.full((4 if i % 2 == 0 else 2,), 10 * n + i, dtype=U8) for i in range(count))

    def _q_dual(self, *a, **k):
        return self._blobs(self._log("dual", a, k), 4)

    def _q_row(self, *a, **k):
        return self._blobs(self._log("row", a, k), 2)

    def _q_fused_dual(self, *a, **k):
        n = self._log("fused_dual", a, k)
        return (*self._blobs(n, 4), torch.full((2, a[0].shape[1]), float(n)))

    def _q_pair_dual(self, *a, **k):
        if k.get("joined"):  # one operand: row, row scale, column, column scale
            return self._blobs(self._log("pair_dual_joined", a, k), 4)
        return self._blobs(self._log("pair_dual", a, k), 8)

    def _q_joined_dual(self, *a, **k):
        n = self._log("joined_dual", a, k)
        return (*self._blobs(n, 4), torch.zeros((0, 0)))

    def _gemm_fp6_impl(self, *a, **k):
        self._log("gemm", a, k)
        return torch.zeros((a[4], a[5]), dtype=BF16)

    def _gemm_fp6_out_impl(self, *a, **k):
        self._log("out_gemm", a, k)

    def __getitem__(self, grid):  # colsum_kernel[grid](...)
        return lambda *a, **k: self._log("colsum", (grid, *a), k)

    def named(self, name):
        return [c for c in self.calls if c[0] == name]


def _set(**kw):
    return A6W6KernelSet(LAYOUTS, m=M, n=N, k=K, **kw)


def test_the_capabilities_are_what_the_set_implements():
    assert A6W6KernelSet.name == "A6W6"
    assert A6W6KernelSet.caps == Caps(
        act_in_pack=frozenset({GELU}),
        act_grad_in_pack=frozenset({GELU}),
        joined_legs=False,
        segmented_legs=True,
        two_source_grad_pack=False,
        epilogue_act=False,
        wgrad_into=True,
    )
    # merged_legs and two_source_grad_pack are the capabilities an instance turns on, each only itself
    assert _set().caps == A6W6KernelSet.caps
    assert _set(merged_legs=True).caps == dataclasses.replace(A6W6KernelSet.caps, joined_legs=True)
    assert _set(two_source_grad_pack=True).caps == dataclasses.replace(
        A6W6KernelSet.caps, two_source_grad_pack=True
    )
    assert not A6W6KernelSet.caps.joined_legs  # the class (the default recipe) is unchanged
    assert not A6W6KernelSet.caps.two_source_grad_pack


@pytest.mark.parametrize("bad", ["aiter,aiter", "aiter,aiter,aiter,aiter", "aiter,fp8,aiter"])
def test_the_plan_is_three_known_gemm_layouts(bad):
    with pytest.raises(ValueError, match="fwd,dgrad,wgrad"):
        A6W6KernelSet(bad, m=M, n=N, k=K)


def test_pack_act_packs_a_plain_leg_in_the_forward_layout_and_the_wgrad_layout(monkeypatch):
    ks, spy, x = _set(), _Spy(monkeypatch), _t(M, K)
    (op,) = ks.pack_act((ActLeg(x, NONE, None),), joined=False, want_col=True)
    ((name, args, kwargs),) = spy.calls
    assert (name, args, kwargs) == (
        "dual",
        (x, "ts_a", "aiter"),
        {},
    )  # the roles of fwd = tilescale, wgrad = aiter
    assert op.row.q.tolist() == [10] * 4 and op.col.s.tolist() == [13] * 2  # blobs 0 and 3 of call 1
    spy.calls.clear()
    (op,) = ks.pack_act((ActLeg(x, NONE, None),), joined=False, want_col=False)
    assert spy.calls == [("row", (x, "ts_a"), {})] and op.col is None


@pytest.mark.parametrize("want_col", [True, False])
def test_pack_act_of_a_gelu_leg_adds_the_bias_and_applies_the_gelu_in_the_pack_in_both_directions(
    monkeypatch, want_col
):
    ks, spy, y, b = _set(), _Spy(monkeypatch), _t(M, K), _t(K)
    (op,) = ks.pack_act((ActLeg(y, GELU, b),), joined=False, want_col=want_col)
    # the fused packer has no row-only mode: the column operand comes along whether it is wanted or not
    assert spy.calls == [("fused_dual", (y, None, b, MXFP6Prologue.BIAS_GELU, False, "ts_a", "aiter"), {})]
    assert op.col is not None


@pytest.mark.parametrize("plain_first", [True, False])
def test_pack_act_of_a_plain_leg_and_a_gelu_leg_is_one_pair_pack_with_merged_act_pack(
    monkeypatch, plain_first
):
    ks, spy = _set(merged_act_pack=True), _Spy(monkeypatch)
    o, y, b = _t(M, K), _t(M, K), _t(K)
    legs = (ActLeg(o, NONE, None), ActLeg(y, GELU, b))
    ops = ks.pack_act(legs if plain_first else legs[::-1], joined=False, want_col=True)
    assert spy.calls == [
        ("pair_dual", (o, y, b, "ts_a", "aiter"), {})
    ]  # one launch, whichever order the legs come in
    o_op, act_op = (ops[0], ops[1]) if plain_first else (ops[1], ops[0])
    assert (
        o_op.row.q.tolist() == [10] * 4 and act_op.row.q.tolist() == [14] * 4
    )  # the pair's blobs 0-3 and 4-7
    assert len(ops) == 2 and all(op.col is not None for op in ops)


def test_pack_act_refuses_what_the_set_does_not_implement_before_any_kernel_runs(monkeypatch):
    ks, spy = _set(), _Spy(monkeypatch)
    plain, gelu = ActLeg(_t(M, K), NONE, None), ActLeg(_t(M, K), GELU, _t(K))
    with pytest.raises(NotImplementedError, match="A6W6 kernel set has no joined_legs.*merged_legs is off"):
        ks.pack_act((plain, gelu), joined=True, want_col=True)
    with pytest.raises(NotImplementedError, match="no merged_act_pack"):
        ks.pack_act((plain, gelu), joined=False, want_col=True)
    with pytest.raises(NotImplementedError, match="no segmented_legs"):
        ks.pack_act((plain, plain, plain), joined=False, want_col=True)
    with pytest.raises(NotImplementedError, match="a plain leg carries no bias"):
        ks.pack_act((ActLeg(_t(M, K), NONE, _t(K)),), joined=False, want_col=True)
    merged = _set(merged_act_pack=True)
    with pytest.raises(NotImplementedError, match="one plain leg and one GELU leg"):
        merged.pack_act((plain, plain), joined=False, want_col=True)
    with pytest.raises(NotImplementedError, match="no row-only mode"):
        merged.pack_act((plain, gelu), joined=False, want_col=False)
    assert spy.calls == []


@pytest.mark.parametrize("want_bwd", [True, False])
def test_pack_weight_is_one_dual_pack_or_the_row_pack(monkeypatch, want_bwd):
    ks, spy, w = _set(), _Spy(monkeypatch), _t(N, K)
    op = ks.pack_weight(w, want_bwd=want_bwd)
    # the forward operand contracts K in the forward's B layout, the dgrad operand contracts N in the dgrad's
    expected = ("dual", (w, "ts_b", "fp4_b"), {}) if want_bwd else ("row", (w, "ts_b"), {})
    assert spy.calls == [expected] and (op.bwd is not None) == want_bwd


def test_fprop_without_an_activation_is_the_gemm_with_the_bias(monkeypatch):
    ks, spy, b = _set(), _Spy(monkeypatch), _t(N)
    a, w = _p(1), _p(2)
    f = ks.fprop(a, w, n=N, k=K, bias=b)
    ((name, args, kwargs),) = spy.calls
    assert name == "gemm" and kwargs == {}
    # positional, as the bodies always called it: m, n, k, out dtype, granularity, bias, layout, default backend
    assert args[:4] == (a.q, a.s, w.q, w.s) and args[4:7] == (M, N, K) and args[7] is BF16 and args[9] is b
    assert (
        args[10:] == ("tilescale", None) and f.leg is None and f.grad_bias is None and f.out.shape == (M, N)
    )


def test_fprop_with_an_activation_leaves_the_bias_to_the_pack_and_hands_over_the_leg(monkeypatch):
    ks, spy, b = _set(default_backend=1), _Spy(monkeypatch), _t(N)
    f = ks.fprop(
        _p(1), _p(2), n=N, k=K, bias=b, act=GELU, alone=True
    )  # no epilogue in this set: ``alone`` changes nothing
    ((_, args, _),) = spy.calls
    assert args[9] is None and args[10:] == (
        "tilescale",
        1,
    )  # no bias in the GEMM; the plan's layout, the backend
    assert isinstance(f, Fprop) and f.leg == ActLeg(f.out, GELU, b) and f.grad_bias is b


def test_fprop_checks_the_linear_it_is_bound_to_before_any_kernel_runs(monkeypatch):
    ks, spy = _set(), _Spy(monkeypatch)
    with pytest.raises(ValueError, match=r"the linear \[768, 512\] was asked for one of \[768, 1024\]"):
        ks.fprop(_p(1), _p(2), n=N, k=2 * K, bias=None)
    assert spy.calls == []


def test_pack_grad_of_a_plain_gradient_is_one_dual_pack_in_the_dgrad_and_wgrad_layouts(monkeypatch):
    ks, spy, g = _set(), _Spy(monkeypatch), _t(M, N)
    out = ks.pack_grad((GradLeg(g, NONE, None, None),), want_bias_grad=False)
    assert spy.calls == [("dual", (g, "fp4_a", "aiter"), {})] and out.bias_grads == ()
    with pytest.raises(NotImplementedError, match="plain gradient pack with a bias gradient"):
        ks.pack_grad((GradLeg(g, NONE, None, None),), want_bias_grad=True)


@pytest.mark.parametrize("want_bias_grad", [True, False])
def test_pack_grad_of_a_gelu_leg_applies_the_derivative_in_the_pack_and_returns_the_partials_unfinished(
    monkeypatch, want_bias_grad
):
    ks, spy = _set(), _Spy(monkeypatch)
    pre, grad, bias = _t(M, N), _t(M, N), _t(N)
    out = ks.pack_grad((GradLeg(grad, GELU, pre, bias),), want_bias_grad=want_bias_grad)
    assert spy.calls == [
        (
            "fused_dual",
            (pre, grad, bias, MXFP6Prologue.BIAS_GELU_BACKWARD, want_bias_grad, "fp4_a", "aiter"),
            {},
        )
    ]
    # the packer's fp32 column-sum partials, as they came: the sum is ``finish_bias_grad``'s, after the GEMMs
    assert (len(out.bias_grads) == 1 and out.bias_grads[0].dtype == torch.float32) == want_bias_grad


def test_pack_grad_refuses_what_the_set_does_not_implement_before_any_kernel_runs(monkeypatch):
    ks, spy = _set(), _Spy(monkeypatch)
    g = GradLeg(_t(M, N), NONE, None, None)
    with pytest.raises(NotImplementedError, match="no two_source_grad_pack"):
        ks.pack_grad((g, g), want_bias_grad=False)
    with pytest.raises(ValueError, match="needs the saved pre-activation"):
        ks.pack_grad((GradLeg(_t(M, N), GELU, None, None),), want_bias_grad=False)
    assert spy.calls == []


class _TorchColsum:
    """``colsum_kernel[grid](src, out, n_rows, n_cols, ...)`` on torch: ``out = src.sum(0)`` in out's dtype."""

    calls = 0

    def __getitem__(self, grid):
        def launch(src, out, n_rows, n_cols, **kw):
            _TorchColsum.calls += 1
            out.copy_(src.sum(0))

        return launch


@pytest.mark.parametrize("triton_colsum", [False, True])
def test_finish_bias_grad_sums_the_partials_eagerly_or_with_the_triton_kernel(monkeypatch, triton_colsum):
    monkeypatch.setattr(a6w6set, "colsum_kernel", _TorchColsum())
    _TorchColsum.calls = 0
    ks, parts = _set(triton_colsum=triton_colsum), torch.randn(4, N)
    got = ks.finish_bias_grad(GradOperand(_p(1), _p(2), (parts,)))
    assert got.dtype is BF16 and torch.equal(got, parts.sum(0).to(BF16))
    assert _TorchColsum.calls == (1 if triton_colsum else 0)
    assert ks.finish_bias_grad(GradOperand(_p(1), _p(2), ())) is None


def test_dgrad_and_wgrad_are_the_plans_backward_gemms(monkeypatch):
    ks, spy = _set(default_backend=2), _Spy(monkeypatch)
    g_row, g_col, w_bwd, a_col = _p(1), _p(2), _p(3), _p(4)
    ks.dgrad(g_row, w_bwd)
    assert ks.wgrad(g_col, a_col) is not None
    dgrad, wgrad = spy.named("gemm")
    # dgrad [M, N] x [K, N]^T: (m, n, k) = (M, K, N), the plan's dgrad layout; wgrad [N, M] x [K, M]^T: (N, K, M), the wgrad's
    assert dgrad[1][:4] == (g_row.q, g_row.s, w_bwd.q, w_bwd.s) and dgrad[1][4:7] == (M, K, N)
    assert dgrad[1][10:] == ("fp4", 2)
    assert wgrad[1][:4] == (g_col.q, g_col.s, a_col.q, a_col.s) and wgrad[1][4:7] == (N, K, M)
    assert wgrad[1][10:] == ("aiter", 2)


@pytest.mark.parametrize("overwrite", [True, None])
def test_wgrad_into_stores_with_beta_zero_when_it_may(monkeypatch, overwrite):
    ks, spy = _set(), _Spy(monkeypatch)
    g_col, a_col, buf = _p(1), _p(2), _t(N, K)
    assert ks.wgrad(g_col, a_col, into=buf, overwrite=overwrite) is None
    ((name, args, _),) = spy.calls
    # gemm_fp6_out_impl(a, a_s, b, b_s, out, m, n, k, granularity, bias, record_ownership, layout, backend): the wgrad as [N, K] = [N, M] x [K, M]^T
    assert name == "out_gemm" and args[4] is buf and args[5:8] == (N, K, M) and args[9] is None
    assert args[10] is True and args[11:] == ("aiter", None)  # recorded as overwritten by the GEMM itself


def test_wgrad_into_adds_when_it_may_not_store(monkeypatch):
    ks, spy = _set(), _Spy(monkeypatch)
    buf = torch.ones((N, K), dtype=BF16)
    assert ks.wgrad(_p(1), _p(2), into=buf, overwrite=False) is None
    assert [c[0] for c in spy.calls] == ["gemm"] and torch.equal(
        buf, torch.ones((N, K), dtype=BF16)
    )  # + zeros
    # the set's own say: a buffer a store cannot host (not bf16) is added into
    spy.calls.clear()
    assert ks.wgrad(_p(1), _p(2), into=torch.zeros((N, K), dtype=torch.float32), overwrite=None) is None
    assert [c[0] for c in spy.calls] == ["gemm"]


def test_saved_returns_the_blobs_restore_types_them_back_and_the_weights_backward_operand_is_the_one_saved():
    ks = _set()
    col = Packed(_t(4, dtype=U8), _t(2, dtype=U8))
    assert ks.saved(col) == (col.q, col.s) and ks.restore((col.q, col.s)) == col
    w = _t(N, K)
    both = WeightOperand(_p(1), _p(2))
    assert ks.save_weight(w, both) == (both.bwd.q, both.bwd.s) and ks.weight_bwd((col.q, col.s)) == col
    with pytest.raises(ValueError, match="packed without its backward operand"):
        ks.save_weight(w, WeightOperand(_p(1), None))


# ── merged_legs: the legs as ONE operand ─────────────────────────────────────────────────────────────────────

PAIR_LAYOUTS = "tilescale,fp4,fp4"  # the activation is packed in ("ts_a", "fp4_b"): the pair packer's layouts
TS_LAYOUTS = "tilescale,tilescale,tilescale"  # ("ts_a", "ts_b"): the joined packer's
KO, F_ = 256, 512


def _joined_set(layouts=PAIR_LAYOUTS, pair_error=None, **kw):
    return A6W6KernelSet(layouts, m=M, n=N, k=KO + F_, merged_legs=True, **kw)


@pytest.fixture
def pair_contract(monkeypatch):
    """FlyDSL is not importable on the host: the pair packer's shape contract is stubbed (met)."""
    monkeypatch.setattr(a6w6set, "mxfp6_pair_pack_error", lambda m, w0, w1, joined=False: None)


def _legs():
    return ActLeg(_t(M, KO), NONE, None), ActLeg(_t(M, F_), GELU, _t(F_))


@pytest.mark.parametrize("want_col", [True, False])
def test_joined_legs_are_one_pair_pack_into_one_operand_in_the_pair_layouts(
    monkeypatch, pair_contract, want_col
):
    ks, spy = _joined_set(), _Spy(monkeypatch)
    o, act = _legs()
    ops = ks.pack_act((o, act), joined=True, want_col=want_col)
    # ONE launch of the joined pair packer, the legs as they are (no concatenation, no copy), the bias of the GELU leg
    assert spy.calls == [("pair_dual_joined", (o.t, act.t, act.bias, "ts_a", "fp4_b"), {"joined": True})]
    (op,) = ops
    assert op.row.q.tolist() == [10] * 4 and op.row.s.tolist() == [11] * 2
    # the packer has no row-only mode: the column operand comes along and is dropped without want_col
    assert (op.col is not None) == want_col
    if want_col:
        assert op.col.q.tolist() == [12] * 4 and op.col.s.tolist() == [13] * 2


def test_joined_legs_fall_back_to_the_joined_packer_off_the_pair_layouts(monkeypatch):
    ks, spy = _joined_set(TS_LAYOUTS), _Spy(monkeypatch)
    o, act = _legs()
    (op,) = ks.pack_act((o, act), joined=True, want_col=True)
    # BIAS_GELU on the second leg only, no aux input, no column sum, the plan's layouts (two launches inside the packer)
    assert spy.calls == [
        ("joined_dual", (o.t, act.t, None, act.bias, MXFP6Prologue.BIAS_GELU, False, "ts_a", "ts_b"), {})
    ]
    assert op.col is not None


def test_joined_legs_fall_back_to_the_joined_packer_when_the_pair_packer_refuses_the_shape(monkeypatch):
    monkeypatch.setattr(a6w6set, "mxfp6_pair_pack_error", lambda m, w0, w1, joined=False: "M / 256 is odd")
    ks, spy = _joined_set(), _Spy(monkeypatch)
    o, act = _legs()
    ks.pack_act((o, act), joined=True, want_col=True)
    assert [c[0] for c in spy.calls] == ["joined_dual"] and spy.calls[0][1][-2:] == ("ts_a", "fp4_b")


def test_the_joined_operand_is_read_by_one_gemm_over_the_widths_sum(monkeypatch, pair_contract):
    ks, spy = _joined_set(), _Spy(monkeypatch)
    o, act = _legs()
    (op,) = ks.pack_act((o, act), joined=True, want_col=True)
    w = ks.pack_weight(_t(N, KO + F_), want_bwd=True)
    spy.calls.clear()
    f = ks.fprop(op.row, w.fwd, n=N, k=KO + F_, bias=None)
    ((name, args, _),) = spy.calls
    assert name == "gemm" and args[4:7] == (M, N, KO + F_) and args[10] == "tilescale" and f.leg is None


def test_joined_legs_refuse_what_they_do_not_pack_before_any_kernel_runs(monkeypatch, pair_contract):
    ks, spy = _joined_set(), _Spy(monkeypatch)
    o, act = _legs()
    with pytest.raises(NotImplementedError, match="one plain leg followed by one GELU leg"):
        ks.pack_act((act, o), joined=True, want_col=True)
    with pytest.raises(NotImplementedError, match="one plain leg followed by one GELU leg"):
        ks.pack_act((o, o), joined=True, want_col=True)
    with pytest.raises(NotImplementedError, match="one plain leg followed by one GELU leg"):
        ks.pack_act((o,), joined=True, want_col=True)
    with pytest.raises(NotImplementedError, match="one plain leg followed by one GELU leg"):
        ks.pack_act((ActLeg(o.t, NONE, _t(KO)), act), joined=True, want_col=True)
    with pytest.raises(ValueError, match="side by side"):  # the widths are not the linear's K
        A6W6KernelSet(PAIR_LAYOUTS, m=M, n=N, k=2 * (KO + F_), merged_legs=True).pack_act(
            (o, act), joined=True, want_col=True
        )
    with pytest.raises(ValueError, match="tilescale layout"):  # no joined pack in the aiter layout
        _joined_set("aiter,aiter,aiter").pack_act((o, act), joined=True, want_col=True)
    with pytest.raises(ValueError, match="multiples of 256"):
        A6W6KernelSet(TS_LAYOUTS, m=M, n=N, k=100 + F_, merged_legs=True).pack_act(
            (ActLeg(_t(M, 100), NONE, None), act), joined=True, want_col=True
        )
    assert spy.calls == []


def test_joined_pack_error_says_whether_the_linear_can_pack_its_legs_joined(monkeypatch, pair_contract):
    assert a6w6set.joined_pack_error(PAIR_LAYOUTS, M, KO, F_) is None
    assert a6w6set.joined_pack_error(TS_LAYOUTS, M, KO, F_) is None
    assert "tilescale layout" in a6w6set.joined_pack_error("aiter,aiter,aiter", M, KO, F_)
    assert "multiples of 256" in a6w6set.joined_pack_error(TS_LAYOUTS, M, 100, F_)
    # the layout case names the setting that plans the tilescale layouts; the shape case does not need it
    assert "default_backend=BackendType.FLYDSL_HYBRID and pin no other backend" in a6w6set.joined_pack_error(
        "aiter,aiter,aiter", M, KO, F_
    )
    assert (
        "with autotune off (set_auto_tune, PRIMUS_TURBO_AUTO_TUNE, an MXFP6 autotune request)"
        in a6w6set.joined_pack_error("aiter,aiter,aiter", M, KO, F_)
    )
    assert "FLYDSL_HYBRID" not in a6w6set.joined_pack_error(TS_LAYOUTS, M, 100, F_)


def test_joined_pack_error_names_the_setting_only_when_an_activation_layout_is_aiters():
    """The operand is the activation, packed in the forward GEMM's A layout and the wgrad GEMM's B layout: an AITER dgrad
    plan is not read by this pack, so a shape error under it gets no remedy (as in ``grad_joined_pack_error``)."""
    hybrid = "default_backend=BackendType.FLYDSL_HYBRID and pin no other backend"
    for layouts in ("aiter,tilescale,tilescale", "tilescale,tilescale,aiter"):
        assert hybrid in a6w6set.joined_pack_error(layouts, M, 100, F_), layouts
    assert "FLYDSL_HYBRID" not in a6w6set.joined_pack_error("tilescale,aiter,tilescale", M, 100, F_)
    assert "multiples of 256" in a6w6set.joined_pack_error("tilescale,aiter,tilescale", M, 100, F_)


# ── the two-source gradient pack (two_source_grad_pack): [head grad | dGELU(act grad)] as ONE operand ───────────────────────

GRAD_LAYOUTS = "tilescale,fp4,fp4"  # tilescale-family layouts: what the joined packer writes
W0, W1 = 256, 512  # the head's width and the activation's: W0 + W1 = N


def _two_source(monkeypatch, **kw):
    return A6W6KernelSet(GRAD_LAYOUTS, m=M, n=N, k=K, two_source_grad_pack=True, **kw), _Spy(monkeypatch)


@pytest.mark.parametrize("want_bias_grad", [True, False])
def test_two_source_pack_grad_is_one_joined_launch_with_the_dgelu_prologue_on_the_second_source(
    monkeypatch, want_bias_grad
):
    ks, spy = _two_source(monkeypatch)
    head, pre, grad_act, b1 = _t(M, W0), _t(M, W1), _t(M, W1), _t(W1)
    out = ks.pack_grad(
        (GradLeg(head, NONE, None, None), GradLeg(grad_act, GELU, pre, b1)), want_bias_grad=want_bias_grad
    )
    (call,) = spy.calls  # one launch of the packer (itself two kernels), nothing else
    name, args, _ = call
    r = ks.roles
    # x0 = the head's gradient, x1 = the saved pre-activation, aux1 = the activation's gradient, then the bias, the prologue
    assert name == "joined_dual"
    assert all(a is b for a, b in zip(args[:4], (head, pre, grad_act, b1)))
    assert args[4:] == (MXFP6Prologue.BIAS_GELU_BACKWARD, want_bias_grad, r.g_n, r.g_m)
    assert (
        isinstance(out, GradOperand)
        and out.row.q.tolist() == [10, 10, 10, 10]
        and out.col.q.tolist()[0] == 12
    )
    assert len(out.bias_grads) == int(want_bias_grad)


def test_two_source_pack_grad_refuses_before_any_kernel_runs(monkeypatch):
    ks, spy = _two_source(monkeypatch)
    plain = GradLeg(_t(M, W0), NONE, None, None)
    act = GradLeg(_t(M, W1), GELU, _t(M, W1), None)
    with pytest.raises(NotImplementedError, match="two_source_grad_pack of these legs"):
        ks.pack_grad((act, plain), want_bias_grad=False)
    with pytest.raises(NotImplementedError, match="two_source_grad_pack of these legs"):
        ks.pack_grad((plain, plain), want_bias_grad=False)
    with pytest.raises(ValueError, match="takes no pre-activation and no bias"):
        ks.pack_grad((GradLeg(_t(M, W0), NONE, None, _t(W0)), act), want_bias_grad=False)
    with pytest.raises(ValueError, match="needs the saved pre-activation"):
        ks.pack_grad((plain, GradLeg(_t(M, W1), GELU, None, None)), want_bias_grad=False)
    with pytest.raises(ValueError, match="column blocks of the"):  # widths that do not add up to N
        ks.pack_grad((GradLeg(_t(M, W0 * 2), NONE, None, None), act), want_bias_grad=False)
    with pytest.raises(ValueError, match="column blocks of the"):  # pre-activation of another shape
        ks.pack_grad((plain, GradLeg(_t(M, W1), GELU, _t(M, W1 + 256), None)), want_bias_grad=False)
    off = A6W6KernelSet(GRAD_LAYOUTS, m=M, n=N, k=K)  # the option is off
    with pytest.raises(NotImplementedError, match="no two_source_grad_pack.*is off"):
        off.pack_grad((plain, act), want_bias_grad=False)
    assert spy.calls == []


@pytest.mark.parametrize(
    "layouts, m, w0, w1, want",
    [
        ("tilescale,fp4,fp4", 256, 256, 512, None),
        ("tilescale,tilescale,tilescale", 512, 768, 1024, None),
        ("tilescale,fp4,fp4", 256, 256, 500, "multiples of 256"),
        ("tilescale,fp4,fp4", 200, 256, 512, "multiples of 256"),
        ("tilescale,fp4,aiter", 256, 256, 512, "tilescale layouts"),
        ("aiter,aiter,aiter", 256, 256, 512, "tilescale layouts"),
    ],
)
def test_grad_joined_pack_error_is_arithmetic_on_the_plan_and_the_shape(layouts, m, w0, w1, want):
    why = a6w6set.grad_joined_pack_error(layouts, m, w0, w1)
    assert (why is None) if want is None else (want in why)


def test_grad_joined_pack_error_names_the_setting_that_plans_the_tilescale_layouts():
    """As ``joined_pack_error`` does (the same sentence), when an AITER gradient layout is what the pack cannot read."""
    hybrid = "default_backend=BackendType.FLYDSL_HYBRID and pin no other backend"
    for layouts in ("aiter,aiter,aiter", "tilescale,fp4,aiter", "tilescale,aiter,fp4"):
        assert hybrid in a6w6set.grad_joined_pack_error(layouts, 256, 256, 512), layouts
        assert (
            "with autotune off (set_auto_tune, PRIMUS_TURBO_AUTO_TUNE, an MXFP6 autotune request)"
            in a6w6set.grad_joined_pack_error(layouts, 256, 256, 512)
        ), layouts
    fwd = a6w6set.joined_pack_error("aiter,aiter,aiter", M, KO, F_)
    grad = a6w6set.grad_joined_pack_error("aiter,aiter,aiter", 256, 256, 512)

    def sentence(why):
        return why[why.index(": only the FLYDSL_HYBRID") : why.index("; this linear's are")]

    assert sentence(fwd) == sentence(grad)
    # a shape error has none, even when the forward plan is AITER's (the gradient layouts are tilescale)
    assert "FLYDSL_HYBRID" not in a6w6set.grad_joined_pack_error("tilescale,fp4,fp4", 256, 256, 500)
    assert "FLYDSL_HYBRID" not in a6w6set.grad_joined_pack_error("aiter,tilescale,tilescale", 256, 256, 500)


def test_a_two_source_pack_of_the_aiter_layout_is_refused(monkeypatch):
    ks = A6W6KernelSet("tilescale,fp4,aiter", m=M, n=N, k=K, two_source_grad_pack=True)
    spy = _Spy(monkeypatch)
    with pytest.raises(ValueError, match="tilescale layouts"):
        ks.pack_grad(
            (GradLeg(_t(M, W0), NONE, None, None), GradLeg(_t(M, W1), GELU, _t(M, W1), None)),
            want_bias_grad=False,
        )
    assert spy.calls == []
