###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``mlp_proj_fp6(..., fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=(w1, b1, w_o, w_2))``: the gradients of
the four parameters go into their ``main_grad``s -- views of one flat gradient buffer -- stored (beta = 0) or added,
chosen per parameter by the caller, by three ``mxfp6_wgrad_into_`` calls (one mutated buffer each) and
``mlp_fp6_bgrad_into_``.

Host tests run everywhere (the packers and the GEMMs are host stand-ins, the ops have CPU kernels): the modes against
the returned gradients on views of one flat buffer, the switch for ``wgrad_overwrite=None``, ``b1``'s gradient
returned (``bgrad_into_main_grad=False``), the claim and the refusals, every pack of the backward reaching the wgrad GEMM
of its plan (the output-gradient pack shared by fc2 and the attention half, or not), and the backward op's fake for
every combination of weights sent to a buffer. gfx950 tests run the real GEMMs: bit-identical to the returned-gradient
path for store, add and mixed modes, eager and under ``torch.compile(fullgraph=True)`` with no graph break, the buffer
NaN-poisoned first, the pad untouched, the ownership records at the views' own addresses, no allocation of the
buffer's size, and ``MXFP6PrequantizedWeight`` weights.
"""

import itertools

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig
from primus_turbo.pytorch.kernels.gemm import mlp_fp6_impl as mlp_impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import mxfp6_linear_plan
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import join_mlp_fp6_layouts
from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_impl import (
    mlp_proj_fp6_pack_x,
    mlp_proj_fp6_shares_grad_pack,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6Prologue,
)
from primus_turbo.pytorch.ops.mlp_proj_fp6 import mlp_proj_fp6
from tests.pytorch.ops import test_mlp_proj_fp6 as proj_tests
from tests.pytorch.ops.main_grad_helpers import (
    BF16,
    GPU_CONFIGS,
    compiled_fullgraph,
    flat_views,
    fresh_ownership,
    graph_breaks,
    outside_views_untouched,
    peak_growth,
    records,
    requires_gfx950,
    slice_of,
)
from tests.pytorch.ops.test_mlp_fp6 import _register_cpu_kernels
from tests.pytorch.ops.test_mlp_proj_fp6 import (
    AITER_CFG,
    PLANS,
    _clone,
    _operands,
    _plan,
    _shared_g,
)

_register_cpu_kernels()  # the CPU kernels of the main_grad ops (mxfp6_wgrad_into_, mlp_fp6_bgrad_into_)

SWITCH = "PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT"
MEGATRON = dict(fuse_bgrad_accum_pattern="megatron")
NAMES = ("w1", "b1", "w_o", "w_2")  # the order of wgrad_overwrite

# which parameters store (True) and which add (False); the single stores say which weight goes where
MODES = {
    "store": (True,) * 4,
    "add": (False,) * 4,
    "mixed": (True, False, True, False),
    "mixed2": (False, True, False, True),
    "only_w1": (True, False, False, False),
    "only_b1": (False, True, False, False),
    "only_w_o": (False, False, True, False),
    "only_w_2": (False, False, False, True),
}

# host sizes: every dimension a multiple of 256, all distinct so that a pack routed to the wrong GEMM has the wrong size
HM, HK, HF, HH, HKO = 256, 256, 512, 768, 1024


# ── host ────────────────────────────────────────────────────────────────────────────────────────────────────


class _Stubs(proj_tests._Stubs):
    """The proj stand-ins plus ``gemm_fp6_out_impl``, which the store path of ``mxfp6_wgrad_into_`` calls: the GEMM
    stored into ``out`` with beta = 0, reported as overwritten on request, logged as ``out_gemm``."""

    def out_gemm(
        self,
        a,
        a_s,
        b,
        b_s,
        out,
        m,
        n,
        k,
        granularity,
        bias=None,
        record_ownership=False,
        layout="aiter",
        default_backend=None,
    ):
        out.copy_(self.gemm(a, a_s, b, b_s, m, n, k, out.dtype, granularity, bias, layout, default_backend))
        self.log.pop()  # the GEMM stub logged itself; this call is an out_gemm
        self.log.append(("out_gemm", (m, n, k), layout, record_ownership))
        if record_ownership:
            grad_ownership.record_overwrite(out)


def _install_host(monkeypatch, real: bool) -> _Stubs:
    monkeypatch.setattr(proj_tests, "_Stubs", _Stubs)
    stubs = proj_tests._install(monkeypatch, real)
    # the main_grad ops live in mlp_fp6_impl
    monkeypatch.setattr(mlp_impl, "gemm_fp6_impl", stubs.gemm)
    monkeypatch.setattr(mlp_impl, "gemm_fp6_out_impl", stubs.out_gemm)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.delenv(SWITCH, raising=False)
    envs.reset_cache(SWITCH)
    fresh_ownership()
    return stubs


@pytest.fixture
def host(monkeypatch):
    """Host stand-ins for the packers and the GEMMs (AITER-layout reference packs, a dequantised GEMM), no CUDA graph
    capture, an empty ownership log, the switch unset."""
    yield _install_host(monkeypatch, real=True)
    monkeypatch.delenv(SWITCH, raising=False)
    envs.reset_cache(SWITCH)
    fresh_ownership()


def _switch(monkeypatch, on: bool):
    monkeypatch.setenv(SWITCH, "1" if on else "0")
    envs.reset_cache(SWITCH)


def _host_inputs(seed, *, b1=True, b_out=False):
    """``(ops, grad_out)``: ``ops = (x, w1, b1, o, w_o, w_2, b_out)`` as ``_operands`` makes them."""
    torch.manual_seed(seed)
    return _operands(HM, HK, HF, HH, HKO, b1=b1, b_out=b_out), torch.randn(HM, HH).to(BF16)


def _returned(ops, grad_out, config=AITER_CFG):
    """The default path on a copy of ``ops``: ``(out, ops)`` with the gradients in ``.grad``."""
    ref_ops = _clone(*ops)
    out = mlp_proj_fp6(*ref_ops, config=config)
    out.backward(grad_out)
    return out, ref_ops


def _with_views(ops, flags, priors, *, pad=4096, claimed=False, device="cpu", fill=float("nan")):
    """``(x, w1, b1, o, w_o, w_2, b_out)`` copies of ``ops`` whose four parameters are ``nn.Parameter``s with
    ``main_grad`` views of one flat buffer behind ``pad`` elements: a view of an adding parameter starts as its
    prior, the others as ``fill``. Returns ``(operands, flat, views)``."""
    x, w1, b1, o, w_o, w_2, b_out = _clone(*ops)
    params = [None if t is None else torch.nn.Parameter(t.detach().clone()) for t in (w1, b1, w_o, w_2)]
    present = [p for p in params if p is not None]
    flat, views = flat_views([p.shape for p in present], pad=pad, device=device, fill=fill)
    it = iter(zip(present, views))
    for index, p in enumerate(params):
        if p is None:
            continue
        _, view = next(it)
        if not flags[index]:
            view.copy_(priors[index])
        p.main_grad, p.grad_added_to_main_grad = view, claimed
    return (x, params[0], params[1], o, params[2], params[3], b_out), flat, [p.main_grad for p in present]


def _priors(ops, seed=1):
    gen = torch.Generator().manual_seed(seed)
    return [
        None if t is None else (torch.randn(t.shape, generator=gen) * 0.1).to(BF16)
        for t in (ops[1], ops[2], ops[4], ops[5])
    ]


@pytest.mark.parametrize("flags", MODES.values(), ids=MODES.keys())
def test_the_gradients_land_in_views_of_a_flat_buffer_as_the_returned_path_gives_them(
    host, monkeypatch, flags
):
    """On views of one buffer behind a pad: a stored view holds the returned gradient bit for bit, an added one its prior
    plus it; ``x``, ``o`` and ``b_out`` get their gradients as before; the pad and the gaps are untouched, every
    parameter is claimed, a store is recorded at the view's own address (an add records nothing), and the switch -- set
    the other way -- is not consulted."""
    _switch(monkeypatch, not all(flags))
    ops, grad_out = _host_inputs(1, b_out=True)
    ref_out, ref = _returned(ops, grad_out)
    priors = _priors(ops)
    got_ops, flat, views = _with_views(ops, flags, priors)
    fresh_ownership()
    got_out = mlp_proj_fp6(*got_ops, config=AITER_CFG, wgrad_overwrite=flags, **MEGATRON)
    got_out.backward(grad_out)

    assert torch.equal(got_out, ref_out)
    x, w1, b1, o, w_o, w_2, b_out = got_ops
    for name, got, want in (("x", x, ref[0]), ("o", o, ref[3]), ("b_out", b_out, ref[6])):
        assert torch.equal(got.grad, want.grad), name
    for index, (name, view, param, want) in enumerate(
        zip(NAMES, views, (w1, b1, w_o, w_2), (ref[1], ref[2], ref[4], ref[5]))
    ):
        expected = want.grad if flags[index] else priors[index].clone().add_(want.grad)
        assert torch.equal(view, expected), name
        assert param.grad_added_to_main_grad, name
        assert param.grad.shape == param.shape  # the placeholder: never read
    assert outside_views_untouched(flat, views)
    assert records() == {slice_of(v) for v, stored in zip(views, flags) if stored}


@pytest.mark.parametrize("on", [True, False], ids=["switch_on", "switch_off"])
def test_none_keeps_the_switch_and_the_buffer_in_charge(host, monkeypatch, on):
    """``wgrad_overwrite=None`` is the behaviour of ``fuse_bgrad_accum_pattern`` alone: the switch on stores every
    gradient into its bf16 buffer (recorded), off adds."""
    _switch(monkeypatch, on)
    ops, grad_out = _host_inputs(2)
    _, ref = _returned(ops, grad_out)
    priors = _priors(ops)
    got_ops, flat, views = _with_views(ops, (on,) * 4, priors)  # a store starts on NaN, an add on its prior
    fresh_ownership()
    mlp_proj_fp6(*got_ops, config=AITER_CFG, **MEGATRON).backward(grad_out)
    for index, (view, want) in enumerate(zip(views, (ref[1], ref[2], ref[4], ref[5]))):
        assert torch.equal(view, want.grad if on else priors[index].clone().add_(want.grad)), NAMES[index]
    assert outside_views_untouched(flat, views)
    assert records() == ({slice_of(v) for v in views} if on else set())


def test_without_the_pattern_the_gradients_are_returned_and_main_grad_is_left_alone(host, monkeypatch):
    _switch(monkeypatch, True)
    ops, grad_out = _host_inputs(3)
    _, ref = _returned(ops, grad_out)
    got_ops, flat, views = _with_views(ops, (True,) * 4, _priors(ops))
    mlp_proj_fp6(*got_ops, config=AITER_CFG).backward(grad_out)
    for index, (param, want) in enumerate(
        zip((got_ops[1], got_ops[2], got_ops[4], got_ops[5]), ref[1:3] + ref[4:6])
    ):
        assert torch.equal(param.grad, want.grad), NAMES[index]
        assert param.main_grad.isnan().all() and not param.grad_added_to_main_grad
    assert records() == set()


@pytest.mark.parametrize(
    "flags", [(True, False, True, True), (False, False, False, True)], ids=["store", "add_w_2"]
)
def test_bgrad_into_main_grad_false_returns_b1s_gradient_as_usual(host, monkeypatch, flags):
    """``b1``'s gradient is then autograd's as the default path gives it (no ``main_grad``, no claim, no record for
    it) and the three weights behave as before."""
    _switch(monkeypatch, not all(flags))
    ops, grad_out = _host_inputs(4)
    _, ref = _returned(ops, grad_out)
    priors = _priors(ops)
    got_ops, flat, views = _with_views(ops, flags, priors)
    b1 = got_ops[2]
    del b1.main_grad, b1.grad_added_to_main_grad  # b1 takes no part
    weight_views = [v for v, name in zip(views, NAMES) if name != "b1"]
    fresh_ownership()
    mlp_proj_fp6(
        *got_ops, config=AITER_CFG, wgrad_overwrite=flags, bgrad_into_main_grad=False, **MEGATRON
    ).backward(grad_out)
    assert torch.equal(b1.grad, ref[2].grad) and not hasattr(b1, "grad_added_to_main_grad")
    weights = (1, 4, 5)
    stored = []
    for view, index, flag, name in zip(
        weight_views, weights, (flags[0], flags[2], flags[3]), ("w1", "w_o", "w_2")
    ):
        prior = priors[NAMES.index(name)]
        assert torch.equal(view, ref[index].grad if flag else prior.clone().add_(ref[index].grad)), name
        if flag:
            stored.append(slice_of(view))
    assert records() == set(stored)


def test_refusals(host):
    ops, grad_out = _host_inputs(5)
    priors = _priors(ops)

    def call(flags=None, ops_=None, **kw):
        got, _, _ = _with_views(ops, (False,) * 4, priors) if ops_ is None else ops_
        return mlp_proj_fp6(*got, config=AITER_CFG, wgrad_overwrite=flags, **kw)

    with pytest.raises(ValueError, match="needs fuse_bgrad_accum_pattern='megatron'"):
        call((True,) * 4)
    for bad in ((True,) * 3, (True,) * 5, (1, 0, 1, 0), "TTTT", True):
        with pytest.raises(ValueError, match=r"\(w1, b1, w_o, w_2\) tuple of four bools"):
            call(bad, **MEGATRON)
    with pytest.raises(ValueError, match="must be None or 'megatron'"):
        call(None, fuse_bgrad_accum_pattern="other")
    with pytest.raises(ValueError, match="bgrad_into_main_grad=False.*needs fuse_bgrad_accum_pattern"):
        call(None, bgrad_into_main_grad=False)
    with pytest.raises(ValueError, match="must be a bool"):
        call(None, bgrad_into_main_grad=1, **MEGATRON)
    with pytest.raises(
        ValueError, match=r"wgrad_overwrite\[1\] \(b1\) is True but bgrad_into_main_grad=False"
    ):
        call((False, True, False, False), bgrad_into_main_grad=False, **MEGATRON)

    # a store needs a bf16 contiguous buffer; an add takes any
    for bad_grad, why in (
        (torch.zeros(HF, HK, dtype=torch.float32), "float32 contiguous"),
        (torch.zeros(HF, 2 * HK, dtype=BF16)[:, :HK], "non-contiguous"),
    ):
        got = _with_views(ops, (False,) * 4, priors)
        got[0][1].main_grad = bad_grad
        with pytest.raises(ValueError, match=f"wgrad_overwrite\\[0\\] is True but w1.main_grad is a .*{why}"):
            call((True, False, False, False), got, **MEGATRON)
        call((False, False, False, False), got, **MEGATRON)  # accumulating into it is fine

    # the claim's own checks, and a refused parameter leaves none of the ones before it claimed
    got = _with_views(ops, (False,) * 4, priors)
    del got[0][5].main_grad
    with pytest.raises(AssertionError, match="main_grad must be set up"):
        call((False,) * 4, got, **MEGATRON)
    assert not got[0][1].grad_added_to_main_grad and not got[0][2].grad_added_to_main_grad
    got = _with_views(ops, (False,) * 4, priors)
    got[0][4].main_grad = torch.zeros(HH + 256, HKO, dtype=BF16)
    with pytest.raises(AssertionError, match="same shape"):
        call((False,) * 4, got, **MEGATRON)
    assert not got[0][1].grad_added_to_main_grad
    got = _with_views(ops, (False,) * 4, priors)
    got[0][1].main_grad = torch.zeros(HF, HK, dtype=BF16, device="meta")
    with pytest.raises(ValueError, match="w1.main_grad must be on w1's device"):
        call((False,) * 4, got, **MEGATRON)


def test_a_call_refused_after_the_claim_leaves_the_parameters_unmarked(host, monkeypatch):
    """A caller that catches the error and falls back to another path must not lose the gradients: the framework's hook
    skips a parameter marked ``grad_added_to_main_grad``. The buffer check of ``wgrad_overwrite``, the layouts a merged
    pack needs and an error of the forward all come after the claim or share its call, and none leaves a mark this call
    made; a parameter the caller had marked stays marked."""
    ops, _ = _host_inputs(8)
    priors = _priors(ops)

    def params(got):
        return got[1], got[2], got[4], got[5]

    got, _, _ = _with_views(ops, (False,) * 4, priors)
    got[1].main_grad = got[1].main_grad.float()  # a store into it is refused
    with pytest.raises(ValueError, match=r"wgrad_overwrite\[0\] is True but w1.main_grad is a torch.float32"):
        mlp_proj_fp6(*got, config=AITER_CFG, wgrad_overwrite=(True, False, False, False), **MEGATRON)
    assert not any(p.grad_added_to_main_grad for p in params(got))

    got, _, _ = _with_views(ops, (False,) * 4, priors)
    got[5].main_grad = got[5].main_grad.float()
    got[2].grad_added_to_main_grad = True  # marked by the caller before the call: not ours to release
    with pytest.raises(ValueError, match=r"wgrad_overwrite\[3\] is True"):
        mlp_proj_fp6(*got, config=AITER_CFG, wgrad_overwrite=(False, False, False, True), **MEGATRON)
    assert [p.grad_added_to_main_grad for p in params(got)] == [False, True, False, False]

    got, _, _ = _with_views(ops, (False,) * 4, priors)

    def refuse(*args, **kwargs):
        raise RuntimeError("the forward refuses")

    monkeypatch.setattr(proj_tests.OPS_PROJ.FP6MLPProjMXFunction, "apply", refuse)
    with pytest.raises(RuntimeError, match="the forward refuses"):
        mlp_proj_fp6(*got, config=AITER_CFG, **MEGATRON)
    assert not any(p.grad_added_to_main_grad for p in params(got))


def test_a_parameter_without_a_gradient_needs_no_main_grad(host):
    """A frozen weight (and, without grad mode, every parameter) needs no ``main_grad``; a store for it is refused."""
    ops, grad_out = _host_inputs(6)
    priors = _priors(ops)
    got, flat, views = _with_views(ops, (False,) * 4, priors)
    got[4].requires_grad_(False)  # w_o is frozen: it has no gradient
    del got[4].main_grad, got[4].grad_added_to_main_grad
    with pytest.raises(ValueError, match=r"wgrad_overwrite\[2\] is True but w_o has no gradient to store"):
        mlp_proj_fp6(*got, config=AITER_CFG, wgrad_overwrite=(False, False, True, False), **MEGATRON)
    out = mlp_proj_fp6(*got, config=AITER_CFG, wgrad_overwrite=(False, False, False, False), **MEGATRON)
    out.backward(grad_out)
    assert got[4].grad is None and got[1].grad_added_to_main_grad and got[5].grad_added_to_main_grad
    assert got[0].grad is not None and got[3].grad is not None

    fresh, _, _ = _with_views(ops, (False,) * 4, priors)
    for p in fresh[1:3] + fresh[4:6]:
        del p.main_grad, p.grad_added_to_main_grad
    with torch.no_grad():
        mlp_proj_fp6(*fresh, config=AITER_CFG, wgrad_overwrite=(True,) * 4, **MEGATRON)


def test_an_already_claimed_parameter_is_not_written(host):
    """The caller may make the claim (a compiled caller marks the parameters before the call): a marked parameter is
    only checked, an unmarked one gets the mark."""

    class Logged(torch.nn.Parameter):
        stores = []

        def __setattr__(self, name, value):
            Logged.stores.append(name)
            super().__setattr__(name, value)

    ops, grad_out = _host_inputs(7)
    for claimed in (True, False):
        got, _, _ = _with_views(ops, (False,) * 4, _priors(ops), claimed=claimed)
        w_2 = got[5]
        logged = Logged(w_2.detach().clone())
        logged.main_grad, logged.grad_added_to_main_grad = w_2.main_grad, claimed
        got = (*got[:5], logged, got[6])
        Logged.stores.clear()
        mlp_proj_fp6(*got, config=AITER_CFG, wgrad_overwrite=(False,) * 4, **MEGATRON).backward(grad_out)
        assert Logged.stores == ([] if claimed else ["grad_added_to_main_grad"]), claimed
        assert logged.grad_added_to_main_grad


def test_a_store_needs_an_aligned_buffer_off_aiters_layout_and_the_address_is_not_read_while_compiling(
    host, monkeypatch
):
    """The switch's rule as an error for a caller that asked for the store, for the weight whose wgrad GEMM is planned off
    AITER's layout: a ``main_grad`` at an odd offset cannot be stored into (checked in eager); while compiling
    ``data_ptr()`` is not readable, so the GEMM is left to raise at runtime. ``b1``'s store reads no address."""
    plans = {
        (HF, HK): _plan("aiter", "aiter", "aiter"),  # fc1
        (HH, HF): _plan("aiter", "aiter", "aiter"),  # fc2
        (HH, HKO): _plan("aiter", "aiter", "tilescale"),  # the attention half
    }
    monkeypatch.setattr(proj_tests.OPS_PROJ, "mxfp6_linear_plan", lambda m, n, k, **kw: plans[(n, k)])
    ops, _ = _host_inputs(8)
    got, flat, views = _with_views(ops, (False,) * 4, _priors(ops))
    base = torch.zeros(HH * HKO + 8, dtype=BF16)
    got[4].main_grad = base[1 : 1 + HH * HKO].view(HH, HKO)  # 2 bytes off
    assert got[4].main_grad.data_ptr() % 16 != 0

    def call(flags):
        return mlp_proj_fp6(*got, config=AITER_CFG, wgrad_overwrite=flags, **MEGATRON)

    call((False,) * 4)  # accumulating is fine
    with pytest.raises(
        ValueError,
        match=r"wgrad_overwrite\[2\] is True but w_o.main_grad is not 16-byte aligned.*'tilescale'",
    ):
        call((True, True, True, True))
    call((True, True, False, True))  # the other three are aligned
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    call((True, True, True, True))  # the address is not looked at


# the plans of test_mlp_proj_fp6 give fc2 and the attention half the same wgrad layout; these three differ in every
# linear's wgrad layout, so a weight sent to the layout (or the pack) of another one fails
PLANS = [
    *PLANS,
    pytest.param(
        (
            _plan("aiter", "fp4", "tilescale"),
            _plan("aiter", "aiter", "fp4"),
            _plan("aiter", "tilescale", "aiter"),
        ),
        2,
        id="wgrad_layouts_all_differ",
    ),
    pytest.param(
        (
            _plan("aiter", "aiter", "aiter"),
            _plan("tilescale", "tilescale", "fp4"),
            _plan("tilescale", "tilescale", "tilescale"),
        ),
        2,
        id="same_dgrad_other_wgrad",
    ),
]


# ── every pack reaches the wgrad GEMM of its plan ───────────────────────────────────────────────────────────


def _bwd_log(monkeypatch, plans, flags, with_b1):
    """The backward's calls on zero blobs sized by each layout (the GEMM stubs check every operand against the layout
    its GEMM reads) for plans ``plans``, with the gradients going to ``main_grad`` as ``flags`` (bool per parameter)."""
    stubs = _install_host(monkeypatch, real=False)
    p1, p2, pp = plans
    by_shape = {(HF, HK): p1, (HH, HF): p2, (HH, HKO): pp}
    monkeypatch.setattr(proj_tests.OPS_PROJ, "mxfp6_linear_plan", lambda m, n, k, **kw: by_shape[(n, k)])
    config = Float6QuantConfig(operand_layout="aiter", default_backend=BackendType.FLYDSL_HYBRID)
    ops, grad_out = _host_inputs(9, b1=with_b1)
    got, flat, views = _with_views(ops, flags, _priors(ops))
    out = mlp_proj_fp6(*got, config=config, wgrad_overwrite=flags, **MEGATRON)
    n_fwd = len(stubs.log)
    out.backward(grad_out)
    return stubs.log[n_fwd:], got, views


@pytest.mark.parametrize("stores", [True, False], ids=["store", "add"])
@pytest.mark.parametrize("plans, n_g_packs", PLANS)
@pytest.mark.parametrize("with_b1", [True, False])
def test_each_pack_reaches_the_wgrad_gemm_of_its_plan(monkeypatch, plans, n_g_packs, with_b1, stores):
    """Per plan the backward packs the output gradient once or twice, runs the three dgrad GEMMs, then one wgrad GEMM
    per weight into its buffer, in the layout of its plan and on the packs of its own GEMM (the GEMM stubs check each
    operand's size against the layout it is read in): a store as ``gemm_fp6_out_impl`` (beta = 0, recorded), an add
    as the bf16 GEMM and ``add_``."""
    flags = (stores, stores and with_b1, stores, stores)  # without b1 there is no bias gradient to store
    log, got, views = _bwd_log(monkeypatch, plans, flags, with_b1)
    p1, p2, pp = plans
    db = BackendType.FLYDSL_HYBRID.value
    g_packs = [("dual", (HM, HH), p2.packs["g_n"], p2.packs["g_m"])]
    if not _shared_g(p2, pp):
        g_packs.append(("dual", (HM, HH), pp.packs["g_n"], pp.packs["g_m"]))
    assert len(g_packs) == n_g_packs

    def wgrad(shape, plan):
        return ("out_gemm", shape, plan.wgrad, True) if stores else ("gemm", shape, plan.wgrad, db)

    assert log == [
        *g_packs,
        ("gemm", (HM, HF, HH), p2.dgrad, db),
        ("gemm", (HM, HKO, HH), pp.dgrad, db),
        (
            "fused",
            int(MXFP6Prologue.BIAS_GELU_BACKWARD),
            with_b1,
            p1.packs["g_n"],
            p1.packs["g_m"],
            True,
            with_b1,
        ),
        ("gemm", (HM, HK, HF), p1.dgrad, db),
        wgrad((HH, HF, HM), p2),
        wgrad((HH, HKO, HM), pp),
        wgrad((HF, HK, HM), p1),
    ]
    assert got[0].grad.shape == (HM, HK) and got[3].grad.shape == (HM, HKO)


def test_the_shared_pack_decision_traces_without_a_graph_break():
    """The backward is traced by ``torch.compile``: the decision is plain string logic on the plans' layouts and must not
    break the graph (checked on every plan of the tests, against the plans' own roles)."""
    for plans, _ in (p.values for p in PLANS):
        l2, lp = (join_mlp_fp6_layouts(p) for p in plans[1:])
        fn = torch.compile(
            lambda t, l2=l2, lp=lp: t + (1 if mlp_proj_fp6_shares_grad_pack(l2, lp) else 2),
            backend="eager",
            fullgraph=True,
        )
        torch._dynamo.reset()
        assert fn(torch.zeros(())).item() == (1 if _shared_g(plans[1], plans[2]) else 2)


# ── the backward op's fake ──────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "flags", list(itertools.product([False, True], repeat=3)), ids=lambda f: "".join("TF"[not x] for x in f)
)
@pytest.mark.parametrize("plans, n_g_packs", PLANS)
def test_fake_of_the_backward_op_covers_the_weights_sent_to_main_grad(monkeypatch, plans, n_g_packs, flags):
    """The fake (what inductor allocates from) returns the shapes and dtypes of the body for every combination of
    weights sent to a buffer, and the packs come back only for those: w_o's in fc2's slot when fc2 and the attention
    half share one pack of the gradient (a custom op may not return one tensor twice), in its own otherwise."""
    _install_host(monkeypatch, real=False)
    l1, l2, lp = (join_mlp_fp6_layouts(p) for p in plans)
    x, w1, b1, o, wo, w2, _ = _operands(HM, HK, HF, HH, HKO, b_out=False, requires_grad=False)
    x_row, x_row_s, x_col, x_col_s = mlp_proj_fp6_pack_x(x, l1, True)
    fwd = torch.ops.primus_turbo.mlp_proj_fp6_fwd_impl(
        x_row, x_row_s, w1, b1, w2, o, wo, l1, l2, lp, True, None
    )
    args = (
        torch.randn(HM, HH).to(BF16),
        fwd[2],
        x_col,
        x_col_s,
        *fwd[3:],
        b1,
        l1,
        l2,
        lp,
        HK,
        HKO,
        True,
        None,
        False,
        *flags,
    )
    real = torch.ops.primus_turbo.mlp_proj_fp6_bwd_impl(*args)
    with FakeTensorMode() as mode:
        fake = torch.ops.primus_turbo.mlp_proj_fp6_bwd_impl(
            *(None if a is None else mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args)
        )
    assert [(t.shape, t.dtype) for t in fake] == [(t.shape, t.dtype) for t in real]
    w1_to, wo_to, w2_to = flags
    shared = mlp_proj_fp6_shares_grad_pack(l2, lp)
    assert shared == _shared_g(plans[1], plans[2])
    for slot, empty in ((1, w1_to), (4, wo_to), (5, w2_to)):
        assert (real[slot].numel() == 0) == empty, slot  # a gradient sent to a buffer is not returned
    sends = (w1_to, wo_to and not shared, w2_to or (wo_to and shared))  # g1_*, gp_*, g2_* slots
    for index, on in enumerate(sends):
        assert (real[6 + 2 * index].numel() > 0) == on and (real[7 + 2 * index].numel() > 0) == on, index


# ── gfx950 ──────────────────────────────────────────────────────────────────────────────────────────────────

GM, GK, GF, GH, GKO = 512, 1024, 2048, 1024, 1024


def _gpu_inputs(seed):
    """The operands of one block on the GPU and the output gradient."""
    torch.manual_seed(seed)

    def make(*shape, scale=1.0):
        return (torch.randn(shape, device="cuda") * scale).to(BF16)

    return dict(
        x=make(GM, GK),
        w1=make(GF, GK, scale=GK**-0.5),
        b1=make(GF, scale=0.5),
        o=make(GM, GKO),
        w_o=make(GH, GKO, scale=GKO**-0.5),
        w_2=make(GH, GF, scale=GF**-0.5),
        grad=make(GM, GH),
    )


def _gpu_returned(t, config):
    """The default path: the gradient of every operand, returned through autograd."""
    leaves = {n: t[n].clone().requires_grad_(True) for n in ("x", "w1", "b1", "o", "w_o", "w_2")}
    out = mlp_proj_fp6(*(leaves[n] for n in ("x", "w1", "b1", "o", "w_o", "w_2")), None, config)
    out.backward(t["grad"])
    torch.cuda.synchronize()
    return {n: leaf.grad for n, leaf in leaves.items()}


def _block(config):
    def fn(x, w1, b1, o, w_o, w_2, flags):
        return mlp_proj_fp6(x, w1, b1, o, w_o, w_2, None, config, wgrad_overwrite=flags, **MEGATRON)

    return fn


def _gpu_step(fn, t, flags, priors, *, pad):
    """One backward pass of ``fn`` with the four parameters' ``main_grad``s views of one flat buffer behind ``pad``
    elements (claimed by the caller, as a compiled caller does); a view whose mode is an add starts as its prior, the
    others NaN. Returns ``(x.grad, o.grad, flat, views, records of the step)``."""
    flat, views = flat_views([t[n].shape for n in NAMES], pad=pad)
    x, o = t["x"].clone().requires_grad_(True), t["o"].clone().requires_grad_(True)
    params = {n: torch.nn.Parameter(t[n].clone()) for n in NAMES}
    for n, view, prior, flag in zip(NAMES, views, priors, flags):
        if not flag:
            view.copy_(prior)
        params[n].main_grad, params[n].grad_added_to_main_grad = view, True
    fresh_ownership()
    out = fn(x, params["w1"], params["b1"], o, params["w_o"], params["w_2"], flags)
    out.backward(t["grad"])
    torch.cuda.synchronize()
    return x.grad, o.grad, flat, views, records()


def _gpu_priors(t):
    return [(torch.randn(t[n].shape, device="cuda") * 0.1).to(BF16) for n in NAMES]


@requires_gfx950
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("flags", MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize("config_name", GPU_CONFIGS)
def test_gpu_main_grad_is_bit_identical_to_the_returned_path(config_name, flags, compiled, monkeypatch):
    """The four parameters' ``main_grad``s are views of one NaN-poisoned flat buffer behind a pad, with per-parameter
    modes (the switch set the opposite way round, and never consulted): the views hold the returned gradient (stored)
    or their prior plus it (added), ``x`` and ``o`` get the returned path's gradients, the pad is untouched, the stores
    are recorded at the views' own addresses, and the compiled region (``fullgraph=True``) has no graph break."""
    monkeypatch.setenv(SWITCH, "0" if all(flags) else "1")
    envs.reset_cache(SWITCH)
    config = GPU_CONFIGS[config_name]
    t = _gpu_inputs(31)
    ref = _gpu_returned(t, config)
    priors = _gpu_priors(t)
    fn = _block(config)
    dx, do, flat, views, written = _gpu_step(
        compiled_fullgraph(fn) if compiled else fn, t, flags, priors, pad=1 << 16
    )
    if compiled:
        assert graph_breaks() == {}
    assert torch.equal(dx, ref["x"]) and torch.equal(do, ref["o"])
    for name, view, prior, stored in zip(NAMES, views, priors, flags):
        assert torch.equal(view, ref[name] if stored else prior.clone().add_(ref[name])), name
    assert outside_views_untouched(flat, views)
    assert written == {slice_of(v) for v, stored in zip(views, flags) if stored}
    envs.reset_cache(SWITCH)


@requires_gfx950
@pytest.mark.parametrize("flags", [(True,) * 4, (False,) * 4], ids=["store", "add"])
def test_gpu_compiled_does_not_clone_the_buffer_behind_the_main_grads(flags):
    """The views sit behind 2^30 elements of one flat buffer: a clone of the storage up to the end of a view would take
    more than an eighth of that, and the second backward's allocator peak must stay below it."""
    config = GPU_CONFIGS["recipe"]
    t = _gpu_inputs(32)
    pad = 1 << 30
    flat, views = flat_views([t[n].shape for n in NAMES], pad=pad)
    x, o = t["x"].clone().requires_grad_(True), t["o"].clone().requires_grad_(True)
    params = [torch.nn.Parameter(t[n].clone()) for n in NAMES]
    for p, view, stored in zip(params, views, flags):
        if not stored:
            view.zero_()
        p.main_grad, p.grad_added_to_main_grad = view, True
    fn = compiled_fullgraph(_block(config))
    run = lambda: fn(x, params[0], params[1], o, params[2], params[3], flags)  # noqa: E731
    run().backward(t["grad"])  # compiles
    out = run()
    growth = peak_growth(lambda: out.backward(t["grad"]))
    assert graph_breaks() == {}
    assert growth < pad * 2 // 8, f"peak growth {growth} bytes"
    assert outside_views_untouched(flat, views)


@requires_gfx950
def test_gpu_none_is_unchanged_by_the_new_arguments(monkeypatch):
    """Without ``wgrad_overwrite`` the switch decides as before: on, every gradient is stored and recorded; off, added."""
    config = GPU_CONFIGS["aiter"]
    t = _gpu_inputs(33)
    ref = _gpu_returned(t, config)
    for on in (True, False):
        monkeypatch.setenv(SWITCH, "1" if on else "0")
        envs.reset_cache(SWITCH)
        priors = _gpu_priors(t)
        fn = lambda x, w1, b1, o, w_o, w_2, flags: mlp_proj_fp6(  # noqa: E731
            x, w1, b1, o, w_o, w_2, None, config, **MEGATRON
        )
        _, _, flat, views, written = _gpu_step(fn, t, (on,) * 4, priors, pad=1 << 12)
        for name, view, prior in zip(NAMES, views, priors):
            assert torch.equal(view, ref[name] if on else prior.clone().add_(ref[name])), (name, on)
        assert written == ({slice_of(v) for v in views} if on else set()), on
    envs.reset_cache(SWITCH)


@requires_gfx950
@pytest.mark.parametrize("config_name", GPU_CONFIGS)
@pytest.mark.parametrize(
    "flags", list(itertools.product([False, True], repeat=3)), ids=lambda f: "".join("TF"[not x] for x in f)
)
def test_gpu_backward_op_fake_matches_real(config_name, flags):
    config = GPU_CONFIGS[config_name]
    t = _gpu_inputs(34)
    dev = torch.device("cuda")
    plans = (
        mxfp6_linear_plan(GM, GF, GK, trans_b=True, config=config, device=dev),
        mxfp6_linear_plan(GM, GH, GF, trans_b=True, config=config, device=dev),
        mxfp6_linear_plan(GM, GH, GKO, trans_b=True, config=config, device=dev),
    )
    l1, l2, lp = (join_mlp_fp6_layouts(p) for p in plans)
    x_row, x_row_s, x_col, x_col_s = mlp_proj_fp6_pack_x(t["x"], l1, True)
    fwd = torch.ops.primus_turbo.mlp_proj_fp6_fwd_impl(
        x_row, x_row_s, t["w1"], t["b1"], t["w_2"], t["o"], t["w_o"], l1, l2, lp, True, None
    )
    args = (
        t["grad"],
        fwd[2],
        x_col,
        x_col_s,
        *fwd[3:],
        t["b1"],
        l1,
        l2,
        lp,
        GK,
        GKO,
        True,
        None,
        False,
        *flags,
    )
    real = torch.ops.primus_turbo.mlp_proj_fp6_bwd_impl(*args)
    with FakeTensorMode() as mode:
        fake = torch.ops.primus_turbo.mlp_proj_fp6_bwd_impl(
            *(mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args)
        )
    assert [(t_.shape, t_.dtype) for t_ in fake] == [(t_.shape, t_.dtype) for t_ in real]


@requires_gfx950
@pytest.mark.parametrize(
    "flags", [(True,) * 4, (False,) * 4, (True, False, False, True)], ids=["store", "add", "mixed"]
)
def test_gpu_prequantized_weights_take_the_new_arguments(flags):
    """``MXFP6PrequantizedWeight`` parameters (the all-gathered packs of the three weights, no bf16 copy): their
    gradients land in the views bit for bit as the returned path gives them for the bf16 weights."""
    from tests.pytorch.ops.test_mxfp6_prequant import _bf16_weight, _config, _gather

    config = _config()
    k, f, ko, h, m = 3072, 12288, 3072, 3072, 1024
    w1, w_o, w_2 = _bf16_weight(f, k, seed=1), _bf16_weight(h, ko, seed=2), _bf16_weight(h, f, seed=3)
    b1 = _bf16_weight(1, f, seed=4).view(-1)
    t = dict(x=_bf16_weight(m, k, seed=5), o=_bf16_weight(m, ko, seed=6), w1=w1, b1=b1, w_o=w_o, w_2=w_2)
    t["grad"] = _bf16_weight(m, h, seed=7)
    ref = _gpu_returned(t, config)
    priors = _gpu_priors(t)
    weights = {
        "w1": _gather(w1, 8)[0],
        "b1": b1.clone(),
        "w_o": _gather(w_o, 8)[0],
        "w_2": _gather(w_2, 8)[0],
    }
    fn = lambda x, p1, bb, o, po, p2, fl: mlp_proj_fp6(  # noqa: E731
        x, p1, bb, o, po, p2, None, config, wgrad_overwrite=fl, **MEGATRON
    )
    # the gathered weight's gradient has the full weight's shape; its main_grad is a view of the shape of the weight
    flat, views = flat_views([t[n].shape for n in NAMES], pad=1 << 16)
    x, o = t["x"].clone().requires_grad_(True), t["o"].clone().requires_grad_(True)
    params = {n: torch.nn.Parameter(weights[n]) for n in NAMES}
    for n, view, prior, stored in zip(NAMES, views, priors, flags):
        if not stored:
            view.copy_(prior)
        params[n].main_grad, params[n].grad_added_to_main_grad = view, True
    fresh_ownership()
    fn(x, params["w1"], params["b1"], o, params["w_o"], params["w_2"], flags).backward(t["grad"])
    torch.cuda.synchronize()
    for n, view, prior, stored in zip(NAMES, views, priors, flags):
        assert torch.equal(view, ref[n] if stored else prior.clone().add_(ref[n])), n
    assert torch.equal(x.grad, ref["x"]) and torch.equal(o.grad, ref["o"])
    assert outside_views_untouched(flat, views)
    assert records() == {slice_of(v) for v, stored in zip(views, flags) if stored}
