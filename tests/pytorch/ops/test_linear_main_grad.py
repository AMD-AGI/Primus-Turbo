###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``linear_main_grad`` and ``linear_wgrad_into_``: a plain linear whose weight gradient goes into ``main_grad``.

The op has no kernel of its own (``torch.mm`` of the operands autograd's ``nn.Linear`` backward uses), so the host
tests run the real op on CPU tensors: the result against ``F.linear``'s own autograd bit for bit (a store, an add,
mixed modes, the default path), the views of one flat buffer behind a pad (untouched pad, claim, ownership records at
the views' addresses, a NaN-poisoned buffer), the switch for ``wgrad_overwrite=None``, the refusals of the op, of its
fake and of the claim, and ``torch.compile(fullgraph=True)`` with the ``aot_eager`` backend (no graph break; the
mutated views). gfx950 tests do the same with hipBLASLt at the adaLN modulation linears' Flux shapes (M = 32) under
Inductor, plus the allocator check that no clone of the gradient buffer appears.
"""

import importlib

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.kernels.gemm.linear_wgrad_impl import linear_wgrad_into_
from primus_turbo.pytorch.ops import linear_main_grad
from tests.pytorch.ops.main_grad_helpers import (
    BF16,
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

SWITCH = "PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT"
MEGATRON = dict(fuse_bgrad_accum_pattern="megatron")
OP = torch.ops.primus_turbo.linear_wgrad_into_

# three linears (N, K) with M = 32 rows, as the adaLN modulation linears have (at host sizes)
M = 32
LAYERS = [(1536, 256), (768, 256), (256, 128)]
MODES = {
    "store": (True,) * 3,
    "add": (False,) * 3,
    "mixed": (True, False, True),
    "mixed2": (False, True, False),
}


@pytest.fixture
def host(monkeypatch):
    """The switch unset and an empty ownership log."""
    monkeypatch.delenv(SWITCH, raising=False)
    envs.reset_cache(SWITCH)
    fresh_ownership()
    yield
    monkeypatch.delenv(SWITCH, raising=False)
    envs.reset_cache(SWITCH)
    fresh_ownership()


def _switch(monkeypatch, on: bool):
    monkeypatch.setenv(SWITCH, "1" if on else "0")
    envs.reset_cache(SWITCH)


def _inputs(seed, layers=LAYERS, m=M, device="cpu", bias=True):
    """Per layer ``(x [m, k], w [n, k], b [n] or None, grad [m, n])``."""
    gen = torch.Generator(device=device).manual_seed(seed)

    def make(*shape, scale=1.0):
        return (torch.randn(shape, generator=gen, device=device) * scale).to(BF16)

    return [
        (make(m, k), make(n, k, scale=k**-0.5), make(n, scale=0.5) if bias else None, make(m, n))
        for n, k in layers
    ]


def _returned(layer, linear=F.linear):
    """The default path through autograd (``F.linear``, or ``linear_main_grad`` without the pattern): ``(out, dx, dw, db)``."""
    x, w, b, g = layer
    x_, w_ = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    b_ = None if b is None else b.clone().requires_grad_(True)
    out = linear(x_, w_, b_)
    out.backward(g)
    return out, x_.grad, w_.grad, None if b_ is None else b_.grad


def _step(fn, layers, modes, priors, *, pad, parameters=True, fill=float("nan"), device="cpu"):
    """Backward of ``fn(x, weight, bias, mode)`` per layer with the weights' ``main_grad``s views of one flat buffer behind
    ``pad`` elements (claimed by the caller, as a compiled caller does): a view whose mode is an add starts as its prior,
    the others as ``fill``. Returns ``(x grads, bias grads, params, flat, views, records)``."""
    flat, views = flat_views([w.shape for _, w, _, _ in layers], pad=pad, device=device, fill=fill)
    xs = [x.clone().requires_grad_(True) for x, _, _, _ in layers]
    ws = [
        torch.nn.Parameter(w.clone()) if parameters else w.clone().requires_grad_(True)
        for _, w, _, _ in layers
    ]
    bs = [None if b is None else b.clone().requires_grad_(True) for _, _, b, _ in layers]
    for w, view, prior, mode in zip(ws, views, priors, modes):
        if mode is False:
            view.copy_(prior)
        w.main_grad, w.grad_added_to_main_grad = view, True
    fresh_ownership()
    outs = [fn(x, w, b, mode) for x, w, b, mode in zip(xs, ws, bs, modes)]
    torch.autograd.backward(outs, [g for _, _, _, g in layers])
    if device == "cuda":
        torch.cuda.synchronize()
    return [x.grad for x in xs], [None if b is None else b.grad for b in bs], ws, flat, views, records()


def _priors(layers, seed=5, device="cpu"):
    gen = torch.Generator(device=device).manual_seed(seed)
    return [(torch.randn(w.shape, generator=gen, device=device) * 0.1).to(BF16) for _, w, _, _ in layers]


def _fn():
    def fn(x, w, b, mode):
        return linear_main_grad(x, w, b, wgrad_overwrite=mode, **MEGATRON)

    return fn


# ── the op ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_op_writes_main_grad_and_nothing_else():
    """Read off the schema: one mutated argument, so a compiler reinplaces each call without cloning a storage."""
    written = [
        a.name for a in OP.default._schema.arguments if a.alias_info is not None and a.alias_info.is_write
    ]
    assert written == ["main_grad"]


@pytest.mark.parametrize("overwrite", [True, False, None], ids=["store", "add", "decide"])
def test_op_on_views_of_one_flat_buffer(host, overwrite):
    """Three ops on three views of one buffer (behind a pad): each view holds its gradient (stored) or its prior plus it
    (added) bit for bit as ``F.linear``'s backward returns it, nothing outside the views changes, and a store is
    recorded at the view's own address (an add records nothing). ``overwrite=None`` stores into a contiguous view."""
    layers = _inputs(1)
    flat, views = flat_views([w.shape for _, w, _, _ in layers], pad=4096, device="cpu")
    priors = _priors(layers)
    stores = overwrite is not False
    for (x, w, b, g), view, prior in zip(layers, views, priors):
        _, _, ref_dw, _ = _returned((x, w, b, g))
        if not stores:
            view.copy_(prior)
        linear_wgrad_into_(g, x, view, overwrite)
        assert torch.equal(view, ref_dw if stores else prior.clone().add_(ref_dw))
    assert outside_views_untouched(flat, views)
    assert records() == ({slice_of(v) for v in views} if stores else set())


def test_none_adds_into_a_buffer_it_cannot_store_into(host):
    """``overwrite=None`` falls back to the add for a buffer of another dtype or a non-contiguous one: nothing is recorded."""
    ((x, w, b, g),) = _inputs(2, LAYERS[:1])
    _, _, ref_dw, _ = _returned((x, w, b, g))
    fp32 = torch.randn(w.shape).to(torch.float32)
    prior = fp32.clone()
    linear_wgrad_into_(g, x, fp32, None)
    assert torch.equal(fp32, prior.add_(ref_dw))
    wide = torch.zeros(w.shape[0], 2 * w.shape[1], dtype=BF16)
    view = wide[:, : w.shape[1]]
    linear_wgrad_into_(g, x, view, None)
    assert torch.equal(view, torch.zeros_like(view).add_(ref_dw))
    assert records() == set()


def test_the_op_refuses_bad_operands_and_so_does_its_fake(host):
    ((x, w, b, g),) = _inputs(3, LAYERS[:1])
    n, k = w.shape
    good = torch.zeros(n, k, dtype=BF16)
    cases = [
        (
            (g, x, torch.zeros(n, k + 128, dtype=BF16), False),
            ValueError,
            r"main_grad must be a \[1536, 256\] buffer",
        ),
        ((g[:, : n // 2], x, good, False), ValueError, "main_grad must be a"),
        ((g[:-1], x, good, False), ValueError, "one M"),
        ((g.reshape(-1), x, good, False), ValueError, "expected 2D"),
        ((g.float(), x, good, False), TypeError, "share one floating-point dtype"),
        ((g.int(), x.int(), good, False), TypeError, "floating-point dtype"),
        (
            (g, x, torch.zeros(n, k, dtype=torch.int32), False),
            TypeError,
            "main_grad must be a floating-point",
        ),
        ((g, x, torch.zeros(n, k, device="meta", dtype=BF16), False), ValueError, "share one device"),
        (
            (g, x, torch.zeros(n, k, dtype=torch.float32), True),
            ValueError,
            "a store.*needs a contiguous torch.bfloat16",
        ),
        ((g, x, torch.zeros(n, 2 * k, dtype=BF16)[:, :k], True), ValueError, "a store.*non-contiguous"),
    ]
    for args, error, match in cases:
        with pytest.raises(error, match=match):
            OP(*args)
        if args[2].device.type == "cpu":  # the fake: metadata only, the same refusals
            with FakeTensorMode() as mode:
                fake_args = [mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args]
                with pytest.raises(error, match=match):
                    OP(*fake_args)
    with FakeTensorMode() as mode:
        assert OP(*(mode.from_tensor(t) for t in (g, x, good))) is None


# ── the default path is F.linear ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("shape", [(M, 256), (4, 8, 256)], ids=["2d", "3d"])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "nobias"])
def test_without_the_pattern_it_is_F_linear_bit_for_bit(host, shape, bias):
    """Forward, ``dx``, ``dW`` and the bias gradient are those of autograd's ``nn.Linear``, for 2-D and 3-D inputs."""
    gen = torch.Generator().manual_seed(7)
    n, k = 768, shape[-1]
    x = torch.randn(shape, generator=gen).to(BF16)
    w = (torch.randn(n, k, generator=gen) * k**-0.5).to(BF16)
    b = torch.randn(n, generator=gen).to(BF16) if bias else None
    g = torch.randn(*shape[:-1], n, generator=gen).to(BF16)
    ref = _returned((x, w, b, g.reshape(-1, n) if len(shape) == 2 else g))
    got = _returned((x, w, b, g), linear_main_grad)
    for name, r, o in zip(("out", "dx", "dW", "db"), ref, got):
        if r is not None:
            assert torch.equal(o, r), name


def test_main_grad_without_the_pattern_is_left_alone(host, monkeypatch):
    _switch(monkeypatch, True)
    layer = _inputs(4, LAYERS[:1])[0]
    x, w, b, g = layer
    w_ = torch.nn.Parameter(w.clone())
    w_.main_grad, w_.grad_added_to_main_grad = torch.full(w.shape, float("nan"), dtype=BF16), False
    linear_main_grad(x.clone().requires_grad_(True), w_, b).backward(g)
    assert torch.isfinite(w_.grad).all() and w_.main_grad.isnan().all() and not w_.grad_added_to_main_grad
    assert records() == set()


# ── the main_grad path ──────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("parameters", [True, False], ids=["parameter", "tensor"])
@pytest.mark.parametrize("modes", MODES.values(), ids=MODES.keys())
def test_the_gradients_land_in_views_of_a_flat_buffer_as_the_returned_path_gives_them(
    host, monkeypatch, modes, parameters
):
    """Per weight: stored, the view holds the returned gradient bit for bit, added, its prior plus it; ``x``'s and the bias's
    gradients are returned as ``F.linear`` gives them; the pad and the gaps are untouched, the stores are recorded at the
    views' own addresses (an add records nothing), and the switch -- set the other way -- is not consulted."""
    _switch(monkeypatch, not all(modes))
    layers = _inputs(11)
    priors = _priors(layers)
    dxs, dbs, ws, flat, views, written = _step(_fn(), layers, modes, priors, pad=4096, parameters=parameters)
    for index, (layer, dx, db, w, view, prior, mode) in enumerate(
        zip(layers, dxs, dbs, ws, views, priors, modes)
    ):
        _, ref_dx, ref_dw, ref_db = _returned(layer)
        assert torch.equal(dx, ref_dx) and torch.equal(db, ref_db), index
        assert torch.equal(view, ref_dw if mode else prior.clone().add_(ref_dw)), index
        assert w.grad_added_to_main_grad and w.grad.shape == w.shape  # the placeholder: never read
    assert outside_views_untouched(flat, views)
    assert written == {slice_of(v) for v, mode in zip(views, modes) if mode}


def test_an_fp32_main_grad_accumulates_as_a_hook_adds_the_returned_gradient(host):
    """Megatron's ``main_grad`` is fp32 by default: the bf16 product is added in fp32, as the returned path's hook does."""
    layer = _inputs(12, LAYERS[:1])[0]
    x, w, b, g = layer
    _, _, ref_dw, _ = _returned(layer)
    w_ = torch.nn.Parameter(w.clone())
    prior = torch.randn(w.shape)
    w_.main_grad, w_.grad_added_to_main_grad = prior.clone(), False
    linear_main_grad(x.clone().requires_grad_(True), w_, b, wgrad_overwrite=False, **MEGATRON).backward(g)
    assert w_.main_grad.dtype == torch.float32 and torch.equal(w_.main_grad, prior.add_(ref_dw))
    assert records() == set()


@pytest.mark.parametrize("on", [True, False], ids=["switch_on", "switch_off"])
def test_none_keeps_the_switch_and_the_buffer_in_charge(host, monkeypatch, on):
    """``wgrad_overwrite=None``: the switch on stores into a contiguous buffer of the weight's dtype (recorded), off adds;
    with it on, an fp32 buffer still takes the add."""
    _switch(monkeypatch, on)
    layer = _inputs(13, LAYERS[:1])[0]
    x, w, b, g = layer
    _, _, ref_dw, _ = _returned(layer)
    prior = (torch.randn(w.shape) * 0.1).to(BF16)
    w_ = torch.nn.Parameter(w.clone())
    w_.main_grad, w_.grad_added_to_main_grad = prior.clone(), False
    fresh_ownership()
    linear_main_grad(x.clone().requires_grad_(True), w_, b, **MEGATRON).backward(g)
    assert torch.equal(w_.main_grad, ref_dw if on else prior.clone().add_(ref_dw))
    assert records() == ({slice_of(w_.main_grad)} if on else set())
    if on:
        w2 = torch.nn.Parameter(w.clone())
        w2.main_grad, w2.grad_added_to_main_grad = prior.float(), False
        linear_main_grad(x.clone().requires_grad_(True), w2, b, **MEGATRON).backward(g)
        assert torch.equal(w2.main_grad, prior.float().add_(ref_dw)) and records() == set()


def test_two_weights_on_views_of_one_buffer_trip_no_version_check(host):
    """The backward adds into two views of one buffer one after the other: the weight is saved, not its view, so the first
    add does not invalidate what the second saved."""
    layers = _inputs(14)
    flat, views = flat_views([w.shape for _, w, _, _ in layers], pad=64, device="cpu", fill=0.0)
    xs = [x.clone().requires_grad_(True) for x, _, _, _ in layers]
    ws = [torch.nn.Parameter(w.clone()) for _, w, _, _ in layers]
    for w, view in zip(ws, views):
        w.main_grad, w.grad_added_to_main_grad = view, False
    outs = [linear_main_grad(x, w, None, wgrad_overwrite=False, **MEGATRON) for x, w in zip(xs, ws)]
    torch.autograd.backward(outs, [g for _, _, _, g in layers])
    assert all(v.abs().max() > 0 for v in views)


def test_no_grad_and_a_frozen_weight_need_no_main_grad(host):
    x, w, b, g = _inputs(15, LAYERS[:1])[0]
    w_ = torch.nn.Parameter(w.clone())  # no main_grad, no flag
    with torch.no_grad():
        linear_main_grad(x, w_, b, wgrad_overwrite=True, **MEGATRON)
    frozen = torch.nn.Parameter(w.clone(), requires_grad=False)  # no gradient to write
    out = linear_main_grad(x.clone().requires_grad_(True), frozen, b, wgrad_overwrite=True, **MEGATRON)
    out.backward(g)
    assert frozen.grad is None and not hasattr(frozen, "main_grad")


def test_refusals(host):
    x, w, b, g = _inputs(16, LAYERS[:1])[0]

    def param(main_grad=None, claimed=False):
        p = torch.nn.Parameter(w.clone())
        if main_grad is not None:
            p.main_grad = main_grad
        p.grad_added_to_main_grad = claimed
        return p

    zeros = lambda *shape, **kw: torch.zeros(*shape, dtype=kw.pop("dtype", BF16), **kw)  # noqa: E731
    with pytest.raises(ValueError, match="needs fuse_bgrad_accum_pattern='megatron'"):
        linear_main_grad(x, param(zeros(w.shape)), b, None, True)
    for bad in (1, 0, "True", (True,)):
        with pytest.raises(ValueError, match="must be None or a bool"):
            linear_main_grad(x, param(zeros(w.shape)), b, wgrad_overwrite=bad, **MEGATRON)
    with pytest.raises(ValueError, match="must be None or 'megatron'"):
        linear_main_grad(x, param(zeros(w.shape)), b, "other")
    p = torch.nn.Parameter(w.clone())
    with pytest.raises(AssertionError, match="grad_added_to_main_grad must be set up"):
        linear_main_grad(x, p, b, wgrad_overwrite=False, **MEGATRON)
    p.grad_added_to_main_grad = False
    with pytest.raises(AssertionError, match="main_grad must be set up"):
        linear_main_grad(x, p, b, wgrad_overwrite=False, **MEGATRON)
    p.main_grad = zeros(w.shape[0] + 256, w.shape[1])
    with pytest.raises(AssertionError, match="same shape"):
        linear_main_grad(x, p, b, wgrad_overwrite=False, **MEGATRON)
    assert not p.grad_added_to_main_grad
    p.main_grad = zeros(w.shape, device="meta")
    with pytest.raises(ValueError, match="must be on the weight's device"):
        linear_main_grad(x, p, b, wgrad_overwrite=False, **MEGATRON)
    for bad, why in (
        (zeros(w.shape, dtype=torch.float32), "float32 contiguous"),
        (zeros(w.shape[0], 2 * w.shape[1])[:, : w.shape[1]], "non-contiguous"),
    ):
        p = param(bad)
        with pytest.raises(ValueError, match=f"wgrad_overwrite=True but weight.main_grad is a .*{why}"):
            linear_main_grad(x, p, b, wgrad_overwrite=True, **MEGATRON)
        assert not p.grad_added_to_main_grad  # a refused parameter is left unmarked
        linear_main_grad(x, p, b, wgrad_overwrite=False, **MEGATRON)  # an add takes any buffer

    # the operands
    with pytest.raises(ValueError, match="weight must be 2D"):
        linear_main_grad(x, w.reshape(-1), b)
    with pytest.raises(ValueError, match="x must be at least 2D with K = 256"):
        linear_main_grad(x[:, :128], w, b)
    with pytest.raises(ValueError, match="x must be at least 2D"):
        linear_main_grad(x[0], w, b)
    with pytest.raises(TypeError, match="share one floating-point dtype"):
        linear_main_grad(x.float(), w, b)
    with pytest.raises(TypeError, match="bias=torch.float32"):
        linear_main_grad(x, w, b.float())
    with pytest.raises(ValueError, match="share one device"):
        linear_main_grad(x, w, torch.zeros(w.shape[0], dtype=BF16, device="meta"))
    with pytest.raises(ValueError, match=r"bias must have shape \(1536,\)"):
        linear_main_grad(x, w, b[:-1])


def test_an_already_claimed_parameter_is_not_written(host):
    """The caller may make the claim (a compiled caller marks the parameter before the call): a marked parameter is only
    checked, an unmarked one gets the mark."""

    class Logged(torch.nn.Parameter):
        stores = []

        def __setattr__(self, name, value):
            Logged.stores.append(name)
            super().__setattr__(name, value)

    x, w, b, g = _inputs(17, LAYERS[:1])[0]
    for claimed in (True, False):
        p = Logged(w.clone())
        p.main_grad, p.grad_added_to_main_grad = torch.zeros(w.shape, dtype=BF16), claimed
        Logged.stores.clear()
        linear_main_grad(x, p, b, wgrad_overwrite=True, **MEGATRON).backward(g)
        assert Logged.stores == ([] if claimed else ["grad_added_to_main_grad"]), claimed
        assert p.grad_added_to_main_grad


def test_a_call_that_raises_after_the_claim_leaves_the_weight_as_it_found_it(host, monkeypatch):
    """A caller that catches the error and falls back to another path must not lose the gradient: the framework's hook
    skips a weight marked ``grad_added_to_main_grad``. The mark this call made is released; one the caller made stays."""
    x, w, b, g = _inputs(18, LAYERS[:1])[0]

    def refuse(*args, **kwargs):
        raise RuntimeError("the forward refuses")

    module = importlib.import_module("primus_turbo.pytorch.ops.linear_main_grad")
    monkeypatch.setattr(module.LinearMainGradFunction, "apply", refuse)
    for caller_marked in (False, True):
        p = torch.nn.Parameter(w.clone())
        p.main_grad, p.grad_added_to_main_grad = torch.zeros(w.shape, dtype=BF16), caller_marked
        with pytest.raises(RuntimeError, match="the forward refuses"):
            linear_main_grad(x, p, b, wgrad_overwrite=True, **MEGATRON)
        assert p.grad_added_to_main_grad is caller_marked


# ── torch.compile ────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "modes", [MODES["store"], MODES["add"], MODES["mixed"]], ids=["store", "add", "mixed"]
)
def test_compiled_with_aot_eager_matches_eager_with_no_graph_break(host, modes):
    """The region is one graph (``fullgraph=True``: a graph break is an error) whose backward writes each view by its own
    mutating op: the flat buffer holds what the eager run's does, one record is made per store,
    and the pad is untouched."""
    layers = _inputs(18)
    priors = _priors(layers)
    kwargs = dict(layers=layers, modes=modes, priors=priors, pad=4096)
    eager = _step(_fn(), **kwargs)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled_fn = torch.compile(_fn(), backend="aot_eager", fullgraph=True)
    got = _step(compiled_fn, **kwargs)
    assert graph_breaks() == {}
    assert torch.equal(got[3], eager[3])  # the flat buffers, bit for bit
    for g_dx, e_dx in zip(got[0], eager[0]):
        assert torch.equal(g_dx, e_dx)
    assert outside_views_untouched(got[3], got[4])
    # One record per store, of the view's size. Not at the view's address: ``aot_eager`` has no reinplacing pass, so it
    # runs the op on a clone of the view and copies it back; Inductor reinplaces (the gfx950 tests check the addresses).
    assert sorted(n for _, n, _ in got[5]) == sorted(v.numel() for v, mode in zip(got[4], modes) if mode)


# ── gfx950: the Flux adaLN linears, hipBLASLt, Inductor ─────────────────────────────────────────────────────

# the adaLN modulation linears of a double block (norm1, norm1_context: 6 * H outputs) and of a single block (3 * H),
# with M = 32 rows of conditioning
FLUX = [(18432, 3072), (18432, 3072), (9216, 3072)]


@requires_gfx950
@pytest.mark.parametrize("parameters", [True, False], ids=["parameter", "tensor"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("modes", MODES.values(), ids=MODES.keys())
def test_gpu_main_grad_is_bit_identical_to_the_returned_path(monkeypatch, modes, compiled, parameters):
    """The three linears' ``main_grad``s are views of one NaN-poisoned flat buffer behind a pad, with per-weight modes (the
    switch set the opposite way round, and never consulted): the views hold ``nn.Linear``'s returned gradient (stored) or
    their prior plus it (added) bit for bit, ``x``'s gradient is the returned path's, the pad is untouched, the stores
    are recorded at the views' own addresses, and the compiled region (``fullgraph=True``) has no graph break."""
    monkeypatch.setenv(SWITCH, "0" if all(modes) else "1")
    envs.reset_cache(SWITCH)
    layers = _inputs(21, FLUX, device="cuda")
    priors = _priors(layers, device="cuda")
    returned = [_returned(layer) for layer in layers]
    torch.cuda.synchronize()
    fn = _fn()
    dxs, dbs, ws, flat, views, written = _step(
        compiled_fullgraph(fn) if compiled else fn,
        layers,
        modes,
        priors,
        pad=1 << 16,
        parameters=parameters,
        device="cuda",
    )
    if compiled:
        assert graph_breaks() == {}
    for index, ((_, ref_dx, ref_dw, ref_db), dx, db, view, prior, mode) in enumerate(
        zip(returned, dxs, dbs, views, priors, modes)
    ):
        assert torch.equal(dx, ref_dx), index
        if compiled:  # Inductor fuses the column sum: the same fp32 sums, maybe another order
            torch.testing.assert_close(db, ref_db, rtol=2**-7, atol=0)
        else:
            assert torch.equal(db, ref_db), index
        assert torch.equal(view, ref_dw if mode else prior.clone().add_(ref_dw)), index
    assert outside_views_untouched(flat, views)
    assert written == {slice_of(v) for v, mode in zip(views, modes) if mode}
    envs.reset_cache(SWITCH)


@requires_gfx950
@pytest.mark.parametrize("modes", [(True,) * 3, (False,) * 3], ids=["store", "add"])
def test_gpu_compiled_does_not_clone_the_buffer_behind_the_main_grads(modes):
    """The views sit behind 2^31 elements of one flat buffer: a clone of the storage up to the end of a view would take
    more than an eighth of that, and the second backward's allocator peak must stay below it."""
    layers = _inputs(22, FLUX, device="cuda")
    pad = 1 << 31  # more than any temporary of the three weights could need
    flat, views = flat_views([w.shape for _, w, _, _ in layers], pad=pad)
    xs = [x.clone().requires_grad_(True) for x, _, _, _ in layers]
    ws = [torch.nn.Parameter(w.clone()) for _, w, _, _ in layers]
    for w, view, mode in zip(ws, views, modes):
        if not mode:
            view.zero_()
        w.main_grad, w.grad_added_to_main_grad = view, True
    fn = compiled_fullgraph(_fn())
    grads = [g for _, _, _, g in layers]
    torch.autograd.backward([fn(x, w, None, mode) for x, w, mode in zip(xs, ws, modes)], grads)  # compiles
    outs = [fn(x, w, None, mode) for x, w, mode in zip(xs, ws, modes)]
    growth = peak_growth(lambda: torch.autograd.backward(outs, grads))
    assert graph_breaks() == {}
    assert growth < pad * 2 // 8, f"peak growth {growth} bytes"
    assert outside_views_untouched(flat, views)


@requires_gfx950
def test_gpu_none_follows_the_switch(monkeypatch):
    """Without ``wgrad_overwrite`` the switch decides: on, the gradient is stored and recorded; off, added."""
    layer = _inputs(23, FLUX[:1], device="cuda")[0]
    x, w, b, g = layer
    _, _, ref_dw, _ = _returned(layer)
    for on in (True, False):
        monkeypatch.setenv(SWITCH, "1" if on else "0")
        envs.reset_cache(SWITCH)
        w_ = torch.nn.Parameter(w.clone())
        w_.main_grad, w_.grad_added_to_main_grad = torch.full_like(w, 0.5), False
        fresh_ownership()
        linear_main_grad(x.clone().requires_grad_(True), w_, b, **MEGATRON).backward(g)
        torch.cuda.synchronize()
        assert torch.equal(w_.main_grad, ref_dw if on else torch.full_like(w, 0.5).add_(ref_dw)), on
        assert records() == ({slice_of(w_.main_grad)} if on else set()), on
    envs.reset_cache(SWITCH)
