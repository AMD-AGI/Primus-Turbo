###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``gemm_fp6(..., fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=True / False)``: the caller chooses, per
weight, whether the weight gradient is stored into ``main_grad`` (beta = 0) or added into it, and the choice is a
compile-time constant: no environment variable and no buffer address is read, the claim is the caller's.

Host tests run everywhere (the packers and the GEMMs are host stand-ins, the ``mxfp6_wgrad_into_`` op has a CPU
kernel): the modes against the returned gradient on views of one flat buffer, the switch not consulted, the claim logic,
the refusals, the alignment rule and that nothing reads an address while compiling. gfx950 tests run the real GEMMs:
bit-identical to the returned-gradient path for store, add and mixed modes, eager and under
``torch.compile(fullgraph=True)`` with no graph break, the buffer NaN-poisoned first, the pad untouched, the ownership
records at the views' own addresses, no allocation of the buffer's size, and a ``MXFP6PrequantizedWeight`` as the
weight.
"""

import importlib

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.ops.gemm_fp6 import gemm_fp6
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
from tests.pytorch.ops.test_mlp_fp6 import AITER_CFG, _install, _plan

OPS_GEMM = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp6")
SWITCH = "PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT"
MEGATRON = dict(fuse_bgrad_accum_pattern="megatron")

# three linears with M = 512 tokens: (N, K) of each weight; every dimension a multiple of 256
M = 512
LAYERS = [(1024, 512), (512, 1024), (512, 512)]


# ── host ────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def host(monkeypatch):
    """Host stand-ins for the packers and the GEMMs, no CUDA graph capture, an empty ownership log, the switch unset."""
    stubs = _install(monkeypatch, real=True)
    monkeypatch.setattr(OPS_GEMM, "gemm_fp6_out_impl", stubs.out_gemm)  # the switch's path stores through it
    monkeypatch.setattr(
        OPS_GEMM, "_get_dummy_wgrad", lambda shape, dtype, zero=False: torch.empty(shape, dtype=dtype)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.delenv(SWITCH, raising=False)
    envs.reset_cache(SWITCH)
    fresh_ownership()
    yield stubs
    monkeypatch.delenv(SWITCH, raising=False)
    envs.reset_cache(SWITCH)
    fresh_ownership()


def _switch(monkeypatch, on: bool):
    monkeypatch.setenv(SWITCH, "1" if on else "0")
    envs.reset_cache(SWITCH)


def _operands(seed, trans_b=True):
    """``(a [M, K], w, grad [M, N])`` of the first layer; ``w`` stored ``[N, K]`` (``trans_b``) or ``[K, N]``."""
    n, k = LAYERS[0]
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(M, k, generator=gen).to(BF16)
    w = (torch.randn(n, k, generator=gen) * k**-0.5).to(BF16)
    return a, (w if trans_b else w.t().contiguous()), torch.randn(M, n, generator=gen).to(BF16)


def _returned_grads(a, w, grad, trans_b, config=AITER_CFG):
    """The default path: ``(a.grad, w.grad)`` with the gradient returned through autograd."""
    a, w = a.clone().requires_grad_(True), w.clone().requires_grad_(True)
    gemm_fp6(a, w, trans_b=trans_b, config=config).backward(grad)
    return a.grad, w.grad


@pytest.mark.parametrize("trans_b", [True, False], ids=["nt", "nn"])
@pytest.mark.parametrize("overwrite", [True, False], ids=["store", "add"])
def test_the_gradient_lands_in_a_view_of_a_flat_buffer_as_the_returned_path_gives_it(
    host, monkeypatch, overwrite, trans_b
):
    """On a view of one buffer behind a pad: stored, the view holds the returned gradient bit for bit; added, its prior
    plus it; the pad is untouched, the store is recorded at the view's address (an add records nothing), the claim is
    made, and the switch -- set the other way -- is not consulted."""
    _switch(monkeypatch, not overwrite)
    a, w, grad = _operands(1, trans_b)
    ref_da, ref_dw = _returned_grads(a, w, grad, trans_b)
    flat, (view,) = flat_views([w.shape], pad=4096, device="cpu")
    prior = (torch.randn(w.shape) * 0.1).to(BF16)
    if not overwrite:
        view.copy_(prior)
    a_, w_ = a.clone().requires_grad_(True), torch.nn.Parameter(w.clone())
    w_.main_grad, w_.grad_added_to_main_grad = view, False
    fresh_ownership()
    gemm_fp6(a_, w_, trans_b=trans_b, config=AITER_CFG, wgrad_overwrite=overwrite, **MEGATRON).backward(grad)
    assert torch.equal(a_.grad, ref_da)
    assert torch.equal(view, ref_dw if overwrite else prior.clone().add_(ref_dw))
    assert outside_views_untouched(flat, [view])
    assert w_.grad_added_to_main_grad
    assert records() == ({slice_of(view)} if overwrite else set())


def test_none_keeps_the_switch_and_the_buffer_in_charge(host, monkeypatch):
    """``wgrad_overwrite=None`` is the behaviour of ``fuse_bgrad_accum_pattern`` alone: the switch on stores into a bf16
    buffer (recorded), off adds."""
    a, w, grad = _operands(2)
    _, ref_dw = _returned_grads(a, w, grad, True)
    for on in (True, False):
        _switch(monkeypatch, on)
        prior = (torch.randn(w.shape) * 0.1).to(BF16)
        w_ = torch.nn.Parameter(w.clone())
        w_.main_grad, w_.grad_added_to_main_grad = prior.clone(), False
        fresh_ownership()
        gemm_fp6(a, w_, trans_b=True, config=AITER_CFG, **MEGATRON).backward(grad)
        assert torch.equal(w_.main_grad, ref_dw if on else prior.clone().add_(ref_dw)), on
        assert records() == ({slice_of(w_.main_grad)} if on else set()), on


def test_two_weights_on_views_of_one_buffer_trip_no_version_check(host):
    """Backward of the weights adds into two views of one buffer, one after the other: the weight is saved, not its view,
    so the first add does not invalidate what the second saved."""
    flat, views = flat_views(LAYERS, pad=64, device="cpu", fill=0.0)
    gen = torch.Generator().manual_seed(3)
    xs = [torch.randn(M, k, generator=gen).to(BF16).requires_grad_(True) for _, k in LAYERS]
    ws = [torch.nn.Parameter((torch.randn(n, k, generator=gen) * k**-0.5).to(BF16)) for n, k in LAYERS]
    for w, view in zip(ws, views):
        w.main_grad, w.grad_added_to_main_grad = view, False
    outs = [
        gemm_fp6(x, w, trans_b=True, config=AITER_CFG, wgrad_overwrite=False, **MEGATRON)
        for x, w in zip(xs, ws)
    ]
    torch.autograd.backward(outs, [torch.randn(M, n, generator=gen).to(BF16) for n, _ in LAYERS])
    assert all(v.abs().max() > 0 for v in views)


def test_no_grad_and_a_frozen_weight_need_no_main_grad(host):
    a, w, _ = _operands(4)
    w_ = torch.nn.Parameter(w.clone())  # no main_grad, no flag
    with torch.no_grad():
        gemm_fp6(a, w_, trans_b=True, config=AITER_CFG, wgrad_overwrite=True, **MEGATRON)
    frozen = torch.nn.Parameter(w.clone(), requires_grad=False)
    out = gemm_fp6(
        a.clone().requires_grad_(True),
        frozen,
        trans_b=True,
        config=AITER_CFG,
        wgrad_overwrite=True,
        **MEGATRON,
    )
    out.backward(torch.ones_like(out))
    assert frozen.grad is None and not hasattr(frozen, "main_grad")


def test_refuses_bad_arguments(host):
    a, w, _ = _operands(5)
    w_ = torch.nn.Parameter(w.clone())
    w_.main_grad, w_.grad_added_to_main_grad = torch.zeros(w.shape, dtype=BF16), False
    with pytest.raises(ValueError, match="needs fuse_bgrad_accum_pattern='megatron'"):
        gemm_fp6(a, w_, trans_b=True, config=AITER_CFG, wgrad_overwrite=True)
    for bad in (1, 0, "True", (True,)):
        with pytest.raises(ValueError, match="must be None or a bool"):
            gemm_fp6(a, w_, trans_b=True, config=AITER_CFG, wgrad_overwrite=bad, **MEGATRON)

    def fresh():
        p = torch.nn.Parameter(w.clone())
        p.grad_added_to_main_grad = False
        return p

    p = torch.nn.Parameter(w.clone())
    with pytest.raises(AssertionError, match="grad_added_to_main_grad must be set up"):
        gemm_fp6(a, p, trans_b=True, config=AITER_CFG, wgrad_overwrite=False, **MEGATRON)
    p = fresh()
    with pytest.raises(AssertionError, match="main_grad must be set up"):
        gemm_fp6(a, p, trans_b=True, config=AITER_CFG, wgrad_overwrite=False, **MEGATRON)
    p.main_grad = torch.zeros(w.shape[0] + 256, w.shape[1], dtype=BF16)
    with pytest.raises(AssertionError, match="same shape"):
        gemm_fp6(a, p, trans_b=True, config=AITER_CFG, wgrad_overwrite=False, **MEGATRON)
    p.main_grad = torch.zeros(w.shape, dtype=BF16, device="meta")
    with pytest.raises(ValueError, match="must be on b's device"):
        gemm_fp6(a, p, trans_b=True, config=AITER_CFG, wgrad_overwrite=False, **MEGATRON)
    for bad, why in (
        (torch.zeros(w.shape, dtype=torch.float32), "float32 contiguous"),
        (torch.zeros(w.shape[0], 2 * w.shape[1], dtype=BF16)[:, : w.shape[1]], "non-contiguous"),
    ):
        p.main_grad = bad
        with pytest.raises(ValueError, match=f"wgrad_overwrite=True but b.main_grad is a .*{why}"):
            gemm_fp6(a, p, trans_b=True, config=AITER_CFG, wgrad_overwrite=True, **MEGATRON)
        gemm_fp6(
            a, p, trans_b=True, config=AITER_CFG, wgrad_overwrite=False, **MEGATRON
        )  # any buffer is added into
    # a refused claim marks nothing
    q = fresh()
    q.main_grad = torch.zeros(w.shape, dtype=torch.float32)
    with pytest.raises(ValueError):
        gemm_fp6(a, q, trans_b=True, config=AITER_CFG, wgrad_overwrite=True, **MEGATRON)
    assert q.grad_added_to_main_grad is False


def test_an_already_claimed_parameter_is_not_written(host):
    """The caller may make the claim (a compiled caller marks the parameter before the call): a marked parameter is
    only checked, an unmarked one gets the mark."""

    class Logged(torch.nn.Parameter):
        stores = []

        def __setattr__(self, name, value):
            Logged.stores.append(name)
            super().__setattr__(name, value)

    a, w, grad = _operands(6)
    for claimed in (True, False):
        p = Logged(w.clone())
        p.main_grad, p.grad_added_to_main_grad = torch.zeros(w.shape, dtype=BF16), claimed
        Logged.stores.clear()
        gemm_fp6(a, p, trans_b=True, config=AITER_CFG, wgrad_overwrite=True, **MEGATRON).backward(grad)
        assert Logged.stores == ([] if claimed else ["grad_added_to_main_grad"]), claimed
        assert p.grad_added_to_main_grad


def test_a_store_needs_an_aligned_buffer_off_aiters_layout_and_the_address_is_not_read_while_compiling(
    host, monkeypatch
):
    """The switch's rule as an error for a caller that asked for the store: off AITER's layout a ``main_grad`` at an odd
    offset cannot be stored into (checked in eager); while compiling ``data_ptr()`` is not readable, so the GEMM is left
    to raise at runtime."""
    n, k = LAYERS[0]
    a, w, _ = _operands(7)
    monkeypatch.setattr(
        OPS_GEMM, "mxfp6_linear_plan", lambda *args, **kw: _plan("aiter", "aiter", "tilescale")
    )
    base = torch.zeros(n * k + 8, dtype=BF16)
    p = torch.nn.Parameter(w.clone())
    p.main_grad, p.grad_added_to_main_grad = base[1 : 1 + n * k].view(n, k), False  # 2 bytes off
    assert p.main_grad.data_ptr() % 16 != 0
    call = lambda overwrite: gemm_fp6(  # noqa: E731
        a, p, trans_b=True, config=AITER_CFG, wgrad_overwrite=overwrite, **MEGATRON
    )
    call(False)  # accumulating is fine
    with pytest.raises(ValueError, match="not 16-byte aligned.*'tilescale'"):
        call(True)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    call(True)  # the address is not looked at

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(OPS_GEMM, "mxfp6_linear_plan", lambda *args, **kw: _plan("aiter", "aiter", "aiter"))
    call(True)  # AITER's layout reads any address


def test_a_call_refused_in_the_forward_leaves_the_parameter_as_it_found_it(host, monkeypatch):
    """The claim is made before the forward, and the forward can still refuse the call (the alignment a store needs off
    AITER's layout): the mark this call made is released, so a caller that catches the error and falls back to another
    path still gets the gradient (the framework's hook skips a marked parameter). A mark the caller made stays."""
    n, k = LAYERS[0]
    a, w, _ = _operands(8)
    monkeypatch.setattr(
        OPS_GEMM, "mxfp6_linear_plan", lambda *args, **kw: _plan("aiter", "aiter", "tilescale")
    )
    base = torch.zeros(n * k + 8, dtype=BF16)
    for caller_marked in (False, True):
        p = torch.nn.Parameter(w.clone())
        p.main_grad, p.grad_added_to_main_grad = base[1 : 1 + n * k].view(n, k), caller_marked  # 2 bytes off
        with pytest.raises(ValueError, match="not 16-byte aligned"):
            gemm_fp6(a, p, trans_b=True, config=AITER_CFG, wgrad_overwrite=True, **MEGATRON)
        assert p.grad_added_to_main_grad is caller_marked


def test_a_bad_out_dtype_is_refused_before_the_claim(host):
    a, w, _ = _operands(9)
    p = torch.nn.Parameter(w.clone())
    p.main_grad, p.grad_added_to_main_grad = torch.zeros(w.shape, dtype=BF16), False
    with pytest.raises(ValueError, match="only supports a bf16 output"):
        gemm_fp6(a, p, trans_b=True, out_dtype=torch.float32, wgrad_overwrite=True, **MEGATRON)
    assert p.grad_added_to_main_grad is False


# ── gfx950 ──────────────────────────────────────────────────────────────────────────────────────────────────


def _gpu_inputs(seed, shapes=LAYERS, m=M):
    """Per layer ``(x [m, k], w [n, k], grad [m, n])`` on the GPU, and the gradient each layer's returned path gives."""
    torch.manual_seed(seed)
    return [
        (
            torch.randn(m, k, device="cuda").to(BF16),
            (torch.randn(n, k, device="cuda") * k**-0.5).to(BF16),
            torch.randn(m, n, device="cuda").to(BF16),
        )
        for n, k in shapes
    ]


def _gpu_returned(inputs, config):
    """The default path per layer: ``(x.grad, w.grad)``."""
    results = []
    for x, w, g in inputs:
        x_, w_ = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        gemm_fp6(x_, w_, trans_b=True, config=config).backward(g)
        results.append((x_.grad, w_.grad))
    torch.cuda.synchronize()
    return results


def _gpu_main_grad_step(fn, inputs, modes, *, pad, priors, parameters, steps=1, fill=float("nan")):
    """``steps`` backward passes of the three linears through ``fn`` (``fn(xs, ws, modes)`` returns the outputs), the
    weights' ``main_grad``s views of one flat buffer behind ``pad`` elements; a view whose mode is an add starts as its
    prior, the others as ``fill``. Returns ``(x grads, flat, views, records of the last step)``."""
    flat, views = flat_views([w.shape for _, w, _ in inputs], pad=pad, fill=fill)
    xs = [x.clone().requires_grad_(True) for x, _, _ in inputs]
    ws = [
        torch.nn.Parameter(w.clone()) if parameters else w.clone().requires_grad_(True) for _, w, _ in inputs
    ]
    for w, view, prior, mode in zip(ws, views, priors, modes):
        if mode is False:
            view.copy_(prior)
        w.main_grad, w.grad_added_to_main_grad = view, True  # claimed by the caller
    for _ in range(steps):
        fresh_ownership()
        outs = fn(xs, ws, modes)
        torch.autograd.backward(outs, [g for _, _, g in inputs])
    torch.cuda.synchronize()
    return [x.grad for x in xs], flat, views, records()


def _linears(config):
    def fn(xs, ws, modes):
        return [
            gemm_fp6(x, w, trans_b=True, config=config, wgrad_overwrite=mode, **MEGATRON)
            for x, w, mode in zip(xs, ws, modes)
        ]

    return fn


MODES = {
    "store": (True,) * 3,
    "add": (False,) * 3,
    "mixed": (True, False, True),
    "mixed2": (False, True, False),
}


@requires_gfx950
@pytest.mark.parametrize("parameters", [True, False], ids=["parameter", "tensor"])
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("modes", MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize("config_name", GPU_CONFIGS)
def test_gpu_main_grad_is_bit_identical_to_the_returned_path(
    config_name, modes, compiled, parameters, monkeypatch
):
    """Three linears whose ``main_grad``s are views of one NaN-poisoned flat buffer behind a pad, with per-weight modes
    (the switch set the opposite way round, and never consulted): the views hold the returned gradient (stored) or
    their prior plus it (added), ``x`` gets the returned path's gradient, the pad is untouched, the stores are recorded
    at the views' own addresses, and the compiled region (``fullgraph=True``) has no graph break."""
    monkeypatch.setenv(SWITCH, "0" if all(modes) else "1")
    envs.reset_cache(SWITCH)
    config = GPU_CONFIGS[config_name]
    inputs = _gpu_inputs(21)
    returned = _gpu_returned(inputs, config)
    priors = [(torch.randn(w.shape, device="cuda") * 0.1).to(BF16) for _, w, _ in inputs]
    fn = _linears(config)
    x_grads, flat, views, written = _gpu_main_grad_step(
        compiled_fullgraph(fn) if compiled else fn,
        inputs,
        modes,
        pad=1 << 16,
        priors=priors,
        parameters=parameters,
    )
    if compiled:
        assert graph_breaks() == {}
    for index, ((ref_dx, ref_dw), view, prior, mode, dx) in enumerate(
        zip(returned, views, priors, modes, x_grads)
    ):
        assert torch.equal(dx, ref_dx), index
        assert torch.equal(view, ref_dw if mode else prior.clone().add_(ref_dw)), index
    assert outside_views_untouched(flat, views)
    assert written == {slice_of(v) for v, mode in zip(views, modes) if mode}
    envs.reset_cache(SWITCH)


@requires_gfx950
@pytest.mark.parametrize("modes", [(True,) * 3, (False,) * 3], ids=["store", "add"])
def test_gpu_compiled_does_not_clone_the_buffer_behind_the_main_grads(modes):
    """The views sit behind 2^30 elements of one flat buffer: a clone of the storage up to the end of a view would take
    more than an eighth of that, and the second backward's allocator peak must stay below it."""
    config = GPU_CONFIGS["aiter"]
    inputs = _gpu_inputs(22)
    pad = 1 << 30
    flat, views = flat_views([w.shape for _, w, _ in inputs], pad=pad, fill=float("nan"))
    xs = [x.clone().requires_grad_(True) for x, _, _ in inputs]
    ws = [torch.nn.Parameter(w.clone()) for _, w, _ in inputs]
    for w, view, mode in zip(ws, views, modes):
        if not mode:
            view.zero_()
        w.main_grad, w.grad_added_to_main_grad = view, True
    fn = compiled_fullgraph(_linears(config))
    grads = [g for _, _, g in inputs]
    torch.autograd.backward(fn(xs, ws, modes), grads)  # compiles
    outs = fn(xs, ws, modes)
    growth = peak_growth(lambda: torch.autograd.backward(outs, grads))
    assert graph_breaks() == {}
    assert growth < pad * 2 // 8, f"peak growth {growth} bytes"
    assert outside_views_untouched(flat, views)


@requires_gfx950
def test_gpu_none_is_unchanged_by_the_new_argument(monkeypatch):
    """Without ``wgrad_overwrite`` the switch decides as before: on, the gradient is stored and recorded; off, added."""
    config = GPU_CONFIGS["aiter"]
    inputs = _gpu_inputs(23, shapes=LAYERS[:1])
    ((ref_dx, ref_dw),) = _gpu_returned(inputs, config)
    ((x, w, g),) = inputs
    for on in (True, False):
        monkeypatch.setenv(SWITCH, "1" if on else "0")
        envs.reset_cache(SWITCH)
        w_ = torch.nn.Parameter(w.clone())
        w_.main_grad, w_.grad_added_to_main_grad = torch.full_like(w, 0.5), False
        fresh_ownership()
        gemm_fp6(x.clone().requires_grad_(True), w_, trans_b=True, config=config, **MEGATRON).backward(g)
        torch.cuda.synchronize()
        want = ref_dw if on else torch.full_like(w, 0.5).add_(ref_dw)
        assert torch.equal(w_.main_grad, want), on
        assert records() == ({slice_of(w_.main_grad)} if on else set()), on
    envs.reset_cache(SWITCH)


@requires_gfx950
@pytest.mark.parametrize("overwrite", [True, False], ids=["store", "add"])
def test_gpu_prequantized_weight_takes_the_new_argument(overwrite):
    """A ``MXFP6PrequantizedWeight`` parameter (the all-gathered packs of a weight, no bf16 copy) as the weight with
    ``wgrad_overwrite``: its gradient lands in the view bit for bit as the returned path gives it for the bf16 weight."""
    from tests.pytorch.ops.test_mxfp6_prequant import _bf16_weight, _config, _gather

    config = _config()
    n, k = 3072, 3072
    w = _bf16_weight(n, k)
    pq, _ = _gather(w, 8)
    a = _bf16_weight(1024, k, seed=9)
    grad = _bf16_weight(1024, n, seed=10)
    ref_dw = _gpu_returned([(a, w, grad)], config)[0][1]
    flat, (view,) = flat_views([w.shape], pad=1 << 16)
    prior = (torch.randn(w.shape, device="cuda") * 0.1).to(BF16)
    if not overwrite:
        view.copy_(prior)
    p = torch.nn.Parameter(pq)
    p.main_grad, p.grad_added_to_main_grad = view, True
    fresh_ownership()
    gemm_fp6(
        a.clone().requires_grad_(True), p, trans_b=True, config=config, wgrad_overwrite=overwrite, **MEGATRON
    ).backward(grad)
    torch.cuda.synchronize()
    assert torch.equal(view, ref_dw if overwrite else prior.clone().add_(ref_dw))
    assert outside_views_untouched(flat, [view])
    assert records() == ({slice_of(view)} if overwrite else set())
