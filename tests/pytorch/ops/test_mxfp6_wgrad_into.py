###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``mxfp6_wgrad_into_``: a weight gradient written into a caller-owned buffer by one op per buffer.

Host tests run everywhere (the op gets the CPU kernel ``test_mlp_fp6`` registers, the GEMMs are its host stand-ins):
the store (beta = 0) and add modes on views of one flat buffer, the ownership records at the views' own addresses, the
pad left alone, the validation and the fake. gfx950 tests run the real GEMMs: the written views are bit-identical to
the returned gradient (stored) or to the prior plus it (added), for per-buffer modes that differ, eagerly and under
``torch.compile(fullgraph=True)`` with no graph break, the buffer NaN-poisoned first, the pad untouched, and no
allocation of the buffer's size.
"""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.kernels.gemm import mlp_fp6_impl as impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    gemm_fp6_impl,
    mxfp6_linear_plan,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    mxfp6_pack_sizes,
    quantize_mxfp6_dual,
)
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
from tests.pytorch.ops.test_mlp_fp6 import _install, _Stubs

OP = torch.ops.primus_turbo.mxfp6_wgrad_into_
GRAN = ScalingGranularity.MX_BLOCKWISE.value

# (N, K) of three weight gradients that share M; every dimension a multiple of 256
M = 512
SHAPES = [(1024, 512), (512, 1024), (512, 512)]


# ── host ────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def host_ownership(monkeypatch):
    """No CUDA graph is being captured (asking needs a device, which the host tests lack), and an empty ownership log
    around the test."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fresh_ownership()
    yield
    fresh_ownership()


def _host_packs(stubs: _Stubs, n: int, k: int, seed: int):
    """The two packs contracting M of ``g [M, N]`` and ``a [M, K]`` (the reference packs of the host stand-ins) and the
    weight gradient ``[N, K]`` their GEMM gives."""
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(M, n, generator=gen).to(BF16)
    a = torch.randn(M, k, generator=gen).to(BF16)
    g_col, g_col_s = stubs.dual(g)[2:]
    a_col, a_col_s = stubs.dual(a)[2:]
    return (g_col, g_col_s, a_col, a_col_s), stubs.gemm(g_col, g_col_s, a_col, a_col_s, n, k, M, BF16, GRAN)


def test_the_op_is_exported_from_the_impl_module():
    assert "mxfp6_wgrad_into_" in impl.__all__ and not hasattr(impl, "mlp_fp6_wgrad_into_")


def test_the_placeholder_is_the_cached_dummy_of_the_parameters_device(monkeypatch):
    """``_main_grad_placeholder``: the cached helper's dummy for a CUDA parameter, on that parameter's device, and an
    ``empty_like`` otherwise."""
    import primus_turbo.pytorch.ops.utils as ops_utils

    seen = []
    monkeypatch.setattr(
        ops_utils,
        "_get_dummy_wgrad",
        lambda shape, dtype, zero=False, device="cuda": seen.append((tuple(shape), dtype, device)),
    )
    cpu = torch.zeros(3, 5, dtype=BF16)
    out = ops_utils._main_grad_placeholder(cpu)
    assert out.shape == cpu.shape and out.dtype == cpu.dtype and seen == []

    class Gpu:
        shape, dtype, is_cuda, device = (7, 9), BF16, True, torch.device("cuda", 3)

    ops_utils._main_grad_placeholder(Gpu)
    assert seen == [((7, 9), BF16, torch.device("cuda", 3))]


def test_the_op_writes_main_grad_and_nothing_else():
    """Read off the schema: one mutated argument, so a compiler reinplaces each call without cloning a storage."""
    written = [
        a.name for a in OP.default._schema.arguments if a.alias_info is not None and a.alias_info.is_write
    ]
    assert written == ["main_grad"]
    # nothing else is written either: no argument carries a buffer the body writes without declaring it
    assert [a.name for a in OP.default._schema.arguments] == [
        "a",
        "a_scale",
        "b",
        "b_scale",
        "main_grad",
        "n",
        "k",
        "m",
        "layout",
        "default_backend",
        "overwrite",
    ]


@pytest.mark.parametrize("overwrite", [True, False, None], ids=["store", "add", "decide"])
def test_views_of_one_flat_buffer_get_their_own_gradient_and_record(monkeypatch, host_ownership, overwrite):
    """Three ops on three views of one buffer (behind a pad): each view holds its gradient (stored) or its prior plus
    it (added), nothing outside the views changes, and a store is recorded at the view's own address (an add records
    nothing). ``overwrite=None`` stores into a bf16 contiguous view."""
    stubs = _install(monkeypatch, real=True)
    flat, views = flat_views(SHAPES, pad=4096, device="cpu")
    priors = [(torch.randn(v.shape) * 0.1).to(BF16) for v in views]
    for view, prior in zip(views, priors):
        view.copy_(prior)
    fresh_ownership()
    expected = []
    for index, ((n, k), view) in enumerate(zip(SHAPES, views)):
        packs, grad = _host_packs(stubs, n, k, seed=index)
        expected.append(grad if overwrite is not False else priors[index].clone().add_(grad))
        OP(*packs, view, n, k, M, "aiter", None, overwrite)
    for view, want in zip(views, expected):
        assert torch.equal(view, want)
    assert outside_views_untouched(flat, views)
    assert records() == ({slice_of(v) for v in views} if overwrite is not False else set())


def test_none_stores_into_bf16_and_adds_into_fp32(monkeypatch, host_ownership):
    stubs = _install(monkeypatch, real=True)
    n, k = SHAPES[0]
    packs, grad = _host_packs(stubs, n, k, seed=7)
    for dtype, stores in ((BF16, True), (torch.float32, False)):
        main_grad = torch.full((n, k), 0.5, dtype=dtype)
        fresh_ownership()
        OP(*packs, main_grad, n, k, M, "aiter", None, None)
        want = grad.to(dtype) if stores else torch.full((n, k), 0.5, dtype=dtype) + grad.to(dtype)
        assert torch.equal(main_grad, want), dtype
        assert records() == ({slice_of(main_grad)} if stores else set()), dtype


def test_a_non_contiguous_buffer_is_added_into_not_stored(monkeypatch, host_ownership):
    """``overwrite=None`` asks the buffer (bf16, contiguous): a column slice cannot be stored into and takes the add."""
    stubs = _install(monkeypatch, real=True)
    n, k = SHAPES[1]
    packs, grad = _host_packs(stubs, n, k, seed=3)
    wide = torch.full((n, 2 * k), 0.25, dtype=BF16)
    view = wide[:, :k]
    fresh_ownership()
    OP(*packs, view, n, k, M, "aiter", None, None)
    assert torch.equal(view, torch.full((n, k), 0.25, dtype=BF16) + grad)
    assert torch.equal(wide[:, k:], torch.full((n, k), 0.25, dtype=BF16))
    assert records() == set()


@pytest.mark.parametrize(
    "main_grad_shape, dtype, layout, error, match",
    [
        (
            (SHAPES[0][0] + 1, SHAPES[0][1]),
            BF16,
            "aiter",
            ValueError,
            r"main_grad must be a \[1024, 512\] buffer",
        ),
        (
            (SHAPES[0][0] * SHAPES[0][1],),
            BF16,
            "aiter",
            ValueError,
            r"main_grad must be a \[1024, 512\] buffer",
        ),
        (SHAPES[0], torch.int32, "aiter", TypeError, "floating-point"),
        (SHAPES[0], BF16, "ts", ValueError, "layout must be one of"),
    ],
    ids=["rows", "flat", "dtype", "layout"],
)
def test_bad_operands_are_refused_by_the_body_and_the_fake(
    monkeypatch, main_grad_shape, dtype, layout, error, match
):
    stubs = _install(monkeypatch, real=False)
    n, k = SHAPES[0]
    packs, _ = _host_packs(stubs, n, k, seed=1)
    main_grad = torch.zeros(main_grad_shape, dtype=dtype)
    with pytest.raises(error, match=match):
        OP(*packs, main_grad, n, k, M, layout, None, False)
    with FakeTensorMode() as mode:
        fakes = [mode.from_tensor(t) for t in (*packs, main_grad)]
        with pytest.raises(error, match=match):
            OP(*fakes[:4], fakes[4], n, k, M, layout, None, False)


@pytest.mark.parametrize("overwrite", [True, False, None])
def test_the_fake_returns_nothing_and_allocates_nothing(monkeypatch, overwrite):
    stubs = _install(monkeypatch, real=False)
    n, k = SHAPES[2]
    packs, _ = _host_packs(stubs, n, k, seed=2)
    packed, scale = mxfp6_pack_sizes(n, M, "aiter")
    assert (packs[0].numel(), packs[1].numel()) == (packed, scale)
    with FakeTensorMode() as mode:
        fakes = [mode.from_tensor(t) for t in packs]
        main_grad = mode.from_tensor(torch.zeros(n, k, dtype=BF16))
        assert OP(*fakes, main_grad, n, k, M, "aiter", None, overwrite) is None


# ── the joined gradient of a fused linear: one declared buffer, read around the op by a compiled graph ─────────


# A fused first linear (``linear_act_fp6``) writes ONE [N, K] gradient: the weight's ``main_grad``. Row ranges of that buffer (the QKV
# rows and the MLP's input rows, say) may be read by a compiled graph before and after the op. (The first form of this API took a
# second segment's buffer as an undeclared extra argument that the body wrote: the compiled graph returned the value of BEFORE the
# op for a read after it.) This test reads such a row range before and after the op.
SEG_K = 512
JOINED_ROWS = 1536  # two members: 1024 rows, then 512 (the second is the one read around the op)
FIRST_ROWS = 1024


def _compile_region(fn):
    torch._dynamo.reset()
    return torch.compile(fn, backend="inductor", fullgraph=True)


@pytest.mark.parametrize("overwrite", [True, False], ids=["store", "add"])
@pytest.mark.parametrize("second_is", ["view_inside_graph", "aliased_input"])
def test_a_compiled_graph_reading_a_member_row_range_around_the_op_sees_what_eager_sees(
    monkeypatch, host_ownership, overwrite, second_is
):
    """One call on the joined ``main_grad``; a read of the second member's rows before and after it, in the same graph. The
    member is a row view of the declared buffer made inside the graph, or a second input that aliases the joined buffer. Compiled
    equals eager bit for bit: the value read before is the prior, the one read after is the written one (they differ), the flat buffer
    holds the same bytes and the pad is untouched. A stale read (the reorder or CSE of a read across an undeclared write) shows as
    ``after == before``."""
    stubs = _install(monkeypatch, real=True)
    packs, _ = _host_packs(stubs, JOINED_ROWS, SEG_K, seed=21)

    def region(joined, second):
        view = joined[FIRST_ROWS:] if second is None else second
        before = view.clone()
        OP(*packs, joined, JOINED_ROWS, SEG_K, M, "aiter", None, overwrite)
        after = view.clone()
        return before, after

    def run(compiled):
        flat, views = flat_views([(JOINED_ROWS, SEG_K), (256, SEG_K)], pad=4096, device="cpu", fill=0.25)
        joined = views[0]
        second = joined[FIRST_ROWS:] if second_is == "aliased_input" else None
        fresh_ownership()
        out = (_compile_region(region) if compiled else region)(joined, second)
        return flat, views, out, records()

    eager_flat, _, (eager_before, eager_after), eager_records = run(False)
    flat, views, (before, after), compiled_records = run(True)
    assert not torch.equal(eager_before, eager_after), "the op must change the rows the test reads"
    assert torch.equal(before, eager_before) and torch.equal(after, eager_after)
    assert torch.equal(flat, eager_flat) and outside_views_untouched(flat, views)
    assert len(compiled_records) == len(eager_records) == (1 if overwrite else 0)


# ── gfx950 ──────────────────────────────────────────────────────────────────────────────────────────────────


def _gpu_wgrad_case(config, shapes, m, seed):
    """Per weight shape ``(n, k)``: ``(packs, layout, backend, returned)``, the two packs contracting M the plan's
    wgrad GEMM reads, its layout and the gradient ``gemm_fp6_impl`` returns for them."""
    torch.manual_seed(seed)
    backend = None if config.default_backend is None else config.default_backend.value
    cases = []
    for n, k in shapes:
        plan = mxfp6_linear_plan(
            m, n, k, trans_a=False, trans_b=True, config=config, device=torch.device("cuda")
        )
        a = torch.randn(m, k, device="cuda").to(BF16)
        g = torch.randn(m, n, device="cuda").to(BF16)
        a_col, a_col_s = quantize_mxfp6_dual(a, plan.packs["a_k"], plan.packs["a_m"])[2:]
        g_col, g_col_s = quantize_mxfp6_dual(g, plan.packs["g_n"], plan.packs["g_m"])[2:]
        packs = (g_col, g_col_s, a_col, a_col_s)
        returned = gemm_fp6_impl(*packs, n, k, m, BF16, GRAN, layout=plan.wgrad, default_backend=backend)
        cases.append((packs, plan.wgrad, backend, returned))
    return cases


def _expected(modes, cases, priors):
    """What each view must hold: the returned gradient where stored, the prior plus it where added."""
    return [
        returned if mode is not False else prior.clone().add_(returned)
        for mode, (_, _, _, returned), prior in zip(modes, cases, priors)
    ]


# per-buffer modes: all stored, all added, and mixed (the caller's choice per parameter, and the op's own decision)
MODES = {
    "store": (True, True, True),
    "add": (False, False, False),
    "mixed": (True, False, None),
    "mixed2": (False, None, True),
}


@requires_gfx950
@pytest.mark.parametrize("modes", MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize("config_name", GPU_CONFIGS)
def test_gpu_views_of_a_flat_buffer_are_bit_identical_to_the_returned_gradient(config_name, modes):
    """Eager: three weights' gradients written into views of one NaN-poisoned flat buffer behind a pad equal the
    returned path's bit for bit (stored) or the prior plus it (added); the pad is untouched; each store is recorded at
    the view's own address."""
    config = GPU_CONFIGS[config_name]
    cases = _gpu_wgrad_case(config, SHAPES, M, seed=11)
    flat, views = flat_views(SHAPES, pad=1 << 16)
    priors = [(torch.randn(v.shape, device="cuda") * 0.1).to(BF16) for v in views]
    for view, prior, mode in zip(views, priors, modes):
        if mode is False:
            view.copy_(prior)
    expected = _expected(modes, cases, priors)
    fresh_ownership()
    for (packs, layout, backend, _), (n, k), view, mode in zip(cases, SHAPES, views, modes):
        OP(*packs, view, n, k, M, layout, backend, mode)
    torch.cuda.synchronize()
    for index, (view, want) in enumerate(zip(views, expected)):
        assert torch.isfinite(view.float()).all() and view.abs().max() > 0, index
        assert torch.equal(view, want), index
    assert outside_views_untouched(flat, views)
    stored = {slice_of(v) for v, mode in zip(views, modes) if mode is not False}
    assert records() == stored


@requires_gfx950
@pytest.mark.parametrize("modes", MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize("config_name", GPU_CONFIGS)
def test_gpu_compiled_fullgraph_equals_eager_with_no_graph_break(config_name, modes):
    """The three calls in one region compiled with ``fullgraph=True`` (the views are inputs of the graph, aliases of
    one storage): the flat buffer after two steps is bit-identical to the eager one's, the pad untouched, the records
    are the views' own addresses, and dynamo counted no graph break."""
    config = GPU_CONFIGS[config_name]
    cases = _gpu_wgrad_case(config, SHAPES, M, seed=12)

    def region(v0, v1, v2):
        for (packs, layout, backend, _), (n, k), view, mode in zip(cases, SHAPES, (v0, v1, v2), modes):
            OP(*packs, view, n, k, M, layout, backend, mode)

    def run(fn):
        flat, views = flat_views(SHAPES, pad=1 << 16)
        for view, mode in zip(views, modes):
            if mode is False:
                view.fill_(0.125)
        fresh_ownership()
        for _ in range(2):  # the second step adds on the first one's result where the mode is an add
            fn(*views)
        torch.cuda.synchronize()
        return flat, views, records()

    eager_flat, eager_views, eager_records = run(region)
    flat, views, compiled_records = run(compiled_fullgraph(region))
    assert graph_breaks() == {}
    assert torch.equal(flat, eager_flat)
    assert outside_views_untouched(flat, views)
    stored = [mode is not False for mode in modes]
    assert eager_records == {slice_of(v) for v, s in zip(eager_views, stored) if s}
    assert compiled_records == {slice_of(v) for v, s in zip(views, stored) if s}


@requires_gfx950
@pytest.mark.parametrize("stores", [True, False], ids=["store", "add"])
def test_gpu_compiled_does_not_clone_the_buffer_behind_the_views(stores):
    """The views sit behind a pad of 2^30 elements of one flat buffer: a clone of the storage up to the end of a view
    (what a compiler does for every mutated argument of an op after the first on one storage) would exceed an eighth
    of the pad, so the second step's allocator peak must stay below it."""
    config = GPU_CONFIGS["aiter"]
    cases = _gpu_wgrad_case(config, SHAPES, M, seed=13)
    pad = 1 << 30
    flat, views = flat_views(SHAPES, pad=pad, fill=0.0 if not stores else float("nan"))

    def region(v0, v1, v2):
        for (packs, layout, backend, _), (n, k), view in zip(cases, SHAPES, (v0, v1, v2)):
            OP(*packs, view, n, k, M, layout, backend, stores)

    compiled = compiled_fullgraph(region)
    compiled(*views)  # compiles
    growth = peak_growth(lambda: compiled(*views))
    assert graph_breaks() == {}
    assert growth < pad * 2 // 8, f"peak growth {growth} bytes"
    assert outside_views_untouched(flat, views)


@requires_gfx950
def test_gpu_flux_shape_store_is_bit_identical():
    """A Flux feed-forward weight gradient (8192 tokens, 3072 x 12288) stored into an aligned view of a flat buffer."""
    config = GPU_CONFIGS["recipe"]
    shapes = [(12288, 3072)]
    cases = _gpu_wgrad_case(config, shapes, 8192, seed=14)
    flat, views = flat_views(shapes, pad=1 << 20)
    packs, layout, backend, returned = cases[0]
    fresh_ownership()
    OP(*packs, views[0], *shapes[0], 8192, layout, backend, True)
    torch.cuda.synchronize()
    assert torch.equal(views[0], returned)
    assert outside_views_untouched(flat, views)
    assert records() == {slice_of(views[0])}
