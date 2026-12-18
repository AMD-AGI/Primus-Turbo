###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``_get_dummy_wgrad``, the placeholder the fused-wgrad ops hand to autograd, under ``torch.compile``.

``gemm`` (``fuse_bgrad_accum_pattern="megatron"``) and the other fused-wgrad ops write a weight's gradient into
``weight.main_grad`` and return a dummy tensor for autograd, which is cached per ``(shape, dtype)`` on a GPU.
Dynamo traces an ``autograd.Function``'s backward as a higher-order operator, and the first call for a layout stored
into the module-level cache there: "HOP: Unsafe side effect ... Attempted to mutate ConstDictVariable" (a compiled
test passes only when earlier eager calls have filled the cache). Reading a warm cache is no better: the compiled
backward then returns the cache's own tensor, and autograd's gradient accumulation clones it (a copy of the weight's
size). Inside a compile trace the helper therefore returns a fresh, uninitialised tensor and never touches the cache.

The host tests use a small ``autograd.Function`` built like ``gemm``'s: the weight is saved, the backward adds the
weight gradient into ``weight.main_grad`` and returns ``_get_dummy_wgrad`` for autograd. They fail on the code before
the fix (cold cache: the Dynamo error; warm cache: the clone) and pass after it. The GPU test runs the real ``gemm``.
"""

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

import primus_turbo.pytorch.ops.utils as ops_utils

BF16 = torch.bfloat16


class MainGradLinear(torch.autograd.Function):
    """``x @ w.T`` whose weight gradient goes into ``w.main_grad``; autograd gets the helper's dummy for ``w``."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x @ w.t()

    @staticmethod
    def backward(ctx, grad_out):
        x, w = ctx.saved_tensors
        w.main_grad.add_(grad_out.t() @ x)
        return grad_out @ w, ops_utils._get_dummy_wgrad(w.shape, w.dtype, device=w.device)


@pytest.fixture
def empty_cache(monkeypatch):
    monkeypatch.setattr(ops_utils, "_dummy_wgrads", {})
    torch._dynamo.reset()
    yield ops_utils
    torch._dynamo.reset()


def _case(seed=0, n=64, k=32, m=8):
    gen = torch.Generator().manual_seed(seed)
    w = torch.nn.Parameter(torch.randn(n, k, generator=gen).to(BF16))
    w.main_grad = torch.zeros(n, k, dtype=BF16)
    x = torch.randn(m, k, generator=gen).to(BF16).requires_grad_(True)
    g = torch.randn(m, n, generator=gen).to(BF16)
    return x, w, g


def _forward(x, w):
    return MainGradLinear.apply(x, w)


def _backward(fn, x, w, g):
    w.grad = x.grad = None
    fn(x, w).backward(g)


def _accumulation_copies(fn, x, w, g):
    """How many ``aten::new_empty_strided`` calls (autograd's clone of a gradient it could not take) a backward made."""
    out = fn(x, w)
    w.grad = x.grad = None
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        out.backward(g)
    return sum(e.count for e in prof.key_averages() if e.key == "aten::new_empty_strided")


def test_eager_backward_caches_one_placeholder_per_layout_and_device(empty_cache):
    x, w, g = _case()
    _backward(_forward, x, w, g)
    cache = empty_cache._dummy_wgrads
    assert list(cache) == [((64, 32), BF16, torch.device("cpu"))]
    first = w.grad
    assert first.data_ptr() == cache[((64, 32), BF16, torch.device("cpu"))].data_ptr()  # taken, not cloned
    _backward(_forward, x, w, g)
    assert len(cache) == 1 and w.grad.data_ptr() == first.data_ptr()
    assert torch.equal(w.main_grad, 2 * torch.mm(g.t(), x.detach()))


def test_the_cache_key_carries_the_device(empty_cache):
    cpu = empty_cache._get_dummy_wgrad((4, 4), BF16, device="cpu")
    meta = empty_cache._get_dummy_wgrad((4, 4), BF16, device="meta")
    assert cpu.device.type == "cpu" and meta.device.type == "meta" and len(empty_cache._dummy_wgrads) == 2


def test_a_device_given_as_a_string_or_as_an_object_shares_one_buffer(empty_cache):
    first = empty_cache._get_dummy_wgrad((4, 4), BF16, device="cpu")
    assert (
        empty_cache._get_dummy_wgrad((4, 4), BF16, device=torch.device("cpu")).data_ptr() == first.data_ptr()
    )
    assert list(empty_cache._dummy_wgrads) == [((4, 4), BF16, torch.device("cpu"))]


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_compiled_backward_with_a_cold_cache_compiles_and_leaves_the_cache_alone(empty_cache, backend):
    x, w, g = _case()
    fn = torch.compile(_forward, backend=backend, fullgraph=True)
    _backward(fn, x, w, g)  # compiles: the Dynamo error before the fix
    assert empty_cache._dummy_wgrads == {}  # nothing stored from inside the trace
    assert w.grad is not None and w.grad.shape == w.shape and w.grad.dtype == w.dtype  # a real tensor
    assert torch.equal(w.main_grad, torch.mm(g.t(), x.detach()))
    if backend == "inductor":
        _backward(fn, x, w, g)
        assert _accumulation_copies(fn, x, w, g) == 0


def test_compiled_backward_with_a_warm_cache_does_not_hand_back_the_cached_tensor(empty_cache):
    """The clone the cache hit costs under Inductor: the compiled backward returns the cache's own object."""
    x, w, g = _case()
    cached = empty_cache._get_dummy_wgrad(
        w.shape, w.dtype, device="cpu"
    )  # filled eagerly, as a first eager call would
    cache = dict(empty_cache._dummy_wgrads)
    fn = torch.compile(_forward, backend="inductor", fullgraph=True)
    _backward(fn, x, w, g)
    _backward(fn, x, w, g)
    assert empty_cache._dummy_wgrads == cache and w.grad.data_ptr() != cached.data_ptr()
    assert torch.equal(w.main_grad, 2 * torch.mm(g.t(), x.detach()))  # the two backward calls above
    assert _accumulation_copies(fn, x, w, g) == 0


def test_zero_under_compile_is_zeros_and_leaves_the_cache_alone(empty_cache):
    @torch.compile(backend="eager", fullgraph=True)
    def fn(a):
        return a + ops_utils._get_dummy_wgrad((4, 4), torch.float32, zero=True, device="cpu")

    assert torch.equal(fn(torch.ones(4, 4)), torch.ones(4, 4))
    assert empty_cache._dummy_wgrads == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gemm_megatron_eager_path_still_hands_autograd_the_cached_dummy(empty_cache):
    """The eager path of main's ``gemm`` is unchanged: one cached dummy per layout, taken by autograd, and the weight
    gradient accumulated in ``main_grad``."""
    from primus_turbo.pytorch.ops import gemm

    w = torch.nn.Parameter(torch.randn(256, 128, device="cuda", dtype=BF16))
    w.main_grad = torch.zeros_like(w)
    w.grad_added_to_main_grad = False
    x = torch.randn(64, 128, device="cuda", dtype=BF16, requires_grad=True)
    g = torch.randn(64, 256, device="cuda", dtype=BF16)
    gemm(x, w, trans_b=True, fuse_bgrad_accum_pattern="megatron").backward(g)
    assert w.grad_added_to_main_grad
    first = w.grad
    assert (
        first.data_ptr()
        == empty_cache._dummy_wgrads[
            ((256, 128), BF16, torch.device("cuda", torch.cuda.current_device()))
        ].data_ptr()
    )
    reference = (g.float().t() @ x.detach().float()).to(BF16)
    torch.testing.assert_close(w.main_grad, reference, rtol=2e-2, atol=2e-2)
