###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Batch-invariant FP32 GEMM (``gemm(..., batch_invariant=True, precision=...)``): float32-class
accuracy, rows independent of the batch, determinism, the transposes and the gradients.

Shapes are MoE routers (``scores = hidden @ router_weight.T``, weight stored [E, K], so B is a
K-contiguous view: ``trans_b=True``) and dense FP32 GEMMs. Accuracy is measured per element as
``|c - exact| / (|A| @ |B|)`` against a float64 reference: the error in units of the dot product's
float32 scale. Float32 class means a median at most 3e-8 and a maximum at most 1e-6 there."""

import pytest
import torch

from primus_turbo.pytorch.ops import gemm
from primus_turbo.triton.gemm.gemm_fp32_batch_invariant_kernel import M_BUCKETS

DEVICE = "cuda"
PRECISIONS = ["ieee", "bf16x6", "bf16x3", "bf16"]
FP32_ACCURATE = ("ieee", "bf16x6")
FP32_MEDIAN, FP32_MAX = 3e-8, 1e-6
# (name, K, N, top-k) of public MoE router configs
ROUTERS = [("deepseek-v3", 7168, 256, 8), ("qwen3-235b-a22b", 4096, 128, 8), ("gpt-oss-120b", 2880, 128, 4)]
DENSE = [("square-2048", 2048, 2048, 2048)]


def _inputs(m, k, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(m, k, generator=g)
    w = torch.randn(n, k, generator=g) * k**-0.5  # a weight [N, K]
    return a.to(DEVICE), w.to(DEVICE)


def _normalized_error(c, a, b):
    ref = a.double() @ b.double()
    scale = a.double().abs() @ b.double().abs()
    return (c.double() - ref).abs() / scale.clamp_min(torch.finfo(torch.float64).tiny)


def _bi(a, w, precision, **kw):
    return gemm(a, w, trans_b=True, batch_invariant=True, precision=precision, **kw)


CASES = [(name, m, k, n) for name, k, n, _ in ROUTERS for m in (16, 4096)] + [
    (n, m, k, nn) for n, m, k, nn in DENSE
]


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("name, m, k, n", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_accuracy(precision, name, m, k, n):
    a, w = _inputs(m, k, n, seed=1)
    err = _normalized_error(_bi(a, w, precision), a, w.t())
    median, worst = float(err.median()), float(err.max())
    if precision in FP32_ACCURATE:
        assert median <= FP32_MEDIAN and worst <= FP32_MAX, (
            f"{precision}: median {median:.2e}, max {worst:.2e}"
        )
    else:
        # Guards the bound itself: a mode below float32 accuracy must measure as such.
        assert median > FP32_MEDIAN, f"{precision} measured float32 accurate (median {median:.2e})"


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("k, n", [(7168, 256), (2048, 2048)], ids=["router", "dense"])
def test_rows_do_not_depend_on_the_batch(precision, k, n):
    """A row's bits are the same in a batch of any size, across every tile bucket of M."""
    sizes = [1, 7, M_BUCKETS[0] + 1, M_BUCKETS[1] + 3, M_BUCKETS[2] + 5]
    a, w = _inputs(max(sizes), k, n, seed=2)
    full = _bi(a, w, precision)
    for m in sizes[:-1]:
        for offset in (0, max(sizes) - m):
            part = _bi(a[offset : offset + m], w, precision)
            assert torch.equal(part, full[offset : offset + m]), f"M={m} offset={offset} changes the bits"


@pytest.mark.parametrize("precision", PRECISIONS)
def test_deterministic(precision):
    a, w = _inputs(4096, 4096, 512, seed=3)
    first = _bi(a, w, precision)
    for _ in range(3):
        assert torch.equal(_bi(a, w, precision), first)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
def test_transposes_match_explicit_layouts(precision, trans_a, trans_b):
    """Operand layouts are strides only: the same bits as contiguous [M, K] @ [K, N]."""
    a, w = _inputs(300, 1024, 384, seed=4)
    b = w.t().contiguous()  # [K, N]
    want = gemm(a, b, batch_invariant=True, precision=precision)
    a_in = a.t().contiguous() if trans_a else a
    b_in = w if trans_b else b
    got = gemm(a_in, b_in, trans_a=trans_a, trans_b=trans_b, batch_invariant=True, precision=precision)
    assert torch.equal(got, want)


@pytest.mark.parametrize("precision", FP32_ACCURATE)
@pytest.mark.parametrize("trans_a", [False, True])
@pytest.mark.parametrize("trans_b", [False, True])
def test_backward(precision, trans_a, trans_b):
    """Gradients run the same kernel: float32 accurate against float64, and deterministic."""
    m, k, n = 512, 2048, 256
    a, w = _inputs(m, k, n, seed=5)
    a_in = (a.t().contiguous() if trans_a else a).requires_grad_()
    b_in = (w if trans_b else w.t().contiguous()).requires_grad_()
    dout = torch.randn(m, n, generator=torch.Generator().manual_seed(6)).to(DEVICE)

    def grads():
        out = gemm(a_in, b_in, trans_a=trans_a, trans_b=trans_b, batch_invariant=True, precision=precision)
        return torch.autograd.grad(out, (a_in, b_in), dout)

    ga, gb = grads()
    a64, b64 = a_in.detach().double().requires_grad_(), b_in.detach().double().requires_grad_()
    out64 = (a64.t() if trans_a else a64) @ (b64.t() if trans_b else b64)
    ra, rb = torch.autograd.grad(out64, (a64, b64), dout.double())
    for name, g, r in (("dA", ga, ra), ("dB", gb, rb)):
        assert g.shape == r.shape and g.dtype == torch.float32
        rel = float((g.double() - r).norm() / r.norm())
        assert rel < 1e-6, f"{name} relative error {rel:.2e}"
    ga2, gb2 = grads()
    assert torch.equal(ga, ga2) and torch.equal(gb, gb2), "gradients not deterministic"


@pytest.mark.parametrize("precision", FP32_ACCURATE)
@pytest.mark.parametrize("name, k, n, top_k", ROUTERS, ids=[r[0] for r in ROUTERS])
def test_routing_matches_exact(precision, name, k, n, top_k):
    """Float32-class router scores pick the same top-k experts as exact scores."""
    a, w = _inputs(4096, k, n, seed=7)
    scores = _bi(a, w, precision)
    ref = (a.double() @ w.double().t()).float()
    got = scores.topk(top_k, dim=-1).indices.sort(dim=-1).values
    want = ref.topk(top_k, dim=-1).indices.sort(dim=-1).values
    assert int((got != want).any(dim=-1).sum()) == 0


def test_default_precision_is_ieee():
    a, w = _inputs(64, 512, 128, seed=8)
    assert torch.equal(gemm(a, w, trans_b=True, batch_invariant=True), _bi(a, w, "ieee"))


def test_rejects_unsupported_calls():
    a, w = _inputs(16, 64, 32, seed=9)
    with pytest.raises(ValueError, match="float32"):
        gemm(a.bfloat16(), w.bfloat16(), trans_b=True, batch_invariant=True)
    with pytest.raises(ValueError, match="precision must be one of"):
        _bi(a, w, "tf32x3")
    with pytest.raises(ValueError, match="out_dtype"):
        _bi(a, w, "ieee", out_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="only with batch_invariant"):
        gemm(a.bfloat16(), w.bfloat16(), trans_b=True, precision="ieee")
