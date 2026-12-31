###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""linear_fp8: the tensorwise FP8 linear as one keepable operator.

Checked against the same public calls made by hand (``quantize_fp8`` and the ``gemm_fp8_impl`` operator, bitwise), in
both backward layouts (``gemm_fp8``'s NT and NN / TN, forced through its layout helper whatever the device) and in each
combination a caller can ask for (``backward_layouts``); against ``gemm_fp8`` + bias under autograd (output and every
gradient bitwise, both layouts); against a high-precision linear (close); with stored scales (equal to the dynamic
ones: the dynamic result; others: the calls by hand) and plain-op backward casts; frozen inputs; ``torch.compile`` (one
graph, bitwise equal to eager, and its cache keeps the default layouts of different devices apart); the operator's fake;
selective activation checkpointing, eager and around a compiled call; and the input checks.
"""

import importlib

import pytest
import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import gemm_fp8_impl
from primus_turbo.pytorch.ops import (
    LINEAR_FP8_KEPT_OPS,
    gemm_fp8,
    linear_fp8,
    quantize_fp8,
)
from primus_turbo.pytorch.ops.utils import _get_fp8_dtype

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

TW = ScalingGranularity.TENSORWISE
B, S, K, N = 2, 128, 512, 768
_gemm_fp8_module = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp8")


@pytest.fixture(params=[False, True], ids=["nn_tn", "nt"])
def nt_bwd(request, monkeypatch):
    """The backward layout of ``gemm_fp8`` and so of ``linear_fp8``, forced through ``gemm_fp8``'s helper: NT GEMMs
    against transposed FP8 operands (gfx950's choice) or NN and TN (gfx942's)."""
    monkeypatch.setattr(
        _gemm_fp8_module, "_deter_use_nt_layout_gemm_in_bwd", lambda trans_a, trans_b: request.param
    )
    return request.param


def _inputs(dtype=torch.bfloat16, bias=True, shape=(B, S, K), seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32).to(dtype).requires_grad_()
    w = (torch.randn(N, shape[-1], generator=g, device="cuda") / shape[-1] ** 0.5).to(dtype).requires_grad_()
    b = (torch.randn(N, generator=g, device="cuda") * 0.1).to(dtype).requires_grad_() if bias else None
    grad = torch.randn(*shape[:-1], N, generator=g, device="cuda").to(dtype)
    return x, w, b, grad


def _stored_scales(x, w, grad, which, fmt):
    """Scales a delayed-scaling caller would have stored: from an amax a little off the current one, so the stored
    cast differs from the dynamic one (and the input's saturates)."""
    fwd, bwd = (float8_e4m3, float8_e5m2) if fmt == Format.HYBRID else (float8_e4m3, float8_e4m3)

    def scale(t, dtype, factor):
        return (torch.finfo(dtype).max / (t.detach().abs().amax().float() * factor)).reshape(())

    stored = [scale(x, fwd, 0.8), scale(w, fwd, 1.25), scale(grad, bwd, 1.1)]
    return tuple(s if name in which else None for s, name in zip(stored, ("x", "w", "g")))


def _cast(t, dtype, scale, plain=False):
    t2 = t.reshape(-1, t.shape[-1])
    if scale is None:
        return quantize_fp8(t2, dtype, TW)
    if plain:
        fmax = torch.finfo(dtype).max
        return (t2.float() * scale).clamp(-fmax, fmax).to(dtype).contiguous(), torch.reciprocal(scale)
    return quantize_fp8(t2, dtype, TW, scale=scale)


def _reference(x, w, b, grad, nt, fmt=Format.E4M3, scales=(None, None, None), plain=False):
    """The linear by hand from the same public calls, in the NT or NN / TN backward layout (``nt``: one bool, or one
    each for the input and the weight gradient): (out, grad_x, grad_w, grad_b)."""
    nt_x, nt_w = nt if isinstance(nt, tuple) else (nt, nt)
    fwd, bwd = (
        (float8_e4m3, float8_e5m2)
        if fmt == Format.HYBRID
        else {
            Format.E4M3: (float8_e4m3, float8_e4m3),
            Format.E5M2: (float8_e5m2, float8_e5m2),
        }[fmt]
    )
    sx, sw, sg = scales
    opts = dict(granularity=TW.value, default_backend=BackendType.HIPBLASLT.value)
    x, w = x.detach(), w.detach()
    xq, xs = _cast(x, fwd, sx)
    wq, ws = _cast(w, fwd, sw)
    out = gemm_fp8_impl(xq, xs, False, wq, ws, True, x.dtype, False, **opts).reshape(*x.shape[:-1], N)
    if b is not None:
        out = out + b.detach()
    gq, gs = _cast(grad.contiguous(), bwd, sg, plain)
    wq, ws = _cast(w, fwd, sw, plain)
    xq, xs = _cast(x, fwd, sx, plain)
    if nt_x:
        gx = gemm_fp8_impl(gq, gs, False, wq.t().contiguous(), ws, True, x.dtype, False, **opts)
    else:
        gx = gemm_fp8_impl(gq, gs, False, wq, ws, False, x.dtype, False, **opts)
    if nt_w:
        xt, gt = xq.t().contiguous(), gq.t().contiguous()
        gw = gemm_fp8_impl(xt, xs, False, gt, gs, True, x.dtype, True, **opts)
    else:
        gw = gemm_fp8_impl(xq, xs, True, gq, gs, False, x.dtype, True, **opts)
        # the same GEMM written as g^T @ x, as a linear of its own may call it
        assert torch.equal(gw, gemm_fp8_impl(gq, gs, True, xq, xs, False, x.dtype, False, **opts))
    gb = None if b is None else grad.sum_to_size(b.shape)
    return out, gx.reshape(x.shape), gw, gb


def _run(fn, x, w, b, grad, **kw):
    for t in (x, w, b):
        if t is not None:
            t.grad = None
    out = fn(x, w, b, **kw)
    out.backward(grad)
    return out.detach(), x.grad, w.grad, None if b is None else b.grad


def _equal(got, want):
    for g, r in zip(got, want):
        if r is None:
            assert g is None
        else:
            assert g.dtype == r.dtype and g.shape == r.shape
            assert torch.equal(g, r)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID], ids=["e4m3", "hybrid"])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_dynamic_scales_match_the_calls_by_hand(dtype, fmt, bias, nt_bwd):
    x, w, b, grad = _inputs(dtype, bias)
    got = _run(linear_fp8, x, w, b, grad, config=Float8QuantConfig(format=fmt))
    _equal(got, _reference(x, w, b, grad, nt_bwd, fmt))


@pytest.mark.parametrize("which", ["xw", "xwg", "g"])
@pytest.mark.parametrize("plain", [False, True], ids=["turbo_cast", "plain_cast"])
def test_stored_scales_match_the_calls_by_hand(which, plain, nt_bwd):
    fmt = Format.HYBRID
    x, w, b, grad = _inputs()
    scales = _stored_scales(x, w, grad, which, fmt)
    kw = dict(config=Float8QuantConfig(format=fmt), scales=scales, plain_scaled_casts=plain)
    got = _run(linear_fp8, x, w, b, grad, **kw)
    _equal(got, _reference(x, w, b, grad, nt_bwd, fmt, scales, plain))


LAYOUTS = [("nn", "tn"), ("nn", "nt"), ("nt", "tn"), ("nt", "nt")]


@pytest.mark.parametrize("layouts", LAYOUTS, ids="-".join)
@pytest.mark.parametrize(
    "which,plain", [("", False), ("xwg", False), ("xwg", True)], ids=["dynamic", "turbo_cast", "plain_cast"]
)
def test_backward_layouts_are_the_callers(layouts, which, plain, nt_bwd, monkeypatch):
    """``backward_layouts`` picks the input- and the weight-gradient GEMM's layout, each on its own and whatever the
    device's choice (``nt_bwd``): the GEMMs run in those layouts, and the gradients are bitwise those of the calls by
    hand."""
    import primus_turbo.pytorch.kernels.gemm.linear_fp8_impl as impl

    fmt = Format.HYBRID
    x, w, b, grad = _inputs()
    scales = _stored_scales(x, w, grad, which, fmt)
    nt = tuple(layout == "nt" for layout in layouts)
    want = _reference(x, w, b, grad, nt, fmt, scales, plain)

    seen = []
    real = impl.gemm_fp8_impl

    def spy(a, a_s, trans_a, b_, b_s, trans_b, *rest, **k):
        seen.append((trans_a, trans_b))
        return real(a, a_s, trans_a, b_, b_s, trans_b, *rest, **k)

    monkeypatch.setattr(impl, "gemm_fp8_impl", spy)
    kw = dict(config=Float8QuantConfig(format=fmt), scales=scales, plain_scaled_casts=plain)
    got = _run(linear_fp8, x, w, b, grad, backward_layouts=layouts, **kw)
    flags = {"nn": (False, False), "nt": (False, True), "tn": (True, False)}
    assert seen == [(False, True), flags[layouts[0]], flags[layouts[1]]]
    _equal(got, want)


def _gemm_fp8_and_bias(x, w, b, config):
    """``gemm_fp8`` followed by the bias, under autograd: the unfused linear."""
    out = gemm_fp8(x.reshape(-1, x.shape[-1]), w, trans_b=True, out_dtype=x.dtype, config=config)
    out = out.reshape(*x.shape[:-1], w.shape[0])
    return out if b is None else out + b


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.E5M2, Format.HYBRID], ids=["e4m3", "e5m2", "hybrid"])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("x_shape", [(B * S, K), (B, S, K)], ids=["2d", "3d"])
def test_matches_gemm_fp8_and_the_bias_under_autograd(dtype, fmt, bias, x_shape, nt_bwd):
    """The output and every gradient bitwise those of ``gemm_fp8`` + bias, an implementation of its own (an
    autograd function that saves FP8 operands) that picks its backward layout with the same helper."""
    x, w, b, grad = _inputs(dtype, bias, shape=x_shape)
    config = Float8QuantConfig(format=fmt)
    got = _run(linear_fp8, x, w, b, grad, config=config)
    want = _run(_gemm_fp8_and_bias, x, w, b, grad, config=config)
    _equal(got, want)


def _dynamic_scale(t, dtype):
    """The scale a dynamic tensorwise cast measures: fp8_max / max(amax, 1e-12), in float32."""
    amax = t.detach().abs().amax().float().clamp_min(1e-12)
    return (torch.tensor(torch.finfo(dtype).max, dtype=torch.float32, device=t.device) / amax).reshape(())


@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID], ids=["e4m3", "hybrid"])
@pytest.mark.parametrize("plain", [False, True], ids=["turbo_cast", "plain_cast"])
def test_stored_scales_equal_to_the_dynamic_ones_give_the_dynamic_result(fmt, plain):
    """Stored scales that are the ones the dynamic casts measure give the dynamic linear's output and gradients,
    bitwise, and so those of ``gemm_fp8`` + bias."""
    x, w, b, grad = _inputs()
    config = Float8QuantConfig(format=fmt)
    fwd, bwd = _get_fp8_dtype(fmt, True), _get_fp8_dtype(fmt, False)
    scales = (_dynamic_scale(x, fwd), _dynamic_scale(w, fwd), _dynamic_scale(grad, bwd))
    want = _run(linear_fp8, x, w, b, grad, config=config)
    got = _run(linear_fp8, x, w, b, grad, config=config, scales=scales, plain_scaled_casts=plain)
    _equal(got, want)
    _equal(want, _run(_gemm_fp8_and_bias, x, w, b, grad, config=config))


def test_plain_scaled_casts_give_the_same_bytes():
    """The backward's plain-op cast and quantize_fp8(scale=) agree on every byte, saturated values included."""
    x, w, _, grad = _inputs()
    for t, dtype in ((x.detach(), float8_e4m3), (grad, float8_e5m2)):
        scale = (torch.finfo(dtype).max / (t.abs().amax().float() * 0.5)).reshape(
            ()
        )  # half the values saturate
        a = _cast(t, dtype, scale)
        p = _cast(t, dtype, scale, plain=True)
        assert torch.equal(a[0].view(torch.uint8), p[0].view(torch.uint8))
        assert torch.equal(a[1], p[1])


def test_forward_matches_gemm_fp8_and_the_bias():
    x, w, b, _ = _inputs()
    cfg = Float8QuantConfig(format=Format.HYBRID)
    want = gemm_fp8(x.detach().reshape(-1, K), w.detach(), trans_b=True, out_dtype=x.dtype, config=cfg)
    want = want.reshape(B, S, N) + b.detach()
    assert torch.equal(linear_fp8(x.detach(), w.detach(), b.detach(), cfg), want)


def test_close_to_the_high_precision_linear():
    x, w, b, grad = _inputs()
    got = _run(linear_fp8, x, w, b, grad, config=Float8QuantConfig(format=Format.HYBRID))
    want = _run(F.linear, x, w, b, grad)
    for g, r in zip(got, want):
        cos = F.cosine_similarity(g.float().flatten(), r.float().flatten(), dim=0)
        assert cos > 0.99, cos


def test_two_d_input_matches_three_d():
    x, w, b, grad = _inputs()
    got3 = _run(linear_fp8, x, w, b, grad)
    x2 = x.detach().reshape(B * S, K).requires_grad_()
    got2 = _run(linear_fp8, x2, w, b, grad.reshape(B * S, N))
    assert torch.equal(got3[0].reshape(B * S, N), got2[0])
    assert torch.equal(got3[1].reshape(B * S, K), got2[1])
    assert torch.equal(got3[2], got2[2]) and torch.equal(got3[3], got2[3])


@pytest.mark.parametrize("frozen", ["x", "weight", "bias"])
def test_frozen_inputs_get_no_gradient_and_the_others_are_unchanged(frozen):
    x, w, b, grad = _inputs()
    want = _run(linear_fp8, x, w, b, grad)
    t = {"x": x, "weight": w, "bias": b}[frozen]
    t.requires_grad_(False)
    got = _run(linear_fp8, x, w, b, grad)
    for name, g, r in zip(("out", "x", "weight", "bias"), got, want):
        if name == frozen:
            assert g is None
        else:
            assert torch.equal(g, r)


def test_default_backend_comes_from_the_config(monkeypatch):
    import primus_turbo.pytorch.kernels.gemm.linear_fp8_impl as impl

    seen = []
    real = impl.gemm_fp8_impl

    def spy(*a, **k):
        seen.append(k["default_backend"])
        return real(*a, **k)

    monkeypatch.setattr(impl, "gemm_fp8_impl", spy)
    x, w, b, grad = _inputs()
    _run(linear_fp8, x, w, b, grad, config=Float8QuantConfig(default_backend=BackendType.TRITON))
    assert seen == [BackendType.TRITON.value] * 3
    seen.clear()
    _run(linear_fp8, x, w, b, grad)
    assert seen == [BackendType.HIPBLASLT.value] * 3


@pytest.mark.parametrize("x_shape", [(B * S, K), (B, S, K)])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("scaled", [False, True], ids=["dynamic", "scaled"])
def test_operator_fake(x_shape, bias, scaled):
    """linear_fp8_impl's schema and autograd registration are valid, and its fake (shape, dtype, strides) agrees with
    the operator. Dynamic shapes are not checked here (``test_aot_dispatch_dynamic`` is left out)."""
    x, w, b, grad = _inputs(bias=bias, shape=x_shape)
    sx, sw, sg = _stored_scales(x, w, grad, "xwg" if scaled else "", Format.HYBRID)
    layouts = (True, False) if scaled else (False, True)
    args = (x, w, b, sx, sw, sg, float8_e4m3, float8_e5m2, BackendType.HIPBLASLT.value, False, *layouts)
    torch.library.opcheck(
        torch.ops.primus_turbo.linear_fp8_impl.default,
        args,
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )


@pytest.mark.parametrize("scaled", [False, True], ids=["dynamic", "scaled"])
@pytest.mark.parametrize("plain", [False, True], ids=["turbo_cast", "plain_cast"])
@pytest.mark.parametrize("layouts", [None, ("nt", "tn")], ids=["device_layouts", "nt-tn"])
def test_torch_compile_matches_eager(scaled, plain, layouts, nt_bwd):
    """fullgraph compile, one graph; the output and the input and weight gradients bitwise equal to eager, the bias
    gradient (an Inductor reduction in the compiled backward) to rounding.

    Compiled with ``emulate_precision_casts``: otherwise Inductor computes the GELU backward fused with its consumers
    (the bias sum and, with ``plain_scaled_casts``, the gradient's cast) in fp32, without eager's bf16 rounding
    between them, and the compiled gradients are those of a different computation."""
    x, w, b, grad = _inputs()
    scales = _stored_scales(x, w, grad, "xwg" if scaled else "", Format.HYBRID)
    kw = dict(config=Float8QuantConfig(format=Format.HYBRID), scales=scales, plain_scaled_casts=plain)
    kw["backward_layouts"] = layouts

    def fn(x, w, b):
        return F.gelu(linear_fp8(x, w, b, **kw))

    torch._dynamo.reset()
    explained = torch._dynamo.explain(fn)(x, w, b)
    assert explained.graph_break_count == 0 and explained.graph_count == 1
    eager = _run(lambda x, w, b: fn(x, w, b), x, w, b, grad)
    torch._dynamo.reset()
    with inductor_config.patch(emulate_precision_casts=True):
        compiled = _run(torch.compile(fn, fullgraph=True), x, w, b, grad)
    for e, c in zip(eager[:3], compiled[:3]):
        assert torch.equal(e, c)
    torch.testing.assert_close(compiled[3], eager[3], rtol=1e-2, atol=1e-2)


class _GemmLayouts(TorchDispatchMode):
    """Records the layout of every FP8 GEMM that runs, eager or called by a compiled graph."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.name() == "primus_turbo::gemm_fp8_impl":
            self.seen.append(("T" if args[2] else "N") + ("T" if args[5] else "N"))
        return func(*args, **(kwargs or {}))


def test_compile_cache_does_not_mix_the_default_layouts(monkeypatch, tmp_path):
    """The default layouts are arguments of the operator: a graph compiled under one device's default, cached on disk
    with its backward, is not reused under the other's. Checked on the layouts that run, since on some devices both
    give the same bits."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    x, w, b, grad = _inputs()

    def fn(x, w, b):
        return F.gelu(linear_fp8(x, w, b))

    for nt in (True, False):
        monkeypatch.setattr(
            _gemm_fp8_module, "_deter_use_nt_layout_gemm_in_bwd", lambda trans_a, trans_b, nt=nt: nt
        )
        torch._dynamo.reset()
        out = torch.compile(fn, fullgraph=True)(x, w, b)
        with _GemmLayouts() as gemms:
            out.backward(grad)
        assert sorted(gemms.seen) == (["NT", "NT"] if nt else ["NN", "TN"])


def _forward_gemms(monkeypatch):
    """Counts the forward GEMMs where they run (the operator's implementation): the forward is the only
    (trans_a=False, trans_b=True) call against the [N, K] FP8 weight; the backward's NT GEMMs take transposed
    operands."""
    import primus_turbo.pytorch.kernels.gemm.linear_fp8_impl as impl

    calls = []
    real = impl.gemm_fp8_impl

    def counting(a, a_s, trans_a, b, b_s, trans_b, *rest, **k):
        if not trans_a and trans_b and tuple(b.shape) == (N, K):
            calls.append(1)
        return real(a, a_s, trans_a, b, b_s, trans_b, *rest, **k)

    monkeypatch.setattr(impl, "gemm_fp8_impl", counting)
    return calls


def _policy(keep):
    from torch.utils.checkpoint import CheckpointPolicy

    kept = {getattr(torch.ops.primus_turbo, n.split("::")[1]).default for n in LINEAR_FP8_KEPT_OPS}

    def fn(ctx, op, *a, **k):
        return CheckpointPolicy.MUST_SAVE if keep and op in kept else CheckpointPolicy.PREFER_RECOMPUTE

    return fn


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("scaled", [False, True], ids=["dynamic", "scaled"])
def test_kept_linear_is_not_recomputed_under_selective_checkpointing(monkeypatch, compiled, scaled):
    """With LINEAR_FP8_KEPT_OPS in a selective-checkpoint policy, the backward's recompute runs no forward GEMM;
    without it, the GEMM runs again. The gradients are bitwise those of the eager operator without checkpointing.
    ``compiled``: an eager policy around a compiled call, as a compiled transformer block under activation
    checkpointing."""
    from torch._dynamo.testing import CompileCounterWithBackend
    from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

    assert LINEAR_FP8_KEPT_OPS == ("primus_turbo::linear_fp8_impl",)
    x, w, b, grad = _inputs()
    scales = _stored_scales(x, w, grad, "xwg" if scaled else "", Format.HYBRID)
    kw = dict(config=Float8QuantConfig(format=Format.HYBRID), scales=scales)

    def fn(x, w, b):
        return F.gelu(linear_fp8(x, w, b, **kw))

    want = _run(fn, x, w, b, grad)
    calls = _forward_gemms(monkeypatch)
    for keep in (True, False):
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        body = torch.compile(fn, backend=counter, fullgraph=True) if compiled else fn
        calls.clear()

        def checkpointed(x, w, b, body=body, keep=keep):
            return checkpoint(
                body,
                x,
                w,
                b,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(_policy(keep)),
            )

        with inductor_config.patch(emulate_precision_casts=True):  # as in test_torch_compile_matches_eager
            got = _run(checkpointed, x, w, b, grad)
        if compiled:
            assert counter.frame_count == 1, "the call under the checkpoint did not run compiled"
        assert len(calls) == (1 if keep else 2), f"keep={keep}: {len(calls)} forward GEMMs"
        for g, r in zip(got[1:3], want[1:3]):
            assert torch.equal(g, r)
        torch.testing.assert_close(got[3], want[3], rtol=1e-2, atol=1e-2)


class _Sub(torch.Tensor):
    pass


@pytest.mark.parametrize(
    "case,match",
    [
        ("rowwise", "TENSORWISE granularity"),
        ("x_fp32", "bfloat16 or float16"),
        ("weight_dtype", "x's dtype"),
        ("bias_shape", "bias must be"),
        ("k_mismatch", r"expected x \[..., K\]"),
        ("x_1d", r"expected x \[..., K\]"),
        ("scale_fp16", "scale_x must be None or a one-element float32"),
        ("scale_two", "scale_w must be None or a one-element float32"),
        ("scale_cpu", "scale_grad must be None or a one-element float32"),
        ("scales_len", r"scales must be \(scale_x, scale_w, scale_grad\)"),
        ("subclass", "not a plain tensor"),
        ("layouts_swapped", "backward_layouts must be None or"),
        ("layouts_one", "backward_layouts must be None or"),
        ("layouts_string", "backward_layouts must be None or"),
    ],
)
def test_refusals_raise_before_any_kernel(case, match, monkeypatch):
    import primus_turbo.pytorch.kernels.gemm.linear_fp8_impl as impl

    def boom(*a, **k):
        raise AssertionError("a kernel ran")

    x, w, b, _ = (t.detach() if t is not None else None for t in _inputs())
    one = torch.ones((), device="cuda")
    kw = {}
    if case == "rowwise":
        kw["config"] = Float8QuantConfig(granularity=ScalingGranularity.ROWWISE)
    elif case == "x_fp32":
        x, w, b = x.float(), w.float(), b.float()
    elif case == "weight_dtype":
        w = w.half()
    elif case == "bias_shape":
        b = b[:-1]
    elif case == "k_mismatch":
        w = w[:, :-16]
    elif case == "x_1d":
        x = x[0, 0]
    elif case == "scale_fp16":
        kw["scales"] = (one.half(), None, None)
    elif case == "scale_two":
        kw["scales"] = (None, torch.ones(2, device="cuda"), None)
    elif case == "scale_cpu":
        kw["scales"] = (None, None, torch.ones(()))
    elif case == "scales_len":
        kw["scales"] = (one, one)
    elif case == "subclass":
        w = w.as_subclass(_Sub)
    elif case == "layouts_swapped":
        kw["backward_layouts"] = ("tn", "nn")
    elif case == "layouts_one":
        kw["backward_layouts"] = ("nt",)
    elif case == "layouts_string":
        kw["backward_layouts"] = "nt"
    monkeypatch.setattr(impl, "gemm_fp8_impl", boom)
    monkeypatch.setattr(impl, "quantize_fp8", boom)
    with pytest.raises(ValueError, match=match):
        linear_fp8(x, w, b, **kw)


def test_zero_k_is_refused():
    x = torch.empty(4, 0, device="cuda", dtype=torch.bfloat16)
    w = torch.empty(N, 0, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="K = 0"):
        linear_fp8(x, w)
