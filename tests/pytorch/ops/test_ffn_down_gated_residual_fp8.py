###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ffn_down_gated_residual with ``config=``: the FP8 mode, on the tensorwise FP8 GEMMs of ``linear_fp8``.

Checked against the unfused FP8 block, ``linear_fp8`` followed by the gated residual, in both backward layouts
(``gemm_fp8``'s NT and NN / TN, forced through its layout helper), at the default shape and at one with S not a
multiple of 32 or 16 and a larger non-power-of-two F, for one to five batch elements: the output, the input gradient
and the residual gradient bitwise, the bias gradient to rounding, and with one batch element and a unit gate the weight
gradient bitwise. The weight and gate gradients come from per-batch FP8 products of the output gradient (not of
gate * output gradient, as in the unfused block), so they are checked against an fp64 reference. Also: the input
gradient in a layout the caller asks for (``input_grad_layout``), bitwise that of ``linear_fp8`` in it; the backward
runs only the GEMMs the needed gradients ask for, the operators' fakes, ``torch.compile`` (one graph, bitwise equal to
eager), selective activation checkpointing (the kept operator's GEMM is not recomputed), what the backward saves, the
backend from the config, and the input checks.
"""

import importlib
import sys

import pytest
import torch
import torch.nn.functional as F

import primus_turbo.pytorch.ops.gated_residual as ops_mod
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.ops import (
    FFN_DOWN_GATED_RESIDUAL_KEPT_OPS,
    ffn_down_gated_residual,
    linear_fp8,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

S, Fd, D = 256, 512, 384
NAMES = ("a", "weight", "bias", "resid", "gate")
_gemm_fp8_module = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp8")


@pytest.fixture(params=[False, True], ids=["nn_tn", "nt"])
def nt_bwd(request, monkeypatch):
    """The backward layout of ``gemm_fp8``, and so of ``linear_fp8`` and of this operator, forced through
    ``gemm_fp8``'s helper: NT GEMMs against transposed FP8 operands (gfx950's choice) or NN and TN (gfx942's)."""
    monkeypatch.setattr(
        _gemm_fp8_module, "_deter_use_nt_layout_gemm_in_bwd", lambda trans_a, trans_b: request.param
    )
    return request.param


def _inputs(B=3, bias=True, seed=0, shape=(S, Fd, D)):
    S_, F_, D_ = shape
    g = torch.Generator(device="cuda").manual_seed(seed)

    def mk(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    a = mk(B, S_, F_)
    w = mk(D_, F_, scale=F_**-0.5)
    b = mk(D_, scale=0.1) if bias else None
    resid = mk(B, S_, D_)
    gate = mk(B, 1, D_, dtype=torch.float32)
    grad = mk(B, S_, D_)
    return (a, w, b, resid, gate), grad


def _unfused(a, w, b, resid, gate, config=None, layouts=None):
    y = linear_fp8(a, w, b, config, backward_layouts=layouts)
    return (resid.float() + y.float() * gate).to(resid.dtype)


def _run(fn, ins, grad, **kw):
    """(out, grads by input name) of fn(*ins, **kw) after out.backward(grad), on fresh leaves."""
    leaves = [t.detach().clone().requires_grad_() if t is not None else None for t in ins]
    out = fn(*leaves, **kw)
    out.backward(grad)
    return out.detach(), {n: t.grad for n, t in zip(NAMES, leaves) if t is not None}


def _rel(got, want):
    return ((got.double() - want).norm() / want.norm()).item()


def _config(fmt=Format.HYBRID, backend=None):
    return Float8QuantConfig(format=fmt, default_backend=backend)


# (S, F, D): the default; S not a multiple of 32 (the dy kernel's row tile) or 16, which is the K of the per-batch
# products; a non-power-of-two F well above the default (the reduce kernels hold a row padded to a power of two)
SHAPES = [(S, Fd, D), (300, 2896, 384)]


@pytest.mark.parametrize("B", [1, 3, 5])
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID], ids=["e4m3", "hybrid"])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("shape", SHAPES, ids=["default", "odd"])
def test_output_and_input_gradients_match_the_unfused_fp8_block(B, fmt, bias, shape, nt_bwd):
    ins, grad = _inputs(B=B, bias=bias, shape=shape)
    config = _config(fmt)
    out, got = _run(ffn_down_gated_residual, ins, grad, config=config)
    out_ref, want = _run(_unfused, ins, grad, config=config)
    # the residual kernel's  r + y * g  may be contracted to a fused multiply-add: each element is either rounding
    a, w, b, resid, gate = ins
    with torch.no_grad():
        y = linear_fp8(a, w, b, config)
        fma = (resid.double() + y.double() * gate.double()).float().to(resid.dtype)
    assert out.dtype == out_ref.dtype and out.shape == out_ref.shape
    assert bool(((out == out_ref) | (out == fma)).all())
    assert torch.equal(got["a"], want["a"])
    assert torch.equal(got["resid"], want["resid"]) and torch.equal(got["resid"], grad)
    if bias:
        assert got["bias"].dtype == want["bias"].dtype
        assert _rel(got["bias"], want["bias"].double()) < 1e-2
    assert got["weight"].dtype == torch.bfloat16 and got["gate"].dtype == torch.float32
    assert got["gate"].shape == gate.shape


@pytest.mark.parametrize("shape", SHAPES, ids=["default", "odd"])
def test_one_batch_element_with_a_unit_gate_gives_the_unfused_weight_gradient(shape, monkeypatch):
    """With B = 1 and gate = 1, gate * g is g, so the one per-batch product is the unfused block's weight-gradient
    GEMM in the NN / TN layout (forced here; the products are TN GEMMs on every device): the fused dW is the unfused
    one, bitwise."""
    monkeypatch.setattr(_gemm_fp8_module, "_deter_use_nt_layout_gemm_in_bwd", lambda trans_a, trans_b: False)
    (a, w, b, resid, gate), grad = _inputs(B=1, shape=shape)
    ins = (a, w, b, resid, torch.ones_like(gate))
    config = _config(Format.HYBRID)
    _, got = _run(ffn_down_gated_residual, ins, grad, config=config)
    _, want = _run(_unfused, ins, grad, config=config)
    assert torch.equal(got["weight"], want["weight"])


@pytest.mark.parametrize("layout", ["nn", "nt"])
@pytest.mark.parametrize("shape", SHAPES, ids=["default", "odd"])
@pytest.mark.parametrize("data", ["gaussian", "dit_like"])
def test_input_grad_layout_is_the_callers(layout, shape, data, nt_bwd, monkeypatch):
    """``input_grad_layout`` picks the input-gradient GEMM's layout whatever the device's choice (``nt_bwd``): the GEMM
    runs in it, and the gradient is bitwise that of the unfused block whose ``linear_fp8`` runs in it. The per-batch
    products stay TN, and the output and the other gradients are those of the default layout."""
    B = 2
    ins, grad = (_inputs if data == "gaussian" else _dit_like_inputs)(B=B, bias=True, seed=0, shape=shape)
    config = _config()
    _, want = _run(_unfused, ins, grad, config=config, layouts=(layout, "tn"))
    out_default, default = _run(ffn_down_gated_residual, ins, grad, config=config)
    gemm_mod = sys.modules["primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl"]
    seen = []
    real = gemm_mod.gemm_fp8_impl

    def spy(a, a_s, trans_a, b, b_s, trans_b, *rest, **k):
        seen.append((trans_a, trans_b))
        return real(a, a_s, trans_a, b, b_s, trans_b, *rest, **k)

    monkeypatch.setattr(gemm_mod, "gemm_fp8_impl", spy)
    out, got = _run(ffn_down_gated_residual, ins, grad, config=config, input_grad_layout=layout)
    assert seen == [(True, False)] * B + [(False, layout == "nt")]
    assert torch.equal(got["a"], want["a"])
    assert torch.equal(out, out_default)
    for name in ("weight", "bias", "resid", "gate"):
        assert torch.equal(got[name], default[name]), name


def _fp64_reference(ins, grad):
    """dW = (gate * g)^T a and dgate = sum_t g * y, in fp64 from the bf16 inputs."""
    a, w, b, resid, gate = (t.double() if t is not None else None for t in ins)
    g = grad.double()
    y = a @ w.t() + (b if b is not None else 0.0)
    dw = torch.einsum("bsd,bsf->df", g * gate, a)
    dgate = (g * y).sum(1, keepdim=True)
    return dw, dgate


def _dit_like_inputs(B, bias, seed, shape):
    """Inputs shaped like a DiT block's: post-GELU activations, small heavy-tailed gradients, per-channel gates with a
    few large ones."""
    S_, F_, D_ = shape
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rn(*s):
        return torch.randn(*s, generator=g, device="cuda")

    a = F.gelu(rn(B, S_, F_) * 1.5, approximate="tanh")
    w = rn(D_, F_) * F_**-0.5
    b = rn(D_) * 0.02 if bias else None
    gate = rn(B, 1, D_) * 0.3
    gate = torch.where(torch.rand(B, 1, D_, generator=g, device="cuda") < 0.02, gate * 6, gate)
    grad = rn(B, S_, D_) / rn(B, S_, D_).abs().clamp_min(0.3) * 1e-5
    bf = torch.bfloat16
    ins = (a.to(bf), w.to(bf), None if b is None else b.to(bf), rn(B, S_, D_).to(bf), gate)
    return ins, grad.to(bf)


@pytest.mark.parametrize("B", [1, 3, 5])
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID], ids=["e4m3", "hybrid"])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("shape", SHAPES, ids=["default", "odd"])
@pytest.mark.parametrize("data", ["gaussian", "dit_like"])
def test_weight_and_gate_gradients_against_fp64(B, fmt, bias, shape, data):
    """Over several seeds, against fp64, the mean relative error of:

    * the fused dW (from FP8 products of g): that of the unfused FP8 block's dW (from the FP8 product of gate * g),
      to within a few percent;
    * the fused dgate (from the same FP8 products): within the error of the unfused block's FP8 weight-gradient
      product. The unfused block's dgate reads the bf16 gradient and the FP8 forward's output instead, so how the
      two dgates compare depends on the data: with E4M3 gradients they are alike here, with HYBRID's coarser E5M2
      gradients the fused one is the less accurate here, while on a real DiT block's activations and gradients the
      unfused one, which carries the FP8 forward's error, is usually the less accurate."""
    config = _config(fmt)
    make = _inputs if data == "gaussian" else _dit_like_inputs
    errs = {"fused": {"weight": [], "gate": []}, "unfused": {"weight": [], "gate": []}}
    for seed in range(4):
        ins, grad = make(B=B, bias=bias, seed=seed, shape=shape)
        dw, dgate = _fp64_reference(ins, grad)
        for name, fn in (("fused", ffn_down_gated_residual), ("unfused", _unfused)):
            _, got = _run(fn, ins, grad, config=config)
            errs[name]["weight"].append(_rel(got["weight"], dw))
            errs[name]["gate"].append(_rel(got["gate"], dgate))
    mean = {k: {w: sum(v) / len(v) for w, v in d.items()} for k, d in errs.items()}
    fused, unfused = mean["fused"], mean["unfused"]
    limit = 0.05 if fmt == Format.E4M3 else 0.075  # about one FP8 rounding of the operands
    assert fused["weight"] < limit and fused["gate"] < limit, errs
    assert fused["weight"] <= 1.05 * unfused["weight"], errs
    assert fused["gate"] <= 1.1 * unfused["weight"], errs
    if fmt == Format.E4M3:
        assert fused["gate"] <= 1.1 * unfused["gate"], errs


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_operator_fakes(bias):
    ins, grad = _inputs(B=2, bias=bias)
    a, w, b, resid, gate = (t.requires_grad_() if t is not None else None for t in ins)
    fp8 = (float8_e4m3, float8_e5m2, BackendType.HIPBLASLT.value, bias)
    utils = ("test_schema", "test_autograd_registration", "test_faketensor")
    torch.library.opcheck(
        torch.ops.primus_turbo.ffn_down_gated_residual_fp8.default,
        (a, w, b, resid, gate) + fp8,
        test_utils=utils,
    )
    a, w, b, gate = (t.detach() if t is not None else None for t in (a, w, b, gate))
    for need in ((True, True), (True, False), (False, True)):
        torch.library.opcheck(
            torch.ops.primus_turbo.ffn_down_gated_residual_fp8_bwd.default,
            (grad, a, w, b, gate) + fp8 + need,
            test_utils=utils,
        )


def _backward_gemms(monkeypatch):
    """Counts the backward's GEMMs (called from the gated-residual module through the ``gemm_fp8_impl`` module; the
    forward's run in ``linear_fp8_forward``, which holds its own reference)."""
    gemm_mod = sys.modules["primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl"]
    calls = []
    real = gemm_mod.gemm_fp8_impl

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(gemm_mod, "gemm_fp8_impl", counting)
    return calls


@pytest.mark.parametrize(
    "frozen,gemms",
    [((), 4), (("weight",), 4), (("weight", "gate"), 1), (("a",), 3), (("a", "weight", "gate"), 0)],
    ids=["none", "weight", "weight_gate", "a", "a_weight_gate"],
)
def test_backward_runs_only_the_gemms_the_needed_gradients_ask_for(monkeypatch, frozen, gemms):
    """B = 3: one per-batch product per batch element (for the weight or the gate gradient) and the input-gradient
    GEMM (for a's). The gradients that are computed are those of the run with every input trainable, bitwise."""
    ins, grad = _inputs(B=3)
    config = _config()
    _, want = _run(ffn_down_gated_residual, ins, grad, config=config)
    calls = _backward_gemms(monkeypatch)
    leaves = [t.detach().clone().requires_grad_(n not in frozen) for n, t in zip(NAMES, ins)]
    out = ffn_down_gated_residual(*leaves, config=config)
    if out.requires_grad:
        out.backward(grad)
    assert len(calls) == gemms
    for name, t in zip(NAMES, leaves):
        if name in frozen:
            assert t.grad is None
        else:
            assert torch.equal(t.grad, want[name]), name


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("layout", [None, "nn", "nt"], ids=["device_layout", "nn", "nt"])
def test_torch_compile_matches_eager(bias, layout, nt_bwd):
    """fullgraph compile, one graph; the output and every gradient bitwise equal to eager."""
    ins, grad = _inputs(B=2, bias=bias)
    kw = dict(config=_config(), input_grad_layout=layout)

    def fn(a, w, b, resid, gate):
        return ffn_down_gated_residual(a, w, b, resid, gate, **kw) * 2

    torch._dynamo.reset()
    explained = torch._dynamo.explain(fn)(*ins)
    assert explained.graph_break_count == 0 and explained.graph_count == 1
    eager = _run(fn, ins, grad)
    torch._dynamo.reset()
    compiled = _run(torch.compile(fn, fullgraph=True), ins, grad)
    assert torch.equal(compiled[0], eager[0])
    for name, want in eager[1].items():
        assert torch.equal(compiled[1][name], want), name


def _forward_gemms(monkeypatch):
    """Counts the forward GEMMs where they run (``linear_fp8_forward``'s module); the backward's GEMMs are called
    from the gated-residual module and are not counted."""
    import primus_turbo.pytorch.kernels.gemm.linear_fp8_impl as impl

    calls = []
    real = impl.gemm_fp8_impl

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(impl, "gemm_fp8_impl", counting)
    return calls


def _policy(keep):
    from torch.utils.checkpoint import CheckpointPolicy

    kept = {
        getattr(torch.ops.primus_turbo, n.split("::")[1]).default for n in FFN_DOWN_GATED_RESIDUAL_KEPT_OPS
    }

    def fn(ctx, op, *a, **k):
        return CheckpointPolicy.MUST_SAVE if keep and op in kept else CheckpointPolicy.PREFER_RECOMPUTE

    return fn


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_kept_operator_is_not_recomputed_under_selective_checkpointing(monkeypatch, compiled):
    """With FFN_DOWN_GATED_RESIDUAL_KEPT_OPS in a selective-checkpoint policy, the backward's recompute runs no
    forward GEMM; without it, the GEMM runs again. The gradients are bitwise those of the operator without
    checkpointing. ``compiled``: an eager policy around a compiled call."""
    from torch._dynamo.testing import CompileCounterWithBackend
    from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

    assert FFN_DOWN_GATED_RESIDUAL_KEPT_OPS == (
        "primus_turbo::ffn_down_gated_residual",
        "primus_turbo::ffn_down_gated_residual_fp8",
    )
    ins, grad = _inputs(B=2)
    kw = dict(config=_config())

    def fn(a, w, b, resid, gate):
        return F.gelu(ffn_down_gated_residual(a, w, b, resid, gate, **kw))

    want = _run(fn, ins, grad)
    calls = _forward_gemms(monkeypatch)
    for keep in (True, False):
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        body = torch.compile(fn, backend=counter, fullgraph=True) if compiled else fn
        calls.clear()

        def checkpointed(*args, body=body, keep=keep):
            return checkpoint(
                body,
                *args,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(_policy(keep)),
            )

        got = _run(checkpointed, ins, grad)
        if compiled:
            assert counter.frame_count == 1, "the call under the checkpoint did not run compiled"
        assert len(calls) == (1 if keep else 2), f"keep={keep}: {len(calls)} forward GEMMs"
        for name, r in want[1].items():
            assert torch.equal(got[1][name], r), name


def test_backward_does_not_save_the_down_projection_output():
    ins, _ = _inputs(B=2)
    a, w, b, resid, gate = (t.requires_grad_() for t in ins)
    saved = []

    def pack(t):
        saved.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = ffn_down_gated_residual(a, w, b, resid, gate, config=_config())
    assert tuple(resid.shape) not in saved
    assert set(saved) <= {tuple(a.shape), tuple(w.shape), tuple(b.shape), tuple(gate.shape)}
    out.sum().backward()


def test_default_backend_comes_from_the_config(monkeypatch):
    """Every GEMM, forward and backward, gets the config's backend (hipBLASLt when unset)."""
    import primus_turbo.pytorch.kernels.gemm.linear_fp8_impl as impl

    gemm_mod = sys.modules["primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl"]
    seen = []

    def spy(real):
        def f(*a, **k):
            seen.append(k["default_backend"])
            return real(*a, **k)

        return f

    monkeypatch.setattr(impl, "gemm_fp8_impl", spy(impl.gemm_fp8_impl))
    monkeypatch.setattr(gemm_mod, "gemm_fp8_impl", spy(gemm_mod.gemm_fp8_impl))
    B = 3
    ins, grad = _inputs(B=B)
    # forward, one product per batch element, input gradient
    _run(ffn_down_gated_residual, ins, grad, config=_config(backend=BackendType.TRITON))
    assert seen == [BackendType.TRITON.value] * (B + 2)
    seen.clear()
    _run(ffn_down_gated_residual, ins, grad, config=_config())
    assert seen == [BackendType.HIPBLASLT.value] * (B + 2)


class _Sub(torch.Tensor):
    pass


@pytest.mark.parametrize(
    "case,match",
    [
        ("rowwise", "TENSORWISE"),
        ("wgrad_fp32", "wgrad_dtype must be torch.bfloat16 with config"),
        ("a_fp16", "must be bf16"),
        ("bias_fp32", "weight and bias must have x's dtype"),
        ("bias_2d", r"bias must be None or \[384\]"),
        ("bias_2d_bf16", r"bias must be None or \[384\]"),
        ("bias_short", r"bias must be None or \[384\]"),
        ("subclass", "not a plain tensor"),
        ("cpu", "must be on one GPU"),
        ("gate_shape", "gate must be"),
        ("layout_tn", "input_grad_layout must be None, or with config"),
        ("layout_bf16", "without config"),
    ],
)
def test_refusals_raise_before_any_kernel(case, match, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("an operator ran")

    (a, w, b, resid, gate), _ = _inputs()
    kw = dict(config=_config())
    if case == "rowwise":
        kw["config"] = Float8QuantConfig(granularity=ScalingGranularity.ROWWISE)
    elif case == "wgrad_fp32":
        kw["wgrad_dtype"] = torch.float32
    elif case == "a_fp16":
        a = a.half()
    elif case == "bias_fp32":
        b = b.float()
    elif case == "bias_2d":
        b = b[None]
    elif case == "bias_2d_bf16":
        b, kw = b[None], {}
    elif case == "bias_short":
        b = b[:-1]
    elif case == "subclass":
        w = w.as_subclass(_Sub)
    elif case == "cpu":
        a, w, b, resid, gate = (t.cpu() for t in (a, w, b, resid, gate))
    elif case == "gate_shape":
        gate = gate[:, :, :4]
    elif case == "layout_tn":
        kw["input_grad_layout"] = "tn"
    elif case == "layout_bf16":
        kw = dict(input_grad_layout="nt")
    monkeypatch.setattr(ops_mod, "ffn_down_gated_residual_op", boom)
    monkeypatch.setattr(ops_mod, "ffn_down_gated_residual_fp8_op", boom)
    with pytest.raises(ValueError, match=match):
        ffn_down_gated_residual(a, w, b, resid, gate, **kw)
