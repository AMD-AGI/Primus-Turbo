###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ffn_down_gated_residual with ``config=``: the FP8 mode, on the tensorwise FP8 GEMMs of ``linear_fp8``.

Checked against the unfused FP8 block, ``linear_fp8`` followed by the gated residual: the output, the input gradient
and the residual gradient bitwise, the bias gradient to rounding. The weight and gate gradients come from per-batch FP8
products of the output gradient (not of gate * output gradient, as in the unfused block), so they are checked against
an fp64 reference: dW with an error no larger than the unfused block's, dgate within the error of the unfused block's
FP8 gradient product. Also: both reduce paths (one batch element and
several), the operators' fakes, ``torch.compile`` (one graph, bitwise equal to eager), selective activation
checkpointing (the kept operator's GEMM is not recomputed), what the backward saves, the backend from the config, and
the input checks.
"""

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


def _inputs(B=3, bias=True, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def mk(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    a = mk(B, S, Fd)
    w = mk(D, Fd, scale=Fd**-0.5)
    b = mk(D, scale=0.1) if bias else None
    resid = mk(B, S, D)
    gate = mk(B, 1, D, dtype=torch.float32)
    grad = mk(B, S, D)
    return (a, w, b, resid, gate), grad


def _unfused(a, w, b, resid, gate, config=None, dgrad_nt=False):
    y = linear_fp8(a, w, b, config, dgrad_nt=dgrad_nt)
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


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID], ids=["e4m3", "hybrid"])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("dgrad_nt", [False, True], ids=["dgrad_nn", "dgrad_nt"])
def test_output_and_input_gradients_match_the_unfused_fp8_block(B, fmt, bias, dgrad_nt):
    ins, grad = _inputs(B=B, bias=bias)
    config = _config(fmt)
    out, got = _run(ffn_down_gated_residual, ins, grad, config=config, dgrad_nt=dgrad_nt)
    out_ref, want = _run(_unfused, ins, grad, config=config, dgrad_nt=dgrad_nt)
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


def _fp64_reference(ins, grad):
    """dW = (gate * g)^T a and dgate = sum_t g * y, in fp64 from the bf16 inputs."""
    a, w, b, resid, gate = (t.double() if t is not None else None for t in ins)
    g = grad.double()
    y = a @ w.t() + (b if b is not None else 0.0)
    dw = torch.einsum("bsd,bsf->df", g * gate, a)
    dgate = (g * y).sum(1, keepdim=True)
    return dw, dgate


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID], ids=["e4m3", "hybrid"])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_weight_and_gate_gradients_are_no_worse_than_the_unfused_block(B, fmt, bias):
    """Over several seeds, against fp64. The fused dW (from FP8 products of g) has at most the error of the unfused
    FP8 block's dW (from the FP8 product of gate * g), with a margin. The fused dgate comes from the same FP8 products;
    the unfused block's reads the bf16 gradient and the FP8 forward's output, so with a gradient format coarser than
    the forward's (HYBRID: E5M2 gradients) the fused dgate is the less accurate of the two. It is bounded by the
    error of the unfused block's FP8 gradient product, its dW, instead."""
    config = _config(fmt)
    errs = {"fused": {"weight": [], "gate": []}, "unfused": {"weight": [], "gate": []}}
    for seed in range(4):
        ins, grad = _inputs(B=B, bias=bias, seed=seed)
        dw, dgate = _fp64_reference(ins, grad)
        for name, fn in (("fused", ffn_down_gated_residual), ("unfused", _unfused)):
            _, got = _run(fn, ins, grad, config=config)
            errs[name]["weight"].append(_rel(got["weight"], dw))
            errs[name]["gate"].append(_rel(got["gate"], dgate))
    mean = {k: {w: sum(v) / len(v) for w, v in d.items()} for k, d in errs.items()}
    fused, unfused = mean["fused"], mean["unfused"]
    assert fused["weight"] < 0.1 and fused["gate"] < 0.1, errs
    assert fused["weight"] <= 1.25 * unfused["weight"], errs
    assert fused["gate"] <= 1.25 * max(unfused["gate"], unfused["weight"]), errs


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_operator_fakes(bias):
    ins, grad = _inputs(B=2, bias=bias)
    a, w, b, resid, gate = (t.requires_grad_() if t is not None else None for t in ins)
    fp8 = (float8_e4m3, float8_e5m2, BackendType.HIPBLASLT.value, False)
    utils = ("test_schema", "test_autograd_registration", "test_faketensor")
    torch.library.opcheck(
        torch.ops.primus_turbo.ffn_down_gated_residual_fp8.default,
        (a, w, b, resid, gate) + fp8,
        test_utils=utils,
    )
    a, w, b, gate = (t.detach() if t is not None else None for t in (a, w, b, gate))
    torch.library.opcheck(
        torch.ops.primus_turbo.ffn_down_gated_residual_fp8_bwd.default,
        (grad, a, w, b, gate) + fp8,
        test_utils=utils,
    )


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("dgrad_nt", [False, True], ids=["dgrad_nn", "dgrad_nt"])
def test_torch_compile_matches_eager(bias, dgrad_nt):
    """fullgraph compile, one graph; the output and every gradient bitwise equal to eager."""
    ins, grad = _inputs(B=2, bias=bias)
    kw = dict(config=_config(), dgrad_nt=dgrad_nt)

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


@pytest.mark.parametrize(
    "case,match",
    [
        ("rowwise", "TENSORWISE"),
        ("wgrad_fp32", "wgrad_dtype must be torch.bfloat16 with config"),
        ("nt_without_config", "dgrad_nt applies to the FP8 GEMMs only"),
        ("a_fp16", "must be bf16"),
        ("bias_fp32", "bias must be bf16 with config"),
        ("cpu", "must be on one GPU"),
        ("gate_shape", "gate must be"),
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
    elif case == "nt_without_config":
        kw = dict(dgrad_nt=True)
    elif case == "a_fp16":
        a = a.half()
    elif case == "bias_fp32":
        b = b.float()
    elif case == "cpu":
        a, w, b, resid, gate = (t.cpu() for t in (a, w, b, resid, gate))
    elif case == "gate_shape":
        gate = gate[:, :, :4]
    monkeypatch.setattr(ops_mod, "ffn_down_gated_residual_op", boom)
    monkeypatch.setattr(ops_mod, "ffn_down_gated_residual_fp8_op", boom)
    with pytest.raises(ValueError, match=match):
        ffn_down_gated_residual(a, w, b, resid, gate, **kw)
