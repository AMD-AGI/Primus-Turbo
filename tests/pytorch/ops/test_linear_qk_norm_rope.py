###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""linear_qk_norm_rope and the bias column sums of qk_rmsnorm_rope_across_heads' backward: the column sums leave every
other output bitwise unchanged and match an fp32 reference; the op is bitwise the composition of ``F.linear`` and
qk_rmsnorm_rope_across_heads except for dbias (fp32 summation order), at small shapes and at T = 65536; frozen inputs
and absent biases; 3-D inputs; refusals before the GEMM; the projection operator's fake; torch.compile; and the
activation-checkpoint keep list, eager and around a compiled call."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")
from primus_turbo.pytorch.ops.rope import (  # noqa: E402
    LINEAR_QK_NORM_ROPE_KEPT_OPS,
    linear_qk_norm_rope,
    qk_rmsnorm_rope_across_heads,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
HD = 128
SHAPES = [(5120, 5120), (1536, 1536), (2048, 1024)]  # (N, K); the last has K != N
# (B, S, N, K): the small shapes, and one with T = B * S = 65536 rows, where the column sums run over many rows
CASES = [(2, 256, n, k) for n, k in SHAPES] + [(2, 32768, 5120, 5120)]


def _bf16_ulp(t):
    """The bf16 ulp at each value of the bf16 tensor ``t`` (8 significand bits), in float64."""
    _m, e = torch.frexp(t.double())
    return torch.ldexp(torch.ones_like(e, dtype=torch.float64), e - 8)


def _assert_dbias(got, stock, want):
    """dbias (``got``) and stock autograd's (``stock``) each within 1 bf16 ulp of ``want`` rounded to bf16 and within a
    relative L2 error of 2**-8 of ``want`` (fp64 column sums); ``got`` no further from ``want`` than 1.25x stock's."""
    want_bf16 = want.to(torch.bfloat16)
    ulp = _bf16_ulp(want_bf16)

    def rel(t):
        return ((t.double() - want).norm() / want.norm()).item()

    for name, t in (("dbias", got), ("stock dbias", stock)):
        assert t.dtype == torch.bfloat16, name
        err = (t.double() - want_bf16.double()).abs()
        assert (err <= ulp).all(), (
            f"{name}: {int((err > ulp).sum())} columns more than 1 ulp from the fp64 sums"
        )
        assert rel(t) <= 2**-8, f"{name}: relative L2 error {rel(t):.3e}"
    assert rel(got) <= 1.25 * rel(stock), f"dbias {rel(got):.3e} vs stock {rel(stock):.3e}"


def _rand(g, *shape, dtype=torch.bfloat16):
    return torch.randn(*shape, device="cuda", dtype=torch.float32, generator=g).to(dtype)


def _inputs(B, S, N, K, seed=0, bias=True):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = _rand(g, B, S, K).requires_grad_()
    w = (_rand(g, 3 * N, K) / K**0.5).requires_grad_()
    b = _rand(g, 3 * N).requires_grad_() if bias else None
    gq, gk = _rand(g, N).requires_grad_(), _rand(g, N).requires_grad_()
    cos, sin = _rand(g, 1, S, 1, HD, dtype=torch.float32), _rand(g, 1, S, 1, HD, dtype=torch.float32)
    return x, w, b, gq, gk, cos, sin


def _grads_out(T, N, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [_rand(g, T, N) for _ in range(3)]


def _composition(x, w, b, gq, gk, cos, sin, eps=1e-6):
    N = gq.shape[0]
    return qk_rmsnorm_rope_across_heads(F.linear(x, w, b).reshape(-1, 3 * N), gq, gk, cos, sin, eps)


def _run(fn, inputs, grads):
    leaves = [t for t in inputs[:5] if t is not None and t.requires_grad]
    for t in leaves:
        t.grad = None
    q, k, v = fn(*inputs)
    torch.autograd.backward([q, k, v], grads)
    grads_in = [None if t is None else (None if t.grad is None else t.grad.clone()) for t in inputs[:5]]
    return [q.detach(), k.detach(), v.detach()], grads_in


def _bwd_op_args(T, S, N, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv = _rand(g, T, 3 * N)
    gq, gk = _rand(g, N), _rand(g, N)
    cos, sin = _rand(g, S, HD, dtype=torch.float32), _rand(g, S, HD, dtype=torch.float32)
    _q, _k, rq, rk = torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads(qkv, gq, gk, cos, sin, 1e-6)
    dq, dk, dv = (_rand(g, T, N) for _ in range(3))
    return dq, dk, dv, qkv, gq, gk, cos, sin, rq, rk


@pytest.mark.parametrize(
    "T,S,N", [(640, 320, 5120), (640, 320, 1536), (640, 320, 16384), (65536, 32768, 5120)]
)
def test_bias_column_sums_leave_the_other_outputs_unchanged(T, S, N):
    """bias_grad=True: dqkv, dgamma_q, dgamma_k bitwise those of bias_grad=False; dbias the fp32 column sums of dqkv."""
    args = _bwd_op_args(T=T, S=S, N=N)
    off = torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads_bwd(*args)
    on = torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads_bwd(*args, True)
    assert off[3].numel() == 0 and on[3].shape == (3 * N,) and on[3].dtype == torch.float32
    for a, b in zip(off[:3], on[:3]):
        assert torch.equal(a, b)
    # fp32 summation error, bounded against each column's absolute sum (a column whose sum cancels has no
    # meaningful relative error)
    d = on[0].double()
    assert ((on[3].double() - d.sum(0)).abs() <= 2**-22 * d.abs().sum(0)).all()
    # fixed reduction order: the same bytes on every call
    assert torch.equal(on[3], torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads_bwd(*args, True)[3])


def test_bias_column_sums_take_non_contiguous_dv():
    args = list(_bwd_op_args(T=256, S=128, N=1536))
    dv = args[2]
    args[2] = torch.empty(dv.shape[1], dv.shape[0], dtype=dv.dtype, device="cuda").t().copy_(dv)
    assert not args[2].is_contiguous()
    on = torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads_bwd(*args, True)
    args[2] = dv
    ref = torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads_bwd(*args, True)
    for a, b in zip(on, ref):
        assert torch.equal(a, b)


@pytest.mark.parametrize("B,S,N,K", CASES, ids=[f"T{b * s}-N{n}-K{k}" for b, s, n, k in CASES])
def test_matches_the_composition(B, S, N, K):
    """q, k, v, dx, dweight, dgamma_q, dgamma_k bitwise those of F.linear + qk_rmsnorm_rope_across_heads; dbias within
    1 bf16 ulp of the column sums of d(qkv), and no further from them than 1.25x stock autograd's (_assert_dbias)."""
    inputs = _inputs(B, S, N, K)
    grads = _grads_out(B * S, N)
    out, g = _run(linear_qk_norm_rope, inputs, grads)
    ref_out, ref_g = _run(_composition, inputs, grads)
    for a, b in zip(out, ref_out):
        assert torch.equal(a, b)
    x_grad, w_grad, b_grad, gq_grad, gk_grad = g
    assert torch.equal(x_grad, ref_g[0]) and torch.equal(w_grad, ref_g[1])
    assert torch.equal(gq_grad, ref_g[3]) and torch.equal(gk_grad, ref_g[4])
    # dbias against the fp32 column sums of the same d(qkv)
    x, w, b, gq, gk, cos, sin = inputs
    qkv = F.linear(x, w, b).detach().reshape(-1, 3 * N).requires_grad_()
    q, k, v = qk_rmsnorm_rope_across_heads(qkv, gq.detach(), gk.detach(), cos, sin)
    torch.autograd.backward([q, k, v], grads)
    _assert_dbias(b_grad, ref_g[2], qkv.grad.double().sum(0))


@pytest.mark.parametrize("frozen", ["x", "weight", "bias", "no_bias"])
def test_frozen_inputs_and_no_bias(frozen):
    """A frozen x, weight or bias gets no gradient and the other gradients are unchanged: bitwise those of the
    composition, dbias (when the bias trains) within the bound of _assert_dbias."""
    N, K, B, S = 1536, 1536, 2, 128
    grads = _grads_out(B * S, N)
    inputs = _inputs(B, S, N, K, bias=frozen != "no_bias")
    idx = {"x": 0, "weight": 1, "bias": 2}.get(frozen)
    if idx is not None:
        inputs[idx].requires_grad_(False)
    out, g = _run(linear_qk_norm_rope, inputs, grads)
    ref_out, ref_g = _run(_composition, inputs, grads)
    for a, b in zip(out, ref_out):
        assert torch.equal(a, b)
    for i in (0, 1, 3, 4):
        if i == idx:
            assert g[i] is None
        else:
            assert torch.equal(g[i], ref_g[i])
    if frozen in ("bias", "no_bias"):
        assert g[2] is None
    else:
        x, w, b, gq, gk, cos, sin = (t.detach() if t is not None else None for t in inputs)
        qkv = F.linear(x, w, b).reshape(-1, 3 * N).requires_grad_()
        torch.autograd.backward(list(qk_rmsnorm_rope_across_heads(qkv, gq, gk, cos, sin)), grads)
        _assert_dbias(g[2], ref_g[2], qkv.grad.double().sum(0))


def test_two_d_input_matches_three_d():
    N, K, B, S = 1536, 1536, 2, 128
    inputs = _inputs(B, S, N, K)
    grads = _grads_out(B * S, N)
    out3, g3 = _run(linear_qk_norm_rope, inputs, grads)
    x2 = inputs[0].detach().reshape(B * S, K).requires_grad_()
    out2, g2 = _run(linear_qk_norm_rope, (x2,) + tuple(inputs[1:]), grads)
    for a, b in zip(out3 + g3[1:], out2 + g2[1:]):
        assert torch.equal(a, b)
    assert torch.equal(g3[0].reshape(B * S, K), g2[0])


def test_v_is_a_view_of_the_projection():
    inputs = _inputs(1, 128, 1536, 1536)
    q, k, v = linear_qk_norm_rope(*inputs)
    assert v._base is not None and v.shape == (128, 1536) and v.stride() == (3 * 1536, 1)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda a: (a[0].float(),) + a[1:], "bfloat16"),
        (lambda a: (a[0], a[1][:, :-1]) + a[2:], "weight"),
        (lambda a: (a[0], a[1][:-1]) + a[2:], "weight"),
        (lambda a: a[:2] + (a[2][:-3],) + a[3:], "bias"),
        (lambda a: a[:3] + (a[3][:10],) + a[4:], "gamma_q"),
        (lambda a: a[:5] + (a[5][:, :, :, :80], a[6][:, :, :, :80]), "divide N"),
        (lambda a: (a[0][:, :100],) + a[1:], "multiple of S"),
        (lambda a: (a[0].cpu(),) + a[1:], "one device"),
        (lambda a: (a[0].transpose(0, 1),) + a[1:], r"x\.shape\[-2\] must be the sequence length"),
        (lambda a: (a[0][..., :0], a[1][:, :0]) + a[2:], "K = 0"),
    ],
)
def test_refusals_raise_before_the_gemm(mutate, match, monkeypatch):
    import primus_turbo.pytorch.ops.rope as rope

    def _no_gemm(*_a, **_k):
        raise AssertionError("the GEMM ran before the input check")

    monkeypatch.setattr(rope, "linear_qk_norm_rope_proj", _no_gemm)
    args = mutate(tuple(t.detach() if t is not None else None for t in _inputs(2, 128, 1536, 1536)))
    with pytest.raises(ValueError, match=match):
        linear_qk_norm_rope(*args)


def test_zero_k_is_refused_by_the_check():
    """K = 0 raises ``ValueError``, not ``ZeroDivisionError`` from the row count; checked before the norm inputs."""
    from primus_turbo.pytorch.kernels.rope.linear_qk_norm_rope_impl import (
        linear_qk_norm_rope_check,
    )

    x = torch.empty(2, 128, 0, dtype=torch.bfloat16)
    w = torch.empty(3 * 1536, 0, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="K = 0"):
        linear_qk_norm_rope_check(x, w, None, None, None, None, None, 1e-6)


def test_quantized_or_sharded_weights_are_refused():
    class _Sub(torch.Tensor):
        pass

    x, w, b, gq, gk, cos, sin = (t.detach() if t is not None else None for t in _inputs(1, 128, 1536, 1536))
    with pytest.raises(ValueError, match="not a plain tensor"):
        linear_qk_norm_rope(x, w.as_subclass(_Sub), b, gq, gk, cos, sin)


@pytest.mark.parametrize("x_shape", [(256, 1536), (2, 128, 1536)])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_projection_operator_fake(x_shape, bias):
    """linear_qk_norm_rope_proj's fake (shape, dtype, strides, dynamic shapes) agrees with the operator."""
    g = torch.Generator(device="cuda").manual_seed(0)
    K = x_shape[-1]
    x, w = _rand(g, *x_shape), _rand(g, 3 * K, K) / K**0.5
    b = _rand(g, 3 * K) if bias else None
    torch.library.opcheck(torch.ops.primus_turbo.linear_qk_norm_rope_proj.default, (x, w, b))


def test_torch_compile_matches_eager():
    """fullgraph compile, one graph, forward and backward bitwise equal to eager."""
    torch._dynamo.reset()
    inputs = _inputs(2, 256, 1536, 1536)
    grads = _grads_out(512, 1536)
    explained = torch._dynamo.explain(linear_qk_norm_rope)(*inputs)
    assert explained.graph_break_count == 0 and explained.graph_count == 1
    eager = _run(linear_qk_norm_rope, inputs, grads)
    compiled = _run(torch.compile(linear_qk_norm_rope, fullgraph=True), inputs, grads)
    for a, b in zip(eager[0] + eager[1], compiled[0] + compiled[1]):
        assert torch.equal(a, b)


def test_kept_projection_is_not_recomputed_under_selective_checkpointing():
    """With LINEAR_QK_NORM_ROPE_KEPT_OPS in a selective-checkpoint policy, the backward's recompute runs no projection
    GEMM; without it, the GEMM runs again. Gradients are the same either way."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint,
        create_selective_checkpoint_contexts,
    )

    assert LINEAR_QK_NORM_ROPE_KEPT_OPS == ("primus_turbo::linear_qk_norm_rope_proj",)
    kept = {getattr(torch.ops.primus_turbo, n.split("::")[1]).default for n in LINEAR_QK_NORM_ROPE_KEPT_OPS}
    proj = torch.ops.primus_turbo.linear_qk_norm_rope_proj.default

    class _Count(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.n += func is proj
            return func(*args, **(kwargs or {}))

    def policy(keep):
        def fn(ctx, op, *a, **k):
            return CheckpointPolicy.MUST_SAVE if keep and op in kept else CheckpointPolicy.PREFER_RECOMPUTE

        return fn

    inputs = _inputs(2, 128, 1536, 1536)
    grads = _grads_out(256, 1536)
    results = []
    for keep in (True, False):
        for t in inputs[:5]:
            t.grad = None
        with _Count() as c:
            q, k, v = checkpoint(
                lambda *a: linear_qk_norm_rope(*a),
                *inputs,
                use_reentrant=False,
                context_fn=lambda keep=keep: create_selective_checkpoint_contexts(policy(keep)),
            )
            torch.autograd.backward([q, k, v], grads)
        results.append((c.n, [t.grad.clone() for t in inputs[:5]]))
    assert results[0][0] == 1 and results[1][0] == 2
    for a, b in zip(results[0][1], results[1][1]):
        assert torch.equal(a, b)


def test_kept_projection_is_not_recomputed_around_a_compiled_call(monkeypatch):
    """An eager selective-checkpoint policy around a compiled call, as a compiled transformer block under activation
    checkpointing: the compiled graph calls the projection through the dispatcher, so the policy keeps its output and
    the backward's recompute runs no projection GEMM; without it, the GEMM runs again. Gradients are bitwise those of
    the eager op either way."""
    from torch._dynamo.testing import CompileCounterWithBackend
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint,
        create_selective_checkpoint_contexts,
    )

    import primus_turbo.pytorch.kernels.rope.linear_qk_norm_rope_impl as impl

    # count the projection GEMMs where they run: the operator's implementation
    calls = []

    class _CountingF:
        @staticmethod
        def linear(*a, **k):
            calls.append(1)
            return F.linear(*a, **k)

    monkeypatch.setattr(impl, "F", _CountingF)
    kept = {getattr(torch.ops.primus_turbo, n.split("::")[1]).default for n in LINEAR_QK_NORM_ROPE_KEPT_OPS}

    def policy(keep):
        def fn(ctx, op, *a, **k):
            return CheckpointPolicy.MUST_SAVE if keep and op in kept else CheckpointPolicy.PREFER_RECOMPUTE

        return fn

    inputs = _inputs(2, 128, 1536, 1536)
    grads = _grads_out(256, 1536)
    _, eager_grads = _run(linear_qk_norm_rope, inputs, grads)
    for keep in (True, False):
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(linear_qk_norm_rope, backend=counter, fullgraph=True)
        for t in inputs[:5]:
            t.grad = None
        calls.clear()
        q, k, v = checkpoint(
            compiled,
            *inputs,
            use_reentrant=False,
            context_fn=lambda keep=keep: create_selective_checkpoint_contexts(policy(keep)),
        )
        torch.autograd.backward([q, k, v], grads)
        assert counter.frame_count == 1, "the call under the checkpoint did not run compiled"
        assert len(calls) == (1 if keep else 2), f"keep={keep}: {len(calls)} projection GEMMs"
        for a, b in zip([t.grad for t in inputs[:5]], eager_grads):
            assert torch.equal(a, b)
