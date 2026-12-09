###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""qk_rmsnorm_rope_across_heads: fp32-reference accuracy over channel counts and head dims, bitwise equality with the bare
kernel launches, guards, non-contiguous gradients, a large shape, and torch.compile tracing (no graph break, same
gradients)."""

import pytest
import torch

pytest.importorskip("triton")
from primus_turbo.pytorch.kernels.rope import (  # noqa: E402
    qk_rmsnorm_rope_across_heads_impl as mod,
)
from primus_turbo.pytorch.ops.rope import qk_rmsnorm_rope_across_heads  # noqa: E402

N, HD = 5120, 128  # Wan 14B; the default shape of the tests below
# (N, HD): Wan 14B, Wan 1.3B, head dim 64, a power-of-two N, a small N, the largest N
SHAPES = [(5120, 128), (1536, 128), (3072, 64), (2048, 128), (256, 32), (16384, 128)]
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class _BareKernelsFn(torch.autograd.Function):
    """The same kernels launched directly (no registered operator, no input checks): the bitwise reference."""

    @staticmethod
    def forward(ctx, qkv, gq, gk, cos, sin, eps):
        S, HD, N = cos.shape[1], cos.shape[3], qkv.shape[1] // 3
        cos2 = cos.reshape(S, HD).contiguous()
        sin2 = sin.reshape(S, HD).contiguous()
        q, rq = mod.fwd_one(qkv[:, :N], gq, cos2, sin2, S, eps)
        k, rk = mod.fwd_one(qkv[:, N : 2 * N], gk, cos2, sin2, S, eps)
        ctx.save_for_backward(qkv, gq, gk, cos2, sin2, rq, rk)
        ctx.S = S
        return q, k, qkv[:, 2 * N :]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        qkv, gq, gk, cos2, sin2, rq, rk = ctx.saved_tensors
        N = qkv.shape[1] // 3
        dqkv = torch.empty_like(qkv)
        dgq = mod.bwd_one(dq, qkv[:, :N], gq, cos2, sin2, rq, ctx.S, dqkv[:, :N])
        dgk = mod.bwd_one(dk, qkv[:, N : 2 * N], gk, cos2, sin2, rk, ctx.S, dqkv[:, N : 2 * N])
        dqkv[:, 2 * N :].copy_(dv)
        return dqkv, dgq, dgk, None, None, None


def _inputs(B, S, freq_dtype=torch.bfloat16, seed=0, N=N, HD=HD):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *shape, dtype=torch.bfloat16: torch.randn(
        *shape, device="cuda", dtype=torch.float32, generator=g
    ).to(dtype)
    qkv = r(B * S, 3 * N).requires_grad_()
    gq, gk = r(N).requires_grad_(), r(N).requires_grad_()
    cos, sin = r(1, S, 1, HD, dtype=freq_dtype), r(1, S, 1, HD, dtype=freq_dtype)
    return qkv, gq, gk, cos, sin


def _ref(x, g, cos, sin, eps):
    N, HD = x.shape[1], cos.shape[3]
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * g.float()
    T, S = y.shape[0], cos.shape[1]
    y = y.view(T // S, S, N // HD, HD // 2, 2)
    c, s = cos.float().view(1, S, 1, HD)[..., 0::2], sin.float().view(1, S, 1, HD)[..., 1::2]
    a, b = y[..., 0], y[..., 1]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).reshape(T, N)


def _run(fn, args, dq, dk, dv):
    qkv, gq, gk, cos, sin = args
    for t in (qkv, gq, gk):
        t.grad = None
    q, k, v = fn(qkv, gq, gk, cos, sin, 1e-6)
    torch.autograd.backward([q, k, v], [dq, dk, dv])
    return q.detach(), k.detach(), v.detach(), qkv.grad.clone(), gq.grad.clone(), gk.grad.clone()


def _grads(B, S, seed=1, N=N):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.randn(B * S, N, device="cuda", dtype=torch.float32, generator=g).to(torch.bfloat16)
        for _ in range(3)
    ]


@pytest.mark.parametrize("N,HD", SHAPES, ids=[f"N{n}-HD{h}" for n, h in SHAPES])
@pytest.mark.parametrize("freq_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("B,S", [(2, 64), (1, 640)])
def test_matches_fp32_reference(B, S, freq_dtype, N, HD):
    args = _inputs(B, S, freq_dtype, N=N, HD=HD)
    dq, dk, dv = _grads(B, S, N=N)
    q, k, v, dqkv, dgq, dgk = _run(qk_rmsnorm_rope_across_heads, args, dq, dk, dv)
    qkv, gq, gk, cos, sin = (a.detach().clone().requires_grad_() if a.requires_grad else a for a in args)
    rq, rk = _ref(qkv[:, :N], gq, cos, sin, 1e-6), _ref(qkv[:, N : 2 * N], gk, cos, sin, 1e-6)
    for got, want in ((q, rq), (k, rk)):
        assert (got.float() - want).norm() / want.norm() < 1e-2
    assert torch.equal(v, args[0][:, 2 * N :].detach())
    torch.autograd.backward([rq, rk], [dq.float(), dk.float()])
    for got, want in ((dqkv[:, : 2 * N], qkv.grad[:, : 2 * N]), (dgq, gq.grad), (dgk, gk.grad)):
        assert (got.float() - want.float()).norm() / want.float().norm() < 2e-2
    assert torch.equal(dqkv[:, 2 * N :], dv)


@pytest.mark.parametrize("freq_dtype", [torch.bfloat16, torch.float32])
def test_bitwise_equal_to_the_bare_kernel_launches_at_a_large_shape(freq_dtype):
    """N = 5120 keeps its tuned launch; the op and the bare launches must agree bit for bit."""
    B, S = 4, 16384  # T = 65536 rows
    args = _inputs(B, S, freq_dtype)
    dq, dk, dv = _grads(B, S)
    new = _run(qk_rmsnorm_rope_across_heads, args, dq, dk, dv)
    bare = _run(lambda *a: _BareKernelsFn.apply(*a), args, dq, dk, dv)
    for n, o in zip(new, bare):
        assert torch.equal(n, o)


def test_non_contiguous_gradients_are_accepted():
    B, S = 2, 64
    args = _inputs(B, S)
    _, _, dv = _grads(B, S)
    base = torch.randn(B * S, N, device="cuda", dtype=torch.bfloat16)
    dq = base.t().contiguous().t()  # same values, column-major: stride(1) != 1
    dk = base.unsqueeze(-1).expand(-1, -1, 2)[..., 0]  # strided view
    assert dq.stride(1) != 1
    ref = _run(qk_rmsnorm_rope_across_heads, args, base.contiguous(), base.contiguous(), dv)
    got = _run(qk_rmsnorm_rope_across_heads, args, dq, dk, dv)
    for a, b in zip(ref, got):
        assert torch.equal(a, b)


def test_guards_reject_unsupported_inputs():
    qkv, gq, gk, cos, sin = _inputs(1, 64)
    f = qk_rmsnorm_rope_across_heads
    with pytest.raises(ValueError, match="eps"):
        f(qkv, gq, gk, cos, sin, None)
    with pytest.raises(ValueError, match="3 \\* N"):
        f(qkv[:, :-1], gq, gk, cos, sin)
    with pytest.raises(ValueError, match="divide N"):
        f(qkv[:, : 3 * 5100], gq[:5100], gk[:5100], cos, sin)  # 5100 is not a multiple of 128
    with pytest.raises(ValueError, match="even"):
        f(qkv[:, : 3 * 5103], gq[:5103], gk[:5103], cos[..., :63], sin[..., :63])
    with pytest.raises(ValueError, match="bfloat16"):
        f(qkv.detach().float(), gq, gk, cos, sin)
    with pytest.raises(ValueError, match="multiple"):
        f(qkv[:60], gq, gk, cos, sin)
    with pytest.raises(ValueError, match="freqs"):
        f(qkv, gq, gk, cos.expand(2, -1, -1, -1), sin.expand(2, -1, -1, -1))
    with pytest.raises(ValueError, match="gamma"):
        f(qkv, gq[:-1], gk, cos, sin)
    with pytest.raises(ValueError, match="device"):
        f(qkv, gq, gk, cos.cpu(), sin.cpu())
    with pytest.raises(ValueError, match="device"):
        f(qkv, gq.detach().cpu(), gk, cos, sin)


def test_non_contiguous_gammas_match_contiguous_ones():
    B, S = 2, 64
    qkv, gq, gk, cos, sin = _inputs(B, S)
    dq, dk, dv = _grads(B, S)
    ref = _run(qk_rmsnorm_rope_across_heads, (qkv, gq, gk, cos, sin), dq, dk, dv)
    # every other element of a 2x longer buffer: same values, stride 2
    wide_q = torch.stack((gq.detach(), torch.zeros_like(gq)), dim=-1).reshape(-1).requires_grad_()
    wide_k = torch.stack((gk.detach(), torch.zeros_like(gk)), dim=-1).reshape(-1).requires_grad_()
    sq, sk = wide_q[0::2], wide_k[0::2]
    assert sq.stride(0) == 2
    qkv.grad = None
    q, k, v = qk_rmsnorm_rope_across_heads(qkv, sq, sk, cos, sin, 1e-6)
    torch.autograd.backward([q, k, v], [dq, dk, dv])
    assert torch.equal(q, ref[0]) and torch.equal(k, ref[1]) and torch.equal(qkv.grad, ref[3])
    assert torch.equal(wide_q.grad[0::2], ref[4]) and torch.equal(wide_k.grad[0::2], ref[5])


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(N, 3 * N, bias=False)
        self.gq = torch.nn.Parameter(torch.ones(N))
        self.gk = torch.nn.Parameter(torch.ones(N))

    def forward(self, x, cos, sin):
        B, S, _ = x.shape
        q, k, v = qk_rmsnorm_rope_across_heads(
            self.lin(x).reshape(B * S, 3 * N), self.gq, self.gk, cos, sin, 1e-6
        )
        return q * 2 + k * 3 + v


def test_torch_compile_traces_the_op_without_graph_breaks():
    torch._dynamo.reset()
    m = _Block().cuda().bfloat16()
    x = torch.randn(2, 64, N, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos, sin = (torch.randn(1, 64, 1, HD, device="cuda") for _ in range(2))
    explained = torch._dynamo.explain(m)(x, cos, sin)
    assert explained.graph_break_count == 0 and explained.graph_count == 1
    # fullgraph compile of forward and backward against the eager result
    ref = m(x, cos, sin)
    ref.float().square().sum().backward()
    ref_grads = [p.grad.clone() for p in m.parameters()] + [x.grad.clone()]
    for p in m.parameters():
        p.grad = None
    x.grad = None
    cm = torch.compile(m, fullgraph=True)
    out = cm(x, cos, sin)
    out.float().square().sum().backward()
    assert (
        out.float() - ref.float()
    ).norm() / ref.float().norm() < 1e-2  # bf16 elementwise epilogue rounds differently
    for p, r in zip(list(m.parameters()) + [x], ref_grads):
        assert (p.grad.float() - r.float()).norm() / r.float().norm() < 3e-2


def test_a_channel_count_above_one_row_per_program_is_rejected():
    qkv, gq, gk, cos, sin = _inputs(1, 8, N=16512, HD=128)
    with pytest.raises(ValueError, match="16384"):
        qk_rmsnorm_rope_across_heads(qkv, gq, gk, cos, sin)
