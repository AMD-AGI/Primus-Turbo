###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Wan AdaLN LayerNorm family: single-pass backward ops vs the plain expression (fp32 autograd) and an fp64 truth."""

import pytest
import torch

pytest.importorskip("triton")
import primus_turbo.pytorch.ops.adaln_bsh as M  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
EPS = 1e-6


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _stock_norm13(x, scale_p1, shift, resid_fn=None):
    out = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), None, None, EPS)
    return (out * scale_p1 + shift).to(x.dtype)


def _data(B, S, H, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s, dt=torch.bfloat16: torch.randn(*s, device="cuda", dtype=dt, generator=g)
    x = (r(B, S, H) * 2 + 0.3).requires_grad_()
    sc = r(B, 1, H, dt=torch.float32).mul(0.3).add(1.0).requires_grad_()
    sh = r(B, 1, H, dt=torch.float32).mul(0.3).requires_grad_()
    return x, sc, sh, r


@pytest.mark.parametrize("B,S,H,ns", [(2, 37, 256, 4), (2, 64, 5120, 8), (1, 5, 5120, 3)])
@pytest.mark.parametrize("alias", [False, True])
def test_adaln_modulate_backward_matches_stock(B, S, H, ns, alias):
    x, sc, sh, r = _data(B, S, H)
    gy, gres = r(B, S, H), r(B, S, H)
    # stock: separate autograd expression; the residual gradient reaches x through the engine's accumulation
    xs, scs, shs = (t.detach().clone().requires_grad_() for t in (x, sc, sh))
    ys = _stock_norm13(xs, scs, shs)
    if alias:
        (ys * gy).sum().backward(retain_graph=True)  # d y
        (xs.float() * gres.float()).sum().backward()  # residual-path gradient
    else:
        ys.backward(gy)
    # fused
    if alias:
        y, xa = M.adaln_modulate_bsh_alias(x, sc, sh, EPS, ns)
        torch.autograd.backward([y, xa], [gy, gres])
    else:
        y = M.adaln_modulate_bsh(x, sc, sh, EPS, ns)
        y.backward(gy)
    assert torch.equal(y, ys)
    # fp64 truth of the same math (no intermediate rounding)
    xt, sct, sht = (t.detach().double().requires_grad_() for t in (x, sc, sh))
    yt = torch.nn.functional.layer_norm(xt, (H,), None, None, EPS) * sct + sht
    (yt * gy.double()).sum().backward()
    dx_true = xt.grad + (gres.double() if alias else 0)
    for name, got, stock, true in (
        ("dx", x.grad, xs.grad, dx_true),
        ("dscale", sc.grad, scs.grad, sct.grad),
        ("dshift", sh.grad, shs.grad, sht.grad),
    ):
        assert _rel(got, true) <= 1.5 * _rel(stock, true) + 1e-4, (name, _rel(got, true), _rel(stock, true))


@pytest.mark.parametrize("B,S,H,ns", [(2, 37, 256, 4), (2, 64, 5120, 8)])
def test_ln_gated_residual_backward_matches_stock(B, S, H, ns):
    x, gate, _, r = _data(B, S, H)
    attn = r(B, S, H).requires_grad_()
    gamma = (r(H) * 0.1 + 1).requires_grad_()
    beta = (r(H) * 0.1).requires_grad_()
    gn2, gh2 = r(B, S, H), r(B, S, H)

    def stock(h1, attn, gate, gamma, beta):
        h2 = (h1.float() + attn * gate).to(h1.dtype)
        n2 = torch.nn.functional.layer_norm(h2.float(), (H,), gamma.float(), beta.float(), EPS).to(h1.dtype)
        return h2, n2

    ref = [t.detach().clone().requires_grad_() for t in (x, attn, gate, gamma, beta)]
    h2s, n2s = stock(*ref)
    torch.autograd.backward([h2s, n2s], [gh2, gn2])
    h2, n2 = M.ln_gated_residual_bsh(x, attn, gate, gamma, beta, EPS, ns)
    torch.autograd.backward([h2, n2], [gh2, gn2])
    assert torch.equal(h2, h2s) and torch.equal(n2, n2s)
    # fp64 truth of the same math (no intermediate rounding); the fused backward must be as close to it as the stock one
    t = [v.detach().double().requires_grad_() for v in (x, attn, gate, gamma, beta)]
    h2t = t[0] + t[1] * t[2]
    n2t = torch.nn.functional.layer_norm(h2t, (H,), t[3], t[4], EPS)
    torch.autograd.backward([h2t, n2t], [gh2.double(), gn2.double()])
    for name, got, stock, true in (
        ("dh1", x.grad, ref[0].grad, t[0].grad),
        ("dattn", attn.grad, ref[1].grad, t[1].grad),
        ("dgate", gate.grad, ref[2].grad, t[2].grad),
        ("dgamma", gamma.grad, ref[3].grad, t[3].grad),
        ("dbeta", beta.grad, ref[4].grad, t[4].grad),
    ):
        assert _rel(got, true) <= 1.5 * _rel(stock, true) + 1e-4, (name, _rel(got, true), _rel(stock, true))


def test_inputs_are_checked():
    x, sc, sh, _ = _data(1, 4, 256)
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x.detach().float(), sc, sh)
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x, sc.detach().bfloat16(), sh)
    with pytest.raises(ValueError):
        M.adaln_modulate_bsh(x.detach().transpose(0, 1), sc, sh)


def test_bh_modulation_matches_b1h_and_keeps_its_gradient_shape():
    B, S, H = 2, 37, 256
    x, sc, sh, r = _data(B, S, H)
    gy, gres = r(B, S, H), r(B, S, H)
    ref = M.adaln_modulate_bsh(x, sc, sh, EPS)
    ref.backward(gy)
    want = [t.grad.clone() for t in (x, sc, sh)]
    x2, sc2, sh2 = (t.detach().clone().requires_grad_() for t in (x, sc.reshape(B, H), sh.reshape(B, H)))
    y = M.adaln_modulate_bsh(x2, sc2, sh2, EPS)
    y.backward(gy)
    assert torch.equal(y, ref)
    assert sc2.grad.shape == (B, H) and sh2.grad.shape == (B, H)
    assert torch.equal(x2.grad, want[0])
    assert torch.equal(sc2.grad, want[1].reshape(B, H)) and torch.equal(sh2.grad, want[2].reshape(B, H))
    # the alias variant and the gated LayerNorm take [B, H] the same way
    x3, sc3, sh3 = (t.detach().clone().requires_grad_() for t in (x, sc.reshape(B, H), sh.reshape(B, H)))
    y3, xa = M.adaln_modulate_bsh_alias(x3, sc3, sh3, EPS)
    torch.autograd.backward([y3, xa], [gy, gres])
    assert sc3.grad.shape == (B, H) and torch.equal(sc3.grad, want[1].reshape(B, H))
    attn = r(B, S, H)
    gamma, beta = r(H) * 0.1 + 1, r(H) * 0.1
    gate = sc.detach().reshape(B, H).clone().requires_grad_()
    h2, n2 = M.ln_gated_residual_bsh(x.detach(), attn, gate, gamma, beta, EPS)
    torch.autograd.backward([h2, n2], [gres, gy])
    gate_b1h = gate.detach().reshape(B, 1, H).clone().requires_grad_()
    h2r, n2r = M.ln_gated_residual_bsh(x.detach(), attn, gate_b1h, gamma, beta, EPS)
    torch.autograd.backward([h2r, n2r], [gres, gy])
    assert torch.equal(h2, h2r) and torch.equal(n2, n2r)
    assert gate.grad.shape == (B, H) and torch.equal(gate.grad, gate_b1h.grad.reshape(B, H))


def test_ln_gated_residual_without_beta_and_with_a_strided_gamma():
    B, S, H, ns = 2, 37, 256, 4
    x, gate, _, r = _data(B, S, H)
    attn = r(B, S, H).requires_grad_()
    gamma = (r(H) * 0.1 + 1).requires_grad_()
    gn2, gh2 = r(B, S, H), r(B, S, H)
    ref = [t.detach().clone().requires_grad_() for t in (x, attn, gate, gamma)]
    h2s = (ref[0].float() + ref[1] * ref[2]).to(x.dtype)
    n2s = torch.nn.functional.layer_norm(h2s.float(), (H,), ref[3].float(), None, EPS).to(x.dtype)
    torch.autograd.backward([h2s, n2s], [gh2, gn2])
    # gamma as every other element of a wider buffer (stride 2)
    wide = torch.stack((gamma.detach(), torch.zeros_like(gamma)), dim=-1).reshape(-1).requires_grad_()
    h2, n2 = M.ln_gated_residual_bsh(x, attn, gate, wide[0::2], None, EPS, ns)
    torch.autograd.backward([h2, n2], [gh2, gn2])
    assert torch.equal(h2, h2s) and torch.equal(n2, n2s)
    for name, got, want in (
        ("dh1", x.grad, ref[0].grad),
        ("dattn", attn.grad, ref[1].grad),
        ("dgate", gate.grad, ref[2].grad),
        ("dgamma", wide.grad[0::2], ref[3].grad),
    ):
        assert _rel(got, want) < 1e-2, name


def test_inputs_on_another_device_are_rejected():
    x, sc, sh, _ = _data(1, 4, 256)
    with pytest.raises(ValueError, match="device"):
        M.adaln_modulate_bsh(x, sc.detach().cpu(), sh)
    with pytest.raises(ValueError, match="CUDA"):
        M.adaln_modulate_bsh(x.detach().cpu(), sc.detach().cpu(), sh.detach().cpu())


def _compile_check(fn, inputs, grads):
    def run(f):
        ins = [t.detach().clone().requires_grad_() if t.is_floating_point() else t for t in inputs]
        outs = f(*ins)
        outs = outs if isinstance(outs, tuple) else (outs,)
        torch.autograd.backward(list(outs), grads[: len(outs)])
        return list(outs), [t.grad for t in ins]

    torch._dynamo.reset()
    eager_out, eager_grads = run(fn)
    comp_out, comp_grads = run(torch.compile(fn, fullgraph=True))
    for got, want in zip(comp_out, eager_out):
        assert _rel(got, want) < 1e-2
    for got, want in zip(comp_grads, eager_grads):
        assert _rel(got, want) < 1e-2


@pytest.mark.parametrize("alias", [False, True])
def test_adaln_modulate_compiles_fullgraph_forward_and_backward(alias):
    B, S, H = 2, 64, 256
    x, sc, sh, r = _data(B, S, H)
    grads = [r(B, S, H), r(B, S, H)]
    if alias:

        def fn(x, sc, sh):
            y, xa = M.adaln_modulate_bsh_alias(x, sc, sh, EPS)
            return y * 2, xa * 3

    else:

        def fn(x, sc, sh):
            return M.adaln_modulate_bsh(x, sc, sh, EPS) * 2

    _compile_check(fn, [x, sc, sh], grads)


def test_ln_gated_residual_compiles_fullgraph_forward_and_backward():
    B, S, H = 2, 64, 256
    x, gate, _, r = _data(B, S, H)
    attn = r(B, S, H)
    gamma, beta = r(H) * 0.1 + 1, r(H) * 0.1

    def fn(h1, attn, gate, gamma, beta):
        h2, n2 = M.ln_gated_residual_bsh(h1, attn, gate, gamma, beta, EPS)
        return h2 * 2, n2 * 3

    _compile_check(fn, [x, attn, gate, gamma, beta], [r(B, S, H), r(B, S, H)])
