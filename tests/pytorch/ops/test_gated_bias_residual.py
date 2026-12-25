###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPU checks of ``gated_bias_residual`` (forward, single-pass Triton backward, split outputs) against an fp32 reference."""

import pytest
import torch

pytest.importorskip("triton")
from primus_turbo.pytorch.core.utils import is_gfx950  # noqa: E402
from primus_turbo.pytorch.kernels.gated_residual.gated_bias_residual_impl import (  # noqa: E402
    gated_bias_residual_bwd,
)
from primus_turbo.pytorch.ops import gated_bias_residual  # noqa: E402

# supported on gfx950 only (docs/supported_ops.md): the gfx942 CI job builds the package but does not run these
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="gated_bias_residual is supported on gfx950 only"
)

BF16 = torch.bfloat16


def _operands(b, s, h, gate_dtype=BF16, with_bias=True, strided_gate=False, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape, dtype=BF16, scale=1.0):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    resid, y = rnd(b, s, h), rnd(b, s, h)
    if strided_gate:  # a chunk of a [B, 6H] modulation embedding, as the Flux blocks hand it over
        gate = rnd(b, 6 * h, dtype=gate_dtype)[:, 2 * h : 3 * h]
    else:
        gate = rnd(b, h, dtype=gate_dtype)
    bias = rnd(h, dtype=torch.float32 if gate_dtype == torch.float32 else BF16) if with_bias else None
    return resid, y, gate, bias


def _reference(resid, y, gate, bias, dy):
    """fp32 forward and backward of out = resid + gate * (y + bias)."""
    r, yy, gg = resid.float(), y.float(), gate.float()
    bb = None if bias is None else bias.float()
    yb = yy if bb is None else yy + bb
    out = r + gg[:, None, :] * yb
    g = gg[:, None, :] * dy
    dgate = (dy * yb).sum(1)
    dbias = None if bb is None else (gg[:, None, :] * dy).sum((0, 1))
    return out, g, dgate, dbias


def _close(a, ref, what, rtol=2e-2):
    """bf16 outputs: within bf16 rounding of the fp32 reference, scaled by the reference's magnitude."""
    err = (a.float() - ref).abs().max().item()
    tol = rtol * ref.abs().max().item() + 1e-6
    assert err <= tol, f"{what}: max error {err:.4g} > {tol:.4g}"


SHAPES = [(2, 8, 64), (3, 37, 200), (4, 64, 3072), (2, 130, 256)]


@pytest.mark.parametrize("b,s,h", SHAPES)
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("gate_dtype", [BF16, torch.float32])
@pytest.mark.parametrize("split", [None, 3])
def test_backward_op_matches_the_reference(b, s, h, with_bias, gate_dtype, split):
    resid, y, gate, bias = _operands(b, s, h, gate_dtype, with_bias)
    dy = torch.randn(b, s, h, device="cuda").to(BF16)
    dy0, dy1 = (dy[:, :split].contiguous(), dy[:, split:].contiguous()) if split else (dy, None)
    g, dgate, dbias = gated_bias_residual_bwd(dy0, dy1, y, gate, bias)
    _, g_ref, dgate_ref, dbias_ref = _reference(resid, y, gate, bias, dy.float())
    assert g.dtype == BF16 and g.shape == (b, s, h)
    assert dgate.dtype == gate.dtype and dgate.shape == (b, h)
    _close(g, g_ref, "g")
    _close(dgate, dgate_ref, "dgate")
    if with_bias:
        assert dbias.dtype == bias.dtype and dbias.shape == (h,)
        _close(dbias, dbias_ref, "dbias")
    else:
        assert dbias.numel() == 0


@pytest.mark.parametrize("ns", [2, 3, 7])
@pytest.mark.parametrize("split", [None, 5])
@pytest.mark.parametrize("with_bias", [True, False])
def test_backward_op_in_sequence_slices_matches_the_reference(monkeypatch, ns, split, with_bias):
    """NS > 1: per-slice fp32 partials finished in a fixed order (slices that do not divide the sequence, empty slices)."""
    from primus_turbo.pytorch.kernels.gated_residual import gated_bias_residual_impl as impl

    monkeypatch.setattr(impl, "NS", ns)
    monkeypatch.setattr(impl, "BLOCK_S", 4)
    b, s, h = 3, 21, 200
    resid, y, gate, bias = _operands(b, s, h, BF16, with_bias)
    dy = torch.randn(b, s, h, device="cuda").to(BF16)
    dy0, dy1 = (dy[:, :split].contiguous(), dy[:, split:].contiguous()) if split else (dy, None)
    g, dgate, dbias = impl.gated_bias_residual_bwd(dy0, dy1, y, gate, bias)
    _, g_ref, dgate_ref, dbias_ref = _reference(resid, y, gate, bias, dy.float())
    _close(g, g_ref, "g")
    _close(dgate, dgate_ref, "dgate")
    if with_bias:
        _close(dbias, dbias_ref, "dbias")
    again = impl.gated_bias_residual_bwd(dy0, dy1, y, gate, bias)
    assert all(
        torch.equal(a, c) for a, c in zip((g, dgate, dbias), again)
    )  # a fixed order: bitwise repeatable


@pytest.mark.deterministic
@pytest.mark.parametrize("split", [None, 40])
def test_backward_op_is_deterministic(split):
    """The sequence slices' partial sums are reduced in a fixed order: two calls are bitwise equal."""
    resid, y, gate, bias = _operands(4, 96, 3072)
    dy = torch.randn(4, 96, 3072, device="cuda").to(BF16)
    dy0, dy1 = (dy, None) if split is None else (dy[:, :split], dy[:, split:])
    first = gated_bias_residual_bwd(dy0, dy1, y, gate, bias)
    second = gated_bias_residual_bwd(dy0, dy1, y, gate, bias)
    for a, b in zip(first, second):
        assert torch.equal(a, b)


@pytest.mark.parametrize("split", [None, 5])
def test_a_strided_bias_gives_the_gradients_of_the_contiguous_one(split):
    """The kernel reads the bias as ``Bias + column``: a strided view of an [H] tensor is made contiguous first."""
    b, s, h = 2, 21, 192
    resid, y, gate, bias = _operands(b, s, h)
    wide = torch.zeros(2 * h, device="cuda", dtype=bias.dtype)
    wide[::2] = bias
    strided = wide[::2]
    assert strided.stride(0) == 2 and torch.equal(strided, bias)
    dy = torch.randn(b, s, h, device="cuda").to(BF16)
    dy0, dy1 = (dy, None) if split is None else (dy[:, :split], dy[:, split:])
    want = gated_bias_residual_bwd(dy0, dy1, y, gate, bias)
    got = gated_bias_residual_bwd(dy0, dy1, y, gate, strided)
    for a, c in zip(want, got):
        assert torch.equal(a, c)


@pytest.mark.parametrize("strided_gate", [False, True])
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("split", [None, 5])
def test_autograd_matches_the_reference(strided_gate, with_bias, split):
    b, s, h = 3, 21, 192
    resid, y, gate, bias = _operands(b, s, h, BF16, with_bias, strided_gate)
    leaves = [t.detach().clone().requires_grad_() if t is not None else None for t in (resid, y, bias)]
    gate_leaf = gate.detach().clone().requires_grad_()
    outs = gated_bias_residual(leaves[0], leaves[1], gate_leaf, leaves[2], split)
    if split:
        assert (
            isinstance(outs, tuple) and outs[0].shape == (b, split, h) and outs[1].shape == (b, s - split, h)
        )
        assert outs[0].is_contiguous() and outs[1].is_contiguous()
        out = torch.cat(outs, 1)
        dys = [torch.randn_like(o) for o in outs]
        torch.autograd.backward(outs, dys)
        dy = torch.cat(dys, 1).float()
    else:
        out = outs
        dy = torch.randn_like(out)
        out.backward(dy)
        dy = dy.float()
    out_ref, g_ref, dgate_ref, dbias_ref = _reference(resid, y, gate, bias, dy)
    _close(out, out_ref, "out")
    _close(leaves[0].grad, dy, "dresid")
    _close(leaves[1].grad, g_ref, "dy")
    _close(gate_leaf.grad, dgate_ref, "dgate")
    if with_bias:
        _close(leaves[2].grad, dbias_ref, "dbias")


@pytest.mark.parametrize("with_bias", [True, False])
def test_residual_in_two_parts_matches_the_whole_residual(with_bias):
    """``resid2``: the residual as two views of one tensor (the LayerNorm op's ``res_rows`` aliases): same outputs and gradients as
    the whole residual; the residual gradient of each part is its output gradient, as it is."""
    b, s, h, split = 3, 21, 192, 8
    resid, y, gate, bias = _operands(b, s, h, BF16, with_bias, False)
    base = resid.detach().clone().requires_grad_()
    parts = (base[:, :split], base[:, split:])
    leaves = [t.detach().clone().requires_grad_() if t is not None else None for t in (y, gate, bias)]
    outs = gated_bias_residual(parts[0], leaves[0], leaves[1], leaves[2], split, parts[1])
    ref_leaves = [
        t.detach().clone().requires_grad_() if t is not None else None for t in (resid, y, gate, bias)
    ]
    ref_outs = gated_bias_residual(*ref_leaves, split)
    for a, r in zip(outs, ref_outs):
        assert a.is_contiguous() and torch.equal(a, r)
    dys = [torch.randn_like(o) for o in outs]
    torch.autograd.backward(outs, dys)
    torch.autograd.backward(ref_outs, dys)
    assert torch.equal(base.grad, ref_leaves[0].grad)
    for a, r in zip(leaves, ref_leaves[1:]):
        if a is not None:
            assert torch.equal(a.grad, r.grad)


def test_residual_in_two_parts_compiles_fullgraph():
    b, s, h, split = 2, 40, 128, 16
    resid, y, gate, bias = _operands(b, s, h)

    def fn(base, y, gate, bias):
        parts = (base[:, :split], base[:, split:])
        o0, o1 = gated_bias_residual(parts[0], y, gate, bias, split, parts[1])
        return o0 * 2, o1 * 3

    args = [t.detach().clone().requires_grad_() for t in (resid, y, gate, bias)]
    ref_args = [t.detach().clone().requires_grad_() for t in (resid, y, gate, bias)]
    outs = torch.compile(fn, fullgraph=True, dynamic=False)(*args)
    ref = fn(*ref_args)
    dys = [torch.randn_like(o) for o in outs]
    torch.autograd.backward(outs, dys)
    torch.autograd.backward(ref, dys)
    for a, r in zip(
        outs, ref
    ):  # the compiled expression is fused (one rounding), the eager one rounds per operation
        torch.testing.assert_close(a, r, rtol=2e-2, atol=2e-2 * float(r.abs().max()))
    for a, r in zip(args, ref_args):
        torch.testing.assert_close(a.grad, r.grad, rtol=2e-2, atol=2e-2 * float(r.grad.abs().max()))


def test_gate_shaped_b1h_gives_a_b1h_gradient():
    b, s, h = 2, 16, 128
    resid, y, gate, bias = _operands(b, s, h)
    gate3 = gate.detach().clone().unsqueeze(1).requires_grad_()
    out = gated_bias_residual(resid, y, gate3, bias)
    out.backward(torch.randn_like(out))
    assert gate3.grad.shape == (b, 1, h)


def test_a_gradient_nothing_asks_for_is_still_correct():
    """Only the gate requires grad: the other gradients are computed and discarded."""
    b, s, h = 2, 16, 128
    resid, y, gate, bias = _operands(b, s, h)
    gate_leaf = gate.detach().clone().requires_grad_()
    out = gated_bias_residual(resid, y, gate_leaf, bias)
    dy = torch.randn_like(out)
    out.backward(dy)
    _, _, dgate_ref, _ = _reference(resid, y, gate, bias, dy.float())
    _close(gate_leaf.grad, dgate_ref, "dgate")


@pytest.mark.parametrize("split", [None, 40])
def test_torch_compile_forward_and_backward(split):
    b, s, h = 2, 64, 256
    resid, y, gate, bias = _operands(b, s, h)
    leaves = [t.detach().clone().requires_grad_() for t in (resid, y, bias)]
    gate_leaf = gate.detach().clone().requires_grad_()

    def fn(r, yy, gg, bb):
        out = gated_bias_residual(r, yy, gg, bb, split)
        return torch.cat(out, 1) if split else out

    out = torch.compile(fn, fullgraph=True, dynamic=False)(leaves[0], leaves[1], gate_leaf, leaves[2])
    dy = torch.randn_like(out)
    out.backward(dy)
    out_ref, g_ref, dgate_ref, dbias_ref = _reference(resid, y, gate, bias, dy.float())
    _close(out, out_ref, "out")
    _close(leaves[1].grad, g_ref, "dy")
    _close(gate_leaf.grad, dgate_ref, "dgate")
    _close(leaves[2].grad, dbias_ref, "dbias")
