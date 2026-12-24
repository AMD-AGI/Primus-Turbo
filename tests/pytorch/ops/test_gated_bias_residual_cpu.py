###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU-only checks of ``gated_bias_residual``: operand guards and the registered fake."""

import re

import pytest
import torch

pytest.importorskip("triton")
import importlib  # noqa: E402

from primus_turbo.pytorch.kernels.gated_residual import (  # noqa: E402
    gated_bias_residual_impl as impl,
)

M = importlib.import_module(
    "primus_turbo.pytorch.ops.gated_residual"
)  # the name on the package is the function

B, S, H = 2, 6, 64
BF16 = torch.bfloat16


def _t(shape, dtype=BF16):
    return torch.zeros(*shape, dtype=dtype)


# ── operand checks (the predicate; CPU tensors are rejected last) ──────────────────────────────────────────────


def test_shape_error_names_the_bad_operand():
    r, y, g, bias = _t((B, S, H)), _t((B, S, H)), _t((B, H)), _t((H,))
    cases = [
        (dict(resid=r.float()), "resid must be bf16"),
        (dict(y=y.float()), "y must be bf16"),
        (dict(y=y[:, :, :-1]), "same shape"),
        (dict(resid=r[0], y=y[0]), "[B, S, H]"),
        (dict(gate=g[:, :-1]), "gate must be a [B, H]"),
        (dict(gate=g.half()), "gate must be bf16 or fp32"),
        (dict(gate=_t((B, 2, H))), "gate must be a [B, H]"),
        (dict(bias=bias[:-1]), "bias must have shape"),
        (dict(bias=bias.half()), "bias must be bf16 or fp32"),
    ]
    for override, match in cases:
        args = dict(resid=r, y=y, gate=g, bias=bias, split=None)
        args.update(override)
        err = impl.gated_bias_residual_shape_error(**args)
        assert err is not None and match in err, (override, err)
        with pytest.raises(ValueError, match="gated_bias_residual"):
            M.gated_bias_residual(**args)


def test_residual_in_two_parts_is_checked():
    r, y, g = _t((B, S, H)), _t((B, S, H)), _t((B, H))
    t = 3
    ok = (r[:, :t], r[:, t:])
    err = impl.gated_bias_residual_shape_error(ok[0], y, g, None, t, ok[1])
    assert err is not None and "CUDA" in err  # a valid pair: only the device is wrong
    for resid, resid2, split, match in (
        (ok[0], ok[1], None, "needs split"),
        (r[:, : t + 1], ok[1], t, "resid must be \\[B, 3, H\\]"),
        (ok[0], r[:, t + 1 :], t, "resid2 must be \\[B, 3, H\\]"),
        (ok[0].float(), ok[1], t, "resid must be bf16"),
        (ok[0], ok[1].float(), t, "resid2 must be bf16"),
        (ok[0], ok[1], S, "split"),
    ):
        err = impl.gated_bias_residual_shape_error(resid, y, g, None, split, resid2)
        assert err is not None and re.search(match, err), (match, err)
        with pytest.raises(ValueError, match="gated_bias_residual"):
            M.gated_bias_residual(resid, y, g, None, split, resid2)


def test_the_residual_must_be_on_the_device_of_y():
    r, y, g = _t((B, S, H)), _t((B, S, H)), _t((B, H))
    err = impl.gated_bias_residual_shape_error(r.to("meta"), y, g)
    assert err is not None and "resid is on" in err


def test_cpu_tensors_are_rejected_and_the_message_says_so():
    r, y, g = _t((B, S, H)), _t((B, S, H)), _t((B, H))
    err = impl.gated_bias_residual_shape_error(r, y, g)
    assert err is not None and "CUDA" in err
    with pytest.raises(ValueError, match="CUDA"):
        M.gated_bias_residual(r, y, g, None)


def test_split_must_be_inside_the_sequence():
    r, y, g = _t((B, S, H)), _t((B, S, H)), _t((B, H))
    for split in (0, S, -1, S + 1, 2.0, True):
        err = impl.gated_bias_residual_shape_error(r, y, g, None, split)
        assert err is not None and "split" in err, split
    assert "CUDA" in impl.gated_bias_residual_shape_error(
        r, y, g, None, 3
    )  # a valid split: only the device is wrong


def test_noncontiguous_y_and_gate_stride_are_refused():
    r, g = _t((B, S, H)), _t((B, H))
    y = _t((B, H, S)).transpose(1, 2)
    assert "contiguous" in impl.gated_bias_residual_shape_error(r, y, g)
    y = _t((B, S, H))
    gt = _t((H, B)).t()  # unit stride along B, not along H
    assert "unit stride" in impl.gated_bias_residual_shape_error(r, y, gt)
    for ok_gate in (_t((B, 3 * H))[:, H : 2 * H], _t((B, 1, H))):  # a chunk of an embedding; [B, 1, H]
        assert "CUDA" in impl.gated_bias_residual_shape_error(r, y, ok_gate)  # nothing else is wrong


# ── operand checks of the registered backward (the op body and its fake call one predicate) ───────────────────


def _bwd_operands(two_pieces, gate=None, bias=None):
    """Valid operands of ``primus_turbo::gated_bias_residual_bwd`` on CPU tensors: ``(dy0, dy1, y, gate, bias)``."""
    y = _t((B, S, H))
    gate = _t((B, H)) if gate is None else gate
    bias = _t((H,)) if bias is None else bias
    if two_pieces:
        return _t((B, 2, H)), _t((B, S - 2, H)), y, gate, bias
    return _t((B, S, H)), None, y, gate, bias


@pytest.mark.parametrize("two_pieces", [False, True])
@pytest.mark.parametrize(
    "gate", [_t((B, H)), _t((B, 1, H)), _t((B, H), torch.float32), _t((B, 3 * H))[:, H : 2 * H]]
)
@pytest.mark.parametrize("bias", [None, _t((H,)), _t((H,), torch.float32)])
def test_bwd_operand_error_accepts_the_autograd_operands(two_pieces, gate, bias):
    dy0, dy1, y, _, _ = _bwd_operands(two_pieces)
    assert impl.gated_bias_residual_bwd_operand_error(dy0, dy1, y, gate, bias) is None


def _bwd_refusal_cases(two_pieces):
    yield dict(y=_t((S, H))), "y must be a [B, S, H]"
    yield dict(y=_t((B, S, H), torch.float32)), "y must be bf16"
    yield dict(dy0=_t((B, 2 if two_pieces else S, H), torch.float32)), "dy0 must be bf16"
    yield (
        dict(dy0=_t((B, 2 if two_pieces else S, H - 1))),
        "must split" if two_pieces else "must have y's shape",
    )
    yield (
        dict(dy0=_t((B, 1 if two_pieces else S - 1, H))),
        "must split" if two_pieces else "must have y's shape",
    )
    yield dict(gate=_t((B, H // 2))), "gate must be a [B, H]"
    yield dict(gate=_t((B, 2, H))), "gate must be a [B, H]"
    yield dict(gate=_t((B, 1, H, 1))), "gate must be a [B, H]"
    yield dict(gate=_t((B, H), torch.float16)), "gate must be bf16 or fp32"
    yield dict(gate=_t((H, B)).t()), "unit stride"
    yield dict(gate=_t((B, H)).to("meta")), "gate is on meta"
    yield dict(bias=_t((H // 2,))), "bias must have shape"
    yield dict(bias=_t((1, H))), "bias must have shape"
    yield dict(bias=_t((H,), torch.float16)), "bias must be bf16 or fp32"
    yield dict(bias=_t((H,)).to("meta")), "bias is on meta"
    yield dict(dy0=_t((B, 2 if two_pieces else S, H)).to("meta")), "dy0 is on meta"
    if two_pieces:
        yield dict(dy1=_t((B, S - 2, H), torch.float32)), "dy1 must be bf16"
        yield dict(dy1=_t((B, S - 3, H))), "must split"
        yield dict(dy1=_t((B, S - 2, H)).to("meta")), "dy1 is on meta"


@pytest.mark.parametrize("two_pieces", [False, True])
def test_bwd_operand_error_names_the_bad_operand(two_pieces):
    for override, match in _bwd_refusal_cases(two_pieces):
        dy0, dy1, y, gate, bias = _bwd_operands(two_pieces)
        args = dict(dy0=dy0, dy1=dy1, y=y, gate=gate, bias=bias)
        args.update(override)
        err = impl.gated_bias_residual_bwd_operand_error(**args)
        assert err is not None and match in err, (list(override), err)


@pytest.mark.parametrize("two_pieces", [False, True])
def test_bwd_body_and_fake_refuse_what_the_predicate_refuses(two_pieces):
    """A direct ``torch.ops.primus_turbo.gated_bias_residual_bwd`` call reaches the body on CUDA and the fake under torch.compile: both
    raise the predicate's message, so a ``gate`` or ``bias`` the kernel would read out of bounds never gets there."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    body = getattr(impl.gated_bias_residual_bwd, "_init_fn", None)
    if body is None:
        pytest.skip("this torch does not expose the op's Python body")

    def call(op):
        for override, match in _bwd_refusal_cases(two_pieces):
            if any(isinstance(v, torch.Tensor) and v.device.type == "meta" for v in override.values()):
                continue  # the device cases have no fake counterpart: every fake tensor is on the mode's device
            dy0, dy1, y, gate, bias = _bwd_operands(two_pieces)
            args = dict(dy0=dy0, dy1=dy1, y=y, gate=gate, bias=bias)
            args.update(override)
            with pytest.raises(ValueError, match="gated_bias_residual_bwd") as raised:
                op(**args)
            assert match in str(raised.value), (list(override), str(raised.value))

    call(body)
    with FakeTensorMode():
        call(torch.ops.primus_turbo.gated_bias_residual_bwd)


_cpu_kernel_registered = False


def _register_cpu_kernel():
    """A CPU kernel for the CUDA-only backward operator that runs the same math in torch, so the autograd function (the
    pieces of dy, the dtypes and shapes of the gradients) is testable on the host through the real schema and dispatcher."""
    global _cpu_kernel_registered
    if _cpu_kernel_registered:
        return

    def bwd(dy0, dy1, y, gate, bias):
        dy = dy0 if dy1 is None else torch.cat((dy0, dy1), dim=1)
        gate_b1h = gate.reshape(y.shape[0], 1, y.shape[2]) if gate.dim() == 2 else gate
        g = (gate_b1h.float() * dy.float()).to(y.dtype)
        yb = y.float() if bias is None else y.float() + bias.float()
        dgate = (dy.float() * yb).sum(1).to(gate.dtype)
        if bias is None:
            return g, dgate, y.new_empty((0,))
        return g, dgate, (gate_b1h.float() * dy.float()).sum((0, 1)).to(bias.dtype)

    impl.gated_bias_residual_bwd.register_kernel("cpu")(bwd)
    _cpu_kernel_registered = True


@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("split", [None, 2])
@pytest.mark.parametrize("gate_shape", [(B, H), (B, 1, H)])
def test_function_is_the_autograd_of_the_expression(with_bias, split, gate_shape):
    """The function's forward and the gradients it assembles from the operator (pieces of dy, dtypes, shapes), run on CPU
    against autograd of the expression."""
    _register_cpu_kernel()
    g = torch.Generator().manual_seed(0)
    mk = lambda *shape: torch.randn(*shape, generator=g).to(BF16)  # noqa: E731
    resid, y, gate = mk(B, S, H), mk(B, S, H), mk(*gate_shape)
    bias = mk(H) if with_bias else None

    mine = [t.clone().requires_grad_() if t is not None else None for t in (resid, y, gate, bias)]
    outs = M.GatedBiasResidual.apply(*mine, split, None)
    ref = [t.clone().requires_grad_() if t is not None else None for t in (resid, y, gate, bias)]
    gate3 = ref[2].reshape(B, 1, H)
    ref_out = ref[0] + gate3 * (ref[1] + ref[3] if with_bias else ref[1])

    out = torch.cat(outs, 1) if split else outs
    if split:
        assert outs[0].shape == (B, split, H) and outs[1].shape == (B, S - split, H)
    torch.testing.assert_close(out, ref_out)
    dy = mk(B, S, H)
    if split:
        torch.autograd.backward(outs, [dy[:, :split], dy[:, split:]])
    else:
        out.backward(dy)
    ref_out.backward(dy)
    for a, b, name in zip(mine, ref, ("resid", "y", "gate", "bias")):
        if a is None:
            continue
        assert a.grad is not None and a.grad.shape == b.grad.shape and a.grad.dtype == b.grad.dtype, name
        # the reference rounds g to bf16 before its column sums, the function sums in fp32: within bf16 rounding
        torch.testing.assert_close(a.grad, b.grad, rtol=3e-2, atol=3e-2 * float(b.grad.abs().max()))


@pytest.mark.parametrize("with_bias", [True, False])
def test_function_with_a_residual_in_two_parts_is_the_autograd_of_the_expression(with_bias):
    """``resid2``: the outputs equal the whole-residual case's pair and each residual part's gradient is its output gradient."""
    _register_cpu_kernel()
    g = torch.Generator().manual_seed(1)
    mk = lambda *shape: torch.randn(*shape, generator=g).to(BF16)  # noqa: E731
    split = 2
    resid, y, gate = mk(B, S, H), mk(B, S, H), mk(B, H)
    bias = mk(H) if with_bias else None
    base = resid.clone().requires_grad_()
    parts = (base[:, :split], base[:, split:])  # views of one tensor, as the LayerNorm op's aliases are
    mine = [t.clone().requires_grad_() if t is not None else None for t in (y, gate, bias)]
    outs = M.GatedBiasResidual.apply(parts[0], mine[0], mine[1], mine[2], split, parts[1])
    ref = [t.clone().requires_grad_() if t is not None else None for t in (resid, y, gate, bias)]
    ref_outs = M.GatedBiasResidual.apply(*ref, split, None)
    for a, b in zip(outs, ref_outs):
        assert a.shape == b.shape and a.is_contiguous()
        torch.testing.assert_close(a, b)
    dys = [mk(*o.shape) for o in outs]
    torch.autograd.backward(outs, dys)
    torch.autograd.backward(ref_outs, dys)
    torch.testing.assert_close(base.grad, ref[0].grad)
    for a, b, name in zip(mine, ref[1:], ("y", "gate", "bias")):
        if a is not None:
            torch.testing.assert_close(a.grad, b.grad, msg=name)


# ── the fake ───────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("gate_dtype", [BF16, torch.float32])
@pytest.mark.parametrize("two_pieces", [True, False])
def test_fake_has_the_registered_shapes(with_bias, gate_dtype, two_pieces):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        y, gate = _t((B, S, H)), _t((B, H), gate_dtype)
        bias = _t((H,), torch.float32) if with_bias else None
        dy0 = _t((B, 2, H)) if two_pieces else _t((B, S, H))
        dy1 = _t((B, S - 2, H)) if two_pieces else None
        g, dgate, dbias = torch.ops.primus_turbo.gated_bias_residual_bwd(dy0, dy1, y, gate, bias)
    assert (g.shape, g.dtype) == ((B, S, H), BF16)
    assert (dgate.shape, dgate.dtype) == ((B, H), gate_dtype)
    assert dbias.shape == ((H,) if with_bias else (0,))
    assert dbias.dtype == (torch.float32 if with_bias else BF16)
