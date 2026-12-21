###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The fused A6W4 MLP ops (``mlp_fp6``, ``mlp_proj_fp6``) on pre-quantized weights (``MXFP6A6W4PrequantizedWeight``).

A pre-quantized weight has the packs of an FSDP2 gather or of the planes of a flat bucket and no bf16 copy. Its dispatch
routes ``mlp_fp6_a6w4_{fwd,bwd}_impl`` and ``mlp_proj_fp6_a6w4_{fwd,bwd}_impl`` to ``mlp_fp6_a6w4_planes_{fwd,bwd}_impl`` and
``mlp_proj_fp6_a6w4_planes_{fwd,bwd}_impl``, which run the same compositions on the kernel set with the weights' ``WeightOperand``
built from the held bytes.

Host tests (any machine; the packers and the GEMMs are stubbed where a body runs): the four planes ops and their fakes (against
the bodies' shapes, dtypes and strides), the operand rules and their refusals, the planes bodies against the plain ones (the
same kernels in the same order but the two weight packs of the forward and the two dgrad packs of the backward, each GEMM reading
the weight's held bytes in place), the kernel set's ``weight_bwd`` on a held pack, the routing of the plain ops on the weight
(to the planes ops; every weight of a call must be pre-quantized; never as an activation), and the public ops on parameters
that are pre-quantized weights (autograd returns the weight gradients to them).

The gfx950 rows are in ``test_fp6_fused_ops_gfx950.py`` (the weight made from planes: bitwise the plain
weight's, compiled equals eager, kernel counts) and ``test_mxfp6_a6w4_fused_prequant_fsdp2.py`` (a real FSDP2 gather on 2 GPUs).
"""

import importlib

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.pytorch.core.backend as backend_module
import primus_turbo.pytorch.kernels.gemm.mlp_fp6_a6w4_impl as fc_impl
import primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_a6w4_impl as proj_impl
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format
from primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set import A6W4KernelSet
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import Packed
from tests.pytorch.ops import test_mlp_fp6_a6w4 as fc_tests
from tests.pytorch.ops import test_mlp_proj_fp6_a6w4 as proj_tests
from tests.pytorch.ops.test_mxfp6_a6w4_fsdp2_gather import _gather_weight, _synthetic_planes
from tests.pytorch.ops.test_mxfp6_a6w4_planes import _weight

# the modules, not the functions the package re-exports under the same names
FC_OPS = importlib.import_module("primus_turbo.pytorch.ops.mlp_fp6")
PROJ_OPS = importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6")

F4 = Format.E2M1_X2
A6W4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
BF16 = torch.bfloat16
FP4 = torch.float4_e2m1fn_x2
E8M0 = torch.float8_e8m0fnu

# the smallest shapes the two ops take (the plain suites' own)
M, K, F, H = fc_tests.M, fc_tests.K, fc_tests.F, fc_tests.H
KO = proj_tests.KO
KP = KO + F


def _t(*shape, dtype=BF16):
    return torch.zeros(shape, dtype=dtype)


def _u8(*shape):
    return torch.zeros(shape, dtype=torch.uint8)


@pytest.fixture(autouse=True)
def _empty_report():
    backend_module.reset_dispatch_report()
    yield
    backend_module.reset_dispatch_report()


@pytest.fixture
def host_gfx950(monkeypatch):
    monkeypatch.setattr(FC_OPS, "is_gfx950_device", lambda device: True)
    monkeypatch.setattr(PROJ_OPS, "is_gfx950_device", lambda device: True)


@pytest.fixture
def planes_bodies(monkeypatch):
    """The four planes ops are CUDA-only custom ops: on the host the dispatch reaches their plain-Python bodies."""
    monkeypatch.setattr(fc_impl, "mlp_fp6_a6w4_planes_fwd_impl", fc_impl._mlp_fp6_a6w4_fwd_planes)
    monkeypatch.setattr(fc_impl, "mlp_fp6_a6w4_planes_bwd_impl", fc_impl._mlp_fp6_a6w4_bwd_planes)
    monkeypatch.setattr(
        proj_impl, "mlp_proj_fp6_a6w4_planes_fwd_impl", proj_impl._mlp_proj_fp6_a6w4_fwd_planes
    )
    monkeypatch.setattr(
        proj_impl, "mlp_proj_fp6_a6w4_planes_bwd_impl", proj_impl._mlp_proj_fp6_a6w4_bwd_planes
    )


def fc_weights(**kwargs):
    """``(w1, w2)`` pre-quantized ``[F, K]`` and ``[H, F]`` weights over random planes, and their planes."""
    w1, p1 = _weight(F, K, **kwargs)
    w2, p2 = _weight(H, F, **kwargs)
    return (w1, w2), (p1, p2)


def proj_weights(**kwargs):
    """``(w1, w_o)`` pre-quantized ``[F, K]`` and ``[H, Ko + F]`` weights over random planes, and their planes."""
    w1, p1 = _weight(F, K, **kwargs)
    w_o, p_o = _weight(H, KP, **kwargs)
    return (w1, w_o), (p1, p_o)


def fc_packs():
    """The forward and dgrad packs of ``w1 [F, K]`` and ``w2 [H, F]`` as plain uint8 tensors, the planes ops' arguments."""
    return dict(
        w1q=_u8(F, K // 2),
        w1s=_u8(F * K // 32),
        w2q=_u8(H, F // 2),
        w2s=_u8(H * F // 32),
        w1_col=_u8(K, F // 2),
        w1_col_s=_u8(K, F // 32),
        w2_col=_u8(F, H // 2),
        w2_col_s=_u8(F, H // 32),
    )


def proj_packs():
    return dict(
        w1q=_u8(F, K // 2),
        w1s=_u8(F * K // 32),
        w_oq=_u8(H, KP // 2),
        w_os=_u8(H * KP // 32),
        w1_col=_u8(K, F // 2),
        w1_col_s=_u8(K, F // 32),
        w_o_col=_u8(KP, H // 2),
        w_o_col_s=_u8(KP, H // 32),
    )


def fc_bwd_args(m=M, k=K, f=F, h=H):
    return [
        _t(m, h),
        _t(m, f),
        _u8(k, m // 2),
        _u8(k, m // 32),
        _u8(f, m // 2),
        _u8(f, m // 32),
    ]


def proj_bwd_args(m=M, k=K, f=F, kp=KP):
    return [
        _t(m, H),
        _t(m, f),
        _u8(k, m // 2),
        _u8(k, m // 32),
        _u8(kp, m // 2),
        _u8(kp, m // 32),
    ]


# ── the ops, their fakes and their operand rules ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "module,names",
    [
        (fc_impl, ("mlp_fp6_a6w4_planes_fwd_impl", "mlp_fp6_a6w4_planes_bwd_impl")),
        (proj_impl, ("mlp_proj_fp6_a6w4_planes_fwd_impl", "mlp_proj_fp6_a6w4_planes_bwd_impl")),
    ],
)
def test_the_planes_ops_are_registered_with_fakes_under_the_primus_turbo_namespace(module, names):
    for name in names:
        assert hasattr(torch.ops.primus_turbo, name), name
        assert name in module.__all__
        assert getattr(module, name)._abstract_fn is not None
        assert "Tensor" in str(getattr(torch.ops.primus_turbo, name).default._schema)
    schema = str(getattr(torch.ops.primus_turbo, names[0]).default._schema)
    assert "Tensor? b1" in schema and "bool want_grad" in schema


@pytest.mark.parametrize("want_grad", [True, False])
def test_the_fc_planes_forward_fake_matches_the_body(monkeypatch, want_grad):
    fc_tests._Spy(monkeypatch)
    x, _, b1, _ = fc_tests._operands()
    p = fc_packs()
    args = (x, p["w1q"], p["w1s"], b1, p["w2q"], p["w2s"], want_grad)
    real = fc_impl._mlp_fp6_a6w4_fwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = fc_impl.mlp_fp6_a6w4_planes_fwd_impl(*args)
    assert len(real) == len(fake) == 6
    for r, f_ in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride())


def test_the_fc_planes_backward_fake_matches_the_body(monkeypatch):
    fc_tests._Spy(monkeypatch)
    p = fc_packs()
    args = (*fc_bwd_args(), p["w1_col"], p["w1_col_s"], p["w2_col"], p["w2_col_s"])
    real = fc_impl._mlp_fp6_a6w4_bwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = fc_impl.mlp_fp6_a6w4_planes_bwd_impl(*args)
    assert len(real) == len(fake) == 4
    for r, f_ in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride())


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("merged", [True, False])
def test_the_proj_planes_forward_fake_matches_the_body(monkeypatch, want_grad, merged):
    proj_tests._Spy(monkeypatch)
    x, _, b1, o, _ = proj_tests._operands()
    p = proj_packs()
    args = (x, p["w1q"], p["w1s"], b1, o, p["w_oq"], p["w_os"], merged, want_grad)
    real = proj_impl._mlp_proj_fp6_a6w4_fwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = proj_impl.mlp_proj_fp6_a6w4_planes_fwd_impl(*args)
    assert len(real) == len(fake) == 6
    for r, f_ in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride())


def test_the_proj_planes_backward_fake_matches_the_body_including_grad_o_strides(monkeypatch):
    proj_tests._Spy(monkeypatch)
    p = proj_packs()
    args = (*proj_bwd_args(), p["w1_col"], p["w1_col_s"], p["w_o_col"], p["w_o_col_s"])
    real = proj_impl._mlp_proj_fp6_a6w4_bwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = proj_impl.mlp_proj_fp6_a6w4_planes_bwd_impl(*args)
    assert len(real) == len(fake) == 5
    for r, f_ in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride())
    assert fake[3].stride() == (KP, 1)  # grad_o: a column view of [M, Ko + F]


def test_the_fc_planes_shape_error_accepts_the_packs_of_the_plain_shapes():
    x, w1, b1, w2 = fc_tests._operands()
    p = fc_packs()
    assert fc_impl.mlp_fp6_a6w4_planes_shape_error(x, p["w1q"], p["w1s"], b1, p["w2q"], p["w2s"]) is None
    assert fc_impl.mlp_fp6_a6w4_shape_error(x, w1, b1, w2) is None  # the plain rule on the same shapes


@pytest.mark.parametrize(
    "override,match",
    [
        (dict(x=_t(M, K).float()), "bf16"),
        (dict(x=_t(300, K)), "M must be a positive multiple of 256"),
        (dict(x=_t(M, 1536)), "K mismatch"),
        (dict(w1q=_t(F, K // 2)), "uint8"),
        (dict(w1q=_u8(F, K // 2 + 1)), "K mismatch"),
        (dict(w1s=_u8(F * K // 32 - 1)), "K mismatch"),
        (dict(w2q=_u8(H, F // 2 + 1)), "F mismatch"),
        (dict(w2s=_u8(H * F // 32 + 1)), "F mismatch"),
        (dict(w1q=_u8(F * K // 2)), "expected 2D"),
        (dict(w1q=_u8(K // 2, F).t()), "contiguous"),
        (dict(b1=_t(F + 1)), "b1 must be"),
        (dict(w2q=_u8(384, F // 2), w2s=_u8(384 * F // 32)), "F and H must be multiples of 256"),
    ],
)
def test_the_fc_planes_shape_error_names_what_does_not_fit(override, match):
    x, _, b1, _ = fc_tests._operands()
    p = fc_packs()
    args = dict(x=x, w1q=p["w1q"], w1s=p["w1s"], b1=b1, w2q=p["w2q"], w2s=p["w2s"])
    args.update(override)
    err = fc_impl.mlp_fp6_a6w4_planes_shape_error(**args)
    assert err is not None and match in err, err
    with pytest.raises(ValueError, match=match):
        fc_impl._check_planes(**args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            fc_impl.mlp_fp6_a6w4_planes_fwd_impl(*args.values(), True)


def test_the_fc_planes_backward_refuses_operands_that_do_not_fit():
    p = fc_packs()
    ok = [*fc_bwd_args(), p["w1_col"], p["w1_col_s"], p["w2_col"], p["w2_col_s"]]
    fc_impl._check_bwd_planes(*ok)
    for index, bad, match in (
        (0, _t(M, H + 256), "not one forward's shapes"),
        (1, _t(M, F).float(), "preact must be bf16"),
        (2, _u8(K, M // 2 + 1), "x_col must be"),
        (4, _u8(F, M // 4), "a_col must be"),
        (6, _u8(K, F // 2 + 1), "not one forward's shapes"),  # w1's dgrad pack is not [K, F/2]
        (7, _u8(K, F // 16), "not one forward's shapes"),
        (8, _u8(F, H // 2 + 1), "not one forward's shapes"),
        (9, _t(F, H // 32), "uint8"),
    ):
        args = list(ok)
        args[index] = bad
        with pytest.raises(ValueError, match=match):
            fc_impl._check_bwd_planes(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            with pytest.raises(ValueError, match=match):
                fc_impl.mlp_fp6_a6w4_planes_bwd_impl(*args)


@pytest.mark.parametrize(
    "override,match",
    [
        (dict(x=_t(M, K).float()), "bf16"),
        (dict(x=_t(300, K), o=_t(300, KO)), "M must be a positive multiple of 256"),
        (dict(o=_t(M + 256, KO)), "M mismatch"),
        (dict(w1q=_u8(F, K // 2 + 1)), "K mismatch"),
        (dict(w_oq=_u8(H, KP // 2 + 1)), "Ko \\+ F mismatch"),
        (dict(w_os=_u8(H * KP // 32 - 1)), "Ko \\+ F mismatch"),
        (dict(w_oq=_u8(H, KO // 2), w_os=_u8(H * KO // 32)), "Ko \\+ F mismatch"),  # the split form's block
        (dict(w_oq=_t(H, KP // 2)), "uint8"),
        (dict(b1=_t(F + 1)), "b1 must be"),
        (
            dict(o=_t(M, 1536), w_oq=_u8(H, (1536 + F) // 2), w_os=_u8(H * (1536 + F) // 32)),
            "K, F and Ko must be",
        ),
    ],
)
def test_the_proj_planes_shape_error_names_what_does_not_fit(override, match):
    x, _, b1, o, _ = proj_tests._operands()
    p = proj_packs()
    args = dict(x=x, w1q=p["w1q"], w1s=p["w1s"], b1=b1, o=o, w_oq=p["w_oq"], w_os=p["w_os"])
    assert proj_impl.mlp_proj_fp6_a6w4_planes_shape_error(**args) is None
    args.update(override)
    err = proj_impl.mlp_proj_fp6_a6w4_planes_shape_error(**args)
    assert err is not None and match.replace("\\", "") in err, err
    with pytest.raises(ValueError, match=match):
        proj_impl._check_planes(**args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            proj_impl.mlp_proj_fp6_a6w4_planes_fwd_impl(*args.values(), True, True)


def test_the_proj_planes_backward_refuses_operands_that_do_not_fit():
    p = proj_packs()
    ok = [*proj_bwd_args(), p["w1_col"], p["w1_col_s"], p["w_o_col"], p["w_o_col_s"]]
    proj_impl._check_bwd_planes(*ok)
    for index, bad, match in (
        (0, _t(M, H + 256), "not one forward's shapes"),
        (2, _u8(K, M // 2 + 1), "x_col must be"),
        (4, _u8(KP, M // 4), "cat_col must be"),
        (6, _u8(K, F // 2 + 1), "not one forward's shapes"),
        (8, _u8(F, H // 2), "not one forward's shapes"),  # kp <= F: w_o has no columns for o
        (9, _t(KP, H // 32), "uint8"),
    ):
        args = list(ok)
        args[index] = bad
        with pytest.raises(ValueError, match=match):
            proj_impl._check_bwd_planes(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            with pytest.raises(ValueError, match=match):
                proj_impl.mlp_proj_fp6_a6w4_planes_bwd_impl(*args)


# ── the planes bodies against the plain ones ─────────────────────────────────────────────────────────────────


def _kernel_names(spy):
    return [c[0] for c in spy.calls]


@pytest.mark.parametrize("taken", [True, False])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("want_grad", [True, False])
def test_the_fc_planes_forward_runs_the_plain_forwards_kernels_but_the_two_weight_packs(
    monkeypatch, want_grad, bias, taken
):
    x, w1, b1, w2 = fc_tests._operands(bias=bias)
    spy = fc_tests._Spy(monkeypatch, taken=taken)
    plain = fc_impl._mlp_fp6_a6w4_fwd(x, w1, b1, w2, want_grad)
    plain_names = _kernel_names(spy)
    p = fc_packs()
    spy = fc_tests._Spy(monkeypatch, taken=taken)
    got = fc_impl._mlp_fp6_a6w4_fwd_planes(x, p["w1q"], p["w1s"], b1, p["w2q"], p["w2s"], want_grad)
    assert plain_names.count("quant_w") == 2 and "quant_w" not in _kernel_names(spy)
    assert _kernel_names(spy) == [
        n for n in plain_names if n != "quant_w"
    ]  # nothing else changed, nor its order
    assert [t.shape for t in got] == [t.shape for t in plain]
    # each GEMM reads the weight's bytes as they are: fc1 w1's pack, fc2 w2's
    gemms = spy.named("gemm_a6w4")
    assert gemms[0][1][1] is p["w1q"] and gemms[0][1][3] is p["w1s"] and gemms[0][1][4:6] == (F, K)
    assert gemms[-1][1][1] is p["w2q"] and gemms[-1][1][3] is p["w2s"] and gemms[-1][1][4:6] == (H, F)


def test_the_fc_planes_forward_checks_before_any_work(monkeypatch):
    spy = fc_tests._Spy(monkeypatch)
    x, _, b1, _ = fc_tests._operands()
    p = fc_packs()
    with pytest.raises(ValueError, match="K mismatch"):
        fc_impl._mlp_fp6_a6w4_fwd_planes(x, _u8(F, K // 4), p["w1s"], b1, p["w2q"], p["w2s"], True)
    assert spy.calls == []


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("merged", [True, False])
@pytest.mark.parametrize("bias", [True, False])
def test_the_proj_planes_forward_runs_the_plain_forwards_kernels_but_the_two_weight_packs(
    monkeypatch, want_grad, merged, bias
):
    x, w1, b1, o, w_o = proj_tests._operands(bias=bias)
    spy = proj_tests._Spy(monkeypatch)
    plain = proj_impl._mlp_proj_fp6_a6w4_fwd(x, w1, b1, o, w_o, merged, want_grad)
    plain_names = _kernel_names(spy)
    p = proj_packs()
    spy = proj_tests._Spy(monkeypatch)
    got = proj_impl._mlp_proj_fp6_a6w4_fwd_planes(
        x, p["w1q"], p["w1s"], b1, o, p["w_oq"], p["w_os"], merged, want_grad
    )
    assert plain_names.count("quant_w") == 2 and "quant_w" not in _kernel_names(spy)
    assert _kernel_names(spy) == [n for n in plain_names if n != "quant_w"]
    assert [t.shape for t in got] == [t.shape for t in plain]
    fc1, proj = spy.named("gemm_a6w4")
    assert fc1[1][1] is p["w1q"] and fc1[1][3] is p["w1s"] and fc1[1][4:6] == (F, K)
    assert (
        proj[1][1] is p["w_oq"] and proj[1][3] is p["w_os"] and proj[1][4:6] == (H, KP)
    )  # ONE GEMM over Ko + F


def _dgrad_calls(spy):
    """The two dgrad GEMMs of a backward (the first and third MXFP4 GEMM: dgrad, wgrad, dgrad, wgrad)."""
    gemms = spy.named("gemm_fp4")
    assert len(gemms) == 4
    return gemms[0], gemms[2]


def test_the_fc_planes_backward_runs_the_plain_backwards_kernels_but_the_two_dgrad_packs(monkeypatch):
    spy = fc_tests._Spy(monkeypatch)
    _, w1, _, w2 = fc_tests._operands()
    fc_impl._mlp_fp6_a6w4_bwd(*fc_bwd_args(), w1, w2)
    plain_names = _kernel_names(spy)
    p = fc_packs()
    spy = fc_tests._Spy(monkeypatch)
    out = fc_impl._mlp_fp6_a6w4_bwd_planes(
        *fc_bwd_args(), p["w1_col"], p["w1_col_s"], p["w2_col"], p["w2_col_s"]
    )
    assert plain_names.count("w_col") == 2 and "w_col" not in _kernel_names(spy)
    assert _kernel_names(spy) == [n for n in plain_names if n != "w_col"]
    assert [t.shape for t in out] == [(M, K), (F, K), (F,), (H, F)]
    # fc2's dgrad (first) reads w2's pack and fc1's (second) w1's, as fp4 codes and e8m0 scales over the same bytes
    for call, (q, s) in zip(_dgrad_calls(spy), ((p["w2_col"], p["w2_col_s"]), (p["w1_col"], p["w1_col_s"]))):
        b, b_s = call[1][2], call[1][3]
        assert b.dtype == FP4 and b_s.dtype == E8M0
        assert b.data_ptr() == q.data_ptr() and b_s.data_ptr() == s.data_ptr() and b.shape == q.shape


def test_the_proj_planes_backward_runs_the_plain_backwards_kernels_but_the_two_dgrad_packs(monkeypatch):
    spy = proj_tests._Spy(monkeypatch)
    _, w1, _, _, w_o = proj_tests._operands()
    proj_impl._mlp_proj_fp6_a6w4_bwd(*proj_bwd_args(), w1, w_o)
    plain_names = _kernel_names(spy)
    p = proj_packs()
    spy = proj_tests._Spy(monkeypatch)
    out = proj_impl._mlp_proj_fp6_a6w4_bwd_planes(
        *proj_bwd_args(), p["w1_col"], p["w1_col_s"], p["w_o_col"], p["w_o_col_s"]
    )
    assert plain_names.count("w_col") == 2 and "w_col" not in _kernel_names(spy)
    assert _kernel_names(spy) == [n for n in plain_names if n != "w_col"]
    assert [t.shape for t in out] == [(M, K), (F, K), (F,), (M, KO), (H, KP)]
    for call, (q, s) in zip(
        _dgrad_calls(spy), ((p["w_o_col"], p["w_o_col_s"]), (p["w1_col"], p["w1_col_s"]))
    ):
        b, b_s = call[1][2], call[1][3]
        assert b.dtype == FP4 and b_s.dtype == E8M0
        assert b.data_ptr() == q.data_ptr() and b_s.data_ptr() == s.data_ptr() and b.shape == q.shape


def test_the_kernel_sets_weight_bwd_takes_a_held_dgrad_pack_and_still_packs_a_weight(monkeypatch):
    spy = fc_tests._Spy(monkeypatch)
    ks = A6W4KernelSet()
    col, col_s = _u8(K, F // 2), _u8(K, F // 32)
    got = ks.weight_bwd((col, col_s))
    assert spy.named("w_col") == []  # a held pack launches nothing
    assert isinstance(got, Packed) and got.q.dtype == FP4 and got.s.dtype == E8M0
    assert got.q.data_ptr() == col.data_ptr() and got.s.data_ptr() == col_s.data_ptr()
    w = _t(F, K)
    packed = ks.weight_bwd(ks.save_weight(w, ks.pack_weight(w, want_bwd=False)))
    assert len(spy.named("w_col")) == 1 and packed.q.shape == (K, F // 2)  # the weight itself: packed now


# ── the dispatch of the pre-quantized weight ─────────────────────────────────────────────────────────────────


def test_the_plain_fc_ops_on_pre_quantized_weights_run_the_planes_bodies_on_views_of_the_planes(
    monkeypatch, planes_bodies
):
    (w1, w2), (p1, p2) = fc_weights()
    x, _, b1, _ = fc_tests._operands()
    spy = fc_tests._Spy(monkeypatch)
    out, preact, xc, xcs, ac, acs = torch.ops.primus_turbo.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, True)
    assert out.shape == (M, H) and preact.shape == (M, F) and xc.shape == (K, M // 2)
    assert spy.named("quant_w") == []  # nothing packs a weight
    gemms = spy.named("gemm_a6w4")
    assert gemms[0][1][1].data_ptr() == p1["r4"].data_ptr() and gemms[0][1][1].shape == (F, K // 2)
    assert gemms[0][1][3].data_ptr() == p1["rs"].data_ptr() and gemms[0][1][6] is b1
    assert gemms[-1][1][1].data_ptr() == p2["r4"].data_ptr() and gemms[-1][1][1].shape == (H, F // 2)
    assert gemms[-1][1][3].data_ptr() == p2["rs"].data_ptr()
    # keywords as well as positions (the dispatch binds both), and no weight gradient wanted
    torch.ops.primus_turbo.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, want_grad=False)
    assert spy.named("quant_w") == []
    # the backward reads the planes' dgrad packs
    spy = fc_tests._Spy(monkeypatch)
    gx, gw1, gb1, gw2 = torch.ops.primus_turbo.mlp_fp6_a6w4_bwd_impl(*fc_bwd_args(), w1, w2)
    assert (gx.shape, gw1.shape, gb1.shape, gw2.shape) == ((M, K), (F, K), (F,), (H, F))
    assert spy.named("w_col") == []
    d2, d1 = _dgrad_calls(spy)
    assert d2[1][2].data_ptr() == p2["cc"].data_ptr() and d2[1][2].shape == (F, H // 2)
    assert d2[1][3].data_ptr() == p2["cs"].data_ptr()
    assert d1[1][2].data_ptr() == p1["cc"].data_ptr() and d1[1][2].shape == (K, F // 2)
    assert d1[1][3].data_ptr() == p1["cs"].data_ptr()


def test_the_plain_proj_ops_on_pre_quantized_weights_run_the_planes_bodies_on_views_of_the_planes(
    monkeypatch, planes_bodies
):
    (w1, w_o), (p1, po) = proj_weights()
    x, _, b1, o, _ = proj_tests._operands()
    spy = proj_tests._Spy(monkeypatch)
    out, preact, xc, xcs, cc, ccs = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_fwd_impl(
        x, w1, b1, o, w_o, True, True
    )
    assert out.shape == (M, H) and cc.shape == (KP, M // 2)
    assert spy.named("quant_w") == []
    fc1, proj = spy.named("gemm_a6w4")
    assert fc1[1][1].data_ptr() == p1["r4"].data_ptr() and fc1[1][3].data_ptr() == p1["rs"].data_ptr()
    assert proj[1][1].data_ptr() == po["r4"].data_ptr() and proj[1][1].shape == (H, KP // 2)
    assert proj[1][3].data_ptr() == po["rs"].data_ptr()
    spy = proj_tests._Spy(monkeypatch)
    gx, gw1, gb1, go, gwo = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_bwd_impl(*proj_bwd_args(), w1, w_o)
    assert (gx.shape, gw1.shape, go.shape, gwo.shape) == ((M, K), (F, K), (M, KO), (H, KP))
    assert spy.named("w_col") == []
    d_o, d1 = _dgrad_calls(spy)
    assert d_o[1][2].data_ptr() == po["cc"].data_ptr() and d_o[1][2].shape == (KP, H // 2)
    assert d1[1][2].data_ptr() == p1["cc"].data_ptr() and d1[1][2].shape == (K, F // 2)


def test_a_rank_major_gathered_weight_hands_its_owned_dgrad_pack_to_the_op(monkeypatch, planes_bodies):
    """A rank-major gather leaves the weight to regroup its dgrad planes into buffers it owns: the op reads those."""
    w1 = _gather_weight(_synthetic_planes(F, K), F, K, 2, "rank_major")
    w2, _ = _weight(H, F)
    assert w1.owned_buffers
    spy = fc_tests._Spy(monkeypatch)
    torch.ops.primus_turbo.mlp_fp6_a6w4_bwd_impl(*fc_bwd_args(), w1, w2)
    _, d1 = _dgrad_calls(spy)
    assert d1[1][2].data_ptr() == w1.owned_buffers[0].data_ptr()
    assert d1[1][3].data_ptr() == w1.owned_buffers[1].data_ptr()


@pytest.mark.parametrize("which", ["w1", "w2"])
def test_a_fused_fc_op_refuses_a_pre_quantized_weight_next_to_a_bf16_one(monkeypatch, planes_bodies, which):
    (w1, w2), _ = fc_weights()
    x, w1_plain, b1, w2_plain = fc_tests._operands()
    spy = fc_tests._Spy(monkeypatch)
    mixed = (w1, w2_plain) if which == "w1" else (w1_plain, w2)
    with pytest.raises(NotImplementedError, match="every weight of the call is one"):
        torch.ops.primus_turbo.mlp_fp6_a6w4_fwd_impl(x, mixed[0], b1, mixed[1], True)
    with pytest.raises(NotImplementedError, match="every weight of the call is one"):
        torch.ops.primus_turbo.mlp_fp6_a6w4_bwd_impl(*fc_bwd_args(), *mixed)
    assert spy.calls == []  # refused before any kernel


@pytest.mark.parametrize("which", ["w1", "w_o"])
def test_a_fused_proj_op_refuses_a_pre_quantized_weight_next_to_a_bf16_one(monkeypatch, planes_bodies, which):
    (w1, w_o), _ = proj_weights()
    x, w1_plain, b1, o, w_o_plain = proj_tests._operands()
    spy = proj_tests._Spy(monkeypatch)
    mixed = (w1, w_o_plain) if which == "w1" else (w1_plain, w_o)
    with pytest.raises(NotImplementedError, match="every weight of the call is one"):
        torch.ops.primus_turbo.mlp_proj_fp6_a6w4_fwd_impl(x, mixed[0], b1, o, mixed[1], True, True)
    with pytest.raises(NotImplementedError, match="every weight of the call is one"):
        torch.ops.primus_turbo.mlp_proj_fp6_a6w4_bwd_impl(*proj_bwd_args(), *mixed)
    assert spy.calls == []


def test_a_fused_op_refuses_a_pre_quantized_weight_as_an_activation_or_a_gradient(monkeypatch, planes_bodies):
    (w1, w2), _ = fc_weights()
    (_, w_o), _ = proj_weights()
    x, _, b1, o, _ = proj_tests._operands()
    spy = fc_tests._Spy(monkeypatch)
    as_x, _ = _weight(M, K)  # a weight-shaped object standing where x goes
    with pytest.raises(NotImplementedError, match="activation or a gradient"):
        torch.ops.primus_turbo.mlp_fp6_a6w4_fwd_impl(as_x, w1, b1, w2, True)
    bwd = fc_bwd_args()
    bwd[0] = _weight(256, 1024)[0]  # grad_out
    with pytest.raises(NotImplementedError, match="activation or a gradient"):
        torch.ops.primus_turbo.mlp_fp6_a6w4_bwd_impl(*bwd, w1, w2)
    with pytest.raises(NotImplementedError, match="activation or a gradient"):
        torch.ops.primus_turbo.mlp_proj_fp6_a6w4_fwd_impl(x, w1, b1, _weight(M, KO)[0], w_o, True, True)
    assert spy.calls == []


def test_the_fake_of_a_fused_op_on_pre_quantized_weights_is_the_planes_fake():
    (w1, w2), _ = fc_weights()
    x, _, b1, _ = fc_tests._operands()
    with FakeTensorMode(allow_non_fake_inputs=True):
        out, preact, xc, xcs, ac, acs = torch.ops.primus_turbo.mlp_fp6_a6w4_fwd_impl(x, w1, b1, w2, True)
        gx, gw1, gb1, gw2 = torch.ops.primus_turbo.mlp_fp6_a6w4_bwd_impl(*fc_bwd_args(), w1, w2)
    assert (out.shape, preact.shape, xc.shape, ac.shape) == ((M, H), (M, F), (K, M // 2), (F, M // 2))
    assert (gx.shape, gw1.shape, gb1.shape, gw2.shape) == ((M, K), (F, K), (F,), (H, F))


# ── the public ops on parameters that are pre-quantized weights ──────────────────────────────────────────────


class _PlanesStubs:
    """The planes ops stood in for by recorders that return what the real ops return, in the right shapes (the public ops
    run on the host; the weights' gradients are filled with constants to tell them apart)."""

    def __init__(self, monkeypatch):
        self.fwd, self.bwd = [], []

        def fc_fwd(x, w1q, w1s, b1, w2q, w2s, want_grad):
            self.fwd.append(("fc", want_grad, w1q, w2q))
            m = x.shape[0]
            if not want_grad:
                return _t(m, H), *(_t(0) for _ in range(5))
            return _t(m, H), _t(m, F), _u8(K, m // 2), _u8(K, m // 32), _u8(F, m // 2), _u8(F, m // 32)

        def fc_bwd(grad_out, preact, x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s):
            self.bwd.append(("fc", w1_col, w2_col))
            return _t(M, K), torch.full((F, K), 0.5, dtype=BF16), _t(F), torch.full((H, F), 0.25, dtype=BF16)

        def proj_fwd(x, w1q, w1s, b1, o, w_oq, w_os, merged, want_grad):
            self.fwd.append(("proj", want_grad, w1q, w_oq, merged))
            m = x.shape[0]
            if not want_grad:
                return _t(m, H), *(_t(0) for _ in range(5))
            return _t(m, H), _t(m, F), _u8(K, m // 2), _u8(K, m // 32), _u8(KP, m // 2), _u8(KP, m // 32)

        def proj_bwd(
            grad_out, preact, x_col, x_col_s, cat_col, cat_col_s, w1_col, w1_col_s, w_o_col, w_o_col_s
        ):
            self.bwd.append(("proj", w1_col, w_o_col))
            return (
                _t(M, K),
                torch.full((F, K), 0.5, dtype=BF16),
                _t(F),
                _t(M, KO),
                torch.full((H, KP), 0.25, dtype=BF16),
            )

        monkeypatch.setattr(fc_impl, "mlp_fp6_a6w4_planes_fwd_impl", fc_fwd)
        monkeypatch.setattr(fc_impl, "mlp_fp6_a6w4_planes_bwd_impl", fc_bwd)
        monkeypatch.setattr(proj_impl, "mlp_proj_fp6_a6w4_planes_fwd_impl", proj_fwd)
        monkeypatch.setattr(proj_impl, "mlp_proj_fp6_a6w4_planes_bwd_impl", proj_bwd)


def test_mlp_fp6_on_pre_quantized_parameters_returns_the_weight_gradients_to_them(monkeypatch, host_gfx950):
    stubs = _PlanesStubs(monkeypatch)
    (w1, w2), (p1, p2) = fc_weights(requires_grad=True)
    w1, w2 = torch.nn.Parameter(w1), torch.nn.Parameter(w2)
    x, _, b1, _ = fc_tests._operands()
    x.requires_grad_(True)
    out = FC_OPS.mlp_fp6(x, w1, b1, w2, config=A6W4)
    assert out.shape == (M, H) and out.requires_grad
    ((kind, want_grad, w1q, w2q),) = stubs.fwd
    assert kind == "fc" and want_grad is True
    assert w1q.data_ptr() == p1["r4"].data_ptr() and w2q.data_ptr() == p2["r4"].data_ptr()
    out.backward(_t(M, H))
    ((kind, w1_col, w2_col),) = stubs.bwd
    assert w1_col.data_ptr() == p1["cc"].data_ptr() and w2_col.data_ptr() == p2["cc"].data_ptr()
    assert type(w1.grad) is torch.Tensor and w1.grad.shape == (F, K) and float(w1.grad[0, 0]) == 0.5
    assert type(w2.grad) is torch.Tensor and w2.grad.shape == (H, F) and float(w2.grad[0, 0]) == 0.25
    assert x.grad.shape == (M, K)
    # no gradient wanted: the forward packs no column pack
    with torch.no_grad():
        FC_OPS.mlp_fp6(x, w1, b1, w2, config=A6W4)
    assert stubs.fwd[-1][1] is False
    # the weights take no main_grad: the route refuses it, as for bf16 weights
    with pytest.raises(ValueError, match="not supported by the A6W4 recipe"):
        FC_OPS.mlp_fp6(x, w1, b1, w2, config=A6W4, fuse_bgrad_accum_pattern="megatron")
    # the plan rows of a forward on pre-quantized weights are the plain ones (two linears)
    assert sum(fc_tests._plan_rows().values()) >= 2


def test_mlp_proj_fp6_on_pre_quantized_parameters_returns_the_weight_gradients_to_them(
    monkeypatch, host_gfx950
):
    stubs = _PlanesStubs(monkeypatch)
    (w1, w_o), (p1, po) = proj_weights(requires_grad=True)
    w1, w_o = torch.nn.Parameter(w1), torch.nn.Parameter(w_o)
    x, _, b1, o, _ = proj_tests._operands()
    x.requires_grad_(True)
    out = PROJ_OPS.mlp_proj_fp6(x, w1, b1, o, w_o, None, None, A6W4, merged_act_pack=True)
    assert out.shape == (M, H) and out.requires_grad
    ((kind, want_grad, w1q, w_oq, merged),) = stubs.fwd
    assert kind == "proj" and want_grad is True and merged is True
    assert w1q.data_ptr() == p1["r4"].data_ptr() and w_oq.data_ptr() == po["r4"].data_ptr()
    out.backward(_t(M, H))
    ((kind, w1_col, w_o_col),) = stubs.bwd
    assert w1_col.data_ptr() == p1["cc"].data_ptr() and w_o_col.data_ptr() == po["cc"].data_ptr()
    assert type(w1.grad) is torch.Tensor and w1.grad.shape == (F, K)
    assert type(w_o.grad) is torch.Tensor and w_o.grad.shape == (H, KP)
    with torch.no_grad():
        PROJ_OPS.mlp_proj_fp6(x, w1, b1, o, w_o, None, None, A6W4, merged_act_pack=False)
    assert stubs.fwd[-1][1] is False and stubs.fwd[-1][4] is False


def test_a_frozen_pre_quantized_weight_still_returns_its_gradient_and_the_input_gets_one(
    monkeypatch, host_gfx950
):
    """The bodies compute every gradient whatever the caller needs (as for bf16 weights); autograd drops the one nothing asks for."""
    stubs = _PlanesStubs(monkeypatch)
    (w1, w2), _ = fc_weights(requires_grad=False)
    x, _, b1, _ = fc_tests._operands()
    x.requires_grad_(True)
    out = FC_OPS.mlp_fp6(x, w1, b1, w2, config=A6W4)
    out.backward(_t(M, H))
    assert len(stubs.bwd) == 1 and x.grad.shape == (M, K)
    assert not w1.requires_grad and w1.grad is None


# ── what the dispatch still refuses ──────────────────────────────────────────────────────────────────────────


def test_the_weight_still_refuses_what_no_op_serves_and_names_the_fused_ops():
    (w1, _), _ = fc_weights()
    with pytest.raises(NotImplementedError, match="mlp_fp6 and mlp_proj_fp6 on the A6W4 recipe"):
        w1 + 1
