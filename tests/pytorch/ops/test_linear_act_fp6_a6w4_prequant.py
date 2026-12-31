###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``linear_act_fp6`` and the consumer of its pending activation (``mlp_proj_fp6(act, None, None, o, w_o, None)``) under the A6W4
recipe on pre-quantized weights (``MXFP6A6W4PrequantizedWeight``).

A pre-quantized weight has the packs of an FSDP2 gather or of the planes of a flat bucket and no bf16 copy. Its dispatch routes
``linear_act_fp6_a6w4_{fwd,bwd}_impl`` and ``mlp_proj_fp6_a6w4_act_{fwd,bwd}_impl`` to ``linear_act_fp6_a6w4_planes_{fwd,bwd}_impl`` and
``mlp_proj_fp6_a6w4_act_planes_{fwd,bwd}_impl``, which run the same compositions on the kernel set with the weight's ``WeightOperand``
built from the held bytes.

Host tests (no GPU) run the real ops, custom ops, fakes, kernel set and halves over the torch-only stand-in kernels of
``a6w4_host_kernels``. They pin: the four planes ops and their fakes (against the bodies' shapes, dtypes and strides), their operand
rules, the planes bodies against the plain ones (the same kernels in the same order but the weight pack of the forward and the dgrad
pack of the backward), the routing of the plain ops on the weight (to the planes ops; never as an activation or a gradient), a
pending activation reaching either op first, and the whole block on pre-quantized parameters against the same block on bf16 weights
(bit for bit, eager and compiled, with no weight packed and the weights' gradients returned as plain bf16 tensors).

The gfx950 rows (the real kernels, one range) are in ``test_fp6_fused_ops_gfx950.py``.
"""

import importlib
import re

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.pytorch.core.backend as backend_module
import primus_turbo.pytorch.kernels.gemm.linear_act_fp6_a6w4_impl as impl
import primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_a6w4_impl as proj_impl
from primus_turbo.pytorch.core.pending_activation import ActKind, PendingActivation
from primus_turbo.pytorch.kernels.gemm.fp6_a6w4_kernel_set import A6W4KernelSet
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_prequant_impl import (
    MXFP6A6W4PrequantizedWeight,
)
from tests.pytorch.ops import a6w4_host_kernels as kernels
from tests.pytorch.ops.test_linear_act_fp6 import (
    A6W4,
    BF16,
    BIAS_FORMS,
    KO,
    KP,
    F,
    H,
    K,
    Leaves,
    M,
    N,
    _bits_equal,
    attn,
)

# the modules, not the functions the package re-exports under the same names
LIN = importlib.import_module("primus_turbo.pytorch.ops.linear_act_fp6")
PROJ = importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6")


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
def host(monkeypatch):
    """The stand-in kernels installed (with CPU kernels for the planes ops too), a pretend gfx950 device; returns the recorder."""
    calls = kernels.install(monkeypatch)
    monkeypatch.setattr(LIN, "is_gfx950_device", lambda device: True)
    monkeypatch.setattr(PROJ, "is_gfx950_device", lambda device: True)
    return calls


def prequant(w: torch.Tensor, requires_grad: bool = True):
    """``w [N, K]`` as a pre-quantized weight (a parameter): the planes are the stand-in packs of ``w`` and of ``w.T`` (the bytes the
    plain ops' kernels would write for it), as flat buffers."""
    n, k = w.shape
    w = w.detach()
    r4, rs = kernels.pack(w)
    cc, cs = kernels.pack(w.t())
    planes = [t.reshape(-1).clone() for t in (r4, rs, cc, cs)]  # fresh allocations: aligned
    weight = MXFP6A6W4PrequantizedWeight.from_planes(*planes, n, k)
    return torch.nn.Parameter(weight, requires_grad=requires_grad)


def _linear_packs(n=N, k=K):
    return dict(wq=_u8(n, k // 2), sb=_u8(n * k // 32), w_col=_u8(k, n // 2), w_col_s=_u8(k, n // 32))


def _linear_bwd_args(m=M, n=N, f=F, k=K):
    return [
        _t(m, n - f),
        _t(m, f),
        _t(m, n),
        _u8(k, m // 2),
        _u8(k, m // 32),
    ]


def _consumer_packs(h=H, kp=KP):
    return dict(
        w_oq=_u8(h, kp // 2), w_os=_u8(h * kp // 32), w_o_col=_u8(kp, h // 2), w_o_col_s=_u8(kp, h // 32)
    )


# ── the ops, their fakes and their operand rules ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "module,names",
    [
        (impl, ("linear_act_fp6_a6w4_planes_fwd_impl", "linear_act_fp6_a6w4_planes_bwd_impl")),
        (proj_impl, ("mlp_proj_fp6_a6w4_act_planes_fwd_impl", "mlp_proj_fp6_a6w4_act_planes_bwd_impl")),
    ],
)
def test_the_planes_ops_are_registered_with_fakes_under_the_primus_turbo_namespace(module, names):
    for name in names:
        assert hasattr(torch.ops.primus_turbo, name), name
        assert name in module.__all__
        assert getattr(module, name)._abstract_fn is not None
    assert "Tensor wq" in str(torch.ops.primus_turbo.linear_act_fp6_a6w4_planes_fwd_impl.default._schema)
    assert "Tensor w_oq" in str(torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_planes_fwd_impl.default._schema)


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("bias", [True, False])
def test_the_linear_planes_forward_fake_matches_the_body(host, want_grad, bias):
    p = _linear_packs()
    args = (_t(M, K), p["wq"], p["sb"], _t(N) if bias else None, want_grad)
    real = impl._linear_act_fp6_a6w4_fwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = impl.linear_act_fp6_a6w4_planes_fwd_impl(*args)
    assert len(real) == len(fake) == 3
    for r, f_ in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride())


def test_the_linear_planes_backward_fake_matches_the_body_and_takes_a_strided_activation_gradient(host):
    p = _linear_packs()
    grad_act = torch.empty(M, F + 1024, dtype=BF16)[:, :F]  # a column view of a wider gradient
    args = (_t(M, N - F), grad_act, _t(M, N), _u8(K, M // 2), _u8(K, M // 32), p["w_col"], p["w_col_s"], F)
    real = impl._linear_act_fp6_a6w4_bwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = impl.linear_act_fp6_a6w4_planes_bwd_impl(*args)
    assert len(real) == len(fake) == 3
    for r, f_ in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride())


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("merged", [True, False])
def test_the_consumer_planes_forward_fake_matches_the_body(host, want_grad, merged):
    p = _consumer_packs()
    act = torch.empty(M, F + 1024, dtype=BF16)[:, :F]
    args = (_t(M, KO), act, p["w_oq"], p["w_os"], merged, want_grad)
    real = proj_impl._mlp_proj_fp6_a6w4_act_fwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = proj_impl.mlp_proj_fp6_a6w4_act_planes_fwd_impl(*args)
    assert len(real) == len(fake) == 3
    for r, f_ in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride())


def test_the_consumer_planes_backward_fake_matches_the_body(host):
    p = _consumer_packs()
    args = (_t(M, H), _u8(KP, M // 2), _u8(KP, M // 32), p["w_o_col"], p["w_o_col_s"])
    real = proj_impl._mlp_proj_fp6_a6w4_act_bwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        fake = proj_impl.mlp_proj_fp6_a6w4_act_planes_bwd_impl(*args)
    assert len(real) == len(fake) == 2
    for r, f_ in zip(real, fake):
        assert (r.shape, r.dtype, r.stride()) == (f_.shape, f_.dtype, f_.stride())


@pytest.mark.parametrize(
    "override,match",
    [
        (dict(x=_t(M, K).float()), "bf16"),
        (dict(x=_t(300, K)), "M must be a positive multiple of 256"),
        (dict(x=_t(M, 1536)), "K of 1024"),
        (dict(wq=_t(N, K // 2)), "uint8"),
        (dict(wq=_u8(N, K // 2 + 1)), "the weight's packs must be"),
        (dict(sb=_u8(N * K // 32 - 1)), "the weight's packs must be"),
        (dict(wq=_u8(N * K // 2)), "expected 2D"),
        (dict(bias=_t(N + 1)), r"bias must be \[N\]"),
    ],
)
def test_the_linear_planes_shape_error_names_what_does_not_fit(override, match):
    p = _linear_packs()
    args = dict(x=_t(M, K), wq=p["wq"], sb=p["sb"], bias=_t(N))
    assert impl.linear_act_fp6_a6w4_planes_shape_error(**args, act_features=F) is None
    args.update(override)
    err = impl.linear_act_fp6_a6w4_planes_shape_error(**args, act_features=F)
    assert err is not None and re.search(match, err), err
    with pytest.raises(ValueError, match=match):
        impl._check_planes(**args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.linear_act_fp6_a6w4_planes_fwd_impl(*args.values(), True)


@pytest.mark.parametrize(
    "act_features,match", [(0, "act_features"), (N, "act_features"), (F + 128, "multiple of 256")]
)
def test_the_linear_planes_shape_error_checks_act_features(act_features, match):
    p = _linear_packs()
    err = impl.linear_act_fp6_a6w4_planes_shape_error(_t(M, K), p["wq"], p["sb"], None, act_features)
    assert err is not None and match in err


def test_the_linear_planes_backward_refuses_operands_that_do_not_fit(host):
    p = _linear_packs()
    ok = [*_linear_bwd_args(), p["w_col"], p["w_col_s"], F]
    impl._check_bwd_planes(*ok)
    for index, bad, match in (
        (0, _t(M, N - F + 256), "not the .* of the saved output"),
        (1, _t(M, F + 256), "not the .* of the saved output"),
        (3, _u8(K, M // 2 + 1), "x_col must be"),
        (5, _u8(K, N // 2 + 16), "w_col_s"),  # its N changes by 32, so w_col_s [K, N/32] no longer matches
        (6, _t(K, N // 32), "uint8"),
        (7, F + 128, "of the saved output"),
    ):
        args = list(ok)
        args[index] = bad
        with pytest.raises(ValueError, match=match):
            impl._check_bwd_planes(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            with pytest.raises(ValueError, match=match):
                impl.linear_act_fp6_a6w4_planes_bwd_impl(*args)


@pytest.mark.parametrize(
    "override,match",
    [
        (dict(o=_t(M, KO).float()), "bf16"),
        (dict(o=_t(300, KO), act=_t(300, F)), "M must be a positive multiple of 256"),
        (dict(o=_t(M + 256, KO)), "M mismatch"),
        (dict(w_oq=_u8(H, KP // 2 + 1)), "Ko \\+ F mismatch"),
        (dict(w_os=_u8(H * KP // 32 - 1)), "Ko \\+ F mismatch"),
        (dict(w_oq=_t(H, KP // 2)), "uint8"),
        (dict(act=_t(M, F).t().contiguous().t()), "unit column stride"),
        (
            dict(o=_t(M, 1536), w_oq=_u8(H, (1536 + F) // 2), w_os=_u8(H * (1536 + F) // 32)),
            "F and Ko must be",
        ),
    ],
)
def test_the_consumer_planes_shape_error_names_what_does_not_fit(override, match):
    p = _consumer_packs()
    args = dict(o=_t(M, KO), act=_t(M, F), w_oq=p["w_oq"], w_os=p["w_os"])
    assert proj_impl.mlp_proj_fp6_a6w4_act_planes_shape_error(**args) is None
    args.update(override)
    err = proj_impl.mlp_proj_fp6_a6w4_act_planes_shape_error(**args)
    assert err is not None and match.replace("\\", "") in err, err
    with pytest.raises(ValueError, match=match):
        proj_impl._check_act_planes(**args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            proj_impl.mlp_proj_fp6_a6w4_act_planes_fwd_impl(*args.values(), True, True)


def test_the_consumer_planes_backward_refuses_operands_that_do_not_fit(host):
    p = _consumer_packs()
    ok = [_t(M, H), _u8(KP, M // 2), _u8(KP, M // 32), p["w_o_col"], p["w_o_col_s"]]
    proj_impl._check_act_bwd_planes(*ok)
    for index, bad, match in (
        (0, _t(M, H + 256), "not one forward's shapes"),
        (1, _u8(KP, M // 4), "cat_col must be"),
        (3, _u8(KP, H // 2 + 1), "not one forward's shapes"),
        (4, _t(KP, H // 32), "uint8"),
    ):
        args = list(ok)
        args[index] = bad
        with pytest.raises(ValueError, match=match):
            proj_impl._check_act_bwd_planes(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            with pytest.raises(ValueError, match=match):
                proj_impl.mlp_proj_fp6_a6w4_act_planes_bwd_impl(*args)


@pytest.mark.parametrize(
    "m,k,match",
    [
        (0, K, r"M must be a positive multiple of 256.*M=0"),
        (M, 0, r"K must be a positive multiple of 1024.*K=0"),
        (0, 0, r"M must be a positive multiple of 256.*M=0"),
    ],
    ids=["M=0", "K=0", "M=0-K=0"],
)
def test_a_zero_size_is_refused_by_the_linear_planes_backward_before_any_kernel_or_packer_runs(
    host, m, k, match
):
    """The pre-quantized backward shares ``_check_bwd_packs_and_shapes`` with the plain one, and 0 is a multiple of every tile, so a
    zero M or K passed the ``%`` test of both. The refusal lives in that shared helper; this pins it for the pre-quantized form (the
    check, the body and the op's fake), with the stand-in kernels and packers uncalled."""
    p = _linear_packs(k=k)
    args = [*_linear_bwd_args(m=m, k=k), p["w_col"], p["w_col_s"], F]
    with pytest.raises(ValueError, match=match):
        impl._check_bwd_planes(*args)
    with pytest.raises(ValueError, match=match):
        impl._linear_act_fp6_a6w4_bwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.linear_act_fp6_a6w4_planes_bwd_impl(*args)
    assert host.log == []


@pytest.mark.parametrize(
    "m,h,kp,match",
    [
        (0, H, KP, r"M must be a positive multiple of 256.*M=0"),
        (M, 0, KP, r"H must be a positive multiple of 256.*H=0"),
        (M, H, 0, r"Ko \+ F must be a positive multiple of 1024.*Ko \+ F=0"),
        (0, 0, 0, r"M must be a positive multiple of 256.*M=0"),
    ],
    ids=["M=0", "H=0", "Ko+F=0", "M=0-H=0-Ko+F=0"],
)
def test_a_zero_size_is_refused_by_the_consumer_planes_backward_before_a_kernel_set_is_built(
    host, monkeypatch, m, h, kp, match
):
    """The pre-quantized out-projection backward shares ``_check_act_bwd_packs`` with the plain one (the helper both checks call after
    their own operand rules), so the refusal of a zero M, H or Ko + F has to live there and not in the plain check. This pins it for the
    pre-quantized form: the check, the body with the kernel set guarded, and the op's fake."""

    def tripwire(*args, **kwargs):
        raise AssertionError("a kernel set was built for a zero-sized operand")

    monkeypatch.setattr(proj_impl, "A6W4KernelSet", tripwire)
    p = _consumer_packs(h=h, kp=kp)
    args = [_t(m, h), _u8(kp, m // 2), _u8(kp, m // 32), p["w_o_col"], p["w_o_col_s"]]
    with pytest.raises(ValueError, match=match):
        proj_impl._check_act_bwd_planes(*args)
    with pytest.raises(ValueError, match=match):
        proj_impl._mlp_proj_fp6_a6w4_act_bwd_planes(*args)
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            proj_impl.mlp_proj_fp6_a6w4_act_planes_bwd_impl(*args)
    assert host.log == []


@pytest.mark.parametrize("m,k", [(M, K), (512, 2048)])
def test_the_linear_planes_backward_check_still_takes_positive_aligned_sizes(m, k):
    p = _linear_packs(k=k)
    impl._check_bwd_planes(*_linear_bwd_args(m=m, k=k), p["w_col"], p["w_col_s"], F)


@pytest.mark.parametrize("m,h,kp", [(M, H, KP), (512, 768, 4096)])
def test_the_consumer_planes_backward_check_still_takes_positive_aligned_sizes(m, h, kp):
    p = _consumer_packs(h=h, kp=kp)
    proj_impl._check_act_bwd_planes(_t(m, h), _u8(kp, m // 2), _u8(kp, m // 32), p["w_o_col"], p["w_o_col_s"])


# ── the planes bodies against the plain ones ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("bias", [True, False])
def test_the_linear_planes_forward_runs_the_plain_forwards_kernels_but_the_weight_pack(host, want_grad, bias):
    x, w, b = _t(M, K), _t(N, K), _t(N) if bias else None
    plain = impl._linear_act_fp6_a6w4_fwd(x, w, b, want_grad)
    plain_names = list(host.names)
    host.log.clear()
    p = _linear_packs()
    got = impl._linear_act_fp6_a6w4_fwd_planes(x, p["wq"], p["sb"], b, want_grad)
    assert plain_names.count("quant_w") == 1 and "quant_w" not in host.names
    assert host.names == [n for n in plain_names if n != "quant_w"]  # nothing else changed, nor its order
    assert [t.shape for t in got] == [t.shape for t in plain]
    ((_, (_, n, k)),) = [c for c in host.log if c[0] == "gemm"]
    assert (n, k) == (N, K)  # ONE GEMM over all of N, on the weight's bytes


def test_the_linear_planes_backward_runs_the_plain_backwards_kernels_but_the_dgrad_pack(host):
    w = _t(N, K)
    impl._linear_act_fp6_a6w4_bwd(*_linear_bwd_args(), w, F)
    plain_names = list(host.names)
    host.log.clear()
    p = _linear_packs()
    out = impl._linear_act_fp6_a6w4_bwd_planes(*_linear_bwd_args(), p["w_col"], p["w_col_s"], F)
    assert plain_names.count("w_col") == 1 and "w_col" not in host.names
    assert host.names == [n for n in plain_names if n != "w_col"]
    assert [t.shape for t in out] == [(M, K), (N, K), (N,)]


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("merged", [True, False])
def test_the_consumer_planes_forward_runs_the_plain_forwards_kernels_but_the_weight_pack(
    host, want_grad, merged
):
    o, act, w_o = _t(M, KO), _t(M, F), _t(H, KP)
    plain = proj_impl._mlp_proj_fp6_a6w4_act_fwd(o, act, w_o, merged, want_grad)
    plain_names = list(host.names)
    host.log.clear()
    p = _consumer_packs()
    got = proj_impl._mlp_proj_fp6_a6w4_act_fwd_planes(o, act, p["w_oq"], p["w_os"], merged, want_grad)
    assert plain_names.count("quant_w") == 1 and "quant_w" not in host.names
    assert host.names == [n for n in plain_names if n != "quant_w"]
    assert [t.shape for t in got] == [t.shape for t in plain]


def test_the_consumer_planes_backward_runs_the_plain_backwards_kernels_but_the_dgrad_pack(host):
    w_o = _t(H, KP)
    args = (_t(M, H), _u8(KP, M // 2), _u8(KP, M // 32))
    proj_impl._mlp_proj_fp6_a6w4_act_bwd(*args, w_o)
    plain_names = list(host.names)
    host.log.clear()
    p = _consumer_packs()
    out = proj_impl._mlp_proj_fp6_a6w4_act_bwd_planes(*args, p["w_o_col"], p["w_o_col_s"])
    assert plain_names.count("w_col") == 1 and "w_col" not in host.names
    assert host.names == [n for n in plain_names if n != "w_col"]
    assert [t.shape for t in out] == [(M, KP), (H, KP)]


# ── the dispatch of the pre-quantized weight ─────────────────────────────────────────────────────────────────


def test_the_plain_linear_ops_on_a_pre_quantized_weight_run_the_planes_bodies_and_equal_the_bf16_weights(
    host,
):
    torch.manual_seed(0)
    x, w, b = torch.randn(M, K, dtype=BF16), torch.randn(N, K, dtype=BF16) * 0.05, torch.randn(N, dtype=BF16)
    weight = prequant(w, requires_grad=False)
    plain = torch.ops.primus_turbo.linear_act_fp6_a6w4_fwd_impl(x, w, b, True)
    assert host.names.count("quant_w") == 1
    host.log.clear()
    got = torch.ops.primus_turbo.linear_act_fp6_a6w4_fwd_impl(x, weight, b, True)
    assert "quant_w" not in host.names  # nothing packs a weight
    assert all(_bits_equal(a, c) for a, c in zip(got, plain))
    # keywords as well as positions (the dispatch binds both)
    torch.ops.primus_turbo.linear_act_fp6_a6w4_fwd_impl(x, weight, bias=b, want_grad=False)
    host.log.clear()
    bwd = [torch.randn(M, N - F, dtype=BF16), torch.randn(M, F, dtype=BF16), plain[0], plain[1], plain[2]]
    want = torch.ops.primus_turbo.linear_act_fp6_a6w4_bwd_impl(*bwd, w, F)
    host.log.clear()
    got = torch.ops.primus_turbo.linear_act_fp6_a6w4_bwd_impl(*bwd, weight, F)
    assert "w_col" not in host.names
    assert all(_bits_equal(a, c) for a, c in zip(got, want))


def test_the_plain_consumer_ops_on_a_pre_quantized_weight_run_the_planes_bodies_and_equal_the_bf16_weight(
    host,
):
    torch.manual_seed(1)
    o, act = torch.randn(M, KO, dtype=BF16), torch.randn(M, F, dtype=BF16)
    w_o = torch.randn(H, KP, dtype=BF16) * 0.05
    weight = prequant(w_o, requires_grad=False)
    plain = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_fwd_impl(o, act, w_o, True, True)
    host.log.clear()
    got = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_fwd_impl(o, act, weight, True, True)
    assert "quant_w" not in host.names
    assert all(_bits_equal(a, c) for a, c in zip(got, plain))
    g = torch.randn(M, H, dtype=BF16)
    want = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_bwd_impl(g, plain[1], plain[2], w_o)
    host.log.clear()
    got = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_bwd_impl(g, plain[1], plain[2], weight)
    assert "w_col" not in host.names
    assert all(_bits_equal(a, c) for a, c in zip(got, want))


def test_a_pending_activation_reaches_the_consumer_whichever_dispatch_sees_it_first(host):
    """The consumer's input is a ``PendingActivation`` (its dispatch calls the op again with the pre-activation) and its weight a
    pre-quantized one: the op takes the pending activation by either of the two routes."""
    torch.manual_seed(2)
    o, pre = torch.randn(M, KO, dtype=BF16), torch.randn(M, F, dtype=BF16)
    w_o = torch.randn(H, KP, dtype=BF16) * 0.05
    weight = prequant(w_o, requires_grad=False)
    want = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_fwd_impl(o, pre, w_o, True, True)
    pending = PendingActivation(pre, ActKind.GELU_TANH, None, A6W4KernelSet.name)
    host.log.clear()
    got = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_fwd_impl(
        o, pending, weight, True, True
    )  # the activation first
    assert "quant_w" not in host.names and all(_bits_equal(a, c) for a, c in zip(got, want))
    q, s = kernels.pack(w_o)
    got = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_planes_fwd_impl(
        o, pending, q, s.reshape(-1), True, True
    )  # the planes op itself
    assert all(_bits_equal(a, c) for a, c in zip(got, want))
    wrong = PendingActivation(pre, ActKind.GELU_TANH, torch.zeros(F, dtype=BF16), A6W4KernelSet.name)
    with pytest.raises(ValueError, match="carries no bias"):
        torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_fwd_impl(o, wrong, weight, True, True)


@pytest.mark.parametrize("op", ["linear_fwd", "linear_bwd", "consumer_fwd", "consumer_bwd"])
def test_a_pre_quantized_weight_is_refused_as_an_activation_or_a_gradient(host, op):
    weight = prequant(torch.randn(N, K, dtype=BF16) * 0.05, requires_grad=False)
    w_o = prequant(torch.randn(H, KP, dtype=BF16) * 0.05, requires_grad=False)
    as_activation = prequant(
        torch.randn(M, K, dtype=BF16) * 0.05, requires_grad=False
    )  # weight-shaped, standing where x goes
    calls = {
        "linear_fwd": lambda: torch.ops.primus_turbo.linear_act_fp6_a6w4_fwd_impl(
            as_activation, weight, None, True
        ),
        "linear_bwd": lambda: torch.ops.primus_turbo.linear_act_fp6_a6w4_bwd_impl(
            as_activation, _t(M, F), _t(M, N), _u8(K, M // 2), _u8(K, M // 32), weight, F
        ),
        "consumer_fwd": lambda: torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_fwd_impl(
            as_activation, _t(M, F), w_o, True, True
        ),
        "consumer_bwd": lambda: torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_bwd_impl(
            as_activation, _u8(KP, M // 2), _u8(KP, M // 32), w_o
        ),
    }
    with pytest.raises(NotImplementedError, match="activation or a gradient"):
        calls[op]()
    assert host.log == []  # refused before any kernel


def test_the_fake_of_the_plain_ops_on_pre_quantized_weights_is_the_planes_fake(host):
    weight = prequant(torch.randn(N, K, dtype=BF16) * 0.05, requires_grad=False)
    w_o = prequant(torch.randn(H, KP, dtype=BF16) * 0.05, requires_grad=False)
    with FakeTensorMode(allow_non_fake_inputs=True):
        out, xc, xcs = torch.ops.primus_turbo.linear_act_fp6_a6w4_fwd_impl(_t(M, K), weight, None, True)
        gx, gw, gb = torch.ops.primus_turbo.linear_act_fp6_a6w4_bwd_impl(*_linear_bwd_args(), weight, F)
        o2, cc, ccs = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_fwd_impl(
            _t(M, KO), _t(M, F), w_o, True, True
        )
        gcat, gwo = torch.ops.primus_turbo.mlp_proj_fp6_a6w4_act_bwd_impl(
            _t(M, H), _u8(KP, M // 2), _u8(KP, M // 32), w_o
        )
    assert (out.shape, xc.shape) == ((M, N), (K, M // 2))
    assert (gx.shape, gw.shape, gb.shape) == ((M, K), (N, K), (N,))
    assert (o2.shape, cc.shape, gcat.shape, gwo.shape) == ((M, H), (KP, M // 2), (M, KP), (H, KP))


# ── the whole block on pre-quantized parameters ──────────────────────────────────────────────────────────────


def run_block(leaves: Leaves, w, w_o, merged=True, compiled=False):
    """Forward and backward of the block ``linear_act_fp6`` -> attention stand-in -> ``mlp_proj_fp6`` on the weights ``w`` and ``w_o``
    (the leaves' own, or pre-quantized parameters): ``(out, [gradients of x, w, the bias if any, w_o])``."""

    def block():
        head, act = LIN.linear_act_fp6(leaves.x, w, leaves.bias_arg, A6W4, act_features=F)
        return PROJ.mlp_proj_fp6(act, None, None, attn(head), w_o, None, None, A6W4, merged_act_pack=merged)

    if compiled:
        import torch._dynamo as dynamo

        dynamo.reset()
        block = torch.compile(block, backend="aot_eager", fullgraph=True, dynamic=False)
    out = block()
    out.backward(leaves.g)
    return out.detach(), [leaves.x.grad, w.grad, *[b.grad for b in leaves.bs], w_o.grad]


def _same(got, want, what):
    (out_a, grads_a), (out_b, grads_b) = got, want
    assert _bits_equal(out_a, out_b), f"{what}: output"
    for i, (a, b) in enumerate(zip(grads_a, grads_b)):
        assert a is not None and b is not None, f"{what}: leaf {i} has no gradient"
        assert _bits_equal(a, b), f"{what}: gradient of leaf {i}"


def _pair(bias, seed=0):
    """The block's leaves twice (same values): one with bf16 weights, one with pre-quantized parameters of the same weights."""
    plain, other = Leaves(seed, bias), Leaves(seed, bias)
    return plain, other, prequant(other.w), prequant(other.w_o)


@pytest.mark.parametrize("merged", [True, False])
@pytest.mark.parametrize("bias", BIAS_FORMS)
def test_a_block_on_pre_quantized_parameters_is_bitwise_the_block_on_bf16_weights(host, bias, merged):
    plain, other, w, w_o = _pair(bias)
    want = run_block(plain, plain.w, plain.w_o, merged)
    plain_counts = dict(host.counts())
    host.log.clear()
    got = run_block(other, w, w_o, merged)
    _same(got, want, f"pre-quantized ({bias}, merged={merged})")
    # the same kernels but the packs of the two weights: forward and backward
    counts = dict(host.counts())
    assert plain_counts.pop("quant_w") == 2 and plain_counts.pop("w_col") == 2
    assert "quant_w" not in counts and "w_col" not in counts
    assert counts == plain_counts
    for p in (w, w_o):  # the gradients come back as plain bf16 tensors of the weights' shapes
        assert type(p.grad) is torch.Tensor and p.grad.dtype == BF16 and p.grad.shape == p.shape


def test_a_block_on_pre_quantized_parameters_compiled_equals_eager(host):
    plain, other, w, w_o = _pair("act_only")
    eager = run_block(plain, *(prequant(plain.w), prequant(plain.w_o)))
    host.log.clear()
    compiled = run_block(other, w, w_o, compiled=True)
    _same(compiled, eager, "compiled vs eager on pre-quantized parameters")
    assert "quant_w" not in host.names and "w_col" not in host.names


def test_a_frozen_pre_quantized_weight_still_runs_and_the_input_gets_its_gradient(host):
    leaves = Leaves(0, "none")
    weight = prequant(leaves.w, requires_grad=False)
    head, act = LIN.linear_act_fp6(leaves.x, weight, None, A6W4, act_features=F)
    out = PROJ.mlp_proj_fp6(act, None, None, attn(head), leaves.w_o, None, None, A6W4)
    out.backward(leaves.g)
    assert leaves.x.grad is not None and leaves.x.grad.shape == (M, K)
    assert weight.grad is None


def test_a_pre_quantized_weight_takes_no_main_grad_arguments(host):
    leaves = Leaves(0, "none")
    weight = prequant(leaves.w)
    with pytest.raises(ValueError, match="not supported by the A6W4 recipe"):
        LIN.linear_act_fp6(leaves.x, weight, None, A6W4, act_features=F, fuse_bgrad_accum_pattern="megatron")


def test_the_weight_still_refuses_what_no_op_serves_and_names_the_fused_ops():
    weight = prequant(torch.randn(N, K, dtype=BF16), requires_grad=False)
    with pytest.raises(NotImplementedError, match="linear_act_fp6 on the A6W4 recipe"):
        weight + 1
