###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``gemm_fp8`` with an MXFP8 forward and an MXFP4 backward (``Float8QuantConfig.dgrad_format`` /
``wgrad_format`` = ``E2M1_X2``, ``fp4_backward``).

The MXFP4 backward is ``gemm_fp4``'s own, so the gradients are compared to ``gemm_fp4``'s byte for byte,
not to a tolerance.
"""

import dataclasses
import importlib

import pytest
import torch
import torch._dynamo.testing

import primus_turbo.common.envs as _envs
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig,
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp4_support,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor
from primus_turbo.pytorch.ops import gemm_fp4, gemm_fp8
from primus_turbo.pytorch.ops.grouped_gemm_fp8 import grouped_gemm_fp8
from primus_turbo.pytorch.ops.grouped_mlp_fp8 import grouped_mlp_fp8
from primus_turbo.pytorch.ops.quantization import set_sr_seed
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    _det_seed,
    check_determinism,
    dense_ref,
    make_generator,
    randn,
    require_gfx950,
    require_mxfp4,
    require_mxfp8,
)

_gemm_fp8_module = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp8")
_gemm_fp4_impl_module = importlib.import_module("primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl")
_low_precision_module = importlib.import_module("primus_turbo.pytorch.core.low_precision")

_SHAPES = [(512, 768, 1024), (256, 1536, 512), (1024, 512, 2048)]  # M, N, K: non-square on purpose
_SR_SEED = 20261212


def _mx8(**kwargs) -> Float8QuantConfig:
    return Float8QuantConfig(
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        **kwargs,
    )


def _mx8_fp4_bwd(fp4: Float4QuantConfig = None) -> Float8QuantConfig:
    return _mx8(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2, fp4_backward=fp4)


def _inputs(m, n, k, seed=0, dtype=torch.bfloat16):
    gen = make_generator(seed)
    return (
        randn((m, k), dtype, gen),
        randn((n, k), dtype, gen),
        randn((m, n), dtype, gen),
    )


def _fwd_bwd(fn, config, x0, w0, dy, *, x_grad=True, w_grad=True, sr_seed=None, **kwargs):
    x = x0.clone().requires_grad_(x_grad)
    w = w0.clone().requires_grad_(w_grad)
    if sr_seed is not None:
        set_sr_seed(sr_seed)  # once per step, before the forward, as a training loop does
    out = fn(x, w, trans_b=True, out_dtype=x0.dtype, config=config, **kwargs)
    out.backward(dy)
    return out.detach(), x.grad, w.grad


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


@pytest.fixture
def dispatch_state():
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield
    GlobalBackendManager.reset()
    reset_dispatch_report()


def _calls(dispatcher: str) -> int:
    return sum(r["calls"] for r in dispatch_report() if r["dispatcher"] == dispatcher)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_config_defaults_keep_the_backward_in_the_forward_format():
    config = _mx8()
    assert (config.dgrad_format, config.wgrad_format, config.fp4_backward) == (None, None, None)
    assert not config.mxfp4_backward()
    names = [f.name for f in dataclasses.fields(Float8QuantConfig)]
    assert names[:6] == ["format", "granularity", "strategy", "scale_dtype", "block_size", "default_backend"]
    assert names[6:] == ["dgrad_format", "wgrad_format", "fp4_backward"]


def test_config_accepts_the_fp4_backward():
    assert _mx8_fp4_bwd().mxfp4_backward()
    fp4 = Float4QuantConfig(use_gradient_sr=True, scale_rounding_mode=1, default_backend=BackendType.FLYDSL)
    assert _mx8_fp4_bwd(fp4).fp4_backward is fp4


@pytest.mark.parametrize(
    "kwargs, match",
    [
        # E2M1_X2 only with MX_BLOCKWISE or TENSORWISE (ROWWISE has no MXFP4 recipe)
        (
            dict(
                granularity=ScalingGranularity.ROWWISE,
                dgrad_format=Format.E2M1_X2,
                wgrad_format=Format.E2M1_X2,
            ),
            "MX_BLOCKWISE",
        ),
        # v1: dgrad_format == wgrad_format
        (dict(granularity=ScalingGranularity.MX_BLOCKWISE, dgrad_format=Format.E2M1_X2), "dgrad_format =="),
        (dict(granularity=ScalingGranularity.MX_BLOCKWISE, wgrad_format=Format.E2M1_X2), "dgrad_format =="),
        # HYBRID's E5M2 gradients would be ignored by an MXFP4 backward
        (
            dict(
                granularity=ScalingGranularity.MX_BLOCKWISE,
                format=Format.HYBRID,
                dgrad_format=Format.E2M1_X2,
                wgrad_format=Format.E2M1_X2,
            ),
            "HYBRID",
        ),
        # only None or E2M1_X2
        (dict(dgrad_format=Format.E4M3, wgrad_format=Format.E4M3), "None or E2M1_X2"),
        (dict(dgrad_format="fp4", wgrad_format="fp4"), "None or E2M1_X2"),
        # fp4_backward only with an FP4 backward, and only a Float4QuantConfig
        (dict(granularity=ScalingGranularity.MX_BLOCKWISE, fp4_backward=Float4QuantConfig()), "only read"),
        (
            dict(
                granularity=ScalingGranularity.MX_BLOCKWISE,
                dgrad_format=Format.E2M1_X2,
                wgrad_format=Format.E2M1_X2,
                fp4_backward="sr",
            ),
            "Float4QuantConfig or None",
        ),
    ],
)
def test_config_validation(kwargs, match):
    if kwargs.get("granularity") == ScalingGranularity.MX_BLOCKWISE:
        kwargs = dict(block_size=32, scale_dtype=ScaleDtype.E8M0, **kwargs)
    with pytest.raises(ValueError, match=match):
        Float8QuantConfig(**kwargs)


def test_config_fx_repr_hash_and_equality_nest_the_fp4_config():
    fp4 = Float4QuantConfig(use_gradient_sr=True, default_backend=BackendType.FLYDSL, scale_rounding_mode=2)
    configs = [
        _mx8(),
        _mx8_fp4_bwd(),
        _mx8_fp4_bwd(fp4),
        _mx8_fp4_bwd(Float4QuantConfig(use_preshuffle=True)),
    ]
    for config in configs:
        source, globals_ = config.__fx_repr__()
        assert eval(source, dict(globals_)) == config
        assert hash(config) == hash(dataclasses.replace(config))
    assert len(set(configs)) == len(configs)
    # An FP4 config that differs only in a nested field is a different graph constant.
    assert _mx8_fp4_bwd(Float4QuantConfig()) != _mx8_fp4_bwd(Float4QuantConfig(use_gradient_sr=True))


def test_hybrid_is_still_accepted_without_an_fp4_backward():
    assert _mx8(format=Format.HYBRID).format == Format.HYBRID


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2),
        dict(
            dgrad_format=Format.E2M1_X2,
            wgrad_format=Format.E2M1_X2,
            fp4_backward=Float4QuantConfig(use_gradient_sr=True),
        ),
    ],
    ids=["formats", "formats+fp4_backward"],
)
def test_grouped_ops_reject_the_fp4_backward_fields(kwargs):
    """One config shared by dense and grouped layers must not give MXFP4 gradients on the dense layers and
    MXFP8 on the experts without a word: the grouped ops raise (CPU: the check runs before any tensor is read)."""
    config = _mx8(**kwargs)
    x, w, lens = torch.zeros(1, 1), torch.zeros(1, 1, 1), torch.ones(1, dtype=torch.int64)
    with pytest.raises(ValueError, match="grouped_gemm_fp8"):
        grouped_gemm_fp8(x, w, lens, config=config)
    with pytest.raises(ValueError, match="grouped_mlp_fp8"):
        grouped_mlp_fp8(x, w, w, lens, torch.ones(1), config=config)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------
def test_unsupported_hardware_raises_instead_of_falling_back():
    """No mock: on a device without MXFP4 (gfx942, the Turbo CI architecture) the call raises. It does so through
    the MXFP8 support assert at the top of ``FP8GemmMXFunction.forward``, which comes first; both checks are
    ``>= gfx950`` today."""
    supported, _ = check_mxfp4_support()
    if supported:
        pytest.skip("runs where MXFP4 is not supported")
    x0, w0, _ = _inputs(256, 256, 256)
    with pytest.raises((AssertionError, RuntimeError)):
        gemm_fp8(x0, w0, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())


def test_pretending_to_be_gfx942_goes_through_the_real_support_checks(monkeypatch):
    """The real ``check_mxfp8_support`` / ``check_mxfp4_support`` on a faked gfx942 compute capability (this
    runs on gfx950 too): the call raises and nothing falls back to an MXFP8 backward."""
    require_mxfp8()
    monkeypatch.setattr(_low_precision_module, "get_device_compute_capability", lambda: (9, 4))
    assert not check_mxfp4_support()[0]
    x0, w0, _ = _inputs(256, 256, 256)
    with pytest.raises(AssertionError, match="gfx950"):
        gemm_fp8(x0, w0, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())


def test_the_mxfp4_support_check_of_the_new_path_raises(monkeypatch):
    """The new path's own check, reached by faking MXFP4 support off while MXFP8 stays on (the two checks
    agree on real hardware today, so this branch is defensive)."""
    require_mxfp8()
    monkeypatch.setattr(_gemm_fp8_module, "check_mxfp4_support", lambda: (False, "no MXFP4 here"))
    x0, w0, _ = _inputs(256, 256, 256)
    with pytest.raises(RuntimeError, match="no MXFP4 here"):
        gemm_fp8(x0, w0, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())


def test_gfx1250_raises_not_implemented(monkeypatch):
    """gfx1250 has MXFP8 but no MXFP4 quantizer: the new path refuses (faked on gfx950; there is no gfx1250 CI)."""
    require_mxfp8()
    monkeypatch.setattr(_gemm_fp8_module, "is_gfx1250", lambda: True)
    x0, w0, _ = _inputs(256, 256, 256)
    with pytest.raises(NotImplementedError, match="gfx1250"):
        gemm_fp8(x0, w0, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())


def test_k_mismatch_is_refused():
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(256, 256, 256)
    with pytest.raises(ValueError, match="share K"):
        gemm_fp8(x0, w0[:, :128].contiguous(), trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())


@pytest.mark.parametrize("operand", ["a", "b"])
@pytest.mark.parametrize("op", ["gemm_fp4", "gemm_fp8_fp4_backward"])
def test_non_contiguous_operands_are_refused_not_copied(op, operand):
    """Like ``gemm_fp4`` (and unlike the all-MXFP8 path, which copies), the new path does not call
    ``.contiguous()`` on an operand: a non-contiguous one is refused by the quantizer, in both ops
    (``ValueError`` from the new path, ``AssertionError`` from ``gemm_fp4``). A variant that copies it silently
    makes the new path succeed and fails here."""
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(256, 256, 256)
    x, w = x0.t().contiguous().t(), w0.t().contiguous().t()  # same values, column-major strides
    assert not x.is_contiguous() and not w.is_contiguous()
    args = (x, w0) if operand == "a" else (x0, w)
    fn, config = (gemm_fp4, Float4QuantConfig()) if op == "gemm_fp4" else (gemm_fp8, _mx8_fp4_bwd())
    with pytest.raises((ValueError, AssertionError), match="contiguous"):
        fn(*args, trans_b=True, out_dtype=x0.dtype, config=config)


@pytest.mark.parametrize(
    "m, n",
    [(512, 1000), (512, 272), (512, 1008)],
    ids=["N1000", "N272", "N1008"],
)
def test_unservable_shape_raises_in_forward_not_in_backward(m, n):
    """The gradient quantizer needs N in multiples of 32 (N = 272 and N = 1008 pass a multiple-of-16 check and
    then fail in backward): the new path says so in forward, before any activation is saved. (M needs no
    check: the path pads it, see the token-padding tests.)"""
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(m, n, 512)
    x, w = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    with pytest.raises(ValueError, match="multiple of"):
        gemm_fp8(x, w, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())


@pytest.mark.parametrize(
    "m, n, k, output",
    [(131072, 2048, 16384, "dX [M, K]"), (1024, 131072, 16384, "dW [N, K]")],
    ids=["dX_2p31", "dW_2p31"],
)
def test_preshuffled_backward_output_of_2p31_elements_is_refused_in_forward(m, n, k, output):
    """With use_preshuffle only AITER can run the backward GEMMs, and it refuses an output of 2**31 elements: the
    forward raises a ValueError first, before any kernel runs (meta tensors: no kernel could), naming the output
    and the way round it."""
    x = torch.empty((m, k), dtype=torch.bfloat16, device="meta", requires_grad=True)
    w = torch.empty((n, k), dtype=torch.bfloat16, device="meta", requires_grad=True)
    config = _mx8_fp4_bwd(Float4QuantConfig(use_preshuffle=True))
    with pytest.raises(ValueError, match=r"2\*\*31") as info:
        gemm_fp8(x, w, trans_b=True, out_dtype=torch.bfloat16, config=config)
    message = str(info.value)
    assert output in message
    assert "use_preshuffle=False" in message and "split the micro-batch" in message


@pytest.mark.parametrize("use_preshuffle", [False, True])
@pytest.mark.parametrize(
    "m, n, k",
    [(130048, 2048, 16384), (130048, 16384, 2048), (131072, 16384, 2048), (1024, 131008, 16384)],
    ids=["x_below", "dY_below", "dY_2p31", "dW_below"],
)
def test_shapes_the_size_check_accepts(m, n, k, use_preshuffle):
    """130048 x 16384 = 2,130,706,432 elements is below 2**31, and grad_out [M, N] has no limit: the size check
    raises nothing (shape-only), with either setting."""
    x = torch.empty((m, k), dtype=torch.bfloat16, device="meta")
    w = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
    _gemm_fp8_module._check_fp4_backward_servable(x, w, use_preshuffle)


@pytest.mark.parametrize(
    "m, n, k", [(131072, 2048, 16384), (1024, 131072, 16384)], ids=["dX_2p31", "dW_2p31"]
)
def test_backward_outputs_of_2p31_elements_pass_the_forward_check_without_preshuffle(m, n, k):
    """Without use_preshuffle the dispatcher runs such an output on FlyDSL, so the forward does not refuse it."""
    x = torch.empty((m, k), dtype=torch.bfloat16, device="meta")
    w = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
    _gemm_fp8_module._check_fp4_backward_servable(x, w, False)


def test_size_check_reads_the_layout_first():
    """A layout the MX path does not take (trans_b=False) gets the layout error, not a misleading N error from
    reading b [K, N] as [N, K]."""
    x = torch.empty((256, 272), dtype=torch.bfloat16, device="meta", requires_grad=True)
    w = torch.empty((272, 256), dtype=torch.bfloat16, device="meta", requires_grad=True)
    # trans_b=False: no N error
    _gemm_fp8_module._check_fp4_backward_call(x, w, False, False, _mx8_fp4_bwd(), torch.bfloat16)
    with pytest.raises(ValueError, match="multiple of 32"):
        _gemm_fp8_module._check_fp4_backward_call(x, w, False, True, _mx8_fp4_bwd(), torch.bfloat16)


def test_fp4_backends_refuse_outputs_of_2p31_elements():
    """hipBLASLt and AITER refuse an FP4 GEMM whose output has 2**31 elements or more (FlyDSL does not), in the
    stock implementation and in the one the selector loaded. Importing the other packaged implementation would
    register ``primus_turbo::gemm_fp4_impl`` again and switch the process to it, so it is not imported here."""
    from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl as selector
    from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl_stock

    impls = {gemm_fp4_impl_stock, selector._implementation}

    def ops(m, n, k=8192):
        a = torch.empty((m, k // 2), dtype=torch.float4_e2m1fn_x2, device="meta")
        b = torch.empty((n, k // 2), dtype=torch.float4_e2m1fn_x2, device="meta")
        return a, b

    for impl in impls:
        assert impl.fp4_gemm_out_fits(*ops(262144 - 128, 8192), torch.bfloat16)
        assert not impl.fp4_gemm_out_fits(*ops(262144, 8192), torch.bfloat16)
        assert impl.fp4_gemm_out_fits(*ops(131072 - 128, 8192), torch.float32)
        assert not impl.fp4_gemm_out_fits(*ops(131072, 8192), torch.float32)
    if not torch.cuda.is_available():
        return
    require_mxfp4()
    args = dict(trans_a=False, trans_b=True, out_dtype=torch.bfloat16, trans_c=False)
    for impl in impls:
        for backend in (impl.GEMMFP4HipBLASLtBackend, impl.GEMMFP4AITERBackend):
            for m, fits in ((262144 - 128, True), (262144, False)):
                a, b = ops(m, 8192)
                scale = torch.empty((1, 1), dtype=torch.uint8, device="meta")
                got = backend.can_handle(
                    a, scale, b=b, b_scale_inv=scale, granularity=ScalingGranularity.MX_BLOCKWISE, **args
                )
                if fits:
                    continue  # other conditions (the device) decide; only the refusal is pinned
                assert got is False, (impl.__name__, backend.__name__)
        # hipBLASLt accumulating into an fp32 buffer: the limit is on its bytes, 2**30 elements
        a, b = ops(131072, 8192)
        acc = torch.empty((131072, 8192), dtype=torch.float32, device="meta")
        scale = torch.empty((1, 1), dtype=torch.uint8, device="meta")
        got = impl.GEMMFP4HipBLASLtBackend.can_handle(
            a,
            scale,
            b=b,
            b_scale_inv=scale,
            granularity=ScalingGranularity.MX_BLOCKWISE,
            inplace_add_to_out=True,
            out=acc,
            **args,
        )
        assert got is False, impl.__name__


def _free_gib() -> float:
    """Free GPU memory, after returning this process's cached blocks (earlier tests on the same worker would
    otherwise count as used)."""
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    return torch.cuda.mem_get_info()[0] / 2**30


def test_grad_out_past_2p31_elements_runs():
    """grad_out [M, N] past 2**31 elements, on the default backends: the output and dX equal the same call on
    the two row halves byte for byte (rows are independent), and dW the sum of the halves' dW to within the
    summation order."""
    require_mxfp4()
    require_mxfp8()
    if _free_gib() < 48:
        pytest.skip("needs about 48 GiB of free GPU memory")
    m, n, k = 262144 + 1024, 8192, 1024  # 2**31 + 2**23 elements in grad_out; halves of 131584 rows
    assert m * n > 2**31
    x0, w0, dy = _inputs(m, n, k, seed=5)
    config = _mx8_fp4_bwd()
    out, dx, dw = _fwd_bwd(gemm_fp8, config, x0, w0, dy)
    h = m // 2
    dw_sum = torch.zeros_like(dw, dtype=torch.float32)
    for rows in (slice(0, h), slice(h, m)):
        out_h, dx_h, dw_h = _fwd_bwd(gemm_fp8, config, x0[rows], w0, dy[rows])
        assert torch.equal(out[rows], out_h) and torch.equal(dx[rows], dx_h)
        dw_sum += dw_h.float()
        del out_h, dx_h, dw_h
    assert ((dw.float() - dw_sum).norm() / dw_sum.norm()).item() < 1e-2


def test_x_past_2p31_elements_runs_on_flydsl():
    """x [M, K] past 2**31 elements without preshuffle: dX [M, K] has 2**31 elements or more, which hipBLASLt and
    AITER refuse, so dispatch runs it on FlyDSL. The output and dX equal the same call on the two row halves, with
    the backward pinned to FlyDSL (the halves fit every backend), byte for byte, and dW the sum of the halves' dW to
    within the summation order."""
    require_mxfp4()
    require_mxfp8()
    if _free_gib() < 48:
        pytest.skip("needs about 48 GiB of free GPU memory")
    m, n, k = 262144 + 1024, 1024, 8192  # x and dX: 2**31 + 2**23 elements; halves of 131584 rows
    assert m * k > 2**31
    x0, w0, dy = _inputs(m, n, k, seed=6)
    out, dx, dw = _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(), x0, w0, dy)
    flydsl = _mx8_fp4_bwd(Float4QuantConfig(default_backend=BackendType.FLYDSL))
    h = m // 2
    dw_sum = torch.zeros_like(dw, dtype=torch.float32)
    for rows in (slice(0, h), slice(h, m)):
        out_h, dx_h, dw_h = _fwd_bwd(gemm_fp8, flydsl, x0[rows], w0, dy[rows])
        assert torch.equal(out[rows], out_h) and torch.equal(dx[rows], dx_h)
        dw_sum += dw_h.float()
        del out_h, dx_h, dw_h
    assert ((dw.float() - dw_sum).norm() / dw_sum.norm()).item() < 1e-2


def test_weight_gradient_past_2p31_elements_runs_on_flydsl():
    """w and dW [N, K] past 2**31 elements without preshuffle: hipBLASLt and AITER refuse the dW GEMM, so dispatch
    runs it on FlyDSL. The output columns and dW rows equal the same call on the two halves of the weight's rows,
    with the backward pinned to FlyDSL, byte for byte (they are independent), and dX the sum of the halves' dX to
    within the summation order."""
    require_mxfp4()
    require_mxfp8()
    if _free_gib() < 48:
        pytest.skip("needs about 48 GiB of free GPU memory")
    m, n, k = 1024, 131072 + 1024, 16384  # w and dW: 2**31 + 2**24 elements; halves of 66048 rows
    assert n * k > 2**31
    x0, w0, dy = _inputs(m, n, k, seed=7)
    out, dx, dw = _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(), x0, w0, dy)
    flydsl = _mx8_fp4_bwd(Float4QuantConfig(default_backend=BackendType.FLYDSL))
    h = n // 2
    dx_sum = torch.zeros_like(dx, dtype=torch.float32)
    for rows in (slice(0, h), slice(h, n)):
        out_h, dx_h, dw_h = _fwd_bwd(gemm_fp8, flydsl, x0, w0[rows], dy[:, rows].contiguous())
        assert torch.equal(out[:, rows], out_h) and torch.equal(dw[rows], dw_h)
        dx_sum += dx_h.float()
        del out_h, dx_h, dw_h
    assert ((dx.float() - dx_sum).norm() / dx_sum.norm()).item() < 1e-2


def test_gemm_fp4_output_past_2p31_elements_is_correct():
    """gemm_fp4 with an output of 2**31 elements or more, on default dispatch: hipBLASLt and AITER refuse it (AITER
    would write wrong rows), and the result equals FlyDSL's on the two row halves byte for byte."""
    require_mxfp4()
    if _free_gib() < 32:
        pytest.skip("needs about 32 GiB of free GPU memory")
    m, n, k = 262144 + 1024, 8192, 1024  # out: 2**31 + 2**23 elements
    x0, w0, _ = _inputs(m, n, k, seed=8)
    # The halves fit every backend: pin the one the full-size call dispatches to
    flydsl = Float4QuantConfig(default_backend=BackendType.FLYDSL)
    with torch.no_grad():
        out = gemm_fp4(x0, w0, trans_b=True, out_dtype=x0.dtype, config=Float4QuantConfig())
        h = m // 2
        for rows in (slice(0, h), slice(h, m)):
            assert torch.equal(
                out[rows], gemm_fp4(x0[rows], w0, trans_b=True, out_dtype=x0.dtype, config=flydsl)
            )


@pytest.mark.parametrize(
    "n, dtype, refused",
    [
        (131072, torch.float32, True),
        (131072, torch.float16, True),
        (131072, torch.bfloat16, False),
        (65536 + 1024, torch.float32, True),
        (65536 - 64, torch.float32, False),
    ],
    ids=["fp32_2p31", "fp16_2p31", "bf16_2p31", "fp32_2p30", "fp32_below_2p30"],
)
def test_fused_accumulation_of_a_large_dw(n, dtype, refused):
    """With fuse_bgrad_accum_pattern, a dW [N, K] accumulated into a main_grad of another dtype than the (bf16)
    output runs on hipBLASLt only (FlyDSL accumulates only into the output's dtype), which refuses an output of
    2**32 bytes or more: 2**31 fp16 or 2**30 fp32 elements. The forward raises first. Into a main_grad of the
    output's dtype FlyDSL can, so the forward check passes it (shape-only)."""
    x = torch.empty((256, 16384), dtype=torch.bfloat16, device="meta", requires_grad=True)
    w = torch.empty((n, 16384), dtype=torch.bfloat16, device="meta", requires_grad=True)
    w.main_grad = torch.empty(w.shape, dtype=dtype, device="meta")
    check = lambda: _gemm_fp8_module._check_fp4_backward_call(  # noqa: E731
        x, w, False, True, _mx8_fp4_bwd(), torch.bfloat16, fuse_bgrad_accum_pattern="megatron"
    )
    if refused:
        with pytest.raises(ValueError, match="main_grad"):
            check()
    else:
        check()


def test_shape_limits_do_not_apply_without_a_backward():
    """Under ``torch.no_grad()`` (eval) and for inputs that need no gradient there is no backward to fail, so
    the shape check of the backward is not applied: N = 272 (a multiple of 16, not of 32) still runs the
    forward, and gives the all-MXFP8 forward's bytes."""
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(512, 272, 512)
    reference = gemm_fp8(x0, w0, trans_b=True, out_dtype=x0.dtype, config=_mx8())
    x, w = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    with torch.no_grad():
        under_no_grad = gemm_fp8(x, w, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())
    no_grad_inputs = gemm_fp8(x0, w0, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())
    assert torch.equal(under_no_grad, reference)
    assert torch.equal(no_grad_inputs, reference)


def test_quantized_tensor_operands_are_refused():
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(256, 256, 256)
    w_q = QuantizedTensor.quantize(
        w0,
        float8_e4m3,
        ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        axis=-1,
        scaling_recipe=ScalingRecipe(use_2d_block=True),
    )
    with pytest.raises(NotImplementedError, match="QuantizedTensor"):
        gemm_fp8(x0, w_q, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())


def test_a_failing_quantizer_leaves_the_weight_unflagged(monkeypatch):
    """The Megatron fusion flag is set after the quantizers, which can raise: a failed call must not flag the
    weight (a variant that sets it first is caught here)."""
    require_mxfp4()
    require_mxfp8()

    def boom(*args, **kwargs):
        raise RuntimeError("quantizer failed")

    monkeypatch.setattr(_gemm_fp8_module, "quantize_fp8_with_fp4_trans", boom)
    x0, w0, _ = _inputs(256, 256, 256)
    w = w0.clone().requires_grad_(True)
    w.main_grad = torch.zeros(w0.shape, dtype=torch.float32, device="cuda")
    w.grad_added_to_main_grad = False
    with pytest.raises(RuntimeError, match="quantizer failed"):
        gemm_fp8(
            x0,
            w,
            trans_b=True,
            out_dtype=x0.dtype,
            config=_mx8_fp4_bwd(),
            fuse_bgrad_accum_pattern="megatron",
        )
    assert w.grad_added_to_main_grad is False


# (M, N, K): around the 16 / 32 / 64 / 128 multiples of the MXFP4 backends and the quantizer paddings.
_ALIGNMENT_GRID = [
    (1000, 512, 512),
    (1008, 512, 512),
    (1024, 512, 512),
    (96, 512, 512),
    (160, 512, 512),
    (272, 512, 512),
    (512, 1000, 512),
    (512, 1008, 512),
    (512, 96, 512),
    (512, 160, 512),
    (512, 272, 512),
    (512, 512, 96),
    (512, 512, 160),
]


def _runs(fn, config, m, n, k):
    """``None`` when forward and backward run, else the name of the exception that stopped them."""
    x0, w0, dy = _inputs(m, n, k, seed=29)
    try:
        _fwd_bwd(fn, config, x0, w0, dy)
    except (ValueError, AssertionError, RuntimeError) as exc:
        return type(exc).__name__
    return None


@pytest.mark.parametrize("m, n, k", _ALIGNMENT_GRID)
def test_the_new_path_serves_the_shapes_gemm_fp4_serves(m, n, k):
    """Every shape ``gemm_fp4`` runs in forward + backward, the MXFP4 backward of ``gemm_fp8`` runs too, and
    it also runs any token count (M) with N and K that ``gemm_fp4`` serves, since it pads the tokens. Otherwise
    it fails where ``gemm_fp4`` fails, so the N / K limits stated for this mode are ``gemm_fp4``'s. Printed for
    ``-rP``."""
    require_mxfp4()
    require_mxfp8()
    oracle = _runs(gemm_fp4, Float4QuantConfig(), m, n, k)
    got = _runs(gemm_fp8, _mx8_fp4_bwd(), m, n, k)
    aligned = _runs(gemm_fp4, Float4QuantConfig(), 1024, n, k)  # the same N and K at an aligned M
    print(f"alignment M={m} N={n} K={k}: gemm_fp4 {oracle or 'runs'}, gemm_fp8 fp4 backward {got or 'runs'}")
    assert (got is None) == (aligned is None)
    if oracle is None:
        assert got is None


@pytest.mark.parametrize("m, n, k", _SHAPES)
def test_forward_bytes_equal_the_mxfp8_forward(m, n, k):
    """The MXFP8 forward is the all-MXFP8 path's, bit for bit."""
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(m, n, k)
    with torch.no_grad():
        reference = gemm_fp8(x0, w0, trans_b=True, out_dtype=x0.dtype, config=_mx8())
        got = gemm_fp8(x0, w0, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())
    assert torch.equal(got, reference)


def _fp4_cases():
    """(id, Float4QuantConfig kwargs): every default_backend x preshuffle x SR combination that is valid."""
    cases = []
    for backend in (None, BackendType.HIPBLASLT, BackendType.AITER, BackendType.FLYDSL):
        for preshuffle in (False, True):
            if backend in (BackendType.HIPBLASLT, BackendType.FLYDSL) and preshuffle:
                continue  # Float4QuantConfig refuses them: the preshuffled scales are AITER's layout
            for sr in (False, True):
                name = f"{backend.name if backend else 'default'}-{'preshuffle' if preshuffle else 'raw'}-{'sr' if sr else 'nosr'}"
                cases.append(
                    pytest.param(
                        dict(default_backend=backend, use_preshuffle=preshuffle, use_gradient_sr=sr), id=name
                    )
                )
    return cases


# Token counts the op pads (to a multiple of 128) and gemm_fp4 runs as they are: 272 and 1040 are not multiples
# of FlyDSL's 64, so gemm_fp4 would take another library there; 320 is, so FlyDSL serves both sides. 288 is a
# multiple of 32 but not of 64, which tells the stochastic-rounding boundary (64, the FlyDSL dual quantizer's)
# from a 32-row block size.
_PADDED_SHAPES = [(272, 768, 1024), (1040, 512, 1024), (320, 768, 1024), (288, 768, 1024)]


def _same_gradient_quantizer(m, fp4_kwargs):
    """Whether gemm_fp4 at ``m`` and the op (at ``m`` padded to 128) quantize the bf16 output gradient with the
    same kernel, which is what fixes the stochastic-rounding draws. Preshuffled recipes take the HIP quantizer on
    both sides; otherwise gemm_fp4 takes the FlyDSL dual only at M a multiple of 64 (N is, in these shapes), and
    the padded M always is one."""
    return fp4_kwargs["use_preshuffle"] or m % 64 == 0


@pytest.mark.parametrize("fp4_kwargs", _fp4_cases())
@pytest.mark.parametrize("m, n, k", _SHAPES[:2] + _PADDED_SHAPES)
def test_gradient_bytes_equal_gemm_fp4(dispatch_state, m, n, k, fp4_kwargs):
    """dX and dW are ``torch.autograd.grad`` of ``gemm_fp4`` under the same recipe, byte for byte, also at token
    counts the op pads and gemm_fp4 does not (stochastic rounding: under the same seed, where both sides quantize
    the gradient with the same kernel)."""
    require_mxfp4()
    require_mxfp8()
    if fp4_kwargs["default_backend"] == BackendType.FLYDSL:
        require_gfx950("FlyDSL MXFP4 GEMM")
        if m % 64:
            pytest.skip(
                "gemm_fp4 cannot run FlyDSL at this M, so the two sides would use different libraries"
            )
    if fp4_kwargs["use_gradient_sr"] and not _same_gradient_quantizer(m, fp4_kwargs):
        pytest.skip(
            "with stochastic rounding and no preshuffle, gemm_fp4 quantizes a gradient of this M with another "
            "kernel than the padded op, so the rounding draws differ (see test_sr_draws_differ_off_a_multiple_of_64)"
        )
    fp4 = Float4QuantConfig(**fp4_kwargs)
    x0, w0, dy = _inputs(m, n, k, seed=3)
    sr_seed = _SR_SEED if fp4.use_gradient_sr else None

    _, ref_dx, ref_dw = _fwd_bwd(gemm_fp4, fp4, x0, w0, dy, sr_seed=sr_seed)
    reset_dispatch_report()
    _, dx, dw = _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(fp4), x0, w0, dy, sr_seed=sr_seed)

    assert torch.equal(dx, ref_dx), "dX differs from gemm_fp4's"
    assert torch.equal(dw, ref_dw), "dW differs from gemm_fp4's"
    # Forward on MXFP8, dgrad + wgrad on MXFP4.
    assert _calls("GEMMFP8KernelDispatcher") == 1
    assert _calls("GEMMFP4KernelDispatcher") == 2


@pytest.mark.parametrize("m", [272, 288])
def test_sr_draws_differ_off_a_multiple_of_64(dispatch_state, m):
    """The other side of the skip above: without preshuffle, at an M off a multiple of 64 (288 is a multiple of
    32), gemm_fp4 quantizes the gradient with the HIP kernel and the padded op with the FlyDSL one, so under the
    same seed the stochastically rounded gradients differ. If this starts failing, the two sides quantize alike
    there and the docs' condition (M a multiple of 64) can be widened."""
    require_mxfp4()
    require_mxfp8()
    fp4 = Float4QuantConfig(use_gradient_sr=True)
    x0, w0, dy = _inputs(m, 768, 1024, seed=3)
    _, ref_dx, ref_dw = _fwd_bwd(gemm_fp4, fp4, x0, w0, dy, sr_seed=_SR_SEED)
    _, dx, dw = _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(fp4), x0, w0, dy, sr_seed=_SR_SEED)
    assert not (torch.equal(dx, ref_dx) and torch.equal(dw, ref_dw))


def test_byte_comparison_is_sensitive_to_the_recipe():
    """Control for the byte checks above: a different stochastic-rounding seed or a different scale rounding
    changes the gradients, so equality there is not vacuous."""
    require_mxfp4()
    require_mxfp8()
    x0, w0, dy = _inputs(512, 768, 1024, seed=3)
    sr = _mx8_fp4_bwd(Float4QuantConfig(use_gradient_sr=True))
    _, dx_a, dw_a = _fwd_bwd(gemm_fp8, sr, x0, w0, dy, sr_seed=_SR_SEED)
    _, dx_b, dw_b = _fwd_bwd(gemm_fp8, sr, x0, w0, dy, sr_seed=_SR_SEED + 1)
    assert not torch.equal(dx_a, dx_b) and not torch.equal(dw_a, dw_b)
    _, dx_c, dw_c = _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(Float4QuantConfig(scale_rounding_mode=1)), x0, w0, dy)
    _, dx_d, dw_d = _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(Float4QuantConfig()), x0, w0, dy)
    assert not torch.equal(dx_c, dx_d) and not torch.equal(dw_c, dw_d)


def test_default_fp4_backward_config_is_float4_defaults():
    """``fp4_backward=None`` means ``Float4QuantConfig()``."""
    require_mxfp4()
    require_mxfp8()
    x0, w0, dy = _inputs(512, 768, 1024, seed=5)
    _, ref_dx, ref_dw = _fwd_bwd(gemm_fp4, Float4QuantConfig(), x0, w0, dy)
    _, dx, dw = _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(None), x0, w0, dy)
    assert torch.equal(dx, ref_dx) and torch.equal(dw, ref_dw)


class _SavedRecorder:
    """``saved_tensors_hooks`` that records (dtype, shape) of every tensor autograd saves."""

    def __init__(self):
        self.saved = []

    def __enter__(self):
        def pack(t):
            self.saved.append((t.dtype, tuple(t.shape)))
            return t

        self._hooks = torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t)
        self._hooks.__enter__()
        return self

    def __exit__(self, *exc):
        return self._hooks.__exit__(*exc)


@pytest.mark.parametrize("m, n, k", _SHAPES[:2])
def test_saved_tensors_are_the_fp4_columns_only(m, n, k):
    """Nothing but the MXFP4 column copies (and their scales) is saved: the same dtypes and shapes
    ``gemm_fp4`` saves, no FP8 copy and no bf16 operand."""
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(m, n, k)
    x, w = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)

    with _SavedRecorder() as fp4_saved:
        gemm_fp4(x, w, trans_b=True, out_dtype=x0.dtype, config=Float4QuantConfig())
    with _SavedRecorder() as new_saved:
        gemm_fp8(x, w, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())
    with _SavedRecorder() as fp8_saved:
        gemm_fp8(x, w, trans_b=True, out_dtype=x0.dtype, config=_mx8())

    assert sorted(map(str, new_saved.saved)) == sorted(map(str, fp4_saved.saved))
    dtypes = {d for d, _ in new_saved.saved}
    assert torch.float4_e2m1fn_x2 in dtypes
    assert not dtypes & {torch.bfloat16, torch.float16, torch.float32, float8_e4m3, float8_e5m2}
    # The all-MXFP8 path saves FP8 copies; this one does not.
    assert {d for d, _ in fp8_saved.saved} & {float8_e4m3}


@pytest.mark.parametrize(
    "x_grad, w_grad", [(True, False), (False, True)], ids=["frozen_weight", "frozen_activation"]
)
@pytest.mark.parametrize("op", ["gemm_fp4", "gemm_fp8_fp4_backward"])
def test_needs_input_grad_is_honoured(dispatch_state, op, x_grad, w_grad):
    """A gradient that is not needed is neither computed nor returned, and the other one does not
    change."""
    require_mxfp4()
    require_mxfp8()
    m, n, k = 512, 768, 1024
    x0, w0, dy = _inputs(m, n, k, seed=11)
    fn, config = (gemm_fp4, Float4QuantConfig()) if op == "gemm_fp4" else (gemm_fp8, _mx8_fp4_bwd())

    _, full_dx, full_dw = _fwd_bwd(fn, config, x0, w0, dy)
    reset_dispatch_report()
    _, dx, dw = _fwd_bwd(fn, config, x0, w0, dy, x_grad=x_grad, w_grad=w_grad)

    if x_grad:
        assert dw is None and torch.equal(dx, full_dx)
    else:
        assert dx is None and torch.equal(dw, full_dw)
    # gemm_fp4: forward + the one gradient GEMM; the new path: one MXFP4 GEMM.
    assert _calls("GEMMFP4KernelDispatcher") == (2 if op == "gemm_fp4" else 1)


@pytest.mark.parametrize("backend", [BackendType.HIPBLASLT, BackendType.FLYDSL])
def test_fuse_bgrad_accum_matches_gemm_fp4(dispatch_state, backend):
    """The Megatron accumulate-into-``main_grad`` epilogue gives ``gemm_fp4``'s main_grad bytes."""
    require_mxfp4()
    require_mxfp8()
    if backend == BackendType.FLYDSL:
        require_gfx950("FlyDSL MXFP4 GEMM")
    m, n, k = 1024, 1536, 1024
    x0, w0, dy = _inputs(m, n, k, seed=13)
    main_grad_dtype = torch.bfloat16 if backend == BackendType.FLYDSL else torch.float32
    previous = torch.randn(n, k, dtype=main_grad_dtype, device="cuda", generator=make_generator(17))
    fp4 = Float4QuantConfig(default_backend=backend)

    def run(fn, config):
        w = w0.clone().requires_grad_(True)
        w.main_grad = previous.clone()
        w.grad_added_to_main_grad = False
        x = x0.clone().requires_grad_(True)
        out = fn(x, w, trans_b=True, out_dtype=x0.dtype, config=config, fuse_bgrad_accum_pattern="megatron")
        out.backward(dy)
        assert w.grad_added_to_main_grad is True
        return x.grad, w.main_grad

    ref_dx, ref_main = run(gemm_fp4, fp4)
    dx, main = run(gemm_fp8, _mx8_fp4_bwd(fp4))
    assert torch.equal(dx, ref_dx)
    assert torch.equal(main, ref_main)
    assert not torch.equal(main, previous), "the accumulate epilogue did not run"


@pytest.mark.parametrize("op", ["gemm_fp4", "gemm_fp8_fp4_backward"])
def test_frozen_weight_is_flagged_but_not_accumulated(dispatch_state, op):
    """With the Megatron fusion, a weight that needs no gradient is still flagged ``grad_added_to_main_grad``
    in forward, and its ``main_grad`` is left alone (the backward skips its wgrad)."""
    require_mxfp4()
    require_mxfp8()
    x0, w0, dy = _inputs(512, 768, 1024, seed=31)
    fn, config = (gemm_fp4, Float4QuantConfig()) if op == "gemm_fp4" else (gemm_fp8, _mx8_fp4_bwd())
    w = w0.clone()  # requires_grad False
    previous = torch.randn(w0.shape, dtype=torch.float32, device="cuda", generator=make_generator(37))
    w.main_grad = previous.clone()
    w.grad_added_to_main_grad = False
    x = x0.clone().requires_grad_(True)
    fn(x, w, trans_b=True, out_dtype=x0.dtype, config=config, fuse_bgrad_accum_pattern="megatron").backward(
        dy
    )
    assert w.grad_added_to_main_grad is True
    assert torch.equal(w.main_grad, previous)
    assert x.grad is not None


def test_fuse_bgrad_accum_refuses_preshuffle():
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(256, 256, 256)
    w = w0.clone().requires_grad_(True)
    w.main_grad = torch.zeros_like(w0, dtype=torch.float32)
    w.grad_added_to_main_grad = False
    with pytest.raises(ValueError, match="use_preshuffle"):
        gemm_fp8(
            x0,
            w,
            trans_b=True,
            out_dtype=x0.dtype,
            config=_mx8_fp4_bwd(Float4QuantConfig(use_preshuffle=True)),
            fuse_bgrad_accum_pattern="megatron",
        )


@pytest.mark.parametrize("m, n, k", _SHAPES)
def test_values_against_bf16(m, n, k):
    """Non-square shapes, values and not only shapes (cosine to the bf16 product and its gradients)."""
    require_mxfp4()
    require_mxfp8()
    x0, w0, dy = _inputs(m, n, k, seed=19)
    out, dx, dw = _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(), x0, w0, dy)
    ref = dense_ref(x0, w0, dy)
    assert dx.shape == (m, k) and dw.shape == (n, k) and out.shape == (m, n)
    assert _cos(out, ref["out"]) > 0.98
    assert _cos(dx, ref["dgrad"]) > 0.95
    assert _cos(dw, ref["wgrad"]) > 0.95
    assert torch.isfinite(dx.float()).all() and torch.isfinite(dw.float()).all()


def test_default_mx_path_is_untouched_by_the_new_fields():
    """An MX config that sets none of the new fields takes the existing all-MXFP8 path."""
    require_mxfp8()
    x0, w0, dy = _inputs(512, 768, 1024, seed=23)
    a = _fwd_bwd(gemm_fp8, _mx8(), x0, w0, dy)
    b = _fwd_bwd(gemm_fp8, _mx8(dgrad_format=None, wgrad_format=None, fp4_backward=None), x0, w0, dy)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


# ---------------------------------------------------------------------------
# Token padding
# ---------------------------------------------------------------------------
def _padded(t, rows):
    return torch.nn.functional.pad(t, (0, 0, 0, rows - t.shape[0]))


@pytest.mark.parametrize(
    "fp4_kwargs",
    [dict(), dict(default_backend=BackendType.FLYDSL), dict(use_preshuffle=True)],
    ids=["default", "FLYDSL", "preshuffle"],
)
@pytest.mark.parametrize("m", [1000, 1040, 272, 2000, 1, 17])
def test_unaligned_tokens_are_padded_inside_the_op(dispatch_state, monkeypatch, m, fp4_kwargs):
    """A token count off a multiple of 128 (down to one token) runs: the op pads the tokens with zero rows and drops them again,
    so the output, dX and dW are byte-identical to the same call on explicitly zero-padded operands, sliced.
    Under strict dispatch, so the backward GEMMs run on the configured backend at the padded size (FlyDSL
    takes M in multiples of 64 only, so M = 1040 would fall back unpadded)."""
    require_mxfp4()
    require_mxfp8()
    if fp4_kwargs.get("default_backend") == BackendType.FLYDSL:
        require_gfx950("FlyDSL MXFP4 GEMM")
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    _envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    config = _mx8_fp4_bwd(Float4QuantConfig(**fp4_kwargs))
    n, k = 512, 768
    x0, w0, dy = _inputs(m, n, k, seed=31)
    m_pad = (m + 127) // 128 * 128

    out, dx, dw = _fwd_bwd(gemm_fp8, config, x0, w0, dy)
    ref_out, ref_dx, ref_dw = _fwd_bwd(gemm_fp8, config, _padded(x0, m_pad), w0, _padded(dy, m_pad))

    assert out.shape == (m, n) and dx.shape == (m, k) and dw.shape == (n, k)
    assert torch.equal(out, ref_out[:m])
    assert torch.equal(dx, ref_dx[:m])
    assert torch.equal(dw, ref_dw)
    assert torch.isfinite(dx.float()).all() and torch.isfinite(dw.float()).all()


def test_no_tokens_is_refused():
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(0, 512, 768)
    with pytest.raises(ValueError, match="at least one token"):
        gemm_fp8(x0.requires_grad_(), w0.requires_grad_(), trans_b=True, config=_mx8_fp4_bwd())


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
def test_unaligned_output_takes_in_place_ops(compiled):
    """The output of a padded call is a tensor of its own, not a view of the padded one: an in-place op on it
    (a bias add, an in-place activation) works and gives the same gradients as the out-of-place one."""
    require_mxfp4()
    require_mxfp8()
    if compiled:
        _require_traced()
    torch._dynamo.reset()
    config = _mx8_fp4_bwd()
    x0, w0, dy = _inputs(272, 768, 1024, seed=59)
    bias = torch.randn(768, dtype=x0.dtype, device=x0.device)

    def in_place(x, w):
        y = gemm_fp8(x, w, trans_b=True, config=config)
        y += bias
        return y.relu_()

    def out_of_place(x, w):
        return torch.relu(gemm_fp8(x, w, trans_b=True, config=config) + bias)

    fn = torch.compile(in_place, fullgraph=True) if compiled else in_place
    got = _fwd_bwd(lambda x, w, **_: fn(x, w), config, x0, w0, dy)
    want = _fwd_bwd(lambda x, w, **_: out_of_place(x, w), config, x0, w0, dy)
    for name, g, e in zip(("out", "dX", "dW"), got, want):
        assert torch.equal(g, e), f"{name} differs from the out-of-place call"
    y = gemm_fp8(x0.clone().requires_grad_(), w0.clone().requires_grad_(), trans_b=True, config=config)
    assert y._base is None


def test_aligned_tokens_are_not_copied(monkeypatch):
    """A token count that is a multiple of 128 is not padded (no copy of the activation or the gradient); an
    unaligned one pads x in forward and grad_out in backward."""
    require_mxfp4()
    require_mxfp8()
    pads = []
    real = _gemm_fp8_module._pad_tokens

    def spy(t, m_pad):
        out = real(t, m_pad)
        pads.append(out is not t)
        return out

    monkeypatch.setattr(_gemm_fp8_module, "_pad_tokens", spy)
    x0, w0, dy = _inputs(512, 512, 512, seed=37)
    _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(), x0, w0, dy)
    assert pads == [False, False]
    pads.clear()
    _fwd_bwd(gemm_fp8, _mx8_fp4_bwd(), x0[:500], w0, dy[:500])
    assert pads == [True, True]  # x in forward, grad_out in backward


# ---------------------------------------------------------------------------
# torch.compile, CUDA graphs, strict dispatch
# ---------------------------------------------------------------------------
def _require_traced():
    require_mxfp4()
    require_mxfp8()
    if _gemm_fp8_module.is_gfx1250():
        pytest.skip("gfx1250 has no MXFP4 backward")


@pytest.mark.parametrize(
    "fp4_kwargs",
    [
        dict(),
        dict(default_backend=BackendType.FLYDSL),
        dict(use_preshuffle=True),
        dict(scale_rounding_mode=1),
    ],
    ids=["default", "FLYDSL", "preshuffle", "srm1"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_compiles_as_one_graph_bit_identical_to_eager(dtype, fp4_kwargs):
    """The MXFP8 forward / MXFP4 backward traces like the all-MXFP8 path: one graph and no break, and a
    fullgraph compile of forward and backward gives the eager bytes."""
    _require_traced()
    if fp4_kwargs.get("default_backend") == BackendType.FLYDSL:
        require_gfx950("FlyDSL MXFP4 GEMM")
    if fp4_kwargs.get("use_preshuffle") and dtype == torch.float16:
        pytest.skip("the preshuffled (AITER) MXFP4 GEMM writes bf16 only, eager as well")
    torch._dynamo.reset()
    config = _mx8_fp4_bwd(Float4QuantConfig(**fp4_kwargs))
    x0, w0, dy = _inputs(512, 768, 1024, seed=41, dtype=dtype)

    def fn(x, w):
        return gemm_fp8(x, w, trans_b=True, out_dtype=dtype, config=config)

    explained = torch._dynamo.explain(fn)(x0.clone().requires_grad_(), w0.clone().requires_grad_())
    assert explained.graph_break_count == 0 and explained.graph_count == 1
    eager = _fwd_bwd(gemm_fp8, config, x0, w0, dy)
    compiled = _fwd_bwd(torch.compile(gemm_fp8, fullgraph=True), config, x0, w0, dy)
    for name, got, want in zip(("out", "dX", "dW"), compiled, eager):
        assert torch.equal(got, want), f"{name} differs from eager"


def test_dynamic_tokens_compile_once_and_pad():
    """With a dynamic M, aligned and unaligned token counts (padded inside the op) give the eager bytes, from two
    graphs at most: one for token counts that are a multiple of 128, one for those the op pads. (K is not one
    of the token counts, so the dynamic M is not tied to it.)"""
    _require_traced()
    torch._dynamo.reset()
    counter = torch._dynamo.testing.CompileCounterWithBackend("inductor")
    config = _mx8_fp4_bwd()
    compiled = torch.compile(gemm_fp8, backend=counter, dynamic=True, fullgraph=True)
    for m in (512, 1024, 1000, 2000, 272):
        x0, w0, dy = _inputs(m, 768, 1024, seed=43 + m)
        eager = _fwd_bwd(gemm_fp8, config, x0, w0, dy)
        got = _fwd_bwd(compiled, config, x0, w0, dy)
        for name, g, e in zip(("out", "dX", "dW"), got, eager):
            assert torch.equal(g, e), f"M={m}: {name} differs from eager"
    assert counter.frame_count <= 2


def test_stochastic_rounding_stays_untraced():
    """Gradient stochastic rounding draws a host-side seed per call, so (as in ``gemm_fp4``) that case keeps
    the untraced path: no op of it in a graph, and the eager bytes under the same seed."""
    _require_traced()
    torch._dynamo.reset()
    config = _mx8_fp4_bwd(Float4QuantConfig(use_gradient_sr=True))
    x0, w0, dy = _inputs(512, 768, 1024, seed=47)
    explained = torch._dynamo.explain(lambda x, w: gemm_fp8(x, w, trans_b=True, config=config))(
        x0.clone().requires_grad_(), w0.clone().requires_grad_()
    )
    assert explained.graph_count == 0 and explained.op_count == 0
    eager = _fwd_bwd(gemm_fp8, config, x0, w0, dy, sr_seed=_SR_SEED)
    compiled = _fwd_bwd(torch.compile(gemm_fp8), config, x0, w0, dy, sr_seed=_SR_SEED)
    for got, want in zip(compiled, eager):
        assert torch.equal(got, want)


def test_captures_and_replays_under_cuda_graphs():
    """``mode="reduce-overhead"``: the MXFP8 forward and the MXFP4 backward are captured (no cudagraph skip),
    and every replay on fresh inputs, including an unaligned token count, gives the eager bytes."""
    from torch._dynamo.utils import counters

    _require_traced()
    torch._dynamo.reset()
    counters.clear()
    config = _mx8_fp4_bwd()
    compiled = torch.compile(gemm_fp8, mode="reduce-overhead", fullgraph=True)
    for m in (512, 1000):
        for step in range(4):  # warm-up, record, then replays
            x0, w0, dy = _inputs(m, 768, 1024, seed=100 + step)
            eager = _fwd_bwd(gemm_fp8, config, x0, w0, dy)
            got = _fwd_bwd(compiled, config, x0, w0, dy)
            for name, g, e in zip(("out", "dX", "dW"), got, eager):
                assert torch.equal(g, e), f"M={m} step {step}: {name} differs from eager"
    assert counters["inductor"]["cudagraph_skips"] == 0


@pytest.mark.parametrize("mode", [None, "reduce-overhead"])
def test_strict_dispatch_holds_for_the_backward_under_compile(dispatch_state, monkeypatch, mode):
    """The backward GEMMs pick their library through ``gemm_fp4``'s dispatcher when they run, compiled too:
    with ``fp4_backward.default_backend`` refusing the shape, ``PRIMUS_TURBO_STRICT_DISPATCH=1`` raises instead
    of running them on another library (under CUDA graphs as well, before anything is recorded); without it
    they fall back and the dispatch report records it."""
    _require_traced()
    require_gfx950("FlyDSL MXFP4 GEMM")
    flydsl = _gemm_fp4_impl_module.GEMMFP4KernelDispatcher._backends[BackendType.FLYDSL].impl
    monkeypatch.setattr(flydsl, "can_handle", staticmethod(lambda **kwargs: False))
    config = _mx8_fp4_bwd(Float4QuantConfig(default_backend=BackendType.FLYDSL))
    x0, w0, dy = _inputs(512, 768, 1024, seed=53)

    torch._dynamo.reset()
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    _envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _fwd_bwd(torch.compile(gemm_fp8, fullgraph=True, mode=mode), config, x0, w0, dy)

    torch._dynamo.reset()
    monkeypatch.delenv("PRIMUS_TURBO_STRICT_DISPATCH")
    _envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    reset_dispatch_report()
    _fwd_bwd(torch.compile(gemm_fp8, fullgraph=True, mode=mode), config, x0, w0, dy)
    picks = [r for r in dispatch_report() if r["dispatcher"] == "GEMMFP4KernelDispatcher"]
    assert picks and all(r["source"] == "fallback" and r["backend"] != "FLYDSL" for r in picks)


# ---------------------------------------------------------------------------
# Determinism (run with --deterministic-only)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mnk", [(512, 768, 1024), (1024, 1024, 512)])
@pytest.mark.parametrize(
    "backend", [None, BackendType.FLYDSL, BackendType.AITER], ids=["default", "FLYDSL", "AITER"]
)
@pytest.mark.deterministic
def test_det_gemm_fp8_fp4_backward(request, det_seed, mnk, backend):
    """MXFP8 forward + MXFP4 backward, SR off: bit-exact across repeats."""
    require_mxfp4()
    require_mxfp8()
    if backend == BackendType.FLYDSL:
        require_gfx950("FlyDSL MXFP4 GEMM")
    m, n, k = mnk
    gen = make_generator(det_seed)
    a0 = randn((m, k), torch.bfloat16, gen, normalize=True)
    b0 = randn((n, k), torch.bfloat16, gen, normalize=True)
    g = randn((m, n), torch.bfloat16, gen)
    config = _mx8_fp4_bwd(Float4QuantConfig(default_backend=backend))

    def run_once(mid):
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        c = gemm_fp8(a, b, trans_b=True, out_dtype=torch.bfloat16, config=config)
        mid()
        c.backward(g)
        return {"out": c, "dgrad": a.grad, "wgrad": b.grad}

    check_determinism(request.node.nodeid, run_once, dense_ref(a0, b0, g), snr_floor=10)
