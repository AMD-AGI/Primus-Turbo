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
        # E2M1_X2 only with MX_BLOCKWISE
        (dict(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2), "MX_BLOCKWISE"),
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
    [(1000, 512), (512, 1000), (512, 272), (512, 1008)],
    ids=["M1000", "N1000", "N272", "N1008"],
)
def test_unservable_shape_raises_in_forward_not_in_backward(m, n):
    """No MXFP4 backend can run the backward of M off a multiple of 16, and the gradient quantizer needs N
    in multiples of 32 (N = 272 and N = 1008 pass a multiple-of-16 check and then fail in backward): the new
    path says so in forward, before any activation is saved."""
    require_mxfp4()
    require_mxfp8()
    x0, w0, _ = _inputs(m, n, 512)
    x, w = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    with pytest.raises(ValueError, match="multiple of"):
        gemm_fp8(x, w, trans_b=True, out_dtype=x0.dtype, config=_mx8_fp4_bwd())


@pytest.mark.parametrize("use_preshuffle", [False, True])
@pytest.mark.parametrize(
    "m, n, k, operand",
    [(131072, 2048, 16384, "a [M, K]"), (131072, 16384, 2048, "grad_out [M, N]")],
    ids=["x_2p31", "dY_2p31"],
)
def test_operand_of_2p31_elements_is_refused_in_forward(m, n, k, operand, use_preshuffle):
    """x [M, K] or the backward's grad_out [M, N] of 2**31 elements: the MXFP4 kernels index it with int32
    (the quantizer raises with preshuffle on, hipBLASLt finds no algorithm with it off). The forward raises a
    ValueError first, with either setting, before any kernel runs (meta tensors: no kernel could), and the
    message does not suggest turning the preshuffle off."""
    x = torch.empty((m, k), dtype=torch.bfloat16, device="meta", requires_grad=True)
    w = torch.empty((n, k), dtype=torch.bfloat16, device="meta", requires_grad=True)
    config = _mx8_fp4_bwd(Float4QuantConfig(use_preshuffle=use_preshuffle))
    with pytest.raises(ValueError, match=r"2\*\*31") as info:
        gemm_fp8(x, w, trans_b=True, out_dtype=torch.bfloat16, config=config)
    message = str(info.value)
    assert operand in message
    assert "use_preshuffle=False" not in message and "without" not in message  # no way round it
    assert "Split the micro-batch" in message


@pytest.mark.parametrize(
    "m, n, k", [(130048, 2048, 16384), (130048, 16384, 2048)], ids=["x_below", "dY_below"]
)
def test_operand_below_2p31_elements_passes_the_size_check(m, n, k):
    """130048 x 16384 = 2,130,706,432 elements is below 2**31: the size guard raises nothing (shape-only)."""
    x = torch.empty((m, k), dtype=torch.bfloat16, device="meta")
    w = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
    _gemm_fp8_module._check_fp4_backward_servable(x, w)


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
    """The same shapes run in forward + backward in ``gemm_fp4`` and in the MXFP4 backward of ``gemm_fp8``
    (and fail in both otherwise), so the limits stated for this mode are ``gemm_fp4``'s. Printed for ``-rP``."""
    require_mxfp4()
    require_mxfp8()
    oracle = _runs(gemm_fp4, Float4QuantConfig(), m, n, k)
    got = _runs(gemm_fp8, _mx8_fp4_bwd(), m, n, k)
    print(f"alignment M={m} N={n} K={k}: gemm_fp4 {oracle or 'runs'}, gemm_fp8 fp4 backward {got or 'runs'}")
    assert (oracle is None) == (got is None)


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


@pytest.mark.parametrize("fp4_kwargs", _fp4_cases())
@pytest.mark.parametrize("m, n, k", _SHAPES[:2])
def test_gradient_bytes_equal_gemm_fp4(dispatch_state, m, n, k, fp4_kwargs):
    """dX and dW are ``torch.autograd.grad`` of ``gemm_fp4`` under the same recipe, byte for byte
    (stochastic rounding: under the same seed)."""
    require_mxfp4()
    require_mxfp8()
    if fp4_kwargs["default_backend"] == BackendType.FLYDSL:
        require_gfx950("FlyDSL MXFP4 GEMM")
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
