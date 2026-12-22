###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch
import torch.nn.functional as F

from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager
from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingRecipe,
    float4_e2m1fn_x2,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
)
from primus_turbo.pytorch.ops.gemm_fp4 import (
    GEMM_FP4_KEPT_OPS,
    FP4GemmMXFunction,
    gemm_fp4,
)
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    ACCUM_DENSE_SHAPE,
    _det_seed,
    check_determinism,
    check_fused_grad_accum,
    dense_ref,
    fp4_config,
    fp32_leaves,
    glu,
    make_generator,
    randn,
    require_gfx950,
    require_mxfp4,
)
from tests.pytorch.ops.gemm_shapes_helper import GEMM_MX_SHAPES, GEMM_MX_SHAPES_SMALL
from tests.pytorch.test_utils import compute_snr

torch.manual_seed(42)


def test_gemm_fp4_dense_quant_tail_regression():
    """Eligible dense shapes must not feed unwritten FlyDSL quant rows to GEMM."""
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.major, props.minor) != (9, 5):
        pytest.skip("FlyDSL MXFP4 GEMM requires gfx950")

    torch.manual_seed(20260908)
    a = torch.randn((128, 256), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    reference = a @ b.T
    config = Float4QuantConfig(
        granularity=ScalingGranularity.MX_BLOCKWISE,
        format=Format.E2M1_X2,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        use_preshuffle=False,
    )

    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL)
    GlobalBackendManager.set_auto_tune(False)
    try:
        actual = gemm_fp4(a, b, trans_a=False, trans_b=True, out_dtype=torch.bfloat16, config=config)
        torch.cuda.synchronize()
    finally:
        GlobalBackendManager.reset()

    assert torch.isfinite(actual).all()
    assert compute_snr(reference, actual) > 10


# (backend, dtype, preshuffle): AITER is bf16-only and the only backend with preshuffle.
MX_BACKEND_CONFIGS = [
    (BackendType.AITER, torch.bfloat16, False),
    (BackendType.AITER, torch.bfloat16, True),
    (BackendType.FLYDSL, torch.bfloat16, False),
    (BackendType.FLYDSL, torch.float16, False),
]


@pytest.mark.parametrize("m, n, k", GEMM_MX_SHAPES)
@pytest.mark.parametrize("layout", ["NT"])
@pytest.mark.parametrize("format", [Format.E2M1_X2])
@pytest.mark.parametrize("granularity", [ScalingGranularity.MX_BLOCKWISE])
@pytest.mark.parametrize("backend, dtype, preshuffle", MX_BACKEND_CONFIGS)
def test_gemm_fp4_mx_blockwise(m, n, k, layout, format, granularity, backend, dtype, preshuffle):
    if backend == BackendType.FLYDSL:
        if not (m % 64 == 0 and n % 64 == 0 and k % 64 == 0):
            pytest.skip("FlyDSL MXFP4 backend requires M/N/K all multiples of 64")

    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    # Skip unit test on gfx942.
    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)

    # Set backend config
    GlobalBackendManager.set_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(False)

    print(
        f"\nM={m}, N={n}, K={k}, layout={layout}, dtype={dtype}, format={format}, "
        f"backend={backend}, preshuffle={preshuffle}"
    )

    device = "cuda:0"

    trans_a = layout[0] == "T"
    trans_b = layout[1] == "T"

    a_shape = (m, k) if not trans_a else (k, m)
    b_shape = (k, n) if not trans_b else (n, k)

    a = torch.randn(a_shape, dtype=dtype, device=device, requires_grad=True)
    b = torch.randn(b_shape, dtype=dtype, device=device, requires_grad=True)

    a_ref = a.detach().clone().requires_grad_()
    b_ref = b.detach().clone().requires_grad_()
    torch.cuda.synchronize()

    # Ref
    a_mat = a_ref.T if trans_a else a_ref
    b_mat = b_ref.T if trans_b else b_ref
    c_ref = a_mat @ b_mat
    c_ref.backward(torch.ones_like(c_ref))
    torch.cuda.synchronize()

    # Config + FWD + BWD
    # NOTE: scaling recipe reference: https://arxiv.org/pdf/2509.25149
    config = Float4QuantConfig(
        granularity=granularity,
        format=format,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        use_preshuffle=preshuffle,
    )
    print(config)
    c = gemm_fp4(a, b, trans_a, trans_b, dtype, config)
    c.backward(torch.ones_like(c))

    # Check Shape
    assert c.shape == c_ref.shape
    assert a.grad.shape == a_ref.grad.shape
    assert b.grad.shape == b_ref.grad.shape

    snr_threshold = 10
    # Check Results
    c_snr = compute_snr(c_ref, c)
    print(f"C-SNR: {c_snr:.2f} dB")
    assert c_snr > snr_threshold, "c_snr too low"

    a_grad_snr = compute_snr(a_ref.grad, a.grad)
    print(f"AGrad-SNR: {a_grad_snr:.2f} dB")
    assert a_grad_snr > snr_threshold, "a_grad_snr too low"

    b_grad_snr = compute_snr(b_ref.grad, b.grad)
    print(f"BGrad-SNR: {b_grad_snr:.2f} dB")
    assert b_grad_snr > snr_threshold, "b_grad_snr too low"

    # Reset config and caches
    GlobalBackendManager.reset()


def _run_gemm_fp4_mx_quantized_tensor_test(
    m: int,
    n: int,
    k: int,
    layout: str,
    format: Format,
    dtype: torch.dtype,
    backend: BackendType | None,
    preshuffle: bool,
):
    """Shared helper: externally quantize both ``a`` and ``b`` into
    :class:`QuantizedTensor`, pass them into :func:`gemm_fp4`, and validate
    forward/backward SNR vs a high-precision reference.
    """
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)

    assert m % 16 == 0 and n % 16 == 0 and k % 16 == 0, "Assume m, n and k are multiples of 16."

    GlobalBackendManager.set_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(False)

    device = "cuda:0"
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    trans_a = layout[0] == "T"
    trans_b = layout[1] == "T"
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)

    a = torch.randn(a_shape, dtype=dtype, device=device, requires_grad=True)
    b = torch.randn(b_shape, dtype=dtype, device=device, requires_grad=True)
    a_ref = a.detach().clone().requires_grad_()
    b_ref = b.detach().clone().requires_grad_()
    torch.cuda.synchronize()

    # Reference (high precision)
    a_mat = a_ref.T if trans_a else a_ref
    b_mat = b_ref.T if trans_b else b_ref
    c_ref = a_mat @ b_mat
    grad_c = torch.ones_like(c_ref)
    c_ref.backward(grad_c)
    torch.cuda.synchronize()

    config = Float4QuantConfig(
        granularity=ScalingGranularity.MX_BLOCKWISE,
        format=format,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        use_preshuffle=preshuffle,
    )

    fp4_dtype = FP4GemmMXFunction.get_fp4_dtype(format)

    # Externally construct QuantizedTensor with the SAME scaling recipes that
    # gemm_fp4's autograd Function uses internally, so the forward result
    # should match the non-QT path bit-for-bit. shuffle_scale / shuffle_out
    qt_a = QuantizedTensor.quantize(
        a,
        fp4_dtype,
        config.granularity,
        block_size=config.block_size,
        axis=1,
        scaling_recipe=ScalingRecipe(
            use_2d_block=False,
            use_sr=False,
            use_rht=False,
            shuffle_scale=config.use_preshuffle,
            shuffle_out=False,
        ),
    )

    qt_b = QuantizedTensor.quantize(
        b,
        fp4_dtype,
        config.granularity,
        block_size=config.block_size,
        axis=1,
        scaling_recipe=ScalingRecipe(
            use_2d_block=True,
            use_sr=False,
            use_rht=False,
            shuffle_scale=config.use_preshuffle,
            shuffle_out=config.use_preshuffle,
        ),
    )

    c = gemm_fp4(
        QuantizedTensorPair(data=qt_a, data_t=None),
        QuantizedTensorPair(data=qt_b, data_t=None),
        trans_a,
        trans_b,
        dtype,
        config,
    )
    c.backward(torch.ones_like(c))
    torch.cuda.synchronize()

    assert c.shape == c_ref.shape
    assert qt_a.grad is not None and qt_a.grad.shape == a.shape
    assert qt_b.grad is not None and qt_b.grad.shape == b.shape

    snr_threshold = 10
    c_snr = compute_snr(c_ref, c)
    a_grad_snr = compute_snr(a_ref.grad, qt_a.grad)
    b_grad_snr = compute_snr(b_ref.grad, qt_b.grad)
    print(
        f"\n[QT-MXFP4] M={m}, N={n}, K={k}, layout={layout}, format={format}, "
        f"dtype={dtype}, backend={backend}: "
        f"C-SNR={c_snr:.2f} dB, AGrad-SNR={a_grad_snr:.2f} dB, BGrad-SNR={b_grad_snr:.2f} dB"
    )
    assert c_snr > snr_threshold, f"c_snr={c_snr:.2f} too low"
    assert a_grad_snr > snr_threshold, f"a_grad_snr={a_grad_snr:.2f} too low"
    assert b_grad_snr > snr_threshold, f"b_grad_snr={b_grad_snr:.2f} too low"

    GlobalBackendManager.reset()


@pytest.mark.parametrize("m, n, k", GEMM_MX_SHAPES_SMALL)
@pytest.mark.parametrize("layout", ["NT"])
@pytest.mark.parametrize("format", [Format.E2M1_X2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [None, BackendType.HIPBLASLT, BackendType.FLYDSL])
def test_gemm_fp4_mx_blockwise_quantized_tensor(m, n, k, layout, format, dtype, backend):
    """MX_BLOCKWISE gemm_fp4 with pre-quantized QuantizedTensor inputs.

    HipBLASLt / default-dispatch / FlyDSL coverage. AITER QT coverage is in
    :func:`test_gemm_fp4_mx_blockwise_quantized_tensor_aiter_preshuffled`
    below because AITER lacks tuned GEMM configs for these small shapes
    (default config produces near-zero SNR).
    """
    if backend == BackendType.FLYDSL and not (m % 64 == 0 and n % 64 == 0 and k % 64 == 0):
        pytest.skip("FlyDSL MXFP4 backend requires M/N/K all multiples of 64")

    _run_gemm_fp4_mx_quantized_tensor_test(
        m=m,
        n=n,
        k=k,
        layout=layout,
        format=format,
        dtype=dtype,
        backend=backend,
        preshuffle=False,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [None, BackendType.FLYDSL])
def test_gemm_fp4_mx_fused_grad_accum(dtype, backend):
    """``fuse_bgrad_accum_pattern`` must leave ``main_grad`` holding previous + wgrad.

    FlyDSL is the only FP4 backend with the accumulate epilogue and its store is 16-bit,
    so ``main_grad`` is allocated in the weight's own dtype rather than Megatron's fp32.
    """
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)

    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = "cuda:0"
    m, n, k = 256, 512, 256  # FlyDSL MXFP4 needs M/N/K all multiples of 256

    GlobalBackendManager.set_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(False)

    config = Float4QuantConfig(
        granularity=ScalingGranularity.MX_BLOCKWISE,
        format=Format.E2M1_X2,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        use_gradient_sr=False,  # the two runs must quantize grad_out identically
    )

    a = torch.randn((m, k), dtype=dtype, device=device, requires_grad=True)
    b = torch.randn((n, k), dtype=dtype, device=device, requires_grad=True)
    grad_out = torch.randn((m, n), dtype=dtype, device=device)
    a_fused = a.detach().clone().requires_grad_(True)
    b_fused = b.detach().clone().requires_grad_(True)
    torch.cuda.synchronize()

    # Baseline: ordinary autograd, b.grad holds the weight gradient.
    out = gemm_fp4(a, b, trans_b=True, out_dtype=dtype, config=config)
    out.backward(grad_out)
    torch.cuda.synchronize()

    # Fused: the wgrad is accumulated into a pre-seeded main_grad buffer.
    previous = torch.randn(b_fused.shape, dtype=dtype, device=device)
    b_fused.main_grad = previous.clone()
    b_fused.grad_added_to_main_grad = False

    out_fused = gemm_fp4(
        a_fused,
        b_fused,
        trans_b=True,
        out_dtype=dtype,
        config=config,
        fuse_bgrad_accum_pattern="megatron",
    )
    out_fused.backward(grad_out)
    torch.cuda.synchronize()

    torch.testing.assert_close(out_fused, out)
    assert b_fused.grad_added_to_main_grad is True, "weight must be flagged during forward"
    assert b_fused.grad.shape == b_fused.shape, "dummy wgrad must keep the weight's shape"
    assert b_fused.grad.dtype == b_fused.dtype, "dummy wgrad must keep the weight's dtype"

    snr_threshold = 10

    a_grad_snr = compute_snr(a.grad, a_fused.grad)
    print(f"AGrad-SNR: {a_grad_snr:.2f} dB")
    assert a_grad_snr > snr_threshold, "a_grad_snr too low"

    accumulated = b_fused.main_grad.float() - previous.float()
    b_grad_snr = compute_snr(b.grad.float(), accumulated)
    print(f"BGrad-SNR: {b_grad_snr:.2f} dB")
    assert b_grad_snr > snr_threshold, "b_grad_snr too low"

    GlobalBackendManager.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_use_gradient_sr_false():
    """Gradient quantization with use_gradient_sr=False should be deterministic (identical)."""
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)

    device = "cuda:0"
    m, k, n = 256, 512, 256
    dtype = torch.bfloat16

    config = Float4QuantConfig(use_gradient_sr=False)

    a = torch.randn(m, k, dtype=dtype, device=device, requires_grad=True)
    b = torch.randn(n, k, dtype=dtype, device=device, requires_grad=True)
    grad_output = torch.randn(m, n, dtype=dtype, device=device)

    out1 = gemm_fp4(a, b, trans_b=True, config=config)
    out1.backward(grad_output)
    a_grad1 = a.grad.clone()
    b_grad1 = b.grad.clone()
    a.grad = None
    b.grad = None

    out2 = gemm_fp4(a, b, trans_b=True, config=config)
    out2.backward(grad_output)
    a_grad2 = a.grad.clone()
    b_grad2 = b.grad.clone()

    assert torch.equal(a_grad1, a_grad2), "A gradients should be identical without stochastic rounding"
    assert torch.equal(b_grad1, b_grad2), "B gradients should be identical without stochastic rounding"


@pytest.mark.parametrize("m", [256])
@pytest.mark.parametrize("n", [256])
@pytest.mark.parametrize("k", [128, 512])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gemm_fp4_mx_blockwise_torch_compile_backward(m, n, k, dtype):
    """Regression: FP4 GEMM forward+backward must trace and run under torch.compile.

    Covers the Inductor-traced backward path that the ``FP4GemmMXFunction`` backward
    compile-compatibility fix targets (contiguous ``grad_out`` + ``shuffle_scale=False``
    on the gradient scaling recipe). Verifies the compiled path traces end-to-end and
    produces finite, correctly shaped gradients matching a high-precision reference (SNR).
    """
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)

    assert m % 16 == 0 and n % 16 == 0 and k % 16 == 0, "Assume m, n and k are multiples of 16."

    device = "cuda:0"
    torch.manual_seed(42)

    # NT layout (a: [m, k], b: [n, k]); matches the production FP4 GEMM usage.
    trans_a, trans_b = False, True

    # Pin a concrete backend so the test is deterministic and independent of the
    # PRIMUS_TURBO_GEMM_BACKEND environment variable; the compile-backward fix is
    # backend-independent (it concerns grad_out quantization, not the GEMM impl).
    GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT)
    GlobalBackendManager.set_auto_tune(False)

    config = Float4QuantConfig(
        granularity=ScalingGranularity.MX_BLOCKWISE,
        format=Format.E2M1_X2,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
    )

    a = torch.randn((m, k), dtype=dtype, device=device, requires_grad=True)
    b = torch.randn((n, k), dtype=dtype, device=device, requires_grad=True)
    a_ref = a.detach().clone().requires_grad_()
    b_ref = b.detach().clone().requires_grad_()
    torch.cuda.synchronize()

    # High-precision reference.
    c_ref = a_ref @ b_ref.T
    c_ref.backward(torch.ones_like(c_ref))
    torch.cuda.synchronize()

    def fp4_gemm(x, w):
        return gemm_fp4(x, w, trans_a, trans_b, dtype, config)

    torch._dynamo.reset()
    explained = torch._dynamo.explain(fp4_gemm)(a.detach(), b.detach())
    assert explained.graph_break_count == 0 and explained.graph_count == 1

    eager = _fp4_fwd_bwd(fp4_gemm, a.detach(), b.detach(), torch.ones(m, n, dtype=dtype, device=device))
    compiled = torch.compile(fp4_gemm, fullgraph=True)
    c = compiled(a, b)
    c.backward(torch.ones_like(c))
    torch.cuda.synchronize()
    _assert_bitwise_equal((c.detach(), a.grad, b.grad), eager)

    assert c.shape == c_ref.shape
    assert a.grad is not None and a.grad.shape == a_ref.grad.shape
    assert b.grad is not None and b.grad.shape == b_ref.grad.shape
    assert torch.isfinite(c).all(), "compiled forward produced non-finite values"
    assert torch.isfinite(a.grad).all(), "compiled a.grad is non-finite"
    assert torch.isfinite(b.grad).all(), "compiled b.grad is non-finite"

    snr_threshold = 10
    assert compute_snr(c_ref, c) > snr_threshold, "compiled c_snr too low"
    assert compute_snr(a_ref.grad, a.grad) > snr_threshold, "compiled a_grad_snr too low"
    assert compute_snr(b_ref.grad, b.grad) > snr_threshold, "compiled b_grad_snr too low"

    GlobalBackendManager.reset()


def _fp4_fwd_bwd(fn, a0, b0, grad_c):
    a = a0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    c = fn(a, b)
    c.backward(grad_c)
    return c.detach(), a.grad, b.grad


def _assert_bitwise_equal(got, expected, names=("out", "a.grad", "b.grad")):
    for name, x, y in zip(names, got, expected):
        assert torch.equal(x, y), f"{name} differs"


def _skip_unless_traced_mx4():
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support
    from primus_turbo.pytorch.core.utils import is_gfx1250

    ok, reason = check_mxfp4_support()
    if not ok:
        pytest.skip(reason)
    if is_gfx1250():
        pytest.skip("gfx1250's MX path stays outside the graph")


def _mx4_config(**kw):
    return Float4QuantConfig(
        granularity=ScalingGranularity.MX_BLOCKWISE,
        format=Format.E2M1_X2,
        block_size=32,
        scale_dtype=ScaleDtype.E8M0,
        **kw,
    )


# (m, n, k): FlyDSL dual quantize on both operands; a row count the FlyDSL dual does not take (the HIP dual);
# a K that is not a 256-multiple (the FlyDSL dual's row output on a padded pitch)
MX4_COMPILE_SHAPES = [(256, 512, 256), (272, 512, 512), (384, 640, 384)]


@pytest.mark.parametrize("m, n, k", MX4_COMPILE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [None, BackendType.HIPBLASLT, BackendType.FLYDSL])
@pytest.mark.parametrize("preshuffle", [False, True])
@pytest.mark.parametrize("scale_rounding_mode", [0, 1])
def test_gemm_fp4_mx_compile(m, n, k, dtype, backend, preshuffle, scale_rounding_mode):
    """MXFP4 gemm_fp4 on plain tensors stays in the graph: one graph, no break, and a fullgraph compile of forward and
    backward is bit-identical to eager."""
    _skip_unless_traced_mx4()
    if backend == BackendType.FLYDSL and m % 64:
        pytest.skip("the FlyDSL MXFP4 GEMM does not take this row count (eager or compiled)")
    if preshuffle and (backend is not None or dtype != torch.bfloat16):
        pytest.skip("preshuffled operands take the AITER GEMM, which writes bf16 only")
    GlobalBackendManager.reset()
    if backend is not None:
        GlobalBackendManager.set_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(False)
    try:
        torch._dynamo.reset()
        torch.manual_seed(0)
        config = _mx4_config(use_preshuffle=preshuffle, scale_rounding_mode=scale_rounding_mode)
        a0 = torch.randn(m, k, dtype=dtype, device="cuda")
        b0 = torch.randn(n, k, dtype=dtype, device="cuda")
        grad_c = torch.randn(m, n, dtype=dtype, device="cuda")

        def fn(x, w):
            return gemm_fp4(x, w, False, True, dtype, config)

        explained = torch._dynamo.explain(fn)(a0, b0)
        assert explained.graph_break_count == 0 and explained.graph_count == 1
        eager = _fp4_fwd_bwd(fn, a0, b0, grad_c)
        _assert_bitwise_equal(_fp4_fwd_bwd(torch.compile(fn, fullgraph=True), a0, b0, grad_c), eager)
    finally:
        GlobalBackendManager.reset()


# M values for the dynamic-M tests: never equal to N or K (so duck sizing adds no M == K guard). gemm_fp4 takes M in
# multiples of 16 (eager or compiled); 272 and 1040 are not multiples of the FlyDSL dual quantize's row alignment, so
# they take the HIP dual and exercise the guards on M's alignment.
DYNAMIC_MS = (384, 640, 1152, 272, 1040)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("preshuffle", [False, True])
def test_gemm_fp4_mx_compile_dynamic_m(dtype, preshuffle):
    """With M dynamic, each token count is bit-identical to eager. fp16 and preshuffled operands take the HIP dual
    quantize, whose meta function takes a symbolic M; at most one graph per M-alignment branch."""
    from torch._dynamo.utils import counters

    _skip_unless_traced_mx4()
    if preshuffle and dtype != torch.bfloat16:
        pytest.skip("preshuffled operands take the AITER GEMM, which writes bf16 only")
    torch._dynamo.reset()
    counters.clear()
    n, k = 512, 256
    config = _mx4_config(use_preshuffle=preshuffle)
    b0 = torch.randn(n, k, dtype=dtype, device="cuda")

    def fn(x, w):
        return gemm_fp4(x, w, False, True, dtype, config)

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in DYNAMIC_MS:
        a0 = torch.randn(m, k, dtype=dtype, device="cuda")
        grad_c = torch.randn(m, n, dtype=dtype, device="cuda")
        eager = _fp4_fwd_bwd(fn, a0, b0, grad_c)
        _assert_bitwise_equal(_fp4_fwd_bwd(compiled, a0, b0, grad_c), eager)
    assert counters["stats"]["unique_graphs"] <= 2, counters["stats"]["unique_graphs"]


@pytest.mark.parametrize(
    "kw",
    [dict(use_gradient_sr=True), dict(out_dtype=torch.float32)],
    ids=["gradient_sr", "fp32_out"],
)
def test_gemm_fp4_mx_untraced_cases_break_the_graph(kw, monkeypatch):
    """Stochastic rounding (a host-side seed per call) and an fp32 output keep the untraced
    (``torch._dynamo.disable``) path; the plain case does not."""
    import sys

    # the package re-exports the function under this name
    mod = sys.modules["primus_turbo.pytorch.ops.gemm_fp4"]
    _skip_unless_traced_mx4()
    calls = []

    def _untraced(a, b, *args):
        calls.append(args)
        return a.new_zeros(a.shape[0], b.shape[0])

    monkeypatch.setattr(mod, "_gemm_fp4_untraced", _untraced)
    monkeypatch.setattr(mod, "_gemm_fp4_dispatch", lambda a, b, *args: a.new_ones(a.shape[0], b.shape[0]))
    out_dtype = kw.pop("out_dtype", torch.bfloat16)
    a = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")
    gemm_fp4(a, b, False, True, out_dtype, _mx4_config(**kw))
    assert len(calls) == 1
    gemm_fp4(a, b, False, True, torch.bfloat16, _mx4_config())
    assert len(calls) == 1


def _gemm_calls_under_selective_checkpointing(fn, a0, b0, grad_c, op_names, keep):
    """Forward and backward of ``fn(a, b)`` under a selective-checkpoint policy that keeps the outputs of ``op_names``
    (or recomputes everything): the number of ``op_names`` calls, and (out, a.grad, b.grad)."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint,
        create_selective_checkpoint_contexts,
    )

    ops = {getattr(torch.ops.primus_turbo, n.split("::")[1]).default for n in op_names}

    def policy(ctx, op, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE if keep and op in ops else CheckpointPolicy.PREFER_RECOMPUTE

    class _Count(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.n += func in ops
            return func(*args, **(kwargs or {}))

    a = a0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    with _Count() as count:
        c = checkpoint(
            fn, a, b, use_reentrant=False, context_fn=lambda: create_selective_checkpoint_contexts(policy)
        )
        c.backward(grad_c)
    return count.n, (c.detach(), a.grad, b.grad)


def test_gemm_fp4_kept_ops_skip_the_forward_gemm_in_the_recompute():
    """With GEMM_FP4_KEPT_OPS in a selective-checkpoint policy, the backward's recompute runs no forward GEMM (one
    GEMM call fewer than recomputing everything); the output and both gradients are bit-identical either way."""
    _skip_unless_traced_mx4()
    assert GEMM_FP4_KEPT_OPS == ("primus_turbo::gemm_fp4_impl",)
    config = _mx4_config()
    a0 = torch.randn(384, 512, dtype=torch.bfloat16, device="cuda")
    b0 = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")
    grad_c = torch.randn(384, 256, dtype=torch.bfloat16, device="cuda")

    def fn(a, b):
        return gemm_fp4(a, b, False, True, torch.bfloat16, config)

    kept, got = _gemm_calls_under_selective_checkpointing(fn, a0, b0, grad_c, GEMM_FP4_KEPT_OPS, keep=True)
    recomputed, expected = _gemm_calls_under_selective_checkpointing(
        fn, a0, b0, grad_c, GEMM_FP4_KEPT_OPS, keep=False
    )
    assert kept >= 1 and kept == recomputed - 1
    _assert_bitwise_equal(got, expected)


def test_gemm_fp4_mx_captures_and_replays_under_cuda_graphs():
    """mode="reduce-overhead": the MXFP4 GEMM is captured in CUDA graphs (no cudagraph skip) and every replay, on fresh
    inputs, is bit-identical to eager, forward and backward."""
    from torch._dynamo.utils import counters

    _skip_unless_traced_mx4()
    torch._dynamo.reset()
    counters.clear()
    config = _mx4_config()

    def fn(x, w):
        return gemm_fp4(x, w, False, True, torch.bfloat16, config)

    compiled = torch.compile(fn, mode="reduce-overhead", fullgraph=True)
    for step in range(4):  # warm-up, record, then replays
        torch.manual_seed(100 + step)
        a0 = torch.randn(384, 512, dtype=torch.bfloat16, device="cuda")
        b0 = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")
        grad_c = torch.randn(384, 256, dtype=torch.bfloat16, device="cuda")
        _assert_bitwise_equal(_fp4_fwd_bwd(compiled, a0, b0, grad_c), _fp4_fwd_bwd(fn, a0, b0, grad_c))
    assert counters["inductor"]["cudagraph_skips"] == 0


# ---------------------------------------------------------------------------
# AITER preshuffle fast-path coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "m,n,k",
    [
        # Flux 12B shapes (have AITER tuned GEMM configs); ensures real
        # coverage on shapes the production fast path actually hits.
        (16384, 3072, 3072),
        (16384, 3072, 12288),
        (16384, 12288, 3072),
        # Small shapes (fall back to AITER's default config; useful for
        # CI without a Flux-scale GPU).
        (256, 256, 128),
        (1024, 1024, 512),
    ],
)
def test_gemm_fp4_impl_aiter_preshuffle_parity(m, n, k):
    """``gemm_fp4_impl(preshuffled=True)`` must produce bitwise-identical
    output to ``gemm_fp4_impl(preshuffled=False)`` when both reach the same
    ``aiter.gemm_a4w4(..., bpreshuffle=True)`` call, just with the
    shuffles applied at different points (inside execute vs upfront).
    Locks the fast-path correctness against future regressions in AITER's
    ``shuffle_scale`` / ``shuffle_weight`` ops.
    """
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support
    from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl import gemm_fp4_impl

    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)

    import aiter

    if aiter.get_GEMM_config(m, n, k) is None:
        pytest.skip("AITER does not advertise a GEMM config for this shape")

    GlobalBackendManager.set_gemm_backend(BackendType.AITER)
    GlobalBackendManager.set_auto_tune(False)

    try:
        device = "cuda:0"
        torch.manual_seed(42)
        dtype = torch.bfloat16

        a_hp = torch.randn((m, k), dtype=dtype, device=device)
        b_hp = torch.randn((n, k), dtype=dtype, device=device)

        fp4_dtype = torch.float4_e2m1fn_x2
        granularity = ScalingGranularity.MX_BLOCKWISE
        block_size = 32

        # Vanilla (unshuffled) quantize; AITER's execute will do the
        # 3 shuffles internally.
        qa = QuantizedTensor.quantize(
            a_hp,
            fp4_dtype,
            granularity,
            block_size=block_size,
            axis=1,
            scaling_recipe=ScalingRecipe(
                use_2d_block=False,
                use_sr=False,
                use_rht=False,
                shuffle_scale=False,
                shuffle_out=False,
            ),
        )
        qb = QuantizedTensor.quantize(
            b_hp,
            fp4_dtype,
            granularity,
            block_size=block_size,
            axis=1,
            scaling_recipe=ScalingRecipe(
                use_2d_block=True,
                use_sr=False,
                use_rht=False,
                shuffle_scale=False,
                shuffle_out=False,
            ),
        )

        out_no_pre = gemm_fp4_impl(
            qa.qdata,
            qa.scale_inv,
            False,
            qb.qdata,
            qb.scale_inv,
            True,
            dtype,
            False,
            granularity=granularity.value,
            default_backend=BackendType.AITER.value,
            preshuffled=False,
        )

        # Pre-shuffle once outside the call; AITER's execute now skips
        # the 3 shuffle kernels and goes straight to gemm_a4w4.
        shuffled_a_scale = torch.ops.primus_turbo_cpp_extension.shuffle_scale(qa.scale_inv, [16, 16])
        shuffled_b_scale = torch.ops.primus_turbo_cpp_extension.shuffle_scale(qb.scale_inv, [16, 16])
        shuffled_b_data = torch.ops.primus_turbo_cpp_extension.shuffle_weight(qb.qdata, [16, 16])

        out_pre = gemm_fp4_impl(
            qa.qdata,
            shuffled_a_scale,
            False,
            shuffled_b_data,
            shuffled_b_scale,
            True,
            dtype,
            False,
            granularity=granularity.value,
            default_backend=BackendType.AITER.value,
            preshuffled=True,
        )

        torch.cuda.synchronize()
        assert out_no_pre.shape == out_pre.shape
        # Both paths converge on the same aiter.gemm_a4w4(bpreshuffle=True)
        # consuming the same byte-identical shuffled inputs -> outputs match.
        assert torch.equal(out_no_pre, out_pre), (
            "preshuffled=True must match preshuffled=False bit-for-bit on the AITER backend"
        )
    finally:
        GlobalBackendManager.reset()


# (M, K, I): the smallest that clear dense_glu_epi_quant_supported (M % 256, I % 64,
# K // 256 >= 4) and the FlyDSL GEMM's 64-multiple requirement.
_MLP_MKI = (512, 1024, 1024)
# Llama-3.1-8B's own MLP, one case: it is far more work than the small one.
_MLP_MKI_LLAMA = (8192, 4096, 14336)

_MLP_GATES = {"silu": F.silu, "gelu": lambda t: F.gelu(t, approximate="tanh")}
# Sized against these leaves rather than borrowed: a limit small enough to saturate
# most of l1 leaves dx with no signal, and the test then measures nothing.
_MLP_CLAMP_LIMIT = 1.0
_MLP_SNR_THRESHOLD = 6.0
# The clamp's dead band costs the gradients a little.
_MLP_CLAMP_SNR_THRESHOLD = 7.0


def _mlp_fp4_leaves(dtype, seed=42, mki=None):
    m, k, i = mki or _MLP_MKI
    torch.manual_seed(seed)
    device = "cuda:0"
    x = torch.randn((m, k), dtype=dtype, device=device, requires_grad=True)
    w1 = (torch.randn((2 * i, k), dtype=dtype, device=device) * 0.02).requires_grad_(True)
    w2 = (torch.randn((k, i), dtype=dtype, device=device) * 0.02).requires_grad_(True)
    grad_out = torch.randn((m, k), dtype=dtype, device=device) * 0.1
    return x, w1, w2, grad_out


def _mlp_fp4_run(dtype, prequantize_x=False, activation="silu", clamp_limit=None, mki=None):
    from primus_turbo.pytorch.core.quantized_tensor import (
        QuantizedTensor,
        QuantizedTensorPair,
    )
    from primus_turbo.pytorch.ops import mlp_fp4

    x, w1, w2, grad_out = _mlp_fp4_leaves(dtype, mki=mki)
    x_in = x
    if prequantize_x:
        # data is the row-wise operand, data_t the col-wise (RHT) wgrad one.
        from primus_turbo.pytorch.ops.quantization import quantize_fp4_with_trans

        row_recipe, col_recipe = ScalingRecipe(), ScalingRecipe(use_rht=True)
        row, row_scale, col, col_scale = quantize_fp4_with_trans(
            x.detach(),
            float4_e2m1fn_x2,
            ScalingGranularity.MX_BLOCKWISE,
            block_size=32,
            scaling_recipe=row_recipe,
            scaling_recipe_for_trans=col_recipe,
        )

        def _wrap(data, scale_inv, shape, recipe, axis):
            return QuantizedTensor(
                data,
                scale_inv,
                shape=shape,
                orig_dtype=x.dtype,
                dest_dtype=float4_e2m1fn_x2,
                granularity=ScalingGranularity.MX_BLOCKWISE,
                block_size=32,
                scaling_recipe=recipe,
                quantized_axis=axis,
            )

        m, k, _ = mki or _MLP_MKI
        x_in = QuantizedTensorPair(
            _wrap(row, row_scale, torch.Size((m, k)), row_recipe, -1),
            _wrap(col, col_scale, torch.Size((k, m)), col_recipe, -2),
        )
    out = mlp_fp4(x_in, w1, w2, activation=activation, clamp_limit=clamp_limit)
    out.backward(grad_out)
    return out.detach(), (None if prequantize_x else x.grad), w1.grad, w2.grad


def _mlp_fp4_reference(dtype, activation="silu", clamp_limit=None, mki=None):
    i = (mki or _MLP_MKI)[2]
    x, w1, w2, grad_out = _mlp_fp4_leaves(dtype, mki=mki)
    l1 = x.float() @ w1.float().t()
    gate, up = l1[:, :i], l1[:, i:]
    if clamp_limit is not None:
        # The gate saturates from above only; the linear half from both sides.
        gate = gate.clamp(max=clamp_limit)
        up = up.clamp(min=-clamp_limit, max=clamp_limit)
    act = _MLP_GATES[activation](gate) * up
    out = act @ w2.float().t()
    out.backward(grad_out.float())
    return out.detach(), x.grad, w1.grad, w2.grad


_MLP_FP4_TENSORS = ("out", "dx", "dw1", "dw2")


@pytest.mark.parametrize(
    "mki, activation, clamp_limit",
    [
        (_MLP_MKI, "silu", None),
        (_MLP_MKI, "gelu", None),
        (_MLP_MKI, "silu", _MLP_CLAMP_LIMIT),
        (_MLP_MKI, "gelu", _MLP_CLAMP_LIMIT),
        pytest.param(_MLP_MKI_LLAMA, "silu", None, id="llama3.1-8b"),
    ],
)
def test_mlp_fp4_mx_blockwise(mki, activation, clamp_limit):
    """``mlp_fp4`` end to end against an eager fp32 reference.

    The floor is low for the same reason the grouped MLP's is: MXFP4 carries ~2 mantissa
    bits and this stacks four quantizations plus the wgrad operands' RHT, so it catches a
    wrong answer rather than the quantization.
    """
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)

    floor = _MLP_SNR_THRESHOLD if clamp_limit is None else _MLP_CLAMP_SNR_THRESHOLD
    ref = _mlp_fp4_reference(torch.bfloat16, activation, clamp_limit, mki)
    got = _mlp_fp4_run(torch.bfloat16, activation=activation, clamp_limit=clamp_limit, mki=mki)
    for name, r, g in zip(_MLP_FP4_TENSORS, ref, got):
        snr = compute_snr(r.float(), g.float())
        print(f"{name}-SNR: {snr:.2f} dB")
        assert snr > floor, f"{name} snr too low"


def test_mlp_fp4_accepts_a_prequantized_x():
    """A caller that already has x quantized must get the same numbers.

    This is the only way to hand the op a pre-quantized activation, so it is also
    what the fused RMSNorm entry point feeds it.
    """
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support

    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)

    plain = _mlp_fp4_run(torch.bfloat16)
    pre = _mlp_fp4_run(torch.bfloat16, prequantize_x=True)
    for name, a, b in zip(_MLP_FP4_TENSORS, plain, pre):
        if a is None or b is None:  # dx: a QuantizedTensor x is not a leaf
            continue
        snr = compute_snr(a.float(), b.float())
        print(f"{name}-SNR: {snr:.2f} dB")
        assert snr > 100, f"{name} must be reproduced, got {snr:.2f} dB"


def test_rmsnorm_residual_fp4_feeds_mlp_fp4():
    """The fused norm's pair feeds the MLP directly and still carries the gradient."""
    from primus_turbo.pytorch.core.low_precision import check_mxfp4_support
    from primus_turbo.pytorch.ops import mlp_fp4
    from primus_turbo.pytorch.ops.normalization import rmsnorm_residual_fp4

    mxfp4_supported, reason = check_mxfp4_support()
    if not mxfp4_supported:
        pytest.skip(reason)

    m, k, i = _MLP_MKI
    torch.manual_seed(42)
    device = "cuda:0"
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device, requires_grad=True)
    residual = torch.randn((m, k), dtype=torch.bfloat16, device=device, requires_grad=True)
    gamma = torch.randn((k,), dtype=torch.bfloat16, device=device, requires_grad=True)
    w1 = (torch.randn((2 * i, k), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)
    w2 = (torch.randn((k, i), dtype=torch.bfloat16, device=device) * 0.02).requires_grad_(True)

    y, x_plus_r, y_fp4 = rmsnorm_residual_fp4(x, residual, gamma)
    out = mlp_fp4(y_fp4, w1, w2)
    out.backward(torch.randn_like(out) * 0.1)

    assert out.shape == (m, k)
    assert torch.isfinite(out).all()
    assert torch.isfinite(y).all() and torch.isfinite(x_plus_r).all()
    # The pair is a straight-through estimator for y, so the dgrad has to land here.
    for name, t in (("x", x), ("residual", residual), ("gamma", gamma)):
        assert t.grad is not None, f"{name} got no gradient through the quantized pair"
        assert torch.isfinite(t.grad).all(), f"{name} gradient is not finite"


# ---------------------------------------------------------------------------
# Determinism (--deterministic-only): bit-exact across repeats on determinism_helper's harness.
# ---------------------------------------------------------------------------
_DET_GEMM_FP4_MNK = [
    (256, 256, 256),
    (512, 512, 256),
    (1024, 1024, 512),
    # Grids whose N tile is the narrow 192-wide one, at two and one tiles per workgroup.
    (4096, 6144, 8192),
    (4096, 5760, 8192),
]
# AITER is bf16-only.
_DET_GEMM_FP4_BACKEND_DTYPES = [
    pytest.param(BackendType.AITER, torch.bfloat16, id="AITER-bf16"),
    pytest.param(BackendType.HIPBLASLT, torch.bfloat16, id="HIPBLASLT-bf16"),
    pytest.param(BackendType.HIPBLASLT, torch.float16, id="HIPBLASLT-fp16"),
    pytest.param(BackendType.FLYDSL, torch.bfloat16, id="FLYDSL-bf16"),
    pytest.param(BackendType.FLYDSL, torch.float16, id="FLYDSL-fp16"),
]


@pytest.mark.parametrize("mnk", _DET_GEMM_FP4_MNK)
@pytest.mark.parametrize("backend, dtype", _DET_GEMM_FP4_BACKEND_DTYPES)
@pytest.mark.deterministic
def test_det_gemm_fp4(request, det_seed, mnk, backend, dtype):
    """Dense MXFP4 NT GEMM fwd + bwd with SR off."""
    require_mxfp4()
    m, n, k = mnk
    if backend == BackendType.FLYDSL and not (m % 64 == 0 and n % 64 == 0 and k % 64 == 0):
        pytest.skip("FlyDSL MXFP4 backend requires M/N/K all multiples of 64")
    GlobalBackendManager.set_gemm_backend(backend)
    gen = make_generator(det_seed)
    a0 = randn((m, k), dtype, gen, normalize=True)
    b0 = randn((n, k), dtype, gen, normalize=True)
    g = randn((m, n), dtype, gen)
    config = fp4_config()

    def run_once(mid):
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        c = gemm_fp4(a, b, False, True, dtype, config)
        mid()
        c.backward(g)
        return {"out": c, "dgrad": a.grad, "wgrad": b.grad}

    check_determinism(request.node.nodeid, run_once, dense_ref(a0, b0, g), snr_floor=10)


# MXFP4 FlyDSL beta=1 wgrad (contracting over M): M=1024 runs the accumulating epilogue
# unsplit, M=4096 takes the 2-way split-K + fold.
_DET_ACCUM_EPI = (1024, 2048, 1536)
_DET_ACCUM_SPLIT = (4096, 2048, 1536)


# (backend, main_grad dtype, shape). FlyDSL's 16-bit accumulate epilogue takes main_grad in
# the output dtype.
@pytest.mark.parametrize("microbatches", [1, 2], ids=["mb1", "mb2"])
@pytest.mark.parametrize(
    "backend, main_grad_dtype, shape",
    [
        pytest.param(BackendType.HIPBLASLT, torch.float32, ACCUM_DENSE_SHAPE, id="gemm_fp4-HIPBLASLT"),
        pytest.param(BackendType.FLYDSL, torch.bfloat16, _DET_ACCUM_EPI, id="gemm_fp4-FLYDSL-M1024"),
        pytest.param(BackendType.FLYDSL, torch.bfloat16, _DET_ACCUM_SPLIT, id="gemm_fp4-FLYDSL-M4096"),
    ],
)
@pytest.mark.deterministic
def test_det_fused_grad_accum(request, det_seed, backend, main_grad_dtype, shape, microbatches):
    require_mxfp4()
    if backend == BackendType.FLYDSL:
        require_gfx950("FlyDSL")
    GlobalBackendManager.set_gemm_backend(backend)
    config = fp4_config()
    check_fused_grad_accum(
        request.node.nodeid,
        det_seed,
        lambda a, b, _: gemm_fp4(
            a, b, trans_b=True, out_dtype=torch.bfloat16, config=config, fuse_bgrad_accum_pattern="megatron"
        ),
        shape,
        main_grad_dtype,
        8,
        microbatches,
    )


# (M, K, I): the dense GLU quant epilogue needs M % 256, I % 64 and K // 256 >= 4.
DET_MLP_SHAPES = [(512, 1024, 1024), (2048, 1024, 1024)]


@pytest.mark.parametrize("m, k, i", DET_MLP_SHAPES)
@pytest.mark.parametrize(
    "activation, clamp_limit", [("silu", None), ("gelu", 1.0)], ids=["silu", "gelu-clamp"]
)
@pytest.mark.deterministic
def test_det_mlp_fp4(request, det_seed, m, k, i, activation, clamp_limit):
    from primus_turbo.pytorch.ops import mlp_fp4

    require_mxfp4()
    gen = make_generator(det_seed)
    x0 = randn((m, k), torch.bfloat16, gen)
    w10 = randn((2 * i, k), torch.bfloat16, gen, scale=0.02)
    w20 = randn((k, i), torch.bfloat16, gen, scale=0.02)
    g = randn((m, k), torch.bfloat16, gen, scale=0.1)

    def run_once(mid):
        x, w1, w2 = [t.clone().requires_grad_(True) for t in (x0, w10, w20)]
        out = mlp_fp4(x, w1, w2, activation=activation, clamp_limit=clamp_limit)
        mid()
        out.backward(g)
        return {"out": out, "grad_x": x.grad, "grad_w1": w1.grad, "grad_w2": w2.grad}

    x, w1, w2 = fp32_leaves(x0, w10, w20)
    out = glu(x @ w1.t(), activation, clamp_limit) @ w2.t()
    out.backward(g.float())
    ref = {"out": out.detach(), "grad_x": x.grad, "grad_w1": w1.grad, "grad_w2": w2.grad}
    check_determinism(request.node.nodeid, run_once, ref, snr_floor=6)


# ----------------------------------------------------------------------------- padded-K scale prepack
# The quantisers pad the scale columns to ceil(K/128)*4; preshuffle_mxfp4_scales packs the first K/32
# of them at the row stride. The host-side tests need flydsl only, the GEMM tests need gfx950.


def _pk_flydsl_mxfp4_stock():
    pytest.importorskip("flydsl")
    from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel_stock

    return gemm_mxfp4_kernel_stock


_PK_VOCAB_K = 202048  # Llama-4 vocab: K % 128 == 64, scales padded 6314 -> 6316


def _pk_scales(rows, cols, device="cpu"):
    return torch.zeros((rows, cols), dtype=torch.uint8, device=device)


# ----------------------------------------------------------------------------- shape logic (CPU)


def test_quantiser_padded_scale_rows_are_accepted():
    G = _pk_flydsl_mxfp4_stock()
    width, pa, pb = G._mxfp4_canonical_scale_rows(_pk_scales(4096, 6316), _pk_scales(5120, 6316), _PK_VOCAB_K)
    assert (width, pa, pb) == (6314, 6316, 6316)


def test_bare_scale_rows_keep_their_width_as_pitch():
    G = _pk_flydsl_mxfp4_stock()
    width, pa, pb = G._mxfp4_canonical_scale_rows(_pk_scales(256, 6314), _pk_scales(512, 6314), _PK_VOCAB_K)
    assert (width, pa, pb) == (6314, 6314, 6314)


def test_a_sliced_view_reads_at_its_parent_stride():
    G = _pk_flydsl_mxfp4_stock()
    a = _pk_scales(256, 6316)[:, :6314]
    width, pa, pb = G._mxfp4_canonical_scale_rows(a, _pk_scales(256, 6314), _PK_VOCAB_K)
    assert (width, pa, pb) == (6314, 6316, 6314)


@pytest.mark.parametrize("K", [_PK_VOCAB_K, 2880, 1088, 4096, 3200])
def test_column_bounds(K):
    G = _pk_flydsl_mxfp4_stock()
    width, top = K // 32, (K + 255) // 256 * 8
    hip_cols = (K + 127) // 128 * 4  # what the HIP / FlyDSL quantisers emit
    assert width <= hip_cols <= top
    for cols in sorted({width, hip_cols, top}):
        G._mxfp4_canonical_scale_rows(_pk_scales(64, cols), _pk_scales(64, cols), K)
    for cols in (width - 1, top + 1):
        with pytest.raises(AssertionError, match="scale K mismatch"):
            G._mxfp4_canonical_scale_rows(_pk_scales(64, cols), _pk_scales(64, width), K)
        with pytest.raises(AssertionError, match="scale K mismatch"):
            G._mxfp4_canonical_scale_rows(_pk_scales(64, width), _pk_scales(64, cols), K)


def test_aligned_k_still_needs_exact_columns():
    G = _pk_flydsl_mxfp4_stock()
    # K % 256 == 0: nothing pads, so anything but K/32 columns is a caller error, as before.
    G._mxfp4_canonical_scale_rows(_pk_scales(64, 128), _pk_scales(64, 128), 4096)
    with pytest.raises(AssertionError, match="scale K mismatch"):
        G._mxfp4_canonical_scale_rows(_pk_scales(64, 132), _pk_scales(64, 132), 4096)


def test_quantiser_padding_is_always_within_bounds():
    _pk_flydsl_mxfp4_stock()
    for K in range(64, 1 << 19, 64):
        assert K // 32 <= (K + 127) // 128 * 4 <= (K + 255) // 256 * 8


def test_k_must_be_on_64():
    G = _pk_flydsl_mxfp4_stock()
    with pytest.raises(AssertionError, match="multiple of 64"):
        G._mxfp4_canonical_scale_rows(_pk_scales(64, 3), _pk_scales(64, 3), 96)


@pytest.mark.parametrize("K", [_PK_VOCAB_K, 2880, 1088])
def test_preshuffle_accepts_quantiser_padded_scales(K, monkeypatch):
    """The launch gets the true K/32 width and the tensor's row stride (captured, not run)."""
    G = _pk_flydsl_mxfp4_stock()
    seen = {}

    def fake_launch(**kw):
        seen.update(kw)
        raise RuntimeError("captured")

    monkeypatch.setattr(G, "_get_mxfp4_preshuffle_launch", fake_launch)
    pad = (K + 127) // 128 * 4
    with pytest.raises(RuntimeError, match="captured"):
        G.preshuffle_mxfp4_scales(_pk_scales(256, pad), _pk_scales(256, pad), 256, 256, K)
    assert (seen["sc_row"], seen["src_pitch"], seen["k128"]) == (K // 32, pad, (K + 255) // 256 * 2)


def _assert_preshuffle_variants_kept_apart(variants):
    """Each preshuffle variant gets its own launch, and with it its own kernel.

    flydsl 0.3 keys its JIT cache on a launch's source and closure scalars (nested kernels
    included), so those must differ too; 0.5 keys it on the traced IR, which a baked value
    changes by itself. Host-side only (no compile, no device)."""
    G = _pk_flydsl_mxfp4_stock()
    from flydsl.compiler import jit_function

    G._MXFP4_PRESHUF_LAUNCH_CACHE.clear()
    launches = [G._get_mxfp4_preshuffle_launch(b_ilv=0, sc_row=6314, k128=1580, **kw) for kw in variants]
    assert len(set(map(id, launches))) == len(variants)
    cache_key = getattr(jit_function, "_jit_function_cache_key", None)
    if cache_key is not None:
        assert len({cache_key(launch.func) for launch in launches}) == len(variants)


def test_row_pitch_keys_the_preshuffle_jit_cache():
    """The source row stride is baked into the packer; two strides must not share a kernel."""
    _assert_preshuffle_variants_kept_apart([dict(src_unit=2, src_pitch=pitch) for pitch in (0, 6316, 6320)])


def test_tail_mask_keys_the_preshuffle_jit_cache():
    """Dword loads with ``tail_mask`` are a different kernel from the 2-byte loads at the same pitch."""
    _assert_preshuffle_variants_kept_apart(
        [dict(src_unit=2, src_pitch=6316, tail_mask=False), dict(src_unit=4, src_pitch=6316, tail_mask=True)]
    )


@pytest.mark.parametrize("K", [_PK_VOCAB_K, 2880, 1088])
def test_padded_rows_take_dword_loads(K, monkeypatch):
    """Padded rows (pitch ceil(K/128)*4) load a dword at a time; bare K/32 rows keep width-limited loads."""
    G = _pk_flydsl_mxfp4_stock()
    seen = {}

    def fake_launch(**kw):
        seen.update(kw)
        raise RuntimeError("captured")

    monkeypatch.setattr(G, "_get_mxfp4_preshuffle_launch", fake_launch)
    pad = (K + 127) // 128 * 4
    for cols, unit, tail in ((pad, 4, True), (K // 32, G._mxfp4_sc_unit(K // 32), False)):
        seen.clear()
        with pytest.raises(RuntimeError, match="captured"):
            G.preshuffle_mxfp4_scales(_pk_scales(256, cols), _pk_scales(256, cols), 256, 256, K)
        assert (seen["src_unit"], seen["tail_mask"]) == (unit, tail)


# ----------------------------------------------------------------------------- gfx950


def _pk_require_gfx950():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.major, props.minor) != (9, 5):
        pytest.skip("FlyDSL MXFP4 GEMM requires gfx950")


def _pk_quant(x, quantiser):
    from primus_turbo.pytorch.core.low_precision import (
        ScalingGranularity,
        ScalingRecipe,
    )
    from primus_turbo.pytorch.ops.quantization import quantize_fp4, quantize_fp4_with_trans

    recipe = ScalingRecipe(
        use_2d_block=False, use_sr=False, use_rht=False, shuffle_scale=False, shuffle_out=False
    )
    kw = dict(block_size=32, scaling_recipe=recipe)
    if quantiser == "hip":
        return quantize_fp4(x, torch.float4_e2m1fn_x2, ScalingGranularity.MX_BLOCKWISE, axis=1, **kw)
    # bf16 2D: the FlyDSL dual; its row side is the GEMM's NT operand.
    row, row_sc, _, _ = quantize_fp4_with_trans(
        x, torch.float4_e2m1fn_x2, ScalingGranularity.MX_BLOCKWISE, scaling_recipe_for_trans=recipe, **kw
    )
    return row, row_sc


_PK_FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def _pk_dequant(q, sc, K):
    """fp4 [rows, >= K/2] + E8M0 [rows, >= K/32] -> float64 [rows, K], first K columns only."""
    b = q.view(torch.uint8)[:, : K // 2].to(torch.int64)
    nib = torch.stack((b & 0xF, b >> 4), dim=-1).reshape(b.shape[0], K)
    lut = torch.cat((_PK_FP4, -_PK_FP4)).to(q.device)
    v = lut[nib]
    s = torch.exp2(sc.view(torch.uint8)[:, : K // 32].to(torch.float64) - 127)
    return (v.view(b.shape[0], K // 32, 32) * s[..., None]).view(b.shape[0], K)


# (M, N, K): the bench's vocab dgrad (cut down in M / N), and two more K % 128 == 64.
_PK_SHAPES = [(256, 512, _PK_VOCAB_K), (512, 768, 2880), (256, 256, 1088)]


@pytest.mark.parametrize("quantiser", ["hip", "flydsl_dual"])
@pytest.mark.parametrize("M,N,K", _PK_SHAPES)
def test_quantiser_pads_with_zeros(M, N, K, quantiser):
    """What makes the canonical path's padded contraction exact: zero data, zero scales."""
    _pk_flydsl_mxfp4_stock()
    _pk_require_gfx950()
    torch.manual_seed(0)
    q, sc = _pk_quant(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"), quantiser)
    cols = (K + 127) // 128 * 4
    assert sc.shape == (M, cols)
    assert q.view(torch.uint8).shape[1] == cols * 16
    assert not sc.view(torch.uint8)[:, K // 32 :].any()
    assert not q.view(torch.uint8)[:, K // 2 :].any()


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("quantiser", ["hip", "flydsl_dual"])
@pytest.mark.parametrize("M,N,K", _PK_SHAPES)
def test_prepacked_matches_repacked_on_padded_scales(M, N, K, quantiser, out_dtype):
    G = _pk_flydsl_mxfp4_stock()
    _pk_require_gfx950()
    torch.manual_seed(1234)
    a, a_s = _pk_quant(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"), quantiser)
    b, b_s = _pk_quant(torch.randn((N, K), dtype=torch.bfloat16, device="cuda"), quantiser)
    assert a_s.shape[1] * 32 > K  # the quantiser padded: the case the packer used to reject
    w = K // 32
    a_bare, b_bare = a_s[:, :w].contiguous(), b_s[:, :w].contiguous()

    # The packed layout is a function of the first K/32 columns alone: padded, bare and mixed
    # (one operand padded, one bare: the packer falls back to bare rows for both) agree.
    a_sp, b_sp = G.preshuffle_mxfp4_scales(a_s, b_s, M, N, K, out_dtype=out_dtype)
    a_ref, b_ref = G.preshuffle_mxfp4_scales(a_bare, b_bare, M, N, K, out_dtype=out_dtype)
    a_mix, b_mix = G.preshuffle_mxfp4_scales(a_s, b_bare, M, N, K, out_dtype=out_dtype)
    assert torch.equal(a_sp, a_ref) and torch.equal(b_sp, b_ref)
    assert torch.equal(a_mix, a_ref) and torch.equal(b_mix, b_ref)
    # The dword loads of padded rows read the pad bytes; they must not reach the packed layout.
    a_dirty, b_dirty = a_s.clone(), b_s.clone()
    a_dirty.view(torch.uint8)[:, w:] = 0xFF
    b_dirty.view(torch.uint8)[:, w:] = 0x7F
    a_dp, b_dp = G.preshuffle_mxfp4_scales(a_dirty, b_dirty, M, N, K, out_dtype=out_dtype)
    assert torch.equal(a_dp, a_ref) and torch.equal(b_dp, b_ref)

    # Canonical, contracting over the quantiser's pad (K from the scale columns) ...
    repacked = G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, out_dtype=out_dtype)
    # ... canonical over the bare K/32 columns (the true K) ...
    bare = G.gemm_mxfp4_flydsl_kernel(a, a_bare, b, b_bare, out_dtype=out_dtype)
    # ... and prepacked with the true K: all the same bits.
    packed = G.gemm_mxfp4_flydsl_kernel(a, a_sp, b, b_sp, out_dtype=out_dtype, scales_prepacked=True, k=K)
    assert torch.isfinite(repacked.float()).all()
    assert torch.equal(repacked, bare)
    assert torch.equal(repacked, packed)

    # And the bits are the true-K product, not something computed over garbage.
    ref = _pk_dequant(a, a_s, K) @ _pk_dequant(b, b_s, K).T
    err = (packed.double() - ref).abs().max().item()
    assert err <= 1e-2 * ref.abs().max().item(), err
