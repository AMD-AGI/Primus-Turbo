###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import dataclasses
import importlib

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.low_precision import (
    MXFP8_BLOCK_SIZE,
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp8_support,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
)
from primus_turbo.pytorch.core.utils import (
    build_ck,
    get_device_compute_capability,
    is_gfx1250,
)
from primus_turbo.pytorch.ops import GEMM_FP8_KEPT_OPS, gemm_fp8
from primus_turbo.pytorch.ops.gemm_fp8 import _nt_gradients
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    ACCUM_DENSE_SHAPE,
    DET_DTYPES,
    _det_seed,
    check_determinism,
    check_fused_grad_accum,
    dense_ref,
    make_generator,
    mx8_config,
    randn,
    require_gfx950,
    require_mxfp8,
    skip_flydsl_on_gfx942,
)
from tests.pytorch.ops.gemm_shapes_helper import (
    GEMM_FP8_BLOCKWISE_SHAPES,
    GEMM_FP8_BLOCKWISE_SHAPES_SMALL,
    GEMM_FP8_SHAPES,
    GEMM_FP8_SHAPES_SMALL,
    GEMM_MX_SHAPES,
    GEMM_MX_SHAPES_SMALL,
)
from tests.pytorch.test_utils import compute_snr

torch.manual_seed(42)

# (backend, auto_tune): auto_tune is ignored when a backend is pinned.
TENSORWISE_BACKEND_CONFIGS = [
    (None, False),
    (None, True),
    (BackendType.TRITON, False),
    (BackendType.CK, False),
    (BackendType.HIPBLASLT, False),
]
TRITON_CK_BACKEND_CONFIGS = [
    (None, False),
    (None, True),
    (BackendType.TRITON, False),
    (BackendType.CK, False),
]
MX_BACKEND_CONFIGS = [
    (None, False),
    (None, True),
    (BackendType.HIPBLASLT, False),
    (BackendType.TURBO, False),
]


def _run_gemm_fp8_test(
    m: int,
    n: int,
    k: int,
    layout: str,
    format: Format,
    dtype: torch.dtype,
    granularity: ScalingGranularity,
    backend: BackendType | None,
    auto_tune: bool,
    block_size: int | None = None,
):
    """Common test logic for gemm_fp8 with different scaling granularities."""
    # Skip redundant test: auto_tune is ignored when backend is explicitly specified
    if backend is not None and auto_tune:
        pytest.skip("auto_tune is ignored when backend is explicitly specified")

    # Set backend and auto_tune config
    GlobalBackendManager.set_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(auto_tune)

    print(
        f"\nM={m}, N={n}, K={k}, layout={layout}, dtype={dtype}, format={format}, "
        f"granularity={granularity}, block_size={block_size}, backend={backend}, auto_tune={auto_tune}"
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
    grad_c = torch.randn_like(c_ref)
    c_ref.backward(grad_c)
    torch.cuda.synchronize()

    # Config + FWD + BWD
    if block_size is not None:
        scale_dtype = ScaleDtype.E8M0 if granularity == ScalingGranularity.MX_BLOCKWISE else ScaleDtype.FP32
        config = Float8QuantConfig(
            granularity=granularity, format=format, block_size=block_size, scale_dtype=scale_dtype
        )
    else:
        config = Float8QuantConfig(granularity=granularity, format=format)
    print(config)
    c = gemm_fp8(a, b, trans_a, trans_b, dtype, config)
    c.backward(grad_c)

    # Check Shape
    assert c.shape == c_ref.shape
    assert a.grad.shape == a_ref.grad.shape
    assert b.grad.shape == b_ref.grad.shape

    snr_threshold = 25 if format == Format.E4M3 else 20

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


@pytest.mark.parametrize("m, n, k", GEMM_FP8_SHAPES)
@pytest.mark.parametrize("layout", ["NN", "NT"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2, Format.HYBRID])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend, auto_tune", TENSORWISE_BACKEND_CONFIGS)
def test_gemm_fp8_tensorwise(m, n, k, layout, format, dtype, backend, auto_tune):
    if m % 32 != 0 and backend == BackendType.CK:
        pytest.skip("CK backend requires m to be a multiple of 32")

    _run_gemm_fp8_test(
        m=m,
        n=n,
        k=k,
        layout=layout,
        format=format,
        dtype=dtype,
        granularity=ScalingGranularity.TENSORWISE,
        backend=backend,
        auto_tune=auto_tune,
    )


@pytest.mark.parametrize("m, n, k", GEMM_FP8_SHAPES)
@pytest.mark.parametrize("layout", ["NN", "NT"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend, auto_tune", TRITON_CK_BACKEND_CONFIGS)
def test_gemm_fp8_rowwise(m, n, k, layout, format, dtype, backend, auto_tune):
    if m % 32 != 0 and backend == BackendType.CK:
        pytest.skip("CK backend requires m to be a multiple of 32")

    _run_gemm_fp8_test(
        m=m,
        n=n,
        k=k,
        layout=layout,
        format=format,
        dtype=dtype,
        granularity=ScalingGranularity.ROWWISE,
        backend=backend,
        auto_tune=auto_tune,
    )


@pytest.mark.parametrize("m, n, k", GEMM_FP8_BLOCKWISE_SHAPES)
@pytest.mark.parametrize("layout", ["NT", "NN"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("backend, auto_tune", TRITON_CK_BACKEND_CONFIGS)
def test_gemm_fp8_blockwise(m, n, k, layout, format, dtype, block_size, backend, auto_tune):
    def run():
        _run_gemm_fp8_test(
            m=m,
            n=n,
            k=k,
            layout=layout,
            format=format,
            dtype=dtype,
            granularity=ScalingGranularity.BLOCKWISE,
            backend=backend,
            auto_tune=auto_tune,
            block_size=block_size,
        )

    if backend == BackendType.CK and k <= 128:
        # CK's blockwise pipeline computes at least two K tiles; with one it used to add an
        # out-of-range second tile (wrong NT results). A pinned CK must refuse, not run.
        try:
            with pytest.raises(ValueError, match="cannot handle the given inputs"):
                run()
        finally:
            GlobalBackendManager.reset()
        return
    run()


@pytest.mark.parametrize("m, n, k", GEMM_MX_SHAPES)
@pytest.mark.parametrize("layout", ["NT"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2, Format.HYBRID])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend, auto_tune", MX_BACKEND_CONFIGS)
def test_gemm_fp8_mx_blockwise(m, n, k, layout, format, dtype, backend, auto_tune):
    # NOTE: m, n and k must be multiples of 16 for MX_BLOCKWISE.
    assert m % 16 == 0 and n % 16 == 0 and k % 16 == 0, "m, n and k must be multiples of 16"

    # Skip unit test on gfx942.
    mxfp8_supported, reason = check_mxfp8_support()
    if not mxfp8_supported:
        pytest.skip(reason)

    if backend == BackendType.TURBO:
        if layout != "NT" or m % 16 != 0 or n % 16 != 0 or k % 128 != 0 or k < 384:
            pytest.skip("TURBO backend requires NT layout, m/n%16==0, k%128==0, k>=384")
        # Backward GEMMs use m and n as their k dimension; they must also satisfy TURBO constraints
        if m % 128 != 0 or m < 384 or n % 128 != 0 or n < 384:
            pytest.skip("TURBO backward GEMMs require m,n%128==0 and m,n>=384")

    _run_gemm_fp8_test(
        m=m,
        n=n,
        k=k,
        layout=layout,
        format=format,
        dtype=dtype,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        backend=backend,
        auto_tune=auto_tune,
        block_size=32,
    )


def _get_fp8_dtype(fmt: Format, is_fwd: bool):
    if fmt == Format.E4M3:
        return float8_e4m3
    if fmt == Format.E5M2:
        return float8_e5m2
    if fmt == Format.HYBRID:
        return float8_e4m3 if is_fwd else float8_e5m2
    raise ValueError(f"Unsupported format: {fmt}")


def _run_gemm_fp8_quantized_tensor_test(
    m: int,
    n: int,
    k: int,
    layout: str,
    format: Format,
    dtype: torch.dtype,
    granularity: ScalingGranularity,
    block_size: int | None = None,
    backend: BackendType | None = None,
    auto_tune: bool = False,
):
    """Shared helper: externally quantize a (and optionally b) into QuantizedTensor,
    pass them into gemm_fp8, and validate forward/backward SNR vs a bf16/fp16 ref.
    """
    # Skip redundant test: auto_tune is ignored when backend is explicitly specified
    if backend is not None and auto_tune:
        pytest.skip("auto_tune is ignored when backend is explicitly specified")

    GlobalBackendManager.set_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(auto_tune)

    device = "cuda:0"
    torch.manual_seed(42)

    trans_a = layout[0] == "T"
    trans_b = layout[1] == "T"
    assert not trans_a, "trans_a has to be False"

    a_shape = (m, k)
    b_shape = (n, k) if trans_b else (k, n)
    a = torch.randn(a_shape, dtype=dtype, device=device, requires_grad=True)
    b = torch.randn(b_shape, dtype=dtype, device=device, requires_grad=True)
    a_ref = a.detach().clone().requires_grad_()
    b_ref = b.detach().clone().requires_grad_()

    scale_dtype = ScaleDtype.E8M0 if granularity == ScalingGranularity.MX_BLOCKWISE else ScaleDtype.FP32
    if block_size is not None:
        config = Float8QuantConfig(
            granularity=granularity,
            format=format,
            block_size=block_size,
            scale_dtype=scale_dtype,
        )
    else:
        config = Float8QuantConfig(granularity=granularity, format=format)

    # Externally construct QuantizedTensor.
    fwd_dtype = _get_fp8_dtype(format, is_fwd=True)

    # a: activation
    a_kwargs = dict()
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        a_kwargs["scaling_recipe"] = ScalingRecipe()

    # a is always (M, K) here (trans_a asserted False above), so K = axis=-1.
    # FP8Gemm{Tensor,Row,MX}Function all expect a's row-wise scale along axis=-1.
    qt_a = QuantizedTensor.quantize(
        a,
        fwd_dtype,
        config.granularity,
        block_size=config.block_size,
        axis=-1,
        **a_kwargs,
    )

    b_kwargs = dict()
    if granularity in (ScalingGranularity.MX_BLOCKWISE, ScalingGranularity.BLOCKWISE):
        # MX / BLOCKWISE weights use a 2D block scale.
        b_kwargs["scaling_recipe"] = ScalingRecipe(use_2d_block=True)

    qt_b = QuantizedTensor.quantize(
        b,
        fwd_dtype,
        config.granularity,
        block_size=config.block_size,
        axis=-1 if trans_b else -2,
        **b_kwargs,
    )

    # Reference
    a_mat = a_ref
    b_mat = b_ref.T if trans_b else b_ref
    c_ref = a_mat @ b_mat
    grad_c = torch.randn_like(c_ref)
    c_ref.backward(grad_c)

    c = gemm_fp8(
        QuantizedTensorPair(data=qt_a, data_t=None),
        QuantizedTensorPair(data=qt_b, data_t=None),
        trans_a,
        trans_b,
        dtype,
        config,
    )
    c.backward(grad_c)
    torch.cuda.synchronize()

    assert c.shape == c_ref.shape
    assert qt_a.grad is not None and qt_a.grad.shape == a.shape
    if isinstance(qt_b, QuantizedTensor):
        assert qt_b.grad is not None and qt_b.grad.shape == b.shape
        b_grad = qt_b.grad
    else:
        assert b.grad is not None
        b_grad = b.grad

    snr_threshold = 25 if format == Format.E4M3 else 20
    c_snr = compute_snr(c_ref, c)
    a_grad_snr = compute_snr(a_ref.grad, qt_a.grad)
    b_grad_snr = compute_snr(b_ref.grad, b_grad)
    print(
        f"\n[QT-{granularity.name}] M={m}, N={n}, K={k}, layout={layout}, "
        f"format={format}, dtype={dtype}, backend={backend}, auto_tune={auto_tune}: "
        f"C-SNR={c_snr:.2f} dB, AGrad-SNR={a_grad_snr:.2f} dB, BGrad-SNR={b_grad_snr:.2f} dB"
    )
    assert c_snr > snr_threshold, f"c_snr={c_snr:.2f} too low"
    assert a_grad_snr > snr_threshold, f"a_grad_snr={a_grad_snr:.2f} too low"
    assert b_grad_snr > snr_threshold, f"b_grad_snr={b_grad_snr:.2f} too low"

    GlobalBackendManager.reset()


@pytest.mark.parametrize("m, n, k", GEMM_FP8_SHAPES_SMALL)
@pytest.mark.parametrize("layout", ["NT", "NN"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [None, BackendType.CK, BackendType.HIPBLASLT])
def test_gemm_fp8_tensorwise_quantized_tensor(m, n, k, layout, format, dtype, backend):
    """TENSORWISE gemm with pre-quantized QuantizedTensor inputs."""
    _run_gemm_fp8_quantized_tensor_test(
        m=m,
        n=n,
        k=k,
        layout=layout,
        format=format,
        dtype=dtype,
        granularity=ScalingGranularity.TENSORWISE,
        backend=backend,
    )


@pytest.mark.parametrize("m, n, k", GEMM_FP8_SHAPES_SMALL)
@pytest.mark.parametrize("layout", ["NT", "NN"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [None, BackendType.CK])
def test_gemm_fp8_rowwise_quantized_tensor(m, n, k, layout, format, dtype, backend):
    _run_gemm_fp8_quantized_tensor_test(
        m=m,
        n=n,
        k=k,
        layout=layout,
        format=format,
        dtype=dtype,
        granularity=ScalingGranularity.ROWWISE,
        backend=backend,
    )


@pytest.mark.parametrize("m, n, k", GEMM_MX_SHAPES_SMALL)
@pytest.mark.parametrize("layout", ["NT"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2, Format.HYBRID])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [None, BackendType.HIPBLASLT, BackendType.TURBO])
def test_gemm_fp8_mx_blockwise_quantized_tensor(m, n, k, layout, format, dtype, backend):
    # NOTE: m, n and k must be multiples of 16 for MX_BLOCKWISE.
    assert m % 16 == 0 and n % 16 == 0 and k % 16 == 0, "m, n and k must be multiples of 16"

    # Skip unit test on gfx942.
    mxfp8_supported, reason = check_mxfp8_support()
    if not mxfp8_supported:
        pytest.skip(reason)

    if backend == BackendType.TURBO:
        if layout != "NT" or m % 16 != 0 or n % 16 != 0 or k % 128 != 0 or k < 384:
            pytest.skip("TURBO backend requires NT layout, m/n%16==0, k%128==0, k>=384")
        # Backward GEMMs use m and n as their k dimension; they must also satisfy TURBO constraints
        if m % 128 != 0 or m < 384 or n % 128 != 0 or n < 384:
            pytest.skip("TURBO backward GEMMs require m,n%128==0 and m,n>=384")

    _run_gemm_fp8_quantized_tensor_test(
        m=m,
        n=n,
        k=k,
        layout=layout,
        format=format,
        dtype=dtype,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        backend=backend,
        block_size=32,
    )


@pytest.mark.parametrize("m, n, k", GEMM_FP8_BLOCKWISE_SHAPES_SMALL)
@pytest.mark.parametrize("layout", ["NT", "NN"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [None, BackendType.CK, BackendType.TRITON])
def test_gemm_fp8_blockwise_quantized_tensor(m, n, k, layout, format, dtype, backend):
    """BLOCKWISE gemm with pre-quantized QuantizedTensor inputs."""

    _run_gemm_fp8_quantized_tensor_test(
        m=m,
        n=n,
        k=k,
        layout=layout,
        format=format,
        dtype=dtype,
        granularity=ScalingGranularity.BLOCKWISE,
        backend=backend,
        block_size=128,
    )


def _run_gemm_fp8_fused_grad_accum_test(
    m,
    n,
    k,
    layout,
    dtype,
    format,
    backend,
    main_grad_dtype=torch.float32,
    granularity=ScalingGranularity.TENSORWISE,
    block_size=None,
    scale_dtype=ScaleDtype.FP32,
):
    """``fuse_bgrad_accum_pattern`` must leave ``main_grad`` holding previous + wgrad.

    The fused path hands the weight's ``main_grad`` to the wgrad GEMM as a beta=1
    accumulate target instead of returning a gradient for autograd to add on top, so
    the check is that the buffer moved by exactly the wgrad the ordinary path produces.

    ``main_grad_dtype`` is fp32 as Megatron allocates it, or the weight's own dtype.
    """
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = "cuda:0"
    print(
        f"\nM={m}, N={n}, K={k}, layout={layout}, dtype={dtype}, format={format}, "
        f"granularity={granularity}, backend={backend}"
    )

    # A pinned backend exercises that backend's beta=1 accumulate epilogue; ``None``
    # leaves the dispatcher to resolve one, which is how training actually runs.
    GlobalBackendManager.set_gemm_backend(backend)
    GlobalBackendManager.set_auto_tune(False)

    trans_a = layout[0] == "T"
    trans_b = layout[1] == "T"
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)

    config = Float8QuantConfig(
        format=format, granularity=granularity, block_size=block_size, scale_dtype=scale_dtype
    )

    a = torch.randn(a_shape, dtype=dtype, device=device, requires_grad=True)
    b = torch.randn(b_shape, dtype=dtype, device=device, requires_grad=True)
    grad_out = torch.randn((m, n), dtype=dtype, device=device)
    a_fused = a.detach().clone().requires_grad_(True)
    b_fused = b.detach().clone().requires_grad_(True)
    torch.cuda.synchronize()

    # Baseline: ordinary autograd, b.grad holds the weight gradient.
    out = gemm_fp8(a, b, trans_a, trans_b, dtype, config)
    out.backward(grad_out)
    torch.cuda.synchronize()

    # Fused: the wgrad is accumulated into a pre-seeded main_grad buffer.
    previous = torch.randn(b_fused.shape, dtype=main_grad_dtype, device=device)
    b_fused.main_grad = previous.clone()
    b_fused.grad_added_to_main_grad = False

    out_fused = gemm_fp8(
        a_fused,
        b_fused,
        trans_a,
        trans_b,
        dtype,
        config,
        fuse_bgrad_accum_pattern="megatron",
    )
    out_fused.backward(grad_out)
    torch.cuda.synchronize()

    # The forward is untouched, and the weight is flagged so the training framework's
    # own accumulation step stands down. Following Megatron, backward still hands back
    # a dummy tensor rather than None (it keeps the DDP hooks on the main thread), so
    # what matters is the flag plus the dummy matching the weight's shape and dtype --
    # a dtype mismatch would make autograd allocate and cast a full-size copy.
    torch.testing.assert_close(out_fused, out)
    assert b_fused.grad_added_to_main_grad is True, "weight must be flagged during forward"
    assert b_fused.grad.shape == b_fused.shape, "dummy wgrad must keep the weight's shape"
    assert b_fused.grad.dtype == b_fused.dtype, "dummy wgrad must keep the weight's dtype"

    snr_threshold = 25 if format == Format.E4M3 else 20

    a_grad_snr = compute_snr(a.grad, a_fused.grad)
    print(f"AGrad-SNR: {a_grad_snr:.2f} dB")
    assert a_grad_snr > snr_threshold, "a_grad_snr too low"

    # The baseline rounds the wgrad to dtype before autograd stores it while the fused
    # path carries the fp32 accumulator all the way into main_grad, so the two differ
    # by that rounding -- compare by SNR rather than exactly.
    accumulated = b_fused.main_grad.float() - previous.float()
    b_grad_snr = compute_snr(b.grad.float(), accumulated)
    print(f"BGrad-SNR: {b_grad_snr:.2f} dB")
    assert b_grad_snr > snr_threshold, "b_grad_snr too low"

    GlobalBackendManager.reset()


@pytest.mark.parametrize("layout", ["NT", "NN", "TN"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("format", [Format.E4M3, Format.HYBRID])
@pytest.mark.parametrize("backend", [None, BackendType.TRITON, BackendType.HIPBLASLT])
def test_gemm_fp8_tensorwise_fused_grad_accum(layout, dtype, format, backend):
    _run_gemm_fp8_fused_grad_accum_test(
        m=256,
        n=512,
        k=256,
        layout=layout,
        dtype=dtype,
        format=format,
        backend=backend,
        main_grad_dtype=torch.float32,
        granularity=ScalingGranularity.TENSORWISE,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("format", [Format.E4M3, Format.HYBRID])
@pytest.mark.parametrize("backend", [None, BackendType.HIPBLASLT])
@pytest.mark.parametrize("main_grad_fp32", [True, False], ids=["main_grad_fp32", "main_grad_16bit"])
def test_gemm_fp8_mx_fused_grad_accum(dtype, format, backend, main_grad_fp32):
    """MXFP8 is NT-only, so the layout sweep collapses to a single entry. ``main_grad`` is fp32, as Megatron allocates
    it, or in the weight's dtype: hipBLASLt adds into both (``mx_wgrad_accum_supported``)."""
    if get_device_compute_capability() < (9, 5):
        pytest.skip("MXFP8 GEMM is gfx950-only")
    _run_gemm_fp8_fused_grad_accum_test(
        m=256,
        n=512,
        k=256,
        layout="NT",
        dtype=dtype,
        format=format,
        backend=backend,
        main_grad_dtype=torch.float32 if main_grad_fp32 else dtype,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=MXFP8_BLOCK_SIZE,
        scale_dtype=ScaleDtype.E8M0,
    )


# ---------------------------------------------------------------------------
# Float8QuantConfig.default_backend
# ---------------------------------------------------------------------------
def _gemm_fp8_fwd_bwd(fn, a0, b0, grad_c, trans_a, trans_b, config, out_dtype=None):
    a = a0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    c = fn(a, b, trans_a, trans_b, out_dtype or a0.dtype, config)
    c.backward(grad_c)
    return c.detach(), a.grad, b.grad


def _assert_bitwise_equal(got, expected, names=("out", "a.grad", "b.grad")):
    for name, x, y in zip(names, got, expected):
        assert torch.equal(x, y), f"{name} differs"


@pytest.fixture
def dispatch_state():
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    GlobalBackendManager.reset()
    reset_dispatch_report()


def _fp8_gemm_choices():
    """``{(backend, source): calls}`` for the dense FP8 GEMMs since the last reset."""
    return {
        (r["backend"], r["source"]): r["calls"]
        for r in dispatch_report()
        if r["dispatcher"] == "GEMMFP8KernelDispatcher"
    }


def _run_nt_fwd_bwd(m, n, k, config):
    a0 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    b0 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    grad_c = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    return _gemm_fp8_fwd_bwd(gemm_fp8, a0, b0, grad_c, False, True, config)


@pytest.mark.parametrize("backend", [BackendType.TRITON, BackendType.HIPBLASLT])
def test_gemm_fp8_config_default_backend(dispatch_state, backend):
    """The config's backend runs all three GEMMs, as the same kernels a pinned backend runs."""
    torch.manual_seed(0)
    config = Float8QuantConfig(default_backend=backend)
    got = _run_nt_fwd_bwd(512, 1024, 1024, config)

    assert _fp8_gemm_choices() == {(backend.name, "default"): 3}

    torch.manual_seed(0)
    GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP8)
    _assert_bitwise_equal(got, _run_nt_fwd_bwd(512, 1024, 1024, Float8QuantConfig()))


def test_gemm_fp8_config_default_backend_falls_back(dispatch_state, monkeypatch):
    """A shape the config's backend refuses falls back on its own, and is an error under
    PRIMUS_TURBO_STRICT_DISPATCH. TURBO has no tensorwise GEMM."""
    config = Float8QuantConfig(default_backend=BackendType.TURBO)
    _run_nt_fwd_bwd(512, 1024, 64, config)
    assert _fp8_gemm_choices() == {("HIPBLASLT", "fallback"): 3}

    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        _run_nt_fwd_bwd(512, 1024, 64, config)


def test_gemm_fp8_blockwise_ck_single_k_tile_falls_back(dispatch_state):
    """CK declines BLOCKWISE with a single K tile (k = 128): the config's CK default falls back to
    Triton for that GEMM only, and the result matches a pinned Triton run bitwise."""
    if not build_ck():
        pytest.skip("the CK backend is not built")
    m, n, k = 512, 512, 128
    kwargs = dict(granularity=ScalingGranularity.BLOCKWISE, block_size=128)
    torch.manual_seed(0)
    got = _run_nt_fwd_bwd(m, n, k, Float8QuantConfig(default_backend=BackendType.CK, **kwargs))
    # forward NT (k = 128) falls back; dgrad NN (k' = n) and wgrad TN (k' = m) stay on CK
    assert _fp8_gemm_choices() == {("TRITON", "fallback"): 1, ("CK", "default"): 2}

    torch.manual_seed(0)
    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, PrecisionType.FP8)
    expected = _run_nt_fwd_bwd(m, n, k, Float8QuantConfig(**kwargs))
    assert torch.equal(got[0], expected[0]), "out differs"


def test_gemm_fp8_user_backend_overrides_config_default(dispatch_state):
    GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, PrecisionType.FP8)
    _run_nt_fwd_bwd(512, 1024, 1024, Float8QuantConfig(default_backend=BackendType.TRITON))
    assert _fp8_gemm_choices() == {("HIPBLASLT", "user"): 3}


@pytest.mark.parametrize(
    "granularity, builtin",
    [
        (ScalingGranularity.ROWWISE, BackendType.TRITON),
        (ScalingGranularity.BLOCKWISE, BackendType.TRITON),
        (ScalingGranularity.MX_BLOCKWISE, BackendType.HIPBLASLT),
    ],
)
def test_gemm_fp8_config_default_backend_other_granularities(dispatch_state, granularity, builtin):
    """Every granularity reads the field; without it each keeps its built-in default."""
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        require_mxfp8()
        require_gfx950("the TURBO MXFP8 GEMM")
        kwargs = dict(block_size=MXFP8_BLOCK_SIZE, scale_dtype=ScaleDtype.E8M0)
        preferred = BackendType.TURBO
    else:
        kwargs = dict(block_size=128) if granularity == ScalingGranularity.BLOCKWISE else {}
        preferred = BackendType.CK
        if not build_ck():
            pytest.skip("the CK backend is not built")
    m, n, k = 1024, 1024, 1024

    _run_nt_fwd_bwd(m, n, k, Float8QuantConfig(granularity=granularity, **kwargs))
    assert _fp8_gemm_choices() == {(builtin.name, "default"): 3}

    reset_dispatch_report()
    config = Float8QuantConfig(granularity=granularity, default_backend=preferred, **kwargs)
    _run_nt_fwd_bwd(m, n, k, config)
    assert _fp8_gemm_choices() == {(preferred.name, "default"): 3}


def test_float8_quant_config_default_backend_validation_and_fx_repr():
    with pytest.raises(AssertionError, match="default_backend must be a BackendType"):
        Float8QuantConfig(default_backend="flydsl")
    for config in (Float8QuantConfig(), Float8QuantConfig(default_backend=BackendType.HIPBLASLT)):
        source, globals_ = config.__fx_repr__()
        assert eval(source, globals_) == config


# ---------------------------------------------------------------------------
# torch.compile: the tensorwise path is traced into the caller's graph.
# ---------------------------------------------------------------------------
_gemm_fp8_module = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp8")


@pytest.mark.parametrize("m, n, k", [(256, 512, 64), (1032, 1536, 1024), (16384, 3072, 4096)])
@pytest.mark.parametrize(
    "layout, nt_bwd",
    [("NT", True), ("NT", False), ("NN", False), ("TN", False)],
    ids=["NT-nt_bwd", "NT", "NN", "TN"],
)
@pytest.mark.parametrize("format", [Format.E4M3, Format.HYBRID])
@pytest.mark.parametrize("default_backend", [None, BackendType.TRITON], ids=["default", "TRITON"])
def test_gemm_fp8_tensorwise_compile(monkeypatch, m, n, k, layout, nt_bwd, format, default_backend):
    """fullgraph compile of forward and backward, bit-identical to eager.

    ``nt_bwd`` picks the backward layout independently of the arch: transposed operands saved in
    forward for NT GEMMs (gfx950's choice for an NT forward) or the operands themselves (gfx942's).
    """
    monkeypatch.setattr(_gemm_fp8_module, "_nt_gradients", lambda trans_a, trans_b: nt_bwd)
    torch._dynamo.reset()
    dtype = torch.bfloat16
    trans_a, trans_b = layout[0] == "T", layout[1] == "T"
    a0 = torch.randn((k, m) if trans_a else (m, k), dtype=dtype, device="cuda")
    b0 = torch.randn((n, k) if trans_b else (k, n), dtype=dtype, device="cuda")
    grad_c = torch.randn(m, n, dtype=dtype, device="cuda")
    config = Float8QuantConfig(format=format, default_backend=default_backend)

    eager = _gemm_fp8_fwd_bwd(gemm_fp8, a0, b0, grad_c, trans_a, trans_b, config)
    compiled = _gemm_fp8_fwd_bwd(
        torch.compile(gemm_fp8, fullgraph=True), a0, b0, grad_c, trans_a, trans_b, config
    )
    _assert_bitwise_equal(compiled, eager)

    c_ref = (a0.T if trans_a else a0).float() @ (b0.T if trans_b else b0).float()
    snr_threshold = 25 if format == Format.E4M3 else 20
    assert compute_snr(c_ref, eager[0]) > snr_threshold


# ---- MX_BLOCKWISE under torch.compile. MX needs NT.
def _skip_unless_traced_mx():
    mxfp8_supported, reason = check_mxfp8_support()
    if not mxfp8_supported:
        pytest.skip(reason)
    if is_gfx1250():
        pytest.skip("gfx1250's MX path stays outside the graph")


def _mx_config(format=Format.E4M3):
    return Float8QuantConfig(
        format=format,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        block_size=MXFP8_BLOCK_SIZE,
        scale_dtype=ScaleDtype.E8M0,
    )


@pytest.mark.parametrize("m, n, k", [(256, 512, 256), (1024, 1536, 1024), (384, 640, 768)])
@pytest.mark.parametrize("format", [Format.E4M3, Format.HYBRID])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gemm_fp8_mx_blockwise_compile(m, n, k, format, dtype):
    """MX_BLOCKWISE on plain tensors stays in the graph: fullgraph compile of forward and backward, no graph break,
    bit-identical to eager."""
    _skip_unless_traced_mx()
    torch._dynamo.reset()
    a0 = torch.randn(m, k, dtype=dtype, device="cuda")
    b0 = torch.randn(n, k, dtype=dtype, device="cuda")
    grad_c = torch.randn(m, n, dtype=dtype, device="cuda")
    config = _mx_config(format)

    explained = torch._dynamo.explain(gemm_fp8)(a0, b0, False, True, dtype, config)
    assert explained.graph_break_count == 0 and explained.graph_count == 1

    eager = _gemm_fp8_fwd_bwd(gemm_fp8, a0, b0, grad_c, False, True, config)
    compiled = _gemm_fp8_fwd_bwd(torch.compile(gemm_fp8, fullgraph=True), a0, b0, grad_c, False, True, config)
    _assert_bitwise_equal(compiled, eager)


def test_gemm_fp8_mx_blockwise_compile_out_dtype():
    """The output dtype reaches the MX GEMM the same way traced and untraced: an fp16 output from bf16 operands is
    bit-identical to eager. An fp32 output, which no MX backend writes, keeps the untraced path (its output gradient
    would be fp32) and is refused the same way compiled and eager."""
    _skip_unless_traced_mx()
    torch._dynamo.reset()
    m, n, k = 384, 640, 768
    a0 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    b0 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    config = _mx_config()
    compiled = torch.compile(gemm_fp8, fullgraph=True)

    grad_c = torch.randn(m, n, dtype=torch.float16, device="cuda")
    eager = _gemm_fp8_fwd_bwd(gemm_fp8, a0, b0, grad_c, False, True, config, torch.float16)
    assert eager[0].dtype == torch.float16 and eager[1].dtype == torch.bfloat16
    _assert_bitwise_equal(
        _gemm_fp8_fwd_bwd(compiled, a0, b0, grad_c, False, True, config, torch.float16), eager
    )

    for fn in (gemm_fp8, torch.compile(gemm_fp8)):  # not fullgraph: fp32 output is a graph break, by design
        with pytest.raises(ValueError, match="No compatible backend"):
            fn(a0, b0, False, True, torch.float32, config)


def test_gemm_fp8_mx_blockwise_compile_large_operand():
    """An activation of more than 2^30 elements through the traced path (the dual-cast quantize op): forward and both
    gradients bit-identical to eager, whose quantize is checked against row slices in test_mxfp8_quant_dual_large.py."""
    _skip_unless_traced_mx()
    if torch.cuda.mem_get_info()[0] < (24 << 30):
        pytest.skip("needs about 24 GiB of free device memory")
    torch._dynamo.reset()
    m, n, k = 65536, 512, 17408  # a: 1.06 x 2^30 elements
    torch.manual_seed(0)
    a0 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    b0 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    grad_c = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")
    config = _mx_config()
    eager = _gemm_fp8_fwd_bwd(gemm_fp8, a0, b0, grad_c, False, True, config)
    compiled = _gemm_fp8_fwd_bwd(torch.compile(gemm_fp8, fullgraph=True), a0, b0, grad_c, False, True, config)
    _assert_bitwise_equal(compiled, eager)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gemm_fp8_mx_blockwise_compile_dynamic_m(dtype):
    """With M dynamic, each token count is bit-identical to eager, including M not a multiple of the MX alignments of
    the quantizers; at most one graph per M-alignment branch."""
    from torch._dynamo.utils import counters

    _skip_unless_traced_mx()
    torch._dynamo.reset()
    counters.clear()
    n, k = 512, 256
    config = _mx_config()
    b0 = torch.randn(n, k, dtype=dtype, device="cuda")
    compiled = torch.compile(gemm_fp8, fullgraph=True, dynamic=True)
    # never equal to N or K (so duck sizing adds no M == K guard); 208 and 1008 are not multiples of the alignments
    for m in (384, 640, 1152, 208, 1008):
        a0 = torch.randn(m, k, dtype=dtype, device="cuda")
        grad_c = torch.randn(m, n, dtype=dtype, device="cuda")
        eager = _gemm_fp8_fwd_bwd(gemm_fp8, a0, b0, grad_c, False, True, config, dtype)
        _assert_bitwise_equal(_gemm_fp8_fwd_bwd(compiled, a0, b0, grad_c, False, True, config, dtype), eager)
    assert counters["stats"]["unique_graphs"] <= 2, counters["stats"]["unique_graphs"]


@pytest.mark.parametrize("m, n", [(200, 512), (384, 520)])
def test_gemm_fp8_mx_blockwise_refuses_part_of_a_block(m, n):
    """gfx950's MXFP8 GEMMs take M and N in blocks of 16. Anything else raises in the forward, with the shape."""
    _skip_unless_traced_mx()
    a = torch.randn(m, 256, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(n, 256, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match=rf"No compatible backend.*\[{m}, 256\]"):
        gemm_fp8(a, b, trans_b=True, config=_mx_config())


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


@pytest.mark.parametrize("granularity", ["mx", "tensorwise"])
def test_gemm_fp8_kept_ops_skip_the_forward_gemm_in_the_recompute(granularity):
    """With GEMM_FP8_KEPT_OPS in a selective-checkpoint policy, the backward's recompute runs no forward GEMM (one
    GEMM call fewer than recomputing everything); the output and both gradients are bit-identical either way."""
    if granularity == "mx":
        _skip_unless_traced_mx()
        config = _mx_config()
    else:
        config = Float8QuantConfig()
    assert GEMM_FP8_KEPT_OPS == ("primus_turbo::gemm_fp8_impl",)
    m, n, k = 384, 640, 768
    a0 = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    b0 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    grad_c = torch.randn(m, n, dtype=torch.bfloat16, device="cuda")

    def fn(a, b):
        return gemm_fp8(a, b, False, True, torch.bfloat16, config)

    kept, got = _gemm_calls_under_selective_checkpointing(fn, a0, b0, grad_c, GEMM_FP8_KEPT_OPS, keep=True)
    recomputed, expected = _gemm_calls_under_selective_checkpointing(
        fn, a0, b0, grad_c, GEMM_FP8_KEPT_OPS, keep=False
    )
    assert kept >= 1 and kept == recomputed - 1
    _assert_bitwise_equal(got, expected)


def _mx_linear_fwd_bwd(module, x0, grad):
    for p in module.parameters():
        p.grad = None
    x = x0.clone().requires_grad_(True)
    out = module(x)
    out.backward(grad)
    return out.detach().clone(), x.grad.clone(), module.weight.grad.clone()


def test_float8_linear_mx_compiles_as_one_graph():
    """An MX Float8Linear compiles without a graph break, forward and backward bit-identical to eager."""
    from primus_turbo.pytorch.modules import Float8Linear

    _skip_unless_traced_mx()
    torch._dynamo.reset()
    torch.manual_seed(0)
    module = Float8Linear(512, 256, bias=False, config=_mx_config()).to("cuda", torch.bfloat16)
    x0 = torch.randn(384, 512, dtype=torch.bfloat16, device="cuda")
    grad = torch.randn(384, 256, dtype=torch.bfloat16, device="cuda")

    explained = torch._dynamo.explain(module)(x0)
    assert explained.graph_break_count == 0 and explained.graph_count == 1
    eager = _mx_linear_fwd_bwd(module, x0, grad)
    compiled = _mx_linear_fwd_bwd(torch.compile(module, fullgraph=True), x0, grad)
    _assert_bitwise_equal(compiled, eager, names=("out", "x.grad", "weight.grad"))


def test_float8_linear_mx_captures_and_replays_under_cuda_graphs():
    """mode="reduce-overhead": the MX path is captured in CUDA graphs (no cudagraph skip) and every replay, on fresh
    inputs, is bit-identical to eager, forward and backward. The host-side backend choice runs at
    capture only; this checks that the replayed kernels are the eager ones."""
    from torch._dynamo.utils import counters

    from primus_turbo.pytorch.modules import Float8Linear

    _skip_unless_traced_mx()
    torch._dynamo.reset()
    counters.clear()
    torch.manual_seed(0)
    module = Float8Linear(512, 256, bias=False, config=_mx_config()).to("cuda", torch.bfloat16)
    compiled = torch.compile(module, mode="reduce-overhead", fullgraph=True)
    for step in range(4):  # warm-up, record, then replays
        torch.manual_seed(100 + step)
        x0 = torch.randn(384, 512, dtype=torch.bfloat16, device="cuda")
        grad = torch.randn(384, 256, dtype=torch.bfloat16, device="cuda")
        eager = _mx_linear_fwd_bwd(module, x0, grad)
        _assert_bitwise_equal(
            _mx_linear_fwd_bwd(compiled, x0, grad), eager, names=("out", "x.grad", "weight.grad")
        )
    assert counters["inductor"]["cudagraph_skips"] == 0


@pytest.mark.parametrize("mode", [None, "reduce-overhead"])
def test_gemm_fp8_mx_strict_dispatch_under_compile(monkeypatch, mode):
    """A compiled MX call still picks its GEMM backend through the dispatcher, at run time: with a default backend
    that refuses MX, PRIMUS_TURBO_STRICT_DISPATCH=1 raises instead of falling back, under CUDA graphs too (the
    refusal comes before anything is recorded). Without it the call falls back, and the dispatch report shows it."""
    _skip_unless_traced_mx()
    m, n, k = 256, 512, 512
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    config = dataclasses.replace(_mx_config(), default_backend=BackendType.CK)  # CK has no MX GEMM

    torch._dynamo.reset()
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
        torch.compile(gemm_fp8, fullgraph=True, mode=mode)(a, b, False, True, torch.bfloat16, config)

    torch._dynamo.reset()
    monkeypatch.delenv("PRIMUS_TURBO_STRICT_DISPATCH")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    reset_dispatch_report()
    torch.compile(gemm_fp8, fullgraph=True, mode=mode)(a, b, False, True, torch.bfloat16, config)
    picks = [r for r in dispatch_report() if r["dispatcher"] == "GEMMFP8KernelDispatcher"]
    assert picks and all(r["source"] == "fallback" and r["backend"] != "CK" for r in picks)


@pytest.mark.parametrize("layout", ["NT", "NN"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.HYBRID])
def test_gemm_fp8_tensorwise_plain_matches_prequantized(layout, format):
    """Plain operands and the same operands passed pre-quantized give bit-identical outputs."""
    trans_b = layout[1] == "T"
    m, n, k = 1032, 1536, 1024
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    b = torch.randn((n, k) if trans_b else (k, n), dtype=torch.bfloat16, device="cuda")
    config = Float8QuantConfig(format=format)
    fwd_dtype = _get_fp8_dtype(format, True)

    out = gemm_fp8(a, b, False, trans_b, torch.bfloat16, config)
    a_q = QuantizedTensor.quantize(a, fwd_dtype, ScalingGranularity.TENSORWISE)
    b_q = QuantizedTensor.quantize(b, fwd_dtype, ScalingGranularity.TENSORWISE)
    assert torch.equal(out, gemm_fp8(a_q, b_q, False, trans_b, torch.bfloat16, config))


# ---------------------------------------------------------------------------
# Determinism (--deterministic-only): bit-exact across repeats on determinism_helper's harness.
# ---------------------------------------------------------------------------
def _check_gemm_fp8_det(nodeid, seed, m, n, k, layout, fmt, dtype, config, normalize=False):
    trans_a, trans_b = layout[0] == "T", layout[1] == "T"
    gen = make_generator(seed)
    a0 = randn((k, m) if trans_a else (m, k), dtype, gen, normalize=normalize)
    b0 = randn((n, k) if trans_b else (k, n), dtype, gen, normalize=normalize)
    g = randn((m, n), dtype, gen)

    def run_once(mid):
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        c = gemm_fp8(a, b, trans_a, trans_b, dtype, config)
        mid()
        c.backward(g)
        return {"out": c, "dgrad": a.grad, "wgrad": b.grad}

    check_determinism(
        nodeid,
        run_once,
        dense_ref(a0, b0, g, trans_a, trans_b),
        snr_floor=25 if fmt == Format.E4M3 else 20,
    )


# One dispatch round, and 1.5 rounds on 256 CUs (its k_split=2 tail candidate is only picked
# under PRIMUS_TURBO_AUTO_TUNE=1).
DET_MX_SHAPES = [(1024, 2048, 1536), (4096, 6144, 4096)]


@pytest.mark.parametrize("m, n, k", DET_MX_SHAPES)
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID], ids=["E4M3", "HYBRID"])
@pytest.mark.parametrize("dtype", DET_DTYPES)
@pytest.mark.parametrize(
    "backend",
    [None, BackendType.HIPBLASLT, BackendType.TURBO],
    ids=["default", "HIPBLASLT", "TURBO"],
)
@pytest.mark.deterministic
def test_det_gemm_fp8_mx(request, det_seed, m, n, k, fmt, dtype, backend):
    if backend == BackendType.TURBO:
        pytest.skip("TURBO backend is not deterministic")
    require_mxfp8()
    GlobalBackendManager.set_gemm_backend(backend)
    _check_gemm_fp8_det(
        request.node.nodeid, det_seed, m, n, k, "NT", fmt, dtype, mx8_config(fmt), normalize=True
    )


@pytest.mark.parametrize("granularity", [ScalingGranularity.TENSORWISE, ScalingGranularity.ROWWISE])
def test_ck_refuses_the_shapes_it_computes_wrong(dispatch_state, granularity):
    """CK writes wrong values for an N that is no multiple of 8 and, for TN, an M that is none of 4: a pinned CK raises,
    and auto-tune does not choose it."""
    if not build_ck() or is_gfx1250():
        pytest.skip("CK runs neither here nor in this build")
    from primus_turbo.kernels.gemm.dispatch_fp8 import GEMMFP8CKBackend

    def takes(m, n, k, trans_a):
        # the FP8 format of the GPU: fnuz on gfx942, OCP from gfx950 on
        a = torch.empty((k, m) if trans_a else (m, k), dtype=float8_e4m3, device="cuda")
        b = torch.empty((k, n), dtype=float8_e4m3, device="cuda")
        return GEMMFP8CKBackend.can_handle(
            a, None, trans_a, b, None, False, torch.bfloat16, False, granularity
        )

    assert takes(510, 512, 512, False) and takes(508, 512, 512, True)
    assert not takes(512, 508, 512, False) and not takes(512, 508, 512, True)
    assert not takes(510, 512, 512, True)

    config = Float8QuantConfig(granularity=granularity)
    a = torch.randn(512, 512, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(508, 512, dtype=torch.bfloat16, device="cuda")
    GlobalBackendManager.set_auto_tune(True)
    out = gemm_fp8(a, b, trans_b=True, config=config)
    assert compute_snr(a.double() @ b.double().T, out.double()) > 28
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(BackendType.CK, PrecisionType.FP8)
    with pytest.raises(ValueError):
        gemm_fp8(a, b, trans_b=True, config=config)


def test_ck_refuses_tt_and_a_blockwise_n_off_its_blocks():
    """Measured on gfx942 and gfx950: CK has no TT (it raises), and its blockwise TN is wrong, 8 to 18 dB, for an n that
    is no multiple of 128."""
    if not build_ck() or is_gfx1250():
        pytest.skip("CK runs neither here nor in this build")
    from primus_turbo.kernels.gemm.dispatch_fp8 import GEMMFP8CKBackend

    def takes(m, n, k, trans_a, trans_b, granularity):
        a = torch.empty((k, m) if trans_a else (m, k), dtype=float8_e4m3, device="cuda")
        b = torch.empty((n, k) if trans_b else (k, n), dtype=float8_e4m3, device="cuda")
        return GEMMFP8CKBackend.can_handle(
            a, None, trans_a, b, None, trans_b, torch.bfloat16, False, granularity
        )

    for granularity in (
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
        ScalingGranularity.BLOCKWISE,
    ):
        assert takes(512, 512, 512, True, False, granularity)
        assert not takes(512, 512, 512, True, True, granularity)
    assert takes(1000, 768, 1152, True, False, ScalingGranularity.BLOCKWISE)
    assert not takes(1024, 784, 1152, True, False, ScalingGranularity.BLOCKWISE)


_DET_SHAPES = [(255, 1024, 576), (1032, 4096, 1024), (2056, 2048, 2048)]


@pytest.mark.parametrize("m, n, k", _DET_SHAPES)
@pytest.mark.parametrize("layout", ["NN", "NT"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [BackendType.CK, BackendType.HIPBLASLT, BackendType.TRITON])
@pytest.mark.deterministic
def test_det_gemm_fp8_tensorwise(request, det_seed, m, n, k, layout, format, dtype, backend):
    if backend == BackendType.CK and m % 32 != 0 and _nt_gradients(False, layout[1] == "T"):
        pytest.skip("CK backend requires m to be a multiple of 32 for the NT-layout wgrad")
    GlobalBackendManager.set_gemm_backend(backend)
    config = Float8QuantConfig(granularity=ScalingGranularity.TENSORWISE, format=format)
    _check_gemm_fp8_det(request.node.nodeid, det_seed, m, n, k, layout, format, dtype, config)


@pytest.mark.parametrize("m, n, k", _DET_SHAPES)
@pytest.mark.parametrize("layout", ["NN", "NT"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [BackendType.CK, BackendType.TRITON])
@pytest.mark.deterministic
def test_det_gemm_fp8_rowwise(request, det_seed, m, n, k, layout, format, dtype, backend):
    GlobalBackendManager.set_gemm_backend(backend)
    config = Float8QuantConfig(granularity=ScalingGranularity.ROWWISE, format=format)
    _check_gemm_fp8_det(request.node.nodeid, det_seed, m, n, k, layout, format, dtype, config)


_BLOCKWISE_128 = dict(granularity=ScalingGranularity.BLOCKWISE, block_size=128, scale_dtype=ScaleDtype.FP32)


@pytest.mark.parametrize("m, n, k", [(255, 4096, 1024), (512, 256, 4096), (1024, 1024, 256)])
@pytest.mark.parametrize("layout", ["NT", "NN"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [BackendType.CK])
@pytest.mark.deterministic
def test_det_gemm_fp8_blockwise(request, det_seed, m, n, k, layout, format, dtype, backend):
    GlobalBackendManager.set_gemm_backend(backend)
    config = Float8QuantConfig(format=format, **_BLOCKWISE_128)
    _check_gemm_fp8_det(request.node.nodeid, det_seed, m, n, k, layout, format, dtype, config)


@pytest.mark.parametrize("m", [257])
@pytest.mark.parametrize("n", [4096])
@pytest.mark.parametrize("k", [1024, 4096])
@pytest.mark.parametrize("layout", ["NT", "NN"])
@pytest.mark.parametrize("format", [Format.E4M3, Format.E5M2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", [BackendType.TRITON])
@pytest.mark.deterministic
def test_det_gemm_fp8_blockwise_triton(request, det_seed, m, n, k, layout, format, dtype, backend):
    GlobalBackendManager.set_gemm_backend(backend)
    config = Float8QuantConfig(format=format, **_BLOCKWISE_128)
    _check_gemm_fp8_det(request.node.nodeid, det_seed, m, n, k, layout, format, dtype, config)


_TW = Float8QuantConfig(format=Format.E4M3, granularity=ScalingGranularity.TENSORWISE)


@pytest.mark.parametrize("microbatches", [1, 2], ids=["mb1", "mb2"])
@pytest.mark.parametrize(
    "granularity, backend, main_grad_dtype",
    [
        pytest.param("tw", BackendType.HIPBLASLT, torch.float32, id="gemm_fp8-tw-HIPBLASLT"),
        pytest.param("tw", BackendType.TRITON, torch.float32, id="gemm_fp8-tw-TRITON"),
        pytest.param("mx", None, torch.float32, id="gemm_fp8-mx-default"),
        pytest.param("mx", None, torch.bfloat16, id="gemm_fp8-mx-default-bf16"),
    ],
)
@pytest.mark.deterministic
def test_det_fused_grad_accum(request, det_seed, granularity, backend, main_grad_dtype, microbatches):
    if granularity == "mx":
        require_mxfp8()
    GlobalBackendManager.set_gemm_backend(backend)
    config = mx8_config() if granularity == "mx" else _TW
    check_fused_grad_accum(
        request.node.nodeid,
        det_seed,
        lambda a, b, _: gemm_fp8(
            a, b, False, True, torch.bfloat16, config, fuse_bgrad_accum_pattern="megatron"
        ),
        ACCUM_DENSE_SHAPE,
        main_grad_dtype,
        25,
        microbatches,
    )
