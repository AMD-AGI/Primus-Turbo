###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 GEMM tests.

Kernel tests need gfx950 and skip elsewhere (CI's GPU lane is gfx942). Argument validation,
blob validation and the fakes are hardware-independent and run everywhere.
"""

import pytest
import torch

import primus_turbo.common.envs as envs
from primus_turbo.common.mxfp6 import (
    check_mxfp6_support,
    mxfp6_data_region,
    mxfp6_pack_layout,
    mxfp6_pack_sizes,
    tag_mxfp6_pack,
)
from primus_turbo.kernels.gemm import dispatch_fp6 as impl_module
from primus_turbo.kernels.gemm.dispatch_fp6 import _validate_blobs
from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingStrategy,
)
from primus_turbo.pytorch.ops.gemm_fp6 import _gemm_fp6_out, gemm_fp6, gemm_fp6_impl, gemm_fp6_out_impl
from primus_turbo.pytorch.ops.quantization_fp6 import (
    quantize_mxfp6_col,
    quantize_mxfp6_dual,
    quantize_mxfp6_row,
)
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    ACCUM_DENSE_SHAPE,
    _det_seed,
    check_determinism,
    check_fused_grad_accum,
    dense_ref,
    make_generator,
    randn,
)
from tests.pytorch.ref.quantization_ref import dequantize_mxfp6_ref
from tests.pytorch.test_utils import compute_snr


@pytest.fixture(autouse=True)
def _seed_each_test():
    """Seed before every test, not once at import: the operands come from the global generator, so a test's
    inputs (and whether a tolerance holds) would otherwise depend on which tests ran before it."""
    torch.manual_seed(42)


# MXFP6 keeps three mantissa bits, so its GEMM error sits near 30 dB SNR against a bf16
# reference on Gaussian data; 24 dB leaves room for shape-to-shape variation while still
# catching a regression to FP4-class error (~15 dB).
SNR_THRESHOLD_DB = 24

MX = ScalingGranularity.MX_BLOCKWISE.value

# (M, N, K): small shapes, plus one LLM layer (4096 tokens through a Llama-3-8B MLP: the
# up projection, and the down projection whose K is the FFN width).
SMALL_SHAPES = [(256, 256, 256), (256, 512, 1024), (512, 256, 512)]
LLM_SHAPES = [(4096, 14336, 4096), (4096, 4096, 14336)]


def _skip_if_unsupported():
    supported, reason = check_mxfp6_support()
    if not supported:
        pytest.skip(reason)


def _operands(m, n, k, trans_a, trans_b, dtype=torch.bfloat16):
    a = torch.randn((k, m) if trans_a else (m, k), dtype=dtype, device="cuda", requires_grad=True)
    b = torch.randn((n, k) if trans_b else (k, n), dtype=dtype, device="cuda", requires_grad=True)
    return a, b


def _reference(a, b, trans_a, trans_b):
    a_ref = a.detach().clone().requires_grad_()
    b_ref = b.detach().clone().requires_grad_()
    out = (a_ref.T if trans_a else a_ref) @ (b_ref.T if trans_b else b_ref)
    return a_ref, b_ref, out


# ---------------------------------------------------------------------------
# gfx950
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m,n,k", SMALL_SHAPES + LLM_SHAPES)
@pytest.mark.parametrize("trans_a,trans_b", [(False, True), (False, False), (True, True), (True, False)])
def test_gemm_fp6(m, n, k, trans_a, trans_b):
    """Forward and both gradients, every operand layout, against a bf16 reference."""
    _skip_if_unsupported()
    if (m, n, k) in LLM_SHAPES and (trans_a, trans_b) != (False, True):
        pytest.skip("the LLM shapes run in the Linear layout only")
    a, b = _operands(m, n, k, trans_a, trans_b)
    a_ref, b_ref, out_ref = _reference(a, b, trans_a, trans_b)
    grad = torch.randn_like(out_ref)
    out_ref.backward(grad)

    out = gemm_fp6(a, b, trans_a=trans_a, trans_b=trans_b, config=Float6QuantConfig())
    out.backward(grad)

    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    for name, ref, got in (
        ("out", out_ref, out),
        ("grad_a", a_ref.grad, a.grad),
        ("grad_b", b_ref.grad, b.grad),
    ):
        assert got.shape == ref.shape, name
        snr = compute_snr(ref, got)
        assert snr > SNR_THRESHOLD_DB, f"{name} SNR {snr:.2f} dB"


@pytest.mark.parametrize("m,n,k", SMALL_SHAPES)
def test_gemm_fp6_impl_matches_dequantized_product(m, n, k):
    """The GEMM on packed blobs equals the product of the decoded operands.

    Decoding uses the independent reference decoder, so this checks the A6W6 GEMM reads
    exactly what the packer wrote; the only difference left is fp32 accumulation order and
    the final bf16 rounding.
    """
    _skip_if_unsupported()
    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
    a_p, a_s = quantize_mxfp6_row(a)
    b_p, b_s = quantize_mxfp6_row(b)
    out = gemm_fp6_impl(a_p, a_s, b_p, b_s, m, n, k, torch.bfloat16, MX)
    expected = dequantize_mxfp6_ref(a_p, a_s, m, k) @ dequantize_mxfp6_ref(b_p, b_s, n, k).T
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2 * expected.abs().max().item())


def test_gemm_fp6_fp16_inputs():
    _skip_if_unsupported()
    a, b = _operands(256, 512, 512, False, True, dtype=torch.float16)
    a_ref, b_ref, out_ref = _reference(a, b, False, True)
    out = gemm_fp6(a, b, trans_b=True)
    assert compute_snr(out_ref, out) > SNR_THRESHOLD_DB
    out.sum().backward()
    assert a.grad.dtype == torch.float16 and b.grad.dtype == torch.float16


@pytest.mark.parametrize("m,n,k", [(256, 512, 256), (512, 256, 512)])
def test_gemm_fp6_torch_compile_backward(m, n, k):
    """Forward and backward trace and run under torch.compile (the fakes are what inductor
    allocates from)."""
    _skip_if_unsupported()
    a, b = _operands(m, n, k, False, True)
    a_ref, b_ref, out_ref = _reference(a, b, False, True)
    out_ref.sum().backward()
    compiled = torch.compile(gemm_fp6, backend="inductor", fullgraph=True)
    out = compiled(a, b, trans_b=True)
    out.sum().backward()
    for name, ref, got in (
        ("out", out_ref, out),
        ("grad_a", a_ref.grad, a.grad),
        ("grad_b", b_ref.grad, b.grad),
    ):
        assert compute_snr(ref, got) > SNR_THRESHOLD_DB, name


def test_gemm_fp6_impl_fake_matches_real():
    _skip_if_unsupported()
    from torch._subclasses.fake_tensor import FakeTensorMode

    m, n, k = 256, 512, 1024
    a_p, a_s = quantize_mxfp6_row(torch.randn((m, k), dtype=torch.bfloat16, device="cuda"))
    b_p, b_s = quantize_mxfp6_row(torch.randn((n, k), dtype=torch.bfloat16, device="cuda"))
    real = gemm_fp6_impl(a_p, a_s, b_p, b_s, m, n, k, torch.bfloat16, MX)
    with FakeTensorMode() as mode:
        fake = gemm_fp6_impl(
            *(mode.from_tensor(t) for t in (a_p, a_s, b_p, b_s)), m, n, k, torch.bfloat16, MX
        )
    assert fake.shape == real.shape and fake.dtype == real.dtype and fake.device == real.device


def test_mxfp6_guard_tiles_are_never_read():
    """The packers leave guard tiles uninitialised; the GEMM must not read them."""
    _skip_if_unsupported()
    m = n = 512
    k = 1024
    a_p, a_s = quantize_mxfp6_row(torch.randn((m, k), dtype=torch.bfloat16, device="cuda"))
    b_p, b_s = quantize_mxfp6_row(torch.randn((n, k), dtype=torch.bfloat16, device="cuda"))
    baseline = gemm_fp6_impl(a_p, a_s, b_p, b_s, m, n, k, torch.bfloat16, MX).clone()
    for blob, rows, is_scale in ((a_p, m, False), (b_p, n, False), (a_s, m, True), (b_s, n, True)):
        data = mxfp6_data_region(blob, rows, k, is_scale=is_scale)
        full = blob.view(data.shape[0], -1, data.shape[2])
        full[:, data.shape[1] :, :] = 0xFF
    assert torch.equal(gemm_fp6_impl(a_p, a_s, b_p, b_s, m, n, k, torch.bfloat16, MX), baseline)


def test_packers_tag_their_blobs_and_the_tag_reaches_the_gemm_custom_op():
    """Every packer records the pack layout on the blobs it returns; the record survives the ``gemm_fp6_impl``
    custom op boundary in eager mode, so a blob packed for another layout raises there instead of being
    misread."""
    _skip_if_unsupported()
    x = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda")
    row, row_s, col, col_s = quantize_mxfp6_dual(x)
    packs = (*quantize_mxfp6_row(x), *quantize_mxfp6_col(x), row, row_s, col, col_s)
    assert all(mxfp6_pack_layout(t) == "aiter" for t in packs)
    gemm_fp6_impl(row, row_s, row, row_s, 256, 256, 256, torch.bfloat16, MX)  # an aiter-tagged pair runs
    tag_mxfp6_pack("fp4", row)
    with pytest.raises(ValueError, match="packed as 'fp4'"):
        gemm_fp6_impl(row, row_s, row, row_s, 256, 256, 256, torch.bfloat16, MX)


def test_gemm_fp6_impl_rejects_a_wrong_k():
    _skip_if_unsupported()
    m = n = 256
    k = 512
    a_p, a_s = quantize_mxfp6_row(torch.randn((m, k), dtype=torch.bfloat16, device="cuda"))
    b_p, b_s = quantize_mxfp6_row(torch.randn((n, k), dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="does not match"):
        gemm_fp6_impl(a_p, a_s, b_p, b_s, m, n, 256, torch.bfloat16, MX)


# ---------------------------------------------------------------------------
# Hardware-independent
# ---------------------------------------------------------------------------


def test_float6_quant_config_validates():
    config = Float6QuantConfig()
    assert config.format == Format.E2M3 and config.block_size == 32 and config.mxfp6_scaling()
    assert hash(config) == hash(Float6QuantConfig())
    for bad in (
        dict(format=Format.E2M1_X2),
        dict(granularity=ScalingGranularity.TENSORWISE),
        dict(scale_dtype=ScaleDtype.FP32),
        dict(block_size=16),
    ):
        with pytest.raises(ValueError):
            Float6QuantConfig(**bad)
    assert ScalingStrategy.DYNAMIC == config.strategy


@pytest.mark.parametrize(
    "a_shape,b_shape,kwargs,error,match",
    [
        ((256,), (256, 256), {}, ValueError, "2D"),
        ((256, 256), (256, 256), dict(out_dtype=torch.float16), ValueError, "bf16 output"),
        ((256, 512), (256, 256), dict(trans_b=True), ValueError, "K mismatch"),
        ((256, 384), (256, 384), dict(trans_b=True), ValueError, "K=384"),
        ((128, 256), (256, 256), dict(trans_b=True), ValueError, "M=128"),
        ((256, 256), (256, 256), dict(fuse_bgrad_accum_pattern="deepspeed"), ValueError, "megatron"),
        ((256, 256), (256, 256), dict(config=object()), TypeError, "Float6QuantConfig"),
    ],
)
def test_gemm_fp6_rejects_unsupported_arguments(a_shape, b_shape, kwargs, error, match):
    a = torch.empty(a_shape, dtype=torch.bfloat16)
    b = torch.empty(b_shape, dtype=torch.bfloat16)
    with pytest.raises(error, match=match):
        gemm_fp6(a, b, **kwargs)


def test_gemm_fp6_rejects_operands_on_different_devices():
    """Checked before anything runs: CPU and meta operands are enough."""
    a = torch.randn((256, 256), dtype=torch.bfloat16)
    b = torch.randn((256, 256), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="one device"):
        gemm_fp6(a, b, trans_b=True)


def test_gemm_fp6_rejects_mixed_dtypes():
    with pytest.raises(TypeError, match="bf16 or both fp16"):
        gemm_fp6(torch.empty((256, 256), dtype=torch.bfloat16), torch.empty((256, 256), dtype=torch.float16))
    with pytest.raises(TypeError, match="bf16 or both fp16"):
        gemm_fp6(torch.empty((256, 256)), torch.empty((256, 256)))


def test_validate_blobs_rejects_malformed_operands():
    m = n = 256
    k = 512
    p_bytes, s_bytes = mxfp6_pack_sizes(m, k)
    good = dict(
        a=torch.empty(p_bytes, dtype=torch.uint8),
        a_scale=torch.empty(s_bytes, dtype=torch.uint8),
        b=torch.empty(p_bytes, dtype=torch.uint8),
        b_scale=torch.empty(s_bytes, dtype=torch.uint8),
    )
    _validate_blobs(**good, m=m, n=n, k=k)
    with pytest.raises(TypeError, match="uint8"):
        _validate_blobs(**{**good, "a": good["a"].view(torch.int8)}, m=m, n=n, k=k)
    with pytest.raises(ValueError, match="1-D"):
        _validate_blobs(**{**good, "b": good["b"].view(2, -1)}, m=m, n=n, k=k)
    with pytest.raises(ValueError, match="contiguous"):
        _validate_blobs(
            **{**good, "b_scale": torch.empty(2 * s_bytes, dtype=torch.uint8)[::2]}, m=m, n=n, k=k
        )
    with pytest.raises(ValueError, match="positive"):
        _validate_blobs(**good, m=0, n=n, k=k)
    with pytest.raises(ValueError, match="does not match"):
        _validate_blobs(**good, m=m, n=n, k=1024)
    with pytest.raises(ValueError, match="operand b does not match"):
        _validate_blobs(**good, m=m, n=512, k=k)


def test_operand_blobs_a_launch_reads_stay_below_2gib():
    """Every blob one A6W6 launch reads (B whole, A per row chunk) must be below 2 GiB: refused by the AITER
    backend, raised by the blob checks. Meta blobs: sizes only."""

    def blobs(m, n, k):
        sizes = (*mxfp6_pack_sizes(m, k), *mxfp6_pack_sizes(n, k))
        return [torch.empty(x, dtype=torch.uint8, device="meta") for x in sizes]

    kwargs = dict(out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE)
    aiter = impl_module.GEMMFP6AITERBackend
    # an output past 2 GiB is chunked; its A rows per chunk and B are small
    assert impl_module._launch_blobs_in_range(98304, 12288, 3072)
    for m, n, k in ((256, 65536, 65536), (65536, 256, 65536)):  # B, then one row chunk of A, past 2 GiB
        assert not impl_module._launch_blobs_in_range(m, n, k)
        with pytest.raises(ValueError, match="reaches 2 GiB"):
            _validate_blobs(*blobs(m, n, k), m, n, k)
        assert not aiter.can_handle(*blobs(m, n, k), m, n, k, **kwargs)
    # off-GPU operands and empty dimensions are refused, not an error
    m, n, k = 256, 512, 1024
    cpu = [torch.empty(x, dtype=torch.uint8) for x in (*mxfp6_pack_sizes(m, k), *mxfp6_pack_sizes(n, k))]
    assert not aiter.can_handle(*cpu, m, n, k, **kwargs)
    assert not aiter.can_handle(*cpu, m, 0, k, **kwargs)


def test_gemm_fp6_impl_fake_on_meta():
    m, n, k = 256, 512, 1024
    a_p, a_s = (torch.empty(size, dtype=torch.uint8, device="meta") for size in mxfp6_pack_sizes(m, k))
    b_p, b_s = (torch.empty(size, dtype=torch.uint8, device="meta") for size in mxfp6_pack_sizes(n, k))
    out = gemm_fp6_impl(a_p, a_s, b_p, b_s, m, n, k, torch.bfloat16, MX)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16 and out.device.type == "meta"


def test_gemm_fp6_backend_selection(monkeypatch):
    """AITER by default and when selected; a backend without an MXFP6 GEMM rejected."""
    from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType

    calls = _stub_backends(monkeypatch)
    m, n, k = 256, 512, 512
    blobs = _cpu_blobs(m, n, k)
    try:
        impl_module.gemm_fp6(*blobs, m, n, k, torch.bfloat16, ScalingGranularity.MX_BLOCKWISE)
        GlobalBackendManager.set_gemm_backend(BackendType.AITER, PrecisionType.FP6)
        impl_module.gemm_fp6(*blobs, m, n, k, torch.bfloat16, ScalingGranularity.MX_BLOCKWISE)
        assert [c[0] for c in calls] == ["aiter", "aiter"]
        for backend in (BackendType.FLYDSL, BackendType.HIPBLASLT):
            GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP6)
            with pytest.raises(ValueError, match="not registered"):
                impl_module.gemm_fp6(*blobs, m, n, k, torch.bfloat16, ScalingGranularity.MX_BLOCKWISE)
    finally:
        GlobalBackendManager.reset()


# ---------------------------------------------------------------------------
# Caller-owned output and bias (gemm_fp6_out_impl, gemm_fp6_impl(bias=...))
# ---------------------------------------------------------------------------


def _packed_pair(m, n, k):
    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
    return (*quantize_mxfp6_row(a), *quantize_mxfp6_row(b))


@pytest.mark.parametrize("m,n,k", SMALL_SHAPES + [(4096, 4096, 14336)])
def test_gemm_fp6_out_matches_allocating_gemm(m, n, k):
    """The out-variant writes exactly what the allocating GEMM returns, into any buffer."""
    _skip_if_unsupported()
    blobs = _packed_pair(m, n, k)
    expected = gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    gemm_fp6_out_impl(*blobs, out, m, n, k, MX)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("m,n,k", SMALL_SHAPES)
def test_gemm_fp6_bias(m, n, k):
    """With a bias the result is the bias-free GEMM plus the bias, to within the two bf16 roundings
    a separate add makes: of the bias-free result before the add (up to half an ulp of it, which
    can exceed the sum when the bias cancels it) and of the sum. rtol covers the first case, atol
    the cancellation case; the out-variant agrees with the allocating one."""
    _skip_if_unsupported()
    blobs = _packed_pair(m, n, k)
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
    plain = gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX)
    biased = gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX, bias)
    torch.testing.assert_close(biased.float(), plain.float() + bias.float(), rtol=2**-6, atol=2e-2)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    gemm_fp6_out_impl(*blobs, out, m, n, k, MX, bias)
    assert torch.equal(out, biased)


def test_gemm_fp6_out_fake_matches_real_under_compile():
    _skip_if_unsupported()
    m, n, k = 256, 512, 512
    blobs = _packed_pair(m, n, k)
    expected = gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX)

    def fn(*blobs):
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        gemm_fp6_out_impl(*blobs, out, m, n, k, MX)
        return out * 2

    assert torch.equal(torch.compile(fn, fullgraph=True)(*blobs), expected * 2)


def _linear_with_main_grad(m, n, k, main_grad_dtype):
    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = torch.nn.Parameter(torch.randn((n, k), dtype=torch.bfloat16, device="cuda"))
    w.main_grad = torch.zeros((n, k), dtype=main_grad_dtype, device="cuda")
    w.grad_added_to_main_grad = False
    return a, w


def _reference_wgrad(a, w, grad):
    w_ref = w.detach().clone().requires_grad_()
    gemm_fp6(a.detach(), w_ref, trans_b=True).backward(grad)
    return w_ref.grad


@pytest.mark.parametrize("m,n,k", [(256, 512, 256), (4096, 4096, 4096)])
def test_gemm_fp6_wgrad_overwrites_a_poisoned_main_grad(m, n, k, monkeypatch):
    """Overwrite mode stores wgrad straight into main_grad and records the slice as owned.

    Mirrors the poison mode of a framework's selective gradient-buffer clear: a skipped slice
    is filled with NaN instead of being zeroed, so any element the producer fails to write
    shows up. Every element must come back finite and equal to the unfused wgrad, and the
    ownership log must name exactly this buffer, so validate_overwritten passes.
    """
    _skip_if_unsupported()
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", "1")
    a, w = _linear_with_main_grad(m, n, k, torch.bfloat16)
    grad = torch.randn((m, n), dtype=torch.bfloat16, device="cuda")
    expected = _reference_wgrad(a, w, grad)

    owned = (w.main_grad.data_ptr(), w.main_grad.numel(), w.main_grad.dtype)
    grad_ownership.begin_step()
    grad_ownership.note_skipped([owned])
    w.main_grad.fill_(float("nan"))  # the poison

    gemm_fp6(a, w, trans_b=True, fuse_bgrad_accum_pattern="megatron").backward(grad)
    torch.cuda.synchronize()

    assert w.grad_added_to_main_grad
    assert torch.isfinite(w.main_grad).all()
    assert torch.equal(w.main_grad, expected)
    grad_ownership.validate_overwritten([owned])  # raises if the slice was not recorded
    assert owned in grad_ownership.begin_step()


def test_gemm_fp6_wgrad_accumulates_without_the_overwrite_switch(monkeypatch):
    """Without the opt-in (or with an fp32 main_grad) wgrad is added, and nothing is recorded."""
    _skip_if_unsupported()
    m, n, k = 256, 512, 256
    for overwrite, dtype in (("0", torch.bfloat16), ("1", torch.float32), ("0", torch.float32)):
        monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", overwrite)
        envs.reset_cache("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT")  # each case reads its own value
        assert envs.PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT == (overwrite == "1")
        a, w = _linear_with_main_grad(m, n, k, dtype)
        grad = torch.randn((m, n), dtype=torch.bfloat16, device="cuda")
        expected = _reference_wgrad(a, w, grad)
        prior = torch.randn((n, k), dtype=dtype, device="cuda")
        w.main_grad.copy_(prior)
        grad_ownership.begin_step()
        out = gemm_fp6(a, w, trans_b=True, fuse_bgrad_accum_pattern="megatron")
        out.backward(grad)
        torch.testing.assert_close(w.main_grad, prior + expected.to(dtype), rtol=0, atol=0)
        assert not grad_ownership.begin_step()
        assert w.grad is None or w.grad.shape == w.shape  # a dummy, never read


class _FakeAiter:
    """Records gemm_a6w6_asm calls; fills ``out`` with a constant like a GEMM would."""

    def __init__(self, with_bias_epilogue):
        self.calls = []
        if with_bias_epilogue:

            def gemm_a6w6_asm(A, B, A_scale, B_scale, out, K, kernelName=None, alpha=1.0, bias=None):
                self.calls.append(("asm", K, kernelName, bias is not None))
                out.fill_(1.0)
                if bias is not None:
                    out.add_(bias)
        else:

            def gemm_a6w6_asm(A, B, A_scale, B_scale, out, K, kernelName=None, alpha=1.0):
                self.calls.append(("asm", K, kernelName, False))
                out.fill_(1.0)

        self.gemm_a6w6_asm = gemm_a6w6_asm

    @staticmethod
    def get_GEMM_A6W6_config(m, n, k):
        return {"kernelName": "tuned"}


@pytest.mark.parametrize("with_bias_epilogue", [False, True])
@pytest.mark.parametrize("record", [False, True])
def test_gemm_fp6_out_body_off_gpu(monkeypatch, with_bias_epilogue, record):
    """The out-variant's control flow with a fake aiter: bias in the epilogue when aiter has
    one and added in place otherwise, the tuned kernel name passed through, and ownership
    recorded only when asked for."""
    from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType

    fake = _FakeAiter(with_bias_epilogue)
    monkeypatch.setattr(impl_module, "get_aiter", lambda: fake)
    monkeypatch.setattr(impl_module, "is_gfx950_device", lambda device: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    recorded = []
    monkeypatch.setattr(grad_ownership, "record_overwrite", recorded.append)
    impl_module.aiter_has_a6w6_bias_epilogue.cache_clear()
    GlobalBackendManager.set_gemm_backend(BackendType.AITER, PrecisionType.FP6)
    try:
        m, n, k = 256, 512, 256
        a = torch.empty(mxfp6_pack_sizes(m, k)[0], dtype=torch.uint8)
        a_s = torch.empty(mxfp6_pack_sizes(m, k)[1], dtype=torch.uint8)
        b = torch.empty(mxfp6_pack_sizes(n, k)[0], dtype=torch.uint8)
        b_s = torch.empty(mxfp6_pack_sizes(n, k)[1], dtype=torch.uint8)
        out = torch.zeros((m, n), dtype=torch.bfloat16)
        bias = torch.arange(n, dtype=torch.bfloat16)
        _gemm_fp6_out(a, a_s, b, b_s, out, m, n, k, MX, bias, record)
        assert fake.calls == [("asm", k, "tuned", with_bias_epilogue)]
        assert torch.equal(out, (1.0 + bias).expand(m, n))
        assert recorded == ([out] if record else [])
    finally:
        GlobalBackendManager.reset()
        impl_module.aiter_has_a6w6_bias_epilogue.cache_clear()


def test_gemm_fp6_out_rejects_bad_buffers(monkeypatch):
    monkeypatch.setattr(impl_module, "is_gfx950_device", lambda device: True)
    m, n, k = 256, 512, 256
    blobs = (
        torch.empty(mxfp6_pack_sizes(m, k)[0], dtype=torch.uint8),
        torch.empty(mxfp6_pack_sizes(m, k)[1], dtype=torch.uint8),
        torch.empty(mxfp6_pack_sizes(n, k)[0], dtype=torch.uint8),
        torch.empty(mxfp6_pack_sizes(n, k)[1], dtype=torch.uint8),
    )

    def run(out, bias=None, mm=m):
        impl_module.gemm_fp6_into(*blobs, out, mm, n, k, ScalingGranularity.MX_BLOCKWISE, bias)

    with pytest.raises(TypeError, match="bf16"):
        run(torch.empty((m, n), dtype=torch.float32))
    with pytest.raises(ValueError, match=r"\[256, 512\]"):
        run(torch.empty((n, m), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        run(torch.empty((n, m), dtype=torch.bfloat16).t())
    with pytest.raises(ValueError, match="length N"):
        run(torch.empty((m, n), dtype=torch.bfloat16), bias=torch.empty(m, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="bias must be bf16"):
        run(torch.empty((m, n), dtype=torch.bfloat16), bias=torch.empty(n))
    with pytest.raises(ValueError, match="does not match"):
        run(torch.empty((512, n), dtype=torch.bfloat16), mm=512)


def test_gemm_fp6_out_fake_on_meta():
    m, n, k = 256, 512, 256
    blobs = [
        torch.empty(size, dtype=torch.uint8, device="meta")
        for size in (*mxfp6_pack_sizes(m, k), *mxfp6_pack_sizes(n, k))
    ]
    out = torch.empty((m, n), dtype=torch.bfloat16, device="meta")
    assert gemm_fp6_out_impl(*blobs, out, m, n, k, MX) is None
    bias = torch.empty(n, dtype=torch.bfloat16, device="meta")
    assert gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX, bias).shape == (m, n)


def test_bias_epilogue_probe_reads_the_signature(monkeypatch):
    class Old:
        @staticmethod
        def gemm_a6w6(A, B, A_scale, B_scale, M, N, K, dtype=None, alpha=1.0, kernelName=None):
            pass

    class New:
        @staticmethod
        def gemm_a6w6(A, B, A_scale, B_scale, M, N, K, dtype=None, alpha=1.0, kernelName=None, bias=None):
            pass

    for fake, expected in ((Old, False), (New, True)):
        monkeypatch.setattr(impl_module, "get_aiter", lambda fake=fake: fake)
        impl_module.aiter_has_a6w6_bias_epilogue.cache_clear()
        assert impl_module.aiter_has_a6w6_bias_epilogue("gemm_a6w6") is expected
        assert impl_module.aiter_has_a6w6_bias_epilogue("gemm_a6w6_asm") is False  # absent
    impl_module.aiter_has_a6w6_bias_epilogue.cache_clear()


# ---------------------------------------------------------------------------
# AITER backend
# ---------------------------------------------------------------------------


def _cpu_blobs(m, n, k, offset=0):
    """Correctly sized CPU blobs; with ``offset`` each starts that many bytes into a larger
    buffer, i.e. contiguous but not 16-byte aligned."""
    return tuple(
        torch.empty(size + offset, dtype=torch.uint8)[offset:]
        for size in (*mxfp6_pack_sizes(m, k), *mxfp6_pack_sizes(n, k))
    )


def _stub_backends(monkeypatch):
    """AITER's kernels replaced by recorders, on a pretend gfx950: dispatch is host-side logic and
    testable anywhere."""
    calls = []

    class _Aiter:
        @staticmethod
        def gemm_a6w6(a, b, a_scale, b_scale, m, n, k):
            calls.append(("aiter", m, n, k, None))
            return torch.zeros((m, n), dtype=torch.bfloat16)

        @staticmethod
        def gemm_a6w6_asm(a, b, a_scale, b_scale, out, k, kernel_name=None):
            calls.append(("aiter_out", *out.shape, k, None))
            out.zero_()

    monkeypatch.setattr(impl_module, "get_aiter", lambda: _Aiter)
    monkeypatch.setattr(impl_module, "is_gfx950_device", lambda device: True)
    impl_module.aiter_has_a6w6_bias_epilogue.cache_clear()
    monkeypatch.setattr(impl_module.GEMMFP6KernelDispatcher, "_cache", impl_module.TuneCache(16))
    return calls


def _can_handle(backend, m, n, k, blobs=None, bias=None, out=None, layout="aiter"):
    blobs = blobs if blobs is not None else _cpu_blobs(m, n, k)
    return backend.can_handle(
        *blobs,
        m=m,
        n=n,
        k=k,
        out_dtype=torch.bfloat16,
        granularity=ScalingGranularity.MX_BLOCKWISE,
        bias=bias,
        out=out,
        layout=layout,
    )


def test_aiter_backend_can_handle(monkeypatch):
    """AITER takes K a multiple of 128 and buffers at any address, on gfx950 only."""
    _stub_backends(monkeypatch)
    aiter = impl_module.GEMMFP6AITERBackend
    for m, n, k in [
        (256, 256, 256),
        (256, 512, 1024),
        (512, 3072, 3072),
        (256, 3072, 15360),
        (256, 256, 384),
    ]:
        assert _can_handle(aiter, m, n, k), (m, n, k)
    assert _can_handle(aiter, 256, 256, 256, _cpu_blobs(256, 256, 256, offset=8))
    out = torch.empty(256 * 256 + 4, dtype=torch.bfloat16)[4:].view(256, 256)  # 8-byte offset
    assert _can_handle(aiter, 256, 256, 256, out=out)
    assert not _can_handle(aiter, 256, 256, 256, layout="fp4")
    monkeypatch.setattr(impl_module, "is_gfx950_device", lambda device: False)
    assert not _can_handle(aiter, 256, 256, 256)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the common case is CUDA buffers")
@pytest.mark.parametrize("layout", ["aiter", "fp4"])
def test_args_ok_accepts_only_what_the_checks_accept(layout, monkeypatch):
    """``_args_ok`` (the op bodies' shortcut past the checks that raise) holds only where those checks pass.
    Host logic: any GPU, with gfx950 pretended."""
    monkeypatch.setattr(impl_module, "_GFX950_BY_INDEX", {})
    monkeypatch.setattr(impl_module, "is_gfx950_device", lambda device: True)
    m, n, k = 512, 768, 1024
    blobs = tuple(
        torch.zeros(x, dtype=torch.uint8, device="cuda")
        for x in (*mxfp6_pack_sizes(m, k, layout), *mxfp6_pack_sizes(n, k, layout))
    )
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(n, dtype=torch.bfloat16, device="cuda")

    def ok(*bl, mm=m, gran=ScalingGranularity.MX_BLOCKWISE, b=bias, o=out, lay=layout):
        return impl_module._args_ok(*bl, mm, n, k, gran, b, lay, o)

    assert ok(*blobs) and ok(*blobs, b=None) and ok(*blobs, o=None)
    a, a_s, b, b_s = blobs
    bad = [
        ok(a.view(torch.int8), a_s, b, b_s),
        ok(a[:-16], a_s, b, b_s),
        ok(a.cpu(), a_s, b, b_s),
        ok(a, a_s, b, b_s.cpu()),
        ok(a, a_s, b.view(2, -1), b_s),
        ok(*blobs, mm=m + 256),
        ok(*blobs, gran=ScalingGranularity.TENSORWISE),
        ok(*blobs, lay="ts"),
        ok(*blobs, b=bias[:-1]),
        ok(*blobs, b=bias.float()),
        ok(*blobs, b=bias.cpu()),
        ok(*blobs, o=out.t()),
        ok(*blobs, o=out[:256]),
        ok(*blobs, o=out.float()),
        ok(*blobs, o=torch.empty((n, m), dtype=torch.bfloat16, device="cuda").t()),
    ]
    if layout == "fp4":  # every fp4 blob 16-byte aligned (``_validate_blobs``)
        shifted = torch.zeros(b_s.numel() + 16, dtype=torch.uint8, device="cuda")[4 : 4 + b_s.numel()]
        bad.append(ok(a, a_s, b, shifted))
    assert not any(bad)


def test_aiter_backend_splits_outputs_of_2gib_and_more(monkeypatch):
    """AITER's A6W6 kernel writes only the first 2 GiB of its output and does not refuse a
    larger one, so the AITER backend chunks the rows, into a buffer it allocates or the
    caller's, each chunk on the full GEMM's tuned kernel and on the matching slice of the A
    blob and its scales."""
    calls = _stub_backends(monkeypatch)
    m, n, k = 1280, 512, 512
    monkeypatch.setattr(impl_module, "_MAX_OUT_BYTES", 2 * 256 * n * 2 + 1)
    a, a_s, b, b_s = _cpu_blobs(m, n, k)
    tile, tile_s = mxfp6_pack_sizes(256, k)
    seen, configs = [], []

    class _Aiter:
        @staticmethod
        def get_GEMM_A6W6_config(m_, n_, k_):
            configs.append((m_, n_, k_))
            return {"kernelName": "tuned"}

        @staticmethod
        def gemm_a6w6_asm(a_, b_, as_, bs_, out_, k_, kernel_name=None):
            seen.append(
                (
                    a_.data_ptr() - a.data_ptr(),
                    a_.numel(),
                    as_.data_ptr() - a_s.data_ptr(),
                    as_.numel(),
                    *out_.shape,
                    kernel_name,
                )
            )
            out_.fill_(len(seen))

    monkeypatch.setattr(impl_module, "get_aiter", lambda: _Aiter)
    aiter = impl_module.GEMMFP6AITERBackend
    kwargs = dict(m=m, n=n, k=k, out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE)
    assert aiter.can_handle(a, a_s, b, b_s, **kwargs)
    expected = [
        (0, 2 * tile, 0, 2 * tile_s, 512, n, "tuned"),
        (2 * tile, 2 * tile, 2 * tile_s, 2 * tile_s, 512, n, "tuned"),
        (4 * tile, tile, 4 * tile_s, tile_s, 256, n, "tuned"),
    ]
    for given in (None, torch.full((m, n), float("nan"), dtype=torch.bfloat16)):
        seen.clear()
        out = aiter.execute(a, a_s, b, b_s, out=given, **kwargs)
        assert seen == expected and out.shape == (m, n)
        assert given is None or out is given
        assert [out[r, 0].item() for r in (0, 511, 512, 1023, 1024, 1279)] == [1, 1, 2, 2, 3, 3]
    assert set(configs) == {(m, n, k)} and calls == []
    monkeypatch.setattr(impl_module, "_MAX_OUT_BYTES", 255 * n * 2)
    assert not aiter.can_handle(a, a_s, b, b_s, **kwargs)


def test_aiter_is_the_only_backend_and_the_default():
    BT = impl_module.BackendType
    assert list(impl_module._GEMM_FP6_BACKENDS) == [BT.AITER]
    assert impl_module._GEMM_FP6_BACKENDS[BT.AITER].impl is impl_module.GEMMFP6AITERBackend
    assert impl_module._DEFAULT_BACKEND.backend == BT.AITER


@pytest.mark.parametrize("m,n,k", [(98304, 12288, 3072)])
def test_gemm_fp6_over_2gib_output(m, n, k):
    """A real output above 2 GiB (98304 tokens through a 12288-wide projection), which one AITER launch leaves
    partly unwritten: the backend's row chunks give the last 256 rows (past 2 GiB) the bits of a 256-row GEMM
    of their own, a launch that cannot be wrong for the same reason."""
    _skip_if_unsupported()
    blobs = _packed_pair(m, n, k)
    got = gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX)
    a, a_s, b, b_s = blobs
    tile, tile_s = mxfp6_pack_sizes(256, k)
    last = gemm_fp6_impl(a[-tile:], a_s[-tile_s:], b, b_s, 256, n, k, torch.bfloat16, MX)
    assert torch.equal(got[-256:], last)


# ---------------------------------------------------------------------------
# Determinism (``--deterministic-only``)
# ---------------------------------------------------------------------------

_DET_GEMM_FP6_MNK = [(256, 512, 1024), (2048, 1536, 3072)]


@pytest.mark.parametrize("mnk", _DET_GEMM_FP6_MNK)
@pytest.mark.deterministic
def test_det_gemm_fp6(request, det_seed, mnk):
    """Dense MXFP6 NT GEMM fwd + bwd: every repeat bit-identical to the first."""
    _skip_if_unsupported()
    m, n, k = mnk
    gen = make_generator(det_seed)
    a0 = randn((m, k), torch.bfloat16, gen, normalize=True)
    b0 = randn((n, k), torch.bfloat16, gen, normalize=True)
    g = randn((m, n), torch.bfloat16, gen)

    def run_once(mid):
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        c = gemm_fp6(a, b, trans_b=True)
        mid()
        c.backward(g)
        return {"out": c, "dgrad": a.grad, "wgrad": b.grad}

    check_determinism(request.node.nodeid, run_once, dense_ref(a0, b0, g), snr_floor=20)


@pytest.mark.parametrize("microbatches", [1, 2], ids=["mb1", "mb2"])
@pytest.mark.parametrize("main_grad_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.deterministic
def test_det_fused_grad_accum_fp6(request, det_seed, main_grad_dtype, microbatches, monkeypatch):
    """wgrad added into main_grad (the default, no overwrite switch), one or two microbatches."""
    _skip_if_unsupported()
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", "0")
    envs.reset_cache("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT")
    check_fused_grad_accum(
        request.node.nodeid,
        det_seed,
        lambda a, b, _: gemm_fp6(a, b, trans_b=True, fuse_bgrad_accum_pattern="megatron"),
        ACCUM_DENSE_SHAPE,
        main_grad_dtype,
        15,
        microbatches,
    )


@pytest.mark.deterministic
def test_det_fused_grad_accum_fp6_overwrite(request, det_seed, monkeypatch):
    """With the overwrite switch and a bf16 main_grad, wgrad is stored straight into it (beta = 0)."""
    _skip_if_unsupported()
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", "1")
    envs.reset_cache("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT")
    m, n, k = ACCUM_DENSE_SHAPE
    gen = make_generator(det_seed)
    a0 = randn((m, k), torch.bfloat16, gen, normalize=True)
    b0 = randn((n, k), torch.bfloat16, gen, normalize=True)
    g = randn((m, n), torch.bfloat16, gen)

    def run_once(mid):
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        b.main_grad = torch.full((n, k), float("nan"), dtype=torch.bfloat16, device="cuda")
        b.grad_added_to_main_grad = False
        grad_ownership.begin_step()
        out = gemm_fp6(a, b, trans_b=True, fuse_bgrad_accum_pattern="megatron")
        mid()
        out.backward(g)
        return {"out": out, "dgrad": a.grad, "main_grad": b.main_grad}

    ref = dense_ref(a0, b0, g)
    ref = {"out": ref["out"], "dgrad": ref["dgrad"], "main_grad": ref["wgrad"]}
    check_determinism(request.node.nodeid, run_once, ref, snr_floor=15)


def test_wgrad_overwrite_needs_the_switch_and_a_bf16_main_grad(monkeypatch):
    """The overwrite takes a contiguous bf16 ``main_grad`` at any address (AITER and the MXFP4 path's copy
    store it there), and the opt-in."""
    import sys

    ops_module = sys.modules[gemm_fp6.__module__]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)  # no device needed
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", "1")
    envs.reset_cache("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT")
    try:
        buf = torch.zeros(64 + 1024, dtype=torch.bfloat16)
        base = (-buf.data_ptr() % 16) // 2  # elements to the next 16-byte boundary
        aligned = buf[base : base + 512]
        unaligned = buf[base + 1 : base + 513]
        assert aligned.data_ptr() % 16 == 0 and unaligned.data_ptr() % 16 != 0
        assert ops_module._wgrad_overwrite_enabled(aligned)
        assert ops_module._wgrad_overwrite_enabled(unaligned)
        assert not ops_module._wgrad_overwrite_enabled(aligned.float())
        assert not ops_module._wgrad_overwrite_enabled(buf[: 2 * 512].view(512, 2).t())  # not contiguous
        monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", "0")
        envs.reset_cache("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT")
        assert not ops_module._wgrad_overwrite_enabled(aligned)
    finally:
        envs.reset_cache("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT")
