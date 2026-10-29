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

from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingStrategy,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import _validate_blobs, gemm_fp6_impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    check_mxfp6_support,
    mxfp6_data_region,
    mxfp6_pack_sizes,
    quantize_mxfp6_row,
)
from primus_turbo.pytorch.ops.gemm_fp6 import gemm_fp6
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    _det_seed,
    check_determinism,
    dense_ref,
    make_generator,
    randn,
)
from tests.pytorch.ref.quantization_ref import dequantize_mxfp6_ref
from tests.pytorch.test_utils import compute_snr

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
        ((256, 256), (256, 256), dict(fuse_bgrad_accum_pattern="megatron"), NotImplementedError, "fuse"),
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
    from primus_turbo.pytorch.core.backend import (
        BackendType,
        GlobalBackendManager,
        PrecisionType,
    )
    from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as impl_module

    try:
        GlobalBackendManager.set_gemm_backend(BackendType.AITER, PrecisionType.FP6)
        assert impl_module._resolve_backend() is impl_module.GEMMFP6AITERBackend
        GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, PrecisionType.FP6)
        with pytest.raises(ValueError, match="no MXFP6 GEMM"):
            impl_module._resolve_backend()
    finally:
        GlobalBackendManager.reset()


# ---------------------------------------------------------------------------
# Outputs of 2 GiB and more
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m,n,k", [(98304, 12288, 3072)])
def test_gemm_fp6_over_2gib_output(m, n, k):
    """A real output above 2 GiB (98304 tokens through a 12288-wide projection), which one
    AITER launch leaves partly unwritten: its last 256 rows (past 2 GiB) equal a 256-row GEMM
    of the same rows, which cannot be wrong for the same reason."""
    _skip_if_unsupported()
    a_p, a_s = quantize_mxfp6_row(torch.randn((m, k), dtype=torch.bfloat16, device="cuda"))
    b_p, b_s = quantize_mxfp6_row(torch.randn((n, k), dtype=torch.bfloat16, device="cuda"))
    got = gemm_fp6_impl(a_p, a_s, b_p, b_s, m, n, k, torch.bfloat16, MX)
    tile, tile_s = mxfp6_pack_sizes(256, k)
    last = gemm_fp6_impl(a_p[-tile:], a_s[-tile_s:], b_p, b_s, 256, n, k, torch.bfloat16, MX)
    assert torch.equal(got[-256:], last)


def test_aiter_backend_splits_outputs_of_2gib_and_more(monkeypatch):
    """AITER's A6W6 kernel writes only the first 2 GiB of its output and does not refuse a
    larger one, so the AITER backend computes such an output in row chunks, each on the
    matching slice of the A blob and its scales and on the full GEMM's tuned kernel."""
    from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as impl_module

    m, n, k = 1280, 512, 512
    # Two 256-row tiles per launch.
    monkeypatch.setattr(impl_module, "_MAX_OUT_BYTES", 2 * 256 * n * 2 + 1)
    assert impl_module._chunk_rows(n) == 512
    monkeypatch.setattr(impl_module, "is_gfx950_device", lambda device: True)
    a, a_s, b, b_s = (
        torch.empty(size, dtype=torch.uint8) for size in (*mxfp6_pack_sizes(m, k), *mxfp6_pack_sizes(n, k))
    )
    tile, tile_s = mxfp6_pack_sizes(256, k)
    seen, configs = [], []

    class _Aiter:
        @staticmethod
        def get_GEMM_A6W6_config(m_, n_, k_):
            configs.append((m_, n_, k_))
            return {"kernelName": "tuned"}

        @staticmethod
        def gemm_a6w6(*args, **kwargs):
            raise AssertionError("one launch for an output of 2 GiB or more")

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
            assert b_ is b and bs_ is b_s and k_ == k
            out_.fill_(len(seen))

    monkeypatch.setattr(impl_module, "get_aiter", lambda: _Aiter)
    aiter = impl_module.GEMMFP6AITERBackend
    kwargs = dict(m=m, n=n, k=k, out_dtype=torch.bfloat16, granularity=ScalingGranularity.MX_BLOCKWISE)
    assert aiter.can_handle(a, a_s, b, b_s, **kwargs)
    out = aiter.execute(a, a_s, b, b_s, **kwargs)
    assert seen == [
        (0, 2 * tile, 0, 2 * tile_s, 512, n, "tuned"),
        (2 * tile, 2 * tile, 2 * tile_s, 2 * tile_s, 512, n, "tuned"),
        (4 * tile, tile, 4 * tile_s, tile_s, 256, n, "tuned"),
    ]
    assert out.shape == (m, n)
    assert [out[r, 0].item() for r in (0, 511, 512, 1023, 1024, 1279)] == [1, 1, 2, 2, 3, 3]
    assert set(configs) == {(m, n, k)}
    # A width at which not even one tile row fits is refused.
    monkeypatch.setattr(impl_module, "_MAX_OUT_BYTES", 255 * n * 2)
    assert not aiter.can_handle(a, a_s, b, b_s, **kwargs)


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
