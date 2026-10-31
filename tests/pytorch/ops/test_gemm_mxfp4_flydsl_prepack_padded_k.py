###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``preshuffle_mxfp4_scales`` on a quantiser's padded scales (K % 128 != 0).

Turbo's MXFP4 quantisers pad the scale columns to ``ceil(K/128)*4``: at the Llama-4 vocab
``K = 202048`` a row holds 6316 scales for the 6314 the contraction reads. The canonical GEMM
path takes the contraction from the scale columns (``K = 202112``) and contracts over the pad,
which is exact because the quantisers write zero data and zero scales there; the packer took the
true ``K`` and rejected the padded tensor. It now packs the first ``K/32`` columns at the
tensor's own row stride.

The shape and launch-capture tests need FlyDSL but no GPU. The GEMM tests need gfx950: the packed layout from padded
scales must equal the one from the bare ``K/32`` columns byte for byte, and the prepacked GEMM
must give the canonical (repacking) GEMM's bits.
"""

import pytest
import torch

pytest.importorskip("flydsl")

from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel_stock as G  # noqa: E402

_VOCAB_K = 202048  # Llama-4 vocab: K % 128 == 64, scales padded 6314 -> 6316


def _scales(rows, cols, device="cpu"):
    return torch.zeros((rows, cols), dtype=torch.uint8, device=device)


# ----------------------------------------------------------------------------- shape logic (CPU)


def test_quantiser_padded_scale_rows_are_accepted():
    width, pa, pb = G._mxfp4_canonical_scale_rows(_scales(4096, 6316), _scales(5120, 6316), _VOCAB_K)
    assert (width, pa, pb) == (6314, 6316, 6316)


def test_bare_scale_rows_keep_their_width_as_pitch():
    width, pa, pb = G._mxfp4_canonical_scale_rows(_scales(256, 6314), _scales(512, 6314), _VOCAB_K)
    assert (width, pa, pb) == (6314, 6314, 6314)


def test_a_sliced_view_reads_at_its_parent_stride():
    a = _scales(256, 6316)[:, :6314]
    width, pa, pb = G._mxfp4_canonical_scale_rows(a, _scales(256, 6314), _VOCAB_K)
    assert (width, pa, pb) == (6314, 6316, 6314)


@pytest.mark.parametrize("K", [_VOCAB_K, 2880, 1088, 4096, 3200])
def test_column_bounds(K):
    width, top = K // 32, (K + 255) // 256 * 8
    hip_cols = (K + 127) // 128 * 4  # what the HIP / FlyDSL quantisers emit
    assert width <= hip_cols <= top
    for cols in sorted({width, hip_cols, top}):
        G._mxfp4_canonical_scale_rows(_scales(64, cols), _scales(64, cols), K)
    for cols in (width - 1, top + 1):
        with pytest.raises(AssertionError, match="scale K mismatch"):
            G._mxfp4_canonical_scale_rows(_scales(64, cols), _scales(64, width), K)
        with pytest.raises(AssertionError, match="scale K mismatch"):
            G._mxfp4_canonical_scale_rows(_scales(64, width), _scales(64, cols), K)


def test_aligned_k_still_needs_exact_columns():
    # K % 256 == 0: nothing pads, so anything but K/32 columns is a caller error, as before.
    G._mxfp4_canonical_scale_rows(_scales(64, 128), _scales(64, 128), 4096)
    with pytest.raises(AssertionError, match="scale K mismatch"):
        G._mxfp4_canonical_scale_rows(_scales(64, 132), _scales(64, 132), 4096)


def test_quantiser_padding_is_always_within_bounds():
    for K in range(64, 1 << 19, 64):
        assert K // 32 <= (K + 127) // 128 * 4 <= (K + 255) // 256 * 8


def test_k_must_be_on_64():
    with pytest.raises(AssertionError, match="multiple of 64"):
        G._mxfp4_canonical_scale_rows(_scales(64, 3), _scales(64, 3), 96)


@pytest.mark.parametrize("K", [_VOCAB_K, 2880, 1088])
def test_preshuffle_accepts_quantiser_padded_scales(K, monkeypatch):
    """``preshuffle_mxfp4_scales`` on the quantisers' padded scales reaches its launch with the
    true K/32 width and the tensor's row stride (before the fix it asserted "scale K mismatch").
    Host-side: the launch is captured, not compiled or run, so this needs no device."""
    seen = {}

    def fake_launch(**kw):
        seen.update(kw)
        raise RuntimeError("captured")

    monkeypatch.setattr(G, "_get_mxfp4_preshuffle_launch", fake_launch)
    pad = (K + 127) // 128 * 4
    with pytest.raises(RuntimeError, match="captured"):
        G.preshuffle_mxfp4_scales(_scales(256, pad), _scales(256, pad), 256, 256, K)
    assert (seen["sc_row"], seen["src_pitch"], seen["k128"]) == (K // 32, pad, (K + 255) // 256 * 2)


def test_row_pitch_keys_the_preshuffle_jit_cache():
    """The source row stride is baked into the packer; two strides must not share a kernel.

    FlyDSL keys its JIT cache on the source and the closure's scalars (nested kernels
    included). Host-side only (no compile, no device)."""
    jit_function = pytest.importorskip("flydsl.compiler.jit_function")

    def key(pitch):
        G._MXFP4_PRESHUF_LAUNCH_CACHE.clear()
        launch = G._get_mxfp4_preshuffle_launch(b_ilv=0, sc_row=6314, src_unit=2, k128=1580, src_pitch=pitch)
        return jit_function._jit_function_cache_key(launch.func)

    assert len({key(0), key(6316), key(6320)}) == 3


def test_tail_mask_keys_the_preshuffle_jit_cache():
    """A padded row with a dword pitch takes dword loads with the pad bytes cleared (``tail_mask``);
    that is a different kernel from the 2-byte one at the same pitch. Host-side only."""
    jit_function = pytest.importorskip("flydsl.compiler.jit_function")

    def key(unit, tail):
        G._MXFP4_PRESHUF_LAUNCH_CACHE.clear()
        launch = G._get_mxfp4_preshuffle_launch(
            b_ilv=0, sc_row=6314, src_unit=unit, k128=1580, src_pitch=6316, tail_mask=tail
        )
        return jit_function._jit_function_cache_key(launch.func)

    assert key(2, False) != key(4, True)


@pytest.mark.parametrize("K", [_VOCAB_K, 2880, 1088])
def test_padded_rows_take_dword_loads(K, monkeypatch):
    """The quantisers' padded rows (pitch ceil(K/128)*4, a dword multiple) are read a dword at a
    time; bare K/32 rows keep the width-limited loads. Host-side: the launch is captured, not run."""
    seen = {}

    def fake_launch(**kw):
        seen.update(kw)
        raise RuntimeError("captured")

    monkeypatch.setattr(G, "_get_mxfp4_preshuffle_launch", fake_launch)
    pad = (K + 127) // 128 * 4
    for cols, unit, tail in ((pad, 4, True), (K // 32, G._mxfp4_sc_unit(K // 32), False)):
        seen.clear()
        with pytest.raises(RuntimeError, match="captured"):
            G.preshuffle_mxfp4_scales(_scales(256, cols), _scales(256, cols), 256, 256, K)
        assert (seen["src_unit"], seen["tail_mask"]) == (unit, tail)


# ----------------------------------------------------------------------------- gfx950


def _require_gfx950():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.major, props.minor) != (9, 5):
        pytest.skip("FlyDSL MXFP4 GEMM requires gfx950")


def _quant(x, quantiser):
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


_FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def _dequant(q, sc, K):
    """fp4 [rows, >= K/2] + E8M0 [rows, >= K/32] -> float64 [rows, K], first K columns only."""
    b = q.view(torch.uint8)[:, : K // 2].to(torch.int64)
    nib = torch.stack((b & 0xF, b >> 4), dim=-1).reshape(b.shape[0], K)
    lut = torch.cat((_FP4, -_FP4)).to(q.device)
    v = lut[nib]
    s = torch.exp2(sc.view(torch.uint8)[:, : K // 32].to(torch.float64) - 127)
    return (v.view(b.shape[0], K // 32, 32) * s[..., None]).view(b.shape[0], K)


# (M, N, K): the bench's vocab dgrad (cut down in M / N), and two more K % 128 == 64.
_SHAPES = [(256, 512, _VOCAB_K), (512, 768, 2880), (256, 256, 1088)]


@pytest.mark.parametrize("quantiser", ["hip", "flydsl_dual"])
@pytest.mark.parametrize("M,N,K", _SHAPES)
def test_quantiser_pads_with_zeros(M, N, K, quantiser):
    """What makes the canonical path's padded contraction exact: zero data, zero scales."""
    _require_gfx950()
    torch.manual_seed(0)
    q, sc = _quant(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"), quantiser)
    cols = (K + 127) // 128 * 4
    assert sc.shape == (M, cols)
    assert q.view(torch.uint8).shape[1] == cols * 16
    assert not sc.view(torch.uint8)[:, K // 32 :].any()
    assert not q.view(torch.uint8)[:, K // 2 :].any()


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("quantiser", ["hip", "flydsl_dual"])
@pytest.mark.parametrize("M,N,K", _SHAPES)
def test_prepacked_matches_repacked_on_padded_scales(M, N, K, quantiser, out_dtype):
    _require_gfx950()
    torch.manual_seed(1234)
    a, a_s = _quant(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"), quantiser)
    b, b_s = _quant(torch.randn((N, K), dtype=torch.bfloat16, device="cuda"), quantiser)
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
    ref = _dequant(a, a_s, K) @ _dequant(b, b_s, K).T
    err = (packed.double() - ref).abs().max().item()
    assert err <= 1e-2 * ref.abs().max().item(), err
