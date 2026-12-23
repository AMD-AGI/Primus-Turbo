###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 packer tests.

Tests that launch a kernel need gfx950 and skip elsewhere (CI's GPU lane is gfx942). The
size arithmetic, the fakes, the argument checks and the reference packer itself are
hardware-independent and run everywhere.
"""

import pytest
import torch

from primus_turbo.pytorch.core import low_precision
from primus_turbo.pytorch.core.low_precision import (
    MXFP6_GUARD_K_TILES,
    MXFP6_PACKED_TILE_BYTES,
    MXFP6_SCALE_TILE_BYTES,
)
from primus_turbo.pytorch.kernels.quantization import quantization_fp6_impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6Prologue,
    check_mxfp6_support,
    mxfp6_col_sum_rows,
    mxfp6_data_region,
    mxfp6_pack_sizes,
    quantize_mxfp6_col,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
    quantize_mxfp6_row,
)
from tests.pytorch.ref.quantization_ref import (
    MXFP6_HADAMARD32_NORM_BF16,
    MXFP6_HADAMARD32_NORM_FP32,
    dequantize_mxfp6_ref,
    mxfp6_apply_prologue_ref,
    quantize_mxfp6_ref,
)

# Shapes: a 256-aligned set, a set that is only 32-aligned (padded tiles on either axis), and
# one LLM-sized activation (4096 tokens x Llama-3-8B FFN width).
ALIGNED_SHAPES = [(256, 256), (256, 512), (512, 256), (1024, 1024)]
PADDED_SHAPES = [(288, 256), (256, 320), (288, 320), (32, 96)]
LLM_SHAPES = [(4096, 14336)]

# The layout argument of the C++ packers (MXFP6PackLayout): 0 is the AITER blob, the rest are tilescale.
# The Python wrappers pack AITER blobs only, so the tilescale packs go through the ops.
AITER_LAYOUT = 0
TILESCALE_LAYOUTS = [1, 2, 3, 4]
TILESCALE_LAYOUT_IDS = ["ts_a", "ts_b", "fp4_ts_a", "fp4_ts_b"]


def _skip_if_unsupported():
    supported, reason = check_mxfp6_support()
    if not supported:
        pytest.skip(reason)


def _same(got, ref, rows, k, is_scale=False):
    return torch.equal(
        mxfp6_data_region(got, rows, k, is_scale=is_scale),
        mxfp6_data_region(ref, rows, k, is_scale=is_scale),
    )


def _assert_pack_equal(got, ref, rows, k):
    got_p, got_s = got
    ref_p, ref_s = ref
    assert _same(got_s, ref_s, rows, k, is_scale=True), "E8M0 scales differ"
    differing = (mxfp6_data_region(got_p, rows, k) != mxfp6_data_region(ref_p, rows, k)).sum().item()
    assert differing == 0, f"{differing} code bytes differ"


def _hadamard_matrix():
    h = torch.ones(1, 1)
    while h.shape[0] < 32:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h


def _aiter_hadamard_norm(aiter):
    """Which 1/sqrt(32) the installed aiter's packer applies: fp32, or the older bf16 rounding.

    Probed from its output rather than from a version string. Row 0 holds 5.65625 + 2^-10
    in one group, whose rotated amax is that sum times the constant: 1.0000658 with the fp32
    constant (E8M0 scale byte 125) and 0.99996 with the bf16 one (byte 124).
    """
    x = torch.zeros((256, 128), dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 5.65625
    x[0, 1] = 2.0**-10
    _, scale = aiter.quant_mxfp6_gemm(x)
    byte = int(scale[0].item())
    assert byte in (124, 125), f"unexpected probe scale {byte}"
    return MXFP6_HADAMARD32_NORM_FP32 if byte == 125 else MXFP6_HADAMARD32_NORM_BF16


# ---------------------------------------------------------------------------
# gfx950: kernel results
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows,cols", ALIGNED_SHAPES + PADDED_SHAPES + LLM_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mxfp6_pack_matches_reference(rows, cols, dtype):
    """Row and column packs are bit-exact with the reference packer, padding included."""
    _skip_if_unsupported()
    x = torch.randn((rows, cols), dtype=dtype, device="cuda") * 3
    _assert_pack_equal(quantize_mxfp6_row(x), quantize_mxfp6_ref(x), rows, cols)
    _assert_pack_equal(quantize_mxfp6_col(x), quantize_mxfp6_ref(x.t().contiguous()), cols, rows)


@pytest.mark.parametrize("rows,cols", ALIGNED_SHAPES + PADDED_SHAPES)
def test_mxfp6_dual_matches_single_direction_packs(rows, cols):
    _skip_if_unsupported()
    x = torch.randn((rows, cols), dtype=torch.bfloat16, device="cuda")
    row_p, row_s, col_p, col_s = quantize_mxfp6_dual(x)
    _assert_pack_equal((row_p, row_s), quantize_mxfp6_row(x), rows, cols)
    _assert_pack_equal((col_p, col_s), quantize_mxfp6_col(x), cols, rows)


@pytest.mark.parametrize("layout", TILESCALE_LAYOUTS, ids=TILESCALE_LAYOUT_IDS)
@pytest.mark.parametrize("axis,shape", [(1, (288, 1024)), (0, (1024, 288))])
def test_mxfp6_single_direction_tilescale_pack_ignores_the_other_extent(layout, axis, shape):
    """A tilescale pack needs only the contracted extent (1024 here) to be a multiple of 256."""
    _skip_if_unsupported()
    ops = torch.ops.primus_turbo_cpp_extension
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 3
    packed, scale = ops.quantize_mxfp6(x, axis, layout)
    if axis == 1:
        want_packed, want_scale = ops.quantize_mxfp6_dual(x, layout, AITER_LAYOUT)[:2]
    else:
        want_packed, want_scale = ops.quantize_mxfp6_dual(x, AITER_LAYOUT, layout)[2:]
    assert torch.equal(packed, want_packed), "code bytes differ"
    assert torch.equal(scale, want_scale), "E8M0 scales differ"


@pytest.mark.parametrize("layout", TILESCALE_LAYOUTS, ids=TILESCALE_LAYOUT_IDS)
@pytest.mark.parametrize("axis", [1, 0])
def test_mxfp6_single_direction_tilescale_pack_rejects_its_own_extent(layout, axis):
    _skip_if_unsupported()
    shape = (1024, 288) if axis == 1 else (288, 1024)  # the contracted extent is 288
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="multiple of 256"):
        torch.ops.primus_turbo_cpp_extension.quantize_mxfp6(x, axis, layout)


@pytest.mark.parametrize("rows,cols", [(256, 512), (1024, 1024)])
@pytest.mark.parametrize("direction", ["row", "col"])
def test_mxfp6_pack_matches_aiter_packer(rows, cols, direction):
    """Version-aware oracle check against aiter's own packer.

    aiter's packer is what its A6W6 GEMM was validated against. With an aiter whose Hadamard
    uses the fp32 1/sqrt(32) the two packers must agree byte for byte. With an aiter that
    still uses the bf16 rounding, aiter is instead checked bit-exact against the reference
    packer at that constant -- which proves the reference's layout and rounding are aiter's --
    and test_mxfp6_pack_matches_reference ties this packer to the same reference at fp32.
    """
    _skip_if_unsupported()
    from primus_turbo.common.aiter_utils import get_aiter

    aiter = get_aiter()
    if not hasattr(aiter, "quant_mxfp6_gemm"):
        pytest.skip("installed aiter has no quant_mxfp6_gemm")
    x = torch.randn((rows, cols), dtype=torch.bfloat16, device="cuda")
    operand = x if direction == "row" else x.t().contiguous()
    r, k = operand.shape
    reference = aiter.quant_mxfp6_gemm(operand)

    norm = _aiter_hadamard_norm(aiter)
    if norm == MXFP6_HADAMARD32_NORM_FP32:
        got = quantize_mxfp6_row(x) if direction == "row" else quantize_mxfp6_col(x)
        _assert_pack_equal(got, reference, r, k)
    else:
        _assert_pack_equal(quantize_mxfp6_ref(operand, MXFP6_HADAMARD32_NORM_BF16), reference, r, k)


def test_mxfp6_pack_overflow_safe_path():
    """Groups whose rotation overflows fp32 (inputs near the bf16 maximum) stay finite."""
    _skip_if_unsupported()
    x = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda")
    x[0, :32] = 2.0**124  # overflows the butterfly: the overflow-safe path
    x[1, :16] = -3.0e38  # overflows and then clamps the stored scale at 2^127
    x[2, 0] = 2.0**125  # large but no overflow
    x[100, 64:96] = 2.0**121  # below the safe-path threshold, flagged by the plain path's check
    _assert_pack_equal(quantize_mxfp6_row(x), quantize_mxfp6_ref(x), 256, 256)
    _assert_pack_equal(quantize_mxfp6_col(x), quantize_mxfp6_ref(x.t().contiguous()), 256, 256)
    # The dual packer re-emits whole waves when one group needs the safe path.
    row_p, row_s, col_p, col_s = quantize_mxfp6_dual(x)
    _assert_pack_equal((row_p, row_s), quantize_mxfp6_ref(x), 256, 256)
    _assert_pack_equal((col_p, col_s), quantize_mxfp6_ref(x.t().contiguous()), 256, 256)


def test_mxfp6_pack_ignores_memory_past_the_operand():
    """Rows past the operand are masked, not read from whatever follows it."""
    _skip_if_unsupported()
    rows, cols = 288, 256
    values = torch.randn((rows, cols), dtype=torch.bfloat16, device="cuda")
    packs = []
    for filler in (0.0, 3.5, -100.0):
        backing = torch.full((512, cols), filler, dtype=torch.bfloat16, device="cuda")
        backing[:rows] = values
        packs.append(quantize_mxfp6_dual(backing[:rows]))
    for pack in packs[1:]:
        _assert_pack_equal(pack[:2], packs[0][:2], rows, cols)
        _assert_pack_equal(pack[2:], packs[0][2:], cols, rows)


def test_mxfp6_pack_is_deterministic():
    _skip_if_unsupported()
    x = torch.randn((512, 1024), dtype=torch.bfloat16, device="cuda")
    first = quantize_mxfp6_dual(x)
    for _ in range(3):
        again = quantize_mxfp6_dual(x)
        _assert_pack_equal(again[:2], first[:2], 512, 1024)
        _assert_pack_equal(again[2:], first[2:], 1024, 512)


def test_mxfp6_pack_sizes_match_aiter():
    _skip_if_unsupported()
    from primus_turbo.common.aiter_utils import get_aiter

    for rows, cols in ALIGNED_SHAPES + PADDED_SHAPES + LLM_SHAPES:
        assert mxfp6_pack_sizes(rows, cols) == tuple(get_aiter().mxfp6_gemm_pack_size(rows, cols))


@pytest.mark.parametrize("axis", [1, -1, 0, -2])
def test_quantize_mxfp6_custom_op_fake_matches_real(axis):
    _skip_if_unsupported()
    from torch._subclasses.fake_tensor import FakeTensorMode

    x = torch.randn((288, 512), dtype=torch.bfloat16, device="cuda")
    real = torch.ops.primus_turbo.quantize_mxfp6_impl(x, axis)
    real_dual = torch.ops.primus_turbo.quantize_mxfp6_dual_impl(x)
    with FakeTensorMode() as mode:
        fx = mode.from_tensor(x)
        fake = torch.ops.primus_turbo.quantize_mxfp6_impl(fx, axis)
        fake_dual = torch.ops.primus_turbo.quantize_mxfp6_dual_impl(fx)
    for f, r in zip(list(fake) + list(fake_dual), list(real) + list(real_dual)):
        assert f.shape == r.shape and f.dtype == r.dtype and f.device == r.device


def _at_odd_offset(shape, scale=1.0):
    """A contiguous bf16 tensor whose storage starts one element (2 bytes) into a buffer: ``t.contiguous()`` returns it
    unchanged and its base is not 16-byte aligned, which the packers read 16-byte vectors from."""
    n = shape[0] * shape[1] if len(shape) == 2 else shape[0]
    t = (torch.randn(n + 16, dtype=torch.bfloat16, device="cuda") * scale)[1 : 1 + n].view(shape)
    assert t.is_contiguous() and t.contiguous() is t and t.data_ptr() % 16 == 2
    return t


def _aligned_copy(t):
    return t.clone(memory_format=torch.contiguous_format)


def _assert_pack_pairs_equal(got, ref, rows, cols):
    """The row pack (contracts ``cols``) and the column pack (contracts ``rows``) of two dual packs over the same ``[rows, cols]``
    values, compared on their data regions: an AITER blob has guard tiles the packer never writes (different in every
    allocation)."""
    _assert_pack_equal(got[:2], ref[:2], rows, cols)
    _assert_pack_equal(got[2:4], ref[2:4], cols, rows)


@pytest.mark.parametrize("axis", [1, 0])
def test_a_contiguous_operand_at_an_odd_storage_offset_is_packed_like_its_aligned_copy_single(axis):
    """``x.contiguous()`` does not move a contiguous tensor whose base is misaligned, so the packer used to refuse it; the
    operand is copied to an aligned buffer, and the bytes are those of the aligned operand's."""
    _skip_if_unsupported()
    x = _at_odd_offset((256, 512), 3.0)
    pack = quantize_mxfp6_row if axis == 1 else quantize_mxfp6_col
    rows, cols = (256, 512) if axis == 1 else (512, 256)
    _assert_pack_equal(pack(x), pack(_aligned_copy(x)), rows, cols)


def test_a_contiguous_operand_at_an_odd_storage_offset_is_packed_like_its_aligned_copy_dual():
    _skip_if_unsupported()
    x = _at_odd_offset((512, 256), 3.0)
    _assert_pack_pairs_equal(quantize_mxfp6_dual(x), quantize_mxfp6_dual(_aligned_copy(x)), 512, 256)


@pytest.mark.parametrize("prologue", [MXFP6Prologue.BIAS_GELU, MXFP6Prologue.BIAS_GELU_BACKWARD])
def test_contiguous_operands_at_odd_storage_offsets_are_packed_like_their_aligned_copies_fused(prologue):
    """x, aux and the bias of the fused packer, each at an odd offset (the bias is a 1D tensor: the packer reads it in
    16-byte vectors too)."""
    _skip_if_unsupported()
    x = _at_odd_offset((512, 256), 2.0)
    aux = _at_odd_offset((512, 256)) if prologue == MXFP6Prologue.BIAS_GELU_BACKWARD else None
    bias = _at_odd_offset((256,))
    got = quantize_mxfp6_fused_dual(x, aux, bias, prologue, want_col_sum=True)
    ref = quantize_mxfp6_fused_dual(
        _aligned_copy(x), None if aux is None else _aligned_copy(aux), _aligned_copy(bias), prologue, True
    )
    _assert_pack_pairs_equal(got, ref, 512, 256)
    assert got[4].shape == ref[4].shape and torch.equal(got[4], ref[4]), "column-sum partials differ"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the packers are CUDA ops")
def test_mxfp6_packers_reject_bad_input():
    """Every check here runs before the gfx950 one, so this runs on any GPU."""
    with pytest.raises(TypeError, match="bf16 or fp16"):
        quantize_mxfp6_row(torch.randn((256, 256), dtype=torch.float32, device="cuda"))
    with pytest.raises(ValueError, match="multiples of 32"):
        quantize_mxfp6_dual(torch.randn((256, 100), dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="2D"):
        quantize_mxfp6_dual(torch.randn((2, 256, 256), dtype=torch.bfloat16, device="cuda"))
    with pytest.raises(ValueError, match="axis"):
        torch.ops.primus_turbo.quantize_mxfp6_impl(
            torch.randn((256, 256), dtype=torch.bfloat16, device="cuda"), 2
        )


# ---------------------------------------------------------------------------
# Hardware-independent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows,k,row_tiles,k_tiles",
    [(256, 128, 1, 1), (256, 256, 1, 2), (257, 128, 2, 1), (32, 96, 1, 1), (4096, 14336, 16, 112)],
)
def test_mxfp6_pack_sizes_include_the_guard_tiles(rows, k, row_tiles, k_tiles):
    tiles = row_tiles * (k_tiles + MXFP6_GUARD_K_TILES)
    assert mxfp6_pack_sizes(rows, k) == (tiles * MXFP6_PACKED_TILE_BYTES, tiles * MXFP6_SCALE_TILE_BYTES)


def test_mxfp6_data_region_drops_the_guard_tiles():
    rows, k = 512, 256
    packed_bytes, _ = mxfp6_pack_sizes(rows, k)
    blob = torch.zeros(packed_bytes, dtype=torch.uint8)
    view = blob.view(2, 2 + MXFP6_GUARD_K_TILES, MXFP6_PACKED_TILE_BYTES)
    view[:, 2:, :] = 0xFF
    region = mxfp6_data_region(blob, rows, k)
    assert region.shape == (2, 2, MXFP6_PACKED_TILE_BYTES)
    assert not region.any()


@pytest.mark.parametrize("axis,rows_first", [(1, True), (-1, True), (0, False), (-2, False)])
def test_quantize_mxfp6_fakes_on_meta(axis, rows_first):
    x = torch.empty((288, 512), dtype=torch.bfloat16, device="meta")
    packed, scale = torch.ops.primus_turbo.quantize_mxfp6_impl(x, axis)
    want = mxfp6_pack_sizes(288, 512) if rows_first else mxfp6_pack_sizes(512, 288)
    assert (packed.numel(), scale.numel()) == want
    assert packed.dtype == scale.dtype == torch.uint8
    dual = torch.ops.primus_turbo.quantize_mxfp6_dual_impl(x)
    assert [t.numel() for t in dual] == [*mxfp6_pack_sizes(288, 512), *mxfp6_pack_sizes(512, 288)]


def test_check_mxfp6_support_rejects_a_cpu_device():
    supported, reason = check_mxfp6_support(torch.device("cpu"))
    assert not supported and reason


@pytest.mark.parametrize("device", [None, "cpu"])
def test_public_check_mxfp6_support_matches_the_kernel_module(device):
    device = None if device is None else torch.device(device)
    assert low_precision.check_mxfp6_support(device) == check_mxfp6_support(device)


def test_public_check_mxfp6_support_reports_a_missing_aiter(monkeypatch):
    if not torch.cuda.is_available() or not quantization_fp6_impl.is_gfx950_device(torch.device("cuda")):
        pytest.skip("the aiter check is reached on gfx950 only")
    if not hasattr(torch.ops.primus_turbo_cpp_extension, "quantize_mxfp6_dual"):
        pytest.skip("the extension has no MXFP6 packer")
    monkeypatch.setattr(quantization_fp6_impl, "_check_aiter_a6w6", lambda: (False, "no aiter"))
    assert low_precision.check_mxfp6_support() == (False, "no aiter")


def test_check_aiter_a6w6(monkeypatch):
    def no_aiter():
        raise ImportError("no module named aiter")

    monkeypatch.setattr(quantization_fp6_impl, "get_aiter", no_aiter)
    ok, reason = quantization_fp6_impl._check_aiter_a6w6()
    assert not ok and "aiter" in reason

    class Partial:
        gemm_a6w6 = object()

    monkeypatch.setattr(quantization_fp6_impl, "get_aiter", lambda: Partial)
    ok, reason = quantization_fp6_impl._check_aiter_a6w6()
    assert not ok and "gemm_a6w6_asm" in reason and "mxfp6_gemm_pack_size" in reason

    class Complete(Partial):
        gemm_a6w6_asm = object()
        mxfp6_gemm_pack_size = object()

    monkeypatch.setattr(quantization_fp6_impl, "get_aiter", lambda: Complete)
    assert quantization_fp6_impl._check_aiter_a6w6() == (True, "")


def test_reference_pack_decodes_to_the_rotated_input():
    """The reference packer is itself checked: decoded values are the rotated input to within
    E2M3 rounding (half a step of the group's largest binade, relative to the group scale)."""
    torch.manual_seed(0)
    x = torch.randn((64, 256), dtype=torch.bfloat16)
    packed, scale = quantize_mxfp6_ref(x)
    decoded = dequantize_mxfp6_ref(packed, scale, 64, 256)
    rotated = (x.float().reshape(64, 8, 32) @ _hadamard_matrix() * MXFP6_HADAMARD32_NORM_FP32).reshape(
        64, 256
    )
    group_amax = rotated.reshape(64, 8, 32).abs().amax(-1, keepdim=True)
    err = (decoded - rotated).reshape(64, 8, 32).abs()
    assert bool((err <= group_amax / 8 + 1e-30).all())


def test_reference_pack_rounds_e2m3_to_nearest_even():
    """Hold the reference's E2M3 rounding against the level set written out by hand.

    A group whose only nonzero is v rotates to v / sqrt(32) in every position, which is then its
    own amax, so the scaled ratio lands in [4, 8) where the levels are 0.5 apart. The inputs
    sweep that octave, including the values just either side of each midpoint and the sliver
    above 7.5 that must saturate rather than wrap.
    """
    levels = [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]
    norm = torch.tensor(MXFP6_HADAMARD32_NORM_FP32, dtype=torch.float32)
    # Every bf16 value in [1, 2): ratios cover [4, 8) at bf16 resolution.
    inputs = torch.arange(128, dtype=torch.float32).div(128).add(1).to(torch.bfloat16)
    x = torch.zeros((128, 32), dtype=torch.bfloat16)
    x[:, 0] = inputs
    packed, scale = quantize_mxfp6_ref(x)
    decoded = dequantize_mxfp6_ref(packed, scale, 128, 32)[:, 0]
    for row in range(128):
        rotated = float(inputs[row].float() * norm)
        group_scale = 2.0 ** (_scale_byte(scale, row) - 127)
        ratio = rotated / group_scale
        assert 4.0 <= ratio < 8.0
        # Nearest level; ties (unreachable with the fp32 constant, but stated) to the even code.
        nearest = min(levels, key=lambda lvl: (abs(lvl - ratio), levels.index(lvl) % 2))
        assert decoded[row].item() == nearest * group_scale, f"input {inputs[row].item()}: ratio {ratio}"


def _scale_byte(scale_blob, row, group=0):
    """E8M0 byte of (row, group) in a blob with one K tile (nk_pad = 1 + guard tiles)."""
    nk_pad = 1 + MXFP6_GUARD_K_TILES
    rem = row % 256
    address = (
        ((row // 256) * nk_pad + group // 4) * MXFP6_SCALE_TILE_BYTES
        + (rem // 128) * 512
        + (group % 4) * 128
        + (rem % 16) * 8
        + (rem % 128) // 16
    )
    return int(scale_blob[address].item())


def test_reference_pack_hadamard_probe_distinguishes_the_constants():
    """The probe _aiter_hadamard_norm relies on separates the two constants."""
    x = torch.zeros((256, 128), dtype=torch.bfloat16)
    x[0, 0] = 5.65625
    x[0, 1] = 2.0**-10
    assert int(quantize_mxfp6_ref(x, MXFP6_HADAMARD32_NORM_FP32)[1][0]) == 125
    assert int(quantize_mxfp6_ref(x, MXFP6_HADAMARD32_NORM_BF16)[1][0]) == 124


def test_reference_pack_overflow_safe_path():
    """A constant group of 2^124 overflows the butterfly (32 * 2^124 = 2^129) and is redone with
    the 2^-8 prescale: 2^121 * 32/sqrt(32) = 2^123.5, scale 2^121 for the conversion (ratio
    5.66 -> 5.5) and 2^124 stored."""
    x = torch.randn((32, 64), dtype=torch.bfloat16)
    x[0, :32] = 2.0**124
    packed, scale = quantize_mxfp6_ref(x)
    assert _scale_byte(scale, 0) == 127 + 124
    decoded = dequantize_mxfp6_ref(packed, scale, 32, 64)
    assert torch.isfinite(decoded).all()
    assert decoded[0, 0].item() == 5.5 * 2.0**124


# ---------------------------------------------------------------------------
# Fused prologues (bias + GELU, forward and backward)
#
# The reference is "apply the epilogue eagerly in the input dtype, then pack", which is the
# path the fusion replaces. Everything is exact against it except the tanh, which the kernel
# evaluates in closed form from one exp2; that changes a few codes per million by one step and
# never the E8M0 scales, so the code bytes are bounded and the scales compared exactly. A wrong
# epilogue (or a bias-add kept in fp32 instead of rounded to the input dtype) shows up as
# several percent of bytes.
# ---------------------------------------------------------------------------

_PROLOGUE_CODE_TOLERANCE = 5e-5
_GELU_PROLOGUES = [MXFP6Prologue.BIAS_GELU, MXFP6Prologue.BIAS_GELU_BACKWARD]
_GELU_BETA = 0.7978845608028654
_GELU_KAPPA = 0.044715
_GELU_NEG_TWO_LOG2E = -2.0 * 1.4426950408889634
_GELU_SATURATE = -9.02


def _prologue_operands(rows, cols, prologue, dtype=torch.bfloat16, with_bias=True, device="cuda"):
    x = torch.randn((rows, cols), dtype=dtype, device=device)
    aux = (
        torch.randn((rows, cols), dtype=dtype, device=device)
        if prologue == MXFP6Prologue.BIAS_GELU_BACKWARD
        else None
    )
    bias = torch.randn((cols,), dtype=dtype, device=device) if with_bias else None
    return x, aux, bias


def _assert_blobs_agree(got, ref, rows, cols, tolerance=_PROLOGUE_CODE_TOLERANCE):
    for name, g, r, rr, kk in (("row", got[0], ref[0], rows, cols), ("col", got[2], ref[2], cols, rows)):
        gd, rd = mxfp6_data_region(g, rr, kk), mxfp6_data_region(r, rr, kk)
        differing = (gd != rd).sum().item() / gd.numel()
        assert differing <= tolerance, f"{name}: {differing:.6%} of code bytes differ"
    assert _same(got[1], ref[1], rows, cols, is_scale=True), "row scales differ"
    assert _same(got[3], ref[3], cols, rows, is_scale=True), "col scales differ"


def _closed_form_prologue(x, aux, bias, prologue):
    """The kernel's own formula in torch (fp32, rounded to x's dtype), for the accuracy check."""
    xa = x.float() if bias is None else (x.float() + bias.float()).to(x.dtype).float()
    inner = _GELU_BETA * (xa + _GELU_KAPPA * (xa * xa * xa))
    e = torch.exp2(inner * _GELU_NEG_TWO_LOG2E)
    d = 1.0 / (1.0 + e)
    if prologue == MXFP6Prologue.BIAS_GELU:
        out = xa * d
    else:
        out = aux.float() * (d + xa * e * d * d * 2.0 * _GELU_BETA * (1.0 + 3.0 * _GELU_KAPPA * xa * xa))
    return torch.where(inner < _GELU_SATURATE, torch.zeros_like(out), out).to(x.dtype)


@pytest.mark.parametrize("rows,cols", [(256, 256), (512, 1024), (4096, 14336)])
@pytest.mark.parametrize("prologue", _GELU_PROLOGUES)
@pytest.mark.parametrize("with_bias", [True, False])
def test_fused_prologue_matches_eager_epilogue(rows, cols, prologue, with_bias):
    _skip_if_unsupported()
    x, aux, bias = _prologue_operands(rows, cols, prologue, with_bias=with_bias)
    got = quantize_mxfp6_fused_dual(x, aux, bias, prologue)
    ref = quantize_mxfp6_dual(mxfp6_apply_prologue_ref(x, aux, bias, prologue))
    _assert_blobs_agree(got, ref, rows, cols)


@pytest.mark.parametrize("prologue", _GELU_PROLOGUES)
def test_fused_prologue_fp16_matches_eager_epilogue(prologue):
    """fp16 resolves 1-ulp fp32 differences between two GELU implementations more often than
    bf16 does, so the bound is looser; still two orders below a wrong epilogue."""
    _skip_if_unsupported()
    x, aux, bias = _prologue_operands(512, 1024, prologue, dtype=torch.float16)
    got = quantize_mxfp6_fused_dual(x, aux, bias, prologue)
    ref = quantize_mxfp6_dual(mxfp6_apply_prologue_ref(x, aux, bias, prologue))
    _assert_blobs_agree(got, ref, 512, 1024, tolerance=5e-4)


@pytest.mark.parametrize("rows,cols", [(288, 256), (256, 320), (288, 320)])
@pytest.mark.parametrize("prologue", _GELU_PROLOGUES)
def test_fused_prologue_pads_with_zeros(rows, cols, prologue):
    """Padding must still encode zero with a prologue active: gelu(0 + bias) is not zero, and
    a padded row or column lands on a contraction axis. Scales are compared exactly, so a
    prologue leaking into padding (which moves the padded blocks' scales off zero) fails."""
    _skip_if_unsupported()
    x, aux, bias = _prologue_operands(rows, cols, prologue)
    got = quantize_mxfp6_fused_dual(x, aux, bias, prologue)
    ref = quantize_mxfp6_dual(mxfp6_apply_prologue_ref(x, aux, bias, prologue))
    _assert_blobs_agree(got, ref, rows, cols)


def test_fused_backward_overflow_safe_path():
    """The backward packer's 64-wide tile gives its column groups their own waves; a group flagged
    there is re-emitted by the thread that emitted it. At x = 8 the GELU derivative is exactly 1
    in fp32, so the packed gradient must be the plain pack of the incoming one, byte for byte."""
    _skip_if_unsupported()
    x = torch.full((256, 256), 8.0, dtype=torch.bfloat16, device="cuda")
    g = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda")
    g[0, :32] = 2.0**124  # a row group on the safe path; flags 32 column groups too
    g[64:96, 100] = 2.0**124  # a column group on the safe path
    g[130, 200] = -3.0e38  # overflows and clamps the stored scale
    g[200, 160:192] = 2.0**121  # below the safe-path threshold, flagged by the plain path's check
    row_p, row_s, col_p, col_s, _ = quantize_mxfp6_fused_dual(x, g, None, MXFP6Prologue.BIAS_GELU_BACKWARD)
    _assert_pack_equal((row_p, row_s), quantize_mxfp6_ref(g), 256, 256)
    _assert_pack_equal((col_p, col_s), quantize_mxfp6_ref(g.t().contiguous()), 256, 256)


@pytest.mark.parametrize("prologue", _GELU_PROLOGUES)
def test_fused_prologue_cutoff_matches_eager(prologue):
    """Every bf16 input just below the kernel's saturation cutoff packs as eager's exact zero,
    and the nearest one above it does not."""
    _skip_if_unsupported()
    lo, hi = -16.0, 0.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _GELU_BETA * (mid + _GELU_KAPPA * mid**3) < _GELU_SATURATE else (lo, mid)
    center = int(torch.tensor(lo, dtype=torch.bfloat16).view(torch.int16).item()) & 0xFFFF
    values = (
        torch.arange(center - 128, center + 128, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
        .float()
        .sort()
        .values
    )
    inner = _GELU_BETA * (values + _GELU_KAPPA * values**3)
    below, above = values[inner < _GELU_SATURATE], values[inner >= _GELU_SATURATE]
    assert below.numel() and above.numel()

    cols = 256
    rows = -(-below.numel() // 32) * 32
    x = torch.full((rows, cols), below[-1].item(), dtype=torch.bfloat16, device="cuda")
    x[: below.numel()] = below[:, None].to(device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros(cols, dtype=torch.bfloat16, device="cuda")
    aux = torch.ones_like(x) if prologue == MXFP6Prologue.BIAS_GELU_BACKWARD else None
    assert not torch.count_nonzero(mxfp6_apply_prologue_ref(x, aux, bias, prologue))
    got = quantize_mxfp6_fused_dual(x, aux, bias, prologue)
    assert not torch.count_nonzero(mxfp6_data_region(got[0], rows, cols))

    nearest = torch.full((32, cols), above[0].item(), dtype=torch.bfloat16, device="cuda")
    nearest_aux = torch.ones_like(nearest) if aux is not None else None
    got = quantize_mxfp6_fused_dual(nearest, nearest_aux, bias, prologue)
    assert torch.count_nonzero(mxfp6_data_region(got[0], 32, cols))


@pytest.mark.parametrize("rows,cols", [(256, 256), (288, 320), (4096, 14336)])
@pytest.mark.parametrize("prologue", list(MXFP6Prologue))
def test_fused_packer_col_sum_matches_eager_reduction(rows, cols, prologue):
    _skip_if_unsupported()
    with_bias = prologue != MXFP6Prologue.IDENTITY
    x, aux, bias = _prologue_operands(rows, cols, prologue, with_bias=with_bias)
    *_, partial = quantize_mxfp6_fused_dual(x, aux, bias, prologue, want_col_sum=True)
    assert partial.shape == (mxfp6_col_sum_rows(rows), cols) and partial.dtype == torch.float32
    ref = mxfp6_apply_prologue_ref(x, aux, bias, prologue).float().sum(0)
    torch.testing.assert_close(partial.sum(0), ref, rtol=2e-3, atol=2e-3 * max(1.0, ref.abs().max().item()))


def test_fused_identity_matches_plain_dual():
    _skip_if_unsupported()
    x = torch.randn((512, 1024), dtype=torch.bfloat16, device="cuda")
    got = quantize_mxfp6_fused_dual(x)
    assert got[4].numel() == 0
    ref = quantize_mxfp6_dual(x)
    _assert_pack_equal(got[:2], ref[:2], 512, 1024)
    _assert_pack_equal(got[2:4], ref[2:], 1024, 512)


@pytest.mark.parametrize("prologue", _GELU_PROLOGUES)
@pytest.mark.parametrize("want_col_sum", [False, True])
def test_fused_prologue_fake_matches_real(prologue, want_col_sum):
    _skip_if_unsupported()
    from torch._subclasses.fake_tensor import FakeTensorMode

    x, aux, bias = _prologue_operands(288, 512, prologue)
    real = quantize_mxfp6_fused_dual(x, aux, bias, prologue, want_col_sum)
    with FakeTensorMode() as mode:
        fake = quantize_mxfp6_fused_dual(
            mode.from_tensor(x),
            None if aux is None else mode.from_tensor(aux),
            mode.from_tensor(bias),
            prologue,
            want_col_sum,
        )
    assert [(t.shape, t.dtype) for t in fake] == [(t.shape, t.dtype) for t in real]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the packers are CUDA ops")
def test_fused_prologue_rejects_inconsistent_arguments():
    """Every check here runs before the gfx950 one, so this runs on any GPU."""
    x, aux, bias = _prologue_operands(256, 512, MXFP6Prologue.BIAS_GELU_BACKWARD)
    with pytest.raises(ValueError, match="aux"):
        quantize_mxfp6_fused_dual(x, None, bias, MXFP6Prologue.BIAS_GELU_BACKWARD)
    with pytest.raises(ValueError, match="aux"):
        quantize_mxfp6_fused_dual(x, aux, bias, MXFP6Prologue.BIAS_GELU)
    with pytest.raises(ValueError, match="shape"):
        quantize_mxfp6_fused_dual(x, None, bias[:256], MXFP6Prologue.BIAS_GELU)
    with pytest.raises(TypeError, match="dtype"):
        quantize_mxfp6_fused_dual(x, None, bias.float(), MXFP6Prologue.BIAS_GELU)
    with pytest.raises(ValueError, match="IDENTITY"):
        quantize_mxfp6_fused_dual(x, None, bias, MXFP6Prologue.IDENTITY)
    with pytest.raises(ValueError, match="unknown"):
        quantize_mxfp6_fused_dual(x, None, bias, 7)


@pytest.mark.parametrize("prologue", _GELU_PROLOGUES)
def test_fused_prologue_fake_on_meta(prologue):
    x = torch.empty((288, 512), dtype=torch.bfloat16, device="meta")
    aux = torch.empty_like(x) if prologue == MXFP6Prologue.BIAS_GELU_BACKWARD else None
    bias = torch.empty(512, dtype=torch.bfloat16, device="meta")
    out = torch.ops.primus_turbo.quantize_mxfp6_fused_dual_impl(x, aux, bias, int(prologue), True)
    assert [t.numel() for t in out[:4]] == [*mxfp6_pack_sizes(288, 512), *mxfp6_pack_sizes(512, 288)]
    assert out[4].shape == (mxfp6_col_sum_rows(288), 512) and out[4].dtype == torch.float32


@pytest.mark.parametrize("m,expected", [(32, 4), (256, 4), (288, 8), (4096, 64)])
def test_mxfp6_col_sum_rows(m, expected):
    assert mxfp6_col_sum_rows(m) == expected


@pytest.mark.parametrize("prologue", _GELU_PROLOGUES)
def test_closed_form_gelu_is_no_less_accurate_than_aten(prologue):
    """The kernel's closed-form tanh (2 / (1 + exp(-2u))) is a different rounding of the same
    activation, not a worse one: against an fp64 truth both land at bf16's own noise floor."""
    torch.manual_seed(0)
    x, aux, bias = _prologue_operands(1024, 2048, prologue, device="cpu")
    xa = (x.double() + bias.double()).to(x.dtype).double()
    tanh = torch.tanh(_GELU_BETA * (xa + _GELU_KAPPA * xa**3))
    if prologue == MXFP6Prologue.BIAS_GELU:
        truth = 0.5 * xa * (1.0 + tanh)
    else:
        du = _GELU_BETA * (1.0 + 3.0 * _GELU_KAPPA * xa * xa)
        truth = aux.double() * (0.5 * (1.0 + tanh) + 0.5 * xa * (1.0 - tanh * tanh) * du)

    def snr_db(candidate):
        noise = ((candidate.double() - truth) ** 2).mean()
        return float(10 * torch.log10((truth**2).mean() / noise))

    aten = snr_db(mxfp6_apply_prologue_ref(x, aux, bias, prologue))
    closed = snr_db(_closed_form_prologue(x, aux, bias, prologue))
    assert closed > aten - 0.5, f"closed form {closed:.2f} dB vs ATen {aten:.2f} dB"
