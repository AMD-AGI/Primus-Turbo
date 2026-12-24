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
    check_mxfp6_support,
    mxfp6_data_region,
    mxfp6_pack_sizes,
    quantize_mxfp6_col,
    quantize_mxfp6_dual,
    quantize_mxfp6_row,
)
from tests.pytorch.ref.quantization_ref import (
    MXFP6_HADAMARD32_NORM_BF16,
    MXFP6_HADAMARD32_NORM_FP32,
    dequantize_mxfp6_ref,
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
