###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``quantize_fp8_mxfp4_h16_dual_impl`` and the tensorwise FP8 forward with an MXFP4 H16 backward on a gfx950 GPU.

The op casts an operand to FP8 with a delayed scale and packs its MXFP4 H16 column in one kernel read. Checked here:

  - the fused pack equals the two-kernel route it replaces (``quantize_fp8`` TENSORWISE with ``scale`` and ``amax_out``, then
    ``flydsl_quant_mxfp4_h16_col``) bit for bit, for the codes, the returned ``scale_inv``, the column pack and its scales and the
    amax, with an amax buffer that is already higher, NaN and Inf (a NaN's own code excepted: both casts saturate it, to opposite signs);
  - the paths that are not fused: no scale (the tensor's own), no column pack, no amax;
  - against the convention of the FlyDSL dual quantizer's own delayed update (``scale_inv = amax * fl(1/448)``, which
    ``DelayedScaling``'s ``448 / amax`` is not always bit-equal to): the column pack is bitwise the same, and each convention's
    FP8 codes are exactly ``(x * m)`` saturated to +-448 and rounded to E4M3 for its own float32 multiplier ``m``. The two sets
    of codes then differ only where the multipliers do and only to the adjacent code; at an amax of 168 (``448 / 168`` is not
    exact, and many inputs land on a rounding tie) a few of every hundred codes flip;
  - a scale far below the data saturates to +-448 and never produces a NaN code;
  - the whole route, compiled with Inductor (``fullgraph=True``) against eager, bit for bit, over steps that turn the state ready.
"""

import importlib

import pytest
import torch

from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling
from primus_turbo.pytorch.core.delayed_scaling_forward import make_forward_state
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
    ScalingStrategy,
    float4_e2m1fn_x2,
    float8_e4m3,
)
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_impl import (
    quantize_fp8_mxfp4_h16_dual_impl,
)
from primus_turbo.pytorch.ops.quantization import quantize_fp8

GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))
pytestmark = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")

fp8_ops = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp8")

BF16 = torch.bfloat16
F4 = Format.E2M1_X2
FP8_MAX = float(torch.finfo(float8_e4m3).max)
H16 = Float8QuantConfig(strategy=ScalingStrategy.DELAYED, dgrad_format=F4, wgrad_format=F4)
TW = ScalingGranularity.TENSORWISE
SHAPES = [(256, 1024), (512, 3072), (2048, 3072)]


def _data(kind, r, c, seed=0, amp=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(r, c, device="cuda", dtype=torch.float32, generator=g)
    if kind == "heavy":  # Student-t, 3 degrees of freedom, by the ratio of a normal to a chi
        z = torch.randn(3, r, c, device="cuda", dtype=torch.float32, generator=g)
        x = x / (z.pow(2).sum(0) / 3).sqrt()
    elif kind == "outlier":  # a few activation-like outliers
        idx = torch.randint(0, r * c, (max(1, r * c // 100000),), device="cuda", generator=g)
        x.view(-1)[idx] *= 60.0
    return (x * amp).to(BF16)


def _scale_of(x):
    return (torch.tensor(FP8_MAX, device="cuda") / x.float().abs().amax().clamp(min=1e-12)).reshape(())


def _u8(t):
    return t.view(torch.uint8)


def _two_kernel_route(x, scale, amax):
    """What the route did before the fused op: the existing cast with ``scale`` and ``amax_out``, then the column packer."""
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    q, si = quantize_fp8(x, float8_e4m3, TW, scale=scale, amax_out=amax)
    col, col_s = h16.flydsl_quant_mxfp4_h16_col(x, float4_e2m1fn_x2)
    return q, si, col.view(torch.uint8), col_s.view(torch.uint8)


# ── the fused pack against the two-kernel route ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["gauss", "heavy", "outlier"])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_fused_pack_equals_the_two_kernel_route_bit_for_bit(shape, kind):
    r, c = shape
    x = _data(kind, r, c, seed=1)
    scale = _scale_of(
        _data(kind, r, c, seed=2, amp=0.8)
    )  # a delayed scale: another tensor's, so some values saturate
    amax_a, amax_b = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
    got = quantize_fp8_mxfp4_h16_dual_impl(x, scale, amax_a, True)
    ref = _two_kernel_route(x, scale, amax_b)
    assert got[0].dtype == float8_e4m3 and got[1].shape == ()
    assert torch.equal(_u8(got[0]), _u8(ref[0])), "FP8 codes"
    assert torch.equal(got[1], ref[1]), "scale_inv"
    assert torch.equal(got[2], ref[2]) and torch.equal(got[3], ref[3]), (
        "MXFP4 column pack and its E8M0 scales"
    )
    assert torch.equal(amax_a, amax_b) and float(amax_a) == float(x.float().abs().amax()), "amax"


@pytest.mark.parametrize("record", [True, False], ids=["amax", "no_amax"])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_folded_launch_equals_the_partials_and_the_three_launches_it_replaced(shape, record):
    """The launch that raises the amax and writes ``scale_inv`` itself against the dual kernel with its per-thread partials folded by
    ``partials.amax()``, ``torch.maximum(out=)`` and ``torch.reciprocal`` (what the op was before the fold): every output bit for bit,
    with an amax that is already higher in one case and a lower one in another."""
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    r, c = shape
    x = _data("outlier", r, c, seed=21)
    scale = _scale_of(_data("gauss", r, c, seed=22, amp=0.8))
    top = float(x.float().abs().amax())
    # the blocks race for the amax: launch each case four times. The max is signed on the abs bit patterns, so a start with the sign bit
    # set (-0.0, a negative float) is raised to the abs-max like a lower non-negative one (an unsigned max would leave it)
    starts = [v for v in (0.0, top / 2, top * 4, -0.0, -top) for _ in range(4)]
    for start in starts:
        amax_a = torch.full((), start, device="cuda")
        amax_b = amax_a.clone()
        q, si, col, col_s = h16.quant_fp8_mxfp4_dual_amax_fold(
            x, float4_e2m1fn_x2, float8_e4m3, scale, amax_a if record else None
        )
        rq, rcol, rcol_s, partials = h16.flydsl_quant_fp8_mxfp4_dual(
            x, float4_e2m1fn_x2, float8_e4m3, scale.reshape(1)
        )
        torch.maximum(amax_b, partials.amax(), out=amax_b)
        assert torch.equal(_u8(q), _u8(rq)), "FP8 codes"
        assert torch.equal(_u8(col), _u8(rcol)) and torch.equal(_u8(col_s), _u8(rcol_s)), "column pack"
        assert si.shape == () and torch.equal(si, torch.reciprocal(scale).reshape(())), "scale_inv"
        if record:
            assert torch.equal(amax_a, amax_b) and float(amax_a) == max(start, top), "amax"
        # no amax given: ``amax_a`` is not passed, so nothing is asserted on it. The launch is then handed ``scale_inv`` itself as its
        # stand-in amax argument, and a stray atomic max would overwrite it: the ``scale_inv`` assertion above covers that.


def test_a_16384_x_3072_launch_finds_a_maximum_planted_in_the_last_block_from_a_zero_amax_every_time():
    """At 16384 x 3072 thousands of blocks race for one amax that starts at 0 as it does after ``step()``, and the
    only element above everything else is the last one (negative, so the abs bits matter), cast with the scale of the data without
    it: eight launches, each checked for the amax, ``scale_inv`` and the codes of the planted element and of its neighbour."""
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    r, c = 16384, 3072
    x = _data("gauss", r, c, seed=31)
    scale = _scale_of(x)
    x[r - 1, c - 1] = -40.0  # about seven times the bulk's abs-max, and exactly representable in bf16
    assert float(x.float().abs().amax()) == 40.0
    for launch in range(8):
        amax = torch.zeros((), device="cuda")
        q, si, _, _ = h16.quant_fp8_mxfp4_dual_amax_fold(x, float4_e2m1fn_x2, float8_e4m3, scale, amax)
        assert float(amax) == 40.0, f"launch {launch}: amax {float(amax)}"
        assert torch.equal(si, torch.reciprocal(scale).reshape(())), f"launch {launch}: scale_inv"
        # the planted element saturates to -448, its neighbour does not
        want = _predicted_codes(x[r - 1 : r, c - 2 : c], scale)
        got = _u8(q)[r - 1 : r, c - 2 : c]
        assert torch.equal(got, want), f"launch {launch}: codes of the last two elements"


def test_the_amax_is_raised_never_lowered_and_nan_and_inf_land_in_it():
    r, c = 512, 1024
    x = _data("gauss", r, c, seed=3)
    scale = _scale_of(x)
    top = float(x.float().abs().amax())
    for start in (0.0, top / 2, top * 4):  # below, and a buffer that is already higher
        amax = torch.full((), start, device="cuda")
        quantize_fp8_mxfp4_h16_dual_impl(x, scale, amax, True)
        assert float(amax) == max(start, top)
    for bad, check in ((float("nan"), torch.isnan), (float("inf"), torch.isinf)):
        y = x.clone()
        y[7, 11] = bad
        amax_a, amax_b = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
        quantize_fp8_mxfp4_h16_dual_impl(y, scale, amax_a, True)
        quantize_fp8(
            y, float8_e4m3, TW, scale=scale, amax_out=amax_b
        )  # the existing cast's amax, for comparison
        assert bool(check(amax_a)), (
            f"a {bad} in x must reach amax so that step() refuses it, got {float(amax_a)}"
        )
        assert torch.equal(amax_a, amax_b) or (torch.isnan(amax_a) and torch.isnan(amax_b))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"])
def test_a_nan_or_inf_in_x_gives_the_same_outputs_as_the_two_kernel_route(bad):
    """``scale_inv``, the column pack, its scales and the amax with one non-finite element: the fused op against the existing cast
    (HIP) and column packer. A NaN or Inf must reach the amax so that ``step()`` refuses it. The FP8 codes are equal everywhere but
    at a NaN itself: both casts saturate it, the HIP one to +448 and the FlyDSL one to -448 (measured), so that one element is
    only required to be a saturated code; Inf and -Inf give the same code in both."""
    r, c = 512, 1024
    x = _data("gauss", r, c, seed=14)
    scale = _scale_of(x)
    x[7, 11] = bad
    amax_a, amax_b = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
    got = quantize_fp8_mxfp4_h16_dual_impl(x, scale, amax_a, True)
    ref = _two_kernel_route(x, scale, amax_b)
    assert torch.equal(got[1], ref[1]), "scale_inv"
    assert torch.equal(got[2], ref[2]), "MXFP4 column pack"
    assert torch.equal(got[3], ref[3]), "MXFP4 column scales"
    assert torch.equal(amax_a, amax_b) or (torch.isnan(amax_a) and torch.isnan(amax_b)), "amax"
    assert not bool(torch.isfinite(amax_a)), "the amax must carry the NaN / Inf"
    codes_got, codes_ref = _u8(got[0]), _u8(ref[0])
    differ = (codes_got != codes_ref).nonzero().tolist()
    assert differ in ([], [[7, 11]]), f"FP8 codes differ away from the non-finite element: {differ[:8]}"
    if differ:
        assert bad != bad, "only a NaN may be coded differently"
        saturated = (0x7E, 0xFE)  # +448, -448
        assert int(codes_got[7, 11]) in saturated and int(codes_ref[7, 11]) in saturated, (
            f"fused code {int(codes_got[7, 11]):#x}, reference code {int(codes_ref[7, 11]):#x}"
        )


def test_the_amax_is_one_view_of_a_state_buffer_and_only_that_view_changes():
    """After ``recipe.step()`` a state's ``scale[i]`` and ``amax[i]`` are 0-d views into the recipe's flat buffers, one 16-byte row
    each; the op writes through the amax view of slot 1 (16 bytes into the buffer) and touches no neighbour or padding."""
    recipe = DelayedScaling()
    state = make_forward_state(recipe, H16, "cuda")
    state.amax[0].fill_(2.0)
    state.amax[1].fill_(3.0)
    recipe.step()  # packs the state: the tensors become views; the amaxes are turned into scales and zeroed
    assert state._ready == (True, True, True)
    for view in (state.amax[1], state.scale[1]):
        assert view.storage_offset() == 4 and view.numel() == 1 and view.untyped_storage().nbytes() == 48
    assert state.amax[1].untyped_storage().data_ptr() == state.amax[0].untyped_storage().data_ptr()
    x = _data("gauss", 256, 1024, seed=4)
    top = float(x.float().abs().amax())
    state.amax[0].fill_(0.5)  # sentinels in the neighbours of slot 1
    state.amax[2].fill_(0.25)

    def rows():  # the first three rows of each flat buffer, padding included
        return [torch.as_strided(v, (12,), (1,), 0).clone() for v in (state.amax[0], state.scale[0])]

    amax_rows, scale_rows = rows()
    assert float(amax_rows[4]) == 0.0 and float(scale_rows[4]) == float(
        torch.tensor(FP8_MAX) / 3
    )  # slot 1 before the call
    quantize_fp8_mxfp4_h16_dual_impl(x, state.scale[1], state.amax[1], True)
    amax_after, scale_after = rows()
    expected = amax_rows.clone()
    expected[4] = top
    assert torch.equal(amax_after, expected), (
        "only amax[1] may change (not its neighbours or the row padding)"
    )
    assert torch.equal(scale_after, scale_rows), "the scale buffer is only read"
    assert float(state.amax[1]) == top


# ── the paths that are not fused ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("shape", SHAPES[:2])
def test_no_scale_is_the_dynamic_cast_and_the_column_packer_and_records_the_amax(shape):
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    r, c = shape
    x = _data("gauss", r, c, seed=5)
    amax = torch.zeros((), device="cuda")
    q, si, col, col_s = quantize_fp8_mxfp4_h16_dual_impl(x, None, amax, True)
    rq, rsi = quantize_fp8(x, float8_e4m3, TW)
    rcol, rcol_s = h16.flydsl_quant_mxfp4_h16_col(x, float4_e2m1fn_x2)
    assert torch.equal(_u8(q), _u8(rq)) and torch.equal(si, rsi)
    assert torch.equal(col, rcol.view(torch.uint8)) and torch.equal(col_s, rcol_s.view(torch.uint8))
    assert float(amax) == float(x.float().abs().amax())
    # no amax: nothing recorded and the same pack
    again = quantize_fp8_mxfp4_h16_dual_impl(x, None, None, True)
    assert all(torch.equal(a, b) for a, b in zip(again, (q, si, col, col_s)))


@pytest.mark.parametrize("scale_given", [True, False])
def test_without_a_column_pack_it_is_the_cast_alone(scale_given):
    x = _data(
        "gauss", 384, 1024, seed=6
    )  # 384 is not a multiple of 256: fine without a pack (128 is the pack's)
    scale = _scale_of(x) if scale_given else None
    amax_a, amax_b = torch.zeros((), device="cuda"), torch.zeros((), device="cuda")
    q, si, col, col_s = quantize_fp8_mxfp4_h16_dual_impl(x, scale, amax_a, False)
    assert col.shape == (0,) and col_s.shape == (0,) and col.dtype == torch.uint8
    rq, rsi = quantize_fp8(x, float8_e4m3, TW, scale=scale, amax_out=amax_b if scale_given else None)
    assert torch.equal(_u8(q), _u8(rq)) and torch.equal(si, rsi)
    assert float(amax_a) == float(x.float().abs().amax())


def _reachable_scales():
    """Every scale ``DelayedScaling`` can hold: ``fl32(448 / amax)`` for each bf16 ``amax`` at or above 1e-12 (21,491 values), the
    scale of any smaller positive amax (the update clamps it to ``fl32(1e-12)``, so ``fl32(448 / fl32(1e-12))``, about 4.48e14), and
    the initial 1.0. No denormal among them (about 1.3e-36 to 4.5e14)."""
    amax = (torch.arange(0x0080, 0x7F80, dtype=torch.int32) << 16).view(torch.float32)
    amax = amax[amax >= 1e-12]
    assert amax.numel() == 21491
    floor = torch.tensor(1e-12, dtype=torch.float32)  # the clamp of DelayedScaling._update, in float32
    scales = torch.cat(
        [
            torch.tensor(FP8_MAX, dtype=torch.float32) / amax,
            (torch.tensor(FP8_MAX) / floor).reshape(1),
            torch.ones(1),
        ]
    )
    assert scales.numel() == 21491 + 2 and not bool(torch.isin(scales[21491], scales[:21491]))
    return scales


def test_the_scale_inv_is_the_reciprocal_the_cast_kernel_writes_for_every_reachable_scale():
    """``scale_inv`` of the op against the host's IEEE ``1 / scale`` and against the cast kernel's (``quantize_fp8``), for each of
    the scales a state can hold, without an amax and with one."""
    scales = _reachable_scales()
    gpu = scales.cuda()
    x = _data("gauss", 128, 256, seed=7)
    amax = torch.zeros((), device="cuda")
    got, ref, got_amax = [], [], []
    for i in range(gpu.numel()):
        scale = gpu[i]
        got.append(quantize_fp8_mxfp4_h16_dual_impl(x, scale, None, True)[1])
        got_amax.append(quantize_fp8_mxfp4_h16_dual_impl(x, scale, amax, True)[1])
        ref.append(quantize_fp8(x, float8_e4m3, TW, scale=scale)[1])
    host = torch.reciprocal(scales)
    got, got_amax, ref = torch.stack(got).cpu(), torch.stack(got_amax).cpu(), torch.stack(ref).cpu()
    for name, t in (("op without amax", got), ("op with amax", got_amax), ("cast kernel", ref)):
        bad = (t.view(torch.int32) != host.view(torch.int32)).nonzero().flatten()
        assert bad.numel() == 0, (
            f"{name}: scale_inv differs from the IEEE 1 / scale for scales {scales[bad[:5]].tolist()}"
        )
    assert float(amax) == float(x.float().abs().amax())


# ── against the convention of the FlyDSL delayed update ───────────────────────────────────────────────────────


def _adjacent(a, b):
    """Whether each pair of E4M3 codes ``a``, ``b`` (uint8) is the same code or neighbours on the E4M3 grid."""

    def rank(t):  # sign-magnitude byte -> integer grid position (+0 and -0 are one)
        mag = (t & 0x7F).to(torch.int32)
        return torch.where((t & 0x80) != 0, -mag, mag)

    return (rank(a) - rank(b)).abs() <= 1


def _native_scale_inv(amax):
    """``scale_inv`` of the dual quantizer's finalize: ``max(amax, 1e-12) * fl(1/448)``, float32."""
    inv448 = torch.tensor(1.0, dtype=torch.float32) / torch.tensor(448.0, dtype=torch.float32)
    return (torch.clamp(amax.float().cpu(), min=1e-12) * inv448).to("cuda")


def _predicted_codes(x, m):
    """The E4M3 codes (uint8) of ``x`` cast with the float32 multiplier ``m``: the product, saturated to +-448, rounded to nearest."""
    return _u8((x.float() * m).clamp(-FP8_MAX, FP8_MAX).to(float8_e4m3))


def _both_conventions(x):
    """Cast ``x`` with ``DelayedScaling``'s scale through the fused op, and with the FlyDSL dual quantizer's own delayed
    convention; check that each convention's codes are the exact prediction of its own float32 multiplier, that the column pack is
    bitwise the same, and that the two sets of codes differ only where the multipliers do and then only to the adjacent code.
    Returns ``(q, nq, scale, mult_native)``."""
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    amax = x.float().abs().amax()
    scale = (torch.tensor(FP8_MAX, device="cuda") / amax.clamp(min=1e-12)).reshape(
        ()
    )  # DelayedScaling's scale
    si_native = _native_scale_inv(amax).reshape(())  # the dual quantizer's, from the same amax
    mult_native = torch.tensor(1.0, device="cuda") / si_native  # what its cast multiplies by

    q, _, col, col_s = quantize_fp8_mxfp4_h16_dual_impl(x, scale, None, True)
    nq, ncol, ncol_s, _ = h16.flydsl_quant_fp8_mxfp4_dual_delayed(
        x, float4_e2m1fn_x2, float8_e4m3, si_native.reshape(1)
    )
    # the MXFP4 column pack does not depend on the FP8 scale: bitwise native's
    assert torch.equal(col, ncol.view(torch.uint8)) and torch.equal(col_s, ncol_s.view(torch.uint8))
    # each convention's codes are exactly what its own multiplier gives: the flips are a prediction, not a bound
    assert torch.equal(_u8(q), _predicted_codes(x, scale)), (
        "DelayedScaling's codes differ from (x * scale) -> E4M3"
    )
    assert torch.equal(_u8(nq), _predicted_codes(x, mult_native)), (
        "the native codes differ from (x / scale_inv) -> E4M3"
    )
    differ = _u8(q) != _u8(nq)
    if bool(scale == mult_native):
        assert not bool(differ.any()), "equal cast multipliers must give equal codes"
    assert bool(_adjacent(_u8(q), _u8(nq)).all())
    return q, nq, scale, mult_native


@pytest.mark.parametrize("kind", ["gauss", "heavy", "outlier"])
@pytest.mark.parametrize("amp", [1.0, 0.37, 11.3])
def test_against_the_flydsl_delayed_convention_the_column_pack_is_bitwise_and_the_codes_are_the_prediction_of_each_multiplier(
    kind, amp, record_property
):
    r, c = 2048, 3072
    x = _data(kind, r, c, seed=11, amp=amp)
    q, nq, scale, mult_native = _both_conventions(x)
    # INFO, not a gate: how many codes the conventions disagree on (about 1e-5 off the tie classes of amax, up to a few 1e-2 in them)
    record_property("flipped_fraction", float((_u8(q) != _u8(nq)).sum()) / (r * c))
    record_property("multipliers_equal", bool(scale == mult_native))


def test_at_an_amax_of_168_about_three_percent_of_the_codes_flip_all_to_the_adjacent_code():
    """448 / 168 = 8/3 is not exact: the cast multiplier of DelayedScaling (``fl(448 / 168)``) is a hair above 8/3 and the native
    one (``1 / (168 * fl(1/448))``) a hair below, and a bf16 input whose mantissa is 3 * {46, ..., 84} times 2^e then lands
    exactly on an E4M3 tie, which the first rounds to even and the second always toward zero: one input in 32 for a uniform
    mantissa, and about the same on a normal bulk (the CPU model of the review gave 1 in 30)."""
    r, c = 2048, 3072
    x = _data("gauss", r, c, seed=13)
    x[0, 0] = 168.0  # exactly representable in bf16; the abs-max of x
    assert float(x.float().abs().amax()) == 168.0
    q, nq, scale, mult_native = _both_conventions(x)
    assert not bool(scale == mult_native), "the two conventions' multipliers must differ at an amax of 168"
    frac = float((_u8(q) != _u8(nq)).sum()) / (r * c)
    assert 0.025 < frac < 0.04, f"flipped fraction {frac:.4f}, expected about 0.033"


def test_a_cast_multiplier_that_differs_changes_at_most_the_adjacent_code():
    """Hand-picked abs-max values, found on the host, whose two conventions give different float32 multipliers (and some that
    give equal ones): the codes must follow, and the neighbour rule must hold with outliers that put values on rounding ties."""
    amaxes = torch.arange(0x3F80, 0x4100, 3, dtype=torch.int32)
    amaxes = (amaxes << 16).view(torch.float32)  # bf16 values in [1, 2.01]
    inv448 = torch.tensor(1.0, dtype=torch.float32) / torch.tensor(448.0, dtype=torch.float32)
    one = torch.tensor(1.0, dtype=torch.float32)
    si_n = amaxes * inv448
    mult_n = one / si_n
    scale = torch.tensor(FP8_MAX, dtype=torch.float32) / amaxes
    equal = mult_n == scale
    assert bool(equal.any()) and bool((~equal).any()), "the picked range must hold both kinds"
    g = torch.Generator(device="cuda").manual_seed(5)
    n_checked = {True: 0, False: 0}
    for i in torch.cat([equal.nonzero()[:3, 0], (~equal).nonzero()[:6, 0]]).tolist():
        a = float(amaxes[i])
        x = (torch.rand(512, 1024, device="cuda", generator=g) * 2 - 1) * a
        x[0, 0] = a  # the abs-max is exactly a
        x = x.to(BF16)
        _, _, sc, mult = _both_conventions(x)
        n_checked[bool(sc == mult)] += 1
    assert n_checked[True] and n_checked[False]


def test_a_scale_far_below_the_data_saturates_and_never_gives_a_nan_code():
    """The scale of a tensor 1000x smaller than the one now cast (a spike far above the stored amax)."""
    x = _data("gauss", 512, 1024, seed=12)
    scale = _scale_of(x / 1000)
    q, si, col, _ = quantize_fp8_mxfp4_h16_dual_impl(x, scale, None, True)
    ref = (x.float() * scale).clamp(-FP8_MAX, FP8_MAX).to(float8_e4m3)
    assert torch.isfinite(q.float()).all() and torch.equal(_u8(q), _u8(ref))
    assert float(q.float().abs().max()) == FP8_MAX


# ── the route, compiled ───────────────────────────────────────────────────────────────────────────────────────


def _route_run(fn, steps=4, m=300, n=512, k=1024):
    recipe = DelayedScaling()
    state = make_forward_state(recipe, H16, "cuda")
    seen = []
    for step in range(steps):
        g = torch.Generator(device="cuda").manual_seed(step)
        x = (torch.randn(m, k, device="cuda", dtype=BF16, generator=g) * (1 + step)).requires_grad_()
        w = (torch.randn(n, k, device="cuda", dtype=BF16, generator=g) * 0.05).requires_grad_()
        grad = torch.randn(m, n, device="cuda", dtype=BF16, generator=g)
        out = fn(x, w, trans_b=True, config=H16, scaling_state=state)
        out.backward(grad)
        seen += [out.detach().clone(), x.grad.clone(), w.grad.clone(), torch.stack(list(state.amax))]
        recipe.step()
        seen.append(torch.stack(list(state.scale)))
    return seen, state


def test_the_compiled_route_equals_the_eager_one_bit_for_bit_over_steps_that_ready_the_state():
    torch._dynamo.reset()
    eager, _ = _route_run(fp8_ops.gemm_fp8)
    compiled, state = _route_run(torch.compile(fp8_ops.gemm_fp8, fullgraph=True))
    assert len(eager) == len(compiled)
    for i, (u, v) in enumerate(zip(eager, compiled)):
        assert torch.equal(u, v), f"item {i} differs between eager and compiled"
    assert state.ready


def test_the_fused_route_equals_the_two_kernel_route_through_gemm_fp8(monkeypatch):
    """The whole forward and the gradients with the fused pack against the same call with the op replaced by the two kernels."""
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    fused, _ = _route_run(fp8_ops.gemm_fp8)
    real = fp8_ops.quantize_fp8_mxfp4_h16_dual_impl

    def two_kernel(x, scale, amax, pack_col):
        if scale is None or not pack_col:
            return real(x, scale, amax, pack_col)
        q, si = quantize_fp8(x, float8_e4m3, TW, scale=scale, amax_out=amax)
        col, col_s = h16.flydsl_quant_mxfp4_h16_col(x, float4_e2m1fn_x2)
        return q, si, col.view(torch.uint8), col_s.view(torch.uint8)

    monkeypatch.setattr(fp8_ops, "quantize_fp8_mxfp4_h16_dual_impl", two_kernel)
    ref, _ = _route_run(fp8_ops.gemm_fp8)
    assert len(fused) == len(ref)
    for i, (u, v) in enumerate(zip(fused, ref)):
        assert torch.equal(u, v), f"item {i} differs between the fused and the two-kernel route"
