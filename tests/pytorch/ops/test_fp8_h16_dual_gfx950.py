###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``quantize_fp8_mxfp4_h16_dual_impl`` and the tensorwise FP8 forward with an MXFP4 H16 backward on a gfx950 GPU.

The op casts an operand to FP8 with a delayed scale and packs its MXFP4 H16 column in one kernel read. Checked here:

  - the fused pack equals the two-kernel route it replaces (``quantize_fp8`` TENSORWISE with ``scale`` and ``amax_out``, then
    ``flydsl_quant_mxfp4_h16_col``) bit for bit, for the codes, the returned ``scale_inv``, the column pack and its scales and the
    amax, with an amax buffer that is already higher, NaN and Inf;
  - the paths that are not fused: no scale (the tensor's own), no column pack, no amax;
  - against the convention of the FlyDSL dual quantizer's own delayed update (``scale_inv = amax * fl(1/448)``, which
    ``DelayedScaling``'s ``448 / amax`` is not always bit-equal to): the column pack is bitwise the same, and the FP8 codes differ
    only where the two cast multipliers differ, and then only to the adjacent code;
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
FP8_MAX = 448.0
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


def test_the_amax_is_one_view_of_a_state_buffer_and_only_that_view_changes():
    """A state's ``amax[i]`` is a 0-d view of one flat buffer: the op writes through it and touches no neighbour."""
    recipe = DelayedScaling()
    state = make_forward_state(recipe, H16, "cuda")
    x = _data("gauss", 256, 1024, seed=4)
    state.scale[0].fill_(7.0)
    before = [a.clone() for a in state.amax]
    quantize_fp8_mxfp4_h16_dual_impl(x, state.scale[0], state.amax[0], True)
    assert float(state.amax[0]) == float(x.float().abs().amax())
    assert all(torch.equal(a, b) for a, b in zip(state.amax[1:], before[1:]))
    assert float(state.scale[0]) == 7.0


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


def test_the_scale_inv_is_the_reciprocal_the_cast_kernel_writes_for_many_scales():
    x = _data("gauss", 256, 1024, seed=7)
    g = torch.Generator(device="cuda").manual_seed(0)
    for s in (torch.rand(64, device="cuda", generator=g) * 600 + 0.01).tolist() + [448.0, 1.0, 3.3333333]:
        scale = torch.tensor(s, device="cuda", dtype=torch.float32)
        _, si, _, _ = quantize_fp8_mxfp4_h16_dual_impl(x, scale, None, True)
        _, rsi = quantize_fp8(x, float8_e4m3, TW, scale=scale)
        assert torch.equal(si, rsi), s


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


@pytest.mark.parametrize("kind", ["gauss", "heavy", "outlier"])
@pytest.mark.parametrize("amp", [1.0, 0.37, 11.3])
def test_against_the_flydsl_delayed_convention_the_column_pack_is_bitwise_the_codes_differ_only_where_the_scales_do(
    kind, amp
):
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    r, c = 2048, 3072
    x = _data(kind, r, c, seed=11, amp=amp)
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
    differ = _u8(q) != _u8(nq)
    if bool(scale == mult_native):
        assert not bool(differ.any()), "equal cast multipliers must give equal codes"
    # differing codes are neighbours, and rare
    assert bool(_adjacent(_u8(q), _u8(nq)).all())
    assert int(differ.sum()) <= r * c * 1e-4


def test_a_cast_multiplier_that_differs_changes_at_most_the_adjacent_code():
    """Hand-picked abs-max values, found on the host, whose two conventions give different float32 multipliers (and some that
    give equal ones): the codes must follow, and the neighbour rule must hold with outliers that put values on rounding ties."""
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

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
        amax = x.float().abs().amax()
        sc = (torch.tensor(FP8_MAX, device="cuda") / amax).reshape(())
        sin = _native_scale_inv(amax).reshape(())
        q, _, _, _ = quantize_fp8_mxfp4_h16_dual_impl(x, sc, None, True)
        nq, _, _, _ = h16.flydsl_quant_fp8_mxfp4_dual_delayed(
            x, float4_e2m1fn_x2, float8_e4m3, sin.reshape(1)
        )
        same_mult = bool(sc == torch.tensor(1.0, device="cuda") / sin)
        diff = _u8(q) != _u8(nq)
        n_checked[same_mult] += 1
        assert bool(_adjacent(_u8(q), _u8(nq)).all())
        if same_mult:
            assert not bool(diff.any())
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
