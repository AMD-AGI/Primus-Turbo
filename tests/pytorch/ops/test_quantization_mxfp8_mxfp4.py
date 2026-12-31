###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``quantize_fp8_with_fp4_trans``: one-read MXFP8 row-wise + MXFP4 col-wise quantization.

The contract is byte equality with the two public calls it replaces
(``tests.pytorch.ref.quantization_ref.quantize_fp8_with_fp4_trans_ref``), pad included.
"""

import pytest
import torch

from primus_turbo.pytorch.core.low_precision import (
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp4_support,
    check_mxfp8_support,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.ops.quantization import (
    dequantize_fp4,
    quantize_fp8_with_fp4_trans,
    quantize_fp8_with_trans,
    set_sr_seed,
)
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    _det_seed,
    check_determinism,
)
from tests.pytorch.ref.quantization_ref import quantize_fp8_with_fp4_trans_ref

MX = ScalingGranularity.MX_BLOCKWISE
# MX formats use the OCP FP8 types. ``float8_e4m3`` is the device's type (FNUZ on gfx942), so the tests
# that need no gfx950 (CPU, meta and fake tensors) name the MX type directly.
MX_E4M3 = torch.float8_e4m3fn


def _require_gfx950():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    for check in (check_mxfp8_support, check_mxfp4_support):
        ok, reason = check()
        if not ok:
            pytest.skip(reason)


def _data(shape, seed=0, dtype=torch.bfloat16):
    """Random data whose 32-blocks span many binades, so the scales are not all alike."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    r, c = shape
    x = torch.randn(shape, device="cuda", generator=g, dtype=torch.float32)
    exp = torch.randint(-8, 9, (r, c // 32), device="cuda", generator=g).repeat_interleave(32, dim=1)
    return (x * torch.exp2(exp.float())).to(dtype).contiguous()


def _assert_bytes_equal(actual, expected, what=""):
    assert len(actual) == len(expected) == 4
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert a.dtype == e.dtype, f"{what} tensor {i}: dtype {a.dtype} vs {e.dtype}"
        assert a.shape == e.shape, f"{what} tensor {i}: shape {tuple(a.shape)} vs {tuple(e.shape)}"
        assert torch.equal(a.contiguous().view(torch.uint8), e.contiguous().view(torch.uint8)), (
            f"{what} tensor {i} differs"
        )


def _fused(x, dt, r8, r4, m):
    return quantize_fp8_with_fp4_trans(
        x, dt, MX, block_size=32, scaling_recipe=r8, scaling_recipe_for_trans=r4, scale_rounding_mode=m
    )


ROW_RECIPES = [ScalingRecipe(), ScalingRecipe(use_2d_block=True)]
ROW_IDS = ["r1d", "r2d"]
COL_RECIPES = [ScalingRecipe(), ScalingRecipe(use_rht=True), ScalingRecipe(use_2d_block=True)]
COL_IDS = ["c1d", "crht", "c2d"]
FP8 = [float8_e4m3, float8_e5m2]
FP8_IDS = ["e4m3", "e5m2"]

# (64, 64): both dims one tile; (128, 128); (192, 320): R % 128 != 0 and C % 256 != 0 (pad on both axes).
SMALL_SHAPES = [(64, 64), (128, 128), (192, 320), (256, 3072), (3072, 256)]
BIG_SHAPES = [(4608, 3072), (1536, 8960), (8960, 1536), (8192, 15360)]


@pytest.mark.parametrize("shape", SMALL_SHAPES + BIG_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("r4", COL_RECIPES, ids=COL_IDS)
@pytest.mark.parametrize("r8", ROW_RECIPES, ids=ROW_IDS)
@pytest.mark.parametrize("dt", FP8, ids=FP8_IDS)
@pytest.mark.parametrize("m", [0, 1, 2])
def test_matches_reference(shape, r4, r8, dt, m):
    """t1: bit-identical to the HIP MXFP8 row quantizer plus the FP4 dual's column half."""
    _require_gfx950()
    x = _data(shape, seed=1)
    _assert_bytes_equal(_fused(x, dt, r8, r4, m), quantize_fp8_with_fp4_trans_ref(x, dt, r8, r4, m))


@pytest.mark.parametrize("shape", [(64, 64), (192, 320), (256, 3072)], ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("r4", COL_RECIPES, ids=COL_IDS)
@pytest.mark.parametrize("r8", ROW_RECIPES, ids=ROW_IDS)
def test_secondary_oracles(shape, r4, r8):
    """t2: the rows equal the row half of the FlyDSL/HIP MXFP8 dual, the columns the FP4 dual's column half.

    The row equality with ``quantize_fp8_with_trans`` holds only away from E8M0 byte 0 (amax below about
    2^-118): there the FlyDSL MXFP8 dual casts to real codes and the HIP row quantizer to zeros. ``_data`` never reaches it."""
    _require_gfx950()
    pytest.importorskip("flydsl")
    from primus_turbo.common.flydsl.quantization.mxfp4_quant_kernel import flydsl_dual_quant

    x = _data(shape, seed=2)
    out = _fused(x, float8_e4m3, r8, r4, 0)
    x8, s8, _, _ = quantize_fp8_with_trans(
        x, float8_e4m3, MX, block_size=32, scaling_recipe=r8, scaling_recipe_for_trans=r8
    )
    _assert_bytes_equal(out[:2] + out[:2], (x8, s8, x8, s8), "rows vs quantize_fp8_with_trans")
    _, _, c4, sc4 = flydsl_dual_quant(
        x, torch.float4_e2m1fn_x2, False, r4.use_rht, row_2d=False, col_2d=r4.use_2d_block
    )
    _assert_bytes_equal(out[2:] + out[2:], (c4, sc4, c4, sc4), "columns vs flydsl_dual_quant")


ELIGIBLE_SHAPES = [(64, 64), (192, 320), (256, 3072), (1536, 8960)]


def _spy(monkeypatch):
    """Count the calls of the one-read kernel entry (the op looks it up by name at call time)."""
    from primus_turbo.pytorch.ops.quantization.dispatch import api as impl

    calls = []
    orig = impl._mxfp8_mxfp4_dual_fused

    def spy(*args, **kwargs):
        calls.append(args[0].shape)
        return orig(*args, **kwargs)

    monkeypatch.setattr(impl, "_mxfp8_mxfp4_dual_fused", spy)
    return calls


@pytest.mark.parametrize("shape", ELIGIBLE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_fused_path_taken(shape, monkeypatch):
    """t3: eligible inputs run the one-read kernel."""
    _require_gfx950()
    calls = _spy(monkeypatch)
    _fused(_data(shape, seed=5), float8_e4m3, ScalingRecipe(), ScalingRecipe(use_rht=True), 0)
    assert calls == [torch.Size(shape)]


@pytest.mark.parametrize(
    "shape,dtype,r8,r4",
    [
        ((100, 96), torch.bfloat16, ScalingRecipe(), ScalingRecipe()),
        ((64, 96), torch.bfloat16, ScalingRecipe(), ScalingRecipe()),
        ((64, 64), torch.float16, ScalingRecipe(), ScalingRecipe()),
        ((64, 64), torch.bfloat16, ScalingRecipe(shuffle_scale=True), ScalingRecipe()),
        ((64, 64), torch.bfloat16, ScalingRecipe(), ScalingRecipe(shuffle_out=True)),
    ],
    ids=["R%64", "C%64", "fp16", "row_shuffle", "col_shuffle"],
)
def test_fused_path_not_taken(shape, dtype, r8, r4, monkeypatch):
    """t3: ineligible inputs never reach the one-read kernel."""
    _require_gfx950()
    calls = _spy(monkeypatch)
    _fused(_data(shape, seed=5, dtype=dtype), float8_e4m3, r8, r4, 0)
    assert calls == []


@pytest.mark.parametrize("shape", ELIGIBLE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("r4", COL_RECIPES, ids=COL_IDS)
@pytest.mark.parametrize("r8", ROW_RECIPES, ids=ROW_IDS)
def test_forced_fallback_equals_fused(shape, r4, r8, monkeypatch):
    """t4: correctness does not depend on the kernel: with eligibility patched off the bytes are the same."""
    _require_gfx950()
    from primus_turbo.pytorch.ops.quantization.dispatch import api as impl

    x = _data(shape, seed=6)
    fused = _fused(x, float8_e4m3, r8, r4, 1)
    monkeypatch.setattr(impl, "_mxfp8_mxfp4_dual_unfused_reason", lambda *a, **k: "forced by the test")
    calls = _spy(monkeypatch)
    _assert_bytes_equal(fused, _fused(x, float8_e4m3, r8, r4, 1), "fused vs forced fallback")
    assert calls == []  # the fallback ran, not the one-read kernel


def _edge_input():
    """[64, 768] bf16: block (r, b) has amax 2^k * (1 + j/128) for every bf16 mantissa j (so each side of the
    round-up bump of both fp8 formats), k over the exponent range, down to the blocks whose E8M0 byte is 0;
    the rest of a block is random and smaller."""
    ks = [-135, -126, -120, -118, -117, -116, -100, -10, 0, 10, 100, 126]
    g = torch.Generator().manual_seed(11)
    blocks = [(k, j) for k in ks for j in range(128)]  # 1536 blocks
    rows, nb = 64, 24
    assert len(blocks) == rows * nb
    x = torch.randn(rows, nb * 32, generator=g)
    for idx, (k, j) in enumerate(blocks):
        r, b = divmod(idx, nb)
        amax = (1.0 + j / 128.0) * 2.0**k
        blk = x[r, b * 32 : (b + 1) * 32]
        blk.mul_(amax * 0.5 / blk.abs().max())
        blk[int(torch.randint(0, 32, (1,), generator=g))] = amax * (1 if idx % 3 else -1)
    return x.to(torch.bfloat16).contiguous()


def _special_inputs():
    z = torch.zeros(64, 320)
    yield "zeros", z.clone()
    c = z.clone()
    c[:, 32:64] = 1.0
    c[:, 64:96] = -3.0
    c[0, :32] = -0.0
    yield "constant_blocks_and_neg_zero", c
    sub = torch.zeros(64, 320)
    sub[:, :160] = torch.randn(64, 160) * 2.0**-130  # bf16 subnormals (< 2**-126)
    sub[:, 160:] = torch.randn(64, 160) * 2.0**-120
    yield "bf16_subnormals", sub
    big = torch.randn(64, 320) * 1e-30
    big[:, 32:64] = (torch.randn(64, 32) * 1e38).clamp(
        -3.3e38, 3.3e38
    )  # a huge block next to tiny ones, finite in bf16
    big[:, 96:128] = 3.3895e38  # bf16 max neighbourhood (non-finite inputs are outside the contract)
    yield "huge_next_to_tiny", big
    sat = torch.randn(64, 320)
    sat[:, ::32] = 1.9921875 * 2.0**8  # the largest mantissa before the exponent bump
    yield "saturating", sat


@pytest.mark.parametrize("r4", [ScalingRecipe(), ScalingRecipe(use_rht=True)], ids=["c1d", "crht"])
@pytest.mark.parametrize("r8", ROW_RECIPES, ids=ROW_IDS)
@pytest.mark.parametrize("dt", FP8, ids=FP8_IDS)
def test_value_edge_cases(dt, r8, r4):
    """t6: round-up boundaries of both fp8 formats over the exponent range, zeros, subnormals, extremes."""
    _require_gfx950()
    cases = [("round_up_sweep", _edge_input())] + [(n, t.to(torch.bfloat16)) for n, t in _special_inputs()]
    for name, x in cases:
        x = x.cuda().contiguous()
        _assert_bytes_equal(
            _fused(x, dt, r8, r4, 0), quantize_fp8_with_fp4_trans_ref(x, dt, r8, r4, 0), f"{name} {dt}"
        )


@pytest.mark.deterministic
@pytest.mark.parametrize("shape", [(1536, 2048), (192, 320)], ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("r4", COL_RECIPES, ids=COL_IDS)
@pytest.mark.parametrize("r8", ROW_RECIPES, ids=ROW_IDS)
def test_det_quantize_fp8_with_fp4_trans(request, det_seed, r8, r4, shape):
    """t10: repeated calls give identical bytes, with the allocator's free blocks filled with a per-run
    sentinel, so a pad byte or scale the kernel does not write shows up as a difference."""
    _require_gfx950()
    x = _data(shape, seed=det_seed)

    def run_once(mid):
        out = _fused(x, float8_e4m3, r8, r4, 2)
        return {name: t.view(torch.uint8) for name, t in zip(("q8", "s8", "q4", "s4"), out)}

    check_determinism(request.node.nodeid, run_once)


def _free_gib():
    import gc

    gc.collect()
    torch.cuda.empty_cache()  # this process's cached blocks (earlier tests on the same worker) count as free
    return torch.cuda.mem_get_info()[0] / 2**30


def _check_against_row_slices(x, out, slice_rows, r8, r4):
    """``out`` (a call on all of ``x``) equals the reference on each 128-aligned row slice, laid side by side:
    rows and row scales stack along dim 0, the K-contiguous columns and their scales along dim 1."""
    R = x.shape[0]
    assert R % slice_rows == 0 and slice_rows % 128 == 0
    for i in range(R // slice_rows):
        ref = quantize_fp8_with_fp4_trans_ref(
            x[i * slice_rows : (i + 1) * slice_rows], float8_e4m3, r8, r4, 0
        )
        rows = slice(i * slice_rows, (i + 1) * slice_rows)
        for t, (got, exp) in enumerate(
            (
                (out[0][rows], ref[0]),
                (out[1][rows], ref[1]),
                (out[2][:, rows.start // 2 : rows.stop // 2], ref[2]),
                (out[3][:, rows.start // 32 : rows.stop // 32], ref[3]),
            )
        ):
            assert got.shape == exp.shape and got.dtype == exp.dtype
            assert torch.equal(got.contiguous().view(torch.uint8), exp.contiguous().view(torch.uint8)), (
                f"slice {i} tensor {t} differs"
            )
        del ref


# Shapes past 2**30 elements, where a 32-bit element or byte offset in a kernel overflows.
@pytest.mark.parametrize("shape", [(65536, 17408), (69632, 20480)], ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize(
    "r8,r4", [(ROW_RECIPES[0], COL_RECIPES[1]), (ROW_RECIPES[1], COL_RECIPES[2])], ids=["act", "weight"]
)
def test_large_offset_past_2e30(shape, r8, r4):
    """t7: > 2**30 elements: equal to the reference (HIP rows, FlyDSL/HIP columns, all valid below 2**31)
    and, slice by slice, to the reference on 4096-row slices."""
    _require_gfx950()
    if _free_gib() < 24:
        pytest.skip("needs about 24 GiB free")
    assert shape[0] * shape[1] > 2**30
    x = _data(shape, seed=9)
    out = _fused(x, float8_e4m3, r8, r4, 0)
    ref = quantize_fp8_with_fp4_trans_ref(x, float8_e4m3, r8, r4, 0)
    _assert_bytes_equal(out, ref, "vs reference")
    del ref
    _check_against_row_slices(x, out, 4096, r8, r4)


@pytest.mark.parametrize(
    "shape", [(131072, 16384), (65536, 32768), (69632, 32768)], ids=lambda s: f"{s[0]}x{s[1]}"
)
def test_2e31_elements(shape):
    """t8: 2**31 elements and more (the last shape has 2**31 + 2**27), on the FlyDSL column copy: the oracle is
    the reference on eight row slices (no pad inside), compared region by region with the whole-tensor call."""
    _require_gfx950()
    if _free_gib() < 30:
        pytest.skip("needs about 30 GiB free")
    assert shape[0] * shape[1] >= 2**31
    x = _data(shape, seed=10)
    r8, r4 = ScalingRecipe(), ScalingRecipe(use_rht=True)
    out = _fused(x, float8_e4m3, r8, r4, 0)
    _check_against_row_slices(x, out, shape[0] // 8, r8, r4)


def test_hip_column_copy_at_2e31():
    """t9: 2**31 elements on the HIP column copy (an fp16 input, which the FlyDSL dual does not take): equal to
    the reference on eight row slices. The HIP MXFP4 kernels' own 64-bit offsets, shuffled layouts included, are
    tested in test_quantization_int64_index.py."""
    _require_gfx950()
    if _free_gib() < 30:
        pytest.skip("needs about 30 GiB free")
    x = _data((65536, 32768), seed=12, dtype=torch.float16)
    r8, r4 = ScalingRecipe(), ScalingRecipe()
    out = _fused(x, float8_e4m3, r8, r4, 0)
    _check_against_row_slices(x, out, 65536 // 8, r8, r4)


@pytest.mark.parametrize(
    "r4", [ScalingRecipe(use_sr=True), ScalingRecipe(use_sr=True, use_rht=True)], ids=["sr", "sr_rht"]
)
@pytest.mark.parametrize("r8", ROW_RECIPES, ids=ROW_IDS)
def test_stochastic_rounding(r4, r8):
    """t11: SR on the FP4 columns leaves the MXFP8 rows and all scales untouched, follows ``set_sr_seed`` and
    the FlyDSL dual's column cast, and is unbiased."""
    _require_gfx950()
    pytest.importorskip("flydsl")
    from primus_turbo.common.flydsl.quantization.mxfp4_quant_kernel import flydsl_dual_quant

    x = _data((384, 512), seed=12)
    no_sr = ScalingRecipe(use_2d_block=r4.use_2d_block, use_rht=r4.use_rht)
    base = _fused(x, float8_e4m3, r8, no_sr, 0)
    set_sr_seed(1234)
    a = _fused(x, float8_e4m3, r8, r4, 0)
    # (a) rows, row scales and column scales are SR-free
    for i in (0, 1, 3):
        assert torch.equal(a[i].view(torch.uint8), base[i].view(torch.uint8)), f"tensor {i} changed by SR"
    # (b) the same seed reproduces, and the column equals the FlyDSL dual's column half under that seed
    set_sr_seed(1234)
    b = _fused(x, float8_e4m3, r8, r4, 0)
    assert torch.equal(a[2].view(torch.uint8), b[2].view(torch.uint8))
    set_sr_seed(1234)
    _, _, c4, _ = flydsl_dual_quant(
        x, torch.float4_e2m1fn_x2, False, r4.use_rht, col_2d=r4.use_2d_block, col_sr=True
    )
    assert torch.equal(a[2].view(torch.uint8), c4.view(torch.uint8))
    # (c) another seed rounds differently
    set_sr_seed(99)
    d = _fused(x, float8_e4m3, r8, r4, 0)
    assert not torch.equal(a[2].view(torch.uint8), d[2].view(torch.uint8))


def test_stochastic_rounding_unbiased():
    """t11(d): the mean of many SR draws is far closer to the input than one round-to-nearest cast."""
    _require_gfx950()
    x = _data((256, 512), seed=13)
    xt = x.float().t()
    r4 = ScalingRecipe(use_sr=True)
    rn = _fused(x, float8_e4m3, ScalingRecipe(), ScalingRecipe(), 0)

    def deq(o):
        return dequantize_fp4(o[2], torch.float32, MX, block_size=32, axis=1, scale_inv=o[3])

    acc = torch.zeros_like(xt)
    for seed in range(64):
        set_sr_seed(seed)
        acc += deq(_fused(x, float8_e4m3, ScalingRecipe(), r4, 0))
    sr_err = (acc / 64 - xt).abs().mean()
    rn_err = (deq(rn) - xt).abs().mean()
    assert sr_err < 0.5 * rn_err, (float(sr_err), float(rn_err))


def test_custom_op_matches_eager_and_opcheck():
    """t13: the registered custom op (used when tracing) equals the eager path the public function takes, and
    passes ``torch.library.opcheck`` (schema, fake tensors)."""
    _require_gfx950()
    from primus_turbo.pytorch.ops.quantization.dispatch import api as dispatch
    from primus_turbo.pytorch.ops.quantization.fp8_fp4 import quantize_mxfp8_mxfp4_dual_impl

    x = _data((256, 512), seed=15)
    args = (x, float8_e4m3, True, False, False, False, True, False, False, False, 1)
    _assert_bytes_equal(
        quantize_mxfp8_mxfp4_dual_impl(*args), dispatch.quantize_mxfp8_mxfp4_dual(*args), "op"
    )
    torch.library.opcheck(quantize_mxfp8_mxfp4_dual_impl, args)


def test_torch_compile():
    """t14: the op traces under ``torch.compile(fullgraph=True)`` (SR off) and returns the eager bytes."""
    _require_gfx950()
    r8, r4 = ScalingRecipe(use_2d_block=True), ScalingRecipe(use_rht=True)

    @torch.compile(fullgraph=True)
    def f(x):
        return quantize_fp8_with_fp4_trans(
            x, float8_e4m3, MX, block_size=32, scaling_recipe=r8, scaling_recipe_for_trans=r4
        )

    x = _data((256, 1024), seed=14)
    _assert_bytes_equal(f(x), _fused(x, float8_e4m3, r8, r4, 0), "compiled vs eager")


# Shapes the one-read kernel does not take (C % 64 != 0, R % 64 != 0), fp16 and shuffled recipes.
@pytest.mark.parametrize("shape", [(100, 96), (64, 96), (96, 64), (32, 32)], ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_ineligible_shapes(shape, dtype):
    """t5: inputs outside the kernel's contract run the two calls and still equal the reference."""
    _require_gfx950()
    x = _data(shape, seed=3, dtype=dtype)
    r4 = ScalingRecipe(use_rht=True)
    _assert_bytes_equal(
        _fused(x, float8_e4m3, ScalingRecipe(), r4, 0),
        quantize_fp8_with_fp4_trans_ref(x, float8_e4m3, ScalingRecipe(), r4, 0),
    )


@pytest.mark.parametrize(
    "r8,r4",
    [
        (ScalingRecipe(shuffle_scale=True), ScalingRecipe(use_rht=True)),
        (ScalingRecipe(), ScalingRecipe(use_rht=True, shuffle_scale=True, shuffle_out=True)),
        (ScalingRecipe(use_2d_block=True, shuffle_scale=True), ScalingRecipe(shuffle_scale=True)),
    ],
    ids=["row_shuf_scale", "col_shuf_both", "both_shuf"],
)
def test_shuffled_recipes(r8, r4):
    """t5: shuffled recipes (AITER layout) take the two-call route; fake shapes equal the real ones."""
    _require_gfx950()
    x = _data((256, 512), seed=4)
    out = _fused(x, float8_e4m3, r8, r4, 0)
    _assert_bytes_equal(out, quantize_fp8_with_fp4_trans_ref(x, float8_e4m3, r8, r4, 0), "shuffled")
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fx_ = torch.empty(x.shape, dtype=x.dtype, device="cuda")
        fake = _fused(fx_, float8_e4m3, r8, r4, 0)
    for a, e in zip(fake, out):
        assert a.dtype == e.dtype and tuple(a.shape) == tuple(e.shape)


# ---- un-gated: argument validation, fake shapes, import without a GPU ----


def _cpu(shape=(64, 64), dtype=torch.bfloat16):
    return torch.zeros(shape, dtype=dtype)


def test_validation_arguments():
    """t12: bad arguments raise typed exceptions, before any device work (CPU tensors are enough)."""
    ok = dict(block_size=32)
    x = _cpu()
    with pytest.raises(NotImplementedError):
        quantize_fp8_with_fp4_trans(x, MX_E4M3, ScalingGranularity.TENSORWISE, **ok)
    with pytest.raises(ValueError, match="block size"):
        quantize_fp8_with_fp4_trans(x, MX_E4M3, MX, block_size=16)
    with pytest.raises(ValueError, match="block size"):
        quantize_fp8_with_fp4_trans(x, MX_E4M3, MX)
    for bad in (ScalingRecipe(use_rht=True), ScalingRecipe(use_sr=True)):
        with pytest.raises(ValueError, match="use_rht nor use_sr"):
            quantize_fp8_with_fp4_trans(x, MX_E4M3, MX, scaling_recipe=bad, **ok)
    with pytest.raises(ValueError, match="bfloat16 or float16"):
        quantize_fp8_with_fp4_trans(_cpu(dtype=torch.float32), MX_E4M3, MX, **ok)
    with pytest.raises(ValueError, match="2D"):
        quantize_fp8_with_fp4_trans(torch.zeros(2, 64, 64, dtype=torch.bfloat16), MX_E4M3, MX, **ok)
    with pytest.raises(ValueError, match="contiguous"):
        quantize_fp8_with_fp4_trans(torch.zeros(64, 64, dtype=torch.bfloat16).t(), MX_E4M3, MX, **ok)
    with pytest.raises(ValueError, match="divisible by 32"):
        quantize_fp8_with_fp4_trans(_cpu((64, 48)), MX_E4M3, MX, **ok)
    with pytest.raises(ValueError, match="scale_rounding_mode"):
        quantize_fp8_with_fp4_trans(x, MX_E4M3, MX, scale_rounding_mode=3, **ok)
    with pytest.raises(ValueError, match="CUDA tensor"):  # valid in every other respect
        quantize_fp8_with_fp4_trans(x, MX_E4M3, MX, **ok)
    for bad_dt in (torch.float16, torch.float8_e4m3fnuz, torch.int8):
        with pytest.raises(ValueError, match="out_dtype"):
            quantize_fp8_with_fp4_trans(x, bad_dt, MX, **ok)


def test_column_sr_is_refused_under_compile_and_capture(monkeypatch):
    """With use_sr on the column recipe the op draws a host-side seed per call, so it raises while torch.compile
    traces it or a CUDA graph is captured, before any other check or device work."""
    sr = dict(block_size=32, scaling_recipe_for_trans=ScalingRecipe(use_sr=True))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="torch.compile"):
        quantize_fp8_with_fp4_trans(_cpu(), MX_E4M3, MX, **sr)
    monkeypatch.undo()
    if torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            quantize_fp8_with_fp4_trans(_cpu(), MX_E4M3, MX, **sr)
        monkeypatch.undo()
    # without use_sr neither applies: the CPU input gets as far as the device check
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    with pytest.raises(ValueError, match="CUDA tensor"):
        quantize_fp8_with_fp4_trans(_cpu(), MX_E4M3, MX, block_size=32)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_input_on_another_device_is_refused():
    x = torch.zeros((64, 64), dtype=torch.bfloat16, device="cuda:1")
    with torch.cuda.device(0):
        with pytest.raises(ValueError, match="current device"):
            quantize_fp8_with_fp4_trans(x, MX_E4M3, MX, block_size=32)


def test_meta_tensor_shapes():
    """t13b: a plain meta-device tensor takes the registered op (fake kernel), not the eager launch."""
    x = torch.empty((192, 320), dtype=torch.bfloat16, device="meta")
    q8, s8, q4, s4 = quantize_fp8_with_fp4_trans(x, MX_E4M3, MX, block_size=32)
    assert all(o.device.type == "meta" for o in (q8, s8, q4, s4))
    assert tuple(q8.shape) == (192, 384) and tuple(q4.shape) == (320, 128)


@pytest.mark.parametrize(
    "shape,r8,r4",
    [
        ((64, 64), ScalingRecipe(), ScalingRecipe()),
        ((192, 320), ScalingRecipe(use_2d_block=True), ScalingRecipe(use_rht=True)),
        ((100, 96), ScalingRecipe(shuffle_scale=True), ScalingRecipe()),
        ((256, 3072), ScalingRecipe(), ScalingRecipe(shuffle_scale=True, shuffle_out=True)),
    ],
)
def test_fake_shapes(shape, r8, r4):
    """t13: under FakeTensorMode the outputs have the documented shapes and dtypes (no GPU needed)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from primus_turbo.pytorch.ops.quantization.dispatch.api import mxfp8_mxfp4_dual_shapes

    rows, cols = shape
    with FakeTensorMode():
        x = torch.empty(shape, dtype=torch.bfloat16, device="cuda" if torch.cuda.is_available() else "cpu")
        outs = quantize_fp8_with_fp4_trans(
            x, MX_E4M3, MX, block_size=32, scaling_recipe=r8, scaling_recipe_for_trans=r4
        )
    cp, rp = -(-cols // 128) * 128, -(-rows // 128) * 128
    q8, s8, q4, s4 = (tuple(o.shape) for o in outs)
    assert q8 == (rows, cp) and q4 == (cols, rp // 2)
    assert s8 == ((-(-rows // 256) * 256, -(-(cp // 32) // 8) * 8) if r8.shuffle_scale else (rows, cp // 32))
    assert s4 == ((-(-cols // 256) * 256, -(-(rp // 32) // 8) * 8) if r4.shuffle_scale else (cols, rp // 32))
    assert [o.dtype for o in outs] == [
        MX_E4M3,
        torch.float8_e8m0fnu,
        torch.float4_e2m1fn_x2,
        torch.float8_e8m0fnu,
    ]
    assert [tuple(s) for s in mxfp8_mxfp4_dual_shapes(rows, cols, r8.shuffle_scale, r4.shuffle_scale)] == [
        q8,
        s8,
        q4,
        s4,
    ]


def test_public_export():
    """t15: the op is exported from ``primus_turbo.pytorch.ops`` (``import primus_turbo.pytorch`` itself needs a GPU on main)."""
    import primus_turbo.pytorch.ops as ops
    import primus_turbo.pytorch.ops.quantization as q

    assert ops.quantize_fp8_with_fp4_trans is q.quantize_fp8_with_fp4_trans
    assert "quantize_fp8_with_fp4_trans" in q.__all__
