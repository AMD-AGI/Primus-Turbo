###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Range-closed pre-quantized planes of a flat weight bucket: the owner pack into plane views, the dgrad re-layout and
the weight tensor that reads the planes (``quantization_fp6_range``, ``MXFP6PrequantizedWeight.from_planes``).

Host only (any machine): the plane table, the byte layout (a pure-torch model of the packers built from
``core.tilescale``'s reference packing: every forward plane of a row range at a 256-row cut is the byte range of the full
pack, a 128-row cut is not, and the range-gathered dgrad packs go back to the full one by the reference re-layout), the
fakes, the operand checks, and the weight tensor built from planes (no copy, ``main_grad``, ``requires_grad``).

gfx950 (skipped elsewhere): the packer's own bytes: for every linear shape of a Flux transformer the pack of a 256-row range of a
weight written into plane views equals, plane by plane and bit by bit, the same rows of the full pack (the MXFP6 planes
C0 / C1 and the forward scale slab; the MXFP4 rows of the W4 format), the dgrad packs of the ranges go back to the full
dgrad pack through the Triton re-layout (and need no re-layout in one range), and ``gemm_fp6`` / ``mlp_fp6`` /
``mlp_proj_fp6`` on a weight built from planes, with ``main_grad`` store and add, are bitwise the bf16 weight and the
gathered weight.
"""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.pytorch.core.tilescale as TS
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_prequant_impl import (
    MXFP6PrequantizedWeight,
)
from primus_turbo.pytorch.kernels.quantization import quantization_fp6_range as rng
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_range import (
    PLANE_FORMATS,
    RANGE_ROWS,
    MXFP6RangePacker,
    _check_range_operands,
    mxfp6_dgrad_relayout,
    mxfp6_dgrad_relayout_reference,
    mxfp6_range_plane_bytes,
    mxfp6_range_plane_views,
    mxfp6_range_unsupported,
    quantize_mxfp6_dual_out,
)
from primus_turbo.triton.quantization.mxfp6_dgrad_relayout import (
    check_cuts,
    dgrad_chunk_rows,
)
from primus_turbo.triton.quantization.mxfp6_dgrad_relayout import ts_b_ilv as kernel_ts_b_ilv

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 packers and GEMMs require gfx950"
)

# Every linear weight shape of a Flux transformer, [N, K]: the fused qkv, the attention out-projections and unfused
# projections, the MLP up- and down-projections, the single block's proj_out (a K that is no power of two), and the single
# block's fused linear1 (the native recipe's shape).
IN_TREE_SHAPES = [
    (9216, 3072),
    (3072, 3072),
    (12288, 3072),
    (3072, 12288),
    (3072, 15360),
    (21504, 3072),
]
SMALL_SHAPES = [(1024, 512), (768, 1024), (512, 256)]  # host-model sizes


def _cut_sets(n: int):
    """Row boundaries a weight is cut at: one range, every 256 rows (the K256-outer order), one chunk and the rest, and
    the cuts a DP-8 shard boundary makes (unequal 256-multiples)."""
    chunks = n // RANGE_ROWS
    sets = {"one": [0, n], "every256": list(range(0, n + 1, RANGE_ROWS))}
    if chunks >= 2:
        sets["first_chunk"] = [0, RANGE_ROWS, n]
    if chunks >= 5:
        a, b = chunks // 5, (7 * chunks) // 10
        sets["mixed"] = sorted({0, a * RANGE_ROWS, b * RANGE_ROWS, n})
    return sets


# ---------------------------------------------------------------------------------------------------------------------
# plane table
# ---------------------------------------------------------------------------------------------------------------------


def test_plane_formats_have_the_densities_of_their_codes_and_slabs():
    # a6w4h16, the A6W4 recipe's weight, is the second format (tests/pytorch/ops/test_mxfp6_a6w4_planes.py)
    assert list(PLANE_FORMATS) == ["a6w6", "a6w4h16"]
    a6w6 = PLANE_FORMATS["a6w6"]
    assert dict(a6w6.density) == {"c0": 2, "c1": 4, "rs": 32, "cc": 2, "cs": 32}
    assert a6w6.bytes_per_element == pytest.approx(1.3125)
    assert a6w6.fwd_planes == ("c0", "c1", "rs") and a6w6.dgrad_planes == ("cc", "cs")
    assert (a6w6.row_layout, a6w6.col_layout) == ("ts_b", "fp4_b")


def test_plane_bytes_and_views():
    nel = 4 * RANGE_ROWS * 3072
    sizes = mxfp6_range_plane_bytes("a6w6", nel)
    assert sizes == {"c0": nel // 2, "c1": nel // 4, "rs": nel // 32, "cc": nel // 2, "cs": nel // 32}
    assert sum(sizes.values()) == nel * 1.3125
    planes = {name: torch.arange(size, dtype=torch.int64) for name, size in sizes.items()}
    views = mxfp6_range_plane_views(planes, "a6w6", RANGE_ROWS * 3072, 2 * RANGE_ROWS * 3072)
    off, ln = RANGE_ROWS * 3072, 2 * RANGE_ROWS * 3072
    assert views["c0"][0] == off // 2 and views["c0"].numel() == ln // 2
    assert views["c1"][0] == off // 4 and views["cs"][0] == off // 32 and views["cs"].numel() == ln // 32
    with pytest.raises(ValueError, match="whole bytes"):
        mxfp6_range_plane_bytes("a6w6", 31)
    with pytest.raises(ValueError, match="whole bytes of plane"):
        mxfp6_range_plane_views(planes, "a6w6", 3, 64)
    with pytest.raises(ValueError, match="plane format must be one of"):
        mxfp6_range_plane_bytes("a6w4", 64)


def test_range_unsupported():
    assert mxfp6_range_unsupported(256, 3072) is None
    assert "multiples of 256" in mxfp6_range_unsupported(128, 3072)
    assert "multiples of 256" in mxfp6_range_unsupported(256, 3000)
    assert "multiples of 256" in mxfp6_range_unsupported(0, 3072)


# ---------------------------------------------------------------------------------------------------------------------
# the layout, on a pure-torch model of the packers (core.tilescale's reference packing)
# ---------------------------------------------------------------------------------------------------------------------


def _random_parts(n: int, k: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return dict(
        codes6=torch.randint(0, 64, (n, k), dtype=torch.uint8, generator=g),
        row_sc=torch.randint(100, 140, (n, k // 32), dtype=torch.uint8, generator=g),
        codes4_t=torch.randint(0, 16, (k, n), dtype=torch.uint8, generator=g),
        col_sc=torch.randint(100, 140, (k, n // 32), dtype=torch.uint8, generator=g),
    )


@pytest.mark.parametrize("k", [256, 512, 3072, 12288, 15360])
@pytest.mark.parametrize("ra", [256, 512, 1792])
def test_forward_scale_slab_translates_by_whole_256_row_cuts(k, ra):
    """The role-B slab of rows ``[ra, ra + R)`` is the slab of rows ``[0, R)`` shifted by ``ra * k / 32`` bytes: the
    256-row tiles are outermost."""
    rows = torch.arange(0, 1024).view(-1, 1)
    blk = torch.arange(k // 32).view(1, -1)
    base = TS.ts_scale_byte(rows, blk, is_b=True, K=k)
    shifted = TS.ts_scale_byte(rows + ra, blk, is_b=True, K=k)
    assert torch.equal(shifted, base + ra * k // 32)
    assert (
        int(base.min()) == 0 and int(base.max()) == 1024 * k // 32 - 1
    )  # a permutation of the 1024-row slab


@pytest.mark.parametrize("k", [512, 3072])
def test_forward_scale_slab_is_not_closed_at_128_rows(k):
    """The negative control: at 128 rows the two 64-row groups of a tile interleave across halves, so a 128-row cut
    cuts the slab's byte ranges of the tile it splits."""
    rows = torch.arange(0, 256).view(-1, 1)
    blk = torch.arange(k // 32).view(1, -1)
    base = TS.ts_scale_byte(rows, blk, is_b=True, K=k)
    shifted = TS.ts_scale_byte(rows + 128, blk, is_b=True, K=k)
    assert not torch.equal(shifted, base + 128 * k // 32)


@pytest.mark.parametrize("n,k", SMALL_SHAPES)
def test_model_forward_planes_of_a_256_row_range_are_the_full_packs_byte_ranges(n, k):
    parts = _random_parts(n, k)
    full_row = TS.pack_fp6_codes(parts["codes6"])
    full_row_s = TS.pack_scales(parts["row_sc"], is_b=True, ilv=0)
    full_r4 = TS.pack_fp4_codes(parts["codes6"] & 15)
    for cuts in _cut_sets(n).values():
        for ra, rb in zip(cuts, cuts[1:]):
            r = rb - ra
            part = TS.pack_fp6_codes(parts["codes6"][ra:rb])
            assert torch.equal(part[: r * k // 2], full_row[ra * k // 2 : rb * k // 2])  # C0
            assert torch.equal(
                part[r * k // 2 :], full_row[n * k // 2 + ra * k // 4 : n * k // 2 + rb * k // 4]
            )  # C1
            assert torch.equal(
                TS.pack_scales(parts["row_sc"][ra:rb], is_b=True, ilv=0),
                full_row_s[ra * k // 32 : rb * k // 32],
            )
            assert torch.equal(
                TS.pack_fp4_codes(parts["codes6"][ra:rb] & 15).reshape(-1), full_r4[ra:rb].reshape(-1)
            )  # W4 rows


@pytest.mark.parametrize("n,k", SMALL_SHAPES)
def test_model_a_128_row_range_is_not_a_byte_range_of_the_full_pack(n, k):
    parts = _random_parts(n, k)
    full_row_s = TS.pack_scales(parts["row_sc"], is_b=True, ilv=0)
    part = TS.pack_scales(parts["row_sc"][128:384], is_b=True, ilv=0)
    assert not torch.equal(part, full_row_s[128 * k // 32 : 384 * k // 32])


def _model_dgrad_ranges(parts, n: int, k: int, cuts):
    """The dgrad packs of the ranges, each packed alone, at the byte offsets ``ra*k/2`` and ``ra*k/32`` of the planes."""
    g_q = torch.zeros(n * k // 2, dtype=torch.uint8)
    g_s = torch.zeros(n * k // 32, dtype=torch.uint8)
    for ra, rb in zip(cuts, cuts[1:]):
        g_q[ra * k // 2 : rb * k // 2] = TS.pack_fp4_codes(parts["codes4_t"][:, ra:rb]).reshape(-1)
        g_s[ra * k // 32 : rb * k // 32] = TS.pack_scales(
            parts["col_sc"][:, ra // 32 : rb // 32], is_b=True, ilv=TS.ts_b_ilv(rb - ra)
        )
    return g_q, g_s


@pytest.mark.parametrize("n,k", SMALL_SHAPES + [(3072, 512)])
def test_model_range_gathered_dgrad_packs_go_back_to_the_full_pack(n, k):
    parts = _random_parts(n, k, seed=1)
    full_q = TS.pack_fp4_codes(parts["codes4_t"]).reshape(-1)
    full_s = TS.pack_scales(parts["col_sc"], is_b=True, ilv=TS.ts_b_ilv(n))
    for name, cuts in _cut_sets(n).items():
        g_q, g_s = _model_dgrad_ranges(parts, n, k, cuts)
        col_q, col_s = mxfp6_dgrad_relayout_reference(g_q, g_s, n, k, cuts)
        assert torch.equal(col_q, full_q), name
        assert torch.equal(col_s, full_s), name
        if len(cuts) == 2:  # one range: the gathered planes are the full pack, no re-layout
            assert torch.equal(g_q, full_q) and torch.equal(g_s, full_s)


def test_every_256_rows_is_the_k256_outer_order():
    """Packed in 256-row ranges the dgrad planes are ``[N/256][K][128]`` codes: the K256-outer layout of the weight
    column, whatever the cut set, so the re-layout kernel serves both orders."""
    n, k = 1024, 512
    parts = _random_parts(n, k, seed=2)
    cuts = list(range(0, n + 1, RANGE_ROWS))
    g_q, _ = _model_dgrad_ranges(parts, n, k, cuts)
    want = torch.stack(
        [TS.pack_fp4_codes(parts["codes4_t"][:, c : c + RANGE_ROWS]) for c in range(0, n, RANGE_ROWS)]
    )  # [N/256, K, 128]
    assert want.shape == (n // RANGE_ROWS, k, RANGE_ROWS // 2)
    assert torch.equal(g_q, want.reshape(-1))


def test_chunk_table_rows():
    rows = dgrad_chunk_rows(1024, 512, [0, 256, 1024])
    assert len(rows) == 4
    assert rows[0] == (0, 0, 128, 0, 1, 0)  # the first 256-row range: one chunk, kk 1, interleave 0
    assert rows[1] == (0, 256 * 512 // 2, 384, 256 * 512 // 32, 3, 0)  # the 768-row range
    assert rows[3][0] == 2
    big = dgrad_chunk_rows(2048, 512, [0, 1024, 2048])
    assert big[0][4:] == (4, 4)  # 1024 rows: kk 4 (even, at least 4): interleave 4


def test_the_relayout_kernels_interleave_rule_is_the_cores():
    for k in list(range(1, 4200, 37)) + [256 * kb for kb in range(1, 120)]:
        assert kernel_ts_b_ilv(k) == TS.ts_b_ilv(k), k


@pytest.mark.parametrize(
    "cuts,match",
    [
        ([0, 512], "from 0 to 1024"),
        ([256, 1024], "from 0 to 1024"),
        ([0, 100, 1024], "multiples of 256"),
        ([0, 512, 512, 1024], "multiples of 256"),
        ([0], "from 0 to 1024"),
    ],
)
def test_cuts_are_checked(cuts, match):
    with pytest.raises(ValueError, match=match):
        check_cuts(1024, cuts)


# ---------------------------------------------------------------------------------------------------------------------
# fakes and operand checks
# ---------------------------------------------------------------------------------------------------------------------


def test_fakes():
    with FakeTensorMode():
        x = torch.empty(256, 3072, dtype=torch.bfloat16)
        u8 = lambda m: torch.empty(m, dtype=torch.uint8)  # noqa: E731
        el = 256 * 3072
        assert (
            torch.ops.primus_turbo.quantize_mxfp6_dual_out_impl(
                x, u8(el // 2), u8(el // 4), u8(el // 32), u8(el // 2), u8(el // 32), "ts_b", "fp4_b"
            )
            is None
        )
        assert (
            torch.ops.primus_turbo.mxfp6_dgrad_relayout_impl(
                u8(8), u8(8), u8(8), u8(8), 1024, 512, [0, 256, 1024]
            )
            is None
        )


def _operands(rows=256, k=3072, dtype=torch.bfloat16):
    el = rows * k
    u8 = lambda m: torch.zeros(m, dtype=torch.uint8)  # noqa: E731
    return dict(
        x=torch.zeros(rows, k, dtype=dtype),
        row_c0=u8(el // 2),
        row_c1=u8(el // 4),
        row_s=u8(el // 32),
        col_q=u8(el // 2),
        col_s=u8(el // 32),
        row_layout="ts_b",
        col_layout="fp4_b",
    )


def test_range_operand_checks_accept_the_operands():
    assert _check_range_operands(**_operands()) == (256, 3072)
    assert _check_range_operands(**_operands(rows=1024, k=512, dtype=torch.float16)) == (1024, 512)


@pytest.mark.parametrize(
    "override,exc,match",
    [
        (dict(x=torch.zeros(3072, dtype=torch.bfloat16)), ValueError, "must be 2D"),
        (dict(x=torch.zeros(256, 3072, dtype=torch.float32)), TypeError, "bf16 or fp16"),
        (dict(x=torch.zeros(3072, 256, dtype=torch.bfloat16).t()), ValueError, "contiguous range"),
        (dict(x=torch.zeros(128, 3072, dtype=torch.bfloat16)), ValueError, "multiples of 256"),
        (dict(x=torch.zeros(256, 3000, dtype=torch.bfloat16)), ValueError, "multiples of 256"),
        (dict(row_c1=None), TypeError, "plane 'row_c1' must be a tensor"),
        (dict(row_c0=torch.zeros(10, dtype=torch.uint8)), ValueError, "plane 'row_c0'"),
        (dict(row_c0=torch.zeros(256 * 3072 // 2, dtype=torch.int8)), ValueError, "plane 'row_c0'"),
        (dict(row_c1=torch.zeros(256 * 3072 // 2, dtype=torch.uint8)), ValueError, "plane 'row_c1'"),
        (dict(row_s=torch.zeros(256 * 3072 // 32 + 1, dtype=torch.uint8)), ValueError, "plane 'row_s'"),
        (dict(col_q=torch.zeros((256 * 3072 // 2) * 2, dtype=torch.uint8)[::2]), ValueError, "plane 'col_q'"),
        (dict(col_s=torch.zeros(7, dtype=torch.uint8)), ValueError, "plane 'col_s'"),
        (dict(row_layout="ts_a"), ValueError, "column layout 'fp4_b'"),
        (dict(row_layout="fp4_b"), ValueError, "row layout 'ts_b'"),
        (dict(col_layout="ts_b"), ValueError, "column layout 'fp4_b'"),
    ],
)
def test_range_operand_checks_refuse(override, exc, match):
    ops = _operands()
    ops.update(override)
    with pytest.raises(exc, match=match):
        _check_range_operands(**ops)


def test_range_operand_checks_refuse_a_misaligned_plane():
    ops = _operands()
    ops["row_c0"] = torch.zeros(256 * 3072 // 2 + 1, dtype=torch.uint8)[1:]
    with pytest.raises(ValueError, match="16-byte aligned"):
        _check_range_operands(**ops)


def test_range_operand_checks_refuse_planes_that_share_bytes():
    el = 256 * 3072
    ops = _operands()
    ops["col_q"] = ops["row_c0"]  # two planes in one buffer
    with pytest.raises(ValueError, match="overlap in memory"):
        _check_range_operands(**ops)
    ops = _operands()
    ops["row_s"] = ops["col_s"]
    with pytest.raises(ValueError, match="overlap in memory"):
        _check_range_operands(**ops)
    ops = _operands()
    buf = torch.zeros(el // 2 + 64, dtype=torch.uint8)
    ops["row_c0"], ops["col_q"] = (
        buf[: el // 2],
        buf[64 : 64 + el // 2],
    )  # shifted by 64 bytes: still overlapping
    with pytest.raises(ValueError, match="overlap in memory"):
        _check_range_operands(**ops)
    ops = _operands()
    ops["row_c0"] = ops["x"].view(torch.uint8).flatten()[: el // 2]  # a plane inside the input
    with pytest.raises(ValueError, match="'row_c0' and 'x'|'x' and 'row_c0'"):
        _check_range_operands(**ops)
    ops = _operands()
    buf = torch.zeros(el // 2 + el // 4, dtype=torch.uint8)
    ops["row_c0"], ops["row_c1"] = buf[: el // 2], buf[el // 2 :]  # neighbours that touch but do not overlap
    assert _check_range_operands(**ops) == (256, 3072)


def test_public_pack_refuses_a_wrong_plane_set_before_dispatching():
    planes = {name: torch.zeros(1, dtype=torch.uint8) for name in ("c0", "c1", "rs", "cc")}  # no "cs"
    with pytest.raises(ValueError, match="missing \\['cs'\\]"):
        quantize_mxfp6_dual_out(torch.zeros(256, 3072, dtype=torch.bfloat16), planes, "a6w6")
    planes = {name: torch.zeros(1, dtype=torch.uint8) for name in ("c0", "c1", "rs", "cc", "cs", "r4")}
    with pytest.raises(ValueError, match="unexpected \\['r4'\\]"):
        quantize_mxfp6_dual_out(torch.zeros(256, 3072, dtype=torch.bfloat16), planes, "a6w6")
    with pytest.raises(ValueError, match="plane format must be one of"):
        quantize_mxfp6_dual_out(torch.zeros(256, 3072, dtype=torch.bfloat16), planes, "a4w4h32")


def test_packer_refusals():
    with pytest.raises(ValueError, match="multiples of 256"):
        MXFP6RangePacker(128, 3072, "a6w6", torch.bfloat16, "cuda")
    with pytest.raises(TypeError, match="bf16, fp16 or fp32"):
        MXFP6RangePacker(256, 3072, "a6w6", torch.int8, "cuda")
    with pytest.raises(ValueError, match="plane format must be one of"):
        MXFP6RangePacker(256, 3072, "nope", torch.bfloat16, "cuda")


def test_relayout_operand_checks():
    n, k = 1024, 512
    u8 = lambda m: torch.zeros(m, dtype=torch.uint8)  # noqa: E731
    good = (u8(n * k // 2), u8(n * k // 32), u8(n * k // 2), u8(n * k // 32), n, k)
    rng._check_relayout_operands(*good)
    for i, match in ((0, "g_col_q"), (1, "g_col_s"), (2, "out_col_q"), (3, "out_col_s")):
        bad = list(good)
        bad[i] = u8(16)
        with pytest.raises(ValueError, match=match):
            rng._check_relayout_operands(*bad)
    bad = list(good)
    bad[2] = good[0]
    with pytest.raises(ValueError, match="not in place"):
        rng._check_relayout_operands(*bad)
    buf = u8(2 * n * k // 2)
    bad = list(good)
    bad[0], bad[2] = buf[: n * k // 2], buf[n * k // 4 : n * k // 4 + n * k // 2]  # overlapping at an offset
    with pytest.raises(ValueError, match="not in place"):
        rng._check_relayout_operands(*bad)
    bad = list(good)
    bad[2] = torch.zeros(n * k // 4, dtype=torch.int16)
    with pytest.raises(TypeError, match="uint8"):
        rng._check_relayout_operands(*bad)
    with pytest.raises(ValueError, match="multiples of 256"):
        rng._check_relayout_operands(*good[:4], 1000, 512)


# ---------------------------------------------------------------------------------------------------------------------
# the weight tensor built from planes (host)
# ---------------------------------------------------------------------------------------------------------------------


def _cpu_planes(n=3072, k=3072):
    u8 = lambda m: torch.zeros(m, dtype=torch.uint8)  # noqa: E731
    return u8(n * k // 2), u8(n * k // 4), u8(n * k // 32), u8(n * k // 2), u8(n * k // 32)


def test_from_planes_one_range_reads_the_planes_as_they_are():
    n, k = 3072, 3072
    c0, c1, row_s, col_q, col_s = _cpu_planes(n, k)
    w = MXFP6PrequantizedWeight.from_planes(c0, c1, row_s, col_q, col_s, n, k)
    assert w.shape == (n, k) and w.dtype == torch.bfloat16 and not w.requires_grad
    for held, given in ((w._c0, c0), (w._c1, c1), (w._row_s, row_s), (w._col_q, col_q), (w._col_s, col_s)):
        assert held.data_ptr() == given.data_ptr()  # no copy
    assert w.owned_buffers == ()  # the planes belong to the gather, not the weight
    w.refill_ranges()  # a no-op for one range
    ops = torch.ops.primus_turbo
    row_p, got_row_s, got_col_q, got_col_s = ops.quantize_mxfp6_dual_impl(w, "ts_b", "fp4_b")
    assert row_p._c0 is w._c0 and got_row_s is w._row_s and got_col_q is w._col_q and got_col_s is w._col_s


def test_from_planes_accepts_the_planes_of_any_dtype_and_views_of_larger_buffers():
    n, k = 1024, 512
    flat = torch.zeros(4 * n * k, dtype=torch.uint8)
    off = n * k  # a weight in the middle of a bucket: its slice of every plane
    c0 = flat[off : off + n * k // 2].view(torch.bfloat16)
    c1 = flat[off : off + n * k // 4]
    row_s = flat[off : off + n * k // 32].view(torch.int16)
    col_q = flat[off : off + n * k // 2]
    col_s = flat[off : off + n * k // 32]
    w = MXFP6PrequantizedWeight.from_planes(c0, c1, row_s, col_q, col_s, n, k, dtype=torch.float16)
    assert w.dtype == torch.float16 and w._c0.dtype == torch.uint8 and w._c0.data_ptr() == c0.data_ptr()


def test_from_planes_carries_main_grad_and_requires_grad():
    n, k = 1024, 512
    main_grad = torch.zeros(n, k, dtype=torch.bfloat16)
    w = MXFP6PrequantizedWeight.from_planes(*_cpu_planes(n, k), n, k, requires_grad=True, main_grad=main_grad)
    assert w.requires_grad and w.main_grad is main_grad and w.grad_added_to_main_grad is False
    for alias in (w.detach(), torch.nn.Parameter(w)):  # what a framework wraps it in: the grad buffer follows
        assert type(alias) is MXFP6PrequantizedWeight and alias.main_grad is main_grad
    w.grad_added_to_main_grad = True
    assert w.detach().grad_added_to_main_grad is True
    bare = MXFP6PrequantizedWeight.from_planes(*_cpu_planes(n, k), n, k)
    assert not hasattr(bare, "main_grad") and not hasattr(bare.detach(), "main_grad")


def test_from_planes_weight_refuses_the_gather_refill_and_keeps_its_state_through_flatten():
    n, k = 1024, 512
    w = MXFP6PrequantizedWeight.from_planes(*_cpu_planes(n, k), n, k)
    with pytest.raises(RuntimeError, match="built by from_planes"):
        w.refill(*_cpu_planes(n, k)[2:5])
    names, ctx = w.__tensor_flatten__()
    inner = {name: getattr(w, name) for name in names}
    w2 = MXFP6PrequantizedWeight.__tensor_unflatten__(inner, ctx, w.shape, w.stride())
    assert w2._planes and not w2._ranges_lost and w2.owned_buffers == ()
    w2.refill_ranges()  # one range: nothing to refill, still a no-op
    # a weight in several ranges holds the gathered range packs; a rebuilt one cannot refill, and says so
    w._ranges = (
        (0, 256, n),
        None,
        None,
        None,
    )  # (stands for what from_planes holds: the launch itself needs a GPU)
    names, ctx = w.__tensor_flatten__()
    w3 = MXFP6PrequantizedWeight.__tensor_unflatten__(
        {name: getattr(w, name) for name in names}, ctx, w.shape, w.stride()
    )
    assert (
        w3._planes and w3._ranges is None and w3._ranges_lost and w3.owned_buffers == (w3._col_q, w3._col_s)
    )
    with pytest.raises(RuntimeError, match="no longer holds the gathered range packs"):
        w3.refill_ranges()
    assert w3.detach()._ranges_lost  # and the lost state follows a re-wrap
    gathered = MXFP6PrequantizedWeight(
        *(
            torch.zeros(m, dtype=torch.uint8)
            for m in (n * k // 2, n * k // 4, n * k // 32, n * k // 2, n * k // 32)
        ),
        n,
        k,
        1,
    )
    assert not gathered._planes and gathered.__tensor_flatten__()[1][-1] == 0


def test_the_metadata_guard_does_not_tell_a_cut_weight_from_an_uncut_one():
    """``torch.compile`` guards on ``(n, k, world, dtype, planes)``: the compiled graph does not depend on how many ranges
    a weight was built from, only on whether it holds planes at all, and on its shape, dtype and world."""
    guard = MXFP6PrequantizedWeight.__metadata_guard__
    bf16, fp16 = torch.bfloat16, torch.float16
    gathered, one_range, several, rebuilt = (
        (3072, 3072, 1, bf16, 0),
        *((3072, 3072, 1, bf16, p) for p in (1, 2, 2)),
    )
    assert guard(one_range, several) and guard(several, one_range) and guard(several, rebuilt)
    assert not guard(gathered, one_range) and not guard(one_range, gathered)
    assert not guard(one_range, (1024, 3072, 1, bf16, 1)) and not guard(one_range, (3072, 512, 1, bf16, 1))
    assert not guard(one_range, (3072, 3072, 8, bf16, 1)) and not guard(one_range, (3072, 3072, 1, fp16, 1))
    # the metadata a weight reports is the tuple the guard compares
    n, k = 1024, 512
    w = MXFP6PrequantizedWeight.from_planes(*_cpu_planes(n, k), n, k)
    assert guard(w.__tensor_flatten__()[1], w.__tensor_flatten__()[1])


def test_from_planes_one_range_needs_a_16_byte_aligned_dgrad_codes_plane():
    n, k = 1024, 512
    c0, c1, row_s, _, col_s = _cpu_planes(n, k)
    pad = torch.zeros(n * k // 2 + 64, dtype=torch.uint8)
    col_q = pad[4 : 4 + n * k // 2]  # 4-byte aligned only (the allocation is 64-byte aligned)
    with pytest.raises(ValueError, match="col_q must be 16-byte aligned"):
        MXFP6PrequantizedWeight.from_planes(c0, c1, row_s, col_q, col_s, n, k)


@pytest.mark.parametrize("plane", ["row_s", "col_s"])
def test_from_planes_one_range_needs_16_byte_aligned_scale_slabs(plane):
    """The forward GEMM reads ``row_s`` and, with one range, the dgrad GEMM reads ``col_s`` as they arrive: both are
    refused at an address that is not a multiple of 16 (the allocation is 64-byte aligned, the view 4 bytes in)."""
    n, k = 1024, 512
    c0, c1, row_s, col_q, col_s = _cpu_planes(n, k)
    pad = torch.zeros(n * k // 32 + 64, dtype=torch.uint8)
    shifted = pad[4 : 4 + n * k // 32]
    planes = (c0, c1, shifted if plane == "row_s" else row_s, col_q, shifted if plane == "col_s" else col_s)
    with pytest.raises(ValueError, match=f"{plane} must be 16-byte aligned"):
        MXFP6PrequantizedWeight.from_planes(*planes, n, k)
    # a misaligned row_s is refused for several ranges too (the forward operand is read as it is)
    if plane == "row_s":
        with pytest.raises(ValueError, match="row_s must be 16-byte aligned"):
            MXFP6PrequantizedWeight.from_planes(*planes, n, k, cuts=[0, 256, n])


def test_from_planes_names_a_plane_that_is_no_tensor():
    n, k = 1024, 512
    c0, c1, row_s, col_q, col_s = _cpu_planes(n, k)
    with pytest.raises(ValueError, match="c0 must be a tensor, got list"):
        MXFP6PrequantizedWeight.from_planes([0], c1, row_s, col_q, col_s, n, k)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (
            lambda p: p.__setitem__(0, torch.zeros(7, dtype=torch.uint8)),
            "c0 must be a contiguous 1-D tensor of 262144",
        ),
        (lambda p: p.__setitem__(1, torch.zeros(1024 * 512 // 4 * 2, dtype=torch.uint8)[::2]), "c1 must be"),
        (lambda p: p.__setitem__(2, torch.zeros(1024 * 512 // 32 + 1, dtype=torch.uint8)), "row_s must be"),
        (
            lambda p: p.__setitem__(3, torch.zeros(1024 * 512 // 2 + 1, dtype=torch.uint8)[1:]),
            "col_q must be",
        ),
        (
            lambda p: p.__setitem__(0, torch.zeros(1024 * 512 // 2 + 1, dtype=torch.uint8)[1:]),
            "16-byte aligned",
        ),
        (
            lambda p: p.__setitem__(4, torch.zeros(1024 * 512 // 32, dtype=torch.uint8, device="meta")),
            "one device",
        ),
    ],
)
def test_from_planes_refuses_what_the_gemms_cannot_read(mutate, match):
    planes = list(_cpu_planes(1024, 512))
    mutate(planes)
    with pytest.raises(ValueError, match=match):
        MXFP6PrequantizedWeight.from_planes(*planes, 1024, 512)


def test_from_planes_refuses_unsupported_shapes_and_cuts():
    with pytest.raises(ValueError, match="multiples of 256"):
        MXFP6PrequantizedWeight.from_planes(*_cpu_planes(1024, 512), 1000, 512)
    with pytest.raises(ValueError, match="from 0 to 1024"):
        MXFP6PrequantizedWeight.from_planes(*_cpu_planes(1024, 512), 1024, 512, cuts=[0, 512])
    with pytest.raises(ValueError, match="multiples of 256"):
        MXFP6PrequantizedWeight.from_planes(*_cpu_planes(1024, 512), 1024, 512, cuts=[0, 100, 1024])


# ---------------------------------------------------------------------------------------------------------------------
# gfx950: range closure and the owner pack
# ---------------------------------------------------------------------------------------------------------------------


def _bf16_weight(n, k, seed=0):
    """A weight with a spread of magnitudes: a few outlier rows and columns, zero blocks, and a row of zeros."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32, generator=g) * 0.05
    w[:: max(n // 7, 1)] *= 40.0
    w[:, :: max(k // 5, 1)] *= 25.0
    w[n // 3, : k // 2] = 0.0
    w[n - 1] = 0.0
    return w.to(torch.bfloat16)


def _full_packs(w):
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
        quantize_mxfp6_dual,
    )

    return quantize_mxfp6_dual(w, "ts_b", "fp4_b")


def _pack_ranges(w, cuts, fmt="a6w6", dtype=None):
    """Every range of ``cuts`` packed alone into planes of the whole weight's size (poisoned first), at the offsets of its
    rows, as a bucket's owner ranks write them."""
    n, k = w.shape
    fmt = PLANE_FORMATS[fmt]
    planes = {
        name: torch.full((nbytes,), 0xA5, dtype=torch.uint8, device=w.device)
        for name, nbytes in mxfp6_range_plane_bytes(fmt, n * k).items()
    }
    for ra, rb in zip(cuts, cuts[1:]):
        views = mxfp6_range_plane_views(planes, fmt, ra * k, (rb - ra) * k)
        x = w[ra:rb] if dtype is None else w[ra:rb].to(dtype)
        quantize_mxfp6_dual_out(x, views, fmt)
    return planes


@requires_gfx950
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_s7_0_forward_planes_of_a_256_row_range_are_the_full_packs(n, k):
    """Range closure: pack(W)[256-row range] == pack(W[range]), bitwise, per plane: C0, C1 and the forward scale slab."""
    w = _bf16_weight(n, k)
    row_p, row_s, _, _ = _full_packs(w)
    for name, cuts in _cut_sets(n).items():
        planes = _pack_ranges(w, cuts)
        for ra, rb in zip(cuts, cuts[1:]):
            assert torch.equal(planes["c0"][ra * k // 2 : rb * k // 2], row_p[ra * k // 2 : rb * k // 2]), (
                name,
                ra,
            )
            assert torch.equal(
                planes["c1"][ra * k // 4 : rb * k // 4],
                row_p[n * k // 2 + ra * k // 4 : n * k // 2 + rb * k // 4],
            ), (name, ra)
            assert torch.equal(
                planes["rs"][ra * k // 32 : rb * k // 32], row_s[ra * k // 32 : rb * k // 32]
            ), (name, ra)
        # whole planes: nothing in a plane is left unwritten (the poison would show)
        assert torch.equal(planes["c0"], row_p[: n * k // 2]) and torch.equal(
            planes["c1"], row_p[n * k // 2 :]
        )
        assert torch.equal(planes["rs"], row_s)


@requires_gfx950
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_one_range_dgrad_planes_are_the_full_dgrad_pack(n, k):
    """A weight in one range needs no re-layout: its dgrad planes are the full pack (what a weight inside one shard
    reads straight from the gathered planes)."""
    w = _bf16_weight(n, k, seed=1)
    _, _, col_p, col_s = _full_packs(w)
    planes = _pack_ranges(w, [0, n])
    assert torch.equal(planes["cc"], col_p) and torch.equal(planes["cs"], col_s)


@requires_gfx950
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_dgrad_relayout_of_range_packs_is_the_full_dgrad_pack(n, k):
    """The interim re-layout: the dgrad packs of the ranges, at their byte offsets, go back to today's ``fp4_b`` operand
    bit for bit through the Triton kernel, and through the reference."""
    w = _bf16_weight(n, k, seed=2)
    _, _, col_p, col_s = _full_packs(w)
    for name, cuts in _cut_sets(n).items():
        planes = _pack_ranges(w, cuts)
        out_q = torch.full_like(col_p, 0x5A)
        out_s = torch.full_like(col_s, 0x5A)
        mxfp6_dgrad_relayout(planes["cc"], planes["cs"], out_q, out_s, n, k, cuts)
        assert torch.equal(out_q, col_p), name
        assert torch.equal(out_s, col_s), name
        if name in ("mixed", "first_chunk"):
            ref_q, ref_s = mxfp6_dgrad_relayout_reference(planes["cc"], planes["cs"], n, k, cuts)
            assert torch.equal(ref_q, col_p) and torch.equal(ref_s, col_s), name


@requires_gfx950
@pytest.mark.parametrize("n,k", [(9216, 3072), (3072, 15360)])
def test_gpu_triton_relayout_matches_the_reference_on_random_bytes(n, k):
    g = torch.Generator(device="cuda").manual_seed(7)
    g_q = torch.randint(0, 256, (n * k // 2,), dtype=torch.uint8, device="cuda", generator=g)
    g_s = torch.randint(0, 256, (n * k // 32,), dtype=torch.uint8, device="cuda", generator=g)
    for cuts in (_cut_sets(n)["mixed"], _cut_sets(n)["every256"]):
        ref_q, ref_s = mxfp6_dgrad_relayout_reference(g_q, g_s, n, k, cuts)
        out_q = torch.zeros(n * k // 2, dtype=torch.uint8, device="cuda")
        out_s = torch.zeros(n * k // 32, dtype=torch.uint8, device="cuda")
        mxfp6_dgrad_relayout(g_q, g_s, out_q, out_s, n, k, cuts)
        assert torch.equal(out_q, ref_q) and torch.equal(out_s, ref_s)


@requires_gfx950
@pytest.mark.parametrize("n,k", [(3072, 3072), (12288, 3072)])
def test_gpu_owner_pack_of_an_fp32_master_range_is_the_pack_of_its_bf16_cast(n, k):
    w = _bf16_weight(n, k, seed=4)
    master = w.float() + torch.randn(n, k, device="cuda") * 1e-3  # an fp32 master that is not a bf16 value
    want = _pack_ranges(master.to(torch.bfloat16), [0, n // 3 // 256 * 256, n])
    got = _pack_ranges(master, [0, n // 3 // 256 * 256, n])  # dtype fp32: rounded to bf16 into a stage buffer
    for name in want:
        assert torch.equal(got[name], want[name]), name
    # the packer for a loop: checked once, the stage is its own
    cuts = [0, n // 3 // 256 * 256, n]
    planes = {name: torch.zeros_like(t) for name, t in want.items()}
    packers = {}
    for ra, rb in zip(cuts, cuts[1:]):
        packer = packers.setdefault(rb - ra, MXFP6RangePacker(rb - ra, k, "a6w6", torch.float32, "cuda"))
        packer(master[ra:rb], mxfp6_range_plane_views(planes, "a6w6", ra * k, (rb - ra) * k))
    for name in want:
        assert torch.equal(planes[name], want[name]), name
    with pytest.raises(ValueError, match="this packer is for"):
        packers[cuts[1]](master[:256].to(torch.bfloat16), {})


@requires_gfx950
def test_gpu_owner_pack_and_relayout_replay_from_a_cuda_graph():
    n, k = 3072, 3072
    cuts = [0, 1280, n]
    w = _bf16_weight(n, k, seed=5)
    planes = {
        name: torch.zeros(nbytes, dtype=torch.uint8, device="cuda")
        for name, nbytes in mxfp6_range_plane_bytes("a6w6", n * k).items()
    }
    out_q = torch.zeros(n * k // 2, dtype=torch.uint8, device="cuda")
    out_s = torch.zeros(n * k // 32, dtype=torch.uint8, device="cuda")

    def step():
        for ra, rb in zip(cuts, cuts[1:]):
            quantize_mxfp6_dual_out(w[ra:rb], mxfp6_range_plane_views(planes, "a6w6", ra * k, (rb - ra) * k))
        mxfp6_dgrad_relayout(planes["cc"], planes["cs"], out_q, out_s, n, k, cuts)

    step()  # warm up: compiles the kernels and builds the chunk table outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    w2 = _bf16_weight(n, k, seed=6)
    w.copy_(w2)
    graph.replay()
    torch.cuda.synchronize()
    _, _, col_p, col_s = _full_packs(w2)
    assert torch.equal(out_q, col_p) and torch.equal(out_s, col_s)


@requires_gfx950
def test_gpu_owner_pack_refuses_operands_the_kernel_would_misread():
    n, k = 512, 3072
    w = _bf16_weight(n, k)
    planes = {
        name: torch.zeros(nbytes, dtype=torch.uint8, device="cuda")
        for name, nbytes in mxfp6_range_plane_bytes("a6w6", n * k).items()
    }
    with pytest.raises(ValueError, match="plane 'row_c1'"):  # a plane of another range's size
        quantize_mxfp6_dual_out(w, dict(planes, c1=planes["c1"][: n * k // 8]), "a6w6")
    with pytest.raises(ValueError, match="multiples of 256"):  # a range that would be padded
        quantize_mxfp6_dual_out(w[:128], mxfp6_range_plane_views(planes, "a6w6", 0, 128 * k), "a6w6")
    with pytest.raises(ValueError, match="contiguous range"):
        quantize_mxfp6_dual_out(w.t().contiguous().t(), planes, "a6w6")
    cpu_planes = {name: t.cpu() for name, t in planes.items()}
    with pytest.raises(ValueError, match="input's device"):
        quantize_mxfp6_dual_out(w, cpu_planes, "a6w6")


# ---------------------------------------------------------------------------------------------------------------------
# gfx950: the weight built from planes, against the bf16 weight and the gathered weight
# ---------------------------------------------------------------------------------------------------------------------


def _config():
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format

    return Float6QuantConfig(
        dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2, default_backend=BackendType.FLYDSL_HYBRID
    )


def _weight_from_planes(w, cuts, **kwargs):
    """A ``MXFP6PrequantizedWeight`` of the range-packed planes of ``w`` (the buffers the weight reads stay alive on it)."""
    n, k = w.shape
    planes = _pack_ranges(w, cuts)
    weight = MXFP6PrequantizedWeight.from_planes(
        planes["c0"], planes["c1"], planes["rs"], planes["cc"], planes["cs"], n, k, cuts=cuts, **kwargs
    )
    weight._test_planes = planes
    return weight


@requires_gfx950
@pytest.mark.parametrize("cuts_name", ["one", "mixed", "every256"])
@pytest.mark.parametrize("n,k", [(3072, 3072), (9216, 3072), (3072, 12288)])
def test_gpu_weight_from_planes_serves_the_packs_of_the_full_weight(n, k, cuts_name):
    w = _bf16_weight(n, k)
    cuts = _cut_sets(n).get(cuts_name)
    if cuts is None:
        pytest.skip("shape has too few 256-row chunks")
    weight = _weight_from_planes(w, cuts)
    row_p, row_s, col_p, col_s = _full_packs(w)
    assert torch.equal(torch.cat((weight._c0, weight._c1)), row_p)
    assert torch.equal(weight._row_s, row_s)
    assert torch.equal(weight._col_q, col_p) and torch.equal(weight._col_s, col_s)
    if (
        len(cuts) > 2
    ):  # a refill after the planes are gathered again rewrites the owned dgrad buffers in place
        want = [t.clone() for t in weight.owned_buffers]
        before = [t._version for t in weight.owned_buffers]
        for t in weight.owned_buffers:
            t.zero_()
        weight.refill_ranges()
        assert all(torch.equal(g, r) for g, r in zip(weight.owned_buffers, want))
        assert all(t._version == v + 1 for t, v in zip(weight.owned_buffers, before))  # only the zero_ above
    else:
        assert weight._col_q.data_ptr() == weight._test_planes["cc"].data_ptr()  # no copy for one range


@requires_gfx950
def test_gpu_a_compiled_gemm_is_not_recompiled_for_a_weight_cut_in_other_ranges():
    """Compile on a weight built in one range, then call with the same weight built in many ranges (a different
    ``planes`` value in the flattened metadata) with recompiles an error: the compiled graph is reused, and its output is
    the eager result of either weight."""
    import torch._dynamo.config as dynamo_config

    from primus_turbo.pytorch.ops import gemm_fp6

    n, k = 3072, 3072
    config = _config()
    w = _bf16_weight(n, k)
    a = _bf16_weight(1024, k, seed=9)
    uncut = _weight_from_planes(w, [0, n])
    cut = _weight_from_planes(w, _cut_sets(n)["every256"])
    assert uncut.__tensor_flatten__()[1][-1] != cut.__tensor_flatten__()[1][-1]  # the metadata does differ

    def fn(x, weight):
        return gemm_fp6(x, weight, trans_a=False, trans_b=True, config=config)

    with torch.no_grad():
        eager = fn(a, uncut)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        out_uncut = compiled(a, uncut)  # compiles here
        with dynamo_config.patch(error_on_recompile=True):
            out_cut = compiled(a, cut)
    assert torch.equal(out_uncut, eager) and torch.equal(out_cut, eager)


def _run_gemm(a, w_param, config, **kwargs):
    from primus_turbo.pytorch.ops import gemm_fp6

    a = a.detach().clone().requires_grad_(True)
    out = gemm_fp6(a, w_param, trans_a=False, trans_b=True, config=config, **kwargs)
    g = (
        torch.arange(out.numel(), device=out.device, dtype=torch.float32).view_as(out).sin().to(out.dtype)
        * 0.01
    )
    out.backward(g)
    return out, a.grad


@requires_gfx950
@pytest.mark.parametrize("overwrite", [True, False], ids=["store", "add"])
@pytest.mark.parametrize("cuts_name", ["one", "mixed"])
@pytest.mark.parametrize("n,k", [(9216, 3072), (3072, 3072), (12288, 3072), (3072, 12288)])
def test_gpu_gemm_fp6_on_a_weight_from_planes_is_bitwise_the_bf16_and_the_gathered_weight(
    n, k, cuts_name, overwrite
):
    """Forward, dgrad and the ``main_grad`` of ``wgrad_overwrite`` (store and add) of the S2 path, on a weight built from
    range-closed planes (as a ``requires_grad`` weight and as the ``nn.Parameter`` a framework wraps it in): bitwise the
    bf16 weight's and today's gathered weight's."""
    from tests.pytorch.ops.test_mxfp6_prequant import _gather

    config = _config()
    cuts = _cut_sets(n).get(cuts_name)
    w = _bf16_weight(n, k)
    a = _bf16_weight(1024, k, seed=9)
    prior = (torch.randn(n, k, device="cuda") * 0.1).to(torch.bfloat16)
    kwargs = dict(fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=overwrite)

    def with_main_grad(p):
        p.main_grad = prior.clone() if not overwrite else torch.full_like(prior, float("nan"))
        p.grad_added_to_main_grad = False
        return p

    ref_p = with_main_grad(torch.nn.Parameter(w.clone()))
    ref_out, ref_da = _run_gemm(a, ref_p, config, **kwargs)
    gathered_p = with_main_grad(torch.nn.Parameter(_gather(w, 8)[0]))
    g_out, g_da = _run_gemm(a, gathered_p, config, **kwargs)
    direct = _weight_from_planes(w, cuts, requires_grad=True)
    direct.main_grad = ref_p.main_grad.clone().fill_(float("nan")) if overwrite else prior.clone()
    direct.grad_added_to_main_grad = False
    d_out, d_da = _run_gemm(a, direct, config, **kwargs)
    wrapped = with_main_grad(torch.nn.Parameter(_weight_from_planes(w, cuts)))
    p_out, p_da = _run_gemm(a, wrapped, config, **kwargs)
    torch.cuda.synchronize()
    for out, da, p in ((g_out, g_da, gathered_p), (d_out, d_da, direct), (p_out, p_da, wrapped)):
        assert torch.equal(out, ref_out) and torch.equal(da, ref_da)
        assert torch.equal(p.main_grad, ref_p.main_grad)
        assert p.grad_added_to_main_grad is True
    assert not torch.isnan(ref_p.main_grad).any()


@requires_gfx950
def test_gpu_gemm_fp6_on_a_weight_from_planes_without_main_grad_returns_the_bf16_weights_gradient():
    config = _config()
    n, k = 3072, 3072
    w = _bf16_weight(n, k)
    a = _bf16_weight(1024, k, seed=9)
    ref = torch.nn.Parameter(w.clone())
    ref_out, ref_da = _run_gemm(a, ref, config)
    weight = _weight_from_planes(w, _cut_sets(n)["mixed"])
    p = torch.nn.Parameter(weight)
    out, da = _run_gemm(a, p, config)
    assert torch.equal(out, ref_out) and torch.equal(da, ref_da) and torch.equal(p.grad, ref.grad)


@requires_gfx950
@pytest.mark.parametrize("cuts_name", ["one", "mixed"])
def test_gpu_mlp_fp6_on_weights_from_planes_with_main_grad_is_bitwise_the_bf16_weights(cuts_name):
    from primus_turbo.pytorch.ops import mlp_fp6

    config = _config()
    k, f = 3072, 12288
    w1, w2 = _bf16_weight(f, k, seed=1), _bf16_weight(k, f, seed=2)
    b1 = _bf16_weight(1, f, seed=3).view(-1)
    x = _bf16_weight(4096, k, seed=4)
    results = []
    for planes_weights in (False, True):
        p1 = _weight_from_planes(w1, _cut_sets(f)[cuts_name]) if planes_weights else w1.clone()
        p2 = _weight_from_planes(w2, _cut_sets(k)[cuts_name]) if planes_weights else w2.clone()
        p1, p2 = torch.nn.Parameter(p1), torch.nn.Parameter(p2)
        bb = torch.nn.Parameter(b1.clone())
        for p in (p1, p2, bb):
            p.main_grad, p.grad_added_to_main_grad = (
                torch.zeros(p.shape, dtype=torch.bfloat16, device="cuda"),
                False,
            )
        xs = x.clone().requires_grad_(True)
        out = mlp_fp6(
            xs,
            p1,
            bb,
            p2,
            None,
            config,
            fuse_bgrad_accum_pattern="megatron",
            wgrad_overwrite=(True, False, True),
        )
        out.backward(torch.ones_like(out) * 0.01)
        torch.cuda.synchronize()
        results.append((out, xs.grad, p1.main_grad, bb.main_grad, p2.main_grad))
    for got, want in zip(*results):
        assert torch.equal(got, want)


@requires_gfx950
@pytest.mark.parametrize("cuts_name", ["one", "mixed"])
def test_gpu_mlp_proj_fp6_on_weights_from_planes_with_main_grad_is_bitwise_the_bf16_weights(cuts_name):
    from primus_turbo.pytorch.ops import mlp_proj_fp6

    config = _config()
    k, f, ko, h = 3072, 12288, 3072, 3072
    w1, wo, w2 = _bf16_weight(f, k, seed=1), _bf16_weight(h, ko, seed=2), _bf16_weight(h, f, seed=3)
    b1 = _bf16_weight(1, f, seed=4).view(-1)
    x, o = _bf16_weight(4096, k, seed=5), _bf16_weight(4096, ko, seed=6)
    results = []
    for planes_weights in (False, True):
        ws = [
            _weight_from_planes(t, _cut_sets(t.shape[0])[cuts_name]) if planes_weights else t.clone()
            for t in (w1, wo, w2)
        ]
        p1, po, p2 = (torch.nn.Parameter(t) for t in ws)
        bb = torch.nn.Parameter(b1.clone())
        for p in (p1, po, p2, bb):
            p.main_grad, p.grad_added_to_main_grad = (
                torch.zeros(p.shape, dtype=torch.bfloat16, device="cuda"),
                False,
            )
        xs, os_ = x.clone().requires_grad_(True), o.clone().requires_grad_(True)
        out = mlp_proj_fp6(
            xs,
            p1,
            bb,
            os_,
            po,
            p2,
            None,
            config,
            fuse_bgrad_accum_pattern="megatron",
            wgrad_overwrite=(True, True, True, True),
        )
        out.backward(torch.ones_like(out) * 0.01)
        torch.cuda.synchronize()
        results.append((out, xs.grad, os_.grad, p1.main_grad, po.main_grad, p2.main_grad, bb.main_grad))
    for got, want in zip(*results):
        assert torch.equal(got, want)
