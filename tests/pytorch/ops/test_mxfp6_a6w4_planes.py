###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 weight in the range-closed planes of a flat bucket: plane format ``a6w4h16``, its owner pack, the dgrad
re-layout and the weight tensor that the A6W4 GEMMs read in place (``quantization_fp6_range``,
``gemm_fp6_a6w4_prequant_impl``, ``gemm_fp6_a6w4_planes_{fwd,bwd}_impl``).

Host only (any machine): the plane table and its rules, the byte layout (a pure-torch model of the stores of
``a6w4_quant.quant_w_a6w4``: a 256-row range is the byte range of the full pack, so are 32-row ones, a 8-row one is not),
the re-layout of range-gathered dgrad packs against the full canonical pack, the fakes, the operand checks, the weight tensor
(no copy, the refill, the version counters, flatten and unflatten, what it refuses), the routing of the two A6W4 ops to the
plane-reading ones (stubbed), the plane-reading bodies with the packers stubbed, and the autograd of ``gemm_fp6`` on the weight.

gfx950 (skipped elsewhere): the packers' own bytes. For every in-tree linear shape the pack of a 256-row range of a weight
written into plane views equals, plane by plane and bit by bit, the same rows of the full pack of ``quant_w_a6w4``; the dgrad
packs of the ranges go back to ``flydsl_quant_mxfp4_h16_col`` of the full weight through the re-layout (and are it in one
range); an fp32 master range packs as its bf16 rounding; and ``gemm_fp6`` on a weight built from planes, with one and with
several ranges, as a parameter, in the seven (M, N, K) shapes of the in-tree Flux linears, is bitwise the bf16 weight's:
output, ``grad_x`` and ``grad_w``, eager and under ``torch.compile``.
"""

import importlib

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl as impl
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_prequant_impl import (
    MXFP6A6W4PrequantizedWeight,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_prequant_impl import (
    MXFP6PrequantizedWeight,
)
from primus_turbo.pytorch.kernels.quantization import quantization_fp6_range as rng
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_range import (
    PLANE_FORMATS,
    RANGE_ROWS,
    MXFP6RangePacker,
    _check_a6w4h16_operands,
    mxfp6_a6w4_dgrad_relayout,
    mxfp6_range_plane_bytes,
    mxfp6_range_plane_views,
    mxfp6_range_unsupported,
    quantize_mxfp6_dual_out,
)
from tests.pytorch.ops.test_gemm_fp6_a6w4 import _Spy, _t

# the module, not the function the package re-exports under the same name
fp6_ops = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp6")

F4 = Format.E2M1_X2
A6W4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
BF16 = torch.bfloat16
FMT = "a6w4h16"

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the A6W4 packers and GEMMs require gfx950"
)

# Every linear weight shape of the in-tree Flux backend, [N, K] (the shapes of test_mxfp6_range_planes.IN_TREE_SHAPES): the
# fused qkv, the attention out-projections and unfused projections, the MLP up- and down-projections, the single block's proj_out
# and its fused linear1 (the native recipe's shape).
IN_TREE_SHAPES = [
    (9216, 3072),
    (3072, 3072),
    (12288, 3072),
    (3072, 12288),
    (3072, 15360),
    (21504, 3072),
]
# The seven (M, N, K) GEMMs of the in-tree Flux with the A6W4 recipe (the plan rows of a full-model step): the double blocks'
# 8192 tokens per GPU and the single blocks' 16384.
FLUX_GEMMS = [
    (8192, 9216, 3072),
    (8192, 3072, 3072),
    (8192, 12288, 3072),
    (8192, 3072, 12288),
    (16384, 12288, 3072),
    (16384, 9216, 3072),
    (16384, 3072, 15360),
]
SMALL = (1024, 1024)  # host-model [N, K]


def _cut_sets(n: int):
    """Row boundaries a weight is cut at: one range, every 256 rows, one chunk and the rest, and the cuts a DP-8 shard boundary
    makes (unequal 256-multiples)."""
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


def test_the_format_has_the_densities_and_layouts_of_the_a6w4_packs():
    f = PLANE_FORMATS[FMT]
    assert dict(f.density) == {"r4": 2, "rs": 32, "cc": 2, "cs": 32}
    assert f.bytes_per_element == pytest.approx(1.0625)
    assert f.fwd_planes == ("r4", "rs") and f.dgrad_planes == ("cc", "cs")
    assert (f.row_layout, f.col_layout) == ("a6w4_w", "h16_col")
    # the A6W6 format is what it was
    assert dict(PLANE_FORMATS["a6w6"].density) == {"c0": 2, "c1": 4, "rs": 32, "cc": 2, "cs": 32}
    assert set(PLANE_FORMATS) == {"a6w6", FMT}


def test_the_k_multiple_is_the_a6w4_packers():
    assert rng.A6W4H16_K_MULTIPLE == impl.A6W4_K_ALIGN


def test_plane_bytes_and_views():
    nel = 4 * RANGE_ROWS * 3072
    sizes = mxfp6_range_plane_bytes(FMT, nel)
    assert sizes == {"r4": nel // 2, "rs": nel // 32, "cc": nel // 2, "cs": nel // 32}
    assert sum(sizes.values()) == nel * 1.0625
    planes = {name: torch.arange(size, dtype=torch.int64) for name, size in sizes.items()}
    off, ln = RANGE_ROWS * 3072, 2 * RANGE_ROWS * 3072
    views = mxfp6_range_plane_views(planes, FMT, off, ln)
    assert views["r4"][0] == off // 2 and views["r4"].numel() == ln // 2
    assert views["rs"][0] == off // 32 and views["cs"][0] == off // 32 and views["cc"][0] == off // 2


def test_range_unsupported_adds_the_a6w4_k_multiple_only_for_its_format():
    assert mxfp6_range_unsupported(256, 3072, FMT) is None
    assert mxfp6_range_unsupported(256, 15360, FMT) is None
    assert "multiples of 256" in mxfp6_range_unsupported(128, 3072, FMT)
    assert "multiple of 1024" in mxfp6_range_unsupported(256, 1280, FMT)
    # the other format and the default are as they were
    assert mxfp6_range_unsupported(256, 1280) is None
    assert mxfp6_range_unsupported(256, 1280, "a6w6") is None
    with pytest.raises(ValueError, match="plane format must be one of"):
        mxfp6_range_unsupported(256, 3072, "a6w4")


# ---------------------------------------------------------------------------------------------------------------------
# the layout, on a pure-torch model of the stores of a6w4_quant.quant_w_a6w4
# ---------------------------------------------------------------------------------------------------------------------


def _shuffle_codes(codes: torch.Tensor) -> torch.Tensor:
    """``shuffle_weight_w4(16)`` of canonical codes ``[N, K/2]`` bytes: byte ``(n, kb)`` goes to
    ``[n/16, kb/64, (kb/16)%4, n%16, kb%16]`` (the store of ``quant_w_a6w4``), flat."""
    n, kb = codes.shape
    r = torch.arange(n).view(-1, 1)
    c = torch.arange(kb).view(1, -1)
    dst = ((((r >> 4) * (kb // 64) + (c >> 6)) * 4 + ((c >> 4) & 3)) * 16 + (r & 15)) * 16 + (c & 15)
    out = torch.empty(n * kb, dtype=torch.uint8)
    out[dst.reshape(-1)] = codes.reshape(-1)
    return out


def _shuffle_scales(scales: torch.Tensor) -> torch.Tensor:
    """``shuffle_scale_w4`` of canonical scales ``[N, K/32]``: ``(r, c)`` goes to
    ``[r/32, c/8, c%4, r%16, (c/4)%2, (r/16)%2]`` (the store of ``quant_w_a6w4``), flat."""
    n, cs = scales.shape
    r = torch.arange(n).view(-1, 1)
    c = torch.arange(cs).view(1, -1)
    dst = (((((r >> 5) * (cs // 8) + (c >> 3)) * 4 + (c & 3)) * 16 + (r & 15)) * 2 + ((c >> 2) & 1)) * 2 + (
        (r >> 4) & 1
    )
    out = torch.empty(n * cs, dtype=torch.uint8)
    out[dst.reshape(-1)] = scales.reshape(-1)
    return out


def _random_canonical(n: int, k: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g),
        torch.randint(100, 140, (n, k // 32), dtype=torch.uint8, generator=g),
    )


@pytest.mark.parametrize("k", [1024, 3072])
@pytest.mark.parametrize("ra,rb", [(256, 512), (512, 1536), (0, 256)])
def test_model_forward_planes_of_a_256_row_range_are_the_full_packs_byte_ranges(k, ra, rb):
    n = 2048
    codes, scales = _random_canonical(n, k)
    full_q, full_s = _shuffle_codes(codes), _shuffle_scales(scales)
    range_q, range_s = _shuffle_codes(codes[ra:rb]), _shuffle_scales(scales[ra:rb])
    assert torch.equal(range_q, full_q[ra * k // 2 : rb * k // 2])
    assert torch.equal(range_s, full_s[ra * k // 32 : rb * k // 32])


def test_model_the_packs_are_closed_at_16_and_32_rows_but_not_at_8():
    n, k = 256, 1024
    codes, scales = _random_canonical(n, k, seed=1)
    full_q, full_s = _shuffle_codes(codes), _shuffle_scales(scales)
    # codes: 16-row groups outermost; scales: 32-row groups outermost
    assert torch.equal(_shuffle_codes(codes[16:48]), full_q[16 * k // 2 : 48 * k // 2])
    assert torch.equal(_shuffle_scales(scales[32:96]), full_s[32 * k // 32 : 96 * k // 32])
    # a cut inside a 16-row group (8 rows) is not a byte range of either pack
    assert not torch.equal(_shuffle_codes(codes[8:24]), full_q[8 * k // 2 : 24 * k // 2])
    assert not torch.equal(_shuffle_scales(scales[16:48]), full_s[16 * k // 32 : 48 * k // 32])


# ---------------------------------------------------------------------------------------------------------------------
# the dgrad re-layout: a strided copy of column slabs
# ---------------------------------------------------------------------------------------------------------------------


def _gathered_dgrad(full_q, full_s, k, cuts):
    """The range packs at their byte offsets: each range's ``[K, R/2]`` code block and ``[K, R/32]`` scale block."""
    g_q = torch.cat([full_q[:, ra // 2 : rb // 2].contiguous().reshape(-1) for ra, rb in zip(cuts, cuts[1:])])
    g_s = torch.cat(
        [full_s[:, ra // 32 : rb // 32].contiguous().reshape(-1) for ra, rb in zip(cuts, cuts[1:])]
    )
    return g_q, g_s


@pytest.mark.parametrize("cuts_name", ["one", "first_chunk", "mixed", "every256"])
def test_relayout_of_range_packs_is_the_full_canonical_pack(cuts_name):
    n, k = 2048, 1024
    g = torch.Generator().manual_seed(2)
    full_q = torch.randint(0, 256, (k, n // 2), dtype=torch.uint8, generator=g)
    full_s = torch.randint(100, 140, (k, n // 32), dtype=torch.uint8, generator=g)
    cuts = _cut_sets(n)[cuts_name]
    g_q, g_s = _gathered_dgrad(full_q, full_s, k, cuts)
    out_q, out_s = (
        torch.full((n * k // 2,), 0x5A, dtype=torch.uint8),
        torch.full((n * k // 32,), 0x5A, dtype=torch.uint8),
    )
    mxfp6_a6w4_dgrad_relayout(g_q, g_s, out_q, out_s, n, k, cuts)
    assert torch.equal(out_q.view(k, n // 2), full_q) and torch.equal(out_s.view(k, n // 32), full_s)
    # one range: the gathered planes are the full pack already
    if cuts_name == "one":
        assert torch.equal(g_q, full_q.reshape(-1)) and torch.equal(g_s, full_s.reshape(-1))


@pytest.mark.parametrize(
    "cuts,match",
    [
        ([0, 100, 2048], "multiples of 256"),
        ([0, 1024], "must run from 0"),
        ([256, 2048], "must run from 0"),
        ([0, 1024, 512, 2048], "increase in multiples"),
    ],
)
def test_relayout_cuts_are_checked(cuts, match):
    n, k = 2048, 1024
    with pytest.raises(ValueError, match=match):
        mxfp6_a6w4_dgrad_relayout(
            torch.zeros(n * k // 2, dtype=torch.uint8),
            torch.zeros(n * k // 32, dtype=torch.uint8),
            torch.zeros(n * k // 2, dtype=torch.uint8),
            torch.zeros(n * k // 32, dtype=torch.uint8),
            n,
            k,
            cuts,
        )


def test_relayout_refuses_what_the_pack_cannot_be():
    n, k = 2048, 1024
    u8 = lambda m: torch.zeros(m, dtype=torch.uint8)  # noqa: E731
    with pytest.raises(ValueError, match="multiple of 1024"):
        mxfp6_a6w4_dgrad_relayout(
            u8(n * 1280 // 2), u8(n * 1280 // 32), u8(n * 1280 // 2), u8(n * 1280 // 32), n, 1280, [0, n]
        )
    with pytest.raises(ValueError, match="g_col_q must be"):
        mxfp6_a6w4_dgrad_relayout(u8(10), u8(n * k // 32), u8(n * k // 2), u8(n * k // 32), n, k, [0, n])
    shared = u8(n * k // 2)
    with pytest.raises(ValueError, match="not in place"):
        mxfp6_a6w4_dgrad_relayout(shared, u8(n * k // 32), shared, u8(n * k // 32), n, k, [0, n])
    with pytest.raises(TypeError, match="must be uint8"):
        mxfp6_a6w4_dgrad_relayout(
            u8(n * k // 2),
            u8(n * k // 32),
            torch.zeros(n * k // 2, dtype=torch.int8),
            u8(n * k // 32),
            n,
            k,
            [0, n],
        )


# ---------------------------------------------------------------------------------------------------------------------
# fakes and operand checks of the owner pack
# ---------------------------------------------------------------------------------------------------------------------


def _operands(rows=256, k=3072, dtype=BF16):
    el = rows * k
    u8 = lambda m: torch.zeros(m, dtype=torch.uint8)  # noqa: E731
    return dict(
        x=torch.zeros(rows, k, dtype=dtype), r4=u8(el // 2), rs=u8(el // 32), cc=u8(el // 2), cs=u8(el // 32)
    )


def test_the_owner_pack_op_has_a_fake():
    with FakeTensorMode():
        x = torch.empty(256, 3072, dtype=BF16)
        u8 = lambda m: torch.empty(m, dtype=torch.uint8)  # noqa: E731
        el = 256 * 3072
        assert (
            torch.ops.primus_turbo.quantize_a6w4h16_dual_out_impl(
                x, u8(el // 2), u8(el // 32), u8(el // 2), u8(el // 32)
            )
            is None
        )


def test_operand_checks_accept_the_operands():
    assert _check_a6w4h16_operands(**_operands()) == (256, 3072)
    assert _check_a6w4h16_operands(**_operands(rows=1024, k=1024)) == (1024, 1024)


@pytest.mark.parametrize(
    "override,exc,match",
    [
        (dict(x=torch.zeros(3072, dtype=BF16)), ValueError, "must be 2D"),
        (dict(x=torch.zeros(256, 3072, dtype=torch.float16)), TypeError, "takes a bf16 range"),
        (dict(x=torch.zeros(256, 3072, dtype=torch.float32)), TypeError, "takes a bf16 range"),
        (dict(x=torch.zeros(3072, 256, dtype=BF16).t()), ValueError, "contiguous range"),
        (dict(x=torch.zeros(128, 3072, dtype=BF16)), ValueError, "multiples of 256"),
        (dict(x=torch.zeros(256, 1280, dtype=BF16)), ValueError, "multiple of 1024"),
        (dict(r4=torch.zeros(10, dtype=torch.uint8)), ValueError, "plane 'r4'"),
        (dict(r4=torch.zeros(256 * 3072 // 2, dtype=torch.int8)), ValueError, "plane 'r4'"),
        (dict(rs=torch.zeros(256 * 3072 // 32 + 1, dtype=torch.uint8)), ValueError, "plane 'rs'"),
        (dict(cc=torch.zeros((256 * 3072 // 2) * 2, dtype=torch.uint8)[::2]), ValueError, "plane 'cc'"),
        (dict(cs=torch.zeros(7, dtype=torch.uint8)), ValueError, "plane 'cs'"),
    ],
)
def test_operand_checks_refuse(override, exc, match):
    ops = _operands()
    ops.update(override)
    with pytest.raises(exc, match=match):
        _check_a6w4h16_operands(**ops)


def test_operand_checks_refuse_planes_that_share_bytes():
    ops = _operands()
    ops["rs"] = ops["cs"]
    with pytest.raises(ValueError, match="overlap in memory"):
        _check_a6w4h16_operands(**ops)


def test_public_pack_refuses_a_wrong_plane_set_before_dispatching():
    x = torch.zeros(256, 3072, dtype=BF16)
    ops = _operands()
    with pytest.raises(ValueError, match="missing"):
        quantize_mxfp6_dual_out(x, {"r4": ops["r4"], "rs": ops["rs"]}, FMT)
    with pytest.raises(ValueError, match="unexpected"):
        quantize_mxfp6_dual_out(x, dict(ops, c1=ops["r4"]), FMT)


def test_the_packer_takes_bf16_and_fp32_masters_for_the_a6w4_format():
    with pytest.raises(TypeError, match="A6W4 packers take bf16"):
        MXFP6RangePacker(256, 3072, FMT, torch.float16, "cpu")
    with pytest.raises(ValueError, match="multiple of 1024"):
        MXFP6RangePacker(256, 1280, FMT, BF16, "cpu")


# ---------------------------------------------------------------------------------------------------------------------
# the weight tensor
# ---------------------------------------------------------------------------------------------------------------------


def _planes(n, k, seed=3):
    g = torch.Generator().manual_seed(seed)
    return {
        name: torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=g)
        for name, nbytes in mxfp6_range_plane_bytes(FMT, n * k).items()
    }


def _full_dgrad(n, k, planes, cuts):
    """The dgrad pack ``planes['cc'], planes['cs']`` (range blocks) as the full canonical pack: the oracle."""
    q = torch.empty(k, n // 2, dtype=torch.uint8)
    s = torch.empty(k, n // 32, dtype=torch.uint8)
    for ra, rb in zip(cuts, cuts[1:]):
        q[:, ra // 2 : rb // 2] = planes["cc"][ra * k // 2 : rb * k // 2].view(k, (rb - ra) // 2)
        s[:, ra // 32 : rb // 32] = planes["cs"][ra * k // 32 : rb * k // 32].view(k, (rb - ra) // 32)
    return q, s


def _weight(n, k, cuts=None, **kwargs):
    planes = _planes(n, k)
    weight = MXFP6A6W4PrequantizedWeight.from_planes(
        planes["r4"], planes["rs"], planes["cc"], planes["cs"], n, k, cuts=cuts, **kwargs
    )
    return weight, planes


def test_from_planes_one_range_reads_the_planes_as_they_are():
    n, k = SMALL
    weight, planes = _weight(n, k)
    assert weight.shape == (n, k) and weight.dtype == BF16 and weight.stride() == (k, 1)
    assert weight.plane_format == FMT and MXFP6PrequantizedWeight.plane_format == "a6w6"
    assert (
        weight._r4.data_ptr() == planes["r4"].data_ptr() and weight._rs.data_ptr() == planes["rs"].data_ptr()
    )
    assert (
        weight._col_q.data_ptr() == planes["cc"].data_ptr()
        and weight._col_s.data_ptr() == planes["cs"].data_ptr()
    )
    assert weight.owned_buffers == () and not weight.requires_grad
    wq, sb = weight._row_pack()
    assert (
        wq.shape == (n, k // 2)
        and wq.dtype == torch.uint8
        and sb.shape == (n * k // 32,)
        and sb.dtype == torch.uint8
    )
    assert wq.data_ptr() == planes["r4"].data_ptr()
    wc, ws = weight._col_pack()
    assert wc.shape == (k, n // 2) and ws.shape == (k, n // 32) and wc.data_ptr() == planes["cc"].data_ptr()
    weight.refill_ranges()  # a no-op


def test_from_planes_with_several_ranges_writes_the_full_dgrad_pack_and_refills_it():
    n, k = 2048, 1024
    cuts = [0, 256, 1280, 2048]
    weight, planes = _weight(n, k, cuts, requires_grad=True)
    assert weight.requires_grad
    want_q, want_s = _full_dgrad(n, k, planes, cuts)
    wc, ws = weight._col_pack()
    assert torch.equal(wc, want_q) and torch.equal(ws, want_s)
    assert weight._col_q.data_ptr() != planes["cc"].data_ptr()  # a buffer of its own
    assert weight._r4.data_ptr() == planes["r4"].data_ptr()  # the forward planes are read in place
    assert len(weight.owned_buffers) == 2
    # the planes are gathered again with other bytes: the refill rewrites the owned buffers, not their version counters
    planes["cc"].copy_(torch.randint(0, 256, planes["cc"].shape, dtype=torch.uint8))
    planes["cs"].copy_(torch.randint(0, 256, planes["cs"].shape, dtype=torch.uint8))
    versions = [t._version for t in weight.owned_buffers]
    weight.refill_ranges()
    want_q, want_s = _full_dgrad(n, k, planes, cuts)
    wc, ws = weight._col_pack()
    assert torch.equal(wc, want_q) and torch.equal(ws, want_s)
    assert [t._version for t in weight.owned_buffers] == versions


def test_the_weight_survives_detach_parameter_and_flatten_with_its_planes():
    n, k = 2048, 1024
    weight, planes = _weight(n, k, [0, 512, 2048], requires_grad=True)
    param = torch.nn.Parameter(weight)  # a detach of the weight
    assert type(param.data) is MXFP6A6W4PrequantizedWeight or isinstance(param, MXFP6A6W4PrequantizedWeight)
    assert param.shape == (n, k) and param.requires_grad
    assert param._col_q is weight._col_q and param._r4 is weight._r4
    param.refill_ranges()  # the rewrapped weight keeps the gathered pieces
    names, ctx = weight.__tensor_flatten__()
    # (n, k, dtype) shape the graph; the last item is the range flag (several ranges), which torch.compile's guard ignores
    assert names == ["_r4", "_rs", "_col_q", "_col_s"] and ctx[:3] == (n, k, BF16) and ctx[3] == 1
    rebuilt = MXFP6A6W4PrequantizedWeight.__tensor_unflatten__(
        {m: getattr(weight, m) for m in names}, ctx, (n, k), (k, 1)
    )
    assert rebuilt.shape == (n, k) and rebuilt._r4 is weight._r4
    with pytest.raises(RuntimeError, match="no longer holds the gathered range packs"):
        rebuilt.refill_ranges()
    # one range: nothing is lost on flatten
    one, _ = _weight(n, k)
    names, ctx = one.__tensor_flatten__()
    assert ctx[3] == 0
    MXFP6A6W4PrequantizedWeight.__tensor_unflatten__(
        {m: getattr(one, m) for m in names}, ctx, (n, k), (k, 1)
    ).refill_ranges()


def test_the_compile_guard_ignores_the_range_flag_but_not_the_shape_or_the_dtype():
    n, k = 2048, 1024
    one, _ = _weight(n, k)
    cut, _ = _weight(n, k, [0, 512, 2048])
    one_ctx, cut_ctx = one.__tensor_flatten__()[1], cut.__tensor_flatten__()[1]
    assert (
        one_ctx != cut_ctx
    )  # the flatten context still carries the flag (the rebuilt weight marks itself with it)
    guard = MXFP6A6W4PrequantizedWeight.__metadata_guard__
    assert guard(one_ctx, cut_ctx) and guard(cut_ctx, one_ctx) and guard(one_ctx, one_ctx)
    assert not guard(one_ctx, (n + 256, k, BF16, 0))
    assert not guard(one_ctx, (n, k + 1024, BF16, 0))
    assert not guard(one_ctx, (n, k, torch.float16, 0))
    # torch.compile takes it only as a classmethod of two metadata arguments (its own check, when this torch has it)
    assert isinstance(MXFP6A6W4PrequantizedWeight.__dict__["__metadata_guard__"], classmethod)
    verify = getattr(
        getattr(torch, "_dynamo", None) and torch._dynamo.utils, "verify_guard_fn_signature", None
    )
    if verify is not None:
        verify(one)


def test_from_planes_accepts_the_planes_of_any_dtype_and_views_of_larger_buffers():
    n, k = SMALL
    planes = _planes(n, k)
    big = {name: torch.zeros(t.numel() + 64, dtype=torch.uint8) for name, t in planes.items()}
    views = {name: big[name][32 : 32 + planes[name].numel()] for name in planes}
    for name in views:
        views[name].copy_(planes[name])
    # 32-byte offsets keep the 16-byte alignment the GEMM reads r4 with
    assert views["r4"].data_ptr() % 16 == 0
    weight = MXFP6A6W4PrequantizedWeight.from_planes(views["r4"], views["rs"], views["cc"], views["cs"], n, k)
    assert weight._r4.data_ptr() == views["r4"].data_ptr()
    as_i8 = MXFP6A6W4PrequantizedWeight.from_planes(
        planes["r4"].view(torch.int8),
        planes["rs"].view(torch.float8_e8m0fnu),
        planes["cc"],
        planes["cs"],
        n,
        k,
    )
    assert as_i8._r4.dtype == torch.uint8 and as_i8._rs.dtype == torch.uint8


def test_from_planes_refuses_what_the_gemms_cannot_read():
    n, k = SMALL
    planes = _planes(n, k)

    def build(**over):
        p = dict(planes, **over)
        return MXFP6A6W4PrequantizedWeight.from_planes(p["r4"], p["rs"], p["cc"], p["cs"], n, k)

    with pytest.raises(ValueError, match="r4 must be a contiguous 1-D tensor of"):
        build(r4=planes["r4"][:-1])
    with pytest.raises(ValueError, match="rs must be a contiguous 1-D"):
        build(rs=torch.zeros(n * k // 32 * 2, dtype=torch.uint8)[::2])
    with pytest.raises(ValueError, match="r4 must be 16-byte aligned"):
        build(r4=torch.zeros(n * k // 2 + 1, dtype=torch.uint8)[1:])
    with pytest.raises(ValueError, match="col_q must be 16-byte aligned"):
        build(cc=torch.zeros(n * k // 2 + 1, dtype=torch.uint8)[1:])
    with pytest.raises(ValueError, match="col_s must be a tensor"):
        build(cs=None)
    with pytest.raises(ValueError, match="multiple of 1024"):
        MXFP6A6W4PrequantizedWeight.from_planes(*[planes[m] for m in ("r4", "rs", "cc", "cs")], 1024, 1280)
    with pytest.raises(ValueError, match="multiples of 256"):
        MXFP6A6W4PrequantizedWeight.from_planes(*[planes[m] for m in ("r4", "rs", "cc", "cs")], 1000, 1024)
    with pytest.raises(ValueError, match="must run from 0"):
        MXFP6A6W4PrequantizedWeight.from_planes(
            *[planes[m] for m in ("r4", "rs", "cc", "cs")], n, k, cuts=[0, 512]
        )
    with pytest.raises(ValueError, match="takes no main_grad"):
        MXFP6A6W4PrequantizedWeight.from_planes(
            *[planes[m] for m in ("r4", "rs", "cc", "cs")], n, k, main_grad=torch.zeros(n, k, dtype=BF16)
        )


def test_from_format_planes_builds_the_weight_of_each_format():
    n, k = SMALL
    planes = _planes(n, k)
    weight = MXFP6PrequantizedWeight.from_format_planes(
        FMT, planes, n, k, cuts=[0, 256, n], requires_grad=True
    )
    assert (
        isinstance(weight, MXFP6A6W4PrequantizedWeight)
        and weight.plane_format == FMT
        and weight.requires_grad
    )
    # the A6W6 format goes to the weight it always built
    a6w6 = {
        name: torch.zeros(nbytes, dtype=torch.uint8)
        for name, nbytes in mxfp6_range_plane_bytes("a6w6", n * k).items()
    }
    w6 = MXFP6PrequantizedWeight.from_format_planes("a6w6", a6w6, n, k)
    assert type(w6) is MXFP6PrequantizedWeight and w6.plane_format == "a6w6" and w6._c1 is not None
    with pytest.raises(NotImplementedError, match="unbuilt_format"):
        MXFP6PrequantizedWeight.from_format_planes("unbuilt_format", planes, n, k)
    with pytest.raises(ValueError, match="planes of format 'a6w4h16' are"):
        MXFP6PrequantizedWeight.from_format_planes(FMT, a6w6, n, k)
    # a format object works as its name does
    assert isinstance(
        MXFP6PrequantizedWeight.from_format_planes(PLANE_FORMATS[FMT], planes, n, k),
        MXFP6A6W4PrequantizedWeight,
    )


def test_the_weight_has_no_bf16_copy_and_refuses_the_ops_it_does_not_serve():
    n, k = SMALL
    weight, _ = _weight(n, k)
    with pytest.raises(NotImplementedError, match="no bf16 copy"):
        weight + 1
    with pytest.raises(NotImplementedError, match="only valid in the dtype"):
        weight.to(torch.float16)
    with pytest.raises(NotImplementedError, match="to \\(256, 4096\\)"):
        weight.view(256, 4096)
    # as the weight of the forward only
    x = torch.zeros(256, k, dtype=BF16)
    with pytest.raises(NotImplementedError, match="only served as the weight operand"):
        torch.ops.primus_turbo.gemm_fp6_a6w4_fwd_impl(weight, x, None, False)


# ---------------------------------------------------------------------------------------------------------------------
# the routing of the A6W4 ops to the plane-reading ones, and their bodies
# ---------------------------------------------------------------------------------------------------------------------


class _PlaneOps:
    """Stands for the two plane-reading ops, recording what the weight's dispatch hands them."""

    def __init__(self, monkeypatch, m, n, k):
        self.fwd, self.bwd, self.bwd_flags = [], [], []
        mp = (m + 255) // 256 * 256

        def fwd(x, wq, sb, bias, want_wgrad):
            self.fwd.append((x, wq, sb, bias, want_wgrad))
            if not want_wgrad:
                return _t(m, n), _t(0, dtype=torch.uint8), _t(0, dtype=torch.uint8)
            return _t(m, n), _t(k, mp // 2, dtype=torch.uint8), _t(k, mp // 32, dtype=torch.uint8)

        def bwd(grad_out, w_col, w_col_s, x_col, x_col_s, want_bias_grad, want_dgrad=True, want_wgrad=True):
            self.bwd.append((grad_out, w_col, w_col_s, x_col, x_col_s, want_bias_grad))
            self.bwd_flags.append((want_dgrad, want_wgrad))
            return _t(m, k), torch.full((n, k), 0.5, dtype=BF16), _t(0 if not want_bias_grad else n)

        monkeypatch.setattr(impl, "gemm_fp6_a6w4_planes_fwd_impl", fwd)
        monkeypatch.setattr(impl, "gemm_fp6_a6w4_planes_bwd_impl", bwd)


def test_the_a6w4_ops_on_the_weight_run_the_plane_reading_ops_on_views_of_its_planes(monkeypatch):
    m, n, k = 300, 1024, 1024
    spy = _PlaneOps(monkeypatch, m, n, k)
    weight, planes = _weight(n, k)
    x = _t(m, k)
    out, xc, xs = torch.ops.primus_turbo.gemm_fp6_a6w4_fwd_impl(x, weight, None, True)
    ((x_, wq, sb, bias, want_wgrad),) = spy.fwd
    assert x_ is x and bias is None and want_wgrad is True
    assert wq.data_ptr() == planes["r4"].data_ptr() and wq.shape == (n, k // 2)
    assert sb.data_ptr() == planes["rs"].data_ptr()
    g = _t(m, n)
    gx, gw, gb = torch.ops.primus_turbo.gemm_fp6_a6w4_bwd_impl(g, weight, xc, xs, False)
    ((g_, w_col, w_col_s, xc_, xs_, wbg),) = spy.bwd
    assert g_ is g and wbg is False and xc_ is xc
    assert w_col.data_ptr() == planes["cc"].data_ptr() and w_col.shape == (k, n // 2)
    assert w_col_s.data_ptr() == planes["cs"].data_ptr() and w_col_s.shape == (k, n // 32)
    assert spy.bwd_flags == [(True, True)]  # the defaults of the plain op
    # the plain op's gradient flags reach the plane-reading one, as arguments or as keywords
    torch.ops.primus_turbo.gemm_fp6_a6w4_bwd_impl(g, weight, xc, xs, False, False, True)
    torch.ops.primus_turbo.gemm_fp6_a6w4_bwd_impl(g, weight, xc, xs, False, want_dgrad=True, want_wgrad=False)
    assert spy.bwd_flags[1:] == [(False, True), (True, False)]


def test_gemm_fp6_on_the_weight_returns_the_weight_gradient_to_the_parameter(monkeypatch):
    monkeypatch.setattr(fp6_ops, "is_gfx950_device", lambda device: True)
    m, n, k = 256, 1024, 1024
    spy = _PlaneOps(monkeypatch, m, n, k)
    weight, _ = _weight(n, k, [0, 256, n], requires_grad=True)
    param = torch.nn.Parameter(weight)
    x = _t(m, k).requires_grad_(True)
    out = fp6_ops.gemm_fp6(x, param, trans_b=True, config=A6W4)
    assert out.shape == (m, n) and out.requires_grad and len(spy.fwd) == 1 and spy.fwd[0][4] is True
    out.backward(_t(m, n))
    assert len(spy.bwd) == 1
    assert param.grad is not None and type(param.grad) is torch.Tensor and param.grad.shape == (n, k)
    assert float(param.grad[0, 0]) == 0.5 and x.grad.shape == (m, k)
    # no gradient wanted: the forward packs no col pack
    with torch.no_grad():
        fp6_ops.gemm_fp6(x, param, trans_b=True, config=A6W4)
    assert spy.fwd[-1][4] is False
    # the weight takes no main_grad: the route refuses it, as for a bf16 weight
    with pytest.raises(ValueError, match="not supported by the A6W4 forward"):
        fp6_ops.gemm_fp6(x, param, trans_b=True, config=A6W4, fuse_bgrad_accum_pattern="megatron")


def test_gemm_fp6_on_a_frozen_weight_wants_no_col_pack_and_no_weight_gradient(monkeypatch):
    # the case the dispatch's gradient flags exist for: a frozen pre-quantized weight and a trainable input
    monkeypatch.setattr(fp6_ops, "is_gfx950_device", lambda device: True)
    m, n, k = 256, 1024, 1024
    spy = _PlaneOps(monkeypatch, m, n, k)
    weight, _ = _weight(n, k, [0, 256, n], requires_grad=False)
    x = _t(m, k).requires_grad_(True)
    out = fp6_ops.gemm_fp6(x, weight, trans_b=True, config=A6W4)
    assert spy.fwd[0][4] is False  # no weight gradient wanted: the forward packs no col pack
    out.backward(_t(m, n))
    assert spy.bwd_flags == [(True, False)]  # the plane backward gets (want_dgrad, want_wgrad)
    assert x.grad is not None and x.grad.shape == (m, k)


def test_the_plane_reading_forward_body_packs_the_activation_and_runs_the_gemm_on_the_given_pack(monkeypatch):
    n, k = 256, 1024
    for m, want_wgrad in ((300, True), (256, False)):
        spy = _Spy(monkeypatch, m, n, k)
        wq = torch.zeros(n, k // 2, dtype=torch.uint8)
        sb = torch.zeros(n * k // 32, dtype=torch.uint8)
        bias = _t(n)
        out, xc, xs = impl._a6w4_fwd_planes(torch.ones(m, k, dtype=BF16), wq, sb, bias, want_wgrad)
        assert out.shape == (m, n)
        assert len(spy.named("quant_w")) == 0  # the weight is not packed
        ((_, gargs, _),) = spy.named("gemm_a6w4")
        assert gargs[1] is wq and gargs[3] is sb and gargs[4:6] == (n, k) and gargs[6] is bias
        assert (xc.numel() > 0) == want_wgrad


def test_the_plane_reading_backward_body_runs_the_gemms_on_the_planes_as_fp4_and_e8m0(monkeypatch):
    m, n, k = 300, 256, 1024
    spy = _Spy(monkeypatch, m, n, k)
    w_col = torch.zeros(k, n // 2, dtype=torch.uint8)
    w_col_s = torch.zeros(k, n // 32, dtype=torch.uint8)
    xc, xs = _t(k, 256, dtype=torch.uint8), _t(k, 16, dtype=torch.uint8)
    gx, gw, gb = impl._a6w4_bwd_planes(torch.ones(m, n, dtype=BF16), w_col, w_col_s, xc, xs, True)
    assert (gx.shape, gw.shape, gb.shape) == ((m, k), (n, k), (n,))
    assert len(spy.named("w_col")) == 0  # the weight is not packed
    dgrad, _wgrad = spy.named("gemm_fp4")
    assert dgrad[1][2].dtype == torch.float4_e2m1fn_x2 and dgrad[1][3].dtype == torch.float8_e8m0fnu
    assert dgrad[1][2].shape == (k, n // 2) and dgrad[1][2].data_ptr() == w_col.data_ptr()
    assert dgrad[1][3].data_ptr() == w_col_s.data_ptr()


def test_the_plane_reading_backward_body_skips_what_is_not_wanted(monkeypatch):
    """As the plain body: a gradient that is not wanted has no GEMM (and the weight's planes are read only for dgrad), the
    saved packs are not read without wgrad, and a bias gradient alone is the column sum with no kernel."""
    m, n, k = 300, 256, 1024
    w_col = torch.zeros(k, n // 2, dtype=torch.uint8)
    w_col_s = torch.zeros(k, n // 32, dtype=torch.uint8)
    xc, xs = _t(k, 256, dtype=torch.uint8), _t(k, 16, dtype=torch.uint8)
    empty = _t(0, dtype=torch.uint8)
    g = torch.randn(m, n, dtype=BF16)
    spy = _Spy(monkeypatch, m, n, k)
    gx, gw, _ = impl._a6w4_bwd_planes(g, w_col, w_col_s, xc, xs, False, True, False)
    assert (gx.shape, gw.numel()) == ((m, k), 0) and len(spy.named("gemm_fp4")) == 1
    spy = _Spy(monkeypatch, m, n, k)
    gx, gw, _ = impl._a6w4_bwd_planes(g, w_col, w_col_s, xc, xs, False, False, True)
    # the one GEMM is the weight gradient's: it reads the saved packs
    ((_, wgrad_args, _),) = spy.named("gemm_fp4")
    assert gx.numel() == 0 and gw.numel() > 0 and wgrad_args[2].data_ptr() == xc.data_ptr()
    spy = _Spy(monkeypatch, m, n, k)
    gx, gw, gb = impl._a6w4_bwd_planes(
        g, w_col, w_col_s, empty, empty, True, True, False
    )  # no saved packs: no wgrad
    assert gx.shape == (m, k) and gw.numel() == 0 and gb.shape == (n,)
    spy = _Spy(monkeypatch, m, n, k)
    gx, gw, gb = impl._a6w4_bwd_planes(g, w_col, w_col_s, empty, empty, True, False, False)
    assert spy.calls == [] and gx.numel() == 0 and gw.numel() == 0 and gb.shape == (n,)
    torch.testing.assert_close(gb.float(), g.double().sum(0).float(), rtol=1e-2, atol=1e-2)
    with pytest.raises(ValueError, match="nothing to compute"):
        impl._a6w4_bwd_planes(g, w_col, w_col_s, xc, xs, False, False, False)
    with FakeTensorMode(allow_non_fake_inputs=True):
        gx, gw, gb = impl.gemm_fp6_a6w4_planes_bwd_impl(g, w_col, w_col_s, empty, empty, True, True, False)
        assert gx.shape == (m, k) and gw.shape == (0,) and gb.shape == (n,)
        gx, gw, gb = impl.gemm_fp6_a6w4_planes_bwd_impl(g, w_col, w_col_s, xc, xs, False, False, True)
        assert gx.shape == (0,) and gw.shape == (n, k) and gb.shape == (0,)


@pytest.mark.parametrize(
    "k,wq,sb,match",
    [
        (
            1024,
            torch.zeros(300, 512, dtype=torch.uint8),
            torch.zeros(300 * 32, dtype=torch.uint8),
            "N must be a multiple of 256",
        ),
        (
            1280,
            torch.zeros(256, 640, dtype=torch.uint8),
            torch.zeros(256 * 40, dtype=torch.uint8),
            "K of 1024",
        ),
        (
            1024,
            torch.zeros(256, 512, dtype=torch.int8),
            torch.zeros(256 * 32, dtype=torch.uint8),
            "must be uint8",
        ),
        (1024, torch.zeros(256, 512, dtype=torch.uint8), torch.zeros(7, dtype=torch.uint8), "N\\*K/32"),
        (
            2048,
            torch.zeros(256, 512, dtype=torch.uint8),
            torch.zeros(256 * 64, dtype=torch.uint8),
            "wq \\[N, K/2\\]",
        ),
        (
            1024,
            torch.zeros(256, 1024, dtype=torch.uint8)[:, :512],
            torch.zeros(256 * 32, dtype=torch.uint8),
            "contiguous",
        ),
    ],
)
def test_the_plane_reading_forward_names_the_operand(k, wq, sb, match):
    assert impl.a6w4_planes_shape_error(_t(8, k), wq, sb) is not None
    with FakeTensorMode(allow_non_fake_inputs=True):
        with pytest.raises(ValueError, match=match):
            impl.gemm_fp6_a6w4_planes_fwd_impl(_t(8, k), wq, sb, None, False)


def test_the_plane_reading_ops_have_fakes():
    m, n, k = 300, 256, 1024
    with FakeTensorMode():
        x = torch.empty(m, k, dtype=BF16)
        wq = torch.empty(n, k // 2, dtype=torch.uint8)
        sb = torch.empty(n * k // 32, dtype=torch.uint8)
        out, xc, xs = torch.ops.primus_turbo.gemm_fp6_a6w4_planes_fwd_impl(x, wq, sb, None, True)
        assert out.shape == (m, n) and xc.shape == (k, 256 // 2 * 2) and xs.shape == (k, 512 // 32)
        out0, xc0, xs0 = torch.ops.primus_turbo.gemm_fp6_a6w4_planes_fwd_impl(x, wq, sb, None, False)
        assert xc0.numel() == 0
        w_col = torch.empty(k, n // 2, dtype=torch.uint8)
        w_col_s = torch.empty(k, n // 32, dtype=torch.uint8)
        gx, gw, gb = torch.ops.primus_turbo.gemm_fp6_a6w4_planes_bwd_impl(
            torch.empty(m, n, dtype=BF16), w_col, w_col_s, xc, xs, True
        )
        assert gx.shape == (m, k) and gw.shape == (n, k) and gb.shape == (n,)


def test_the_default_forward_still_packs_the_weight_before_the_gemm(monkeypatch):
    """``_a6w4_fwd`` is the plane-reading body after the weight's pack: the same calls, the weight packed once."""
    m, n, k = 256, 256, 1024
    spy = _Spy(monkeypatch, m, n, k)
    impl._a6w4_fwd(torch.ones(m, k, dtype=BF16), _t(n, k), None, True)
    assert [c[0] for c in spy.calls] == ["quant_w", "act_dual", "gemm_a6w4"]
    spy = _Spy(monkeypatch, m, n, k)
    impl._a6w4_bwd(_t(m, n), _t(n, k), _t(k, 128, dtype=torch.uint8), _t(k, 8, dtype=torch.uint8), False)
    assert [c[0] for c in spy.calls] == ["dual", "w_col", "gemm_fp4", "gemm_fp4"]


# ---------------------------------------------------------------------------------------------------------------------
# gfx950: the packers' own bytes, and the GEMMs on the weight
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
    """``quant_w_a6w4`` and ``flydsl_quant_mxfp4_h16_col`` of the whole weight, as bytes."""
    from primus_turbo.flydsl.quantization import a6w4_quant, mxfp4_h16_quant_kernel

    wq, sb = a6w4_quant.quant_w_a6w4(w)
    col_q, col_s = mxfp4_h16_quant_kernel.flydsl_quant_mxfp4_h16_col(w, torch.float4_e2m1fn_x2)
    return (
        wq.view(torch.uint8).reshape(-1),
        sb.view(torch.uint8).reshape(-1),
        col_q.view(torch.uint8).reshape(-1),
        col_s.view(torch.uint8).reshape(-1),
    )


def _pack_ranges(w, cuts, dtype=None):
    """Every range of ``cuts`` packed alone into planes of the whole weight's size (poisoned first), at the offsets of its
    rows, as a bucket's owner ranks write them."""
    n, k = w.shape
    planes = {
        name: torch.full((nbytes,), 0xA5, dtype=torch.uint8, device=w.device)
        for name, nbytes in mxfp6_range_plane_bytes(FMT, n * k).items()
    }
    for ra, rb in zip(cuts, cuts[1:]):
        views = mxfp6_range_plane_views(planes, FMT, ra * k, (rb - ra) * k)
        x = w[ra:rb] if dtype is None else w[ra:rb].to(dtype)
        quantize_mxfp6_dual_out(x, views, FMT)
    return planes


@requires_gfx950
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_forward_planes_of_a_256_row_range_are_the_full_packs(n, k):
    """pack(W)[256-row range] == pack(W[range]), bitwise, for the forward planes: the codes and the scale slab."""
    w = _bf16_weight(n, k)
    wq, sb, _, _ = _full_packs(w)
    for name, cuts in _cut_sets(n).items():
        planes = _pack_ranges(w, cuts)
        for ra, rb in zip(cuts, cuts[1:]):
            assert torch.equal(planes["r4"][ra * k // 2 : rb * k // 2], wq[ra * k // 2 : rb * k // 2]), (
                name,
                ra,
            )
            assert torch.equal(planes["rs"][ra * k // 32 : rb * k // 32], sb[ra * k // 32 : rb * k // 32]), (
                name,
                ra,
            )
        # whole planes: nothing in a plane is left unwritten (the poison would show)
        assert torch.equal(planes["r4"], wq) and torch.equal(planes["rs"], sb), name


@requires_gfx950
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_one_range_dgrad_planes_are_the_full_dgrad_pack(n, k):
    """A weight in one range needs no re-layout: its dgrad planes are the full pack."""
    w = _bf16_weight(n, k, seed=1)
    _, _, col_q, col_s = _full_packs(w)
    planes = _pack_ranges(w, [0, n])
    assert torch.equal(planes["cc"], col_q) and torch.equal(planes["cs"], col_s)


@requires_gfx950
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_dgrad_relayout_of_range_packs_is_the_full_dgrad_pack(n, k):
    """The re-layout: the dgrad packs of the ranges, at their byte offsets, go back to the full pack of the whole weight bit
    for bit, for every cut set."""
    w = _bf16_weight(n, k, seed=2)
    _, _, col_q, col_s = _full_packs(w)
    for name, cuts in _cut_sets(n).items():
        planes = _pack_ranges(w, cuts)
        out_q, out_s = torch.full_like(col_q, 0x5A), torch.full_like(col_s, 0x5A)
        mxfp6_a6w4_dgrad_relayout(planes["cc"], planes["cs"], out_q, out_s, n, k, cuts)
        assert torch.equal(out_q, col_q) and torch.equal(out_s, col_s), name


@requires_gfx950
@pytest.mark.parametrize("n,k", [(3072, 3072), (12288, 3072)])
def test_gpu_owner_pack_of_an_fp32_master_range_is_the_pack_of_its_bf16_cast(n, k):
    w = _bf16_weight(n, k, seed=4)
    master = w.float() + torch.randn(n, k, device="cuda") * 1e-3  # an fp32 master that is not a bf16 value
    cuts = [0, n // 3 // 256 * 256, n]
    want = _pack_ranges(master.to(torch.bfloat16), cuts)
    got = _pack_ranges(master, cuts)  # dtype fp32: rounded to bf16 into a stage buffer
    for name in want:
        assert torch.equal(got[name], want[name]), name
    # the packer for a loop: checked once, the stage is its own
    planes = {name: torch.zeros_like(t) for name, t in want.items()}
    packers = {}
    for ra, rb in zip(cuts, cuts[1:]):
        packer = packers.setdefault(rb - ra, MXFP6RangePacker(rb - ra, k, FMT, torch.float32, "cuda"))
        packer(master[ra:rb], mxfp6_range_plane_views(planes, FMT, ra * k, (rb - ra) * k))
    for name in want:
        assert torch.equal(planes[name], want[name]), name
    with pytest.raises(ValueError, match="this packer is for"):
        packers[cuts[1]](master[:256].to(torch.bfloat16), {})


@requires_gfx950
def test_gpu_owner_pack_refuses_operands_the_kernel_would_misread():
    n, k = 512, 3072
    w = _bf16_weight(n, k)
    planes = {
        name: torch.zeros(nbytes, dtype=torch.uint8, device="cuda")
        for name, nbytes in mxfp6_range_plane_bytes(FMT, n * k).items()
    }
    with pytest.raises(ValueError, match="plane 'rs'"):  # a plane of another range's size
        quantize_mxfp6_dual_out(w, dict(planes, rs=planes["rs"][: n * k // 64]), FMT)
    with pytest.raises(ValueError, match="multiples of 256"):  # a range that would be padded
        quantize_mxfp6_dual_out(w[:128], mxfp6_range_plane_views(planes, FMT, 0, 128 * k), FMT)
    with pytest.raises(ValueError, match="contiguous range"):
        quantize_mxfp6_dual_out(w.t().contiguous().t(), planes, FMT)
    cpu_planes = {name: t.cpu() for name, t in planes.items()}
    with pytest.raises(ValueError, match="input's device"):
        quantize_mxfp6_dual_out(w, cpu_planes, FMT)


def _weight_from_planes(w, cuts, **kwargs):
    """A ``MXFP6A6W4PrequantizedWeight`` of the range-packed planes of ``w`` (the buffers it reads stay alive on it)."""
    n, k = w.shape
    planes = _pack_ranges(w, cuts)
    weight = MXFP6PrequantizedWeight.from_format_planes(FMT, planes, n, k, cuts=cuts, **kwargs)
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
    wq, sb, col_q, col_s = _full_packs(w)
    got_wq, got_sb = weight._row_pack()
    assert torch.equal(got_wq.reshape(-1), wq) and torch.equal(got_sb, sb)
    got_cq, got_cs = weight._col_pack()
    assert torch.equal(got_cq.reshape(-1), col_q) and torch.equal(got_cs.reshape(-1), col_s)
    if (
        len(cuts) > 2
    ):  # a refill after the planes are gathered again rewrites the owned dgrad buffers in place
        want = [t.clone() for t in weight.owned_buffers]
        before = [t._version for t in weight.owned_buffers]
        for t in weight.owned_buffers:
            t.zero_()
        zero_version = [t._version for t in weight.owned_buffers]
        assert zero_version == [v + 1 for v in before]  # only the zero_ above
        weight.refill_ranges()
        assert all(torch.equal(g, r) for g, r in zip(weight.owned_buffers, want))
        assert [t._version for t in weight.owned_buffers] == zero_version  # the refill moves no counter
    else:
        assert weight._col_q.data_ptr() == weight._test_planes["cc"].data_ptr()  # no copy for one range


def _config():
    return A6W4


def _run_gemm(a, w_param, config, m=None):
    from primus_turbo.pytorch.ops import gemm_fp6

    a = a.detach().clone().requires_grad_(True)
    out = gemm_fp6(a, w_param, trans_a=False, trans_b=True, config=config)
    g = (
        torch.arange(out.numel(), device=out.device, dtype=torch.float32).view_as(out).sin().to(out.dtype)
        * 0.01
    )
    out.backward(g)
    return out, a.grad


@requires_gfx950
@pytest.mark.parametrize("cuts_name", ["one", "mixed"])
@pytest.mark.parametrize("m,n,k", FLUX_GEMMS)
def test_gpu_gemm_fp6_on_a_weight_from_planes_is_bitwise_the_bf16_weight(m, n, k, cuts_name):
    """Forward, dgrad and the weight gradient of the A6W4 recipe, on a weight built from range-closed planes (one range and
    a weight cut by shard boundaries; the ``nn.Parameter`` a framework wraps it in): bitwise the bf16 weight's."""
    cuts = _cut_sets(n).get(cuts_name)
    w = _bf16_weight(n, k)
    a = _bf16_weight(m, k, seed=9)
    ref = torch.nn.Parameter(w.clone())
    ref_out, ref_da = _run_gemm(a, ref, A6W4)
    p = torch.nn.Parameter(_weight_from_planes(w, cuts))
    out, da = _run_gemm(a, p, A6W4)
    torch.cuda.synchronize()
    assert torch.equal(out, ref_out) and torch.equal(da, ref_da)
    assert p.grad is not None and type(p.grad) is torch.Tensor and torch.equal(p.grad, ref.grad)
    # a plain requires_grad weight (no Parameter), as the part-1 tests use it
    direct = _weight_from_planes(w, cuts, requires_grad=True)
    d_out, d_da = _run_gemm(a, direct, A6W4)
    assert torch.equal(d_out, ref_out) and torch.equal(d_da, ref_da) and torch.equal(direct.grad, ref.grad)
    # without autograd: the forward without the col pack
    with torch.no_grad():
        from primus_turbo.pytorch.ops import gemm_fp6

        assert torch.equal(gemm_fp6(a, p, trans_a=False, trans_b=True, config=A6W4), ref_out)


@requires_gfx950
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_gpu_gemm_fp6_on_a_weight_from_planes_under_torch_compile_is_the_eager_result(backend):
    from primus_turbo.pytorch.ops import gemm_fp6

    m, n, k = 1024, 3072, 3072
    w = _bf16_weight(n, k)
    a = _bf16_weight(m, k, seed=9)
    p = torch.nn.Parameter(_weight_from_planes(w, _cut_sets(n)["mixed"]))
    eager_out, eager_da = _run_gemm(a, p, A6W4)
    eager_dw = p.grad.clone()
    p.grad = None

    def f(a_, w_):
        return gemm_fp6(a_, w_, trans_a=False, trans_b=True, config=A6W4)

    compiled = torch.compile(f, backend=backend, fullgraph=True)
    a2 = a.detach().clone().requires_grad_(True)
    out = compiled(a2, p)
    out.backward(
        torch.arange(out.numel(), device=out.device, dtype=torch.float32).view_as(out).sin().to(out.dtype)
        * 0.01
    )
    torch.cuda.synchronize()
    assert torch.equal(out, eager_out) and torch.equal(a2.grad, eager_da) and torch.equal(p.grad, eager_dw)


@requires_gfx950
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("guard", [True, False])
def test_gpu_a_cut_weight_reuses_the_graph_compiled_on_a_one_range_weight(backend, guard, monkeypatch):
    """The range flag is not part of the compiled graph. With recompiles an error: a graph compiled on a one-range weight
    serves a weight of the same shape cut by shard boundaries (and the other way round), and every call is bitwise the eager
    result. ``guard=False`` removes ``__metadata_guard__`` and the same calls must then hit the recompile error: the test
    sees what it is meant to see."""
    from primus_turbo.pytorch.ops import gemm_fp6

    m, n, k = 1024, 3072, 3072
    w = _bf16_weight(n, k)
    a = _bf16_weight(m, k, seed=9)
    one = torch.nn.Parameter(_weight_from_planes(w, _cut_sets(n)["one"]))
    cut = torch.nn.Parameter(_weight_from_planes(w, _cut_sets(n)["mixed"]))
    assert one.__tensor_flatten__()[1] != cut.__tensor_flatten__()[1]

    def f(a_, w_):
        return gemm_fp6(a_, w_, trans_a=False, trans_b=True, config=A6W4)

    def run(fn, p):
        p.grad = None
        a2 = a.detach().clone().requires_grad_(True)
        out = fn(a2, p)
        out.backward(
            torch.arange(out.numel(), device=out.device, dtype=torch.float32).view_as(out).sin().to(out.dtype)
            * 0.01
        )
        torch.cuda.synchronize()
        return out.detach().clone(), a2.grad.clone(), p.grad.clone()

    eager = {id(p): run(f, p) for p in (one, cut)}
    if not guard:
        monkeypatch.delattr(MXFP6A6W4PrequantizedWeight, "__metadata_guard__")
    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(error_on_recompile=True):
            compiled = torch.compile(f, backend=backend, fullgraph=True)
            if not guard:
                run(compiled, one)
                with pytest.raises(torch._dynamo.exc.RecompileError):
                    run(compiled, cut)
                return
            for p in (one, cut, one, cut):
                got = run(compiled, p)
                assert all(torch.equal(g, e) for g, e in zip(got, eager[id(p)]))
    finally:
        torch._dynamo.reset()
