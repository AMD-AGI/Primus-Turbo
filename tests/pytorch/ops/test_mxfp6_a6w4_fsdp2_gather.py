###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 weight of an FSDP2 pre-quantized gather: the shard packer, the regroup of rank-major dgrad slabs, and the weight tensor built over the
gathered packs (``quantization_fp6_a6w4_prequant``, ``MXFP6A6W4PrequantizedWeight.gather``).

Host only (any machine): the shard rules (the bf16 payloads' 64 rows and the 32 rows of the uint8 payloads of a one-pass copy-out and of the flat bf16
payloads of a rank-major gather), the regroup
against a pure-torch oracle, the weight of a K-major gather (the all-gather concatenated each shard's
dgrad slab along dim 1, FSDP2's ``AllGatherInput``) and of a rank-major one (regrouped) over synthetic bytes for worlds 1 to 16 (both read the full packs; the
dgrad planes of the K-major one are the gathered ones, in place), the refill after FSDP2 re-allocated the gathered buffers, the version counters, flatten
and the compile guard (the layout of a gather is not guarded), the operand errors, the shard packer's fake, and FSDP2's own all-gather output function on a
payload group of this shape (the K-major layout is what ``AllGatherInput(dim=1)`` means).

gfx950 (skipped elsewhere): the packers' own bytes. For every in-tree linear shape and world 2, 4 and 8 (bf16 payloads; 8, 16 and 32 for the uint8 ones, whose
shards may be 32 rows) the shard packs, gathered, equal the full pack of
``quant_w_a6w4`` and ``flydsl_quant_mxfp4_h16_col`` bit for bit (both layouts; an fp32 master shard packs as its bf16 rounding); ``gemm_fp6`` on a gathered
weight, as a parameter, in the seven (M, N, K) shapes of the in-tree Flux linears, is bitwise the bf16 weight's (output, ``grad_x``, ``grad_w``); a graph
compiled on a weight of one gather layout serves the other layout and the flat-bucket weights with recompiles an error; and a real two-rank all-gather of
the shard packs (two GPUs).
"""

import os
import socket

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_prequant_impl import (
    MXFP6A6W4PrequantizedWeight,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_prequant import (
    A6W4ShardPacker,
    mxfp6_a6w4_gather_regroup,
    mxfp6_a6w4_shard_unsupported,
    quantize_a6w4_weight_shard,
)
from tests.pytorch.ops.test_mxfp6_a6w4_planes import (
    A6W4,
    FLUX_GEMMS,
    IN_TREE_SHAPES,
    _bf16_weight,
    _cut_sets,
    _full_packs,
    _run_gemm,
    _weight_from_planes,
    requires_gfx950,
)

BF16 = torch.bfloat16
WORLDS = [1, 2, 4, 8, 16]


# ---------------------------------------------------------------------------------------------------------------------
# the model of a gather: synthetic full planes, the shard payloads, the two gathered layouts
# ---------------------------------------------------------------------------------------------------------------------


def _synthetic_planes(n: int, k: int, seed: int = 0):
    """Random bytes of the four full planes: ``r4`` / ``rs`` (flat) and the dgrad pack ``[k, n/2]`` / ``[k, n/32]``."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)  # noqa: E731
    return rand(n * k // 2), rand(n * k // 32), rand(k, n // 2), rand(k, n // 32)


def _shard_payloads(planes, n: int, k: int, world: int, u8: bool = False, flat: bool = False):
    """What each rank contributes (``A6W4ShardPacker``'s payloads, as bf16 views or, for ``u8``, as uint8; for ``flat`` all four flat bf16 views, the
    dgrad slabs flattened): its rows of the forward planes, its column slabs of the dgrad pack."""
    r4, rs, cc, cs = planes
    ns = n // world
    view = (lambda t: t) if u8 else (lambda t: t.reshape(-1).view(BF16) if flat else t.view(BF16))
    out = []
    for r in range(world):
        out.append(
            (
                view(r4[r * ns * k // 2 : (r + 1) * ns * k // 2].clone()),
                view(rs[r * ns * k // 32 : (r + 1) * ns * k // 32].clone()),
                view(cc[:, r * ns // 2 : (r + 1) * ns // 2].contiguous()),
                view(cs[:, r * ns // 32 : (r + 1) * ns // 32].contiguous()),
            )
        )
    return out


def _gathered(payloads, col_layout: str):
    """The four gathered tensors as the all-gather leaves them: plain payloads concatenated rank-major (flat); a ``dim=1`` payload either concatenated
    along dim 1 (``k_major``: ``[k, world * x]``) or, for a gather that cannot, stacked rank-major (flat)."""
    row_q = torch.cat([p[0] for p in payloads])
    row_s = torch.cat([p[1] for p in payloads])
    if col_layout == "k_major":
        return (
            row_q,
            row_s,
            torch.cat([p[2] for p in payloads], dim=1),
            torch.cat([p[3] for p in payloads], dim=1),
        )
    return (
        row_q,
        row_s,
        torch.cat([p[2].reshape(-1) for p in payloads]),
        torch.cat([p[3].reshape(-1) for p in payloads]),
    )


def _gather_weight(planes, n, k, world, col_layout, u8=False, flat=False):
    payloads = _shard_payloads(planes, n, k, world, u8, flat)
    g = _gathered(payloads, col_layout)
    weight = MXFP6A6W4PrequantizedWeight.gather(*g, n, k, world, col_layout=col_layout)
    weight._test_gathered = g  # the buffers the weight reads in place stay alive on it
    return weight


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8).reshape(-1)


# ---------------------------------------------------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n,k,world,ok",
    [
        (3072, 3072, 1, True),
        (3072, 3072, 2, True),
        (3072, 3072, 8, True),
        (3072, 3072, 16, True),  # 192 rows
        (3072, 3072, 32, False),  # 96 rows: the dgrad scale rows are 3 bytes
        (21504, 3072, 8, True),  # 2688 rows
        (9216, 3072, 64, False),  # 144 rows
        (3072, 15360, 4, True),
        (3072, 1280, 2, False),  # K is not a multiple of 1024
        (3072 + 128, 3072, 1, False),  # N is not a multiple of 256
        (3072, 3072, 0, False),
    ],
)
def test_shard_rules(n, k, world, ok):
    reason = mxfp6_a6w4_shard_unsupported(n, k, world)
    assert (reason is None) == ok, reason


@pytest.mark.parametrize(
    "n,k,world,ok",
    [
        (3072, 3072, 8, True),
        (3072, 3072, 32, True),  # 96 rows: whole MX blocks, the scale rows are 3 bytes
        (9216, 3072, 32, True),  # 288 rows
        (12288, 3072, 64, True),  # 192 rows
        (21504, 3072, 32, True),  # 672 rows
        (3072, 3072, 64, False),  # 48 rows: not whole MX blocks
        (3072, 1280, 2, False),  # K is not a multiple of 1024
        (3072 + 128, 3072, 1, False),  # N is not a multiple of 256
        (3072, 3072, 0, False),
    ],
)
def test_shard_rules_of_a_one_pass_copy_out_are_whole_32_row_blocks(n, k, world, ok):
    reason = mxfp6_a6w4_shard_unsupported(n, k, world, one_pass_copy_out=True)
    assert (reason is None) == ok, reason


def test_every_flux_a6w4_weight_splits_over_32_ranks_with_a_one_pass_copy_out_and_a_third_only_without():
    shapes = [(9216, 3072), (3072, 3072), (12288, 3072), (3072, 12288), (3072, 15360), (21504, 3072)]
    assert all(mxfp6_a6w4_shard_unsupported(n, k, 32, one_pass_copy_out=True) is None for n, k in shapes)
    assert [n for n, k in shapes if mxfp6_a6w4_shard_unsupported(n, k, 32) is None] == [12288]


@pytest.mark.parametrize(
    "n,k,world,ok",
    [
        (3072, 3072, 32, True),  # 96 rows: the 2-D bf16 payloads cannot take it, the flat ones can
        (9216, 3072, 32, True),  # 288 rows
        (21504, 3072, 32, True),  # 672 rows
        (3072, 3072, 64, False),  # 48 rows: not whole MX blocks
        (3072, 1280, 2, False),
        (3072, 3072, 0, False),
    ],
)
def test_shard_rules_of_flat_payloads_are_whole_32_row_blocks(n, k, world, ok):
    reason = mxfp6_a6w4_shard_unsupported(n, k, world, flat_payloads=True)
    assert (reason is None) == ok, reason


def test_every_flux_a6w4_weight_splits_over_32_ranks_with_flat_payloads_and_no_installed_function():
    shapes = [(9216, 3072), (3072, 3072), (12288, 3072), (3072, 12288), (3072, 15360), (21504, 3072)]
    assert all(mxfp6_a6w4_shard_unsupported(n, k, 32, flat_payloads=True) is None for n, k in shapes)
    assert [n for n, k in shapes if mxfp6_a6w4_shard_unsupported(n, k, 32) is None] == [12288]


def test_shard_rule_messages_name_the_rule():
    assert "multiple of 1024" in mxfp6_a6w4_shard_unsupported(3072, 1280, 2)
    assert "multiple of 64 rows" in mxfp6_a6w4_shard_unsupported(3072, 3072, 32)
    assert "multiple of 32 rows" in mxfp6_a6w4_shard_unsupported(3072, 3072, 64, one_pass_copy_out=True)
    assert "world size" in mxfp6_a6w4_shard_unsupported(3072, 3072, 0)
    # the bf16 rule's message says what admits the shard
    assert "one-pass copy-out" in mxfp6_a6w4_shard_unsupported(3072, 3072, 32)
    assert "flat_payloads" in mxfp6_a6w4_shard_unsupported(3072, 3072, 32)
    assert "multiple of 32 rows" in mxfp6_a6w4_shard_unsupported(3072, 3072, 64, flat_payloads=True)


# ---------------------------------------------------------------------------------------------------------------------
# the regroup (rank-major dgrad slabs to the K-major planes)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("n,k", [(1024, 1024), (3072, 1024), (2048, 2048)])
def test_regroup_of_the_rank_major_slabs_is_the_full_dgrad_pack(n, k, world):
    if mxfp6_a6w4_shard_unsupported(n, k, world) is not None:
        pytest.skip("shape does not split")
    planes = _synthetic_planes(n, k)
    g = _gathered(_shard_payloads(planes, n, k, world), "rank_major")
    out_q, out_s = torch.zeros(n * k // 2, dtype=torch.uint8), torch.zeros(n * k // 32, dtype=torch.uint8)
    mxfp6_a6w4_gather_regroup(g[2], g[3], out_q, out_s, n, k, world)
    assert torch.equal(out_q, planes[2].reshape(-1)) and torch.equal(out_s, planes[3].reshape(-1))
    # the K-major gather's own bytes are the same pack: the concat along dim 1 is what the regroup writes
    km = _gathered(_shard_payloads(planes, n, k, world), "k_major")
    assert torch.equal(_bytes(km[2]), out_q) and torch.equal(_bytes(km[3]), out_s)


def test_regroup_refuses_what_it_would_misread():
    n, k, world = 1024, 1024, 4
    planes = _synthetic_planes(n, k)
    g = _gathered(_shard_payloads(planes, n, k, world), "rank_major")
    out_q, out_s = torch.zeros(n * k // 2, dtype=torch.uint8), torch.zeros(n * k // 32, dtype=torch.uint8)
    with pytest.raises(ValueError, match="g_col_q must be a contiguous tensor of"):
        mxfp6_a6w4_gather_regroup(g[2][:-2], g[3], out_q, out_s, n, k, world)
    with pytest.raises(ValueError, match="out_col_s must be a contiguous tensor of"):
        mxfp6_a6w4_gather_regroup(g[2], g[3], out_q, out_s[:-1], n, k, world)
    with pytest.raises(TypeError, match="must be uint8"):
        mxfp6_a6w4_gather_regroup(g[2], g[3], out_q.view(torch.int8), out_s, n, k, world)
    with pytest.raises(ValueError, match="split into"):
        mxfp6_a6w4_gather_regroup(g[2], g[3], out_q, out_s, n, k, 64)  # 16 rows: not whole MX blocks


@pytest.mark.parametrize("n,world", [(3072, 32), (1024, 32), (3072, 16)])
def test_regroup_takes_shards_of_32_rows_whatever_the_payload_format(n, world):
    """The regroup reads bytes: the shard needs whole MX blocks, not the even scale rows the bf16 payloads need."""
    k = 1024
    assert mxfp6_a6w4_shard_unsupported(n, k, world, one_pass_copy_out=True) is None
    planes = _synthetic_planes(n, k)
    g = _gathered(_shard_payloads(planes, n, k, world, u8=True), "rank_major")
    out_q, out_s = torch.zeros(n * k // 2, dtype=torch.uint8), torch.zeros(n * k // 32, dtype=torch.uint8)
    mxfp6_a6w4_gather_regroup(g[2], g[3], out_q, out_s, n, k, world)
    assert torch.equal(out_q, planes[2].reshape(-1)) and torch.equal(out_s, planes[3].reshape(-1))


# ---------------------------------------------------------------------------------------------------------------------
# the weight of a gather
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("col_layout", ["k_major", "rank_major"])
@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("n,k", [(1024, 1024), (3072, 3072)])
def test_the_weight_of_a_gather_serves_the_full_packs(n, k, world, col_layout):
    if mxfp6_a6w4_shard_unsupported(n, k, world) is not None:
        pytest.skip("shape does not split")
    planes = _synthetic_planes(n, k)
    weight = _gather_weight(planes, n, k, world, col_layout)
    assert weight.plane_format == "a6w4h16" and tuple(weight.shape) == (n, k) and weight.dtype == BF16
    wq, sb = weight._row_pack()
    cq, cs = weight._col_pack()
    assert wq.shape == (n, k // 2) and torch.equal(wq.reshape(-1), planes[0]) and torch.equal(sb, planes[1])
    assert cq.shape == (k, n // 2) and torch.equal(cq, planes[2]) and torch.equal(cs, planes[3])
    # the forward planes are the gathered ones (no copy); the dgrad planes too, unless the weight regrouped them
    g = weight._test_gathered
    assert weight._r4.data_ptr() == g[0].data_ptr() and weight._rs.data_ptr() == g[1].data_ptr()
    if col_layout == "k_major":
        assert weight._col_q.data_ptr() == g[2].data_ptr() and weight._col_s.data_ptr() == g[3].data_ptr()
        assert weight.owned_buffers == ()
    else:
        assert weight._col_q.data_ptr() != g[2].data_ptr()
        assert weight.owned_buffers == (weight._col_q, weight._col_s)


@pytest.mark.parametrize("col_layout", ["k_major", "rank_major"])
@pytest.mark.parametrize("world,n", [(2, 3072), (8, 3072), (32, 3072), (32, 9216), (64, 12288)])
def test_the_weight_of_uint8_payloads_serves_the_full_packs(n, world, col_layout):
    """uint8 payloads (a one-pass copy-out): shards of 96, 288 or 192 rows, the dgrad scale rows 3, 9 or 6 bytes."""
    k = 1024
    assert mxfp6_a6w4_shard_unsupported(n, k, world, one_pass_copy_out=True) is None
    planes = _synthetic_planes(n, k, seed=world)
    weight = _gather_weight(planes, n, k, world, col_layout, u8=True)
    wq, sb = weight._row_pack()
    cq, cs = weight._col_pack()
    assert torch.equal(wq.reshape(-1), planes[0]) and torch.equal(sb, planes[1])
    assert torch.equal(cq, planes[2]) and torch.equal(cs, planes[3])
    g = weight._test_gathered
    assert (weight._col_q.data_ptr() == g[2].data_ptr()) == (col_layout == "k_major")


@pytest.mark.parametrize("world,n", [(2, 3072), (8, 3072), (32, 3072), (32, 9216), (64, 12288)])
def test_the_weight_of_flat_payloads_serves_the_full_packs(n, world):
    """Flat bf16 payloads of a rank-major gather (a torch without ``AllGatherInput``): shards of 96, 288 or 192 rows, the dgrad scale rows 3, 9 or 6
    bytes, which a 2-D bf16 view could not hold. The weight regroups the stacked slabs into the same full packs."""
    k = 1024
    assert mxfp6_a6w4_shard_unsupported(n, k, world, flat_payloads=True) is None
    planes = _synthetic_planes(n, k, seed=world)
    payloads = _shard_payloads(planes, n, k, world, flat=True)
    assert all(t.dtype == BF16 and t.dim() == 1 for t in payloads[0])
    weight = _gather_weight(planes, n, k, world, "rank_major", flat=True)
    wq, sb = weight._row_pack()
    cq, cs = weight._col_pack()
    assert torch.equal(wq.reshape(-1), planes[0]) and torch.equal(sb, planes[1])
    assert torch.equal(cq, planes[2]) and torch.equal(cs, planes[3])
    g = weight._test_gathered
    assert weight._col_q.data_ptr() != g[2].data_ptr() and weight.owned_buffers == (
        weight._col_q,
        weight._col_s,
    )


def test_the_weight_takes_no_main_grad_and_the_requires_grad_flag():
    planes = _synthetic_planes(1024, 1024)
    g = _gathered(_shard_payloads(planes, 1024, 1024, 2), "k_major")
    weight = MXFP6A6W4PrequantizedWeight.gather(*g, 1024, 1024, 2, requires_grad=True)
    assert weight.requires_grad
    assert not hasattr(weight, "main_grad")


@pytest.mark.parametrize("world", [2, 8])
def test_refill_rewrites_a_rank_major_weight_in_place_after_the_gather_buffers_change(world):
    n, k = 3072, 1024
    planes = _synthetic_planes(n, k, seed=1)
    weight = _gather_weight(planes, n, k, world, "rank_major")
    want = [t.clone() for t in weight.owned_buffers]
    versions = [t._version for t in weight.owned_buffers]
    # FSDP2 frees the gathered buffers and fills them again with the next step's slabs: here, other bytes
    other = _synthetic_planes(n, k, seed=2)
    g2 = _gathered(_shard_payloads(other, n, k, world), "rank_major")
    weight.refill(g2[2], g2[3])
    assert torch.equal(weight._col_q.view(k, n // 2), other[2]) and torch.equal(
        weight._col_s.view(k, n // 32), other[3]
    )
    assert [t._version for t in weight.owned_buffers] == versions  # the refill moves no counter
    # and back
    g1 = _gathered(_shard_payloads(planes, n, k, world), "rank_major")
    weight.refill(g1[2], g1[3])
    assert all(torch.equal(a, b) for a, b in zip(weight.owned_buffers, want))


def test_refill_of_a_k_major_weight_is_a_no_op():
    n, k = 1024, 1024
    planes = _synthetic_planes(n, k)
    weight = _gather_weight(planes, n, k, 2, "k_major")
    before = weight._col_q.clone()
    weight.refill(torch.zeros(1), torch.zeros(1))  # nothing to rewrite: its planes are the gathered ones
    assert torch.equal(weight._col_q, before)


def test_a_rebuilt_weight_cannot_refill_but_a_k_major_one_has_nothing_to():
    n, k = 1024, 1024
    planes = _synthetic_planes(n, k)
    rm = _gather_weight(planes, n, k, 2, "rank_major")
    names, ctx = rm.__tensor_flatten__()
    rebuilt = MXFP6A6W4PrequantizedWeight.__tensor_unflatten__(
        {nm: getattr(rm, nm) for nm in names}, ctx, None, None
    )
    with pytest.raises(RuntimeError, match="rebuilt from its flattened tensors"):
        rebuilt.refill(torch.zeros(1), torch.zeros(1))
    assert rebuilt.owned_buffers == (rebuilt._col_q, rebuilt._col_s)
    km = _gather_weight(planes, n, k, 2, "k_major")
    names, ctx = km.__tensor_flatten__()
    rebuilt = MXFP6A6W4PrequantizedWeight.__tensor_unflatten__(
        {nm: getattr(km, nm) for nm in names}, ctx, None, None
    )
    rebuilt.refill(torch.zeros(1), torch.zeros(1))
    assert rebuilt.owned_buffers == ()


@pytest.mark.parametrize("col_layout", ["k_major", "rank_major"])
def test_detach_alias_and_view_keep_the_state(col_layout):
    n, k = 1024, 1024
    weight = _gather_weight(_synthetic_planes(n, k), n, k, 2, col_layout)
    for same in (weight.detach(), torch.ops.aten.alias.default(weight), weight.view(n, k)):
        assert type(same) is MXFP6A6W4PrequantizedWeight
        assert same._col_q is weight._col_q and same._regroup == weight._regroup
        assert same.owned_buffers == weight.owned_buffers


# ---------------------------------------------------------------------------------------------------------------------
# the compile guard: the layout of a gather is not part of it
# ---------------------------------------------------------------------------------------------------------------------


def test_the_layout_of_a_gather_is_not_in_the_guard():
    n, k = 3072, 1024
    planes = _synthetic_planes(n, k)
    km, rm = _gather_weight(planes, n, k, 2, "k_major"), _gather_weight(planes, n, k, 2, "rank_major")
    other_world = _gather_weight(planes, n, k, 8, "k_major")
    ctxs = {name: w.__tensor_flatten__()[1] for name, w in (("km", km), ("rm", rm), ("w8", other_world))}
    guard = MXFP6A6W4PrequantizedWeight.__metadata_guard__
    assert (
        ctxs["km"] != ctxs["rm"]
    )  # the weight that owns its dgrad planes is marked (a rebuilt one cannot refill) ...
    assert guard(ctxs["km"], ctxs["rm"]) and guard(
        ctxs["rm"], ctxs["km"]
    )  # ... and dynamo does not look at it
    assert guard(ctxs["km"], ctxs["w8"])  # nor at the world size: it is not in the context at all
    assert all(len(c) == 4 and c[:3] == (n, k, BF16) for c in ctxs.values())
    # the shape and the dtype still are
    small = _gather_weight(_synthetic_planes(1024, 1024), 1024, 1024, 2, "k_major")
    assert not guard(ctxs["km"], small.__tensor_flatten__()[1])
    assert not guard(ctxs["km"], (n, k, torch.float16, 0))


# ---------------------------------------------------------------------------------------------------------------------
# operands
# ---------------------------------------------------------------------------------------------------------------------


def _gather_args(n=1024, k=1024, world=2, col_layout="k_major"):
    return _gathered(_shard_payloads(_synthetic_planes(n, k), n, k, world), col_layout)


def test_gather_refuses_what_it_would_misread():
    n, k, world = 1024, 1024, 2
    g = _gather_args()
    with pytest.raises(ValueError, match="col_layout must be"):
        MXFP6A6W4PrequantizedWeight.gather(*g, n, k, world, col_layout="rows")
    with pytest.raises(ValueError, match="split into"):
        MXFP6A6W4PrequantizedWeight.gather(*g, n, k, 64)  # 16 rows: not whole MX blocks
    with pytest.raises(ValueError, match="g_rs must be a contiguous tensor of"):
        MXFP6A6W4PrequantizedWeight.gather(g[0], g[1][:-1], g[2], g[3], n, k, world)
    with pytest.raises(ValueError, match="g_col_s must be a contiguous tensor of"):
        MXFP6A6W4PrequantizedWeight.gather(g[0], g[1], g[2], g[3].t(), n, k, world)
    with pytest.raises(ValueError, match="must be a tensor"):
        MXFP6A6W4PrequantizedWeight.gather(g[0], g[1], None, g[3], n, k, world)


@pytest.mark.parametrize("u8", [False, True], ids=["bf16", "uint8"])
def test_a_k_major_gather_must_have_the_shape_of_a_dim_1_concatenation(u8):
    """The same bytes of a rank-major gather (flat, or [world, k, x]) must not be read as the K-major pack."""
    n, k, world = 1024, 1024, 2
    planes = _synthetic_planes(n, k)
    g = list(_gathered(_shard_payloads(planes, n, k, world, u8), "k_major"))
    MXFP6A6W4PrequantizedWeight.gather(*g, n, k, world)  # the right shape is accepted
    rank_major = _gathered(_shard_payloads(planes, n, k, world, u8), "rank_major")
    for name, idx in (("g_col_q", 2), ("g_col_s", 3)):
        bad = list(g)
        bad[idx] = rank_major[idx]  # flat: the byte count is right, the shape is not
        with pytest.raises(ValueError, match=f"{name} of a k_major gather must have shape"):
            MXFP6A6W4PrequantizedWeight.gather(*bad, n, k, world)
        bad[idx] = g[idx].reshape(world, k, -1)  # a stack of the ranks' slabs
        with pytest.raises(ValueError, match=f"{name} of a k_major gather must have shape"):
            MXFP6A6W4PrequantizedWeight.gather(*bad, n, k, world)
    # the rank-major layout takes the flat buffers it is made for
    MXFP6A6W4PrequantizedWeight.gather(*rank_major, n, k, world, col_layout="rank_major")


def _two_bytes_in(t: torch.Tensor) -> torch.Tensor:
    """A copy of ``t`` (bf16) whose storage address is 2 bytes past a 16-byte boundary."""
    buf = torch.empty(t.numel() + 8, dtype=t.dtype)
    out = buf[1 : 1 + t.numel()].view(t.shape)
    out.copy_(t)
    assert out.data_ptr() % 16 == 2
    return out


def test_gather_needs_the_planes_it_reads_in_place_16_byte_aligned():
    n, k, world = 1024, 1024, 2
    g = list(_gather_args())
    with pytest.raises(ValueError, match="g_r4 must be 16-byte aligned"):
        MXFP6A6W4PrequantizedWeight.gather(_two_bytes_in(g[0]), g[1], g[2], g[3], n, k, world)
    # the dgrad codes of a K-major gather are read in place too; a rank-major gather reads them once, to regroup them: any alignment
    with pytest.raises(ValueError, match="g_col_q must be 16-byte aligned"):
        MXFP6A6W4PrequantizedWeight.gather(g[0], g[1], _two_bytes_in(g[2]), g[3], n, k, world)
    rank_major = _gathered(_shard_payloads(_synthetic_planes(n, k), n, k, world), "rank_major")
    MXFP6A6W4PrequantizedWeight.gather(
        rank_major[0],
        rank_major[1],
        _two_bytes_in(rank_major[2]),
        rank_major[3],
        n,
        k,
        world,
        col_layout="rank_major",
    )


def test_shard_packer_operand_rules():
    x = torch.empty(1536, 3072, dtype=BF16)
    with pytest.raises(ValueError, match="must have 1536 rows"):
        quantize_a6w4_weight_shard(x[:1024], 3072, 2)
    with pytest.raises(TypeError, match="bf16 or fp32"):
        quantize_a6w4_weight_shard(x.half(), 3072, 2)
    with pytest.raises(ValueError, match="must be 2D"):
        quantize_a6w4_weight_shard(x.view(-1), 3072, 2)
    with pytest.raises(ValueError, match="multiple of 1024"):
        quantize_a6w4_weight_shard(x[:, :1280], 3072, 2)
    # 24 rows: not whole MX blocks
    with pytest.raises(ValueError, match="split into"):
        quantize_a6w4_weight_shard(torch.empty(24, 3072, dtype=BF16), 3072, 128)
    # bf16 payloads: 96 rows is not a multiple of 64
    with pytest.raises(ValueError, match="split into"):
        A6W4ShardPacker(3072, 3072, 32, BF16, "cpu")
    with pytest.raises(ValueError, match="split into"):
        A6W4ShardPacker(3072, 3072, 64, BF16, "cpu", one_pass_copy_out=True)  # 48 rows
    with pytest.raises(TypeError, match="bf16 or fp32"):
        A6W4ShardPacker(3072, 3072, 2, torch.float16, "cpu")
    with pytest.raises(RuntimeError, match="gfx950"):
        A6W4ShardPacker(3072, 3072, 2, BF16, "cpu")
    # 96 rows pass the one-pass rule; the packers need gfx950
    with pytest.raises(RuntimeError, match="gfx950"):
        A6W4ShardPacker(3072, 3072, 32, BF16, "cpu", one_pass_copy_out=True)
    # flat payloads: whole 32-row blocks (96 rows pass, 48 do not), and never together with the uint8 records
    with pytest.raises(ValueError, match="split into"):
        A6W4ShardPacker(3072, 3072, 64, BF16, "cpu", flat_payloads=True)
    with pytest.raises(ValueError, match="exclusive"):
        A6W4ShardPacker(3072, 3072, 32, BF16, "cpu", one_pass_copy_out=True, flat_payloads=True)
    with pytest.raises(RuntimeError, match="gfx950"):
        A6W4ShardPacker(3072, 3072, 32, BF16, "cpu", flat_payloads=True)


def test_the_shard_packer_op_has_a_fake():
    with FakeTensorMode():
        for dtype in (BF16, torch.float32):
            x = torch.empty(1536, 3072, dtype=dtype)
            row_q, row_s, col_q, col_s = torch.ops.primus_turbo.quantize_a6w4_weight_shard_impl(x, 3072, 2)
            assert [t.dtype for t in (row_q, row_s, col_q, col_s)] == [torch.uint8] * 4
            assert [t.numel() for t in (row_q, row_s, col_q, col_s)] == [
                1536 * 3072 // 2,
                1536 * 3072 // 32,
                3072 * 1536 // 2,
                3072 * 1536 // 32,
            ]


# ---------------------------------------------------------------------------------------------------------------------
# FSDP2's own all-gather output function on a group of this shape: AllGatherInput(dim=1) is the K-major layout
# ---------------------------------------------------------------------------------------------------------------------


def _fsdp2_output_fn():
    """torch's default all-gather output function, or ``None`` when this torch has no ``AllGatherInput`` records (the layout under test)."""
    try:
        from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
            _default_all_gather_output_fn,
        )
        from torch.distributed.fsdp.experimental import AllGatherInput  # noqa: F401
    except ImportError:
        return None
    return _default_all_gather_output_fn


@pytest.mark.parametrize("world", [2, 4, 8])
def test_fsdp2_copy_out_of_the_dim1_payloads_is_the_k_major_layout(world):
    fn = _fsdp2_output_fn()
    if fn is None:
        pytest.skip("this torch has no FSDP2 all-gather output function (no AllGatherInput records)")
    n, k = 3072, 1024
    planes = _synthetic_planes(n, k)
    payloads = _shard_payloads(planes, n, k, world)
    # one all-gather buffer of the group: [world, row_q | row_s | col_q | col_s] as bf16, rank-major
    split = [payloads[0][i].numel() for i in range(4)]
    buf = torch.stack([torch.cat([p[i].reshape(-1) for i in range(4)]) for p in payloads]).reshape(-1)
    outputs = [torch.empty(world * s, dtype=BF16) for s in split]
    # the records' outer size is the leading dim of the payload ([k, x] -> k); plain payloads have outer size 1
    fn(buf, outputs, split_sizes=split, outer_sizes=[1, 1, k, k], world_size=world)
    got = _gathered(payloads, "k_major")
    # bytes: random bytes are bf16 NaNs, which torch.equal never finds equal
    assert all(torch.equal(_bytes(o), _bytes(g)) for o, g in zip(outputs, got))
    # and that is the full dgrad pack
    assert torch.equal(_bytes(outputs[2]).view(k, n // 2), planes[2]) and torch.equal(
        _bytes(outputs[3]).view(k, n // 32), planes[3]
    )


# ---------------------------------------------------------------------------------------------------------------------
# gfx950
# ---------------------------------------------------------------------------------------------------------------------


def _fp32_master(w):
    return w.float() + torch.randn(w.shape, device=w.device) * 1e-3  # not a bf16 value


def _shard_pack_gather(w, world, col_layout, dtype=None, one_pass_copy_out=False, flat_payloads=False):
    """Every rank's shard through ``A6W4ShardPacker`` (fp32 master shards when ``dtype`` is fp32; uint8 payloads for ``one_pass_copy_out``, flat bf16 ones
    for ``flat_payloads``), gathered as the all-gather leaves it."""
    n, k = w.shape
    ns = n // world
    payloads = []
    for r in range(world):
        shard = w[r * ns : (r + 1) * ns]
        shard = shard if dtype is None else shard.to(dtype)
        payloads.append(
            A6W4ShardPacker(
                n,
                k,
                world,
                shard.dtype,
                "cuda",
                one_pass_copy_out=one_pass_copy_out,
                flat_payloads=flat_payloads,
            )(shard)
        )
    torch.cuda.synchronize()
    return payloads, _gathered(payloads, col_layout)


@requires_gfx950
@pytest.mark.parametrize("col_layout", ["k_major", "rank_major"])
@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_gathered_shard_packs_are_the_full_packs(n, k, world, col_layout):
    """pack(W) == gather(pack(W[rank rows])) bit for bit, both gather layouts, for every in-tree linear shape."""
    if mxfp6_a6w4_shard_unsupported(n, k, world) is not None:
        pytest.skip("shape does not split")
    w = _bf16_weight(n, k, seed=3)
    wq, sb, col_q, col_s = _full_packs(w)
    _, g = _shard_pack_gather(w, world, col_layout)
    weight = MXFP6A6W4PrequantizedWeight.gather(*g, n, k, world, col_layout=col_layout)
    got_wq, got_sb = weight._row_pack()
    got_cq, got_cs = weight._col_pack()
    assert torch.equal(got_wq.reshape(-1), wq) and torch.equal(got_sb, sb)
    assert torch.equal(got_cq.reshape(-1), col_q) and torch.equal(got_cs.reshape(-1), col_s)
    # the gathered forward planes are the full pack as they arrive (no fix-up)
    assert torch.equal(_bytes(g[0]), wq) and torch.equal(_bytes(g[1]), sb)


@requires_gfx950
@pytest.mark.parametrize("col_layout", ["k_major", "rank_major"])
@pytest.mark.parametrize("world", [8, 16, 32, 64])
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_gathered_uint8_shard_packs_are_the_full_packs(n, k, world, col_layout):
    """The uint8 payloads of a one-pass copy-out, whose shards are whole 32-row blocks (96, 288 or 672 rows at 32 ranks): the same full packs, bit for bit."""
    if mxfp6_a6w4_shard_unsupported(n, k, world, one_pass_copy_out=True) is not None:
        pytest.skip("shape does not split")
    w = _bf16_weight(n, k, seed=3)
    wq, sb, col_q, col_s = _full_packs(w)
    payloads, g = _shard_pack_gather(w, world, col_layout, one_pass_copy_out=True)
    assert all(t.dtype == torch.uint8 for t in payloads[0])
    assert payloads[0][2].shape == (k, n // world // 2) and payloads[0][3].shape == (k, n // world // 32)
    weight = MXFP6A6W4PrequantizedWeight.gather(*g, n, k, world, col_layout=col_layout)
    got_wq, got_sb = weight._row_pack()
    got_cq, got_cs = weight._col_pack()
    assert torch.equal(got_wq.reshape(-1), wq) and torch.equal(got_sb, sb)
    assert torch.equal(got_cq.reshape(-1), col_q) and torch.equal(got_cs.reshape(-1), col_s)
    assert torch.equal(_bytes(g[0]), wq) and torch.equal(_bytes(g[1]), sb)


@requires_gfx950
@pytest.mark.parametrize("world", [2, 8, 16, 32, 64])
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_gathered_flat_shard_packs_are_the_full_packs(n, k, world):
    """The flat bf16 payloads of a rank-major gather, whose shards are whole 32-row blocks (96, 288 or 672 rows at 32 ranks): the same full packs bit for bit
    as the K-major gather of the uint8 payloads, and a weight that regrouped them."""
    if mxfp6_a6w4_shard_unsupported(n, k, world, flat_payloads=True) is not None:
        pytest.skip("shape does not split")
    w = _bf16_weight(n, k, seed=3)
    wq, sb, col_q, col_s = _full_packs(w)
    payloads, g = _shard_pack_gather(w, world, "rank_major", flat_payloads=True)
    assert all(t.dtype == BF16 and t.dim() == 1 for t in payloads[0])
    weight = MXFP6A6W4PrequantizedWeight.gather(*g, n, k, world, col_layout="rank_major")
    got_wq, got_sb = weight._row_pack()
    got_cq, got_cs = weight._col_pack()
    assert torch.equal(got_wq.reshape(-1), wq) and torch.equal(got_sb, sb)
    assert torch.equal(got_cq.reshape(-1), col_q) and torch.equal(got_cs.reshape(-1), col_s)
    assert torch.equal(_bytes(g[0]), wq) and torch.equal(_bytes(g[1]), sb)
    # the same bytes as the uint8 payloads of the K-major gather
    _, gk = _shard_pack_gather(w, world, "k_major", one_pass_copy_out=True)
    assert torch.equal(_bytes(g[0]), _bytes(gk[0])) and torch.equal(_bytes(g[1]), _bytes(gk[1]))


@requires_gfx950
@pytest.mark.parametrize("n,k", [(3072, 3072), (12288, 3072)])
def test_gpu_a_shard_of_64_rows_that_is_not_128_packs_the_same(n, k):
    """``flydsl_quant_mxfp4_h16_col`` packs a ``R % 128`` shard in its fused kernel and another in its fallback (its own claim: bit-identical)."""
    world = n // 192  # 192-row shards: a multiple of 64, not of 128
    if mxfp6_a6w4_shard_unsupported(n, k, world) is not None:
        pytest.skip("shape does not split")
    w = _bf16_weight(n, k, seed=5)
    wq, sb, col_q, col_s = _full_packs(w)
    _, g = _shard_pack_gather(w, world, "k_major")
    assert torch.equal(_bytes(g[0]), wq) and torch.equal(_bytes(g[1]), sb)
    assert torch.equal(_bytes(g[2]), col_q) and torch.equal(_bytes(g[3]), col_s)


@requires_gfx950
@pytest.mark.parametrize("n,k", [(3072, 3072), (12288, 3072)])
def test_gpu_an_fp32_master_shard_packs_as_its_bf16_rounding(n, k):
    w = _bf16_weight(n, k, seed=4)
    master = _fp32_master(w)
    for world in (2, 8):
        want_payloads, want = _shard_pack_gather(master.to(BF16), world, "k_major")
        got_payloads, got = _shard_pack_gather(master, world, "k_major", dtype=torch.float32)
        assert all(torch.equal(_bytes(a), _bytes(b)) for a, b in zip(got, want)), world
    # the packer is checked once: a shard of another dtype, shape or device is refused
    packer = A6W4ShardPacker(n, k, 2, torch.float32, "cuda")
    with pytest.raises(ValueError, match="this packer is for"):
        packer(master[: n // 2].to(BF16))
    with pytest.raises(ValueError, match="this packer is for"):
        packer(master[: n // 4])


def _gathered_weight(w, world, col_layout):
    _, g = _shard_pack_gather(w, world, col_layout)
    n, k = w.shape
    weight = MXFP6A6W4PrequantizedWeight.gather(*g, n, k, world, col_layout=col_layout)
    weight._test_gathered = g
    return weight


@requires_gfx950
@pytest.mark.parametrize("col_layout", ["k_major", "rank_major"])
@pytest.mark.parametrize("m,n,k", FLUX_GEMMS)
def test_gpu_gemm_fp6_on_a_gathered_weight_is_bitwise_the_bf16_weight(m, n, k, col_layout):
    """Forward, dgrad and the weight gradient of the A6W4 recipe on a weight built from gathered shard packs (world 2; the ``nn.Parameter`` a
    framework wraps it in): bitwise the bf16 weight's."""
    w = _bf16_weight(n, k)
    a = _bf16_weight(m, k, seed=9)
    ref = torch.nn.Parameter(w.clone())
    ref_out, ref_da = _run_gemm(a, ref, A6W4)
    p = torch.nn.Parameter(_gathered_weight(w, 2, col_layout))
    out, da = _run_gemm(a, p, A6W4)
    torch.cuda.synchronize()
    assert torch.equal(out, ref_out) and torch.equal(da, ref_da)
    assert p.grad is not None and type(p.grad) is torch.Tensor and torch.equal(p.grad, ref.grad)


@requires_gfx950
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_gpu_a_graph_compiled_on_one_gather_layout_serves_the_other_and_the_flat_weight(backend):
    """The layout of a gather (K-major or regrouped, the world size, what the weight owns) is not part of the compiled graph. With recompiles an
    error: one graph compiled on a K-major weight serves a rank-major one, a weight of another world size, and the weight of a flat bucket's planes (one range) of the
    same shape, each bitwise its eager result."""
    from primus_turbo.pytorch.ops import gemm_fp6

    m, n, k = 1024, 3072, 3072
    w = _bf16_weight(n, k)
    a = _bf16_weight(m, k, seed=9)
    weights = {
        "k_major_w2": _gathered_weight(w, 2, "k_major"),
        "rank_major_w2": _gathered_weight(w, 2, "rank_major"),
        "k_major_w8": _gathered_weight(w, 8, "k_major"),
        "rank_major_w4": _gathered_weight(w, 4, "rank_major"),
        "flat_one": _weight_from_planes(w, _cut_sets(n)["one"]),
    }
    params = {name: torch.nn.Parameter(wt) for name, wt in weights.items()}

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

    eager = {name: run(f, p) for name, p in params.items()}
    torch._dynamo.reset()
    try:
        with torch._dynamo.config.patch(error_on_recompile=True):
            compiled = torch.compile(f, backend=backend, fullgraph=True)
            for name in (
                "k_major_w2",
                "rank_major_w2",
                "k_major_w8",
                "rank_major_w4",
                "flat_one",
                "k_major_w2",
            ):
                got = run(compiled, params[name])
                assert all(torch.equal(g, e) for g, e in zip(got, eager[name])), name
    finally:
        torch._dynamo.reset()


@requires_gfx950
def test_gpu_refill_after_a_new_gather_matches_the_new_weights_packs():
    """A rank-major weight whose gathered buffers were filled again with another weight's slabs (what the next step's gather does) serves that weight's
    dgrad pack after ``refill``."""
    n, k, world = 3072, 3072, 2
    w1, w2 = _bf16_weight(n, k, seed=1), _bf16_weight(n, k, seed=2)
    _, g1 = _shard_pack_gather(w1, world, "rank_major")
    weight = MXFP6A6W4PrequantizedWeight.gather(*g1, n, k, world, col_layout="rank_major")
    _, g2 = _shard_pack_gather(w2, world, "rank_major")
    g1[2].copy_(g2[2])
    g1[3].copy_(g2[3])
    weight.refill(g1[2], g1[3])
    _, _, col_q, col_s = _full_packs(w2)
    assert torch.equal(weight._col_q, col_q) and torch.equal(weight._col_s, col_s)


# ---------------------------------------------------------------------------------------------------------------------
# a real two-rank all-gather of the shard packs
# ---------------------------------------------------------------------------------------------------------------------


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _two_rank_worker(rank, world, port, shapes):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    try:
        for n, k in shapes:
            w = _bf16_weight(n, k, seed=11)  # the same on every rank
            wq, sb, col_q, col_s = _full_packs(w)
            ns = n // world
            payloads = A6W4ShardPacker(n, k, world, BF16, "cuda")(w[rank * ns : (rank + 1) * ns])
            torch.cuda.synchronize()

            def gather(t, dim_one):
                flat = t.reshape(-1)
                out = torch.empty(world * flat.numel(), dtype=BF16, device="cuda")
                dist.all_gather_into_tensor(out, flat.contiguous())
                if not dim_one:
                    return out
                # what an all-gather that concatenates along dim 1 leaves: [k, world * x]
                return out.view(world, *t.shape).transpose(0, 1).reshape(t.shape[0], -1).contiguous()

            flat = A6W4ShardPacker(n, k, world, BF16, "cuda", flat_payloads=True)(
                w[rank * ns : (rank + 1) * ns]
            )
            torch.cuda.synchronize()
            for col_layout in ("flat", "rank_major", "k_major"):
                if col_layout == "flat":  # four flat payloads, a rank-major gather
                    g = tuple(gather(t, False) for t in flat)
                    weight = MXFP6A6W4PrequantizedWeight.gather(*g, n, k, world, col_layout="rank_major")
                    a, b = weight._row_pack()
                    c, d = weight._col_pack()
                    assert torch.equal(a.reshape(-1), wq) and torch.equal(b, sb), (n, k, col_layout)
                    assert torch.equal(c.reshape(-1), col_q) and torch.equal(d.reshape(-1), col_s), (
                        n,
                        k,
                        col_layout,
                    )
                    continue
                dim_one = col_layout == "k_major"
                g = (
                    gather(payloads[0], False),
                    gather(payloads[1], False),
                    gather(payloads[2], dim_one),
                    gather(payloads[3], dim_one),
                )
                weight = MXFP6A6W4PrequantizedWeight.gather(*g, n, k, world, col_layout=col_layout)
                a, b = weight._row_pack()
                c, d = weight._col_pack()
                assert torch.equal(a.reshape(-1), wq) and torch.equal(b, sb), (n, k, col_layout)
                assert torch.equal(c.reshape(-1), col_q) and torch.equal(d.reshape(-1), col_s), (
                    n,
                    k,
                    col_layout,
                )
    finally:
        dist.destroy_process_group()


@requires_gfx950
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_all_gather_of_the_shard_packs_is_the_full_packs():
    import torch.multiprocessing as mp

    shapes = [(3072, 3072), (9216, 3072), (3072, 12288), (3072, 15360), (12288, 3072)]
    mp.spawn(_two_rank_worker, args=(2, _free_port(), shapes), nprocs=2, join=True)
