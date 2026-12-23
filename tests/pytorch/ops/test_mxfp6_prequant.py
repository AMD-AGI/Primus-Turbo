###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Pre-quantized MXFP6 weight all-gather: shard packs, gather fix-up and the weight tensor that reads them.

Host only (any machine): the geometry and its refusals, the byte layout (a pure-torch model of the packers built from
``core.tilescale``'s reference packing: the shards' payloads, gathered rank-major and fixed up by the reference fix-up,
are the full weight's packs, for the Flux weight shapes), the fakes, the operand checks, and the weight tensor's dispatch
(its views, the packs it serves, the ops it refuses).

gfx950 (skipped elsewhere): the C++ packer's own bytes against the full pack for the Flux shapes, the Triton fix-up
against the reference, the plane GEMM against the one-buffer GEMM, and ``gemm_fp6`` / ``mlp_fp6`` / ``mlp_proj_fp6`` on a
pre-quantized weight against the bf16 weight, forward and backward, bit for bit.
"""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.pytorch.core.tilescale as TS
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_prequant_impl as pq_impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_prequant_impl import (
    MXFP6PrequantizedWeight,
    _bind,
    _PlanePair,
)
from primus_turbo.pytorch.kernels.quantization import quantization_fp6_prequant as pq
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_prequant import (
    MXFP6ShardPacker,
    MXFP6UnitShardPacker,
    _check_fixup_operands,
    mxfp6_prequant_fixup_reference,
    mxfp6_prequant_geometry,
    mxfp6_prequant_payloads,
    mxfp6_prequant_unsupported,
    mxfp6_shard_payloads,
)

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 packers and GEMMs require gfx950"
)

# The quantized weights of a Flux block, [N, K]: qkv, the attention outputs, the MLP up- and down-projections (double
# block), proj_mlp, the two halves of the split proj_out (single block, ``split_proj_out``).
FLUX_SHAPES = [(9216, 3072), (3072, 3072), (12288, 3072), (3072, 12288)]
UNSPLIT_PROJ_OUT = (3072, 15360)  # the single block's proj_out without the split: a K that is no power of two
WORLDS = [8]

# ---------------------------------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n,k,world,ns,np_,fix_row",
    [
        (
            12288,
            3072,
            8,
            1536,
            1536,
            False,
        ),  # whole 256-row tiles per shard: the gathered forward slab is the full one
        (9216, 3072, 8, 1152, 1280, True),
        (3072, 3072, 8, 384, 512, True),
        (3072, 12288, 8, 384, 512, True),
        (3072, 3072, 2, 1536, 1536, False),
        (3072, 3072, 16, 192, 256, True),
    ],
)
def test_geometry(n, k, world, ns, np_, fix_row):
    geo = mxfp6_prequant_geometry(n, k, world)
    assert (geo.ns, geo.np_, geo.fix_row) == (ns, np_, fix_row)
    assert geo.c0 * world == n * k // 2 and geo.c1 * world == n * k // 4
    assert geo.row_s == np_ * k // 32 and geo.col_q == k * np_ // 2 and geo.col_s == k * np_ // 32
    # every payload is an even number of bytes: it can ride a bf16 all-gather
    assert all(b % 2 == 0 for b in (geo.c0, geo.c1, geo.row_s, geo.col_q, geo.col_s))
    assert geo.full_col_bytes == (k * n // 2, k * n // 32)
    assert geo.full_row_bytes == (n * k // 2, n * k // 4, n * k // 32)


@pytest.mark.parametrize("n,k", FLUX_SHAPES + [UNSPLIT_PROJ_OUT])
def test_payload_bytes_are_below_the_bf16_weight(n, k):
    geo = mxfp6_prequant_geometry(n, k, 8)
    ratio = geo.payload_bytes / (n // 8 * k * 2)
    # 0.75 + 0.5 B/elt of codes and 2 / 32 B/elt of scales = 1.3125 B/elt against bf16's 2, plus the padded rows
    assert 0.65 < ratio < 0.85, ratio


@pytest.mark.parametrize(
    "n,k,world,match",
    [
        (3000, 3072, 8, "multiples of 256"),
        (3072, 3000, 8, "multiples of 256"),
        (3072, 3072, 7, "whole 32-row groups"),
        (3072, 3072, 0, "world size"),
        (0, 3072, 8, "multiples of 256"),
        (3072 + 256, 3072, 16, None),  # 3328 / 16 = 208 rows, not a multiple of 32
    ],
)
def test_unsupported_shapes_are_refused(n, k, world, match):
    reason = mxfp6_prequant_unsupported(n, k, world)
    assert reason is not None
    if match is not None:
        assert match in reason
    with pytest.raises(ValueError, match="pre-quantized gather"):
        mxfp6_prequant_geometry(n, k, world)


def test_supported_shape_has_no_reason():
    assert mxfp6_prequant_unsupported(12288, 3072, 8) is None


# ---------------------------------------------------------------------------------------------------------------------
# the layout, on a pure-torch model of the packers
# ---------------------------------------------------------------------------------------------------------------------


def _model_pack(
    codes6: torch.Tensor, row_scales: torch.Tensor, codes4_t: torch.Tensor, col_scales: torch.Tensor
):
    """The dual pack of a weight (or of a zero-padded shard) from unpacked codes and scales, as the packers lay it out:
    ``(row_codes, row_slab, col_codes, col_slab)``. ``codes6`` / ``row_scales``: the forward direction ``[R, K]`` /
    ``[R, K/32]``; ``codes4_t`` / ``col_scales``: the dgrad direction ``[K, C]`` / ``[K, C/32]`` (``C`` the weight's
    rows). Padding rows get zero codes and scale 127, as the packers write them."""
    return (
        TS.pack_fp6_codes(codes6),
        TS.pack_scales(row_scales, is_b=True, ilv=0),
        TS.pack_fp4_codes(codes4_t),
        TS.pack_scales(col_scales, is_b=True, ilv=TS.ts_b_ilv(col_scales.shape[1] * 32)),
    )


def _pad_cols(x: torch.Tensor, cols: int, value: int) -> torch.Tensor:
    return torch.cat([x, torch.full((x.shape[0], cols - x.shape[1]), value, dtype=x.dtype)], 1)


def _random_weight_packs(n: int, k: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    codes6 = torch.randint(0, 64, (n, k), dtype=torch.uint8, generator=g)
    row_sc = torch.randint(100, 140, (n, k // 32), dtype=torch.uint8, generator=g)
    codes4_t = torch.randint(0, 16, (k, n), dtype=torch.uint8, generator=g)
    col_sc = torch.randint(100, 140, (k, n // 32), dtype=torch.uint8, generator=g)
    return codes6, row_sc, codes4_t, col_sc


def _shard_pack(parts, geo, rank: int):
    """The model packer on rank ``rank``'s shard padded to ``geo.np_`` rows: codes 0, scale 127 beyond the shard."""
    codes6, row_sc, codes4_t, col_sc = parts
    lo, hi = rank * geo.ns, (rank + 1) * geo.ns
    return _model_pack(
        codes6[lo:hi],
        row_sc[lo:hi],
        _pad_cols(codes4_t[:, lo:hi], geo.np_, 0),
        _pad_cols(col_sc[:, lo // 32 : hi // 32], geo.np_ // 32, 127),
    )


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize("n,k", FLUX_SHAPES)
def test_gathered_payloads_are_the_full_pack(n, k, world):
    geo = mxfp6_prequant_geometry(n, k, world)
    parts = _random_weight_packs(n, k)
    full_row, full_row_s, full_col, full_col_s = _model_pack(*parts)

    shard_payloads = [mxfp6_shard_payloads(_shard_pack(parts, geo, r), geo) for r in range(world)]
    # rank-major gather of each payload: what FSDP2's all-gather leaves in each output
    gathered = [torch.cat([p[i] for p in shard_payloads]) for i in range(5)]
    g_c0, g_c1, g_row_s, g_col_q, g_col_s = gathered

    # the planes of the forward codes are gathered as they are: the two planes of the full pack
    assert torch.equal(g_c0, full_row[: n * k // 2])
    assert torch.equal(g_c1, full_row[n * k // 2 :])
    row_s, col_q, col_s = mxfp6_prequant_fixup_reference(g_row_s, g_col_q, g_col_s, geo)
    assert torch.equal(row_s, full_row_s)
    assert torch.equal(col_q, full_col.reshape(-1))
    assert torch.equal(col_s, full_col_s)
    if not geo.fix_row:
        assert torch.equal(g_row_s, full_row_s)  # no fix-up: the gathered slab is used as it is


@pytest.mark.parametrize("n,k,world", [(1024, 512, 4), (512, 256, 2), (2048, 1024, 8), (3072, 1024, 16)])
def test_gathered_payloads_are_the_full_pack_small(n, k, world):
    geo = mxfp6_prequant_geometry(n, k, world)
    parts = _random_weight_packs(n, k, seed=1)
    full_row, full_row_s, full_col, full_col_s = _model_pack(*parts)
    payloads = [mxfp6_shard_payloads(_shard_pack(parts, geo, r), geo) for r in range(world)]
    g = [torch.cat([p[i] for p in payloads]) for i in range(5)]
    assert torch.equal(torch.cat((g[0], g[1])), full_row)
    row_s, col_q, col_s = mxfp6_prequant_fixup_reference(g[2], g[3], g[4], geo)
    assert torch.equal(row_s, full_row_s) and torch.equal(col_q, full_col.reshape(-1))
    assert torch.equal(col_s, full_col_s)


def test_concatenated_one_buffer_shard_packs_are_not_the_full_pack():
    """Why the planes are gathered apart: the shards' one-buffer ``[C0, C1]`` packs do not concatenate to the full one."""
    n, k, world = 3072, 256, 8
    geo = mxfp6_prequant_geometry(n, k, world)
    parts = _random_weight_packs(n, k)
    full_row = _model_pack(*parts)[0]
    blobs = [_shard_pack(parts, geo, r)[0][: geo.ns * k * 3 // 4] for r in range(world)]
    assert not torch.equal(torch.cat(blobs), full_row)


def test_payload_views():
    geo = mxfp6_prequant_geometry(9216, 256, 8)
    parts = _random_weight_packs(9216, 256)
    packs = _shard_pack(parts, geo, 3)
    c0, c1, row_s, col_q, col_s = mxfp6_shard_payloads(packs, geo)
    assert [t.numel() for t in (c0, c1, row_s, col_q, col_s)] == [
        geo.c0,
        geo.c1,
        geo.row_s,
        geo.col_q,
        geo.col_s,
    ]
    assert sum(t.numel() for t in (c0, c1, row_s, col_q, col_s)) == geo.payload_bytes
    # the payloads are views of the shard pack: no copy
    assert c0.data_ptr() == packs[0].data_ptr()
    assert col_q.data_ptr() == packs[2].data_ptr()


# ---------------------------------------------------------------------------------------------------------------------
# fakes and operand checks
# ---------------------------------------------------------------------------------------------------------------------


def test_fakes():
    geo = mxfp6_prequant_geometry(9216, 3072, 8)
    with FakeTensorMode():
        x = torch.empty(geo.ns, geo.k, dtype=torch.float32)
        row_p, row_s, col_p, col_s = torch.ops.primus_turbo.quantize_mxfp6_weight_shard_impl(x, 9216, 8)
        assert row_p.shape == (geo.np_ * geo.k * 3 // 4,) and row_s.shape == (geo.row_s,)
        assert col_p.shape == (geo.col_q,) and col_s.shape == (geo.col_s,)
        a = torch.empty(16, dtype=torch.uint8)  # the fakes read no operand's size
        out = torch.ops.primus_turbo.gemm_fp6_planes_impl(
            a, a, a, a, a, 4096, 9216, 3072, torch.bfloat16, pq_impl._MX
        )
        assert out.shape == (4096, 9216) and out.dtype == torch.bfloat16
        assert torch.ops.primus_turbo.mxfp6_prequant_fixup_impl(a, a, a, None, a, a, 12288, 3072, 8) is None


def test_shard_packer_validation():
    with pytest.raises(ValueError, match="must be 2D"):
        pq._shard_geometry(torch.empty(8, dtype=torch.bfloat16), 3072, 8)
    with pytest.raises(TypeError, match="bf16, fp16 or fp32"):
        pq._shard_geometry(torch.empty(384, 3072, dtype=torch.int8), 3072, 8)
    with pytest.raises(ValueError, match="must have 384 rows"):
        pq._shard_geometry(torch.empty(383, 3072, dtype=torch.bfloat16), 3072, 8)
    with pytest.raises(ValueError, match="pre-quantized gather"):
        pq._shard_geometry(torch.empty(375, 3000, dtype=torch.bfloat16), 3000, 8)


def _fixup_operands(geo, **override):
    u8 = dict(dtype=torch.uint8)
    ops = dict(
        g_row_s=torch.empty(geo.world * geo.row_s, **u8),
        g_col_q=torch.empty(geo.world * geo.col_q, **u8),
        g_col_s=torch.empty(geo.world * geo.col_s, **u8),
        out_row_s=torch.empty(geo.full_row_bytes[2], **u8) if geo.fix_row else None,
        out_col_q=torch.empty(geo.full_col_bytes[0], **u8),
        out_col_s=torch.empty(geo.full_col_bytes[1], **u8),
    )
    ops.update(override)
    return ops


def test_fixup_operand_checks():
    for n in (12288, 9216):  # without and with the forward slab fix-up
        geo = mxfp6_prequant_geometry(n, 3072, 8)
        _check_fixup_operands(*_fixup_operands(geo).values(), geo)
        for name in ("g_col_q", "g_col_s", "out_col_q", "out_col_s"):
            with pytest.raises(ValueError, match=name):
                _check_fixup_operands(
                    *_fixup_operands(geo, **{name: torch.empty(16, dtype=torch.uint8)}).values(), geo
                )
        with pytest.raises(ValueError, match="g_col_q"):
            wrong = torch.empty(geo.world * geo.col_q, dtype=torch.bfloat16)
            _check_fixup_operands(*_fixup_operands(geo, g_col_q=wrong).values(), geo)
    geo = mxfp6_prequant_geometry(9216, 3072, 8)
    with pytest.raises(ValueError, match="out_row_s is required"):
        _check_fixup_operands(*_fixup_operands(geo, out_row_s=None).values(), geo)
    geo = mxfp6_prequant_geometry(12288, 3072, 8)
    with pytest.raises(ValueError, match="out_row_s must be None"):
        _check_fixup_operands(
            *_fixup_operands(geo, out_row_s=torch.empty(8, dtype=torch.uint8)).values(), geo
        )


def test_bind_by_schema():
    schema = (("a",), ("b",), ("c", 7), ("d", None))
    assert _bind((1, 2), {}, schema) == [1, 2, 7, None]
    assert _bind((1,), {"b": 5, "d": 9}, schema) == [1, 5, 7, 9]
    with pytest.raises(TypeError, match="missing argument 'b'"):
        _bind((1,), {}, schema)


@pytest.mark.parametrize(
    "op, schema",
    [
        ("mlp_fp6_fwd_impl", pq_impl._MLP_FP6_ARGS),
        ("mlp_proj_fp6_fwd_impl", pq_impl._MLP_PROJ_FP6_ARGS),
    ],
)
def test_the_dispatch_of_an_mlp_op_binds_every_argument_of_the_op(op, schema):
    """The weight tensor re-runs ``mlp_fp6_fwd_impl`` / ``mlp_proj_fp6_fwd_impl`` from ``__torch_dispatch__`` with the arguments
    bound by a hand-written schema: an argument the op gains (``merged_act_pack``) and the schema lacks would be dropped
    silently. The schema's names are the op's, in order, and every argument after the first default has a default."""
    arguments = getattr(torch.ops.primus_turbo, op).default._schema.arguments
    assert [entry[0] for entry in schema] == [a.name for a in arguments]
    seen_default = False
    for entry in schema:
        seen_default = seen_default or len(entry) == 2
        assert len(entry) == 2 or not seen_default, entry


# ---------------------------------------------------------------------------------------------------------------------
# the weight tensor
# ---------------------------------------------------------------------------------------------------------------------


def _cpu_weight(n=3072, k=3072, world=8, dtype=torch.bfloat16):
    geo = mxfp6_prequant_geometry(n, k, world)
    u8 = lambda m: torch.zeros(m, dtype=torch.uint8)  # noqa: E731
    return MXFP6PrequantizedWeight(
        u8(n * k // 2),
        u8(n * k // 4),
        u8(geo.full_row_bytes[2]),
        u8(geo.full_col_bytes[0]),
        u8(geo.full_col_bytes[1]),
        n,
        k,
        world,
        dtype,
    )


def test_weight_has_the_weights_shape_and_no_storage_of_its_own():
    w = _cpu_weight(9216, 3072)
    assert w.shape == (9216, 3072) and w.stride() == (3072, 1) and w.dtype == torch.bfloat16
    assert w.is_contiguous() and not w.requires_grad
    assert w.ndim == 2 and w.device == torch.device("cpu")


def test_weight_parameter_wrapping_and_views_keep_the_packs():
    w = _cpu_weight()
    p = torch.nn.Parameter(torch.as_strided(w, w.shape, w.stride(), 0), requires_grad=True)
    assert type(p) is MXFP6PrequantizedWeight and p.requires_grad and p.shape == w.shape
    for t in (p.detach(), w.view(w.shape), p.data):
        assert type(t) is MXFP6PrequantizedWeight
        assert t._c0 is w._c0 and t._col_q is w._col_q and t._row_s is w._row_s
    assert w.to(torch.bfloat16) is w  # no dispatch: same dtype
    with pytest.raises(NotImplementedError, match="only valid in the dtype"):
        w.to(torch.float32)
    with pytest.raises(NotImplementedError):
        w.view(3072 * 3072)


def test_weight_serves_the_packs_the_gemm_asks_for():
    w = _cpu_weight(3072, 3072)
    ops = torch.ops.primus_turbo
    row_p, row_s, col_q, col_s = ops.quantize_mxfp6_dual_impl(w, "ts_b", "fp4_b")
    assert isinstance(row_p, _PlanePair) and row_p.shape == (3072 * 3072 * 3 // 4,)
    assert row_p._c0 is w._c0 and row_p._c1 is w._c1 and row_s is w._row_s
    assert col_q is w._col_q and col_s is w._col_s
    row_p, row_s = ops.quantize_mxfp6_impl(w, 1, "ts_b")
    assert isinstance(row_p, _PlanePair)
    col_q, col_s = ops.quantize_mxfp6_impl(w, 0, "fp4_b")
    assert col_q is w._col_q


def test_weight_refuses_the_packs_it_does_not_carry():
    w = _cpu_weight()
    ops = torch.ops.primus_turbo
    with pytest.raises(RuntimeError, match="forward pack as 'ts_b'.*'aiter'"):
        ops.quantize_mxfp6_dual_impl(w, "aiter", "fp4_b")
    with pytest.raises(RuntimeError, match="dgrad pack as 'fp4_b'.*'ts_b'"):
        ops.quantize_mxfp6_dual_impl(w, "ts_b", "ts_b")
    with pytest.raises(RuntimeError, match="forward pack"):
        ops.quantize_mxfp6_impl(w, 1, "aiter")
    with pytest.raises(RuntimeError, match="dgrad pack"):
        ops.quantize_mxfp6_impl(w, 0, "aiter")


def test_weight_refuses_every_other_op():
    w = _cpu_weight()
    x = torch.zeros(8, 3072, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="no bf16 copy"):
        torch.nn.functional.linear(x, w)
    with pytest.raises(NotImplementedError, match="aten"):
        w + 1
    with pytest.raises(NotImplementedError, match="only valid in the dtype and on the device"):
        w.float()


def test_plane_pair_is_only_the_gemm_b_operand():
    c0, c1 = torch.zeros(8, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)
    pair = _PlanePair(c0, c1)
    assert pair.shape == (12,) and pair.dtype == torch.uint8
    with pytest.raises(NotImplementedError, match="only gemm_fp6_impl"):
        pair + 1


def test_tensor_flatten_round_trip():
    w = _cpu_weight(3072, 3072)
    names, ctx = w.__tensor_flatten__()
    inner = {name: getattr(w, name) for name in names}
    w2 = MXFP6PrequantizedWeight.__tensor_unflatten__(inner, ctx, w.shape, w.stride())
    assert w2.shape == w.shape and w2.dtype == w.dtype and w2._world == w._world and w2._c0 is w._c0
    pair = _PlanePair(w._c0, w._c1)
    names, ctx = pair.__tensor_flatten__()
    pair2 = _PlanePair.__tensor_unflatten__(
        {n_: getattr(pair, n_) for n_ in names}, ctx, pair.shape, pair.stride()
    )
    assert pair2._c0 is pair._c0 and pair2._c1 is pair._c1


def test_owned_buffers_follow_the_geometry():
    for n, owned_row in ((12288, False), (9216, True)):
        w = _cpu_weight(n, 3072)
        owned = w.owned_buffers
        # identity, not ``in``: tensor equality of buffers of different sizes is an error
        ids = {id(t) for t in owned}
        assert id(w._col_q) in ids and id(w._col_s) in ids and (id(w._row_s) in ids) == owned_row
        assert len(owned) == (3 if owned_row else 2)


# ---------------------------------------------------------------------------------------------------------------------
# gfx950
# ---------------------------------------------------------------------------------------------------------------------


def _config():
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format

    return Float6QuantConfig(
        dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2, default_backend=BackendType.FLYDSL_HYBRID
    )


def _bf16_weight(n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(n, k, device="cuda", dtype=torch.float32, generator=g) * 0.05).to(torch.bfloat16)


def _gather(w: torch.Tensor, world: int, dtype=None):
    """The weight of the shards' gathered payloads (rank-major concatenation), and the full weight's own packs."""
    n, k = w.shape
    shards = w.chunk(world)
    payloads = [mxfp6_prequant_payloads(s if dtype is None else s.to(dtype), n, world) for s in shards]
    gathered = [torch.cat([p[i] for p in payloads]) for i in range(5)]
    return MXFP6PrequantizedWeight.gather(*gathered, n, k, world), gathered


@requires_gfx950
@pytest.mark.parametrize("world", [8, 2])
@pytest.mark.parametrize("n,k", FLUX_SHAPES + [UNSPLIT_PROJ_OUT])
def test_gpu_gathered_packs_are_the_full_weights_packs(n, k, world):
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
        quantize_mxfp6_dual,
    )

    w = _bf16_weight(n, k)
    weight, _ = _gather(w, world)
    row_p, row_s, col_p, col_s = quantize_mxfp6_dual(w, "ts_b", "fp4_b")
    assert torch.equal(torch.cat((weight._c0, weight._c1)), row_p)
    assert torch.equal(weight._row_s, row_s)
    assert torch.equal(weight._col_q, col_p)
    assert torch.equal(weight._col_s, col_s)


@requires_gfx950
@pytest.mark.parametrize("n,k", [(9216, 3072), (12288, 3072)])
def test_gpu_fp32_shard_packs_as_its_bf16_round(n, k):
    g = torch.Generator(device="cuda").manual_seed(3)
    w32 = torch.randn(n, k, device="cuda", dtype=torch.float32, generator=g) * 0.05
    a, _ = _gather(w32, 8, dtype=None)  # fp32 shards: rounded to bf16 inside the shard packer
    b, _ = _gather(w32.to(torch.bfloat16), 8)
    for name in ("_c0", "_c1", "_row_s", "_col_q", "_col_s"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


@requires_gfx950
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "n,k,world", [(3072, 3072, 8), (12288, 3072, 8), (9216, 3072, 8), (3072, 12288, 8), (1024, 1024, 2)]
)
def test_gpu_shard_packer_writes_the_bytes_of_the_public_payloads(n, k, world, dtype):
    geo = mxfp6_prequant_geometry(n, k, world)
    packer = MXFP6ShardPacker(n, k, world, dtype, "cuda")
    for seed in (0, 1):  # the same packer on new data: nothing is kept from the call before
        shard = _bf16_weight(n, k, seed=seed)[: geo.ns].to(dtype)
        want = mxfp6_prequant_payloads(shard, n, world)
        got = packer(shard)
        assert len(got) == 5
        for g, w in zip(got, want):
            assert g.dtype == torch.bfloat16 and g.is_contiguous()
            assert torch.equal(g.view(torch.uint8), w)


@requires_gfx950
def test_gpu_shard_packer_refuses_another_shard():
    packer = MXFP6ShardPacker(3072, 3072, 8, torch.float32, "cuda")
    ok = torch.zeros(384, 3072, device="cuda", dtype=torch.float32)
    packer(ok)
    for bad in (ok.to(torch.bfloat16), ok[:383], ok[:, :2816], ok.cpu()):
        with pytest.raises(ValueError, match="this packer is for"):
            packer(bad)


def test_shard_packer_refuses_what_the_gather_cannot_take():
    with pytest.raises(ValueError, match="pre-quantized gather"):
        MXFP6ShardPacker(3000, 3072, 8, torch.bfloat16, "cuda")
    with pytest.raises(TypeError, match="bf16, fp16 or fp32"):
        MXFP6ShardPacker(3072, 3072, 8, torch.int8, "cuda")


UNIT_SPECS = [
    (9216, 3072, 8),
    (3072, 3072, 8),
    (12288, 3072, 8),
    (3072, 12288, 8),
]  # a double block's quantized weights


def _unit_shards(dtype, seed=0):
    return [_bf16_weight(n, k, seed=seed + i)[: n // w].to(dtype) for i, (n, k, w) in enumerate(UNIT_SPECS)]


def _unit_want(shards):
    return [mxfp6_prequant_payloads(s, n, w) for s, (n, _, w) in zip(shards, UNIT_SPECS)]


def _assert_unit_payloads(got, want):
    assert len(got) == len(want)
    for g_weight, w_weight in zip(got, want):
        assert len(g_weight) == 5
        for g, w in zip(g_weight, w_weight):
            assert g.dtype == torch.bfloat16 and g.is_contiguous()
            assert torch.equal(g.view(torch.uint8), w)


@requires_gfx950
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gpu_unit_packer_replays_the_bytes_of_the_public_payloads(dtype):
    packer = MXFP6UnitShardPacker([(n, k, w, dtype) for n, k, w in UNIT_SPECS], "cuda")
    shards = _unit_shards(dtype)
    _assert_unit_payloads(packer(shards), _unit_want(shards))  # the capturing call
    assert packer._graph is not None and not packer._eager
    for _ in range(2):  # a replay on the same shards
        _assert_unit_payloads(packer(shards), _unit_want(shards))
    for s in shards:  # a replay after the optimizer wrote the shards in place
        s.copy_(s.flip(0))
    _assert_unit_payloads(packer(shards), _unit_want(shards))
    assert packer._captures == 1


@requires_gfx950
def test_gpu_unit_packer_returns_the_payloads_in_place_for_the_next_call():
    packer = MXFP6UnitShardPacker([(n, k, w, torch.float32) for n, k, w in UNIT_SPECS], "cuda")
    shards = _unit_shards(torch.float32)
    first = packer(shards)
    second = packer(shards)
    assert all(a.data_ptr() == b.data_ptr() for fa, fb in zip(first, second) for a, b in zip(fa, fb))


@requires_gfx950
def test_gpu_unit_packer_captures_again_for_a_shard_at_another_address():
    packer = MXFP6UnitShardPacker([(n, k, w, torch.float32) for n, k, w in UNIT_SPECS], "cuda")
    shards = _unit_shards(torch.float32)
    packer(shards)
    moved = [s.clone() for s in shards]
    _assert_unit_payloads(packer(moved), _unit_want(moved))
    assert packer._captures == 2 and not packer._eager
    _assert_unit_payloads(packer(moved), _unit_want(moved))
    assert packer._captures == 2


@requires_gfx950
def test_gpu_unit_packer_packs_without_a_graph_for_a_unit_that_moves_every_call():
    packer = MXFP6UnitShardPacker([(n, k, w, torch.float32) for n, k, w in UNIT_SPECS], "cuda")
    shards = _unit_shards(torch.float32)
    with pytest.warns(RuntimeWarning, match="without a graph"):
        for _ in range(MXFP6UnitShardPacker.MAX_CAPTURES + 1):
            shards = [s.clone() for s in shards]
            _assert_unit_payloads(packer(shards), _unit_want(shards))
    assert packer._eager and packer._graph is None
    shards = [s.clone() for s in shards]
    _assert_unit_payloads(packer(shards), _unit_want(shards))


@requires_gfx950
def test_gpu_unit_packer_falls_back_when_the_capture_fails(monkeypatch):
    packer = MXFP6UnitShardPacker([(n, k, w, torch.float32) for n, k, w in UNIT_SPECS], "cuda")

    def no_capture(self, *args, **kwargs):
        raise RuntimeError("capture is not supported here")

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_begin", no_capture)
    shards = _unit_shards(torch.float32)
    with pytest.warns(RuntimeWarning, match="capturing the MXFP6 shard packs"):
        _assert_unit_payloads(packer(shards), _unit_want(shards))
    assert packer._eager
    _assert_unit_payloads(packer(shards), _unit_want(shards))


@requires_gfx950
def test_gpu_unit_packer_refuses_the_wrong_number_of_shards_and_another_shard():
    packer = MXFP6UnitShardPacker([(n, k, w, torch.float32) for n, k, w in UNIT_SPECS], "cuda")
    shards = _unit_shards(torch.float32)
    with pytest.raises(ValueError, match="4 shards"):
        packer(shards[:3])
    with pytest.raises(ValueError, match="this packer is for"):
        packer([shards[1], shards[0], shards[2], shards[3]])
    assert not packer._eager and packer._captures == 0  # a wrong call is an error, not a failed capture
    _assert_unit_payloads(packer(shards), _unit_want(shards))


def test_unit_packer_refuses_what_the_gather_cannot_take():
    with pytest.raises(ValueError, match="at least one weight"):
        MXFP6UnitShardPacker([], "cuda")
    with pytest.raises(ValueError, match="pre-quantized gather"):
        MXFP6UnitShardPacker([(3000, 3072, 8, torch.bfloat16), (3072, 3072, 8, torch.bfloat16)], "cuda")


@requires_gfx950
@pytest.mark.parametrize("n,k,world", [(9216, 3072, 8), (12288, 3072, 8), (3072, 12288, 8), (3072, 3072, 4)])
def test_gpu_triton_fixup_matches_the_reference(n, k, world):
    geo = mxfp6_prequant_geometry(n, k, world)
    g = torch.Generator(device="cuda").manual_seed(5)
    g_row_s = torch.randint(0, 256, (world * geo.row_s,), dtype=torch.uint8, device="cuda", generator=g)
    g_col_q = torch.randint(0, 256, (world * geo.col_q,), dtype=torch.uint8, device="cuda", generator=g)
    g_col_s = torch.randint(0, 256, (world * geo.col_s,), dtype=torch.uint8, device="cuda", generator=g)
    ref_row_s, ref_col_q, ref_col_s = mxfp6_prequant_fixup_reference(g_row_s, g_col_q, g_col_s, geo)
    out_row_s = torch.zeros(geo.full_row_bytes[2], dtype=torch.uint8, device="cuda") if geo.fix_row else None
    out_col_q = torch.zeros(geo.full_col_bytes[0], dtype=torch.uint8, device="cuda")
    out_col_s = torch.zeros(geo.full_col_bytes[1], dtype=torch.uint8, device="cuda")
    pq.mxfp6_prequant_fixup(g_row_s, g_col_q, g_col_s, out_row_s, out_col_q, out_col_s, n, k, world)
    assert torch.equal(out_col_q, ref_col_q)
    assert torch.equal(out_col_s, ref_col_s)
    if geo.fix_row:
        assert torch.equal(out_row_s, ref_row_s)


@requires_gfx950
def test_gpu_refill_rewrites_the_fixed_up_buffers():
    w = _bf16_weight(9216, 3072)
    weight, gathered = _gather(w, 8)
    want = [t.clone() for t in (weight._row_s, weight._col_q, weight._col_s)]
    for t in (weight._row_s, weight._col_q, weight._col_s):
        t.zero_()
    weight.refill(gathered[2], gathered[3], gathered[4])
    for got, ref in zip((weight._row_s, weight._col_q, weight._col_s), want):
        assert torch.equal(got, ref)


@requires_gfx950
@pytest.mark.parametrize("shape", [(9216, 3072), (3072, 3072)])
def test_gpu_refill_leaves_the_version_counters_of_saved_buffers(shape):
    # gemm_fp6's backward reads the dgrad codes it saved in the forward; a reshard and a second gather refill them
    weight, gathered = _gather(_bf16_weight(*shape), 8)
    buffers = weight.owned_buffers
    before = [t._version for t in buffers]
    weight.refill(gathered[2], gathered[3], gathered[4])
    assert [t._version for t in buffers] == before


@requires_gfx950
@pytest.mark.parametrize(
    "m,n,k", [(4096, 3072, 3072), (4352, 9216, 3072), (1024, 3072, 12288), (512, 3328, 1024)]
)
@pytest.mark.parametrize("bias", [False, True])
def test_gpu_plane_gemm_matches_the_one_buffer_gemm(m, n, k, bias):
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.core.low_precision import ScalingGranularity
    from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import gemm_fp6_impl
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
        quantize_mxfp6_dual,
    )

    a = _bf16_weight(m, k, seed=1)
    w = _bf16_weight(n, k, seed=2)
    b = _bf16_weight(1, n, seed=3).view(-1) if bias else None
    a_p, a_s, _, _ = quantize_mxfp6_dual(a, "ts_a", "fp4_a")
    row_p, row_s, _, _ = quantize_mxfp6_dual(w, "ts_b", "fp4_b")
    mx = ScalingGranularity.MX_BLOCKWISE.value
    want = gemm_fp6_impl(
        a_p, a_s, row_p, row_s, m, n, k, torch.bfloat16, mx, b, "tilescale", BackendType.FLYDSL_HYBRID.value
    )
    c0, c1 = row_p[: n * k // 2], row_p[n * k // 2 :]
    got = torch.ops.primus_turbo.gemm_fp6_planes_impl(a_p, a_s, c0, c1, row_s, m, n, k, torch.bfloat16, mx, b)
    assert torch.equal(got, want)


def _run_linear(a, w_param, config):
    """``gemm_fp6`` forward and backward on a weight parameter: ``(out, grad_a, grad_w)``."""
    from primus_turbo.pytorch.ops import gemm_fp6

    a = a.detach().clone().requires_grad_(True)
    out = gemm_fp6(a, w_param, trans_a=False, trans_b=True, config=config)
    g = (
        torch.arange(out.numel(), device=out.device, dtype=torch.float32).view_as(out).sin().to(out.dtype)
        * 0.01
    )
    out.backward(g)
    return out, a.grad, w_param.grad


@requires_gfx950
@pytest.mark.parametrize("n,k", [(9216, 3072), (3072, 3072), (12288, 3072), (3072, 12288)])
def test_gpu_gemm_fp6_on_the_gathered_weight_is_bitwise_the_bf16_weight(n, k):
    config = _config()
    w = _bf16_weight(n, k)
    weight, _ = _gather(w, 8)
    a = _bf16_weight(4096, k, seed=9)
    out_w, da_w, dw_w = _run_linear(a, torch.nn.Parameter(w.clone()), config)
    out_q, da_q, dw_q = _run_linear(a, torch.nn.Parameter(weight), config)
    assert torch.equal(out_q, out_w)
    assert torch.equal(da_q, da_w)
    assert dw_q.shape == (n, k) and torch.equal(
        dw_q, dw_w
    )  # wgrad reads no weight pack: a plain tensor of the same bits


@requires_gfx950
def test_gpu_mlp_fp6_on_the_gathered_weights_is_bitwise_the_bf16_weights():
    from primus_turbo.pytorch.ops import mlp_fp6

    config = _config()
    k, f = 3072, 12288
    w1, w2 = _bf16_weight(f, k, seed=1), _bf16_weight(k, f, seed=2)
    b1 = _bf16_weight(1, f, seed=3).view(-1)
    x = _bf16_weight(4096, k, seed=4)
    results = []
    for gathered in (False, True):
        a1, a2 = (_gather(w1, 8)[0], _gather(w2, 8)[0]) if gathered else (w1, w2)
        xs = x.clone().requires_grad_(True)
        p1, p2 = torch.nn.Parameter(a1), torch.nn.Parameter(a2)
        out = mlp_fp6(xs, p1, b1, p2, None, config)
        out.backward(torch.ones_like(out) * 0.01)
        results.append((out, xs.grad, p1.grad, p2.grad))
    for got, want in zip(*results):
        assert torch.equal(got, want)


@requires_gfx950
def test_gpu_mlp_proj_fp6_on_the_gathered_weights_is_bitwise_the_bf16_weights():
    from primus_turbo.pytorch.ops import mlp_proj_fp6

    config = _config()
    k, f, ko, h = 3072, 12288, 3072, 3072
    w1, wo, w2 = _bf16_weight(f, k, seed=1), _bf16_weight(h, ko, seed=2), _bf16_weight(h, f, seed=3)
    b1 = _bf16_weight(1, f, seed=4).view(-1)
    x, o = _bf16_weight(4096, k, seed=5), _bf16_weight(4096, ko, seed=6)
    results = []
    for gathered in (False, True):
        ws = [_gather(t, 8)[0] if gathered else t for t in (w1, wo, w2)]
        xs, os_ = x.clone().requires_grad_(True), o.clone().requires_grad_(True)
        p1, po, p2 = (torch.nn.Parameter(t) for t in ws)
        out = mlp_proj_fp6(xs, p1, b1, os_, po, p2, None, config)
        out.backward(torch.ones_like(out) * 0.01)
        results.append((out, xs.grad, os_.grad, p1.grad, po.grad, p2.grad))
    for got, want in zip(*results):
        assert torch.equal(got, want)


@requires_gfx950
def test_gpu_mlp_proj_fp6_merged_act_pack_and_colsum_on_the_gathered_weights(monkeypatch):
    """``merged_act_pack`` and ``triton_colsum`` reach ``mlp_proj_fp6`` through the weight tensor's dispatch: the pair packer
    runs (once per call) on the gathered weights, and the output and the gradients are bitwise those of the bf16 weights with
    the same two options."""
    from primus_turbo.pytorch.kernels.gemm import mlp_proj_fp6_impl as proj_impl
    from primus_turbo.pytorch.ops import mlp_proj_fp6

    config = _config()
    k, f, ko, h = 3072, 12288, 3072, 3072
    w1, wo, w2 = _bf16_weight(f, k, seed=1), _bf16_weight(h, ko, seed=2), _bf16_weight(h, f, seed=3)
    b1 = _bf16_weight(1, f, seed=4).view(-1)
    x, o = _bf16_weight(4096, k, seed=5), _bf16_weight(4096, ko, seed=6)
    pair_calls = []
    real_pair = proj_impl.quantize_mxfp6_pair_dual
    monkeypatch.setattr(
        proj_impl, "quantize_mxfp6_pair_dual", lambda *a, **kw: pair_calls.append(1) or real_pair(*a, **kw)
    )
    results = []
    for gathered in (False, True):
        pair_calls.clear()
        ws = [_gather(t, 8)[0] if gathered else t for t in (w1, wo, w2)]
        xs, os_ = x.clone().requires_grad_(True), o.clone().requires_grad_(True)
        p1, po, p2 = (torch.nn.Parameter(t) for t in ws)
        out = mlp_proj_fp6(xs, p1, b1, os_, po, p2, None, config, merged_act_pack=True, triton_colsum=True)
        out.backward(torch.ones_like(out) * 0.01)
        assert len(pair_calls) == 1, gathered
        results.append((out, xs.grad, os_.grad, p1.grad, po.grad, p2.grad))
    for got, want in zip(*results):
        assert torch.equal(got, want)


@requires_gfx950
def test_gpu_weight_refuses_a_gemm_that_would_need_the_bf16_weight():
    w = _bf16_weight(3072, 3072)
    weight, _ = _gather(w, 8)
    x = _bf16_weight(512, 3072, seed=1)
    with pytest.raises(NotImplementedError, match="no bf16 copy"):
        torch.nn.functional.linear(x, weight)
