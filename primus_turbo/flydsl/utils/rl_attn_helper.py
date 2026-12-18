###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Helpers of the batch-invariant RL flash-attention forward (rl_attention_fwd.py), forked from
attn_helper_stock.py.

The one semantic change is in ``rebase_if_needed``: the reference rebase stays a wave-uniform
branch, but inside it only the rows whose own tile maximum outran their own reference move. The
others take an exact identity (shift 0, rescale 1, reference kept), which is what they compute when
the branch is not taken. A row's sequence of references, and so its bits, then depends only on its
own scores and the absolute tile order, not on which rows share its wave, which differs between
training, chunked prefill and decode.

The second change is accuracy: Q stays unscaled in bf16, QK accumulates from zero, and each score
becomes fma(q.k, log2(e) * softmax_scale, -reference) in fp32 (``_finish_scores``). The stock
kernel rounds log2(e) * softmax_scale * Q to bf16 before the MFMA instead, which moves logits in
the hundreds by whole units. The extra fma per score is the cost. Q_PRESCALE (kernel option
SCORE_SCALE=bf16) restores the stock scoring: Q pre-scaled and rounded to bf16, the reference seeding
the MFMA accumulator, no per-score op afterwards. The two give different bits.

HAS_VIS adds visibility intervals: query row t sees keys [lo[t], hi[t]] of its own sequence (global
key indices, converted here by subtracting the sequence's first key). A workgroup walks the tiles
from its rows' smallest lo to their largest hi with the windowed pipeline; a tile that every row of
a wave sees entirely skips the mask, others mask per element. Per-32-row-group bounds (min lo,
max lo, min hi, max hi, sequence-relative after the subtraction) come precomputed in VisGroup.

PAGE_SIZE > 0 (a multiple of the 64-key tile) reads K/V from a paged cache
[num_blocks, PAGE_SIZE, Hkv, D] through BlockTable [num_seqs, max_blocks]: each tile lies in one
page, so a tile load is one block-table lookup and a buffer descriptor based at that page row,
sized to the tile's keys below the sequence length (slots past it read 0, never cache garbage).
CuSeqKv is then the exclusive cumulative sum of the per-sequence key counts.

GQA_PACK (decode mode, with HAS_VIS): the rows of a workgroup are (token, head) pairs of one KV
head's query group, row r = token r // G, head kv_head * G + r % G, so each K/V tile is read once
per KV head instead of once per query head. A row's arithmetic does not depend on which rows share
its tile, so packed and unpacked launches give the same bits. Causal and windowed attention reach
this mode as intervals, so every mask and tile-range decision comes from the row bounds.

SEGMENT_TILES > 0 splits the keys into fixed absolute segments of that many tiles. A row's state
(reference, row sum, accumulator) restarts empty at every segment start and is merged, in segment
order, into an outer state carried beside it; the tile that opens a segment computes its scores
without the old reference shift, as a program that starts at that segment does. So a split-KV
launch (one program per segment, merged in the same order with the same arithmetic) gives the same
bits as one program walking every segment. Merging into an empty outer state is exact, so a row
whose keys lie in one segment is unchanged.

SPLIT (with SEGMENT_TILES and HAS_VIS: packed decode, or unpacked prefill with one query head per
workgroup; the grid's heads are SPLIT_HEADS, KV heads packed and query heads unpacked) runs the
same walk with every row's
interval clipped to a run of consecutive segments and stores the (reference, row sum, accumulator)
of each of its segments to that segment's workspace slot instead of the output: it stores each
finished segment and restarts the row state, every slot first written as an empty segment (the
merge is not associative in floating point, so the partials must stay per segment). The grid has
a fixed number of programs per (sequence, split head), independent of max_seqlen_k (grid x =
SPLIT_HEADS x programs); each program's run, ceil(segments / programs) segments, follows the sequence's own
length on the device, so one launch configuration fits every context length (a HIP graph). MERGE loads those partials, merges them in
segment order with ``merge_segment``, and finishes through the same normalize / store code as a
full walk. The merge uses exact IEEE arithmetic (no fast-math), so the two kernels cannot fuse or
reorder it differently.
"""

import math as host_math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import ArithValue
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from primus_turbo.flydsl.utils import buffer_ops
from primus_turbo.flydsl.utils.prims import LOG2E

# FlyDSL's on-disk kernel cache hashes the kernel/launcher source, helpers from their own directory
# and closure scalars -- not this module (nor prims.py), so code emitted from here reaches that key
# only through DualwaveSwpTraits.cache_tag. Bump it with any change here that alters a generated
# kernel, or a warm cache keeps serving the old one.
CODEGEN_REV = ("rl", 19)

# Sentinel bound of an empty 32-row group (no visible key): above any key position.
VIS_EMPTY = 1 << 30

# Room a later key has above a tile's row max before it forces another rebase.
REF_MARGIN = 96.0

# A reference at or below this is still the -3e38 floor of a row that has met no live key yet.
# Such a row seeds its QK with 0: seeding -reference would swamp every score it accumulates.
SEED_FLOOR_LIMIT = -1.0e30

# Slack on the Cauchy-Schwarz logit bound: the fp32 norm reductions on both sides, plus the
SCORE_BOUND_SLACK = 1.0 + 2.0**-6
SCORE_BOUND_KV_CHUNKS = 8
# Head dims the bound gate is armed for. Above it the kernel keeps the exact per-tile trigger
SCORE_BOUND_HEAD_DIM_MAX = 64


def _wave_any(cond):
    """Wave-uniform "some lane satisfies cond", as one ballot and one compare."""
    mask = rocdl.ballot(fx.Int64.ir_type, as_mlir_value(cond))
    return ArithValue(fx.Int64(mask) != fx.Int64(0))


def _for_index(start, stop, body):
    """Dynamic ``for i in range(start, stop): body(i)`` over index Values, carrying nothing."""
    from flydsl._mlir.dialects import scf

    op = scf.ForOp(as_mlir_value(fx.Index(start)), as_mlir_value(fx.Index(stop)), as_mlir_value(fx.Index(1)))
    with ir.InsertionPoint(op.body):
        body(fx.Index(op.induction_variable))
        scf.YieldOp([])


def _if_wave(cond, vals, then_fn):
    """Wave-uniform branch yielding ``vals``; the else arm passes them through."""
    from flydsl._mlir.dialects import scf

    _v = [as_mlir_value(v) for v in vals]
    op = scf.IfOp(as_mlir_value(cond), [x.type for x in _v], has_else=True)
    with ir.InsertionPoint(op.regions[0].blocks[0]):
        scf.YieldOp([as_mlir_value(x) for x in then_fn()])
    if not op.regions[1].blocks:
        op.regions[1].blocks.append()
    with ir.InsertionPoint(op.regions[1].blocks[0]):
        scf.YieldOp(_v)
    return list(op.results)


def _opaque_f32(value):
    """``value`` through an empty asm statement. A branch arm yielding constants is turned by LLVM
    into a select of every yielded register after the join, run on every iteration; a value LLVM
    cannot fold or hoist keeps the join a phi, so the moves run only on the taken path."""
    v = as_mlir_value(value)
    return llvm.inline_asm(v.type, [v], "", "=v,0", has_side_effects=True)


def dtype_to_elem_type(dtype_str: str):
    if dtype_str == "f32":
        return fx.Float32
    if dtype_str == "f16":
        return fx.Float16
    if dtype_str == "bf16":
        return fx.BFloat16
    if dtype_str == "fp8":
        return fx.Float8E4M3FN
    raise ValueError(f"unsupported dtype: {dtype_str!r} (expected 'f32', 'f16', 'bf16', or 'fp8')")


# s_waitcnt bitfield encoding
_VMCNT_LO_MASK = 0xF
_LGKMCNT_EXPCNT_BASE = 0x3F70
_VMCNT_HI_SHIFT = 14
_VMCNT_HI_MASK = 0x3

_LDS_ALIAS_DOMAIN = '#llvm.alias_scope_domain<id = "flydsl.dualwave_swp.lds">'

# Wait and low-level ROCDL wrappers


def _waitcnt_vm_n(n):
    """Emit s_waitcnt vmcnt(n) only (lgkmcnt=63, expcnt=7)."""
    val = (n & _VMCNT_LO_MASK) | _LGKMCNT_EXPCNT_BASE | (((n >> 4) & _VMCNT_HI_MASK) << _VMCNT_HI_SHIFT)
    rocdl.s_waitcnt(val)


def _s_waitcnt(val):
    rocdl.s_waitcnt(val)


def _sched_barrier(val):
    rocdl.sched_barrier(val)


def _s_barrier():
    rocdl.s_barrier()


def _s_setprio(val):
    rocdl.s_setprio(val)


def _dualwave_sync_barrier():
    rocdl.s_barrier()


def _s_nop(x):
    if not isinstance(x, int) or not 0 <= x <= 15:
        raise ValueError("s_nop immediate must be a Python int in [0, 15]")
    llvm.inline_asm(ir.Type.parse("!llvm.void"), [], f"s_nop {x}", "", has_side_effects=True)


def _ds_read_tr16_b64(traits, result_type, base_ptr, imm_bytes, buf_id):
    """gfx950 ds_read_b64_tr_b16 at a constant byte offset from a per-lane V base.
    Emitted as the rocdl op, not inline asm: the op carries a real LDS memory effect so
    SIInsertWaitcnts places lgkmcnt itself, whereas asm would need hand-written waits.
    """
    scope_name = _dualwave_lds_scope("v", buf_id)
    ptr = buffer_ops.get_element_ptr(base_ptr, byte_offset=int(imm_bytes), elem_type=T.i8)
    return rocdl.ds_read_tr16_b64_(
        result_type,
        as_mlir_value(ptr),
        alias_scopes=_dualwave_lds_alias_scopes(scope_name),
        noalias_scopes=_dualwave_lds_noalias_scopes(scope_name, traits.LDS_SCOPE_NAMES),
    )


# Arithmetic and inline-asm primitives


def _fadd(a, b, fm_fast):
    return arith.addf(as_mlir_value(a), as_mlir_value(b), fastmath=fm_fast)


def _fsub(a, b, fm_fast):
    return arith.subf(as_mlir_value(a), as_mlir_value(b), fastmath=fm_fast)


def _fmul(a, b, fm_fast):
    return arith.mulf(as_mlir_value(a), as_mlir_value(b), fastmath=fm_fast)


def _fmax(a, b, fm_fast):
    return arith.MaxNumFOp(as_mlir_value(a), as_mlir_value(b), fastmath=fm_fast).result


def _fmin(a, b, fm_fast):
    return arith.MinNumFOp(as_mlir_value(a), as_mlir_value(b), fastmath=fm_fast).result


def _mfma_acc(a, b, c, _mma_atom, mfma_acc_vec_type):
    return fly.mma_atom_call_ssa([mfma_acc_vec_type], _mma_atom, a, b, c)


def _concat_vectors(lhs, rhs):
    lhs_vec = Vec(lhs)
    rhs_vec = Vec(rhs)
    return lhs_vec.shuffle(
        rhs_vec,
        list(range(lhs_vec.numel)) + [lhs_vec.numel + i for i in range(rhs_vec.numel)],
    )


def _bitcast_i32(value):
    return as_mlir_value(ArithValue(value).bitcast(fx.Int32.ir_type))


def _bitcast_f32(value):
    return as_mlir_value(ArithValue(value).bitcast(fx.Float32.ir_type))


def _apply_dualwave_mask_pair(s_values, rel_i32, neg_inf_i32, pair_thresholds, cmp):
    for p in range_constexpr(len(pair_thresholds)):
        thr_x, thr_y = pair_thresholds[p]
        idx_x = p * 2
        idx_y = p * 2 + 1
        x_bits = _bitcast_i32(s_values[idx_x])
        y_bits = _bitcast_i32(s_values[idx_y])
        asm_str = (
            f"v_cmp_{cmp}_i32_e64 $0, $6, {int(thr_x)}\n\t"
            f"v_cmp_{cmp}_i32_e64 $1, $6, {int(thr_y)}\n\t"
            "v_cndmask_b32_e64 $2, $4, $7, $0\n\t"
            "v_cndmask_b32_e64 $3, $5, $7, $1"
        )
        ret_struct_ty = ir.Type.parse("!llvm.struct<(i64, i64, i32, i32)>")
        ret = llvm.inline_asm(
            ret_struct_ty,
            [
                as_mlir_value(x_bits),
                as_mlir_value(y_bits),
                as_mlir_value(rel_i32),
                as_mlir_value(neg_inf_i32),
            ],
            asm_str,
            "=s,=s,=v,=v,2,3,v,v,~{vcc}",
            has_side_effects=True,
        )
        new_x = llvm.extractvalue(T.i32, ret, [2])
        new_y = llvm.extractvalue(T.i32, ret, [3])
        s_values[idx_x] = _bitcast_f32(new_x)
        s_values[idx_y] = _bitcast_f32(new_y)


def _swap_halves(dw):
    pair_i32_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    swapped = rocdl.permlane32_swap(pair_i32_ty, as_mlir_value(dw), as_mlir_value(dw), False, False)
    lo_res = llvm.extractvalue(T.i32, swapped, [0])
    hi_res = llvm.extractvalue(T.i32, swapped, [1])
    return lo_res, hi_res


def _o_pack_2dw(traits, v_o, dc, store_group, elem_dtype):
    r_base = store_group * 4
    if const_expr(traits.DTYPE_STR == "bf16"):
        lo = rocdl.cvt_pk_bf16_f32(
            Vec(v_o[dc])[r_base],
            Vec(v_o[dc])[r_base + 1],
        )
        hi = rocdl.cvt_pk_bf16_f32(
            Vec(v_o[dc])[r_base + 2],
            Vec(v_o[dc])[r_base + 3],
        )
        return lo, hi

    o_f16 = []
    for i in range_constexpr(4):
        o_f16.append(fx.Float32(Vec(v_o[dc])[r_base + i]).to(elem_dtype))
    pack = Vec.from_elements(o_f16, elem_dtype).bitcast(fx.Int32)
    return as_mlir_value(pack[0]), as_mlir_value(pack[1])


def _packed_o_128_vec(traits, v_o, dc, g, lane_div_32, elem_dtype):
    d0_a, d1_a = _o_pack_2dw(traits, v_o, dc, 2 * g, elem_dtype)
    d0_b, d1_b = _o_pack_2dw(traits, v_o, dc, 2 * g + 1, elem_dtype)
    is_hi_half = ArithValue(lane_div_32 != fx.Index(0))
    y0_a_lo, y0_a_hi = _swap_halves(d0_a)
    y1_a_lo, y1_a_hi = _swap_halves(d1_a)
    y0_b_lo, y0_b_hi = _swap_halves(d0_b)
    y1_b_lo, y1_b_hi = _swap_halves(d1_b)
    y0_a, y1_a = is_hi_half.select(y0_a_lo, y0_a_hi), is_hi_half.select(y1_a_lo, y1_a_hi)
    y0_b, y1_b = is_hi_half.select(y0_b_lo, y0_b_hi), is_hi_half.select(y1_b_lo, y1_b_hi)
    w0 = is_hi_half.select(y0_b, as_mlir_value(d0_a))
    w1 = is_hi_half.select(y1_b, as_mlir_value(d1_a))
    w2 = is_hi_half.select(as_mlir_value(d0_b), y0_a)
    w3 = is_hi_half.select(as_mlir_value(d1_b), y1_a)
    return Vec.from_elements([fx.Int32(w) for w in (w0, w1, w2, w3)], fx.Int32)


def _anchor_v_o(traits, v_o):
    """Pin v_o accumulators at the current source position."""
    irs = [as_mlir_value(v_o[dc]) for dc in range_constexpr(len(v_o))]
    ret_ty = ir.Type.parse(f"!llvm.struct<({', '.join([f'vector<{traits.ACC_W}xf32>'] * len(irs))})>")
    constraints = ",".join(["=v"] * len(irs) + [str(i) for i in range(len(irs))])
    ret = llvm.inline_asm(ret_ty, irs, "", constraints, has_side_effects=True)
    return [llvm.extractvalue(irs[i].type, ret, [i]) for i in range(len(irs))]


def _score_lists_to_vecs(v_s_lists):
    s_lo, s_hi = v_s_lists
    return (
        Vec.from_elements([as_mlir_value(v) for v in s_lo], fx.Float32).ir_value(),
        Vec.from_elements([as_mlir_value(v) for v in s_hi], fx.Float32).ir_value(),
    )


def _reduce_score_pair(v_s, initial, reducer, fm_fast, n=16):
    s_lo, s_hi = v_s
    acc = initial
    for r in range_constexpr(n):
        acc = reducer(acc, s_lo[r], fm_fast)
    for r in range_constexpr(n):
        acc = reducer(acc, s_hi[r], fm_fast)
    return acc


def _reduce_vec_tree(vec, width, reducer, fm_fast):
    """Fold a power-of-two vector down to one lane-local scalar, halving the width each step so the reduction is log-depth and every step is one packed op."""
    cur = Vec(vec)
    while width > 1:
        half = width // 2
        lo = Vec(cur.shuffle(cur, [i for i in range(half)]).ir_value())
        hi = Vec(cur.shuffle(cur, [half + i for i in range(half)]).ir_value())
        cur = Vec(reducer(lo, hi, fm_fast))
        width = half
    return cur[0]


def _reduce_score_tree(v_s, reducer, fm_fast, n=16):
    cur = [half[r] for half in v_s for r in range_constexpr(n)]
    while len(cur) > 1:
        nxt = []
        for i in range_constexpr(0, len(cur), 3):
            grp = cur[i : i + 3]
            acc = grp[0]
            for x in grp[1:]:
                acc = reducer(acc, x, fm_fast)
            nxt.append(acc)
        cur = nxt
    return cur[0]


def _lane_pair_reduce(v, reducer, fm_fast):
    v_i32 = _bitcast_i32(v)
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    swapped = rocdl.permlane32_swap(pair_ty, v_i32, v_i32, False, True)
    lhs_i32 = llvm.extractvalue(T.i32, swapped, [0])
    rhs_i32 = llvm.extractvalue(T.i32, swapped, [1])
    return reducer(_bitcast_f32(lhs_i32), _bitcast_f32(rhs_i32), fm_fast)


def _lane_quad_reduce(v, reducer, fm_fast):
    """16-row layout: a row's scores sit in lanes n, n + 16, n + 32, n + 48."""
    v = _lane_pair_reduce(v, reducer, fm_fast)
    v_i32 = _bitcast_i32(v)
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    swapped = rocdl.permlane16_swap(pair_ty, v_i32, v_i32, False, True)
    lhs_i32 = llvm.extractvalue(T.i32, swapped, [0])
    rhs_i32 = llvm.extractvalue(T.i32, swapped, [1])
    return reducer(_bitcast_f32(lhs_i32), _bitcast_f32(rhs_i32), fm_fast)


# Descriptor, LDS, and buffer helpers


def _lds_alias_scope_array(names):
    attrs = [f'#llvm.alias_scope<id = "{name}", domain = {_LDS_ALIAS_DOMAIN}>' for name in names]
    return ir.Attribute.parse(f"[{', '.join(attrs)}]")


def _dualwave_lds_scope(kind, buf_id):
    return f"lds_{kind}{buf_id}"


def _dualwave_lds_alias_scopes(name):
    return _lds_alias_scope_array([name])


def _dualwave_lds_noalias_scopes(name, scope_names):
    return _lds_alias_scope_array([scope_name for scope_name in scope_names if scope_name != name])


def _cu_load(div, idx, cu_atom, cu_v1i32):
    v = fly.copy_atom_call_ssa([cu_v1i32], cu_atom, fx.slice(div, (None, fx.Int32(idx))))
    return fx.Index(Vec(v, (1,), fx.Int32)[0])


def _load_k_pack_aligned(traits, lds_kv_base_ptr, elem_idx, buf_id, kv_mfma_pack_type):
    scope_name = _dualwave_lds_scope("k", buf_id)
    byte_offset = elem_idx * traits.BF16_BYTES
    ptr = buffer_ops.get_element_ptr(lds_kv_base_ptr, byte_offset=byte_offset, elem_type=T.i8)
    return llvm.LoadOp(
        kv_mfma_pack_type,
        ptr,
        alignment=16,
        alias_scopes=_dualwave_lds_alias_scopes(scope_name),
        noalias_scopes=_dualwave_lds_noalias_scopes(scope_name, traits.LDS_SCOPE_NAMES),
    ).result


def _buffer_store_128(pack_i32_vec, elem_index, _o_store_reg_128, _store_atom_128, o_div):
    fx.memref_store_vec(pack_i32_vec, _o_store_reg_128)
    fx.copy(_store_atom_128, _o_store_reg_128, fx.slice(o_div, (None, fx.Int32(elem_index))))


# Mapping and address helpers


def _k_buf_base(traits, buf_id):
    if const_expr(isinstance(buf_id, int)):
        return traits.DUALWAVE_SWP_K_BUF_BASE[buf_id]
    return buf_id * traits.DUALWAVE_SWP_KV_PER_BUFFER


def _v_buf_base(traits, buf_id):
    if const_expr(isinstance(buf_id, int)):
        return traits.DUALWAVE_SWP_V_BUF_BASE[buf_id]
    return traits.SMEM_K_TILE_ELEMS + buf_id * traits.DUALWAVE_SWP_KV_PER_BUFFER


class DualwaveSwpTraits:
    """Pure compile-time tile/layout constants for gfx950 DUALWAVE_SWP."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    @property
    def cache_tag(self):
        return (
            CODEGEN_REV,
            self.NUM_HEADS_Q,
            self.NUM_HEADS_KV,
            self.HEAD_DIM,
            self.BLOCK_M,
            self.Q_HEADS_PER_WG,
            self.CAUSAL,
            self.DTYPE_STR,
            self.WAVES_PER_EU,
            self.DAZ,
            self.DUALWAVE_SWP_MFMA_ROWSUM,
            self.DUALWAVE_SWP_SETPRIO,
            self.DUALWAVE_SWP_ENABLE_STAGGER,
            self.EMIT_LSE,
            self.WINDOW_LEFT,
            self.VARLEN,
            self.CROSS_SEQLEN,
            self.SBHD,
            self.HAS_SINK,
            self.HAS_VIS,
            self.PAGE_SIZE,
            self.GQA_PACK,
            self.SEGMENT_TILES,
            self.SPLIT_MODE,
            self.ROWS_PER_WAVE,
            self.SEQ_MAJOR,
            self.KV_CACHE_AUX,
            self.Q_PRESCALE,
            self.LSE_EXACT,
            self.IMPLICIT_VIS,
        )


def _make_dualwave_swp_traits(
    num_heads,
    num_kv_heads,
    head_dim,
    causal=True,
    dtype_str="bf16",
    waves_per_eu=2,
    daz=True,
    dualwave_swp_setprio=True,
    dualwave_swp_enable_stagger=True,
    varlen=False,
    cross_seqlen=False,
    emit_lse=False,
    window_left=-1,
    block_m=None,
    gqa_merge=None,
    sbhd=False,
    has_sink=False,
    has_vis=False,
    page_size=0,
    gqa_pack=False,
    segment_tiles=0,
    split_mode=0,
    rows_per_wave=32,
    seq_major=False,
    kv_cache_aux=0,
    implicit_vis=False,
    q_prescale=False,
    lse_exact=False,
):
    """Build gfx950 DUALWAVE_SWP compile-time layout traits."""
    rows_per_wave = int(rows_per_wave)
    assert rows_per_wave in (16, 32), rows_per_wave
    warp_size = 64
    # Windowed default BLOCK_M=64 (fewer masked KV tiles; also avoids waves_per_eu=4).
    # Dense default stays 256. Callers can still pass block_m explicitly.
    if block_m is None:
        block_m = 64 if int(window_left) >= 0 else 256
    wave_row_groups = block_m // rows_per_wave
    block_n = 64
    k_sub_n = 32
    # 32 rows: 32x32x16 MFMAs (k 16); 16 rows: 16x16x32 (k 32).
    k_step_qk = 16 if rows_per_wave == 32 else 32
    d_chunk = 32
    gqa_group_size = num_heads // num_kv_heads

    # Global K/V DMA is 16B per lane; D_128B_SIZE is one 128B row in bf16 elements.
    bf16_bytes = 2
    d_128b_size = 64
    smem_linear_wave = warp_size * 16 // bf16_bytes
    smem_n_per_wave = smem_linear_wave // d_128b_size
    smem_n_rpt = block_n // smem_n_per_wave
    # Two q-heads of one kv-head share a CTA and thus one K/V LDS tile. Capped at SMEM_N_RPT
    # waves, one LDS line each, so the DMA still splits evenly.
    if gqa_merge is None:
        gqa_merge = (
            not dualwave_swp_enable_stagger and gqa_group_size % 2 == 0 and 2 * wave_row_groups <= smem_n_rpt
        )
    q_heads_per_wg = 2 if gqa_merge else 1
    num_waves = wave_row_groups * q_heads_per_wg
    smem_d_rpt = head_dim // d_128b_size
    # K/V LDS tiles are wave-linear rows with padding to avoid bank-aligned repeats.
    smem_k_line_stride = smem_linear_wave + 16 // bf16_bytes
    smem_v_line_stride = smem_linear_wave + 64 // bf16_bytes
    smem_k_tile_elems = smem_n_rpt * smem_d_rpt * smem_k_line_stride
    smem_v_tile_elems = smem_n_rpt * smem_d_rpt * smem_v_line_stride
    dualwave_swp_kv_per_buffer = smem_k_tile_elems + smem_v_tile_elems
    varlen = bool(varlen)
    cross_seqlen = bool(cross_seqlen)
    # The running row sum lives in an MFMA accumulator fed by a ones A operand instead of a
    # VALU fold.
    # The ones-operand MFMA row sum folds the half-wave partner too, so it replaces a
    # permlane pair reduce per tile. Online needs its running sum corrected when the row
    # maximum moves, which is a multiply on the accumulator -- no reason to give it up.
    dualwave_swp_mfma_rowsum = True
    # Splitting the K/V LDS reads across the memory/compute cluster boundary keeps the main
    # loop inside the 4-waves-per-SIMD register budget, so ask for that budget instead of the
    # caller's floor. Stagger spends the same scheduling slack, so it keeps it.
    if (
        not dualwave_swp_enable_stagger
        and dualwave_swp_mfma_rowsum
        and head_dim == 64
        and block_m in (128, 256)
    ):
        waves_per_eu = max(waves_per_eu, 4)

    return DualwaveSwpTraits(
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        WARP_SIZE=warp_size,
        NUM_WAVES=num_waves,
        BLOCK_SIZE=num_waves * warp_size,
        WAVE_ROW_GROUPS=wave_row_groups,
        Q_HEADS_PER_WG=q_heads_per_wg,
        ROWS_PER_WAVE=rows_per_wave,
        HEAD_DIM=head_dim,
        K_STEP_QK=k_step_qk,
        K_STEPS_QK=head_dim // k_step_qk,
        D_CHUNK=d_chunk,
        D_CHUNKS=head_dim // d_chunk,
        # Per lane: scores per 32-key half, floats per accumulator tile, accumulator tiles.
        SCORES_HALF=16 if rows_per_wave == 32 else 8,
        ACC_W=16 if rows_per_wave == 32 else 4,
        ACC_TILES=head_dim // d_chunk if rows_per_wave == 32 else head_dim // 16,
        ACC_FLOATS=head_dim * rows_per_wave // warp_size,
        PV_K_STEPS=k_sub_n // 16 if rows_per_wave == 32 else 1,
        MFMA_LANE_K=8,
        NUM_HEADS_Q=num_heads,
        NUM_HEADS_KV=num_kv_heads,
        GQA_GROUP_SIZE=gqa_group_size,
        CAUSAL=causal,
        DTYPE_STR=dtype_str,
        WAVES_PER_EU=waves_per_eu,
        DAZ=bool(daz),
        DUALWAVE_SWP_MFMA_ROWSUM=dualwave_swp_mfma_rowsum,
        DUALWAVE_SWP_SETPRIO=bool(dualwave_swp_setprio),
        DUALWAVE_SWP_ENABLE_STAGGER=bool(dualwave_swp_enable_stagger),
        EMIT_LSE=bool(emit_lse),
        WINDOW_LEFT=int(window_left),
        HAS_VIS=bool(has_vis),
        PAGE_SIZE=int(page_size),
        GQA_PACK=bool(gqa_pack),
        SEGMENT_TILES=int(segment_tiles),
        SPLIT_MODE=int(split_mode),
        # Heads the grid's x axis spans per SPLIT program (KV heads packed, query heads unpacked).
        SPLIT_HEADS=num_kv_heads if gqa_pack else num_heads // q_heads_per_wg,
        SEQ_MAJOR=bool(seq_major),
        # Cache-policy bits of paged K / V loads (gfx950: 1 = sc0, 2 = nt); 0 keeps the copy atom.
        KV_CACHE_AUX=int(kv_cache_aux),
        # Score scaling: False = fp32 after the QK MFMA; True = stock, Q pre-scaled in bf16.
        Q_PRESCALE=bool(q_prescale),
        # Second, fp32 row sum of the unrounded probabilities for the LSE (element 1 of the MFMA row-sum
        # accumulator, minus its bf16 row sum in element 0).
        LSE_EXACT=bool(lse_exact),
        # Visibility of unmasked causal paged calls computed in the kernel (no metadata launch):
        # CuSeqKv then holds the per-sequence key counts, and VisLo / VisHi / VisGroup are unused.
        IMPLICIT_VIS=bool(implicit_vis),
        VARLEN=varlen,
        CROSS_SEQLEN=cross_seqlen,
        SBHD=bool(sbhd),
        HAS_SINK=bool(has_sink),
        DEFAULT_STRIDE_Q_N=num_heads * head_dim,
        DEFAULT_STRIDE_KV_N=num_kv_heads * head_dim,
        DMA_BYTES=16,
        BF16_BYTES=bf16_bytes,
        D_128B_SIZE=d_128b_size,
        VEC_KV=8,
        SMEM_N_RPT=smem_n_rpt,
        SMEM_D_RPT=smem_d_rpt,
        SMEM_K_LINE_STRIDE=smem_k_line_stride,
        SMEM_V_LINE_STRIDE=smem_v_line_stride,
        SMEM_K_TILE_ELEMS=smem_k_tile_elems,
        DUALWAVE_SWP_KV_PER_BUFFER=dualwave_swp_kv_per_buffer,
        LDS_KV_TOTAL_SIZE=2 * dualwave_swp_kv_per_buffer,
        DUALWAVE_SWP_K_BUF_BASE=(0, dualwave_swp_kv_per_buffer),
        DUALWAVE_SWP_V_BUF_BASE=(smem_k_tile_elems, smem_k_tile_elems + dualwave_swp_kv_per_buffer),
        # K LDS->VGPR reads: hi half jumps one N strip; ks uses inner then d_rpt stride.
        K_LDS_TO_REG_N_STRIP_STRIDE=256,
        K_LDS_TO_REG_KSTEP_INNER_STRIDE=16,
        K_LDS_TO_REG_KSTEP_OUTER_STRIDE=smem_n_rpt * smem_k_line_stride,
        # V LDS->VGPR base: half-wave, lane quad, N group, lane-in-quad; immediates step across
        # K substeps, D-chunk pairs, and transpose-load pairs.
        V_LDS_TO_REG_HALF_WAVE_STRIDE=2176,
        V_LDS_TO_REG_LANE_QUAD_STRIDE=smem_v_line_stride,
        V_LDS_TO_REG_N_GROUP_STRIDE=16,
        V_LDS_TO_REG_LANE_IN_QUAD_STRIDE=4,
        V_LDS_TO_REG_K_SUBSTEP_STRIDE=128,
        V_LDS_TO_REG_DCHUNK_PAIR_STRIDE=smem_n_rpt * smem_v_line_stride,
        V_LDS_TO_REG_DCHUNK_IN_PAIR_STRIDE=32,
        V_LDS_TO_REG_TRANSPOSE_PAIR_STRIDE=d_128b_size,
        DUALWAVE_SWP_RESCALE_THRESHOLD=8.0,
        SCHED_MFMA_MASK=0x008,
        SCHED_VALU_MASK=0x002,
        SCHED_EXP_MASK=0x400,
        LDS_SCOPE_NAMES=("lds_k0", "lds_k1", "lds_v0", "lds_v1"),
        NEG_INF_F32_BITS=0xFF800000,
        LGKMCNT_0_ONLY=0xC07F,
    )


class DualwaveKernelContext:
    """Shared per-kernel state for the gfx950 dualwave attention helpers."""

    def __init__(
        self,
        traits,
        Q=None,
        K=None,
        V=None,
        O=None,
        DebugCounts=None,  # noqa: E741
        CuSeqQ=None,
        CuSeqKv=None,
        BlockTable=None,
        seq_len=None,
        seq_len_kv=None,
        stride_q_n=None,
        stride_kv_n=None,
        head_dim_runtime=None,
        block_table_stride=None,
        stride_o_n=None,
        stride_kv_page=None,
        SINK=None,
        ScoreBound=None,
        VisLo=None,
        VisHi=None,
        VisGroup=None,
        Partial=None,
    ):
        self.traits = traits
        self.Partial = Partial
        self.VisLo = VisLo
        self.VisHi = VisHi
        self.VisGroup = VisGroup
        self.SINK = SINK
        self.ScoreBound = ScoreBound
        self.use_score_bound = ScoreBound is not None and traits.HEAD_DIM <= SCORE_BOUND_HEAD_DIM_MAX
        # Without the bound floor, a row whose prologue tile is wholly masked keeps the floor as its
        # reference; only a left window can still hand such a row live keys in a later tile.
        self.seed_floored = (
            not self.use_score_bound
            and traits.CAUSAL
            and (traits.WINDOW_LEFT >= 0 or traits.HAS_VIS or traits.SEGMENT_TILES > 0)
        )
        self.next_qk_tile = None
        self.bound_over_ref = None
        self._qk_seed = None
        self.q_norm_sq = None
        self.Q = Q
        self.K = K
        self.V = V
        self.O = O
        self.DebugCounts = DebugCounts
        self.CuSeqQ = CuSeqQ
        self.CuSeqKv = CuSeqKv
        self.BlockTable = BlockTable
        self.bt_rsrc = None
        self.seq_len = seq_len
        self.seq_len_kv = seq_len_kv
        self.stride_q_n = stride_q_n
        self.stride_kv_n = stride_kv_n
        # O's token stride; Q's when not given (both contiguous).
        self.stride_o_n = stride_q_n if stride_o_n is None else stride_o_n
        # Elements between consecutive pages of a paged cache; page_size rows when not given.
        self.stride_kv_page = stride_kv_page
        self.head_dim_runtime = head_dim_runtime
        self.block_table_stride = block_table_stride

    def _setup(self, shared_storage):
        head_dim_runtime = self.head_dim_runtime
        traits = self.traits
        self.NUM_DMA_K = traits.SMEM_D_RPT
        self.NUM_DMA_V = traits.SMEM_D_RPT
        # vmcnt drains are counted in DMA instructions, but one K/V tile costs
        # DMA_WAVE_REPS of them per wave, so keep the drains at a fixed number of tiles
        # in flight however many waves share the tile.
        _dma_reps = traits.SMEM_N_RPT // traits.NUM_WAVES
        self.VM_DRAIN_KV = (self.NUM_DMA_K + self.NUM_DMA_V) * _dma_reps // 2
        self.VM_DRAIN_V = self.NUM_DMA_V * _dma_reps // 2

        self.fm_fast = fx.arith.FastMathFlags.fast
        self.elem_dtype = dtype_to_elem_type(traits.DTYPE_STR)
        self.q_load_i32x4_type = Vec.make_type(4, fx.Int32)
        self.v_lds_read_vec4_type = Vec.make_type(4, self.elem_dtype)
        self.kv_mfma_pack_type = Vec.make_type(8, self.elem_dtype)
        self.mfma_acc_vec_type = Vec.make_type(16, fx.Float32)
        self.rowsum_acc_vec_type = Vec.make_type(4, fx.Float32)
        self.c_zero_v4f32 = Vec.filled(4, 0.0, fx.Float32)

        self.c_neg_inf = fx.Float32(float("-inf"))
        self.c_neg_floor = fx.Float32(-3.0e38)
        self.c_zero_f = fx.Float32(0.0)
        self.c_zero_v16f32 = Vec.filled(16, 0.0, fx.Float32)
        self.c_zero_acc = Vec.filled(traits.ACC_W, 0.0, fx.Float32)
        self.ref_neg = None
        self.ref_seed_vec = None
        head_dim_f32 = fx.Float32(fx.Int32(head_dim_runtime))
        c_log2e_f = fx.Float32(LOG2E)
        self.c_sm_scale_log2e = fx.Float32(
            arith.mulf(
                as_mlir_value(fmath.rsqrt(head_dim_f32, fastmath=self.fm_fast)),
                as_mlir_value(c_log2e_f),
                fastmath=self.fm_fast,
            )
        )

        seq_len = self.seq_len
        seq_len_kv = self.seq_len_kv
        stride_q_n = self.stride_q_n
        stride_kv_n = self.stride_kv_n
        self.seq_len_v = fx.Index(seq_len)
        self.seq_len_kv_v = fx.Index(seq_len_kv)
        self.stride_q_n_v = fx.Index(stride_q_n)
        self.stride_kv_n_v = fx.Index(stride_kv_n)
        self.stride_o_n_v = fx.Index(self.stride_o_n)
        self.stride_kv_page_v = (
            self.stride_kv_n_v * fx.Index(traits.PAGE_SIZE)
            if self.stride_kv_page is None
            else fx.Index(self.stride_kv_page)
        )

        lds = fx.SharedAllocator().allocate(shared_storage).peek()
        self.lds = lds
        self.lds_kv_base_idx = fx.Index(fx.ptrtoint(lds.kv.ptr))
        self.lds_kv_base_ptr = buffer_ops.create_llvm_ptr(self.lds_kv_base_idx, address_space=3)

        # SEQ_MAJOR launches sequences fastest (grid x), so the workgroups in flight together read
        # different sequences instead of the KV heads of one sequence's rows.
        seq_major = traits.SEQ_MAJOR
        self.h_idx = fx.Index(gpu.block_idx.z if seq_major else gpu.block_idx.x)
        if const_expr(traits.CAUSAL):
            # Dispatch order is the list-schedule order and causal work grows with q_block
            # (a window flattens but never inverts that), so walk q_block descending
            # (longest-processing-time-first). From seq_len, not grid_dim.y, to stay uniform.
            _rows = (
                self.seq_len_v * fx.Index(traits.GQA_GROUP_SIZE)
                if const_expr(traits.GQA_PACK)
                else self.seq_len_v
            )
            _nq = (_rows + fx.Index(traits.BLOCK_M - 1)) // fx.Index(traits.BLOCK_M)
            self.q_block_idx = _nq - fx.Index(1) - fx.Index(gpu.block_idx.y)
        else:
            self.q_block_idx = fx.Index(gpu.block_idx.y)
        self.batch_idx = fx.Index(gpu.block_idx.x if seq_major else gpu.block_idx.z)
        self.tid = fx.Index(gpu.thread_idx.x)

        self.wave_id = self.tid // traits.WARP_SIZE
        self.lane = self.tid % traits.WARP_SIZE
        self.lane_mod_32 = self.lane % 32
        self.lane_div_32 = self.lane // 32
        # This lane's row in its wave, and its k-group (which slice of the MFMA k it supplies).
        self.lane_row = self.lane % traits.ROWS_PER_WAVE
        self.lane_kgrp = self.lane // traits.ROWS_PER_WAVE
        # First key, within a 32-key half of the tile, of this lane's scores.
        if const_expr(traits.ROWS_PER_WAVE == 32):
            self.score_col_lane = self.lane_div_32 * 4
        else:
            self.score_col_lane = (self.lane_kgrp % 2) * 4 + (self.lane_kgrp // 2) * 16

        _tid_i32 = as_mlir_value(fx.Int32(self.tid))
        _wave_id_uni_i32 = rocdl.readfirstlane(
            T.i32,
            arith.divsi(_tid_i32, as_mlir_value(fx.Int32(traits.WARP_SIZE))),
        )
        self.wave_id_uni = fx.Index(_wave_id_uni_i32)

        # Merged CTAs stack Q_HEADS_PER_WG sharers of one kv-head on top of the row groups:
        # the low wave bits pick the row group, the high bits pick the sharer.
        if const_expr(traits.Q_HEADS_PER_WG > 1):
            self.wave_row_group = self.wave_id % traits.WAVE_ROW_GROUPS
            self.wave_row_group_uni = self.wave_id_uni % traits.WAVE_ROW_GROUPS
        else:
            self.wave_row_group = self.wave_id
            self.wave_row_group_uni = self.wave_id_uni
        self.wave_q_offset = self.wave_row_group * traits.ROWS_PER_WAVE
        self.q_start = self.q_block_idx * traits.BLOCK_M

        # SPLIT / MERGE grids repeat the heads once per program (x = program * SPLIT_HEADS + head).
        # Packed, group_id below is that program index already; unpacked, the head comes first.
        if const_expr(traits.SPLIT_MODE != 0 and not traits.GQA_PACK):
            self.split_prog = self.h_idx // traits.SPLIT_HEADS
            head_idx = self.h_idx % traits.SPLIT_HEADS
        else:
            head_idx = self.h_idx
        self.h_kv_idx = head_idx % traits.NUM_HEADS_KV
        self.group_id = head_idx // traits.NUM_HEADS_KV
        if const_expr(traits.GQA_PACK):
            self.split_prog = self.group_id
            self.split_head = self.h_kv_idx
        else:
            self.split_head = head_idx
        if const_expr(traits.GQA_PACK):
            # The grid runs over KV heads; each lane's query head is set with its row in load_all.
            self.q_head_idx = self.h_kv_idx * traits.GQA_GROUP_SIZE
        elif const_expr(traits.Q_HEADS_PER_WG > 1):
            self.q_head_idx = (
                self.h_kv_idx * traits.GQA_GROUP_SIZE
                + self.group_id * traits.Q_HEADS_PER_WG
                + self.wave_id_uni // traits.WAVE_ROW_GROUPS
            )
        else:
            self.q_head_idx = self.h_kv_idx * traits.GQA_GROUP_SIZE + self.group_id
        self.kv_head_idx = self.h_kv_idx

        CuSeqQ = self.CuSeqQ
        CuSeqKv = self.CuSeqKv
        if const_expr(traits.VARLEN):
            _cuq_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(CuSeqQ), fx.make_layout(1, 1))
            _cuk_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(CuSeqKv), fx.make_layout(1, 1))
            _cu_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
            _cu_v1i32 = Vec.make_type(1, fx.Int32)

            self.q_tok_base = _cu_load(_cuq_div, self.batch_idx, _cu_atom, _cu_v1i32)
            self.q_tok_end = _cu_load(_cuq_div, self.batch_idx + fx.Index(1), _cu_atom, _cu_v1i32)
            if const_expr(traits.IMPLICIT_VIS):
                self.kv_tok_base = fx.Index(0)
                self.kv_tok_end = _cu_load(_cuk_div, self.batch_idx, _cu_atom, _cu_v1i32)
            else:
                self.kv_tok_base = _cu_load(_cuk_div, self.batch_idx, _cu_atom, _cu_v1i32)
                self.kv_tok_end = _cu_load(_cuk_div, self.batch_idx + fx.Index(1), _cu_atom, _cu_v1i32)
            self.seqlen_q_v = self.q_tok_end - self.q_tok_base
            self.seqlen_kv_v = self.kv_tok_end - self.kv_tok_base
            self.seqlen_kv_i32 = fx.Int32(self.seqlen_kv_v)
        else:
            self.q_tok_base = self.batch_idx * self.seq_len_v
            self.kv_tok_base = self.batch_idx * self.seq_len_kv_v
            self.q_tok_end = (self.batch_idx + fx.Index(1)) * self.seq_len_v
            self.kv_tok_end = (self.batch_idx + fx.Index(1)) * self.seq_len_kv_v
            self.seqlen_q_v = self.seq_len_v
            self.seqlen_kv_v = self.seq_len_kv_v
            self.seqlen_kv_i32 = self.seq_len_kv
        if const_expr(traits.SPLIT_MODE == 1):
            # This sequence's segments, spread over the grid's programs per (sequence, KV head)
            # in runs of ceil(segments / programs); the grid never depends on max_seqlen_k.
            seg_keys = fx.Index(traits.SEGMENT_TILES * traits.BLOCK_N)
            self.seq_segments = (self.seqlen_kv_v + seg_keys - fx.Index(1)) // seg_keys
            programs = fx.Index(gpu.grid_dim.z if traits.SEQ_MAJOR else gpu.grid_dim.x) // fx.Index(
                traits.SPLIT_HEADS
            )
            run = (self.seq_segments + programs - fx.Index(1)) // programs
            self.split_run = fx.Index(ArithValue(run > fx.Index(1)).select(run, fx.Index(1)))
            # Slot after the last segment max_seqlen_k allows: where out-of-run stores go.
            self.trash_slot = (self.seq_len_kv_v + seg_keys - fx.Index(1)) // seg_keys

        q_tensor = self.Q
        k_tensor = self.K
        v_tensor = self.V
        o_tensor = self.O

        self.delta_i32 = fx.Int32(self.seqlen_kv_i32 - fx.Int32(self.seqlen_q_v))
        if const_expr(traits.GQA_PACK):
            self.q_gmem_elem_offset = fx.Index(0)
        else:
            self.q_gmem_elem_offset = self.q_start * self.stride_q_n_v + self.q_head_idx * traits.HEAD_DIM
        self.kv_gmem_elem_offset = self.kv_head_idx * traits.HEAD_DIM

        self.elem_ir = self.elem_dtype.ir_type

        def _view(tensor, byte_off, nrec, layout):
            base_iter = fx.get_iter(tensor)
            base_i64 = fx.Int64(fx.ptrtoint(base_iter))
            shifted = fx.inttoptr(base_iter.type, base_i64 + fx.Int64(byte_off))
            buf_ptr = fx.rocdl.make_buffer_ptr(shifted, num_records_bytes=fx.Int64(nrec))
            return fx.logical_divide(fx.make_view(buf_ptr, layout), fx.make_layout(1, 1))

        def _batch_views(seqlen, stride, sbhd_heads, tok_base, ta, tb):
            per_batch = seqlen * stride
            nrec_bytes = per_batch * fx.Index(traits.BF16_BYTES)
            layout = fx.make_layout(fx.Int32(per_batch), fx.Int32(1))
            # SBHD [S,B,H,D]: per-batch base is only heads*D (the seq-step lives in the row stride).
            if const_expr(traits.SBHD):
                off = self.batch_idx * fx.Index(sbhd_heads * traits.HEAD_DIM) * fx.Index(traits.BF16_BYTES)
            else:
                off = tok_base * stride * fx.Index(traits.BF16_BYTES)
            return _view(ta, off, nrec_bytes, layout), _view(tb, off, nrec_bytes, layout)

        self.q_div = _batch_views(
            self.seqlen_q_v, self.stride_q_n_v, traits.NUM_HEADS_Q, self.q_tok_base, q_tensor, q_tensor
        )[0]
        self.o_div = _batch_views(
            self.seqlen_q_v, self.stride_o_n_v, traits.NUM_HEADS_Q, self.q_tok_base, o_tensor, o_tensor
        )[0]
        self.k_div, self.v_div = _batch_views(
            self.seqlen_kv_v, self.stride_kv_n_v, traits.NUM_HEADS_KV, self.kv_tok_base, k_tensor, v_tensor
        )
        if const_expr(traits.PAGE_SIZE > 0):
            self.bt_rsrc = buffer_ops.create_buffer_resource(self.BlockTable, max_size=True)
        # EMIT_LSE aliases the DebugCounts tensor slot as the fp32 LSE output
        # ([total_q, NUM_HEADS_Q] layout).
        if const_expr(traits.EMIT_LSE):
            _lse_base_i64 = fx.Int64(fx.ptrtoint(fx.get_iter(self.DebugCounts)))
            _lse_addr_i64 = as_mlir_value(_lse_base_i64 + fx.Int64(fx.Int64(0)))
            self.lse_rsrc = buffer_ops.create_buffer_resource_from_addr(
                _lse_addr_i64, num_records_bytes=as_mlir_value(fx.Int64(fx.Int64(0xFFFFFFFF)))
            )
        else:
            self.lse_rsrc = None

        # Sink is loaded in the epilogue (`load_sink_h`), not here: a prologue load stays
        # live across the KV loop and spills ~112 B of scratch on the sink+LSE build.
        self.sink_h = None

        self.load_atom_128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        self.store_atom_128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        self.dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        if const_expr(self.traits.ROWS_PER_WAVE == 32):
            self.mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(32, 32, 16, self.elem_dtype))
        else:
            self.mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, self.elem_dtype))
            self.mfma_acc_vec_type = Vec.make_type(4, fx.Float32)
        if const_expr(self.traits.DUALWAVE_SWP_MFMA_ROWSUM):
            self.rowsum_mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, self.elem_dtype))
            # A operand of the 16x16x32 row-sum MFMA. Re-reading a packed P slice as 16x16x32
            # gives col = lane%16, k = 8*(lane//16)+i, so rows 0/8 tap the low q half and 4/12
            # the high one, leaving each lane's own q sum in D element 0 with no cross-lane move.
            _one_bits = 0x3F803F80 if const_expr(self.traits.DTYPE_STR == "bf16") else 0x3C003C00
            _is_tap_row = ArithValue(fx.Index(self.lane % 4) == fx.Index(0))
            _half_match = ArithValue(fx.Index((self.lane // 4) % 2) == fx.Index((self.lane // 16) % 2))
            _dword = _is_tap_row.select(_half_match.select(fx.Int32(_one_bits), fx.Int32(0)), fx.Int32(0))
            self.rowsum_ones_a = Vec.from_elements([_dword] * 4, fx.Int32).bitcast(self.elem_dtype).ir_value()
            if const_expr(self.traits.ROWS_PER_WAVE == 16):
                # 16 rows: the P pack of a 32-key half is B as is (col = row); k-slots 0-15 and
                # 16-31 are summed by separate MFMAs, in the 32-row build's key order.
                _first = ArithValue(fx.Index(self.lane_kgrp) < fx.Index(2))
                _a0 = _first.select(fx.Int32(_one_bits), fx.Int32(0))
                _a1 = _first.select(fx.Int32(0), fx.Int32(_one_bits))
                self.rowsum_ones_a16 = tuple(
                    Vec.from_elements([d] * 4, fx.Int32).bitcast(self.elem_dtype).ir_value()
                    for d in (_a0, _a1)
                )
        self.o_store_reg_128 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
        self.o_store_reg_64 = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
        self.store_atom_64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)
        self.lds_ptr_ty = fx.PointerType.get(self.elem_dtype.ir_type, 2, self.traits.DMA_BYTES)

        self.lane_in_warp = self.tid % self.traits.WARP_SIZE
        self.n_in_warp = self.lane_in_warp // self.traits.VEC_KV
        self.d_bucket = self.lane_in_warp % self.traits.VEC_KV
        self.dma_wave_reps = self.traits.SMEM_N_RPT // self.traits.NUM_WAVES

        self.kv_tile_size = traits.BLOCK_N
        self.num_kv_tiles = (self.seqlen_kv_v + self.kv_tile_size - 1) // self.kv_tile_size
        if const_expr(traits.CAUSAL):
            self.causal_end_raw_i32 = fx.Int32(self.q_start + traits.BLOCK_M) + self.delta_i32
            causal_end_i32 = fx.Int32(
                ArithValue(self.causal_end_raw_i32 > fx.Int32(0)).select(self.causal_end_raw_i32, fx.Int32(0))
            )
            causal_num_tiles = (fx.Index(causal_end_i32) + self.kv_tile_size - 1) // self.kv_tile_size
            self.max_num_tiles = fx.Index(
                ArithValue(causal_num_tiles < self.num_kv_tiles).select(causal_num_tiles, self.num_kv_tiles)
            )
        else:
            self.causal_end_raw_i32 = None
            self.max_num_tiles = self.num_kv_tiles

        if const_expr(traits.HAS_VIS):
            self._setup_vis_range()
        elif const_expr(traits.CAUSAL and traits.WINDOW_LEFT >= 0):
            # Keep an odd KV span: two-tile drain admits N in {3,5,7,...}; even-rounding
            # added a fourth tile that the window mask then threw away.
            self.max_num_tiles = fx.Index(
                ArithValue(self.max_num_tiles < fx.Index(3)).select(fx.Index(3), self.max_num_tiles)
            )
            # SWA: start at the first KV tile that can intersect the left window, leaving
            # >= 3 tiles for the pipeline.
            swa_lo_raw = fx.Int32(self.q_start) + self.delta_i32 - fx.Int32(traits.WINDOW_LEFT)
            swa_lo_raw = fx.Int32(ArithValue(swa_lo_raw > fx.Int32(0)).select(swa_lo_raw, fx.Int32(0)))
            swa_lo_tile = fx.Index(swa_lo_raw) // fx.Index(traits.BLOCK_N)
            max_lo = fx.Index(
                ArithValue(self.max_num_tiles > fx.Index(3)).select(
                    self.max_num_tiles - fx.Index(3), fx.Index(0)
                )
            )
            swa_lo_tile = fx.Index(ArithValue(swa_lo_tile < max_lo).select(swa_lo_tile, max_lo))
            # If the span is even, grow by one tile. Prefer downward (window-masked);
            # at tile 0 grow upward (causal-masked).
            span = self.max_num_tiles - swa_lo_tile
            span_odd = span - (span // fx.Index(2)) * fx.Index(2)
            grow = fx.Index(1) - span_odd
            down = fx.Index(ArithValue(swa_lo_tile > fx.Index(0)).select(grow, fx.Index(0)))
            self.split_t0 = swa_lo_tile - down
            self.split_t_end = self.max_num_tiles + (grow - down)
        else:
            self.max_num_tiles = ((self.max_num_tiles + fx.Index(1)) // fx.Index(2)) * fx.Index(2)
            self.max_num_tiles = fx.Index(
                ArithValue(self.max_num_tiles < fx.Index(4)).select(fx.Index(4), self.max_num_tiles)
            )
            self.split_t0 = 0
            self.split_t_end = self.max_num_tiles

        if const_expr(traits.VARLEN and traits.HAS_VIS):
            # Rows that see nothing still write zeros, so a block is active while it has rows.
            self.active = ArithValue(self.q_start // fx.Index(self._rows_per_token()) < self.seqlen_q_v)
            if const_expr(traits.SPLIT_MODE == 1):
                # The grid follows max_seqlen_k; a segment group past this sequence's keys holds no
                # key, and MERGE reads only the sequence's own segments, so it writes nothing.
                first_key = self._first_split_segment() * fx.Index(traits.SEGMENT_TILES * traits.BLOCK_N)
                self.active = self.active & ArithValue(first_key < self.seqlen_kv_v)
        elif const_expr(traits.VARLEN):
            if const_expr(traits.CAUSAL and traits.CROSS_SEQLEN):
                self.active = ArithValue(self.q_start < self.seqlen_q_v) & (
                    self.causal_end_raw_i32 > fx.Int32(0)
                )
            else:
                self.active = ArithValue(self.q_start < self.seqlen_q_v)
        elif const_expr(traits.CAUSAL and traits.CROSS_SEQLEN):
            self.active = ArithValue(self.causal_end_raw_i32 > fx.Int32(0))
        else:
            self.active = None

        self.k_lds_read_base_per_lane = (
            (self.lane_mod_32 % 8) * traits.SMEM_K_LINE_STRIDE
            + (self.lane_mod_32 // 8) * traits.D_128B_SIZE
            + self.lane_div_32 * traits.VEC_KV
        )
        self.v_lds_read_base_per_lane = (
            self.lane_div_32 * traits.V_LDS_TO_REG_HALF_WAVE_STRIDE
            + ((self.lane % 16) // 4) * traits.V_LDS_TO_REG_LANE_QUAD_STRIDE
            + ((self.lane // 16) % 2) * traits.V_LDS_TO_REG_N_GROUP_STRIDE
            + (self.lane % 4) * traits.V_LDS_TO_REG_LANE_IN_QUAD_STRIDE
        )
        if const_expr(traits.ROWS_PER_WAVE == 16):
            # K row (A operand row = lane % 16) of score tile t (t = 0, 1 within a 32-key half):
            # key 4 (q % 2) + 16 (q // 2) + 8 t + lane % 4, q = (lane % 16) // 4. Then the 16x16
            # result gives k-group g the keys a 32-row lane holds for the same P*V k-slots.
            n = self.lane % 16
            q = n // 4
            k16 = []
            for t in range_constexpr(2):
                key = (q % 2) * 4 + (q // 2) * 16 + t * 8 + n % 4
                k16.append(
                    (key % 8) * traits.SMEM_K_LINE_STRIDE + (key // 8) * traits.D_128B_SIZE
                    + self.lane_kgrp * traits.VEC_KV
                )  # fmt: skip
            self.k16_read_base = tuple(k16)
            # V: a lane of k-group g reads what the 32-row lane (g % 2) 32 + (tile % 2) 16 + n reads
            # for P*V substep 2 half + g // 2 (same aligned 16-lane group, same index n).
            g = self.lane_kgrp
            v16 = []
            for par in range_constexpr(2):
                v16.append(
                    (g % 2) * traits.V_LDS_TO_REG_HALF_WAVE_STRIDE
                    + (n // 4) * traits.V_LDS_TO_REG_LANE_QUAD_STRIDE
                    + par * traits.V_LDS_TO_REG_N_GROUP_STRIDE
                    + (n % 4) * traits.V_LDS_TO_REG_LANE_IN_QUAD_STRIDE
                    + (g // 2) * traits.V_LDS_TO_REG_K_SUBSTEP_STRIDE
                )
            self.v16_read_base = tuple(v16)

        self.k_dma_m0 = self.dma_m0_table(
            lambda b, w, d: self._dma_base(b, w, d, _k_buf_base, traits.SMEM_K_LINE_STRIDE), self.NUM_DMA_K
        )
        self.v_dma_m0 = self.dma_m0_table(
            lambda b, w, d: self._dma_base(b, w, d, _v_buf_base, traits.SMEM_V_LINE_STRIDE), self.NUM_DMA_V
        )

    def _first_split_segment(self):
        return fx.Index(self.split_prog) * self.split_run

    def _segment_keys(self):
        """[first, last] key of this SPLIT program's segments, sequence-relative."""
        seg_keys = self.traits.SEGMENT_TILES * self.traits.BLOCK_N
        first = fx.Int32(self._first_split_segment()) * fx.Int32(seg_keys)
        return first, first + fx.Int32(self.split_run) * fx.Int32(seg_keys) - fx.Int32(1)

    def _clip_to_segment(self, lo, hi):
        if const_expr(self.traits.SPLIT_MODE != 1):
            return lo, hi
        first, last = self._segment_keys()
        lo = fx.Int32(ArithValue(lo < first).select(first, lo))
        hi = fx.Int32(ArithValue(hi > last).select(last, hi))
        return lo, hi

    def _rows_per_token(self):
        return self.traits.GQA_GROUP_SIZE if const_expr(self.traits.GQA_PACK) else 1

    def _load_vis_group(self, rsrc, row0):
        """(min lo, max lo, min hi, max hi) of the 32-row group starting at row ``row0``,
        sequence-relative; an out-of-range group gives bounds no key satisfies. The entry sits at
        the group's first token."""
        tok0 = row0 // fx.Index(self._rows_per_token())
        if const_expr(self.traits.IMPLICIT_VIS):
            # Causal rows [0, delta + t]: what rl_metadata_kernel stores for the group's tokens
            # t in [tok0, min(tok0 + TOKENS, seqlen_q)), sequence-relative.
            tokens = fx.Index(self.traits.ROWS_PER_WAVE // self._rows_per_token())
            last = tok0 + tokens
            last = fx.Index(ArithValue(last < self.seqlen_q_v).select(last, self.seqlen_q_v)) - fx.Index(1)
            hi0 = self.delta_i32 + fx.Int32(tok0)
            hi_last = self.delta_i32 + fx.Int32(last)
            any_seen = ArithValue(hi_last >= fx.Int32(0))
            all_seen = ArithValue(hi0 >= fx.Int32(0))
            zero, big, neg = fx.Int32(0), fx.Int32(VIS_EMPTY), fx.Int32(-1)
            vals = [
                any_seen.select(zero, big),
                all_seen.select(zero, big),
                all_seen.select(hi0, neg),
                any_seen.select(hi_last, neg),
            ]
        else:
            # Index a real entry even for an out-of-range group: the descriptor is not bounded.
            tok = fx.Int32(ArithValue(tok0 < self.seqlen_q_v).select(self.q_tok_base + tok0, self.q_tok_base))
            vals = Vec(
                buffer_ops.buffer_load(rsrc, as_mlir_value(tok * fx.Int32(4)), vec_width=4, dtype=fx.Int32)
            )
        valid = ArithValue(tok0 < self.seqlen_q_v)
        base = fx.Int32(self.kv_tok_base)
        big = fx.Int32(VIS_EMPTY)
        neg = fx.Int32(-1)
        bounds = [
            fx.Int32(valid.select(fx.Int32(vals[0]) - base, big)),
            fx.Int32(valid.select(fx.Int32(vals[1]) - base, big)),
            fx.Int32(valid.select(fx.Int32(vals[2]) - base, neg)),
            fx.Int32(valid.select(fx.Int32(vals[3]) - base, neg)),
        ]
        if const_expr(self.traits.SPLIT_MODE == 1):
            # Clipping every row to the segment clips the group's bounds the same way.
            bounds[0], bounds[3] = self._clip_to_segment(bounds[0], bounds[3])
            bounds[1] = self._clip_to_segment(bounds[1], neg)[0]
            bounds[2] = self._clip_to_segment(big, bounds[2])[1]
        return tuple(bounds)

    def _setup_vis_range(self):
        """Tile range of the workgroup: from its rows' smallest lo to their largest hi, laid out
        like the left-window range (odd span of at least 3 tiles for the two-tile drain)."""
        traits = self.traits
        rsrc = buffer_ops.create_buffer_resource(self.VisGroup, max_size=True)
        blk_lo = fx.Int32(VIS_EMPTY)
        blk_hi = fx.Int32(-1)
        for g in range_constexpr(traits.WAVE_ROW_GROUPS):
            mn_lo, _, _, mx_hi = self._load_vis_group(rsrc, self.q_start + fx.Index(g * traits.ROWS_PER_WAVE))
            blk_lo = fx.Int32(ArithValue(mn_lo < blk_lo).select(mn_lo, blk_lo))
            blk_hi = fx.Int32(ArithValue(mx_hi > blk_hi).select(mx_hi, blk_hi))
        wave_row0 = self.q_start + self.wave_row_group_uni * traits.ROWS_PER_WAVE
        (self.vis_w_min_lo, self.vis_w_max_lo, self.vis_w_min_hi, self.vis_w_max_hi) = self._load_vis_group(
            rsrc, wave_row0
        )
        empty = ArithValue(blk_hi < blk_lo)
        blk_lo = fx.Int32(empty.select(fx.Int32(0), blk_lo))
        blk_hi = fx.Int32(empty.select(fx.Int32(0), blk_hi))
        first = fx.Index(blk_lo) // fx.Index(traits.BLOCK_N)
        end = fx.Index(blk_hi) // fx.Index(traits.BLOCK_N) + fx.Index(1)
        end = fx.Index(ArithValue(end < self.num_kv_tiles).select(end, self.num_kv_tiles))
        end = fx.Index(ArithValue(end > first).select(end, first + fx.Index(1)))
        self.max_num_tiles = fx.Index(ArithValue(end < fx.Index(3)).select(fx.Index(3), end))
        max_lo = fx.Index(
            ArithValue(self.max_num_tiles > fx.Index(3)).select(self.max_num_tiles - fx.Index(3), fx.Index(0))
        )
        first = fx.Index(ArithValue(first < max_lo).select(first, max_lo))
        span = self.max_num_tiles - first
        span_odd = span - (span // fx.Index(2)) * fx.Index(2)
        grow = fx.Index(1) - span_odd
        down = fx.Index(ArithValue(first > fx.Index(0)).select(grow, fx.Index(0)))
        self.split_t0 = first - down
        self.split_t_end = self.max_num_tiles + (grow - down)

    def _load_vis_rows(self):
        """This lane's row interval [lo, hi], sequence-relative; rows past the end see nothing."""
        lo_rsrc = buffer_ops.create_buffer_resource(self.VisLo, max_size=True)
        hi_rsrc = buffer_ops.create_buffer_resource(self.VisHi, max_size=True)
        tok = fx.Int32(
            ArithValue(self.q_row < self.seqlen_q_v).select(self.q_tok_base + self.q_row, self.q_tok_base)
        )
        if const_expr(self.traits.IMPLICIT_VIS):
            lo = fx.Int32(0)
            hi = self.delta_i32 + self.q_row_i32
        else:
            lo = fx.Int32(buffer_ops.buffer_load(lo_rsrc, as_mlir_value(tok), vec_width=1, dtype=fx.Int32))
            hi = fx.Int32(buffer_ops.buffer_load(hi_rsrc, as_mlir_value(tok), vec_width=1, dtype=fx.Int32))
        valid = ArithValue(self.q_row < self.seqlen_q_v)
        base = fx.Int32(self.kv_tok_base)
        self.vis_lo_row, self.vis_hi_row = self._clip_to_segment(
            fx.Int32(valid.select(lo - base, fx.Int32(1))), fx.Int32(valid.select(hi - base, fx.Int32(0)))
        )

    def _dma_base(self, buf_id, w_rep, d, buf_base_fn, line_stride):
        traits = self.traits
        wave_id_uni = self.wave_id_uni + fx.Index(w_rep * self.traits.NUM_WAVES)
        lds_byte_base = self.lds_kv_base_idx + buf_base_fn(traits, buf_id) * traits.BF16_BYTES
        lds_addr = (
            lds_byte_base
            + wave_id_uni * (line_stride * traits.BF16_BYTES)
            + (d * traits.SMEM_N_RPT * line_stride * traits.BF16_BYTES)
        )
        return rocdl.readfirstlane(T.i32, as_mlir_value(fx.Int32(lds_addr)))

    def dma_m0_table(self, base_fn, count):
        return tuple(
            tuple(tuple(base_fn(buf, wr, d) for d in range(count)) for wr in range(self.dma_wave_reps))
            for buf in range(2)
        )

    def split_tile(self, offset_tiles=0):
        return self.split_t0 + fx.Index(offset_tiles)

    def tile_start(self, tile_idx):
        return tile_idx * self.traits.BLOCK_N

    # Pipeline helpers

    def load_all(self):
        self.setup_rows()
        return self._load_q()

    def setup_rows(self):
        """This lane's query row (token), query head and, with HAS_VIS, its interval."""
        traits = self.traits
        self.q_row_in_block = self.wave_q_offset + self.lane_row
        self.q_start_pos_i32 = fx.Int32(self.q_start + self.wave_row_group_uni * traits.ROWS_PER_WAVE)
        if const_expr(traits.GQA_PACK):
            g = fx.Index(traits.GQA_GROUP_SIZE)
            self.q_row = (self.q_start + self.q_row_in_block) // g
            self.q_head_lane = self.h_kv_idx * g + self.q_row_in_block % g
        else:
            self.q_row = self.q_start + self.q_row_in_block
            self.q_head_lane = self.q_head_idx
        self.q_row_i32 = fx.Int32(self.q_row)
        if const_expr(traits.HAS_VIS):
            self._load_vis_rows()

    def _load_q(self):
        traits = self.traits
        q_raw_packs = []
        for ks in range_constexpr(traits.K_STEPS_QK):
            if const_expr(traits.GQA_PACK):
                q_row_off = self.q_row * self.stride_q_n_v + self.q_head_lane * traits.HEAD_DIM
            else:
                q_row_off = self.q_row_in_block * self.stride_q_n_v
            elem_index = self.q_gmem_elem_offset + (
                q_row_off + (ks * self.traits.K_STEP_QK + self.lane_kgrp * self.traits.MFMA_LANE_K)
            )
            q_i32_pack = fly.copy_atom_call_ssa(
                [self.q_load_i32x4_type],
                self.load_atom_128,
                fx.slice(self.q_div, (None, fx.Int32(elem_index))),
            )
            q_raw_packs.append(Vec(q_i32_pack, (4,), fx.Int32).bitcast(self.elem_dtype).ir_value())
        if const_expr(traits.ROWS_PER_WAVE == 16):
            q_all = q_raw_packs[0]
            for p in q_raw_packs[1:]:
                q_all = _concat_vectors(q_all, p)
            return Vec(q_all, (traits.K_STEPS_QK * traits.MFMA_LANE_K,), self.elem_dtype)
        q_16_packs = []
        for pair in range_constexpr(traits.K_STEPS_QK // 2):
            q_16_packs.append(_concat_vectors(q_raw_packs[pair * 2], q_raw_packs[pair * 2 + 1]))

        q_32_packs = []
        for pair in range_constexpr(traits.K_STEPS_QK // 4):
            q_32_packs.append(_concat_vectors(q_16_packs[pair * 2], q_16_packs[pair * 2 + 1]))

        q_all = (
            q_32_packs[0]
            if const_expr(traits.K_STEPS_QK == 4)
            else _concat_vectors(q_32_packs[0], q_32_packs[1])
        )
        return Vec(q_all, (traits.K_STEPS_QK * traits.MFMA_LANE_K,), self.elem_dtype)

    def scale_all(self, q_all_bf16):
        traits = self.traits
        fm_fast_attr = ir.Attribute.parse("#llvm.fastmath<fast>")
        v64f32_type = Vec.make_type(traits.K_STEPS_QK * traits.MFMA_LANE_K, fx.Float32)
        q_all_f32_op = llvm.FPExtOp(v64f32_type, as_mlir_value(q_all_bf16))
        q_all_f32_op.operation.attributes["fastmathFlags"] = fm_fast_attr
        q_all_f32 = q_all_f32_op.result
        scale_vec = Vec.from_elements([self.c_sm_scale_log2e], fx.Float32).broadcast_to(
            traits.K_STEPS_QK * traits.MFMA_LANE_K
        )
        q_all_scaled_f32 = arith.mulf(
            as_mlir_value(scale_vec),
            as_mlir_value(q_all_f32),
            fastmath=self.fm_fast,
        )
        if const_expr(self.use_score_bound):
            n_half = traits.K_STEPS_QK * traits.MFMA_LANE_K
            sq = _fmul(Vec(q_all_scaled_f32), Vec(q_all_scaled_f32), self.fm_fast)
            acc = _reduce_vec_tree(sq, n_half, _fadd, self.fm_fast)
            self.q_norm_sq = _lane_pair_reduce(acc, _fadd, self.fm_fast)
        if const_expr(traits.Q_PRESCALE):
            # Stock FlyDSL scoring: Q pre-scaled and rounded to bf16, the reference seeds the MFMA.
            v_bf16_type = Vec.make_type(traits.K_STEPS_QK * traits.MFMA_LANE_K, self.elem_dtype)
            q_scaled = llvm.FPTruncOp(v_bf16_type, q_all_scaled_f32).result
            return Vec(q_scaled, (traits.K_STEPS_QK * traits.MFMA_LANE_K,), self.elem_dtype)
        # The scale is applied to the fp32 scores (_finish_scores), so the MFMA sees Q as stored.
        return Vec(q_all_bf16, (traits.K_STEPS_QK * traits.MFMA_LANE_K,), self.elem_dtype)

    def score_bound(self):
        """Cauchy-Schwarz upper bound on every logit this lane's q row can ever produce."""
        traits = self.traits
        grp = self.kv_head_idx
        if const_expr(traits.SBHD):
            # SBHD K is [S, B, Hkv, D]: a row carries B*Hkv groups, batch-major.
            grp = self.batch_idx * fx.Index(traits.NUM_HEADS_KV) + grp
        n_chunks = SCORE_BOUND_KV_CHUNKS
        rsrc = buffer_ops.create_buffer_resource(
            self.ScoreBound,
            max_size=False,
            num_records_bytes=as_mlir_value((grp + fx.Index(1)) * fx.Index(n_chunks * 4)),
        )
        base = grp * fx.Index(n_chunks)
        kn_sq_vec = None
        for c in range_constexpr(0, n_chunks, 4):
            part = buffer_ops.buffer_load(rsrc, fx.Int32(base + fx.Index(c)), vec_width=4, dtype=fx.Float32)
            kn_sq_vec = part if kn_sq_vec is None else _fmax(Vec(kn_sq_vec), Vec(part), self.fm_fast)
        kn_sq = _reduce_vec_tree(kn_sq_vec, 4, _fmax, self.fm_fast)
        bound = fmath.sqrt(fx.Float32(_fmul(self.q_norm_sq, kn_sq, self.fm_fast)), fastmath=self.fm_fast)
        return _fmul(fx.Float32(bound), fx.Float32(SCORE_BOUND_SLACK), self.fm_fast)

    def floor_at_score_bound(self, row_max, bound):
        """Floor the prologue maximum at -bound, which is a valid row maximum by the same inequality."""
        return _fmax(row_max, _fsub(self.c_zero_f, bound, self.fm_fast), self.fm_fast)

    def arm_score_bound(self, bound, ref):
        """Latch, once, whether any row in this wave can outrun its reference."""
        self.bound_over_ref = _wave_any(ArithValue(fx.Float32(bound) > fx.Float32(ref)))

    def score_acc_seed(self):
        """QK accumulates into C, so seeding C with -seed_offset(reference) shifts the scores for free."""
        if self.ref_neg is None:
            return self.c_zero_acc
        if self.ref_seed_vec is None:
            self.ref_seed_vec = Vec.from_elements([as_mlir_value(self.ref_neg)], fx.Float32).broadcast_to(
                self.traits.ACC_W
            )
        return self.ref_seed_vec

    def set_seed_vec(self, value):
        """Adopt a loop-carried seed so the broadcast is not rebuilt every iteration."""
        self.ref_seed_vec = Vec(as_mlir_value(value))

    def lift_ref(self, m_row):
        return _fadd(m_row, fx.Float32(REF_MARGIN), self.fm_fast)

    def seed_offset(self, ref):
        """What the QK seed subtracts: the reference, or 0 while it is still the masked-row floor.

        fl(3e38 + q.k) is 3e38, so seeding a floored row would hand its first live tile identical
        scores. Seeding it with 0 keeps those scores exact; rebase_if_needed then lifts the row to
        that tile's maximum plus REF_MARGIN, as if the tile had been the prologue."""
        if const_expr(not self.seed_floored):
            return ref
        ref = fx.Float32(ref)
        return fx.Float32(ArithValue(ref > fx.Float32(SEED_FLOOR_LIMIT)).select(ref, self.c_zero_f))

    def set_ref(self, ref):
        self.ref_neg = _fsub(self.c_zero_f, self.seed_offset(ref), self.fm_fast)
        self.ref_seed_vec = None

    def _start_scores(self, v_s, ks_lo, ks_hi):
        """Accumulator to start a tile's QK from, and the reference shift to finish it with. A QK
        split into k-step ranges (head, then tail) finishes with the shift current at its head,
        which is where the stock kernel seeded the accumulator."""
        if v_s is None:
            seed = self.score_acc_seed()
            if const_expr(self.traits.SEGMENT_TILES > 0 and self.next_qk_tile is not None):
                # A segment's first tile is scored as by a program starting there: no shift.
                seed = arith.select(
                    as_mlir_value(self.segment_start(self.next_qk_tile)),
                    as_mlir_value(self.c_zero_acc),
                    as_mlir_value(seed),
                )
            if const_expr(ks_hi < self.traits.K_STEPS_QK):
                self._qk_seed = seed
            if const_expr(self.traits.Q_PRESCALE):
                if const_expr(self.traits.ROWS_PER_WAVE == 16):
                    return ((seed, seed), (seed, seed)), seed
                return (seed, seed), seed
            if const_expr(self.traits.ROWS_PER_WAVE == 16):
                return ((self.c_zero_acc, self.c_zero_acc), (self.c_zero_acc, self.c_zero_acc)), seed
            return (self.c_zero_v16f32, self.c_zero_v16f32), seed
        return v_s, self._qk_seed

    def _finish_scores(self, acc, seed):
        """fp32 score = q.k * log2(e) * softmax_scale - reference, with one rounding (Q_PRESCALE: the
        MFMA already produced it from the pre-scaled Q and the seeded accumulator)."""
        if const_expr(self.traits.Q_PRESCALE):
            return acc
        scale = Vec.from_elements([as_mlir_value(self.c_sm_scale_log2e)], fx.Float32).broadcast_to(
            self.traits.ACC_W
        )
        return fmath.fma(Vec(acc), scale, Vec(as_mlir_value(seed))).ir_value()

    def _finish_half16(self, tiles, seed):
        """16 rows: finish the two 4-score tiles of a 32-key half into one 8-score vector."""
        a, b = (self._finish_scores(t, seed) for t in tiles)
        return Vec(a).shuffle(Vec(b), list(range(8))).ir_value()

    def _qk16_chain(self, k_part, q_all, tiles, ks_lo, ks_hi):
        tiles = list(tiles)
        for ks in range_constexpr(ks_lo, ks_hi):
            _q_vec = Vec(q_all)
            _base = ks * self.traits.MFMA_LANE_K
            q_pack = _q_vec.shuffle(_q_vec, [_base + i for i in range(self.traits.MFMA_LANE_K)]).ir_value()
            for t in range_constexpr(2):
                tiles[t] = _mfma_acc(k_part[ks][t], q_pack, tiles[t], self.mma_atom, self.mfma_acc_vec_type)
        return tiles

    def _qk16(self, v_k, q_all, v_s, ks_range, live_lo=None, live_hi=None):
        k_lo, k_hi = v_k
        ks_lo, ks_hi = (0, self.traits.K_STEPS_QK) if ks_range is None else ks_range
        (lo_in, hi_in), seed = self._start_scores(v_s, ks_lo, ks_hi)
        halves = []
        for k_part, tiles, live in ((k_lo, lo_in, live_lo), (k_hi, hi_in, live_hi)):
            if live is None:
                halves.append(self._qk16_chain(k_part, q_all, tiles, ks_lo, ks_hi))
            else:

                @flyc.jit
                def _qk_half(t0, t1, live):
                    if live:
                        _r = self._qk16_chain(k_part, q_all, (t0, t1), ks_lo, ks_hi)
                        t0 = _r[0]
                        t1 = _r[1]
                    return t0, t1

                halves.append(list(_qk_half(tiles[0], tiles[1], live)))
        if const_expr(ks_hi == self.traits.K_STEPS_QK):
            return (self._finish_half16(halves[0], seed), self._finish_half16(halves[1], seed))
        return (tuple(halves[0]), tuple(halves[1]))

    def qk(self, v_k, q_all_scaled_bf16, v_s=None, ks_range=None):
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            return self._qk16(v_k, q_all_scaled_bf16, v_s, ks_range)
        k_lo, k_hi = v_k
        ks_lo, ks_hi = (0, self.traits.K_STEPS_QK) if ks_range is None else ks_range
        (v_s_lo, v_s_hi), seed = self._start_scores(v_s, ks_lo, ks_hi)
        for ks in range_constexpr(ks_lo, ks_hi):
            _q_vec = Vec(q_all_scaled_bf16)
            _base = ks * self.traits.MFMA_LANE_K
            q_pack = _q_vec.shuffle(_q_vec, [_base + i for i in range(self.traits.MFMA_LANE_K)]).ir_value()
            v_s_lo = _mfma_acc(k_lo[ks], q_pack, v_s_lo, self.mma_atom, self.mfma_acc_vec_type)
            v_s_hi = _mfma_acc(k_hi[ks], q_pack, v_s_hi, self.mma_atom, self.mfma_acc_vec_type)
        if const_expr(ks_hi == self.traits.K_STEPS_QK):
            v_s_lo, v_s_hi = self._finish_scores(v_s_lo, seed), self._finish_scores(v_s_hi, seed)
        return (v_s_lo, v_s_hi)

    # Skip a 32-col QK half that is wholly -inf for this wave (window/causal edge).
    # Predicates are wave-uniform; the mask still writes -inf over skipped accs.
    def chunk_live(self, tile_idx):
        traits = self.traits
        kv0 = fx.Int32(self.tile_start(tile_idx))
        if const_expr(traits.HAS_VIS):
            live_lo = ArithValue(fx.Int32(kv0 + fx.Int32(31)) >= self.vis_w_min_lo) & (
                kv0 <= self.vis_w_max_hi
            )
            live_hi = ArithValue(fx.Int32(kv0 + fx.Int32(63)) >= self.vis_w_min_lo) & (
                fx.Int32(kv0 + fx.Int32(32)) <= self.vis_w_max_hi
            )
            return live_lo, live_hi
        q_lo = fx.Int32(self.q_start_pos_i32 + self.delta_i32)
        q_hi = fx.Int32(q_lo + fx.Int32(traits.ROWS_PER_WAVE - 1))
        live_hi = ArithValue(fx.Int32(kv0 + fx.Int32(32)) <= q_hi)
        if const_expr(traits.WINDOW_LEFT >= 0):
            win_lo = fx.Int32(q_lo - fx.Int32(traits.WINDOW_LEFT))
            live_lo = ArithValue(fx.Int32(kv0 + fx.Int32(31)) >= win_lo)
        else:
            # Dense causal: LO half is dead when kv0 already exceeds the wave's last q row.
            live_lo = ArithValue(kv0 <= q_hi)
        return live_lo, live_hi

    def qk_live(self, v_k, q_all_scaled_bf16, live_lo, live_hi, v_s=None, ks_range=None):
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            return self._qk16(v_k, q_all_scaled_bf16, v_s, ks_range, live_lo, live_hi)
        k_lo, k_hi = v_k
        traits = self.traits
        ks_lo, ks_hi = (0, traits.K_STEPS_QK) if ks_range is None else ks_range
        (s_lo_in, s_hi_in), seed = self._start_scores(v_s, ks_lo, ks_hi)

        def _chain(k_part, acc):
            for ks in range_constexpr(ks_lo, ks_hi):
                _q_vec = Vec(q_all_scaled_bf16)
                _base = ks * traits.MFMA_LANE_K
                q_pack = _q_vec.shuffle(_q_vec, [_base + i for i in range(traits.MFMA_LANE_K)]).ir_value()
                acc = _mfma_acc(k_part[ks], q_pack, acc, self.mma_atom, self.mfma_acc_vec_type)
            return acc

        if live_lo is None:
            v_s_lo = _chain(k_lo, s_lo_in)
        else:

            @flyc.jit
            def _qk_lo(v_s_lo, live_lo):
                if live_lo:
                    v_s_lo = _chain(k_lo, v_s_lo)
                return v_s_lo

            v_s_lo = _qk_lo(s_lo_in, live_lo)

        @flyc.jit
        def _qk_hi(v_s_hi, live_hi):
            if live_hi:
                v_s_hi = _chain(k_hi, v_s_hi)
            return v_s_hi

        v_s_hi = _qk_hi(s_hi_in, live_hi)
        if const_expr(ks_hi == traits.K_STEPS_QK):
            # A skipped (dead) half finishes from zero and is masked to -inf afterwards anyway.
            v_s_lo, v_s_hi = self._finish_scores(v_s_lo, seed), self._finish_scores(v_s_hi, seed)
        return (v_s_lo, v_s_hi)

    def pv_step_k(self, step, v_p, v_v, v_o):
        v_p_lo, v_p_hi = v_p
        v_pk = v_v[step]
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            # Step = (32-key half, half of the D tiles): each D tile takes its low keys first.
            p_pk = v_p_lo[0] if const_expr(step < 2) else v_p_hi[0]
            per = self.traits.ACC_TILES // 2
            for j in range_constexpr(per):
                dt = (step % 2) * per + j
                v_o[dt] = _mfma_acc(v_pk[j], p_pk, v_o[dt], self.mma_atom, self.mfma_acc_vec_type)
            return v_o
        if const_expr(step < 2):
            p_pk = v_p_lo[step]
        else:
            p_pk = v_p_hi[step - 2]
        for dc in range_constexpr(self.traits.D_CHUNKS):
            v_o[dc] = _mfma_acc(v_pk[dc], p_pk, v_o[dc], self.mma_atom, self.mfma_acc_vec_type)
        return v_o

    def pv(self, v_p, v_v, v_o):
        for step in range_constexpr(4):
            v_o = self.pv_step_k(step, v_p, v_v, v_o)
        return v_o

    def row_reduce(self, v, reducer):
        """Reduce a per-lane value over the lanes holding the same row."""
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            return _lane_quad_reduce(v, reducer, self.fm_fast)
        return _lane_pair_reduce(v, reducer, self.fm_fast)

    def reduce_max(self, v_s):
        return self.row_reduce(
            _reduce_score_pair(v_s, self.c_neg_inf, _fmax, self.fm_fast, self.traits.SCORES_HALF), _fmax
        )

    def floor_masked_max(self, row_max):
        return _fmax(row_max, self.c_neg_floor, self.fm_fast)

    def _exp2_clamped(self, x):
        """exp2 with P held at 1, which the hardware applies as an output modifier."""
        e = rocdl.exp2(T.f32, as_mlir_value(x))
        if self.ref_neg is None:
            return e
        lo = _fmax(fx.Float32(e), self.c_zero_f, self.fm_fast)
        return _fmin(fx.Float32(lo), fx.Float32(1.0), self.fm_fast)

    def exp2(self, v_s, start, length):
        n = self.traits.SCORES_HALF
        if const_expr(start == 0):
            s_lo = [Vec(v_s[0])[r] for r in range_constexpr(n)]
            lo_partial = []
            for r in range_constexpr(n):
                lo_partial.append(self._exp2_clamped(s_lo[r]))
            return Vec.from_elements(lo_partial, fx.Float32).ir_value(), v_s[1]
        lo_partial = [Vec(v_s[0])[r] for r in range_constexpr(n)]
        hi_full = []
        for r in range_constexpr(n):
            hi_full.append(self._exp2_clamped(Vec(v_s[1])[r]))
        return lo_partial, hi_full

    def cast_p_and_sum(self, l_row, v_p):
        if const_expr(not self.traits.DUALWAVE_SWP_MFMA_ROWSUM):
            tile_sum = _lane_pair_reduce(
                _reduce_score_pair(v_p, self.c_zero_f, _fadd, self.fm_fast),
                _fadd,
                self.fm_fast,
            )
            l_row = _fadd(l_row, tile_sum, self.fm_fast)
            return self.cast_p(v_p), l_row

        """Pack P to bf16 and fold the tile into the row sum; the MFMA path feeds the packs
        themselves to a ones-matrix MFMA so numerator and denominator see the same bf16 values.
        Each 16-kv pack is one 16x16x32 MFMA against the ones A operand, which also folds the
        half-wave partner, so no permlane pair reduce is left; the fence keeps the packs from
        being hoisted and the scored fptrunc supplies the wait states."""
        if const_expr(self.traits.LSE_EXACT):
            l_row = self._add_exact_sum(l_row, v_p)
        v_p = self.cast_p(v_p)
        p_lo_packs, p_hi_packs = v_p
        _sched_barrier(0)
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            # Keys 0-15, 32-47, 16-31, 48-63 of the tile: the 32-row build's row-sum order.
            for ones in self.rowsum_ones_a16:
                for pack in (p_lo_packs[0], p_hi_packs[0]):
                    l_row = _mfma_acc(ones, pack, l_row, self.rowsum_mma_atom, self.rowsum_acc_vec_type)
            return v_p, l_row
        for pks in range_constexpr(self.traits.PV_K_STEPS):
            for pack in (p_lo_packs[pks], p_hi_packs[pks]):
                l_row = _mfma_acc(
                    self.rowsum_ones_a,
                    pack,
                    l_row,
                    self.rowsum_mma_atom,
                    self.rowsum_acc_vec_type,
                )
        return v_p, l_row

    def _add_exact_sum(self, l_row, v_p):
        """LSE_EXACT: add this lane's fp32 probabilities of the tile (before the bf16 cast) to element 1
        of the row-sum accumulator, in a fixed order; rescales reach it with the rest of the vector."""
        part = _reduce_score_pair(v_p, self.c_zero_f, _fadd, None, self.traits.SCORES_HALF)
        l_vec = Vec(l_row)
        return Vec.from_elements(
            [l_vec[0], _fadd(l_vec[1], part, None), l_vec[2], l_vec[3]], fx.Float32
        ).ir_value()

    def finish_exact_sum(self, l_row):
        """LSE_EXACT: the row's fp32 sum. The ones-matrix MFMA writes the bf16 row sum into every
        element, so element 1 holds it plus this lane's fp32 partial; rescales and merges act on both
        elements alike, and the difference, summed over the lanes holding the row, is the fp32 sum."""
        l_vec = Vec(l_row)
        return self.row_reduce(_fsub(l_vec[1], l_vec[0], None), _fadd)

    def finish_row_sum(self, l_row):
        if const_expr(not self.traits.DUALWAVE_SWP_MFMA_ROWSUM):
            return l_row
        """Take the row sum out of the MFMA accumulator; D element 0 holds this lane's q."""
        return Vec(l_row)[0]

    def cast_p(self, v_p):
        traits = self.traits
        elem_dtype = self.elem_dtype

        def _pack_v8(f32_vals):
            if const_expr(traits.DTYPE_STR == "bf16"):
                # A vector fptrunc still selects v_cvt_pk_bf16_f32 pairwise, but as a scored op:
                # the backend places the pack-to-MFMA wait states itself, so consumers need no
                # hand fence (inline asm hides the VGPR def from GCNHazardRecognizer).
                f32_vec = Vec.from_elements([as_mlir_value(v) for v in f32_vals], fx.Float32)
                trunc_op = llvm.FPTruncOp(Vec.make_type(8, elem_dtype), as_mlir_value(f32_vec))
                trunc_op.operation.attributes["fastmathFlags"] = ir.Attribute.parse("#llvm.fastmath<fast>")
                return trunc_op.result
            f16_vals = []
            for i in range_constexpr(8):
                f16_vals.append(fx.Float32(f32_vals[i]).to(elem_dtype))
            return Vec.from_elements(f16_vals, elem_dtype).ir_value()

        lo_partial_list, hi_full = v_p
        p_lo_packs = []
        p_hi_packs = []
        for pks in range_constexpr(traits.PV_K_STEPS):
            p_base = pks * 8
            lo_slice = [lo_partial_list[p_base + s] for s in range_constexpr(8)]
            hi_slice = hi_full[p_base : p_base + 8]
            p_lo_packs.append(_pack_v8(lo_slice))
            p_hi_packs.append(_pack_v8(hi_slice))
        return p_lo_packs, p_hi_packs

    def safe_l_inv(self, l_row):
        l_inv = rocdl.rcp(T.f32, as_mlir_value(l_row))
        return ArithValue(fx.Float32(l_row) > self.c_zero_f).select(l_inv, self.c_zero_f)

    def load_sink_h(self):
        """Load the per-q-head attention sink (epilogue, not prologue)."""
        traits = self.traits
        _sink_rsrc = buffer_ops.create_buffer_resource(
            self.SINK,
            max_size=False,
            num_records_bytes=as_mlir_value(fx.Index(traits.NUM_HEADS_Q) * fx.Index(4)),
        )
        return fx.Float32(buffer_ops.buffer_load(_sink_rsrc, self.q_head_lane, vec_width=1, dtype=fx.Float32))

    def finalize_o_scale(self, m_row, l_row):
        """Return (o_scale, m_out, l_out): the normalizing scale applied to the unnormalized O
        and the (max, denom) pair to store as LSE. m_row/l_row are in the log2 domain
        (l_row = sum_j 2^(s_j - m_row)).

        With HAS_SINK, fold the learned per-head sink (a virtual key with logit=sink_h,
        value=0) into the denominator, mirroring sparse_mla_fwd._epi_scalars:
            mf = max(m_row, sink_log2);  af = 2^(m_row-mf);  st = 2^(sink_log2-mf)
            l_out = l_row*af + st;  O *= af/l_out  (sink's value=0 -> no O contribution)
        Without HAS_SINK, af==1 and mf==m_row, so this is byte-identical to the plain 1/l path."""
        if const_expr(self.traits.HAS_SINK):
            fm = self.fm_fast
            sink_log2 = _fmul(self.load_sink_h(), fx.Float32(LOG2E), fm)
            mf = fx.Float32(_fmax(m_row, sink_log2, fm))
            af = fx.Float32(rocdl.exp2(T.f32, _fsub(m_row, mf, fm)))
            st = fx.Float32(rocdl.exp2(T.f32, _fsub(sink_log2, mf, fm)))
            l_out = fx.Float32(_fadd(_fmul(l_row, af, fm), st, fm))
            o_scale = fx.Float32(_fmul(af, self.safe_l_inv(l_out), fm))
            return o_scale, mf, l_out
        return self.safe_l_inv(l_row), m_row, l_row

    def scale_o(self, v_o, scale_scalar):
        scale_vec = Vec.from_elements([scale_scalar], fx.Float32).broadcast_to(self.traits.ACC_W)
        for dc in range_constexpr(self.traits.ACC_TILES):
            v_o[dc] = _fmul(Vec(v_o[dc]), scale_vec, self.fm_fast)

    def scores_for_softmax(self, v_s):
        return v_s

    def shift_scores(self, v_s, row_max):
        if isinstance(v_s[0], list):
            v_s = _score_lists_to_vecs(v_s)
        shifted = []
        for half in v_s:
            shifted.append(
                Vec.from_elements(
                    [
                        as_mlir_value(_fsub(Vec(half)[r], row_max, self.fm_fast))
                        for r in range_constexpr(self.traits.SCORES_HALF)
                    ],
                    fx.Float32,
                ).ir_value()
            )
        return tuple(shifted)

    def rebase_if_needed(self, ref, l_row, v_s, v_o, pending=None):
        """Raise the reference only for a tile that has outrun it, which is rare.

        With the Cauchy-Schwarz bound armed the trigger is loop-invariant, so the 32-score
        max tree moves inside the guard and only runs for a row whose bound clears the
        reference. Without it the tile's own maximum is the trigger and has to be reduced
        on every tile to find out.

        The accumulator correction this site owes is applied to whatever ``v_o`` holds when
        the branch runs, so the caller decides how much of the P*V it covers. A trigger that
        only resolves after the P*V has to place the branch there and correct its own site.
        A loop-invariant trigger can instead run the branch before the P*V and hand the
        correction to ``pending`` for the next site to pay, once its P*V has landed: that
        keeps the P*V MFMAs and the exp2 chain they hide in one scheduling region and still
        costs one branch per site, which only works because both sites test the same
        wave-uniform value."""
        if isinstance(v_s[0], list):
            v_s = _score_lists_to_vecs(v_s)
        gated = self.bound_over_ref is not None
        # Only a row without the score-bound floor can sit at the floor, and those take the exact trigger.
        assert not (gated and self.seed_floored), "a floored seed needs the exact per-tile trigger"
        if const_expr(not gated):
            m_lane_always = _reduce_score_tree(v_s, _fmax, self.fm_fast, self.traits.SCORES_HALF)
            assert pending is None, "an exact trigger cannot pay another site's debt"
            if const_expr(self.seed_floored):
                # The scores are s - off, off being what the seed subtracted (see seed_offset). A row
                # outruns its reference once a score clears ref - off: +0 for a seeded row, and the
                # floor itself for one that has met no live key, which any live score clears.
                off = _fsub(self.c_zero_f, Vec(as_mlir_value(self.score_acc_seed()))[0], self.fm_fast)
                ref_over_off = _fsub(ref, off, self.fm_fast)
                fired = _wave_any(ArithValue(fx.Float32(m_lane_always) > fx.Float32(ref_over_off)))
            else:
                fired = _wave_any(ArithValue(fx.Float32(m_lane_always) > self.c_zero_f))
        else:
            fired = self.bound_over_ref
        seed_in = self.score_acc_seed()

        def _then():
            if const_expr(gated):
                m_lane = _reduce_score_tree(v_s, _fmax, self.fm_fast, self.traits.SCORES_HALF)
            else:
                m_lane = m_lane_always
            m_tile = self.row_reduce(m_lane, _fmax)
            if const_expr(self.traits.CAUSAL):
                m_tile = self.floor_masked_max(m_tile)
            if const_expr(self.seed_floored):
                # New reference max(ref, off + m_tile + margin), carried relative to off. A floored
                # row adopts its first live tile's maximum + margin (r is 0 against an empty sum);
                # one whose tile is masked too keeps the floor, with r = 1.
                own = ArithValue(fx.Float32(m_tile) > fx.Float32(ref_over_off))
                delta_own = _fmax(
                    _fadd(m_tile, fx.Float32(REF_MARGIN), self.fm_fast), ref_over_off, self.fm_fast
                )
                r_own = fx.Float32(rocdl.exp2(T.f32, _fsub(ref_over_off, delta_own, self.fm_fast)))
                ref_new = own.select(_fadd(off, delta_own, self.fm_fast), ref)
            else:
                own = ArithValue(fx.Float32(m_tile) > self.c_zero_f)
                delta_own = _fmax(
                    _fadd(m_tile, fx.Float32(REF_MARGIN), self.fm_fast), self.c_zero_f, self.fm_fast
                )
                r_own = fx.Float32(rocdl.exp2(T.f32, _fsub(self.c_zero_f, delta_own, self.fm_fast)))
                ref_new = own.select(_fadd(ref, delta_own, self.fm_fast), ref)
            # A row that did not outrun its own reference keeps it exactly: its scores are shifted
            # by 0 and its row sum and accumulator scaled by 1, both exact.
            delta = fx.Float32(own.select(delta_own, self.c_zero_f))
            r = fx.Float32(own.select(r_own, fx.Float32(1.0)))
            out = [ref_new, self.scale_l_by(l_row, r)]
            for half in v_s:
                out.append(
                    Vec.from_elements(
                        [
                            as_mlir_value(_fsub(Vec(half)[i], delta, self.fm_fast))
                            for i in range_constexpr(self.traits.SCORES_HALF)
                        ],
                        fx.Float32,
                    ).ir_value()
                )
            # The next tile's seed goes through seed_offset too: a row still at the floor after a
            # rebase other rows fired must stay unseeded.
            out.append(
                Vec.from_elements(
                    [as_mlir_value(_fsub(self.c_zero_f, self.seed_offset(out[0]), self.fm_fast))], fx.Float32
                ).broadcast_to(self.traits.ACC_W)
            )
            out += self._scale_acc(v_o, r if pending is None else pending[1])
            if const_expr(pending is not None):
                out.append(r)
            return out

        tail = list(v_o) + ([] if pending is None else [self.no_rescale()])
        res = _if_wave(fired, [ref, l_row] + list(v_s) + [seed_in] + tail, _then)
        self.set_ref(res[0])
        self.set_seed_vec(res[4])
        nd = self.traits.ACC_TILES
        v_o_out = list(res[5 : 5 + nd])
        if const_expr(pending is None):
            return res[0], res[1], (res[2], res[3]), v_o_out
        return res[0], res[1], (res[2], res[3]), v_o_out, (fired, res[5 + nd])

    def segment_start(self, tile_idx):
        return ArithValue(fx.Index(tile_idx) % fx.Index(self.traits.SEGMENT_TILES) == fx.Index(0))

    def empty_row_sum(self):
        return self.c_zero_v4f32 if const_expr(self.traits.DUALWAVE_SWP_MFMA_ROWSUM) else self.c_zero_f

    def empty_outer(self):
        """The outer (reference, row sum, accumulator) state before any segment is merged."""
        row_sum = self.c_zero_v4f32 if const_expr(self.traits.LSE_EXACT) else self.c_zero_f
        return [self.c_neg_floor, row_sum] + [self.c_zero_acc] * self.traits.ACC_TILES

    def segment_row_sum(self, l_row):
        """The row sum a finished segment merges with: the scalar, or (LSE_EXACT) the accumulator
        vector, whose element 0 merges with the same operations as the scalar."""
        return l_row if const_expr(self.traits.LSE_EXACT) else self.finish_row_sum(l_row)

    def merge_segment(self, outer, m_row, l_seg, v_o, width=None):
        """Outer state after merging one finished segment (reference m_row, scalar row sum l_seg,
        accumulator v_o): M' = max(M, m), L' = L 2^(M - M') + l 2^(m - M'), likewise A. Plain IEEE
        operations, so every kernel that merges computes the same bits."""
        width = self.traits.ACC_W if width is None else width
        big_m, big_l, big_a = outer[0], outer[1], outer[2:]
        m_new = _fmax(big_m, m_row, None)
        a = fx.Float32(rocdl.exp2(T.f32, _fsub(big_m, m_new, None)))
        b = fx.Float32(rocdl.exp2(T.f32, _fsub(m_row, m_new, None)))
        if const_expr(self.traits.LSE_EXACT and width == self.traits.ACC_W):
            a4 = Vec.from_elements([as_mlir_value(a)], fx.Float32).broadcast_to(4)
            b4 = Vec.from_elements([as_mlir_value(b)], fx.Float32).broadcast_to(4)
            l_new = _fadd(_fmul(Vec(big_l), a4, None), _fmul(Vec(l_seg), b4, None), None)
        else:
            l_new = _fadd(_fmul(big_l, a, None), _fmul(l_seg, b, None), None)
        a_vec = Vec.from_elements([as_mlir_value(a)], fx.Float32).broadcast_to(width)
        b_vec = Vec.from_elements([as_mlir_value(b)], fx.Float32).broadcast_to(width)
        acc = [
            _fadd(_fmul(Vec(big_a[dc]), a_vec, None), _fmul(Vec(v_o[dc]), b_vec, None), None)
            for dc in range_constexpr(len(v_o))
        ]
        return [m_new, l_new] + acc

    def _store_split_segment(self, seg, m_row, l_row, v_o):
        """SPLIT: store the state of segment ``seg`` (an index Value) if it is one of this program's.
        The workspace descriptor is unbounded, so a masked store would still land somewhere: an
        out-of-range segment (walk tiles outside the program's run or past the sequence's keys,
        always empty) goes to the trash slot after the last one max_seqlen_k allows instead."""
        first = self._first_split_segment()
        in_range = (
            ArithValue(fx.Index(seg) >= first)
            & ArithValue(fx.Index(seg) < first + self.split_run)
            & ArithValue(fx.Index(seg) < self.seq_segments)
        )
        target = fx.Index(in_range.select(fx.Index(seg), self.trash_slot))
        self.store_partial(m_row, self.finish_row_sum(l_row), v_o, target)

    def store_empty_partials(self):
        """SPLIT: write every segment slot of this program's run (within the sequence's segments)
        as an empty segment first."""
        zeros = [self.c_zero_acc] * self.traits.ACC_TILES
        first = self._first_split_segment()
        end = first + self.split_run
        end = fx.Index(ArithValue(end < self.seq_segments).select(end, self.seq_segments))
        _for_index(first, end, lambda seg: self.store_partial(self.c_neg_floor, self.c_zero_f, zeros, seg))

    def store_last_split_segment(self, last_tile, m_row, l_row, v_o):
        self._store_split_segment(
            fx.Index(last_tile) // fx.Index(self.traits.SEGMENT_TILES), m_row, l_row, v_o
        )

    def _restart_state(self):
        """The empty row state (reference, row sum, accumulator) a segment restarts from, built in
        the segment-start branch from opaque constants (see ``_opaque_f32``): the same values."""
        zero = _opaque_f32(self.c_zero_f)
        floor = _opaque_f32(self.c_neg_floor)
        acc = Vec.from_elements([zero], fx.Float32).broadcast_to(self.traits.ACC_W)
        if const_expr(self.traits.DUALWAVE_SWP_MFMA_ROWSUM):
            row_sum = Vec.from_elements([zero], fx.Float32).broadcast_to(4)
        else:
            row_sum = zero
        return [floor, row_sum] + [acc] * self.traits.ACC_TILES

    def segment_boundary(self, tile_idx, m_row, l_row, v_o, outer):
        """Before the rebase of tile ``tile_idx``: if it opens a segment, merge the finished segment
        into ``outer`` (SPLIT: store it to its slot) and restart the row state empty."""
        if const_expr(self.traits.SEGMENT_TILES == 0):
            return m_row, l_row, v_o, outer
        nd = self.traits.ACC_TILES
        if const_expr(self.traits.SPLIT_MODE == 1):

            def _then_split():
                finished = fx.Index(tile_idx) // fx.Index(self.traits.SEGMENT_TILES) - fx.Index(1)
                self._store_split_segment(finished, m_row, l_row, v_o)
                return self._restart_state()

            res = _if_wave(self.segment_start(tile_idx), [m_row, l_row] + list(v_o), _then_split)
            self.set_ref(res[0])
            return res[0], res[1], list(res[2 : 2 + nd]), outer

        def _then():
            merged = self.merge_segment(outer, m_row, self.segment_row_sum(l_row), v_o)
            return self._restart_state() + merged

        res = _if_wave(self.segment_start(tile_idx), [m_row, l_row] + list(v_o) + list(outer), _then)
        self.set_ref(res[0])
        return res[0], res[1], list(res[2 : 2 + nd]), list(res[2 + nd :])

    def _partial_rsrc_and_base(self, seg):
        """Workspace descriptor and this lane's first element for segment ``seg``: per program
        (segment, sequence, query block, split head) and thread, [reference, row sum, accumulator]."""
        traits = self.traits
        stride = 2 + traits.ACC_FLOATS
        num_seqs = fx.Index(gpu.grid_dim.x if traits.SEQ_MAJOR else gpu.grid_dim.z)
        num_q_blocks = fx.Index(gpu.grid_dim.y)
        prog = ((fx.Index(seg) * num_seqs + self.batch_idx) * num_q_blocks + self.q_block_idx) * fx.Index(
            traits.SPLIT_HEADS
        ) + self.split_head
        # The program's base goes into the descriptor in 64 bits: 32-bit byte offsets from the
        # workspace start wrap past 4 GiB (long-context decode at large batch).
        prog_bytes = fx.Int64(prog) * fx.Int64(traits.BLOCK_SIZE * stride * 4)
        # Bounded to the program's slot, so a masked (redirected) access is dropped.
        rsrc = buffer_ops.create_buffer_resource(
            self.Partial, num_records_bytes=traits.BLOCK_SIZE * stride * 4, base_byte_offset=prog_bytes
        )
        return rsrc, fx.Int32(self.tid * fx.Index(stride))

    def _row_is_real(self):
        """Only rows of a real token store and load partials: packed decode fills a few rows of a
        block (one token x the query group), and the rest would multiply the workspace traffic."""
        return as_mlir_value(ArithValue(self.q_row < self.seqlen_q_v))

    def store_partial(self, m_row, l_seg, v_o, seg):
        rsrc, base = self._partial_rsrc_and_base(seg)
        real = self._row_is_real()
        buffer_ops.buffer_store(as_mlir_value(fx.Float32(m_row)), rsrc, as_mlir_value(base), mask=real)
        buffer_ops.buffer_store(
            as_mlir_value(fx.Float32(l_seg)), rsrc, as_mlir_value(base + fx.Int32(1)), mask=real
        )
        w = self.traits.ACC_W
        for dc in range_constexpr(self.traits.ACC_TILES):
            for q4 in range_constexpr(w // 4):
                part = Vec(v_o[dc]).shuffle(Vec(v_o[dc]), [q4 * 4 + i for i in range(4)])
                off = base + fx.Int32(2 + dc * w + q4 * 4)
                buffer_ops.buffer_store(as_mlir_value(part), rsrc, as_mlir_value(off), mask=real)

    def load_partial_piece(self, seg, piece):
        """Reference, row sum and accumulator floats [8 piece, 8 piece + 8) (``piece`` an index
        Value) of segment ``seg``."""
        rsrc, base = self._partial_rsrc_and_base(seg)
        real = self._row_is_real()
        m_row = fx.Float32(
            buffer_ops.buffer_load(rsrc, as_mlir_value(base), vec_width=1, dtype=fx.Float32, mask=real)
        )
        l_seg = fx.Float32(
            buffer_ops.buffer_load(
                rsrc, as_mlir_value(base + fx.Int32(1)), vec_width=1, dtype=fx.Float32, mask=real
            )
        )
        off = base + fx.Int32(2) + fx.Int32(fx.Index(piece) * fx.Index(8))
        parts = [
            Vec(
                buffer_ops.buffer_load(
                    rsrc, as_mlir_value(off + fx.Int32(q * 4)), vec_width=4, dtype=fx.Float32, mask=real
                )
            )
            for q in range_constexpr(2)
        ]
        return m_row, l_seg, parts[0].shuffle(parts[1], list(range(8))).ir_value()

    def load_partial_chunk(self, seg, dc):
        """Reference, row sum and accumulator chunk ``dc`` (an index Value) of segment ``seg``."""
        rsrc, base = self._partial_rsrc_and_base(seg)
        real = self._row_is_real()
        m_row = fx.Float32(
            buffer_ops.buffer_load(rsrc, as_mlir_value(base), vec_width=1, dtype=fx.Float32, mask=real)
        )
        l_seg = fx.Float32(
            buffer_ops.buffer_load(
                rsrc, as_mlir_value(base + fx.Int32(1)), vec_width=1, dtype=fx.Float32, mask=real
            )
        )
        off = base + fx.Int32(2) + fx.Int32(fx.Index(dc) * fx.Index(16))
        parts = [
            Vec(
                buffer_ops.buffer_load(
                    rsrc, as_mlir_value(off + fx.Int32(q4 * 4)), vec_width=4, dtype=fx.Float32, mask=real
                )
            )
            for q4 in range_constexpr(4)
        ]
        lo = parts[0].shuffle(parts[1], list(range(8)))
        hi = parts[2].shuffle(parts[3], list(range(8)))
        return m_row, l_seg, Vec(lo).shuffle(Vec(hi), list(range(16))).ir_value()

    def load_partial(self, seg):
        rsrc, base = self._partial_rsrc_and_base(seg)
        m_row = fx.Float32(buffer_ops.buffer_load(rsrc, as_mlir_value(base), vec_width=1, dtype=fx.Float32))
        l_seg = fx.Float32(
            buffer_ops.buffer_load(rsrc, as_mlir_value(base + fx.Int32(1)), vec_width=1, dtype=fx.Float32)
        )
        v_o = []
        for dc in range_constexpr(self.traits.D_CHUNKS):
            parts = []
            for q4 in range_constexpr(4):
                off = base + fx.Int32(2 + dc * 16 + q4 * 4)
                parts.append(
                    Vec(buffer_ops.buffer_load(rsrc, as_mlir_value(off), vec_width=4, dtype=fx.Float32))
                )
            lo = parts[0].shuffle(parts[1], list(range(8)))
            hi = parts[2].shuffle(parts[3], list(range(8)))
            v_o.append(Vec(lo).shuffle(Vec(hi), list(range(16))).ir_value())
        return m_row, l_seg, v_o

    def no_rescale(self):
        """The neutral accumulator rescale a site hands on when the reference did not move."""
        return as_mlir_value(fx.Float32(1.0))

    def _scale_acc(self, v_o, rescale):
        r_vec = Vec.from_elements([as_mlir_value(rescale)], fx.Float32).broadcast_to(self.traits.ACC_W)
        return [_fmul(Vec(v_o[dc]), r_vec, self.fm_fast) for dc in range_constexpr(len(v_o))]

    def rebase_acc(self, v_o, pending):
        """Apply a reference rise to the output accumulator, once the P*V measured against the old reference has been added to it."""
        fired, rescale = pending
        return list(_if_wave(fired, list(v_o), lambda: self._scale_acc(v_o, rescale)))

    def scale_l_by(self, l_row, rescale):
        """Apply a row-max correction to the running row sum, in whichever form it is held.

        The MFMA row sum lives in an accumulator vector rather than a scalar; only element 0
        is ever read, but the correction has to reach every lane the accumulator feeds."""
        if rescale is None:
            return l_row
        if const_expr(self.traits.DUALWAVE_SWP_MFMA_ROWSUM):
            return (Vec(l_row) * fx.Float32(rescale)).ir_value()
        return _fmul(l_row, rescale, self.fm_fast)

    def v_s_vec_to_lists(self, v_s):
        s_lo, s_hi = v_s
        return (
            [Vec(s_lo)[r] for r in range_constexpr(self.traits.SCORES_HALF)],
            [Vec(s_hi)[r] for r in range_constexpr(self.traits.SCORES_HALF)],
        )

    def _vis_mask_inplace(self, v_s, tile_idx):
        """Keep a score only if its key lies in the row's [lo, hi]."""
        s_lo, s_hi = v_s
        col_base = fx.Int32(tile_idx * self.traits.BLOCK_N) + fx.Int32(self.score_col_lane)
        for r in range_constexpr(self.traits.SCORES_HALF):
            col_lo = col_base + fx.Int32((r // 4) * 8 + (r % 4))
            col_hi = col_lo + fx.Int32(32)
            for lst, col in ((s_lo, col_lo), (s_hi, col_hi)):
                keep = ArithValue(col >= self.vis_lo_row) & (col <= self.vis_hi_row)
                lst[r] = keep.select(lst[r], self.c_neg_inf)

    def _causal_mask_inplace(self, v_s, tile_idx, q_row_i32=None, *, do_causal=True, do_window=True):
        # Python bools: each instantiation emits only the requested edge.
        if q_row_i32 is None:
            q_row_i32 = self.q_row_i32
        traits = self.traits
        if const_expr(traits.HAS_VIS):
            self._vis_mask_inplace(v_s, tile_idx)
            return
        s_lo, s_hi = v_s
        kv_tile_start = tile_idx * traits.BLOCK_N
        kv_start_i32 = fx.Int32(kv_tile_start)
        # lane>=32 has a larger n offset in the K-permuted P layout.
        lane_off_i32 = fx.Int32(self.score_col_lane)
        rel_lo_i32 = fx.Int32(q_row_i32 + self.delta_i32 - kv_start_i32 - lane_off_i32)
        rel_hi_i32 = fx.Int32(rel_lo_i32 - fx.Int32(32))
        neg_inf_i32 = fx.Int32(traits.NEG_INF_F32_BITS)

        pair_thresholds = [(0, 1), (2, 3), (8, 9), (10, 11), (16, 17), (18, 19), (24, 25), (26, 27)]
        pair_thresholds = pair_thresholds[: traits.SCORES_HALF // 2]
        if const_expr(do_causal):
            _apply_dualwave_mask_pair(s_lo, rel_lo_i32, neg_inf_i32, pair_thresholds, "lt")
            _apply_dualwave_mask_pair(s_hi, rel_hi_i32, neg_inf_i32, pair_thresholds, "lt")
        # SWA left window: additionally mask columns below the window (phys_kv < q_row + delta - W).
        if const_expr(traits.WINDOW_LEFT >= 0 and do_window):
            w_i32 = fx.Int32(traits.WINDOW_LEFT)
            rel_win_lo_i32 = fx.Int32(rel_lo_i32 - w_i32)
            rel_win_hi_i32 = fx.Int32(rel_hi_i32 - w_i32)
            _apply_dualwave_mask_pair(s_lo, rel_win_lo_i32, neg_inf_i32, pair_thresholds, "gt")
            _apply_dualwave_mask_pair(s_hi, rel_win_hi_i32, neg_inf_i32, pair_thresholds, "gt")

    def causal_mask_prologue_if_needed(
        self, v_s, tile_idx=None, kv_end_pos=None, q_start_pos_i32=None, q_row_i32=None, *, kv_end_tile=None
    ):
        if tile_idx is None:
            tile_idx = fx.Index(0)
        if kv_end_pos is None:
            end_tile = tile_idx + fx.Index(1) if kv_end_tile is None else kv_end_tile
            kv_end_pos = self.tile_start(end_tile)
        if q_start_pos_i32 is None:
            q_start_pos_i32 = self.q_start_pos_i32
        if q_row_i32 is None:
            q_row_i32 = self.q_row_i32

        traits = self.traits
        # SWA lower-edge guard is deliberately conservative; _causal_mask_inplace is a no-op on tiles that need no masking.
        kv_start_pos_w = self.tile_start(tile_idx)

        @flyc.jit
        def _causal_mask_prologue_if_needed(v_s, tile_idx, kv_end_pos, q_start_pos_i32, q_row_i32):
            s_lo, s_hi = v_s
            if const_expr(traits.HAS_VIS):
                # Mask unless every row of the wave sees the whole tile.
                _need_vis = ArithValue(fx.Int32(kv_start_pos_w) < self.vis_w_max_lo) | (
                    fx.Int32(fx.Int32(kv_end_pos) - fx.Int32(1)) > self.vis_w_min_hi
                )
                if _need_vis:
                    lo_list, hi_list = self.v_s_vec_to_lists((s_lo, s_hi))
                    self._vis_mask_inplace((lo_list, hi_list), tile_idx)
                    s_lo, s_hi = _score_lists_to_vecs((lo_list, hi_list))
                return s_lo, s_hi
            _need = q_start_pos_i32 + self.delta_i32 < fx.Int32(kv_end_pos)
            if const_expr(traits.WINDOW_LEFT >= 0):
                # Window and causal edges never share a tile; apply each mask only when needed.
                _win_edge = (
                    q_start_pos_i32 + fx.Int32(traits.BLOCK_M) + self.delta_i32 - fx.Int32(traits.WINDOW_LEFT)
                )
                _need_win = ArithValue(fx.Int32(kv_start_pos_w) < _win_edge)
                if _need:
                    lo_list, hi_list = self.v_s_vec_to_lists((s_lo, s_hi))
                    self._causal_mask_inplace(
                        (lo_list, hi_list), tile_idx, q_row_i32=q_row_i32, do_window=False
                    )
                    s_lo, s_hi = _score_lists_to_vecs((lo_list, hi_list))
                if _need_win:
                    lo_list, hi_list = self.v_s_vec_to_lists((s_lo, s_hi))
                    self._causal_mask_inplace(
                        (lo_list, hi_list), tile_idx, q_row_i32=q_row_i32, do_causal=False
                    )
                    s_lo, s_hi = _score_lists_to_vecs((lo_list, hi_list))
            else:
                if _need:
                    lo_list, hi_list = self.v_s_vec_to_lists(v_s)
                    self._causal_mask_inplace((lo_list, hi_list), tile_idx, q_row_i32=q_row_i32)
                    s_lo, s_hi = _score_lists_to_vecs((lo_list, hi_list))
            return s_lo, s_hi

        return _causal_mask_prologue_if_needed(v_s, tile_idx, kv_end_pos, q_start_pos_i32, q_row_i32)

    def causal_mask_split_prologue_if_needed(self, v_s, offset_tiles=0, end_offset_tiles=1):
        return self.causal_mask_prologue_if_needed(
            v_s,
            self.split_tile(offset_tiles),
            kv_end_tile=self.split_tile(end_offset_tiles),
        )

    def seq_pad_mask_if_needed(self, v_s, tile_idx):
        traits = self.traits
        seqlen_kv_i32 = self.seqlen_kv_i32

        @flyc.jit
        def _seq_pad_mask_if_needed(v_s, tile_idx):
            s_lo, s_hi = v_s
            kv_tile_end = (tile_idx + fx.Index(1)) * traits.BLOCK_N
            if fx.Int32(kv_tile_end) > seqlen_kv_i32:
                lo_list, hi_list = self.v_s_vec_to_lists(v_s)
                col_base = fx.Int32(tile_idx * self.traits.BLOCK_N) + fx.Int32(self.score_col_lane)
                for r in range_constexpr(self.traits.SCORES_HALF):
                    col_lo = col_base + fx.Int32((r // 4) * 8 + (r % 4))
                    col_hi = col_lo + fx.Int32(32)
                    lo_list[r] = ArithValue(col_lo < self.seqlen_kv_i32).select(lo_list[r], self.c_neg_inf)
                    hi_list[r] = ArithValue(col_hi < self.seqlen_kv_i32).select(hi_list[r], self.c_neg_inf)
                s_lo, s_hi = _score_lists_to_vecs((lo_list, hi_list))
            return s_lo, s_hi

        return _seq_pad_mask_if_needed(v_s, tile_idx)

    def _paged_tile_start(self, tile_start):
        """Byte offset of one KV tile in a paged cache and its key count below the sequence length
        (0 to BLOCK_N): the tile's page from the block table, then its row in the page. Pages are
        stride_kv_page elements apart (page_size rows for a packed cache; more when K and V pages
        alternate in one buffer)."""
        traits = self.traits
        page = traits.PAGE_SIZE
        keys = fx.Int32(self.seqlen_kv_v) - fx.Int32(tile_start)
        # A tile past the sequence reads no key; point it at the row's first entry, which exists.
        page_idx = fx.Index(ArithValue(keys > fx.Int32(0)).select(tile_start // fx.Index(page), fx.Index(0)))
        entry = fx.Int32(self.batch_idx * fx.Index(self.block_table_stride) + page_idx)
        blk = fx.Int32(
            buffer_ops.buffer_load(
                self.bt_rsrc, as_mlir_value(entry), vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )
        row_bytes = self.stride_kv_n_v * fx.Index(traits.BF16_BYTES)
        offset = fx.Int64(blk) * fx.Int64(self.stride_kv_page_v * fx.Index(traits.BF16_BYTES)) + fx.Int64(
            fx.Int32(tile_start % fx.Index(page))
        ) * fx.Int64(row_bytes)
        keys = fx.Int32(ArithValue(keys < fx.Int32(0)).select(fx.Int32(0), keys))
        keys = fx.Int32(ArithValue(keys > fx.Int32(traits.BLOCK_N)).select(fx.Int32(traits.BLOCK_N), keys))
        return offset, keys, row_bytes

    def _paged_tile_div(self, tensor, tile_start):
        """View of one KV tile of a paged cache: based at its page row, sized to the tile's keys
        that lie below the sequence length."""
        offset, keys, row_bytes = self._paged_tile_start(tile_start)
        base_iter = fx.get_iter(tensor)
        base_i64 = fx.Int64(fx.ptrtoint(base_iter))
        shifted = fx.inttoptr(base_iter.type, base_i64 + offset)
        buf_ptr = fx.rocdl.make_buffer_ptr(shifted, num_records_bytes=fx.Int64(fx.Index(keys) * row_bytes))
        layout = fx.make_layout(fx.Int32(fx.Index(self.traits.BLOCK_N) * self.stride_kv_n_v), fx.Int32(1))
        return fx.logical_divide(fx.make_view(buf_ptr, layout), fx.make_layout(1, 1))

    def _paged_tile_rsrc(self, tensor, tile_start):
        """_paged_tile_div as a raw buffer descriptor, in SGPRs: the tile's base and key count are
        uniform per program, but derive from vector loads (the sequence length), and a descriptor
        left in VGPRs wraps every DMA that uses it in a readfirstlane waterfall loop."""
        offset, keys, row_bytes = self._paged_tile_start(tile_start)
        base = fx.Int64(fx.ptrtoint(fx.get_iter(tensor))) + offset
        base = rocdl.readfirstlane(T.i64, as_mlir_value(base))
        num_records = rocdl.readfirstlane(T.i32, as_mlir_value(fx.Int32(fx.Index(keys) * row_bytes)))
        return buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=num_records)

    def _load_kv(self, tile_start, buf_id, dma_m0, div, num_dma):
        src_base = self.kv_gmem_elem_offset
        if const_expr(self.traits.PAGE_SIZE > 0 and self.traits.KV_CACHE_AUX):
            rsrc = self._paged_tile_rsrc(div, tile_start)
            for wr in range_constexpr(self.dma_wave_reps):
                eff_wave = self.wave_id + fx.Index(wr * self.traits.NUM_WAVES)
                for d in range_constexpr(num_dma):
                    n_in_tile = self.n_in_warp * self.traits.SMEM_N_RPT + eff_wave
                    global_d = self.d_bucket * self.traits.VEC_KV + d * self.traits.D_128B_SIZE
                    src_elem = src_base + n_in_tile * self.stride_kv_n_v + global_d
                    rocdl.raw_ptr_buffer_load_lds(
                        rsrc,
                        buffer_ops.create_llvm_ptr(
                            fx.Index(fx.Int32(dma_m0[buf_id][wr][d])), address_space=3
                        ),
                        fx.Int32(self.traits.DMA_BYTES),
                        fx.Int32(src_elem * fx.Index(self.traits.BF16_BYTES)),
                        fx.Int32(0),
                        fx.Int32(0),
                        self.traits.KV_CACHE_AUX,
                    )
            return
        if const_expr(self.traits.PAGE_SIZE > 0):
            div = self._paged_tile_div(div, tile_start)
            soffset = 0
        else:
            soffset = tile_start * self.stride_kv_n_v
        # w_rep: each wave fills DMA_WAVE_REPS LDS lines (1 for 8-wave, 2 for 4-wave).
        for wr in range_constexpr(self.dma_wave_reps):
            eff_wave = self.wave_id + fx.Index(wr * self.traits.NUM_WAVES)
            for d in range_constexpr(num_dma):
                # LDS line stride = SMEM_N_RPT (# lines, always 8), NOT NUM_WAVES: at the 8-wave
                # CTA they coincide, but a 4-wave CTA needs each wave to fill 2 lines, with
                # ``eff_wave`` carrying the effective line index (wave_id + w_rep*NUM_WAVES).
                n_in_tile = self.n_in_warp * self.traits.SMEM_N_RPT + eff_wave
                global_d = self.d_bucket * self.traits.VEC_KV + d * self.traits.D_128B_SIZE
                src_elem = src_base + n_in_tile * self.stride_kv_n_v + global_d
                # 128-bit global->LDS DMA; `src_elem` is voffset, `soffset` is scaled by the atom.
                lds_ptr = fx.inttoptr(self.lds_ptr_ty, fx.Int32(dma_m0[buf_id][wr][d]))
                dst = fx.make_view(lds_ptr, fx.make_layout(1, 1))
                src = fx.slice(div, (None, fx.Int32(src_elem)))
                fx.copy(self.dma_atom, src, dst, soffset=fx.Int32(soffset))

    def load_k_tile(self, tile_idx, buf_id):
        k = self.K if const_expr(self.traits.PAGE_SIZE > 0) else self.k_div
        self._load_kv(self.tile_start(tile_idx), buf_id, self.k_dma_m0, k, self.NUM_DMA_K)

    def load_k_split(self, offset_tiles, buf_id):
        self.load_k_tile(self.split_tile(offset_tiles), buf_id)

    def load_v_tile(self, tile_idx, buf_id):
        v = self.V if const_expr(self.traits.PAGE_SIZE > 0) else self.v_div
        self._load_kv(self.tile_start(tile_idx), buf_id, self.v_dma_m0, v, self.NUM_DMA_V)

    def load_v_split(self, offset_tiles, buf_id):
        self.load_v_tile(self.split_tile(offset_tiles), buf_id)

    def lds_load_k(self, buf_id, urk_base=None, ks_range=None, k_regs=None):
        """Read this buffer's K packs for k-steps [ks_range). Splitting the range keeps only half the K tile resident in registers at once."""
        if urk_base is None:
            urk_base = self.k_lds_read_base_per_lane
        ks_lo, ks_hi = (0, self.traits.K_STEPS_QK) if ks_range is None else ks_range
        k_base = _k_buf_base(self.traits, buf_id)
        if k_regs is None:
            k_lo = [None] * self.traits.K_STEPS_QK
            k_hi = [None] * self.traits.K_STEPS_QK
        else:
            k_lo, k_hi = k_regs
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            # Per k-step (32 of D) the two score tiles of each 32-key half.
            for ks in range_constexpr(ks_lo, ks_hi):
                ks_off = (ks // 2) * self.traits.K_LDS_TO_REG_KSTEP_OUTER_STRIDE + (ks % 2) * 32
                packs = [
                    _load_k_pack_aligned(
                        self.traits,
                        self.lds_kv_base_ptr,
                        k_base + self.k16_read_base[t] + ks_off + hi,
                        buf_id,
                        self.kv_mfma_pack_type,
                    )  # fmt: skip
                    for hi in (0, self.traits.K_LDS_TO_REG_N_STRIP_STRIDE)
                    for t in range_constexpr(2)
                ]
                k_lo[ks] = (packs[0], packs[1])
                k_hi[ks] = (packs[2], packs[3])
            return (k_lo, k_hi)

        for ks in range_constexpr(ks_lo, ks_hi):
            ks_off = (ks // 4) * self.traits.K_LDS_TO_REG_KSTEP_OUTER_STRIDE + (
                ks % 4
            ) * self.traits.K_LDS_TO_REG_KSTEP_INNER_STRIDE
            _idx_lo = k_base + urk_base + ks_off
            k_lo[ks] = _load_k_pack_aligned(
                self.traits,
                self.lds_kv_base_ptr,
                _idx_lo,
                buf_id,
                self.kv_mfma_pack_type,
            )
            k_hi[ks] = _load_k_pack_aligned(
                self.traits,
                self.lds_kv_base_ptr,
                _idx_lo + self.traits.K_LDS_TO_REG_N_STRIP_STRIDE,
                buf_id,
                self.kv_mfma_pack_type,
            )
        return (k_lo, k_hi)

    def lds_load_v(self, buf_id, urv_base=None, substeps=None, packs=None):
        if urv_base is None:
            urv_base = self.v_lds_read_base_per_lane
        v_base = _v_buf_base(self.traits, buf_id)
        ks_lo, ks_hi = (0, 4) if substeps is None else substeps
        if packs is None:
            packs = [[None] * self.traits.ACC_TILES for _ in range(4)]
        pair_off = self.traits.V_LDS_TO_REG_TRANSPOSE_PAIR_STRIDE * self.traits.BF16_BYTES
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            per = self.traits.ACC_TILES // 2
            ptrs = [
                buffer_ops.get_element_ptr(
                    self.lds_kv_base_ptr,
                    byte_offset=as_mlir_value(fx.Int32((v_base + b) * self.traits.BF16_BYTES)),
                    elem_type=T.i8,
                )
                for b in self.v16_read_base
            ]
            for step in range_constexpr(ks_lo, ks_hi):
                for j in range_constexpr(per):
                    dt = (step % 2) * per + j
                    dc = dt // 2
                    dc_off = (dc // 2) * self.traits.V_LDS_TO_REG_DCHUNK_PAIR_STRIDE + (
                        dc % 2
                    ) * self.traits.V_LDS_TO_REG_DCHUNK_IN_PAIR_STRIDE
                    imm = (
                        (step // 2) * 2 * self.traits.V_LDS_TO_REG_K_SUBSTEP_STRIDE + dc_off
                    ) * self.traits.BF16_BYTES
                    a = _ds_read_tr16_b64(self.traits, self.v_lds_read_vec4_type, ptrs[dt % 2], imm, buf_id)
                    b = _ds_read_tr16_b64(
                        self.traits, self.v_lds_read_vec4_type, ptrs[dt % 2], imm + pair_off, buf_id
                    )
                    packs[step][j] = Vec(a).shuffle(Vec(b), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()
            return packs
        lane_ptr = buffer_ops.get_element_ptr(
            self.lds_kv_base_ptr,
            byte_offset=as_mlir_value(fx.Int32((v_base + urv_base) * self.traits.BF16_BYTES)),
            elem_type=T.i8,
        )
        # k-substep major: the two reads of every P*V step land back to back, so the
        # backend's own lgkmcnt for step k does not also wait on the later substeps.
        for k_substep in range_constexpr(ks_lo, ks_hi):
            for dc in range_constexpr(self.traits.D_CHUNKS):
                dc_off = (dc // 2) * self.traits.V_LDS_TO_REG_DCHUNK_PAIR_STRIDE + (
                    dc % 2
                ) * self.traits.V_LDS_TO_REG_DCHUNK_IN_PAIR_STRIDE
                imm_lo = (
                    k_substep * self.traits.V_LDS_TO_REG_K_SUBSTEP_STRIDE + dc_off
                ) * self.traits.BF16_BYTES
                a = _ds_read_tr16_b64(self.traits, self.v_lds_read_vec4_type, lane_ptr, imm_lo, buf_id)
                b = _ds_read_tr16_b64(
                    self.traits, self.v_lds_read_vec4_type, lane_ptr, imm_lo + pair_off, buf_id
                )
                packs[k_substep][dc] = Vec(a).shuffle(Vec(b), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()
        return packs

    def _final_o_base(self, q_row):
        head = self.q_head_lane if const_expr(self.traits.GQA_PACK) else self.q_head_idx
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            return q_row * self.stride_o_n_v + head * self.traits.HEAD_DIM + self.lane_kgrp * 4
        return q_row * self.stride_o_n_v + head * self.traits.HEAD_DIM + self.lane_div_32 * 8

    def _final_o_global(self, o_base, dc, g):
        return o_base + (dc * self.traits.D_CHUNK + 2 * g * 8)

    def _store_o_128(self, o_base, pack_fn):
        for dc in range_constexpr(self.traits.D_CHUNKS):
            for g in range_constexpr(2):
                _buffer_store_128(
                    pack_fn(dc, g),
                    self._final_o_global(o_base, dc, g),
                    _o_store_reg_128=self.o_store_reg_128,
                    _store_atom_128=self.store_atom_128,
                    o_div=self.o_div,
                )

    def _store_o_64(self, o_base, tiles):
        """16 rows: accumulator tile dt holds D dt*16 + 4*kgrp .. + 3 of this lane's row."""
        for dt in range_constexpr(len(tiles)):
            fx.memref_store_vec(tiles[dt], self.o_store_reg_64)
            fx.copy(
                self.store_atom_64,
                self.o_store_reg_64,
                fx.slice(self.o_div, (None, fx.Int32(o_base + dt * 16))),
            )

    def _pack_o_64(self, v4):
        lo = rocdl.cvt_pk_bf16_f32(Vec(v4)[0], Vec(v4)[1])
        hi = rocdl.cvt_pk_bf16_f32(Vec(v4)[2], Vec(v4)[3])
        return Vec.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32)

    def zero_o_block_if_needed(self, causal_end_raw_i32=None):
        if causal_end_raw_i32 is None:
            causal_end_raw_i32 = self.causal_end_raw_i32
        q_start = self.q_start
        wave_q_offset = self.wave_q_offset
        lane_row = self.lane_row
        seq_len_v = self.seq_len_v

        @flyc.jit
        def _zero_o_block_if_needed():
            if causal_end_raw_i32 <= fx.Int32(0):
                q_row_z = q_start + wave_q_offset + lane_row
                c_zero_i = fx.Int32(0)
                zero_pack = Vec.from_elements([c_zero_i, c_zero_i, c_zero_i, c_zero_i], fx.Int32)
                if q_row_z < seq_len_v:
                    if const_expr(self.traits.ROWS_PER_WAVE == 16):
                        zero2 = Vec.from_elements([c_zero_i, c_zero_i], fx.Int32)
                        self._store_o_64(self._final_o_base(q_row_z), [zero2] * self.traits.ACC_TILES)
                    else:
                        self._store_o_128(self._final_o_base(q_row_z), lambda dc, g: zero_pack)

        _zero_o_block_if_needed()

    def store_final_o(self, v_o, q_row):
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            self._store_o_64(self._final_o_base(q_row), [self._pack_o_64(t) for t in v_o])
            return
        self._store_o_128(
            self._final_o_base(q_row),
            lambda dc, g: _packed_o_128_vec(self.traits, v_o, dc, g, self.lane_div_32, self.elem_dtype),
        )

    def store_final_o_piece(self, v_piece, q_row, piece):
        """store_final_o for accumulator floats [8 piece, 8 piece + 8) (``piece`` an index Value):
        one 128-bit store, packed as store group 0 of a chunk holding the piece."""
        if const_expr(self.traits.ROWS_PER_WAVE == 16):
            # Accumulator tiles 2 piece and 2 piece + 1.
            o_base = self._final_o_base(q_row) + fx.Index(piece) * fx.Index(32)
            halves = [
                Vec(v_piece).shuffle(Vec(v_piece), [4 * h + i for i in range(4)]).ir_value() for h in (0, 1)
            ]
            self._store_o_64(o_base, [self._pack_o_64(t) for t in halves])
            return
        dc = fx.Index(piece) // fx.Index(2)
        g = fx.Index(piece) % fx.Index(2)
        chunk = Vec(v_piece).shuffle(Vec(v_piece), list(range(8)) * 2).ir_value()
        _buffer_store_128(
            _packed_o_128_vec(self.traits, [chunk], 0, 0, self.lane_div_32, self.elem_dtype),
            self._final_o_base(q_row) + dc * self.traits.D_CHUNK + g * fx.Index(16),
            _o_store_reg_128=self.o_store_reg_128,
            _store_atom_128=self.store_atom_128,
            o_div=self.o_div,
        )

    def store_final_o_chunk(self, v_chunk, q_row, dc):
        """store_final_o for accumulator chunk ``dc`` (an index Value) only."""
        o_base = self._final_o_base(q_row)
        for g in range_constexpr(2):
            _buffer_store_128(
                _packed_o_128_vec(self.traits, [v_chunk], 0, g, self.lane_div_32, self.elem_dtype),
                self._final_o_global(o_base, dc, g),
                _o_store_reg_128=self.o_store_reg_128,
                _store_atom_128=self.store_atom_128,
                o_div=self.o_div,
            )

    def store_lse(self, m_row, l_row, q_row):
        """LSE: m_row/l_row live in the log2 domain, hence LSE_natural =
        ln2 * (m_row + log2(l_row)); written as f32 per (row, head) into the DebugCounts slot."""
        traits = self.traits
        lse_rsrc = self.lse_rsrc
        q_tok_base = self.q_tok_base
        q_head_idx = self.q_head_lane if const_expr(traits.GQA_PACK) else self.q_head_idx
        seqlen_q_v = self.seqlen_q_v
        lane = self.lane
        fm_fast = self.fm_fast
        _ln2 = host_math.log(2.0)

        @flyc.jit
        def _store_lse():
            if q_row < seqlen_q_v:
                if lane < fx.Index(traits.ROWS_PER_WAVE):
                    log2_l = fx.Float32(fmath.log2(as_mlir_value(fx.Float32(l_row)), fastmath=fm_fast))
                    lse = _fmul(_fadd(m_row, log2_l, fm_fast), fx.Float32(_ln2), fm_fast)
                    if const_expr(traits.HAS_VIS and not traits.HAS_SINK):
                        # A row that sees no key: +inf, so a backward recomputing exp(s - lse) gets 0.
                        lse = ArithValue(fx.Float32(l_row) > fx.Float32(0.0)).select(
                            lse, fx.Float32(float("inf"))
                        )
                    elem_idx = (q_tok_base + q_row) * fx.Index(traits.NUM_HEADS_Q) + q_head_idx
                    _lse_f32_ir = as_mlir_value(fx.Float32(lse))
                    buffer_ops.buffer_store(_lse_f32_ir, lse_rsrc, as_mlir_value(fx.Int32(elem_idx)))

        _store_lse()


def _scale_sched_pairs(pairs, head_dim):
    """At head_dim 64, use 1/4 of the sched_group_barrier anchors (softmax work is D-independent)."""
    if head_dim != 64:
        return pairs
    return max(1, (pairs + 3) // 4)


def _sched_barrier_pairs(traits, pairs, valu_cnt, group, mask=None):
    # per (MFMA,second) pair: second op is VALU by default, EXP when ``mask`` is passed.
    mask = traits.SCHED_VALU_MASK if mask is None else mask
    pairs = _scale_sched_pairs(pairs, traits.HEAD_DIM)
    for _ in range_constexpr(pairs):
        rocdl.sched_group_barrier(traits.SCHED_MFMA_MASK, 1, group)
        rocdl.sched_group_barrier(mask, valu_cnt, group)
