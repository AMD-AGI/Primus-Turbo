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

"""FlyDSL kernels of Muse Spark's soft-capped cross entropy on gfx1250: ``loss = CE(z, y)`` with
``z = cap * tanh(x * m / cap)`` as the bf16 soft-cap rounds it, where z and t3 = round(tanh(..)) come from
tables indexed by the logit's bit pattern (built by the caller), and its gradient, written over the logits.

Both kernels are persistent: a workgroup copies its table into LDS once and looks every logit up there.

* statistics (:func:`muse_softcap_ce_stats`): the 65536-entry z table (128 KiB, two workgroups per CU); per
  row the online max / sum-of-exp over 32768-column blocks in the register layout and reduction order of the
  Triton kernel it replaces (8 contiguous logits per lane, 32 lanes, 16 waves, 8 repeats per block; in a lane
  the even and the odd repeats' elements each summed as a balanced tree, then across the lanes of each
  16-lane half, the two halves, and the 16 waves' partials as an xor tree), so the statistics and the loss
  are bit-identical to it.
* gradient (:func:`muse_softcap_ce_grad`): the table of t3 for the logits >= +0 (32768 entries, 64 KiB, four
  workgroups per CU), with x's sign folded in (the caller checks that t3 is odd); z = round(t3 * cap). One
  row per workgroup iteration, the next 4096-column block of logits loaded ahead.

``exp(z - mx)`` is ``v_exp_f32((z - mx) * log2 e)``: the instruction ``llvm.exp2`` lowers to without its
underflow rescale, which only acts below 2^-126, out of reach for ``|z - mx| <= 2 cap`` with ``cap <=``
:data:`MAX_CAP`. The gradient divides by the row's sum d with the reciprocal / FMA steps of the IEEE division,
the per-row part hoisted and its scale / fixup steps left out (they leave a quotient in [2^-92, 1] of a sum in
[1, 2^24] unchanged), and divides by cap as a product with 1/cap where that gives the same bf16 for every bf16
numerator (:func:`rcap_exact`).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.arith import _to_raw as _raw

from primus_turbo.flydsl.deep_ep.launch_cache import run_launcher
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
)

__all__ = [
    "MAX_CAP",
    "STATS_BLOCK",
    "muse_softcap_ce_grad",
    "muse_softcap_ce_stats",
    "rcap",
    "rcap_exact",
]

MAX_CAP = 32.0
LANES, WAVES, VEC = 32, 16, 8
THREADS = LANES * WAVES
# one pass of the layout: VEC contiguous logits per lane
TILE = THREADS * VEC
# the Triton statistics kernel's block: STATS_BLOCK / TILE passes of the layout
STATS_BLOCK = 32768
GRAD_BLOCK = TILE
STATS_PER_CU, GRAD_PER_CU = 2, 4
_TABLE, _HALF = 65536, 32768
_LOG2E = 1.4426950408889634


def _f32():
    return ir.F32Type.get()


def _i32():
    return ir.IntegerType.get_signless(32)


def _i64():
    return ir.IntegerType.get_signless(64)


def _cf(v, ty=None):
    return _arith.constant(ty or _f32(), float(v))


def _ci(v, ty=None):
    return _arith.constant(ty or _i32(), int(v))


def _splat(x, n):
    return _vector.broadcast(ir.VectorType.get([n], x.type), x)


def _vexp(x):
    return _rocdl.exp2(_f32(), x)


def _fma(a, b, c):
    return _llvm.intr_fma(a, b, c)


def _round_bf16(v):
    """fp32 -> bf16 (round to nearest even) -> fp32. Widened by its bits, as Triton does: LLVM would turn an
    ``fpext`` of it feeding one more operation and rounding into a bf16 instruction."""
    if isinstance(v.type, ir.VectorType):
        n = ir.VectorType(v.type).shape
        bf, i16, i32 = (
            ir.VectorType.get(n, t) for t in (ir.BF16Type.get(), ir.IntegerType.get_signless(16), _i32())
        )
        sh = _splat(_ci(16), n[0])
    else:
        bf, i16, i32, sh = ir.BF16Type.get(), ir.IntegerType.get_signless(16), _i32(), _ci(16)
    bits = _arith.extui(i32, _arith.bitcast(i16, _arith.truncf(bf, v)))
    return _arith.bitcast(v.type, _arith.shli(bits, sh))


def _elem(v, i):
    return _vector.extract(v, [], [i])


def _lds_ptr(addr):
    return _llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), addr)


def _lds_u16_as_f32_hi(lds_base, byte_off):
    """The bf16 at LDS byte ``lds_base + byte_off`` as the upper half of an i32 (its fp32 bits)."""
    v = _llvm.load(ir.IntegerType.get_signless(16), _lds_ptr(_arith.addi(lds_base, byte_off)), alignment=2)
    return _arith.shli(_arith.extui(_i32(), v), _ci(16))


def _lds_base(arena):
    addr = _raw(fx.ptrtoint(arena.base_ptr))
    return addr if ir.IntegerType(addr.type).width == 32 else _arith.trunci(_i32(), addr)


def _fill_lds(lds_base, t_rsrc, tid, nbytes):
    """Copies ``nbytes`` of the table into LDS, 16 bytes per thread and step, then a barrier."""
    for c in range_constexpr(nbytes // (THREADS * 16)):
        idx = _arith.addi(_ci(c * THREADS), tid)
        v = buffer_load(t_rsrc, _arith.muli(idx, _ci(4)), vec_width=4, dtype=_i32())
        _llvm.store(v, _lds_ptr(_arith.addi(lds_base, _arith.muli(idx, _ci(16)))), alignment=16)
    fx.barrier()


def _xor_tree(v, op, offsets):
    for o in offsets:
        v = op(v, _raw(fx.Float32(v).shuffle_xor(o, LANES)))
    return v


def _pairwise(vals, op):
    while len(vals) > 1:
        vals = [op(vals[2 * k], vals[2 * k + 1]) for k in range(len(vals) // 2)]
    return vals[0]


def _block_reduce(red, slot, lane, wave, v, op):
    """The workgroup's reduction of every lane's ``v``: each 16-lane half of a wave as an xor tree (8, 4, 2, 1),
    the two halves, then the waves' partials as an xor tree (8, 4, 2, 1): Triton's order for 16 waves of 32
    lanes (fp32 addition commutes, so every lane ends with the same bits). ``slot`` (0 / 1) picks the exchange
    buffer; each is read before the other one's next barrier, so neither needs a second barrier."""
    v = _xor_tree(v, op, (8, 4, 2, 1, 16))
    _llvm.store(
        v, _lds_ptr(_arith.addi(red, _arith.muli(_arith.addi(_ci(slot * WAVES), wave), _ci(4)))), alignment=4
    )
    fx.barrier()
    src = _arith.muli(_arith.addi(_ci(slot * WAVES), _arith.andi(lane, _ci(WAVES - 1))), _ci(4))
    w = _llvm.load(_f32(), _lds_ptr(_arith.addi(red, src)), alignment=4)
    return _xor_tree(w, op, (8, 4, 2, 1))


def _load_label(y_rsrc, row_i):
    """The int64 label of row ``row_i``."""
    lo = buffer_load(y_rsrc, _arith.muli(row_i, _ci(2)), vec_width=1, dtype=_i32())
    hi = buffer_load(y_rsrc, _arith.addi(_arith.muli(row_i, _ci(2)), _ci(1)), vec_width=1, dtype=_i32())
    return _arith.ori(_arith.extui(_i64(), lo), _arith.shli(_arith.extsi(_i64(), hi), _ci(32, _i64())))


def _label_valid(y, n_cols):
    return _arith.andi(
        _arith.cmpi(_arith.CmpIPredicate.sge, y, _ci(0, _i64())),
        _arith.cmpi(_arith.CmpIPredicate.slt, y, _ci(n_cols, _i64())),
    )


def _fadd(a, b):
    return _arith.addf(a, b)


def _fmax(a, b):
    return _llvm.intr_maxnum(a, b)


def _make_stats(n_cols, ignore):
    reps = STATS_BLOCK // TILE
    n_full, tail = divmod(n_cols, STATS_BLOCK)

    @flyc.kernel(name="muse_softcap_ce_stats", known_block_size=[THREADS, 1, 1])
    def kern(X: fx.Tensor, ZT: fx.Tensor, Y: fx.Tensor, STATS: fx.Tensor, LOSS: fx.Tensor, n_rows: fx.Int32):
        arena = fx.SharedAllocator(static=False)
        arena.allocate(_TABLE * 2 + 2 * WAVES * 4)
        lds = _lds_base(arena)
        red = _arith.addi(lds, _ci(_TABLE * 2))
        tid = _raw(fx.Int32(fx.thread_idx.x))
        lane = _arith.andi(tid, _ci(LANES - 1))
        wave = _arith.shrui(tid, _ci(5))
        _fill_lds(lds, create_buffer_resource(ZT, max_size=True), tid, _TABLE * 2)
        y_rsrc = create_buffer_resource(Y, max_size=True)
        rows_i = _raw(n_rows)
        # sized: a masked-off store lands out of range
        s_rsrc = create_buffer_resource(STATS, max_size=False, num_records_bytes=_arith.muli(rows_i, _ci(8)))
        l_rsrc = create_buffer_resource(LOSS, max_size=False, num_records_bytes=_arith.muli(rows_i, _ci(4)))
        neg_inf = _cf(float("-inf"))
        log2e = _cf(_LOG2E)
        f32x2 = ir.VectorType.get([2], _f32())
        row_bytes = n_cols * 2

        def block(x_rsrc, col0, mx, d, masked):
            """One STATS_BLOCK block at column ``col0`` (i32) into the running (mx, d)."""
            zs = []
            for r in range_constexpr(reps):
                col = _arith.addi(col0, _arith.addi(_ci(r * TILE), _arith.muli(tid, _ci(VEC))))
                valid = _arith.cmpi(_arith.CmpIPredicate.slt, col, _ci(n_cols)) if masked else None
                w = buffer_load(x_rsrc, _arith.shrui(col, _ci(1)), vec_width=4, dtype=_i32(), mask=valid)
                for k in range_constexpr(4):
                    wk = _elem(w, k)
                    for off in (
                        _arith.andi(_arith.shli(wk, _ci(1)), _ci(0x1FFFE)),
                        _arith.andi(_arith.shrui(wk, _ci(15)), _ci(0x1FFFE)),
                    ):
                        z = _arith.bitcast(_f32(), _lds_u16_as_f32_hi(lds, off))
                        zs.append(_arith.select(valid, z, neg_inf) if masked else z)
            m_new = _fmax(mx, _block_reduce(red, 0, lane, wave, _pairwise(list(zs), _fmax), _fmax))
            scale = _vexp(_arith.mulf(_arith.subf(mx, m_new), log2e))
            es = [_vexp(_arith.mulf(_arith.subf(z, m_new), log2e)) for z in zs]
            pairs = [_vector.from_elements(f32x2, [es[2 * k], es[2 * k + 1]]) for k in range(len(es) // 2)]
            eo = _pairwise(pairs, _fadd)
            s = _arith.addf(_elem(eo, 0), _elem(eo, 1))
            s = _block_reduce(red, 1, lane, wave, s, _fadd)
            return m_new, _fma(d, scale, s)

        def row_rsrc(row_i):
            return create_buffer_resource(
                X,
                max_size=False,
                num_records_bytes=row_bytes,
                base_byte_offset=_arith.muli(_arith.extsi(_i64(), row_i), _ci(row_bytes, _i64())),
            )

        def finish(x_rsrc, row_i, mx, d):
            """Stores the row's (mx, d) and its loss."""
            y = _load_label(y_rsrc, row_i)
            valid = _label_valid(y, n_cols)
            yc = _arith.select(valid, _arith.trunci(_i32(), y), _ci(0))
            xy = buffer_load(x_rsrc, yc, vec_width=1, dtype=ir.IntegerType.get_signless(16), mask=valid)
            off = _arith.shli(_arith.extui(_i32(), xy), _ci(1))
            zy = _arith.select(valid, _arith.bitcast(_f32(), _lds_u16_as_f32_hi(lds, off)), neg_inf)
            loss = _arith.negf(_arith.subf(_arith.subf(zy, mx), _llvm.intr_log(d)))
            loss = _arith.select(_arith.cmpi(_arith.CmpIPredicate.eq, y, _ci(ignore, _i64())), _cf(0.0), loss)
            lead = _arith.cmpi(_arith.CmpIPredicate.eq, tid, _ci(0))
            buffer_store(mx, s_rsrc, _arith.muli(row_i, _ci(2)), mask=lead)
            buffer_store(d, s_rsrc, _arith.addi(_arith.muli(row_i, _ci(2)), _ci(1)), mask=lead)
            buffer_store(loss, l_rsrc, row_i, mask=lead)

        for row in range(fx.Int32(fx.block_idx.x), n_rows, fx.Int32(fx.grid_dim.x)):
            s_row = _raw(fx.Int32(row))
            s_x = row_rsrc(s_row)
            s_mx, s_d = neg_inf, _cf(0.0)
            if const_expr(n_full > 0):
                for i, st in range(0, n_full, 1, init=[fx.Float32(s_mx), fx.Float32(s_d)]):
                    s_next = block(
                        s_x,
                        _arith.muli(_arith.index_cast(_i32(), i), _ci(STATS_BLOCK)),
                        _raw(st[0]),
                        _raw(st[1]),
                        False,
                    )
                    s_out = yield [fx.Float32(s_next[0]), fx.Float32(s_next[1])]
                s_mx, s_d = _raw(s_out[0]), _raw(s_out[1])
            if const_expr(tail > 0):
                s_mx, s_d = block(s_x, _ci(n_full * STATS_BLOCK), s_mx, s_d, True)
            finish(s_x, s_row, s_mx, s_d)

    return kern


@flyc.jit
def _launch_stats(
    X,
    ZT,
    Y,
    STATS,
    LOSS,
    n_rows: fx.Int32,
    programs: fx.Int32,
    n_cols: fx.Constexpr[int],
    ignore: fx.Constexpr[int],
    stream: fx.Stream,
):
    _make_stats(n_cols, ignore)(X, ZT, Y, STATS, LOSS, n_rows).launch(
        grid=(programs, 1, 1), block=(THREADS, 1, 1), stream=stream
    )


def _make_grad(n_cols, ignore, round_once, zero_ignored, round_dt):
    n_blocks = -(-n_cols // GRAD_BLOCK)

    @flyc.kernel(name="muse_softcap_ce_grad", known_block_size=[THREADS, 1, 1])
    def kern(
        X: fx.Tensor,
        T3: fx.Tensor,
        Y: fx.Tensor,
        STATS: fx.Tensor,
        UP: fx.Tensor,
        n_rows: fx.Int32,
        m: fx.Float32,
        cap: fx.Float32,
        rcap: fx.Float32,
    ):
        arena = fx.SharedAllocator(static=False)
        arena.allocate(_HALF * 2)
        lds = _lds_base(arena)
        tid = _raw(fx.Int32(fx.thread_idx.x))
        _fill_lds(lds, create_buffer_resource(T3, max_size=True), tid, _HALF * 2)
        y_rsrc = create_buffer_resource(Y, max_size=True)
        s_rsrc = create_buffer_resource(STATS, max_size=True)
        u_rsrc = create_buffer_resource(UP, max_size=True)
        f32v = ir.VectorType.get([VEC], _f32())
        bf16v = ir.VectorType.get([VEC], ir.BF16Type.get())
        i32v = ir.VectorType.get([VEC], _i32())
        one = _splat(_cf(1.0), VEC)
        zero = _splat(_cf(0.0), VEC)
        log2e = _splat(_cf(_LOG2E), VEC)
        cap_v, rcap_v, m_v = (_splat(_raw(v), VEC) for v in (cap, rcap, m))
        lane_cols = _vector.from_elements(i32v, [_ci(k) for k in range(VEC)])
        tcol = _arith.muli(tid, _ci(VEC))
        row_bytes = n_cols * 2

        def load(x_rsrc, i):
            col = _arith.addi(_arith.muli(i, _ci(GRAD_BLOCK)), tcol)
            valid = _arith.cmpi(_arith.CmpIPredicate.slt, col, _ci(n_cols))
            return buffer_load(x_rsrc, _arith.shrui(col, _ci(1)), vec_width=4, dtype=_i32(), mask=valid)

        def block(x_rsrc, i, w, mx_v, ndv, rd, yv, ign, up_v):
            col = _arith.addi(_arith.muli(i, _ci(GRAD_BLOCK)), tcol)
            valid = _arith.cmpi(_arith.CmpIPredicate.slt, col, _ci(n_cols))
            t3s = []
            for k in range_constexpr(4):
                wk = _elem(w, k)
                for half in range_constexpr(2):
                    if const_expr(half == 0):
                        off = _arith.andi(_arith.shli(wk, _ci(1)), _ci(0xFFFE))
                        sgn = _arith.andi(_arith.shli(wk, _ci(16)), _ci(-0x80000000))
                    else:
                        off = _arith.andi(_arith.shrui(wk, _ci(15)), _ci(0xFFFE))
                        sgn = _arith.andi(wk, _ci(-0x80000000))
                    t3s.append(_arith.xori(_lds_u16_as_f32_hi(lds, off), sgn))
            t3 = _arith.bitcast(f32v, _vector.from_elements(i32v, t3s))
            z = _round_bf16(_arith.mulf(t3, cap_v))
            arg = _arith.mulf(_arith.subf(z, mx_v), log2e)
            e = _vector.from_elements(f32v, [_vexp(_elem(arg, k)) for k in range(VEC)])
            q = _arith.mulf(e, rd)
            q = _fma(_fma(ndv, q, e), rd, q)
            p = _fma(_fma(ndv, q, e), rd, q)
            if const_expr(round_once):
                tg = _arith.subf(p, one)
            else:
                p = _round_bf16(p)
                tg = _round_bf16(_arith.subf(p, one))
            cols = _arith.addi(_splat(col, VEC), lane_cols)
            hit = _arith.cmpi(_arith.CmpIPredicate.eq, cols, _splat(yv, VEC))
            unscaled = _arith.select(hit, tg, p)
            unscaled = _arith.select(ign, zero, unscaled)
            g = _round_bf16(_arith.mulf(unscaled, up_v))
            g1 = _round_bf16(_arith.mulf(g, cap_v))
            dt = _arith.subf(one, _arith.mulf(t3, t3))
            if const_expr(round_dt):
                dt = _round_bf16(dt)
            g2 = _round_bf16(_arith.mulf(g1, dt))
            g3 = _round_bf16(_arith.mulf(g2, rcap_v))
            out = _arith.truncf(bf16v, _arith.mulf(g3, m_v))
            buffer_store(out, x_rsrc, col, mask=valid)

        def row_rsrc(row_i):
            return create_buffer_resource(
                X,
                max_size=False,
                num_records_bytes=row_bytes,
                base_byte_offset=_arith.muli(_arith.extsi(_i64(), row_i), _ci(row_bytes, _i64())),
            )

        def row_args(row_i):
            """The row's per-block operands: (max, -d, the refined 1/d, its label or -1, ignored, upstream)."""
            y = _load_label(y_rsrc, row_i)
            # a label outside [0, n_cols) matches no column
            yv = _arith.select(_label_valid(y, n_cols), _arith.trunci(_i32(), y), _ci(-1))
            ign = _arith.cmpi(_arith.CmpIPredicate.eq, y, _ci(ignore, _i64()))
            mx = buffer_load(s_rsrc, _arith.muli(row_i, _ci(2)), vec_width=1, dtype=_f32())
            d = buffer_load(
                s_rsrc, _arith.addi(_arith.muli(row_i, _ci(2)), _ci(1)), vec_width=1, dtype=_f32()
            )
            up = buffer_load(u_rsrc, row_i, vec_width=1, dtype=_f32())
            if const_expr(zero_ignored):
                # an ignored row's cross-entropy gradient is +0, not 0 * upstream
                up = _arith.select(ign, _cf(0.0), up)
            dv = _arith.addf(_splat(d, VEC), zero)
            ndv = _arith.negf(dv)
            r0 = _vector.from_elements(f32v, [_rocdl.rcp(_f32(), _elem(dv, k)) for k in range(VEC)])
            rd = _fma(_fma(ndv, r0, one), r0, r0)
            return (_splat(mx, VEC), ndv, rd, yv, ign, _splat(up, VEC))

        for row in range(fx.Int32(fx.block_idx.x), n_rows, fx.Int32(fx.grid_dim.x)):
            g_row = _raw(fx.Int32(row))
            g_x = row_rsrc(g_row)
            g_args = row_args(g_row)
            g_w = load(g_x, _ci(0))
            if const_expr(n_blocks > 1):
                for i, st in range(0, n_blocks - 1, 1, init=[g_w]):
                    g_i = _arith.index_cast(_i32(), i)
                    g_next = load(g_x, _arith.addi(g_i, _ci(1)))
                    block(g_x, g_i, _raw(st[0]), *g_args)
                    g_out = yield [g_next]
                g_w = _raw(g_out)
            block(g_x, _ci(n_blocks - 1), g_w, *g_args)

    return kern


@flyc.jit
def _launch_grad(
    X,
    T3,
    Y,
    STATS,
    UP,
    n_rows: fx.Int32,
    m: fx.Float32,
    cap: fx.Float32,
    rcap: fx.Float32,
    programs: fx.Int32,
    n_cols: fx.Constexpr[int],
    ignore: fx.Constexpr[int],
    round_once: fx.Constexpr[bool],
    zero_ignored: fx.Constexpr[bool],
    round_dt: fx.Constexpr[bool],
    stream: fx.Stream,
):
    _make_grad(n_cols, ignore, round_once, zero_ignored, round_dt)(
        X, T3, Y, STATS, UP, n_rows, m, cap, rcap
    ).launch(grid=(programs, 1, 1), block=(THREADS, 1, 1), stream=stream)


def rcap(cap: float) -> float:
    """1/cap as the fp32 the gradient multiplies by."""
    return float(np.float32(1.0) / np.float32(cap))


@functools.lru_cache(maxsize=None)
def rcap_exact(cap: float) -> bool:
    """Whether ``round_bf16(g2 * (1/cap)) == round_bf16(g2 / cap)`` (fp32 IEEE division) for every bf16 g2."""
    g2 = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float().numpy()
    with np.errstate(invalid="ignore"):
        div = torch.from_numpy(g2 / np.float32(cap)).bfloat16()
        mul = torch.from_numpy(g2 * np.float32(rcap(cap))).bfloat16()
    return bool(torch.equal(div.view(torch.int16), mul.view(torch.int16)))


@functools.lru_cache(maxsize=None)
def _cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _programs(device, per_cu, rows):
    return max(
        1, min(rows, per_cu * _cus(device.index if device.index is not None else torch.cuda.current_device()))
    )


def muse_softcap_ce_stats(x, z_table, target, stats, loss, ignore_index):
    """Writes the rows' (max, sum of exp) of z into ``stats`` ([rows, 2] fp32) and the loss into ``loss``
    ([rows] fp32; 0 where the label is ``ignore_index``). ``z_table``: 65536 bf16, z by x's bit pattern;
    ``target``: int64 [rows]. The caller checks that the kernels take x (``muse_softcap_ce_supported``)."""
    rows = target.numel()
    if rows:
        run_launcher(
            _launch_stats,
            x,
            z_table,
            target,
            stats,
            loss,
            rows,
            _programs(x.device, STATS_PER_CU, rows),
            x.shape[-1],
            int(ignore_index),
            torch.cuda.current_stream(x.device),
        )


def muse_softcap_ce_grad(
    x, t3_half, target, stats, upstream, m, cap, ignore_index, round_once, zero_ignored, round_dt
):
    """Writes the gradient of ``sum(loss * upstream)`` over ``x`` (the soft-cap backward chained after the cross
    entropy's, with its roundings). ``t3_half``: 32768 bf16, t3 of the logits >= +0 by bit pattern (t3 odd);
    ``stats`` from :func:`muse_softcap_ce_stats`; ``upstream``: fp32 [rows]. ``round_once``: round the target
    column's ``p - 1`` once (else p and p - 1 each); ``zero_ignored``: an ignored row's gradient is +0 rather
    than 0 * upstream; ``round_dt``: round ``1 - t3^2`` before its product."""
    rows = target.numel()
    if rows:
        run_launcher(
            _launch_grad,
            x,
            t3_half,
            target,
            stats,
            upstream,
            rows,
            float(m),
            float(cap),
            rcap(cap),
            _programs(x.device, GRAD_PER_CU, rows),
            x.shape[-1],
            int(ignore_index),
            bool(round_once),
            bool(zero_ignored),
            bool(round_dt),
            torch.cuda.current_stream(x.device),
        )
