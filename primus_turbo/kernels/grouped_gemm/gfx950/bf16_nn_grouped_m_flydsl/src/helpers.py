###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""The parts of a tile: which tile a workgroup computes, the loads from memory to LDS and from LDS to registers,
the MFMA and the store of the output."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _std_arith
from flydsl._mlir.dialects import fly as fly_dialect
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.ast_rewriter import ReplaceIfWithDispatch
from flydsl.expr import arith, range_constexpr
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.typing import AddressSpace, PointerType, T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import ArithValue

from primus_turbo.common.flydsl.buffer_ops import buffer_ops as _buffer_ops
from primus_turbo.common.flydsl.prims.prims import (
    _as_index,
    _i64,
    _lds_ptr_from_i32,
    _readfirstlane_i32,
    floordiv_pow2,
)


# -- which tile, control flow ------------------------------------------------------------------------
def load_i32(base, offset):
    """Element ``offset`` of the int32 table at address ``base``."""
    ptr = _buffer_ops.create_llvm_ptr(base + _i64(offset) * _std_arith.constant(T.i64, 4))
    return ArithValue(_llvm.load(ir.IntegerType.get_signless(32), ptr))


def xcd_band_remap(pid, total, num_xcd, band):
    """Tile of workgroup ``pid``: consecutive workgroups go to different XCDs, so give an XCD every
    ``num_xcd``-th run of ``band`` tiles: neighbours in a run share operands in its L2, and every XCD gets
    a sample of all groups, whose tiles do not cost the same. A bijection over [0, total)."""
    span = num_xcd * band
    local = floordiv_pow2(pid, num_xcd)
    xcd = pid - local * num_xcd
    rnd = local // band
    mapped = (rnd * num_xcd + xcd) * band + (local - rnd * band)
    return arith.select(pid < (total // span) * span, mapped, pid)


def tile_block_mn(tile, blocks_m, blocks_n, group_m):
    """(row block, column block) of ``tile``: bands of ``group_m`` row blocks, column by column within a band, so
    that neighbouring tiles share a B block. The band shrinks until it divides ``blocks_m``."""
    while group_m > 1 and blocks_m % group_m:
        group_m //= 2
    if group_m <= 1:
        return tile // blocks_n, tile % blocks_n
    in_band = tile % (group_m * blocks_n)
    block_m = group_m * (tile // (group_m * blocks_n)) + in_band % group_m
    return block_m, in_band // group_m


def emit_if_then(cond, then_fn):
    """A dynamic ``if`` for functions the AST rewrite of ``@flyc.kernel`` does not reach."""
    ReplaceIfWithDispatch.scf_if_dispatch(cond, then_fn)


def wait_loads(count):
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt vmcnt({count})",
        constraints="",
        has_side_effects=True,
    )


def wait_barrier(count):
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt vmcnt({count})\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


# -- memory to LDS -----------------------------------------------------------------------------------
def tile_view(base, byte_offset, elems):
    """``elems`` 2-byte elements from ``byte_offset`` on: the offset is 64-bit and in the base, which leaves
    32-bit offsets for the loads. Read into an SGPR: a base in VGPRs makes every load a waterfall loop."""
    ptr_ty = PointerType.get(elem_ty=fx.BFloat16.ir_type, address_space=AddressSpace.Global, alignment=16)
    ptr = fx.inttoptr(ptr_ty, _readfirstlane_i32(base + byte_offset))
    return fx.make_view(ptr, fx.make_layout(elems, 1))


def bank_swizzle(row, col):
    """Spread the 16-byte columns of a 128-byte LDS row over the banks. Loader and reader must agree."""
    return col ^ (((row % 16) // 2) & 7) * 16


def row_offsets(lane_id, wave_id, K, n_rounds):
    """Element offsets, one per round, of the 16 bytes a lane copies from ``a`` [rows, K]: 8 rows of 128 bytes per
    wave and round."""
    offsets = []
    n_waves = fx.block_dim.x // 64
    for r in range_constexpr(n_rounds):
        row = lane_id // 8 + wave_id * 8 + r * (n_waves * 8)
        col = (lane_id % 8) * 16
        swizzled = bank_swizzle(row, col)
        offsets.append(row * K + swizzled // 2)
    return offsets


def column_offsets(lane_id, wave_id, n, n_rounds):
    """The same for ``b`` [K, n], whose contraction runs over the rows: 8 rows of K and 64 columns per wave and
    round, with 8 lanes on each row, which fill a cache line. ``LdsColumnsToRegs`` reads this order."""
    offsets = []
    n_waves = fx.block_dim.x // 64
    row = (lane_id // 2) % 8
    col = (lane_id // 16) * 16 + (lane_id % 2) * 8
    for r in range_constexpr(n_rounds):
        chunk = wave_id + r * n_waves
        n64 = chunk // 8
        k8 = chunk % 8
        offsets.append((k8 * 8 + row) * n + n64 * 64 + col)
    return offsets


class GlobalToLds:
    """Copies one K step of one operand half from memory to LDS, 16 bytes per lane and round, past the registers."""

    CHUNK = 1024  # bytes one wave copies in a round

    def __init__(self, src, offsets, n_rounds, wave_id):
        self.atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        # (bf16 for both formats: a copy)
        self.ptr_ty = fx.PointerType.get(fx.BFloat16.ir_type, 2, 512)
        self.src, self.offsets, self.n_rounds, self.wave_id = src, offsets, n_rounds, wave_id
        self.n_waves = fx.block_dim.x // 64

    def _dst(self, lds_dst, r):
        off = self.wave_id * self.CHUNK + r * (self.n_waves * self.CHUNK)
        base = fx.Int32(fx.ptrtoint(lds_dst.ptr))
        return fx.make_view(fx.inttoptr(self.ptr_ty, base + fx.Int32(off)), fx.make_layout(1, 1))

    def load(self, lds_dst, k_offset):
        for r in range_constexpr(self.n_rounds):
            src = fx.slice(self.src, (None, fx.Int32(self.offsets[r])))
            fx.copy(self.atom, src, self._dst(lds_dst, r), soffset=fx.Int32(k_offset))


# -- LDS to registers, MFMA ---------------------------------------------------------------------------
class LdsToRegs:
    """The MFMA operands of a wave from rows of LDS: per 16-row tile two fragments of 32 K, 16 bytes per lane each."""

    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles

    def _load16(self, lds_src, byte_off):
        ptr = fx.add_offset(fx.recast_iter(fx.Uint8, lds_src.ptr), fx.make_int_tuple(byte_off))
        return fx.make_view(ptr, fx.make_layout(16, 1)).load().bitcast(fx.BFloat16)

    def load(self, lds_src):
        tiles = []
        for i in range_constexpr(self.n_tiles):
            m, kblk = self.lane_id % 16, self.lane_id // 16
            row = self.wave_idx * (self.n_tiles * 16) + i * 16 + m
            frags = []
            for k0 in (0, 32):
                swizzled = bank_swizzle(row, (k0 + kblk * 8) * 2)
                frags.append(self._load16(lds_src, row * 128 + swizzled))
            tiles.append(frags)
        return tiles


def _transposed_reads(base_ptr, byte_offsets):
    """ds_read_b64_tr_b16 at each offset, in one block that waits for its own reads: the compiler does not see that
    inline assembly started LDS traffic and would not wait before the registers are used."""
    n = len(byte_offsets)
    v2i32 = ir.VectorType.get([2], ir.IntegerType.get_signless(32))
    asm = "\n".join(f"ds_read_b64_tr_b16 ${k}, ${n} offset:{byte_offsets[k]}" for k in range(n))
    op = _llvm.InlineAsmOp(
        res=_llvm.StructType.get_literal([v2i32] * n),
        operands_=[_raw(base_ptr)],
        asm_string=asm + "\ns_waitcnt lgkmcnt(0)",
        constraints=",".join(["=&v"] * n + ["v"] + ["~{memory}"]),
        has_side_effects=True,
    )
    return [Vec(_llvm.extractvalue(v2i32, op.result, [k])).bitcast(fx.BFloat16) for k in range(n)]


class LdsColumnsToRegs:
    """The MFMA operands of a wave from ``b`` as ``column_offsets`` left it in LDS: the hardware transposes 4 x 4 blocks
    while it reads them."""

    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles

    def load(self, lds_src):
        octet, mm = self.lane_id // 16, self.lane_id % 16
        pair, kb = octet // 2, octet % 2
        base_tile = self.wave_idx * self.n_tiles
        chunk = (base_tile // 4) * 8 + 2 * pair + kb
        row = (base_tile % 4) * 128 + mm * 4
        step = 4 * GlobalToLds.CHUNK  # to the second 32 K of a tile
        base = fx.Int32(fx.ptrtoint(lds_src.ptr))
        ptr = _lds_ptr_from_i32(base + chunk * GlobalToLds.CHUNK + row * 2)
        offs = []
        for i in range_constexpr(self.n_tiles):
            offs += [i * 256, i * 256 + 128, i * 256 + step, i * 256 + step + 128]
        r = _transposed_reads(ptr, offs)
        both = list(range(8))
        return [
            [r[4 * i].shuffle(r[4 * i + 1], both), r[4 * i + 2].shuffle(r[4 * i + 3], both)]
            for i in range_constexpr(self.n_tiles)
        ]


class Mfma:
    """v_mfma_f32_16x16x32 over the tiles of a wave, bf16 or fp16 by ``elem_ty``."""

    def __init__(self, n_tiles_a, n_tiles_b, elem_ty):
        self.atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, elem_ty))
        self.res_ty = Vec.make_type(4, fx.Float32)
        self.zero_value = Vec.filled(4, 0.0, fx.Float32)
        self.n_tiles_a, self.n_tiles_b = n_tiles_a, n_tiles_b

    def call(self, a, b, c):
        """Per tile of ``a``: K inside, so that an accumulator is used again soon, which gfx950 forwards without a stall."""
        for i in range_constexpr(self.n_tiles_a):
            for ks in range_constexpr(2):
                for j in range_constexpr(self.n_tiles_b):
                    t = i * self.n_tiles_b + j
                    c[t] = fly_dialect.mma_atom_call_ssa([self.res_ty], self.atom, a[i][ks], b[j][ks], c[t])
        return c


# -- registers to memory -----------------------------------------------------------------------------
class StoreC:
    """Rounds the fp32 accumulators to ``out_ty`` and stores them. Rows from ``c_rows`` on are outside the
    buffer resource; columns from ``c_cols`` on are masked, with ``mask``."""

    def __init__(self, C, c_rows, c_cols, out_ty):
        self.lane_id = fx.thread_idx.x % 64
        self.base = _buffer_ops.extract_base_index(C)
        self.c_rows, self.c_cols, self.out_ty = c_rows, c_cols, out_ty

    def _rows_from(self, base_row):
        """A resource for the rows [base_row, c_rows): the row offset is 64-bit, in its base. Pinned to
        SGPRs, as in ``tile_view``. Its size is capped below the offset of a masked store."""
        elem = arith.index(2)
        cols, row, rows = _as_index(self.c_cols), _as_index(base_row), _as_index(self.c_rows)
        first = arith.minui(row, rows)
        base = self.base + first * cols * elem
        nrec = arith.minui((rows - first) * cols * elem, arith.index(0x7FFFFFFF))
        base = _readfirstlane_i32(arith.index_cast(T.i64, base))
        nrec = arith.index_cast(T.index, _readfirstlane_i32(arith.index_cast(T.i64, nrec)))
        return _buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=nrec)

    def store(self, c_frags, base_row, base_col, n_tiles_a, n_tiles_b, mask):
        """Accumulators of the same rows, each of ``c_frags`` 128 columns after the one before."""
        rsrc = self._rows_from(base_row)
        lane_col = self.lane_id % 16
        inside = [
            [
                (base_col + q * 128 + j * 16 + lane_col < self.c_cols) if mask else None
                for j in range_constexpr(n_tiles_b)
            ]
            for q in range(len(c_frags))
        ]
        row_bytes = self.c_cols * 2
        base_off = ((self.lane_id // 16) * 4) * row_bytes + (base_col + lane_col) * 2
        for ti in range_constexpr(n_tiles_a):
            for r in range_constexpr(4):
                # one address per row: the steps along the columns fit the immediate of the store
                off = base_off + (ti * 16 + r) * row_bytes
                for q in range_constexpr(len(c_frags)):
                    for j in range_constexpr(n_tiles_b):
                        val = Vec(c_frags[q][ti * n_tiles_b + j])[r].to(self.out_ty)
                        at = off + q * 256 + j * 32
                        _buffer_ops.buffer_store(val, rsrc, at, mask=inside[q][j], offset_is_bytes=True)
