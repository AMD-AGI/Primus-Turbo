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

"""The parts of a tile: loads from memory to LDS and from LDS to registers, the scale loads, the scaled MFMA,
the store of the output, and the repacking of the scales that runs before the tiles."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects.fly_rocdl import TargetAddressSpace
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.common.flydsl.buffer_ops import buffer_ops as _buffer_ops
from primus_turbo.common.flydsl.prims.prims import (
    _as_index,
    _lds_barrier,
    _readfirstlane_i32,
    ceildiv,
)

REPACK_KT = 16  # K steps one workgroup of the scale repack stages in LDS


# -- offsets, tile order -------------------------------------------------------------------------------
def load_offset(div, idx):
    """``group_offs[idx]`` from the int32 view of the int64 table: columns are below 2^31, so the high word is 0."""
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    reg = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
    fx.copy(atom, fx.slice(div, (None, fx.Int32(idx * 2))), reg)
    return Vec(fx.memref_load_vec(reg))[0]


def xcd_remap(pid, total, num_xcd):
    """Tile of workgroup ``pid``: consecutive workgroups go to different XCDs, so give each XCD one
    contiguous block of tiles, whose operands its L2 then keeps. A bijection over [0, total)."""
    if num_xcd <= 1:
        return pid
    per_xcd = total // num_xcd
    rem = total - per_xcd * num_xcd
    xcd = pid % num_xcd
    local = pid // num_xcd
    return xcd * per_xcd + arith.select(xcd < rem, xcd, rem) + local


def tile_block_mn(tile, tiles_pg, blocks_m, blocks_n, group_m):
    """(group, row block, column block) of ``tile``: group by group, each in bands of ``group_m`` row blocks, column
    by column within a band, so that neighbouring tiles share a B block; row by row where one band holds the group."""
    group_idx = tile // tiles_pg
    local = tile % tiles_pg
    if blocks_m <= group_m:
        return group_idx, local // blocks_n, local % blocks_n
    GM_c = fx.Int32(group_m)
    per_band = group_m * blocks_n
    first_m = (local // per_band) * GM_c
    rem_m = fx.Int32(blocks_m) - first_m
    band_m = arith.select(rem_m < GM_c, rem_m, GM_c)
    in_band = local % per_band
    return group_idx, first_m + in_band % band_m, in_band // band_m


def wait_barrier(count):
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt vmcnt({count})\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


# -- memory to LDS -----------------------------------------------------------------------------------
def make_fp8_buffer(arg_i8, fp8_ir_t, base_elems, num_records_bytes):
    """An fp8 buffer tensor whose descriptor starts ``base_elems`` into ``arg_i8``: the 64-bit offset of the
    tile is in the base, so operands may be larger than 4 GiB while the offsets of the loads stay 32-bit."""
    base = arith.index_cast(T.i64, _buffer_ops.extract_base_index(arg_i8))
    # Pinned to SGPRs: the base comes from a table read into VGPRs, and a descriptor in VGPRs makes
    # every load of the K loop a waterfall loop.
    base = _readfirstlane_i32(base + arith.index_cast(T.i64, base_elems))
    nr = arith.minui(arith.index_cast(T.index, num_records_bytes), arith.index(0xFFFFFFFF))
    nrec = fx.Int64(_readfirstlane_i32(arith.index_cast(T.i64, nr)))
    base_ptr = fx.inttoptr(fx.PointerType.get(elem_ty=T.i8, address_space=1, alignment=16), base)
    buf_ptr = fx.rocdl.make_buffer_ptr(base_ptr, num_records_bytes=nrec)
    lay = fx.make_layout(0x40000000, 1)
    iter_i8 = fx.get_iter(fx.make_view(buf_ptr, lay))
    f8_buf_ptr_ty = fx.PointerType.get(
        elem_ty=fp8_ir_t,
        address_space=TargetAddressSpace.BufferDesc,
        alignment=fx.PointerType(iter_i8.type).alignment,
    )
    return fx.Tensor(fx.make_view(fx.recast_iter(f8_buf_ptr_ty, iter_i8), lay))


def bank_swizzle(row, col):
    """Spread the 16-byte columns of a 128-byte LDS row over the banks. Loader and reader must agree."""
    return col ^ (((row % 16) // 2) & 7) * 16


def lane_offsets(lane_id, wave_id, pitch, n_rounds):
    """Byte offsets, one per round, of the 16 bytes a lane copies: 8 rows of 128 bytes per wave and round."""
    offsets = []
    n_waves = fx.block_dim.x // 64
    for r in range_constexpr(n_rounds):
        row = lane_id // 8 + wave_id * 8 + r * (n_waves * 8)
        col = (lane_id % 8) * 16
        swizzled = bank_swizzle(row, col)
        offsets.append(row * pitch + swizzled)
    return offsets


class GlobalToLds:
    """Copies one K step of one operand half from memory to LDS, 16 bytes per lane and round, past the registers."""

    CHUNK = 1024  # bytes one wave copies in a round

    def __init__(self, src, offsets, n_rounds, lds_dtype, wave_id):
        self.atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        self.ptr_ty = fx.PointerType.get(lds_dtype, 2, 512)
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


# -- LDS to registers, scales, MFMA -----------------------------------------------------------------
class LdsToRegs:
    """The MFMA operands of a wave: per 16-row tile, 32 bytes per lane from two 16-byte halves."""

    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles

    def _load16(self, lds_src, offset):
        ptr = fx.recast_iter(fx.Uint8, fx.add_offset(lds_src.ptr, fx.make_int_tuple(offset)))
        return fx.make_view(ptr, fx.make_layout(16, 1)).load().bitcast(fx.Int32)

    def load(self, lds_src):
        frag = []
        for i in range_constexpr(self.n_tiles):
            row = self.wave_idx * (self.n_tiles * 16) + i * 16 + self.lane_id % 16
            halves = []
            for step in range_constexpr(2):
                col = (self.lane_id // 16) * 16 + step * 64
                swizzled = bank_swizzle(row, col)
                halves.append(self._load16(lds_src, row * 128 + swizzled))
            frag.append(halves[0].shuffle(halves[1], list(range(8))))
        return frag


class ScaledMfma:
    """v_mfma_scale_f32_16x16x128_f8f6f4 over the tiles of a wave. ``cbsz`` / ``blgp``: format of a / b, 0 for
    E4M3 and 1 for E5M2."""

    def __init__(self, n_tiles_a, n_tiles_b, cbsz, blgp):
        self.res_ty = Vec.make_type(4, fx.Float32)
        self.zero_value = Vec.filled(4, 0.0, fx.Float32)
        self.n_tiles_a, self.n_tiles_b = n_tiles_a, n_tiles_b
        self.cbsz, self.blgp = cbsz, blgp

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def call(self, a, b, c, sa, sb):
        for i in range_constexpr(self.n_tiles_a):
            for j in range_constexpr(self.n_tiles_b):
                at = self.idx(i, j)
                args = [a[i], b[j], c[at], self.cbsz, self.blgp, 0, sa[i], 0, sb[j]]
                c[at] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(self.res_ty, args)
        return c


class ScalesA:
    """Reads the repacked scales of ``a``: slabs of 64 rows, per lane one dword for each of the slab's 4 tiles.
    A wave with fewer tiles reads its part of a slab. One dword is one K step: a group starts at any step, known
    on the GPU only, so its scales cannot be packed several steps to a dword as a fixed K allows."""

    ROWS, TILES = 64, 4

    def __init__(self, scales, rows, K, n_tiles):
        self.K128 = K // 128
        self.n_tiles = n_tiles
        self.lane = fx.thread_idx.x % 64
        nbytes = ceildiv(rows, self.ROWS) * self.K128 * 64 * self.TILES * 4
        self.rsrc = _buffer_ops.create_buffer_resource(scales, max_size=False, num_records_bytes=nbytes)

    def load(self, base, k):
        idx = (((base // self.ROWS) * self.K128 + k) * 64 + self.lane) * self.TILES
        if self.n_tiles != self.TILES:
            idx = idx + (base % self.ROWS) // 16
        v = Vec(_buffer_ops.buffer_load(self.rsrc, idx, vec_width=self.n_tiles, dtype=T.i32))
        return [v[i].ir_value() for i in range_constexpr(self.n_tiles)]


class ScalesB:
    """Reads the repacked scales of ``b``: one load gives the 2 tiles of both halves of a B block, [b0, b0, b1, b1]."""

    def __init__(self, scales, n, K):
        self.K128 = K // 128
        self.lane = fx.thread_idx.x % 64
        nbytes = ((n + 255) // 256) * 4 * self.K128 * 64 * 4 * 4
        self.rsrc = _buffer_ops.create_buffer_resource(scales, max_size=False, num_records_bytes=nbytes)

    def load(self, base, k):
        slab = (base // 256) * 4 + (base % 256) // 32
        idx = ((slab * self.K128 + k) * 64 + self.lane) * 4
        v = Vec(_buffer_ops.buffer_load(self.rsrc, idx, vec_width=4, dtype=T.i32))
        return [v[i].ir_value() for i in range_constexpr(4)]


# -- registers to memory -----------------------------------------------------------------------------
class StoreC:
    """Rounds the fp32 accumulators to ``out_ty``, after adding the old value with ``accumulate``, and stores
    them. Rows from ``c_rows`` on are outside the buffer resource and columns from ``c_cols`` on are masked."""

    def __init__(self, C, c_rows, c_cols, c_idx_fn, n_tiles_a, n_tiles_b, out_ty, accumulate):
        self.c_rows, self.c_cols, self.c_idx_fn = c_rows, c_cols, c_idx_fn
        self.lane_id = fx.thread_idx.x % 64
        self.n_tiles_a, self.n_tiles_b, self.out_ty = n_tiles_a, n_tiles_b, out_ty
        self.nbytes = 4 if out_ty is fx.Float32 else 2
        self.accumulate = accumulate
        self.base = _buffer_ops.extract_base_index(C)

    def _rows_from(self, base_row):
        """A resource for the rows [base_row, c_rows): the row offset is 64-bit, in its base. Pinned to
        SGPRs, as in ``make_fp8_buffer``. Its size is capped below the offset of a masked store."""
        elem = arith.index(self.nbytes)
        cols, row, rows = _as_index(self.c_cols), _as_index(base_row), _as_index(self.c_rows)
        first = arith.minui(row, rows)
        base = self.base + first * cols * elem
        nrec = arith.minui((rows - first) * cols * elem, arith.index(0x7FFFFFFF))
        base = _readfirstlane_i32(arith.index_cast(T.i64, base))
        nrec = arith.index_cast(T.index, _readfirstlane_i32(arith.index_cast(T.i64, nrec)))
        return _buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=nrec)

    def _read(self, rsrc, ti, i, tj, base_col):
        n = base_col + tj * 16 + self.lane_id % 16
        off = (ti * 16 + (self.lane_id // 16) * 4 + i) * self.c_cols + n
        return _buffer_ops.buffer_load(
            rsrc, off, vec_width=1, dtype=self.out_ty.ir_type, mask=n < self.c_cols
        )

    def old_values(self, base_row, base_col):
        """The old values of one quadrant, by [tile of a][tile of b][row]: all its loads go out before the first store
        waits for one. A masked load gives 0, and its store is dropped."""
        if not self.accumulate:
            return None
        rsrc = self._rows_from(base_row)
        old = []
        for ti in range_constexpr(self.n_tiles_a):
            tiles = []
            for tj in range_constexpr(self.n_tiles_b):
                tiles.append([self._read(rsrc, ti, i, tj, base_col) for i in range(4)])
            old.append(tiles)
        return old

    def store(self, c_frag, base_row, base_col, old):
        rsrc = self._rows_from(base_row)
        col0 = base_col + self.lane_id % 16
        for ti in range_constexpr(self.n_tiles_a):
            row = ti * 16 + (self.lane_id // 16) * 4
            # one address per row: the step to the next tile fits the immediate of the store
            row_off = [((row + i) * self.c_cols + col0) * self.nbytes for i in range_constexpr(4)]
            for tj in range_constexpr(self.n_tiles_b):
                inside = (col0 + tj * 16) < self.c_cols
                vec = Vec(c_frag[self.c_idx_fn(ti, tj)])
                for i in range_constexpr(4):
                    val = vec[i]
                    if old is not None:  # before the cast, so the sum is rounded once
                        val = val + self.out_ty(old[ti][tj][i]).to(fx.Float32)
                    val = val.to(self.out_ty)
                    off = row_off[i] if tj == 0 else row_off[i] + tj * 16 * self.nbytes
                    _buffer_ops.buffer_store(
                        val, rsrc, off, mask=inside, cache_modifier=0, offset_is_bytes=True
                    )

    def store_quadrants(self, quadrants):
        """Store ``(accumulators, row, column)`` one after the other. The old values of a quadrant are read before
        the one ahead of it is stored: the loads overlap without all four quadrants' values alive at once."""
        ahead = self.old_values(*quadrants[0][1:])
        for i, (frag, row, col) in enumerate(quadrants):
            old = ahead
            if i + 1 < len(quadrants):
                ahead = self.old_values(*quadrants[i + 1][1:])
            self.store(frag, row, col, old)


# -- the scale repack ----------------------------------------------------------------------------------
def repack_scales(is_a, slab, k0, tile, rin, rout, dim, K128, tid, block):
    """One workgroup of the repack: 64 rows by ``REPACK_KT`` K steps of raw scales, transposed through LDS into
    one dword per K step, in the order ``ScalesA`` (``is_a``) or ``ScalesB`` reads."""
    KT = REPACK_KT
    for i in range_constexpr(64 * KT // block):
        idx = tid + i * block
        rr = idx // KT
        kk = idx % KT
        gk = k0 + kk
        if const_expr(is_a):
            row = slab * 64 + rr
        else:  # a slab interleaves the two 128-column halves of a B block, which one load reads
            s = rr // 16
            half = (s % 2) * fx.Int32(16) + (s // 2) * fx.Int32(128)
            row = (slab // 4) * 256 + (slab % 4) * 32 + half + (rr % 16)
        at = row * K128 + gk
        inside = (gk < K128) & (row < dim)
        dw = _buffer_ops.buffer_load(rin, at, vec_width=1, dtype=T.i32, mask=inside)
        view = fx.make_view(fx.add_offset(tile.ptr, fx.make_int_tuple(idx)), fx.make_layout(1, 1))
        view.store(Vec.from_elements([fx.Int32(dw)], fx.Int32))
    _lds_barrier()
    for j in range_constexpr(KT * 64 // block):
        ol = tid + j * block
        kk = ol // 64
        lane = ol % 64
        r = lane % 16
        sh = (lane // 16) * fx.Int32(8)
        gk = k0 + kk
        elems = []
        for s in range_constexpr(4):
            at = fx.add_offset(tile.ptr, fx.make_int_tuple((s * 16 + r) * KT + kk))
            dw = fx.Int32(Vec(fx.make_view(at, fx.make_layout(1, 1)).load())[0])
            elems.append((dw >> sh) & fx.Int32(0xFF))
        _buffer_ops.buffer_store(
            Vec.from_elements(elems, fx.Int32).ir_value(),
            rout,
            ((slab * K128 + gk) * 64 + lane) * 4,
            mask=gk < K128,
        )
