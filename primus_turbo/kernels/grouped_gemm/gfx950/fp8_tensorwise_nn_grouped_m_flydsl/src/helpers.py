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

"""The parts of a tile: the FP8 operand views, the loads from memory to LDS and from LDS to registers (``b`` read
transposed, ``a`` line-aligned when k % 128 == 64), the MFMA, the group tables held in SGPRs or lanes, and the stores
of the scaled output."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly as fly_dialect
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects.fly_rocdl import TargetAddressSpace
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import ArithValue

from primus_turbo.common.flydsl.buffer_ops import buffer_ops as _buffer_ops
from primus_turbo.common.flydsl.prims.prims import (
    _as_index,
    _lane_load_i32,
    _lds_ptr_from_i32,
    _readfirstlane_i32,
    _readlane_i32,
    _sload_i32,
    _u32,
    _wave_count_le_i32,
    _wave_prefix_add_i32,
    ceildiv,
    udiv,
    umod,
)


def make_fp8_buffer_tensor_rebased(arg_i8, fp8_ir_t, base_elems, num_records_bytes):
    """Build an fp8 BufferDesc tensor with the SRD base advanced by ``base_elems`` (fp8/int8
    = 1 byte/elem), in 64-bit. Folds a per-tile huge element offset into the
    descriptor base so the buffer voffset/soffset stay small int32 -> addresses
    inputs > 2^31 elems / > 4GB that the flat-shape pack and 32-bit voffset cannot.
    ``num_records_bytes`` bounds the SRD from the shifted base (HW OOB clamp)."""
    base = arith.index_cast(T.i64, _buffer_ops.extract_base_index(arg_i8))
    # Pin the wave-uniform shifted base + num_records to SGPRs: the group-scan base reads
    # as VGPR -> VGPR SRD -> readfirstlane waterfall per K-loop load. Pin keeps it scalar.
    base = _readfirstlane_i32(base + arith.index_cast(T.i64, base_elems))
    nr = arith.minui(arith.index_cast(T.index, num_records_bytes), arith.index(0xFFFFFFFF))
    nrec = fx.Int64(_readfirstlane_i32(arith.index_cast(T.i64, nr)))
    # global int8 ptr at the shifted addr -> int8 BufferDesc fat ptr -> recast fp8.
    base_ptr = fx.inttoptr(fx.PointerType.get(elem_ty=T.i8, address_space=1, alignment=16), base)
    buf_ptr = fx.rocdl.make_buffer_ptr(base_ptr, num_records_bytes=nrec)
    lay = fx.make_layout(0x40000000, 1)  # 1D flat; HW bounds via num_records
    iter_i8 = fx.get_iter(fx.make_view(buf_ptr, lay))
    f8_buf_ptr_ty = fx.PointerType.get(
        elem_ty=fp8_ir_t,
        address_space=TargetAddressSpace.BufferDesc,
        alignment=fx.PointerType(iter_i8.type).alignment,
    )
    iter_f8 = fx.recast_iter(f8_buf_ptr_ty, iter_i8)
    return fx.Tensor(fx.make_view(iter_f8, lay))


def lds_row_swizzle(row, chunks):
    """XOR key, in 16B chunks, for a `chunks`-wide LDS row: it spreads the 16B column one
    ds_read_b64_tr_b8 gathers across the gfx950 LDS banks. Shared by the g2s write side
    (swizzle_128) and the transpose read side (S2RLoaderTr._ptr_off) so the two cannot drift."""
    return ((row % 16) // 2) & (chunks - 1)


def swizzle_128(row, col, width=128):
    """XOR bank-swizzle over a `width`=2**k logical row. The key only permutes the width//16
    chunks inside one row, so the row index passes through unchanged."""
    return row, col ^ (lds_row_swizzle(row, width // 16) * 16)


def compute_global_swizzle(lane_id, wave_id, K, n_rounds, preshuffled):
    offsets = []
    n_waves = fx.block_dim.x // 64
    for round in range_constexpr(n_rounds):
        if const_expr(preshuffled):
            row = lane_id % 8 + wave_id * 8 + round * (n_waves * 8)
            col = (lane_id // 8) * 16
            offsets.append(
                (row // 16) * (K * 16)
                + (row % 16) * 16
                + (col // 64) * 1024
                + ((col % 64) // 16) * 256
                + (col % 16)
            )
        else:
            row = lane_id // 8 + wave_id * 8 + round * (n_waves * 8)
            col = (lane_id % 8) * 16
            r, c = swizzle_128(row, col)
            offsets.append(r * K + c)
    return offsets


def compute_global_swizzle_shear(lane_id, wave_id, K, n_rounds, m_row, ksm, up):
    """compute_global_swizzle(preshuffled=False) with every row's 128B fetch snapped to its
    enclosing cache line, for a row pitch whose ``K % 128 == ksm != 0`` (raw K-block straddles
    two lines). ``S2RLoaderShear`` reassembles each K-block from two consecutive windows."""
    assert ksm % 16 == 0 and 0 < ksm < 128
    mbias = (m_row * fx.Int32(ksm)) % fx.Int32(128)
    offsets = []
    n_waves = fx.block_dim.x // 64
    for round in range_constexpr(n_rounds):
        row = lane_id // 8 + wave_id * 8 + round * (n_waves * 8)
        col = (lane_id % 8) * 16
        r, c = swizzle_128(row, col)
        sh = ((m_row + row) * fx.Int32(ksm)) % fx.Int32(128)
        disp = ((fx.Int32(128) - sh) % fx.Int32(128)) if const_expr(up) else (fx.Int32(0) - sh)
        offsets.append(r * K + c + mbias + disp)
    return offsets


def shear_mbias(m_row, ksm):
    """Byte bias that ``compute_global_swizzle_shear`` assumes was taken off the A SRD base.
    Unsheared halves of the same operand add it back to their own offsets."""
    return (m_row * fx.Int32(ksm)) % fx.Int32(128)


def g2s_lds_imm(step, lds_step, n_grp=0):
    """Part of a wave-major g2s step's LDS offset that fits the buffer instruction's 12-bit
    immediate; the rest still has to go through M0.  ``n_grp`` is how many steps share one M0
    write, defaulting to the whole 4096-byte immediate window -- a stream whose source rows
    cannot pay for that window takes a narrower one.  ``lds_step`` 0 selects the step-major
    fill, where every step needs its own M0 write."""
    if not lds_step:
        return 0
    return (step % (n_grp or (4096 // lds_step))) * lds_step


class G2SLoader:
    def __init__(
        self,
        gl_src,
        gl_offsets,
        n_load_steps,
        lds_dtype,
        wave_id,
        chunk_stride=1024,
        rebase=None,
        wm_win=0,
        lds_step=0,
        lds_grp=0,
    ):
        self.g2lds_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        self.LdsPtr_t = fx.PointerType.get(lds_dtype, 2, 512)
        self.gl_src = gl_src
        self.gl_offsets = gl_offsets
        self.n_load_steps = n_load_steps
        self.wave_id = wave_id
        self.n_waves = fx.block_dim.x // 64
        # Padding the per-wave chunk stride moves a transposed read's four lane groups off one
        # bank half; reader and LDS pool must agree.
        self.chunk_stride = chunk_stride
        # Wave-major mode (steps per M0 window, 0 = step-major). The wave's chunks are
        # contiguous and ``gl_offsets`` carries the asm's 12-bit immediate pre-subtracted,
        # which this copy has no field for and so adds back.
        self.wm_win = wm_win
        # i64-traversal mode. None -> the K-offset rides the 32-bit soffset (caps the operand
        # span at < 2^32 fp8). A (arg_i8, fp8_ir_t, base_elems, num_records_bytes) tuple re-bases
        # the SRD per load instead (k_offset folds into the i64 base), lifting the cap.
        self.rebase = rebase
        # Wave-major fill: this wave's chunks sit ``lds_step`` apart instead of one whole-WG
        # step apart. ``gl_offsets`` arrives with that immediate already taken out; this path
        # emits no immediate, so it puts it back on the soffset. ``lds_grp`` is the stream's
        # M0 window in steps and must match the one ``gl_offsets`` was built with.
        self.lds_step = lds_step
        self.lds_grp = lds_grp
        assert not (wm_win and lds_step), "wm_win and lds_step each restore the same immediate"

    def _src_div(self, k_offset):
        """(divided source tensor, soffset) for one load. int32 path returns the
        prebuilt source and rides k_offset on soffset; i64 path folds k_offset
        into the SRD base and returns soffset 0."""
        if self.rebase is None:
            return self.gl_src, k_offset
        arg_i8, fp8_t, base_elems, nrec = self.rebase
        off = _as_index(k_offset)
        # Clamp the shifted num_records to >= 0: an over-launched/masked tile (grouped
        # over-launch guard) can produce off > nrec; a signed-negative remainder would
        # wrap to a huge unsigned SRD bound (minui in make_fp8_buffer_tensor_rebased)
        # and read out of bounds. 0 records -> HW drops every load (matches int32 masking).
        rem = arith.maxsi(_as_index(nrec) - off, arith.index(0))
        g = make_fp8_buffer_tensor_rebased(arg_i8, fp8_t, _as_index(base_elems) + off, rem)
        return fx.logical_divide(g, fx.make_layout(1, 1)), 0

    def _lds_dst_at(self, lds_dst, step, base_off=None):
        cs = self.chunk_stride
        # Two wave-major fills share this layout: the grouped kernel's (``wm_win``, which
        # puts the pre-subtracted immediate back on the voffset) and the dense kernel's
        # (``lds_step``, which puts it back on the soffset). A loader uses one or neither.
        if self.wm_win or self.lds_step:
            step_off = self.wave_id * (self.n_load_steps * cs) + step * cs
        else:
            step_off = self.wave_id * cs + step * (self.n_waves * cs)
        base_i32 = fx.Int32(fx.ptrtoint(lds_dst.ptr))
        if base_off is not None:  # runtime LDS-stage byte offset (double-buffer parity)
            base_i32 = base_i32 + base_off
        sum_i32 = base_i32 + fx.Int32(step_off)
        lds_ptr = fx.inttoptr(self.LdsPtr_t, sum_i32)
        return fx.make_view(lds_ptr, fx.make_layout(1, 1))

    def load(self, lds_dst, k_offset, base_off=None):
        src_div, soff = self._src_div(k_offset)
        for step in range_constexpr(self.n_load_steps):
            off = fx.Int32(self.gl_offsets[step])
            if self.wm_win:
                off = off + (step % self.wm_win) * self.chunk_stride
            src = fx.slice(src_div, (None, off))
            dst = self._lds_dst_at(lds_dst, step, base_off)
            imm = g2s_lds_imm(step, self.lds_step, self.lds_grp)
            so = fx.Int32(soff) + fx.Int32(imm) if imm else fx.Int32(soff)
            fx.copy(self.g2lds_atom, src, dst, soffset=so)


def pack_i32x4_i32x8(lo, hi):
    return lo.shuffle(hi, list(range(8)))


class _S2RLoaderBase:
    """Shared ctor for LDS->register operand loaders: caches the per-lane id,
    this wave's tile index, and the tile count."""

    def __init__(self, wave_idx, n_tiles):
        self.lane_id = fx.thread_idx.x % 64
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles


class S2RLoader(_S2RLoaderBase):
    def _vec_load_16xf8(self, lds_src, offset):
        off_tup = fx.make_int_tuple(offset)
        ptr_off = fx.add_offset(lds_src.ptr, off_tup)
        i8_iter = fx.recast_iter(fx.Uint8, ptr_off)
        view = fx.make_view(i8_iter, fx.make_layout(16, 1))
        return view.load()

    def load(self, lds_src, preshuffled=False):
        frag = []
        for i in range_constexpr(self.n_tiles):
            halves = []
            row = self.wave_idx * (self.n_tiles * 16) + i * 16 + self.lane_id % 16
            for step in range_constexpr(2):
                col = (self.lane_id // 16) * 16 + step * 64
                if const_expr(preshuffled):
                    offset = (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
                else:
                    row_swz, col_swz = swizzle_128(row, col)
                    offset = row_swz * 128 + col_swz
                v = self._vec_load_16xf8(lds_src, offset)
                halves.append(v.bitcast(fx.Int32))
            frag.append(pack_i32x4_i32x8(halves[0], halves[1]))
        return frag

    def base_addr(self, lds_src, preshuffled=False):
        """Per-lane LDS byte address pairs for the bare-asm whole-loop: mirrors `load()`'s
        addressing but returns addresses so `ds_line` can emit 2x ds_read_b128 (no HW
        transpose) for an already-M/N-major operand. Same [[p0,p1]]*n_tiles shape as
        `S2RLoaderTr.base_addr` (interchangeable); p0/p1 are the two 16B halves of one
        32-elem fragment, not two lane-group bases."""
        base = fx.Int32(fx.ptrtoint(lds_src.ptr))
        out = []
        for i in range_constexpr(self.n_tiles):
            row = self.wave_idx * (self.n_tiles * 16) + i * 16 + self.lane_id % 16
            addrs = []
            for step in range_constexpr(2):
                col = (self.lane_id // 16) * 16 + step * 64
                if const_expr(preshuffled):
                    offset = (row // 8) * 1024 + (row % 8) * 16 + (col // 16) * 128
                else:
                    row_swz, col_swz = swizzle_128(row, col)
                    offset = row_swz * 128 + col_swz
                addrs.append(base + fx.Int32(offset))
            out.append(addrs)
        return out


class S2RLoaderShear(S2RLoader):
    """S2RLoader twin for an operand fetched with ``compute_global_swizzle_shear``: each
    K-block's bytes are split across window k and its partner (k-1 or k+1 per ``up``), both
    already resident. ``ksm == 64`` folds the splice into the XOR bank-swizzle key for free."""

    def __init__(self, wave_idx, n_tiles, m_row, ksm, up):
        super().__init__(wave_idx, n_tiles)
        assert ksm == 64 and up, "only the round-up 64B shear is implemented"
        self.m_row = m_row

    def load(self, lds_cur, lds_partner):
        delta = fx.Int32(fx.ptrtoint(lds_partner.ptr)) - fx.Int32(fx.ptrtoint(lds_cur.ptr))
        # n_tiles*16 and i*16 are even, so a fragment row's parity is the lane's parity.
        odd = ((self.m_row + self.lane_id) & fx.Int32(1)) == fx.Int32(1)
        sh = arith.select(odd, fx.Int32(64), fx.Int32(0))
        pdelta = arith.select(odd, delta, fx.Int32(0))
        frag = []
        for i in range_constexpr(self.n_tiles):
            halves = []
            row = self.wave_idx * (self.n_tiles * 16) + i * 16 + self.lane_id % 16
            key = (lds_row_swizzle(row, 8) * 16) ^ sh
            for step in range_constexpr(2):
                col = (self.lane_id // 16) * 16 + step * 64
                offset = row * 128 + (col ^ key)
                if const_expr(step == 0):
                    offset = offset + pdelta
                v = self._vec_load_16xf8(lds_cur, offset)
                halves.append(v.bitcast(fx.Int32))
            frag.append(pack_i32x4_i32x8(halves[0], halves[1]))
        return frag


def wait_barrier(count):
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string=f"s_waitcnt vmcnt({count})\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


class Mfma16x16x128:
    def __init__(self, n_tiles_a, n_tiles_b):
        self.atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN))
        self.accum_type = Vec.make_type(4, fx.Float32)
        self.zero_value = Vec.filled(4, 0.0, fx.Float32)
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _do_mma(self, a, b, c):
        return fly_dialect.mma_atom_call_ssa([self.accum_type], self.atom, a, b, c)

    def call(self, a, b, c):
        assert len(a) == self.n_tiles_a
        assert len(b) == self.n_tiles_b
        assert len(c) == self.n_tiles_a * self.n_tiles_b

        for i in range_constexpr(self.n_tiles_a):
            for j in range_constexpr(self.n_tiles_b):
                c[self.idx(i, j)] = self._do_mma(a[i], b[j], c[self.idx(i, j)])
        return c


# SGPR-resident int32 table (entry i in its own SGPR): small-table twin of the lane-resident
# table. Lookup/prefix-sum are O(n_entries) SALU, so it pays only while the table is short --
# but keeps the whole group scan off the vector path (no gather, no DPP scan, no readlane).
def _sgpr_tbl_load(rsrc, n_entries, stride=1, first=0):
    """Read entries [0, n_entries) of an i32 buffer view into SGPRs; entry i is i32 element
    ``(i + first) * stride``. All loads are in flight under one lgkmcnt."""
    return [_sload_i32(rsrc, (i + first) * stride) for i in range_constexpr(n_entries)]


def _sgpr_tbl_scan(tbl):
    """Inclusive add-scan of an SGPR-resident table (entry i = sum of entries 0..i)."""
    out = []
    acc = tbl[0]
    out.append(acc)
    for v in tbl[1:]:
        acc = acc + v
        out.append(acc)
    return out


def _sgpr_tbl_pick(bounds, key, tables):
    """Decode ``key`` against the monotone boundary table ``bounds`` and return one entry per
    table in ``tables``, all from the owning group. One compare per boundary drives every
    ``s_cselect`` directly -- cheaper than materialising the group index first."""
    outs = [t[0] for t in tables]
    for g in range_constexpr(1, len(tables[0])):
        take = key >= bounds[g - 1]
        outs = [ArithValue(arith.select(take, t[g], o)) for t, o in zip(tables, outs)]
    return outs


# Lane-resident int32 table (entry i in lane i%64 of chunk i//64): avoids SGPR overflow past
# ~64 entries and an LDS publish barrier; lookup = one v_readlane, prefix sum = one wave scan.
def _lane_tbl_load(rsrc, lane, n_entries, stride=1, first=0):
    """Gather entries [0, n_entries) of an i32 buffer view into lane-resident chunks. Entry i
    is read from i32 element ``(i + first) * stride``; lanes past the buffer bound read 0."""
    n_chunk = ceildiv(n_entries, 64)
    return [_lane_load_i32(rsrc, (lane + 64 * c + first) * stride) for c in range_constexpr(n_chunk)]


def _lane_tbl_scan(tbl):
    """Inclusive add-scan across a lane-resident table (chunk totals carried forward)."""
    out = []
    base = fx.Int32(0)
    for v in tbl:
        s = _wave_prefix_add_i32(v) + base
        out.append(s)
        base = _readlane_i32(s, 63)
    return out


def _lane_tbl_get(tbl, idx):
    """Entry ``idx`` (wave-uniform, or a Python int) of a lane-resident table."""
    if isinstance(idx, int):
        return _readlane_i32(tbl[idx // 64], idx % 64)
    v = _readlane_i32(tbl[0], idx)
    for c in range(1, len(tbl)):
        hit = idx >= fx.Int32(64 * c)
        v = arith.select(hit, _readlane_i32(tbl[c], idx - fx.Int32(64 * c)), v)
    return v


def _lane_tbl_count_le(tbl, bound):
    """Number of table entries <= ``bound``."""
    n = _wave_count_le_i32(tbl[0], bound)
    for c in range(1, len(tbl)):
        n = n + _wave_count_le_i32(tbl[c], bound)
    return n


class StoreCPerTensor:
    """Scalar output store: out = (acc [* a_scale * b_scale]).to(out_ty). Shared by the
    per-tensor and mxfp8 GEMMs; scales optional (folded by the scaled MMA when None). Output
    re-based per row band in 64-bit index; see col_safe/c_base/trans/beta_is_one on __init__."""

    stages_lds = False  # subclasses that borrow LDS need the caller to fence its owner off

    def __init__(
        self,
        A_scale,
        B_scale,
        C,
        c_rows,
        c_cols,
        c_idx_fn,
        n_tiles_a,
        n_tiles_b,
        out_ty,
        elem_fn=None,
        col_safe=False,
        store_aux=0,
        trans=False,
        c_base=None,
        beta_is_one=False,
        accum_mask=None,
        rd_base=None,
        rd_rows=None,
        rd_shift=None,
        scale=None,
    ):
        self.beta_is_one = beta_is_one
        self.c_rows = c_rows
        self.c_cols = c_cols
        self.col_safe = col_safe
        # trans: transposed scalar store for the A/B-swapped wgrad swap_n boundary body
        # (frag row=N, col=M, written C[m,n]); square OUT_M==OUT_N tiles only.
        self.trans = trans
        self.store_aux = store_aux
        self.lane_id = fx.thread_idx.x % 64
        self.c_idx_fn = c_idx_fn
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.out_ty = out_ty
        # Element byte width drives the row-band address arithmetic; fp32 accum targets store 4B.
        self.out_bytes = 4 if out_ty is fx.Float32 else 2
        # Runtime predicate for the accumulate: the deep-K wgrad picks C vs the split scratch
        # on the SRD base at runtime, and only the C piece may add the read-back -- a banked
        # slice that added its scratch back would fold the previous launch's partial in.
        self.accum_mask = accum_mask
        # Read-back source, when it is not the store target: the deep-K wgrad's leading piece adds
        # a peer piece's scratch band into its own accumulators, so the beta=1 load rides a
        # different buffer, row origin and bound than the C store. rd_rows=0 = nothing to add.
        self.rd_base = rd_base
        self.rd_rows = rd_rows
        self.rd_shift = rd_shift
        # Optional f32->f32 epilogue node chain (bias/act), post-scale pre-cast.
        self.elem_fn = elem_fn
        self.scaled = A_scale is not None
        self._scale_pre = scale  # a_scale*b_scale a caller hoisted out of its tile loop
        self.c_base = _buffer_ops.extract_base_index(C) if c_base is None else c_base  # byte base address
        if self.scaled and scale is None:
            gSA = fx.rocdl.make_buffer_tensor(A_scale, max_size=False, num_records_bytes=4)  # 1 fp32
            gSB = fx.rocdl.make_buffer_tensor(B_scale, max_size=False, num_records_bytes=4)  # 1 fp32
            self.sa_div = fx.logical_divide(gSA, fx.make_layout(1, 1))
            self.sb_div = fx.logical_divide(gSB, fx.make_layout(1, 1))
            self.scale_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            self.reg_f32_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        self._scale_v = None

    def _load_scalar(self, div):
        fx.copy(self.scale_atom_1, fx.slice(div, (None, fx.Int32(0))), self.reg_f32_1)
        return Vec(fx.memref_load_vec(self.reg_f32_1))[0]

    def _scale(self):
        """a_scale*b_scale, a hoisted value used as is or else loaded once per emitting block so
        the quadrant stores share one instance. Cached per MLIR block: sibling regions each get
        their own load, since a value in one does not dominate a use in another."""
        if not self.scaled:
            return None
        if self._scale_pre is not None:
            return self._scale_pre
        blk = ir.InsertionPoint.current.block
        if self._scale_v is None or self._scale_v[0] != blk:
            self._scale_v = (blk, self._load_scalar(self.sa_div) * self._load_scalar(self.sb_div))
        return self._scale_v[1]

    def flush(self):
        """Emit whatever a subclass left queued; a store that lands in its own call has none."""

    def _pack(self, lo, hi):
        """(lo, hi) as one dword of out_ty; bf16 takes the single packed convert."""
        if const_expr(self.out_ty is fx.BFloat16):
            return rocdl.cvt_pk_bf16_f32(lo, hi)
        pair = Vec.from_elements([lo.to(self.out_ty), hi.to(self.out_ty)], self.out_ty)
        return arith._to_raw(pair.bitcast(fx.Int32)[0])

    def _row_col(self, ti, i, tj, base_col):
        """Element address of the value at fragment (ti, tj), row ``i`` of this lane's four."""
        return (ti * 16 + (self.lane_id // 16) * 4 + i) * self.c_cols + self._col_of(ti, i, tj, base_col)

    def _col_of(self, ti, i, tj, base_col):
        """N coordinate of the value at fragment (ti, tj): what a column mask is taken over."""
        return base_col + tj * 16 + self.lane_id % 16

    def _read_back(self, rsrc, ti, i, tj, base_row, base_col):
        """One beta=1 read-back load. ``trans`` swaps the fragment axes (row = N, col = M), so
        the element still lands at C[m, n] and the N bound moves with (ti, i) instead of tj."""
        if self.trans:
            n = base_row + ti * 16 + (self.lane_id // 16) * 4 + i  # base_row is the N origin here
            off = (tj * 16 + self.lane_id % 16) * self.c_cols + n
        else:
            n = self._col_of(ti, i, tj, base_col)
            off = self._row_col(ti, i, tj, base_col)
        return _buffer_ops.buffer_load(
            rsrc,
            off,
            vec_width=1,
            dtype=self.out_ty.ir_type,
            mask=None if self.col_safe else n < self.c_cols,
        )

    def prefetch(self, base_row, base_col):
        """Read C back in value order, so a subclass indexes it the way it indexes accumulators.
        Every load is in flight before the first store waits on one; masked-out lanes read OOB
        (0) and their store is dropped, so the read-back needs no extra bounds logic."""
        if not const_expr(self.beta_is_one):
            return None
        band_row = base_col if self.trans else base_row  # trans pins the band to M
        if const_expr(self.rd_shift is not None):
            band_row = band_row + self.rd_shift
        rsrc = make_row_band_resource(
            self.c_base if self.rd_base is None else self.rd_base,
            band_row,
            self.c_rows if self.rd_rows is None else self.rd_rows,
            self.c_cols,
            self.out_bytes,
        )
        return [
            [
                [self._read_back(rsrc, ti, i, tj, base_row, base_col) for i in range_constexpr(4)]
                for tj in range_constexpr(self.n_tiles_b)
            ]
            for ti in range_constexpr(self.n_tiles_a)
        ]

    def _accum(self, val, prev, ti, tj, i):
        """Add the read-back before the cast, so the accumulate rounds exactly once."""
        if prev is None:
            return val
        add = self.out_ty(prev[ti][tj][i]).to(fx.Float32)
        if self.accum_mask is not None:
            add = fx.Float32(arith.select(_raw(self.accum_mask), _raw(add), _raw(fx.Float32(0.0))))
        return val + add

    def store(self, c_frag, base_row, base_col, prev=None):
        scale = self._scale()
        if const_expr(self.beta_is_one) and prev is None:
            prev = self.prefetch(base_row, base_col)
        if self.trans:
            return self._store_trans(c_frag, base_row, base_col, scale, prev)
        # buffer_store row-band path (int64-safe); the band SRD is pinned to SGPRs inside.
        rsrc = make_row_band_resource(self.c_base, base_row, self.c_rows, self.c_cols, self.out_bytes)
        col0 = base_col + self.lane_id % 16
        for ti in range_constexpr(self.n_tiles_a):
            row_local = ti * 16 + (self.lane_id // 16) * 4  # relative to base_row
            # One byte address per row: the fragment column step rides the store's 12-bit immediate.
            row_off = [((row_local + i) * self.c_cols + col0) * self.out_bytes for i in range_constexpr(4)]
            for tj in range_constexpr(self.n_tiles_b):
                col_valid = None if self.col_safe else (col0 + tj * 16) < self.c_cols
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                if self.scaled:
                    vec_f32 = vec_f32 * scale  # wave-uniform scale packs to v_pk_mul_f32
                for i in range_constexpr(4):
                    val = vec_f32[i]
                    if self.elem_fn is not None:
                        val = self.elem_fn(val)  # bias/act epilogue node chain
                    val = self._accum(val, prev, ti, tj, i).to(self.out_ty)
                    off = row_off[i] if tj == 0 else row_off[i] + tj * 16 * self.out_bytes
                    _buffer_ops.buffer_store(
                        val,
                        rsrc,
                        off,
                        mask=col_valid,
                        cache_modifier=self.store_aux,
                        offset_is_bytes=True,
                    )

    def _store_trans(self, c_frag, base_row, base_col, scale, prev=None):
        """Transposed twin of store() for the A/B-swapped wgrad boundary body: c_frag holds
        acc[n,m], base_row = N origin, base_col = M origin (band pinned to M rows). Same scalar
        buffer_store path and value math -- only the global address is transposed."""
        rsrc = make_row_band_resource(self.c_base, base_col, self.c_rows, self.c_cols, self.out_bytes)
        for ti in range_constexpr(self.n_tiles_a):
            n_local = ti * 16 + (self.lane_id // 16) * 4  # a-side -> N (col within band)
            for tj in range_constexpr(self.n_tiles_b):
                m_in_band = tj * 16 + self.lane_id % 16  # b-side -> M (row within band)
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                if self.scaled:
                    vec_f32 = vec_f32 * scale
                for i in range_constexpr(4):
                    n = base_row + n_local + i
                    n_valid = None if self.col_safe else n < self.c_cols
                    val = vec_f32[i]
                    if self.elem_fn is not None:
                        val = self.elem_fn(val)
                    val = self._accum(val, prev, ti, tj, i).to(self.out_ty)
                    off = (m_in_band * self.c_cols + n) * self.out_bytes
                    _buffer_ops.buffer_store(
                        val, rsrc, off, mask=n_valid, cache_modifier=self.store_aux, offset_is_bytes=True
                    )


def _permlane16_swap(a_i32, b_i32):
    """``v_permlane16_swap_b32``: exchange a's odd 16-lane row groups with b's even ones, in place.
    The wait state a VALU consumer needs rides inside the asm because an inline-asm result is
    invisible to the hazard recognizer."""
    r = _llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [_raw(a_i32), _raw(b_i32)],
        "v_permlane16_swap_b32 $0, $1\n\ts_nop 1",
        "=v,=v,0,1",
        has_side_effects=False,
    )
    i32 = ir.IntegerType.get_signless(32)
    return _llvm.extractvalue(i32, r, [0]), _llvm.extractvalue(i32, r, [1])


class StoreCPerTensorRowN(StoreCPerTensor):
    """Row-merged scalar store: a lane's two n-fragments sit apart on the output's fast axis, so
    one ``v_permlane16_swap_b32`` per fragment pair moves the second into the other 32-lane half
    and each store covers a full row run instead of a half one, halving the write requests."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_tiles_b % 2 == 0, "the merge pairs adjacent n-fragments"
        assert self.col_safe, "a merged row run spans two fragments and has no column mask"
        assert not self.trans, "written for the untransposed fragment axes"
        assert self.out_ty is fx.BFloat16, "the row pack is v_cvt_pk_bf16_f32"
        self.merge_row = (self.lane_id // 32) * 8
        self.merge_col = self.lane_id % 32

    def store(self, c_frag, base_row, base_col, prev=None):
        scale = self._scale()
        if const_expr(self.beta_is_one) and prev is None:
            prev = self.prefetch(base_row, base_col)
        rsrc = make_row_band_resource(self.c_base, base_row, self.c_rows, self.c_cols, 2)
        lane0 = self.merge_row * self.c_cols + base_col + self.merge_col
        for ti in range_constexpr(self.n_tiles_a):
            vecs = [
                (Vec(c_frag[self.c_idx_fn(ti, tj)]) * scale)
                if self.scaled
                else Vec(c_frag[self.c_idx_fn(ti, tj)])
                for tj in range_constexpr(self.n_tiles_b)
            ]

            def _val(tj, i, vecs=vecs, ti=ti):
                val = vecs[tj][i]
                if self.elem_fn is not None:
                    val = self.elem_fn(val)
                return self._accum(val, prev, ti, tj, i)

            dw = [
                [self._pack(_val(tj, 2 * h), _val(tj, 2 * h + 1)) for h in range_constexpr(2)]
                for tj in range_constexpr(self.n_tiles_b)
            ]
            # All swaps first, then the store burst, to keep the permlane->store hazard off-path.
            runs = [
                (Vec.from_elements([fx.Int32(v)], fx.Int32).bitcast(self.out_ty), p, r, h)
                for h in range_constexpr(2)
                for p in range_constexpr(self.n_tiles_b // 2)
                for v, r in zip(_permlane16_swap(dw[2 * p][h], dw[2 * p + 1][h]), (0, 4))
            ]
            for pair, p, r, h in runs:
                for e in range_constexpr(2):
                    row = ti * 16 + r + 2 * h + e
                    _buffer_ops.buffer_store(
                        pair[e],
                        rsrc,
                        (lane0 + row * self.c_cols) * 2 + p * 64,
                        cache_modifier=self.store_aux,
                        offset_is_bytes=True,
                    )


class StoreCPerTensorCShuffle:
    """CShuffle output store: same value->global-address mapping as StoreCPerTensor but stages
    each 16-row sub-tile through per-wave LDS, re-reads it N-contiguous, and emits one
    vectorized 128b global store per lane. Assumes BLOCK_N=256."""

    def __init__(
        self,
        A_scale,
        B_scale,
        C,
        c_rows,
        c_cols,
        c_idx_fn,
        n_tiles_a,
        n_tiles_b,
        out_ty,
        c_lds,
        wave_id,
        row_pad=0,
        pipe=False,
        store_aux=0,
        double_buffer=None,
        beta_is_one=False,
    ):
        # ``double_buffer`` is the tensorwise-NT caller's alias for ``pipe`` (staging double-buffer).
        if double_buffer is not None:
            pipe = double_buffer
        self.c_rows = c_rows
        self.c_cols = c_cols
        self.lane_id = fx.thread_idx.x % 64
        self.wave_id = wave_id
        self.c_idx_fn = c_idx_fn
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.out_ty = out_ty
        self.beta_is_one = beta_is_one
        self.out_b = 4 if out_ty is fx.Float32 else 2
        self.Cc = n_tiles_b * 16  # columns in one 16-row shuffle tile
        self.EPL = (16 * self.Cc) // 64  # out_ty elements each lane re-reads (16*Cc rows/cols / 64 lanes)
        # EPL over one 128b store's worth emits back-to-back stores; must be a multiple and fit a row.
        self.elems_per_store = 16 // self.out_b  # elements packed into one 128b vector store
        assert self.EPL % self.elems_per_store == 0 and self.EPL <= self.Cc, (
            f"CShuffle expects EPL a multiple of {self.elems_per_store} within Cc={self.Cc}; got EPL={self.EPL}"
        )
        # The ds_write_b16 staging + 128b re-read aliases LDS banks; row_pad is an opt-in fix.
        # The caller must then size C_lds_shuffle as n_waves*16*(n_tiles_b*16 + row_pad), not
        # just n_tiles_b*16, or this overflows the buffer.
        self.row_stride = self.Cc + row_pad
        self.row_pad = row_pad
        self.wave_lds_elems = 16 * self.row_stride  # per-wave staging (one 16-row tile)
        # pipe=True double-buffers the staging region (parity ti%2) so ti+1's ds_write
        # overlaps ti's ds_read + store; needs 2x LDS (caller sizes C_lds_shuffle 2*_cshuf_n).
        self.pipe = pipe
        # Non-temporal aux immediate for the C store (keeps write-once C out of L2). 0 = default.
        self.store_aux = store_aux
        self.wave_stride = self.wave_lds_elems * (2 if pipe else 1)
        self.c_lds = c_lds
        # C addressed via i64 per-band re-basing (handles OUT_M*OUT_N > 2^31 / >4GB);
        # the final 128b store re-bases at each 16-row sub-tile band (see store()).
        self.c_base = _buffer_ops.extract_base_index(C)
        # A_scale/B_scale None -> scale already folded into the accumulator by the scaled MMA
        # (mxfp8), so the store is plain.
        self.scaled = A_scale is not None
        if self.scaled:
            gSA = fx.rocdl.make_buffer_tensor(A_scale, max_size=False, num_records_bytes=4)
            gSB = fx.rocdl.make_buffer_tensor(B_scale, max_size=False, num_records_bytes=4)
            self.sa_div = fx.logical_divide(gSA, fx.make_layout(1, 1))
            self.sb_div = fx.logical_divide(gSB, fx.make_layout(1, 1))
            self.scale_atom_1 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            self.reg_f32_1 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
        # addr-space 2 (LDS), mirroring G2SLoader.LdsPtr_t. Separate scalar-store
        # (align 2) and vector-read (align 16) pointer types.
        self._store_ptr_t = fx.PointerType.get(out_ty.ir_type, 2, self.out_b)
        self._read_ptr_t = fx.PointerType.get(out_ty.ir_type, 2, 16)

    def _load_scalar(self, div):
        fx.copy(self.scale_atom_1, fx.slice(div, (None, fx.Int32(0))), self.reg_f32_1)
        return Vec(fx.memref_load_vec(self.reg_f32_1))[0]

    def _band(self, base_row, ti, cols_i, rows_i, out_b):
        """Output SRD re-based (i64) at the 16-row band this sub-tile writes."""
        band_row = arith.index_cast(T.index, base_row + ti * 16)
        row_c = arith.minui(band_row, rows_i)
        band_base = self.c_base + row_c * cols_i * arith.index(out_b)
        nrec = arith.minui((rows_i - row_c) * cols_i * arith.index(out_b), arith.index(0x7FFFFFFF))
        band_base_i64 = _readfirstlane_i32(arith.index_cast(T.i64, band_base))
        nrec_pinned = arith.index_cast(T.index, _readfirstlane_i32(arith.index_cast(T.i64, nrec)))
        return _buffer_ops.create_buffer_resource_from_addr(band_base_i64, num_records_bytes=nrec_pinned)

    def _runs(self, base_col):
        """(in-tile column, global column, valid) per 128b run, in store order."""
        row_in = (self.lane_id * self.EPL) // self.Cc
        col0 = (self.lane_id * self.EPL) % self.Cc
        runs = []
        for sub in range_constexpr(self.EPL // self.elems_per_store):
            col_in = col0 + sub * self.elems_per_store
            gcol = base_col + col_in
            runs.append((col_in, gcol, (gcol + fx.Int32(self.elems_per_store)) <= self.c_cols))
        return row_in, runs

    def prefetch(self, base_row, base_col):
        """Issue the beta=1 read-back for every sub-tile up front; ``store`` consumes it.
        One sub-tile owns only EPL//8 runs, far too few to cover HBM latency alone, so all
        of it goes out before the first staging round. Flat order (ti, run)."""
        if not const_expr(self.beta_is_one):
            return None
        cols_i = _as_index(self.c_cols)
        rows_i = _as_index(self.c_rows)
        row_in, runs = self._runs(base_col)
        prev = []
        for ti in range_constexpr(self.n_tiles_a):
            rsrc_i = self._band(base_row, ti, cols_i, rows_i, self.out_b)
            for _col_in, gcol, valid in runs:
                prev.append(
                    Vec(
                        _buffer_ops.buffer_load(
                            rsrc_i,
                            row_in * self.c_cols + gcol,
                            vec_width=self.elems_per_store,
                            dtype=self.out_ty.ir_type,
                            mask=valid,
                        )
                    )
                )
        return prev

    def store(self, c_frag, base_row, base_col, prev=None):
        scale = self._load_scalar(self.sa_div) * self._load_scalar(self.sb_div) if self.scaled else None
        if const_expr(self.beta_is_one) and prev is None:
            prev = self.prefetch(base_row, base_col)
        lds_base = fx.Int32(fx.ptrtoint(self.c_lds.ptr))
        wave_base = self.wave_id * self.wave_stride  # base of this wave's region(s)
        out_b = self.out_b  # element bytes (fp32=4, bf16/fp16=2)
        cols_i = _as_index(self.c_cols)
        rows_i = _as_index(self.c_rows)
        n_runs = self.EPL // self.elems_per_store

        def _write_ti(ti, roff):
            # stage this 16-row sub-tile row-major into the given per-wave LDS region
            for tj in range_constexpr(self.n_tiles_b):
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                lds_col = tj * 16 + self.lane_id % 16
                for i in range_constexpr(4):
                    lds_row = (self.lane_id // 16) * 4 + i
                    e = roff + lds_row * self.row_stride + lds_col
                    val = (vec_f32[i] * scale if self.scaled else vec_f32[i]).to(self.out_ty)
                    ptr = fx.inttoptr(self._store_ptr_t, lds_base + e * out_b)
                    ptr.store(val)

        def _read_store_ti(ti, roff):
            # Re-base output at this 16-row band (i64), re-read N-contiguous (one EPL-col
            # run/lane) + one 128b store at a small in-band i32 offset; band num_records OOB-drops.
            rsrc = self._band(base_row, ti, cols_i, rows_i, out_b)
            row_in, runs = self._runs(base_col)
            for sub, (col_in, gcol, valid) in enumerate(runs):
                lane_e = roff + row_in * self.row_stride + col_in
                rptr = fx.inttoptr(self._read_ptr_t, lds_base + lane_e * out_b)
                vec = fx.make_view(rptr, fx.make_layout(self.elems_per_store, 1)).load()
                if const_expr(self.beta_is_one):
                    # the staged value is already out_ty, so this widen-add-round is the
                    # second rounding; the scalar path (StoreCPerTensor) keeps its single one.
                    vec = (Vec(vec).to(fx.Float32) + prev[ti * n_runs + sub].to(fx.Float32)).to(self.out_ty)
                off = (row_in * self.c_cols + gcol) * out_b  # i32-small within band
                _buffer_ops.buffer_store(
                    vec, rsrc, off, mask=valid, cache_modifier=self.store_aux, offset_is_bytes=True
                )

        if const_expr(self.pipe and self.n_tiles_a > 1):
            # Depth-2 softpipe over ti: prefetch ti+1's ds_write, store ti, drain in WPT
            # steps (lgkmcnt oldest-first) so ti+1's prefetched writes stay in flight.
            WPT = self.n_tiles_b * 4  # ds_write_b16 per ti (n_tiles_b tj * 4 rows)

            def _roff(ti):
                return wave_base + (ti % 2) * self.wave_lds_elems

            _write_ti(0, _roff(0))
            for ti in range_constexpr(self.n_tiles_a):
                if const_expr(ti + 1 < self.n_tiles_a):
                    _write_ti(ti + 1, _roff(ti + 1))
                    S2RLoaderTr._wait_lgkmcnt(WPT)  # ti writes done; keep ti+1's WPT
                    _read_store_ti(ti, _roff(ti))
                    S2RLoaderTr._wait_lgkmcnt(WPT)  # ti read done; region free for ti+2
                else:
                    S2RLoaderTr._wait_lgkmcnt(0)  # last: drain final writes
                    _read_store_ti(ti, _roff(ti))
                    S2RLoaderTr._wait_lgkmcnt(0)
        else:
            for ti in range_constexpr(self.n_tiles_a):
                _write_ti(ti, wave_base)
                S2RLoaderTr._wait_lgkmcnt(0)
                _read_store_ti(ti, wave_base)
                S2RLoaderTr._wait_lgkmcnt(0)  # drain re-read before next ti overwrites LDS


def _a_tail_mask_vec(lane_id, r):
    """Per-lane i32x8 byte-mask zeroing A-fragment bytes whose K-column >= r
    (r in [1,128)). AND-ing it into the A frag drops the K-tail terms (a_k=0)
    so the mfma ignores k>=r regardless of B."""
    col0 = (lane_id // 16) * 16  # runtime, in {0,16,32,48}
    words = []
    for w in range_constexpr(8):
        run_off = 0 if w < 4 else 64
        ww = w if w < 4 else w - 4
        base = col0 + (run_off + 4 * ww)  # K-column of byte 0 of this word
        word = fx.Int32(0)
        for b in range_constexpr(4):
            valid = (base + fx.Int32(b)) < fx.Int32(r)
            cval = 0xFF << (8 * b)
            if cval >= (1 << 31):
                cval -= 1 << 32  # signed two's-complement bit pattern
            word = word + arith.select(valid, fx.Int32(cval), fx.Int32(0))
        words.append(word)
    return Vec.from_elements(words, fx.Int32)


def mask_a_tail(frag_list, lane_id, r):
    """Return A frags with the K-tail (>= r) zeroed; r%128==0 -> unchanged."""
    if r % 128 == 0:
        return frag_list
    mask = _a_tail_mask_vec(lane_id, r % 128)
    return [f & mask for f in frag_list]


def make_value_attrs(waves_per_eu, agpr_alloc, fwg):
    """Kernel value_attrs. agpr_alloc: 0 = compiler default; N>0 = force exactly
    N AGPRs ("N,N"); -N = allow up to N ("0,N")."""
    d = {"rocdl.waves_per_eu": waves_per_eu, "rocdl.flat_work_group_size": fwg}
    if agpr_alloc != 0:
        if agpr_alloc < 0:
            alloc = f"0,{-agpr_alloc}"
        else:
            alloc = f"{agpr_alloc},{agpr_alloc}"
        # gpu.func -> llvm.func lowering drops a bare "passthrough"; the "llvm." prefix carries it over.
        d["llvm.passthrough"] = [
            ["amdgpu-agpr-alloc", alloc],
            ["amdgpu-mfma-vgpr-form", "false"],
        ]
    return d


def asm_mma_do(a, b, c, mode="2", cbsz=0, blgp=0):
    """fp8 16x16x128 MFMA via inline asm, to pin the dst register class. mode "2" (=a,v,v,0):
    accumulator in AGPR, freeing the VGPR file; mode "3" (=v,v,v,0): VGPR in-place (D=C, no
    accvgpr shuffle); mode "1" (=&v,v,v,0): VGPR early-clobber.

    A zero ``c`` is emitted as src2=0: tying it would zero the register with a VALU op, and the
    hazard recognizer cannot see this MFMA to pad the 2 wait states it needs before reading it
    (CDNA4 ISA, sec. 7.6 "Dependency Resolution: Required Independent Instructions", Table 38:
    "Non-DLops VALU Write VGPR" -> "V_MFMA* read VGPR" requires 2 waits)."""

    def _is_zero_fill(v):
        """True when ``v`` is ``Vec.filled(n, 0.0, ...)``: a vector.broadcast of arith.constant 0.0."""
        bcast = v.owner
        if not isinstance(bcast, ir.OpView) or bcast.operation.name != "vector.broadcast":
            return False
        cst = bcast.operands[0].owner
        return (
            isinstance(cst, ir.OpView)
            and cst.operation.name == "arith.constant"
            and ir.FloatAttr(cst.attributes["value"]).value == 0.0
        )

    v4f32 = ir.VectorType.get([4], ir.F32Type.get())
    # cbsz/blgp select srcA/srcB fp8 format (0=E4M3, 1=E5M2).
    mods = f" cbsz:{cbsz} blgp:{blgp}" if (cbsz or blgp) else ""
    if _is_zero_fill(_raw(c)):
        # Untied, so a VGPR dst must be early-clobber to stay off srcA/srcB.
        cons = "=a,v,v" if str(mode) == "2" else "=&v,v,v"
        operands, src2 = [_raw(a), _raw(b)], "0"
    else:
        cons = {"2": "=a,v,v,0", "3": "=v,v,v,0"}.get(str(mode), "=&v,v,v,0")
        operands, src2 = [_raw(a), _raw(b), _raw(c)], "$0"
    op = _llvm.InlineAsmOp(
        res=v4f32,
        operands_=operands,
        asm_string=f"v_mfma_f32_16x16x128_f8f6f4 $0, $1, $2, {src2}{mods}",
        constraints=cons,
        has_side_effects=False,
    )
    return Vec(op.result)


def xcd_remap_pid_u(pid, total_pids, num_xcd):
    """``xcd_remap_pid`` on ids proven non-negative: same bijection with unsigned divides (a mask
    and a shift for pow2 num_xcd, vs a floor-div fixup each); a host-known ``total_pids`` folds
    the slice math away. Kept separate so signed callers' ISA does not change."""
    if num_xcd <= 1:
        return pid
    xcd = umod(pid, num_xcd)
    local = udiv(pid, num_xcd)
    if isinstance(total_pids, int):
        per_xcd, rem = total_pids // num_xcd, total_pids % num_xcd
        if rem == 0:
            return xcd * per_xcd + local
    else:
        per_xcd = udiv(total_pids, num_xcd)  # floor
        rem = total_pids - per_xcd * num_xcd
    offset = xcd * per_xcd + ArithValue(arith.minui(_u32(xcd), _u32(rem)))
    return offset + local


def _packed_ds_read_tr_offsets(base_ptr, byte_offsets, vmcnt_hint=None):
    """Pack the ds_read_b64_tr_b8 reads onto ONE shared base-ptr VGPR, each at a
    compile-time immediate byte offset (1 addr VGPR instead of N avoids an
    address-register spill). Reads are async (complete on lgkmcnt); the caller
    must drain lgkmcnt before the consuming mfma. Returns one v2i32 per offset."""
    N = len(byte_offsets)
    v2i32 = ir.VectorType.get([2], ir.IntegerType.get_signless(32))
    struct_t = _llvm.StructType.get_literal([v2i32] * N)
    lines = []
    if vmcnt_hint is not None and vmcnt_hint >= 0:
        lines.append(f"s_waitcnt vmcnt({vmcnt_hint})")
    for k in range(N):
        # ${N} is the single shared input ptr (after N outputs $0..$N-1).
        lines.append(f"ds_read_b64_tr_b8 ${k}, ${N} offset:{byte_offsets[k]}")
    asm = "\n".join(lines)
    constraints = ",".join(["=&v"] * N + ["v"] + ["~{memory}"])
    asm_op = _llvm.InlineAsmOp(
        res=struct_t,
        operands_=[_raw(base_ptr)],
        asm_string=asm,
        constraints=constraints,
        has_side_effects=True,
    )
    return [_llvm.extractvalue(v2i32, asm_op.result, [k]) for k in range(N)]


def compute_global_swizzle_nn(lane_id, wave_id, N_out, n_rounds, width=128, wswz=False):
    """Per-lane global-load offsets for NN B [K_inner, N_out] row-major, via
    swizzle_128(k_row, n_col, width) over the flat [K, N] byte view. `width` must equal
    the destination buffer's LDS column span (e.g. LDS_BLOCK_N) or reads overlap.
    chunks=width//16 lanes cooperate per K-row, the remaining 64/chunks lanes per wave span
    distinct K-rows."""
    offsets = []
    n_waves = fx.block_dim.x // 64
    chunks = width // 16
    rows_per_wave = 64 // chunks
    for r in range_constexpr(n_rounds):
        k_row = lane_id // chunks + wave_id * rows_per_wave + r * (n_waves * rows_per_wave)
        n_col = (lane_id % chunks) * 16
        rs, cs = swizzle_128(k_row, n_col, width=width)
        if wswz:
            # Matching write for the read-side j_chunk^(W<<1) bank-spread swizzle:
            # XOR (wave_id<<1) into the column chunk so it lands where the read looks.
            cs = cs ^ (((wave_id << 1) & (chunks - 1)) * 16)
        offsets.append(rs * N_out + cs)
    return offsets


class S2RLoaderTr:
    """LDS -> mfma operand wave-coop transpose load via ds_read_b64_tr_b8. Serves K-major fp8
    operands (NN B, TN A and B, whose mfma operand byte layouts are identical); the operand is
    selected by tile_stride and the WG wave count n_waves. See _ptr_off for the map."""

    _K_BASE = (0, 8, 64, 72)

    def __init__(
        self,
        wave_idx,
        n_tiles,
        tile_stride,
        inline_asm=False,
        vmcnt_hint=2,
        chunk_stride=1024,
        n_waves=8,
        width=128,
        wswz=False,
    ):
        """wave_idx: this wave's index along the transposed coord; tile_stride: per-wave
        coverage; chunk_stride must match the G2S writer. inline_asm issues opaque-asm reads
        (caller drains via vmcnt_hint). width: LDS column span, MUST match compute_global_swizzle_nn."""
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles
        self.tile_stride = tile_stride
        self.lane_id = fx.thread_idx.x % 64
        self.inline_asm = inline_asm
        self.vmcnt_hint = vmcnt_hint
        self.chunk_stride = chunk_stride
        self.n_waves = n_waves
        self.round_stride = n_waves * chunk_stride
        self.width = width
        self.wswz = wswz  # wave bank-swizzle (j_chunk^(W<<1)); scoped to 2-pool@1024

    def _ptr_off(self, c, tile_i, I, L_in_sg):
        # rows_per_wave = 64/chunks must match compute_global_swizzle_nn's own
        # rows_per_wave (the write side's local K-row count per wave per round).
        chunks = self.width // 16
        rows_per_wave = 64 // chunks
        KW = self.n_waves * rows_per_wave
        K_log = I * 16 + S2RLoaderTr._K_BASE[c] + (L_in_sg // 2)
        r_step = K_log // KW
        W = (K_log % KW) // rows_per_wave
        K_local_row = K_log % rows_per_wave
        # swz_K reproduces swizzle_128's own key over this buffer's chunk count.
        swz_K = lds_row_swizzle(K_log, chunks) * 16
        coord_start = self.wave_idx * self.tile_stride + tile_i * 16
        j_chunk = (coord_start // 16) ^ (swz_K // 16)
        if self.wswz:
            # XOR (W<<1) into j_chunk (address shift W*32), matching the write side's
            # compute_global_swizzle_nn(wswz=True): no LDS bank conflicts at chunk_stride=1024.
            j_chunk = j_chunk ^ ((W << 1) & (chunks - 1))
        return (
            W * self.chunk_stride
            + r_step * self.round_stride
            + K_local_row * self.width
            + j_chunk * 16
            + (L_in_sg % 2) * 8
        )

    def _issue_one(self, lds_src, tile_i, base_off=None, vmcnt=None):
        """Issue the 4 ds_read_b64_tr_b8 of one tile (no drain, no assemble).
        Returns the 4 raw v2i32 Vec. vmcnt overrides the instance g2s drain hint."""
        tr_type = Vec.make_type(2, fx.Int32)
        base_i32 = fx.Int32(fx.ptrtoint(lds_src.ptr))
        if base_off is not None:  # runtime LDS-stage byte offset (double-buffer parity)
            base_i32 = base_i32 + base_off
        I = self.lane_id // 16
        L_in_sg = self.lane_id % 16
        RS = self.round_stride  # c0->c2 / c1->c3 jump (one K-sub-round)
        if self.inline_asm:
            p0 = _lds_ptr_from_i32(base_i32 + fx.Int32(self._ptr_off(0, tile_i, I, L_in_sg)))
            p1 = _lds_ptr_from_i32(base_i32 + fx.Int32(self._ptr_off(1, tile_i, I, L_in_sg)))
            _vm = self.vmcnt_hint if vmcnt is None else vmcnt
            r02 = _packed_ds_read_tr_offsets(p0, [0, RS], vmcnt_hint=_vm)
            r13 = _packed_ds_read_tr_offsets(p1, [0, RS], vmcnt_hint=None)
            # r02 = [c0, c2], r13 = [c1, c3] -> caller assembles as c0,c1,c2,c3
            return [Vec(r02[0]), Vec(r13[0]), Vec(r02[1]), Vec(r13[1])]
        return [
            Vec(
                rocdl.ds_read_tr8_b64(
                    tr_type,
                    _lds_ptr_from_i32(base_i32 + fx.Int32(self._ptr_off(c, tile_i, I, L_in_sg))),
                ).result
            )
            for c in range_constexpr(4)
        ]

    @staticmethod
    def _assemble(calls):
        # Concat 4 x v2i32 -> v8i32 = mfma operand bytes 0..31 for this lane.
        v4_lo = calls[0].shuffle(calls[1], [0, 1, 2, 3])
        v4_hi = calls[2].shuffle(calls[3], [0, 1, 2, 3])
        return v4_lo.shuffle(v4_hi, list(range(8)))

    @staticmethod
    def _wait_lgkmcnt(n):
        _llvm.inline_asm(
            res=None,
            operands_=[],
            asm_string=f"s_waitcnt lgkmcnt({n})",
            constraints="",
            has_side_effects=True,
        )

    def load(self, lds_src, preshuffled=False, drain=True, base_off=None, vmcnt=None):
        """Return all n_tiles operand frags. Inline-asm path issues every tile's
        async reads then one trailing lgkmcnt(0) before the consuming mfma;
        drain=False skips it when a later drain covers these reads. The intrinsic
        path lets the backend insert the wait. base_off = runtime LDS-stage byte
        offset (double-buffer parity). vmcnt overrides the instance g2s drain hint
        for this call (-1 = none, when a caller-side rendezvous already covers it)."""
        assert not preshuffled, "S2RLoaderTr does not support preshuffled"
        if self.inline_asm:
            all_calls = [self._issue_one(lds_src, t, base_off, vmcnt) for t in range_constexpr(self.n_tiles)]
            if drain:
                self._wait_lgkmcnt(0)
            return [self._assemble(c) for c in all_calls]
        return [self._assemble(self._issue_one(lds_src, t, base_off)) for t in range_constexpr(self.n_tiles)]

    def base_addr(self, lds_src):
        """Per-lane LDS address pairs [[p0,p1]]*n_tiles for the whole-loop transpose reads. The
        K-sub-round jump RS = (width//16)*chunk_stride is this loader's own, since two operands fed
        from different column spans need one RS each. p0/p1 are not tile-strided (j_chunk XOR)."""
        base = fx.Int32(fx.ptrtoint(lds_src.ptr))
        I = self.lane_id // 16
        L_in_sg = self.lane_id % 16
        out = []
        for t in range_constexpr(self.n_tiles):
            p0 = base + fx.Int32(self._ptr_off(0, t, I, L_in_sg))
            p1 = base + fx.Int32(self._ptr_off(1, t, I, L_in_sg))
            out.append([p0, p1])
        return out


def make_row_band_resource(c_base, base_row, c_rows, c_cols, elem_bytes, span_rows=None):
    """Buffer resource re-based at this workgroup's row band [base_row, c_rows) in 64-bit index
    arith, so a 32-bit offset only spans the band (handles M*N > 2^31). base/num_records are
    pinned to SGPRs via ``_readfirstlane_i32`` to stop the SRD waterfalling every buffer_store.

    ``span_rows`` clips num_records to the rows the caller actually writes. The bound is the
    same either way, but it puts a known ceiling on the in-range offsets, which is what lets
    a caller drop a lane by sending its offset past that ceiling instead of masking."""
    elem = arith.index(elem_bytes)
    cols_i = _as_index(c_cols)
    row_i = _as_index(base_row)
    rows_i = _as_index(c_rows)
    row_c = arith.minui(row_i, rows_i)
    band_base = c_base + row_c * cols_i * elem
    # cap at 0x7FFFFFFF so a masked-out buffer_store (voffset=0x7FFFFFFF) is always OOB
    _live = rows_i - row_c
    if span_rows is not None:
        _live = arith.minui(_live, arith.index(span_rows))
    nrec = arith.minui(_live * cols_i * elem, arith.index(0x7FFFFFFF))
    band_base_i64 = _readfirstlane_i32(arith.index_cast(T.i64, band_base))
    nrec_pinned = arith.index_cast(T.index, _readfirstlane_i32(arith.index_cast(T.i64, nrec)))
    return _buffer_ops.create_buffer_resource_from_addr(band_base_i64, num_records_bytes=nrec_pinned)
