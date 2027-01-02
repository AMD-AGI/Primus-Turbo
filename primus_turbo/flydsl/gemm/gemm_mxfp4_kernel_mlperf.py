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

"""4-wave MXFP4 dense NT GEMM (per-32-K E8M0 block scaling) for AMD CDNA4 (gfx950).
A [M, K] fp4 (packed 2/byte), B [N, K] fp4, C = a @ b^T. One wave per SIMD lets the
256-AGPR file hold the N-sliced accumulator; swizzle/depth/epilogue are autotuned."""

import inspect
import math

import torch

# isort: off
from primus_turbo.flydsl.utils.gemm_epilogue_helper_mlperf import (
    DGLU_BAND_ROWS,
    DGLU_CO_BANDS,
    LDS_WORDS_PER_WAVE,
    MXFP4DualQuantStore,
    MXFP4DualQuantStoreDglu,
    StoreCdSwiGLUQuadQuant,
    StoreCSwiGLU,
    StoreCSwiGLUQuant,
)
from primus_turbo.flydsl.utils.gemm_helper import (
    _MXFP4_PRESHUF_BLK,  # noqa: F401 -- re-exported to grouped_gemm_mxfp4_kernel
    _MXFP4_PRESHUF_FO,
    _MXFP4_PRESHUF_ND,
    _MXFP4_PRESHUF_NG,
    _mxfp4_preshuf_geom,
    g2s_lds_imm,
    G2SLoader,
    make_fp8_rebased_tensor_and_srd,
    make_row_band_resource,
    resolve_accum_out,
    run_compiled,
    umax,
    umin,
    xcd_remap_pid_u,
)
from primus_turbo.flydsl.autotune import Compile, Op, Race, Reference, Refine
from primus_turbo.flydsl.autotune.engine import Entry
from primus_turbo.flydsl.autotune.policies import NoArgs, Point, Synthetic
from primus_turbo.flydsl.autotune.race import staged
from primus_turbo.flydsl.utils.prims import _lds_barrier, ceildiv, ceildiv_pow2, udiv, umod
from primus_turbo.flydsl.utils import buffer_ops
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr import math as fm
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

# isort: on

# The race's compile and the entries' are one compile per geometry.
_ONCE = Compile(once=True)

# `nt` aux bit for a memory op whose line dies with the op: spending L2 on it only evicts
# the A/B band the swizzle placed there.
_NT_AUX = 2


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


# ── Device-side scale + fragment loaders / geometry ──────────────────────────


class ScaleS2RPacked:
    """Packed-scale buffer resource (one dword per (region, k) holding n_tiles E8M0,
    byte t = tile t). The production kernel uses only ``.rsrc`` (sized to cover the
    lane-contiguous scale tensor); the VGPR-direct loads address it from the asm."""

    def __init__(self, sp_tensor, dim, K, n_tiles):
        group_span = 16 * n_tiles
        nbytes = (dim // group_span) * (K // 128) * 64 * 4  # int32 records, 1/lane
        self.rsrc = buffer_ops.create_buffer_resource(sp_tensor, max_size=False, num_records_bytes=nbytes)


def _swz_fwd(c, d=0):
    """LDS bank-swizzle (bijection): rotate each block's rows so one ds_read spreads
    across all bank-groups, avoiding conflicts. ``d`` offsets the rotation so two
    parity-split regions read in the same ds_read stay on disjoint bank-groups."""
    ph = c // 8
    return ph * 8 + (c % 8 + ph + d) % 8


# Wave-major G2S.  With the LDS blocks of one wave laid out contiguously, consecutive
# steps of a stream are one 1024B block apart, so the step fits the MUBUF 12-bit
# immediate and only one ``s_add_u32 m0`` per 4KB window is needed instead of one per
# load.  On gfx950 that immediate lands on the LDS address AND on the memory address,
# so the gmem voffset is pre-subtracted by it -- and must stay non-negative, which is
# what ``fp4_g2s_wm_win`` bounds.
G2S_CHUNK = 1024  # bytes one g2s step writes per wave (64 lanes x 16B)


def fp4_g2s_wm_win(min_rows, row_bytes, n_steps, min_extra=0, chunk=G2S_CHUNK):
    """Largest M0 window (in g2s steps) whose 12-bit immediates never exceed the step's
    smallest source byte offset -- the buffer voffset is pre-subtracted by that immediate
    and must stay non-negative. ``min_rows[r]`` is the lowest source row any lane/wave
    reaches at step ``r``, ``row_bytes`` a lower bound on the source row stride, and
    ``min_extra`` the smallest constant the caller adds on top (a skew may be negative)."""
    for w in (4, 2, 1):
        if n_steps % w or (w - 1) * chunk > 4095:
            continue
        # A step with a zero immediate keeps the offset it already had, so it constrains nothing.
        if all(min_rows[r] * row_bytes + min_extra >= (r % w) * chunk for r in range(n_steps) if r % w):
            return w
    return 1


def _fp4_wm_min_rows(n_steps, rows_per_step, ilv, n_waves=4):
    """Per-step lowest source row of the wave-major plain (non parity-split) layout."""
    out = []
    for r in range(n_steps):
        rows = []
        for w in range(n_waves):
            for ph in range(rows_per_step):
                row = ph + (w * n_steps + r) * rows_per_step
                if ilv:
                    q = row % 64
                    row = (row // 64) * 64 + ilv * (q % 16) + q // 16
                rows.append(row)
        out.append(min(rows))
    return out


def _fp4_wm_min_rows_split(n_steps, ilv, n_waves=4):
    """Per-step lowest source region row of the wave-major parity-split layout."""
    out = []
    for r in range(n_steps):
        rows = []
        for w in range(n_waves):
            blk = w * n_steps + r
            for ph in range(8):
                u = (blk // 4) * 32 + (ph + (blk % 2) * 8) * 2 + (blk % 4) // 2 if ilv else ph + blk * 8
                rows.append(u)
        out.append(min(rows))
    return out


def _fp4_g2s_row(ph, wave_id, r, n_steps, rows_per_step, n_waves, wave_major):
    """LDS row a g2s step writes. Step-major interleaves the waves inside one whole-WG
    step; wave-major gives each wave a contiguous run of rows. Both keep
    ``row % rows_per_step == ph``, so the bank swizzle and the LDS image are the same."""
    if wave_major:
        return ph + wave_id * (n_steps * rows_per_step) + r * rows_per_step
    return ph + wave_id * rows_per_step + r * (n_waves * rows_per_step)


def fp4_g2s_min_row(n_steps, rows_per_step, n_waves, r, ilv, wave_major):
    """Smallest SOURCE row step ``r`` reads, over every lane of every wave -- the headroom
    the immediate-offset fill has for pre-subtracting its immediate from the gmem offsets."""
    return min(
        _fp4_g2s_src(_fp4_g2s_row(ph, w, r, n_steps, rows_per_step, n_waves, wave_major), ilv)
        for w in range(n_waves)
        for ph in range(rows_per_step)
    )


def _fp4_g2s_src(row, ilv):
    if not ilv:
        return row
    q = row % 64 if isinstance(row, int) else umod(row, 64)
    if isinstance(row, int):
        return (row // 64) * 64 + ilv * (q % 16) + q // 16
    return udiv(row, 64) * 64 + ilv * umod(q, 16) + udiv(q, 16)


def fp4_g2s_offsets(
    lane_id, wave_id, K, n_steps, bytes_per_row, swizzle=False, ilv=0, wm=0, lds_step=0, lds_grp=0
):
    """Per-lane gmem byte offsets for fp4 G2S into identity LDS slots (S2R reads back
    at the same address). ``swizzle`` pre-applies the inverse bank-swizzle; ``ilv``
    column-interleaves source rows so a lane owns adjacent columns, LDS image intact.

    Two wave-major fills lay the rows out the same way and differ only in where the
    pre-subtracted immediate is restored: ``wm`` (steps per M0 window; the grouped
    kernel's) takes it off in fixed 1024 B chunks, ``lds_step``/``lds_grp`` (the dense
    kernel's) take off ``g2s_lds_imm``. A caller uses one or neither."""
    n_waves = udiv(fx.block_dim.x, 64)
    lpr = bytes_per_row // 16  # lanes per row
    rows_per_step = 64 // lpr
    assert not ilv or (bytes_per_row == 128 and ilv == 4)
    # row % rows_per_step must stay == ph under either layout, or the swizzle moves.
    assert not (wm and lds_step), "wm and lds_step each restore the same immediate"
    assert not wm or (lpr == rows_per_step and n_steps % wm == 0)
    assert not lds_step or lds_step == rows_per_step * bytes_per_row
    offs = []
    for r in range_constexpr(n_steps):
        ph = udiv(lane_id, lpr)  # physical row slot in this lane's LDS block
        row = _fp4_g2s_row(ph, wave_id, r, n_steps, rows_per_step, n_waves, bool(wm or lds_step))
        chunk = umod(umod(lane_id, lpr) + lpr - umod(row, lpr), lpr) if swizzle else umod(lane_id, lpr)
        off = _fp4_g2s_src(row, ilv) * (K // 2) + chunk * 16
        imm = (r % wm) * G2S_CHUNK if wm else g2s_lds_imm(r, lds_step, lds_grp)
        offs.append(off - imm if imm else off)
    return offs


def fp4_g2s_offsets_split(lane_id, wave_id, K, n_steps, row_par, shift, ilv=0, wm=0):
    """Per-lane gmem byte offsets for ONE parity region of the split fp4 G2S: a region
    holds alternate operand rows so a whole request stays inside one cache line. ``ilv``
    column-interleaves across both regions so a lane owns adjacent output columns.
    ``wm`` (steps per M0 window) selects the wave-major layout and pre-subtracts the
    immediate the asm then puts on the load."""
    n_waves = udiv(fx.block_dim.x, 64)
    assert not wm or n_steps % wm == 0
    offs = []
    for r in range_constexpr(n_steps):
        ph = udiv(lane_id, 8)  # physical row slot in this lane's 1024B block
        if wm:
            blk = wave_id * n_steps + r  # LDS 1024B block this step fills
            u = (
                udiv(blk, 4) * 32 + (ph + umod(blk, 2) * 8) * 2 + udiv(umod(blk, 4), 2)
                if ilv
                else ph + blk * 8
            )
        elif ilv:
            u = r * (n_waves * 8) + (ph + umod(wave_id, 2) * 8) * 2 + udiv(wave_id, 2)
        else:
            u = ph + wave_id * 8 + r * (n_waves * 8)  # region row
        k = umod(umod(lane_id, 8) + 8 - ph, 8)  # physical 16B slot -> logical chunk
        off = (u * 2 + row_par) * (K // 2) + k * 16 + shift
        offs.append(off - (r % wm) * G2S_CHUNK if wm else off)
    return offs


class S2RLoaderFp4Split:
    """LDS->reg fp4 fragment loader for the parity-split cache-line-aligned layout so no
    g2s crosses a cache-line boundary or reads a buffer being refilled. ``skew``/``f_base``
    drive the odd-phase rotating ring; ``ilv`` column-interleaves across both regions."""

    def __init__(self, wave_idx, n_tiles, n_rows, par, skew, ilv=0):
        self.lane16 = fx.thread_idx.x % 16
        self.g = (fx.thread_idx.x % 64) // 16
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles
        self.slot = (n_rows // 2) * 128  # bytes per ring slot (one region)
        self.par = par  # 128B phase of tile row 0
        self.skew = skew
        self.ilv = ilv
        assert not ilv or ilv == n_tiles

    def _phys(self, lds, u, k, slot_off):
        off = u * 128 + ((k + u % 8) % 8) * 16 + slot_off
        i8 = fx.recast_iter(fx.Uint8, fx.add_offset(lds.ptr, fx.make_int_tuple(off)))
        return fx.ptrtoint(i8)

    def _row(self):
        return self.wave_idx * (self.n_tiles * 16) + self.lane16

    def _pair(self, lds_e, lds_o, u, buf, s):
        ae = self._phys(lds_e, u, s * 4 + self.g, buf * self.slot)
        if const_expr(self.skew):
            ko = (4 + self.g) if s == 0 else self.g  # top of line c, bottom of line c+1
            ao = self._phys(lds_o, u, ko, 0)
        else:
            ao = self._phys(lds_o, u, s * 4 + self.g, buf * self.slot)
        return ae, ao

    def f_base(self, lds_e, lds_o, buf, s):
        """Per-lane LDS read address for ring slot ``buf``, 128-K sub-step ``s``."""
        ae, ao = self._pair(lds_e, lds_o, self._row() // 2, buf, s)
        return arith.select((self._row() + self.par) % 2 == fx.Int32(1), ao, ae)

    def f_base_ilv(self, lds_e, lds_o, buf, s):
        """Both regions' addresses, for the column-interleaved fragment. The lane reads
        region rows wave*ntb*8 + lane%16 (+ tile_stride per tile PAIR) of each region."""
        u = self.wave_idx * (self.n_tiles * 8) + self.lane16
        return self._pair(lds_e, lds_o, u, buf, s)

    def q_unit(self):
        """Odd-ring slot stride for this lane (0 on even-phase rows)."""
        if const_expr(bool(self.ilv)):
            return fx.Int32(self.slot)  # interleaved: every lane reads the odd region
        odd = (self._row() + self.par) % 2 == fx.Int32(1)
        return arith.select(odd, fx.Int32(self.slot), fx.Int32(0))

    @property
    def tile_stride(self):
        return (self.n_tiles * 4 if self.ilv else 8) * 128


def grouped_xcd_pid(pid, c_m, c_n, BLOCK_M, BLOCK_N, group_m=4, num_xcds=8, group_n=0, n_pids=None):
    """block_idx -> (block_m, block_n) with an XCD-aware remap and GROUP_M tiling for L2
    locality; ``group_n`` adds an N-band swizzle. The remap must stay a bijection -- a
    collision silently drops a tile. Every term is non-negative, so the divides are unsigned."""
    num_pid_m = n_pids[0] if n_pids else ceildiv_pow2(c_m, BLOCK_M)
    num_pid_n = n_pids[1] if n_pids else ceildiv_pow2(c_n, BLOCK_N)
    total = num_pid_m * num_pid_n
    pid_r = xcd_remap_pid_u(pid, total, num_xcds)

    local, nbase, bw = pid_r, None, num_pid_n
    if group_n and group_n > 0:
        if isinstance(num_pid_n, int) and num_pid_n % group_n == 0:
            band_tiles = num_pid_m * group_n
            local, nbase, bw = umod(pid_r, band_tiles), udiv(pid_r, band_tiles) * group_n, group_n
        else:
            num_pid_m = fx.Int32(num_pid_m) if isinstance(num_pid_m, int) else num_pid_m
            num_pid_n = fx.Int32(num_pid_n) if isinstance(num_pid_n, int) else num_pid_n
            band_tiles = num_pid_m * group_n  # tiles in one full band
            n_full_bands = udiv(num_pid_n, group_n)
            full_region = n_full_bands * band_tiles  # pids covered by full bands
            in_full = pid_r < full_region
            rem = num_pid_n - n_full_bands * group_n
            local = arith.select(in_full, umod(pid_r, band_tiles), pid_r - full_region)
            nbase = arith.select(in_full, udiv(pid_r, band_tiles) * group_n, n_full_bands * group_n)
            bw = arith.select(in_full, fx.Int32(group_n), umax(rem, 1))  # umax avoids /0 when dead

    num_in_group = group_m * bw
    group_id = udiv(local, num_in_group)
    first_m = group_id * group_m
    inner = umod(local, num_in_group)
    gsz = (
        group_m
        if isinstance(num_pid_m, int) and num_pid_m % group_m == 0
        else umin(num_pid_m - first_m, group_m)
    )
    bm, bn = first_m + umod(inner, gsz), udiv(inner, gsz)
    return bm, bn if nbase is None else nbase + bn


class S2RLoaderFp4:
    """LDS->reg fp4 fragment loader (identity LDS, bytes_per_row K-iter rows).

    A K-iter spans n_sub == BLOCK_K/128 128-K sub-blocks; each sub-block is one
    16x16x128 MFMA. The production whole-loop reads via ``base_addr`` (one address
    reg per region + a ds_read offset immediate)."""

    def __init__(self, wave_idx, n_tiles, row_stride, swizzle=False):
        self.lane16 = fx.thread_idx.x % 16
        self.g = (fx.thread_idx.x % 64) // 16
        self.wave_idx = wave_idx
        self.n_tiles = n_tiles
        self.row_stride = row_stride
        self.swizzle = swizzle

    def base_addr(self, lds_src, s=0):
        """Single base LDS address (tile 0, sub-block s). Per-tile fragments are at
        base + i*tile_stride -> the asm uses ONE address reg per region + a ds_read
        offset immediate."""
        off_nat = (self.wave_idx * (self.n_tiles * 16) + self.lane16) * self.row_stride + s * 64 + self.g * 16
        if const_expr(self.swizzle):  # tile i = base + i*tile_stride stays swz-correct
            cib = (off_nat % 1024) // 16  # (tile_stride is a 1024-multiple -> %1024 const)
            off = (off_nat // 1024) * 1024 + _swz_fwd(cib) * 16
        else:
            off = off_nat
        i8_iter = fx.recast_iter(fx.Uint8, fx.add_offset(lds_src.ptr, fx.make_int_tuple(off)))
        return fx.ptrtoint(i8_iter)

    @property
    def tile_stride(self):
        return 16 * self.row_stride


class StoreCPlain:
    """Plain FP32 accumulator -> BF16/FP16 store (scales folded in MMA), using an
    OOB-index redirect for the column-edge mask to avoid per-store EXEC save/restore.
    ``out_ty`` fp16 forces the narrow path; ``ilv`` maps a lane to adjacent columns."""

    def __init__(
        self,
        C,
        c_rows,
        c_cols,
        c_idx_fn,
        n_tiles_a,
        n_tiles_b,
        out_ty=None,
        ilv=0,
        beta_is_one=False,
        store_aux=0,
    ):
        assert not ilv or ilv == n_tiles_b
        self.store_aux = store_aux  # `nt` keeps a write-once C from evicting the A/B band
        self.c_rows = c_rows
        self.c_cols = c_cols
        self.lane_id = fx.thread_idx.x % 64
        self.c_idx_fn = c_idx_fn
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.ilv = ilv
        self.out_ty = out_ty if out_ty is not None else fx.BFloat16
        self.beta_is_one = beta_is_one
        # int64 byte base: the store re-bases per row band (make_row_band_resource) so a
        # C whose flat rows*cols exceeds 2^31 (large-G wgrad grad_b [G,N,K]) addresses
        # correctly. Pass C as 2D so its shape packs within int32.
        self.c_base = buffer_ops.extract_base_index(C)

    def _span_grid(self, n_valid):
        """Is ``n_valid`` known to fall on the 16*n_tiles_b column grid one store call
        spans? Only a compile-time value can be checked; a runtime one is the caller's
        promise (testing it here would branch on a traced value)."""
        return n_valid % (16 * self.n_tiles_b) == 0 if isinstance(n_valid, int) else True

    def store(self, c_frag, base_row, base_col, n_valid=None, tis=None):
        # n_valid drops whole column spans via the band SRD, exact only on the 16*n_tiles_b grid.
        c_rows = self.c_rows
        if n_valid is not None and self._span_grid(n_valid):
            c_rows = arith.select(base_col < fx.Int32(n_valid), c_rows, base_row)
            n_valid = None
        rsrc = make_row_band_resource(self.c_base, base_row, c_rows, self.c_cols, 2)
        if n_valid is None and const_expr(not self.beta_is_one):
            # Fast path writes only; beta=1 needs the read-back, so it falls through below.
            self._store_rowaddr(c_frag, base_col, rsrc, tis=tis)
            return
        assert tis is None, "a row-block subset is only wired for the unmasked write path"
        if n_valid is None and const_expr(bool(self.ilv)):
            self._accum_rowaddr(c_frag, base_col, rsrc)
            return
        # beta=1 issues every read-back before the first store so the loads pipeline.
        addrs = []
        for ti in range_constexpr(self.n_tiles_a):
            row_local = ti * 16 + (self.lane_id // 16) * 4  # relative to base_row
            for tj in range_constexpr(self.n_tiles_b):
                col = base_col + self._col(tj)
                col_valid = (col < fx.Int32(n_valid)) if n_valid is not None else None
                for i in range_constexpr(4):
                    addrs.append(((row_local + i) * self.c_cols + col, col_valid))
        prev = []
        if const_expr(self.beta_is_one):
            prev = [
                buffer_ops.buffer_load(rsrc, off_e, vec_width=1, dtype=self.out_ty.ir_type, mask=valid)
                for off_e, valid in addrs
            ]
        n = 0
        for ti in range_constexpr(self.n_tiles_a):
            for tj in range_constexpr(self.n_tiles_b):
                vec_f32 = Vec(c_frag[self.c_idx_fn(ti, tj)])
                for i in range_constexpr(4):
                    off_e, col_valid = addrs[n]
                    val = vec_f32[i]
                    if const_expr(self.beta_is_one):
                        val = val + self.out_ty(prev[n]).to(fx.Float32)  # add in f32: one rounding
                    val = val.to(self.out_ty)
                    buffer_ops.buffer_store(
                        val,
                        rsrc,
                        off_e * 2,
                        mask=col_valid,
                        cache_modifier=self.store_aux,
                        offset_is_bytes=True,
                    )
                    n += 1

    def _pack_pair(self, x0, x1):
        if const_expr(self.out_ty is fx.Float16):
            halves = Vec.from_elements([x0.to(fx.Float16), x1.to(fx.Float16)], fx.Float16)
            return halves.bitcast(fx.Int32)[0]
        return rocdl.cvt_pk_bf16_f32(x0, x1)

    def _col(self, tj):
        """Column of N sub-block ``tj`` for this lane, relative to the wave's column base."""
        if const_expr(bool(self.ilv)):
            return self.ilv * (self.lane_id % 16) + tj
        return tj * 16 + self.lane_id % 16

    def fused_operands(self, base_row, base_col_l, base_col_r, n_valid=None):
        """SRDs + per-lane voffset for a C store emitted INSIDE the whole-loop asm,
        addressed like ``_store_rowaddr`` (one address per row/lane). Both halves share
        the row band and differ only in num_records dropping an all-padding R half."""
        rsrc = []
        for col in (base_col_l, base_col_r):
            rows = self.c_rows
            if n_valid is not None:
                assert self._span_grid(n_valid), "fused store needs n_valid on the sub-block grid"
                rows = arith.select(col < fx.Int32(n_valid), rows, base_row)
            rsrc.append(make_row_band_resource(self.c_base, base_row, rows, self.c_cols, 2))
        row_b = self.c_cols * fx.Int32(2)
        voff = (base_col_l + self._col(0)) * fx.Int32(2) + (self.lane_id // 16) * (row_b * fx.Int32(4))
        return rsrc[0], rsrc[1], voff, rocdl.readfirstlane(T.i32, row_b)

    def _accum_rowaddr(self, c_frag, base_col, rsrc):
        """beta=1 under the interleave: a lane's n-fragments are adjacent columns, so each
        (row, lane) reads its C back and writes the sum as one ilv-wide vector (dwordx2 for
        bf16) instead of one 2-byte access per element. The add stays in f32: one rounding."""
        row_e = (self.lane_id // 16) * (self.c_cols * fx.Int32(4))
        base_e = base_col + self._col(0) + row_e
        rows = [(ti, i) for ti in range_constexpr(self.n_tiles_a) for i in range_constexpr(4)]

        def _off_e(ti, i):
            return base_e + self.c_cols * fx.Int32(ti * 16 + i)

        prev = [
            Vec(buffer_ops.buffer_load(rsrc, _off_e(ti, i), vec_width=self.ilv, dtype=self.out_ty.ir_type))
            for ti, i in rows
        ]
        for n, (ti, i) in enumerate(rows):
            p = prev[n].to(fx.Float32)
            s = [Vec(c_frag[self.c_idx_fn(ti, tj)])[i] + p[tj] for tj in range_constexpr(self.ilv)]
            packed = [self._pack_pair(s[2 * j], s[2 * j + 1]) for j in range_constexpr(self.ilv // 2)]
            buffer_ops.buffer_store(
                Vec.from_elements(packed, fx.Int32).bitcast(self.out_ty),
                rsrc,
                _off_e(ti, i) * 2,
                cache_modifier=self.store_aux,
                offset_is_bytes=True,
            )

    def _store_rowaddr(self, c_frag, base_col, rsrc, tis=None):
        """Unmasked store: ONE address per (row, lane) shared by the row's N sub-blocks,
        which ride the store's offset immediate so the per-store address VALU disappears.
        Rows past c_rows still OOB-drop through the band SRD's num_records."""
        row_b = self.c_cols * fx.Int32(2)  # C row stride in bytes
        base = (base_col + self._col(0)) * fx.Int32(2) + (self.lane_id // 16) * (row_b * fx.Int32(4))
        step = 2 if self.ilv else 32  # interleaved: sub-blocks are adjacent columns
        for ti in tis if tis is not None else range_constexpr(self.n_tiles_a):
            for i in range_constexpr(4):
                off = base + row_b * fx.Int32(ti * 16 + i)
                for tj in range_constexpr(self.n_tiles_b):
                    val = Vec(c_frag[self.c_idx_fn(ti, tj)])[i].to(self.out_ty)
                    buffer_ops.buffer_store(
                        val,
                        rsrc,
                        off if tj == 0 else off + tj * step,
                        cache_modifier=self.store_aux,
                        offset_is_bytes=True,
                    )

    @staticmethod
    def _permlane16_swap(a_i32, b_i32):
        """v_permlane16_swap_b32 a, b -- swap 16-lane row-groups between two regs
        (both read+written, in place). Returns (a', b'). Row-group map:
            a'[rg0]=a[rg0] a'[rg1]=b[rg0] a'[rg2]=a[rg2] a'[rg3]=b[rg2]
            b'[rg0]=a[rg1] b'[rg1]=b[rg1] b'[rg2]=a[rg3] b'[rg3]=b[rg3]"""
        st = "!llvm.struct<(i32, i32)>"
        # The result is consumed by a buffer_store (VMEM), not a VALU op, so the
        # permlane16_swap->read VALU hazard s_nop is unnecessary here (saves ~64 exposed
        # nops on the store-bound epilogue).
        r = _llvm.inline_asm(
            ir.Type.parse(st),
            [_raw(a_i32), _raw(b_i32)],
            "v_permlane16_swap_b32 $0, $1",
            "=v,=v,0,1",
            has_side_effects=False,
        )
        i32t = ir.IntegerType.get_signless(32)
        return _llvm.extractvalue(i32t, r, [0]), _llvm.extractvalue(i32t, r, [1])

    def store_tacc_wide(self, c_frag, base_row, base_col, n_valid=None, tis=None):
        """TACC + permlane16_swap wide store: two adjacent N sub-blocks become one
        16-row x 32-col region per lane, written with a single buffer_store_dwordx4.
        With acc = C^T a lane holds 4 consecutive columns; two swaps make them 8 contiguous."""
        nta, ntb = self.n_tiles_a, self.n_tiles_b
        assert ntb % 2 == 0, "store_tacc_wide pairs N sub-blocks (ntb must be even)"
        # Same wholly-in-or-out trick as ``store``; a dwordx4 of 8 packed columns has no per-column mask.
        c_rows = self.c_rows
        if n_valid is not None:
            assert self._span_grid(n_valid), "store_tacc_wide needs n_valid on the sub-block grid"
            c_rows = arith.select(base_col < fx.Int32(n_valid), c_rows, base_row)
        # Re-base at this tile's row band in int64 (rows*cols may exceed 2^31); the per-lane
        # byte offset below is then intra-band int32.
        rsrc = make_row_band_resource(self.c_base, base_row, c_rows, self.c_cols, 2)
        rg = self.lane_id // 16
        col_off = (rg % 2) * 16 + (rg // 2) * 8  # rg0->0 rg1->16 rg2->8 rg3->24
        # Hoisted per-lane base byte offset relative to base_row: (base_col + lane%16*c_cols
        # + col_off)*2. Per-store delta (ti*16*c_cols + tj*16)*2 is a compile-time constant ->
        # one v_add per store instead of recomputing r*c_cols.
        lane_base_e = base_col + (self.lane_id % 16) * self.c_cols + col_off

        def _off_e(ti, tj):
            return lane_base_e + fx.Int32(ti * 16 * self.c_cols + tj * 16)

        def _xpose(ti, tj):
            A = Vec(c_frag[self.c_idx_fn(ti, tj)])
            B = Vec(c_frag[self.c_idx_fn(ti, tj + 1)])
            d_a0 = self._pack_pair(A[0], A[1])
            d_a1 = self._pack_pair(A[2], A[3])
            d_b0 = self._pack_pair(B[0], B[1])
            d_b1 = self._pack_pair(B[2], B[3])
            v16, v18 = self._permlane16_swap(d_a0, d_b0)
            v17, v19 = self._permlane16_swap(d_a1, d_b1)
            return Vec.from_elements([v16, v17, v18, v19], fx.Int32).bitcast(self.out_ty)

        # Software-pipeline cvt+permlane (phase1) away from the stores (phase2) so the
        # permlane16_swap->store RAW hazard (~80 exposed s_nop) is filled by independent
        # permlane work of later tiles instead of stalls.
        _tis = tis if tis is not None else range_constexpr(nta)  # row blocks this call stores
        slots = [(ti, 2 * p) for ti in _tis for p in range_constexpr(ntb // 2)]
        # Read-backs first, then the cvt/permlane work, then the stores: the loads get
        # the whole phase-1 shuffle to hide behind instead of stalling their own store.
        prev = (
            [
                Vec(buffer_ops.buffer_load(rsrc, _off_e(ti, tj), vec_width=8, dtype=self.out_ty.ir_type))
                for (ti, tj) in slots
            ]
            if const_expr(self.beta_is_one)
            else []
        )
        vecs = [_xpose(ti, tj) for (ti, tj) in slots]
        for n, (vec_out, (ti, tj)) in enumerate(zip(vecs, slots)):
            if const_expr(self.beta_is_one):
                # The packed value is already out_ty, so widen both sides and add in f32
                # to keep the sum from rounding twice.
                vec_out = (vec_out.to(fx.Float32) + prev[n].to(fx.Float32)).to(self.out_ty)
            buffer_ops.buffer_store(
                vec_out,
                rsrc,
                _off_e(ti, tj) * 2,
                cache_modifier=self.store_aux,
                offset_is_bytes=True,
            )


# ── Scaled MFMA whole-loop emitter ───────────────────────────────────────────

# Accumulator register file. A scaled MFMA needs dst and src2 in the same file but
# takes srcA/srcB from either, so accumulator slices can trade files with the A/B
# fragments: the folded C store then packs straight out of arch VGPR, with no shuttle.
_MXFP4_ARCH_ACC = -1

# Steady-state SALU. Bit 0 folds the K-loop's pointer bookkeeping into compile-time
# immediates; bit 1 carries the g2s LDS step in the buffer immediate instead of an
# `s_add_u32 m0`, which the wave-major row layout keeps inside 12 bits.
_MXFP4_G2S_IMM = 3

# Bare mid-phase barriers carry no waitcnt: they bound wave drift only, never memory order.
_MXFP4_MID_SYNC = 0

# Phase traversal as (A rows, N columns) per block; a fragment refills at its last consumer.
_MXFP4_MBLK = (4, 8)

# Leading share of a phase's free MFMA slots its g2s spread over: the phase barrier drains
# every g2s, so the MFMAs after the last one hide that drain. A body under the deferred B
# drain (below) spreads them over every free slot: its barrier waits for the A g2s only.
_MXFP4_G2S_SPAN = 0.7

# The full-tile K-loop body's phase barrier drains only the A g2s; the B g2s (issued last, and
# read only by the next phase's B refills, which come at its end) stay in flight past it. That
# next phase waits for them -- vmcnt(the vmem it issued itself) + s_barrier -- right before its
# first B refill. Both waits are exact: every vmem this K loop issues is a buffer load (MUBUF, the
# LDS-DMA ``lds`` form included; no sampler / typed-buffer image loads), and vmcnt retires one
# VMEM type in issue order (CDNA4 ISA 4.4), so vmcnt(N) leaves exactly the N youngest in flight.
# Only the dense GEMM's call asks for it (``defer_b_drain``): the grouped kernels share this K
# loop and keep the full drain.
_MXFP4_DEFER_B_DRAIN = True
# ... also for bodies with mid-phase scale prefetch slots (``sc_slots``): their scale loads are
# counted into the next phase's wait, and each has to issue ahead of its phase's first B g2s
# (asserted at emit time), so the B g2s are still the youngest vmem at the phase barrier.
_MXFP4_DEFB_SC = True

# Parity-split LDS staging for a fp4 row pitch of 64 (mod 128), where every odd row starts
# mid-line: the skewed rows get their own g2s stream and a deeper ring (see `_ROWSPLIT`).
# OFF -- the skewed stream races. It lands a wrong 128-wide k-slab in row groups the width of
# one g2s instruction, always at odd rows and a different set on every call, which shows up as a
# large SNR drop against fp32 on the dequantised operands. It needs a grid of thousands of tiles
# to show, and the first call after compile is clean, which is the one an SNR sample sees.
# Not a missing drain: full vmcnt(0)+lgkmcnt(0) at every phase barrier, a vm drain at tile
# exit, a 2-slot ring and one tile per workgroup all still corrupt. The aligned-pitch path
# this falls back to is bit-exact with padding the pitch to 1536 B, which is where a correct
# fast path for these shapes should come from.
_MXFP4_ROWSPLIT = False


class MfmaScaleFp4:
    """16x16x128 f8f6f4 MFMA in fp4 mode (cbsz=4/blgp=4) with packed per-block E8M0
    scales (one packed-i32 scale operand per region, opsel selects the per-XDL byte).

    Only the production whole-loop path is provided: the entire K-loop is one
    inline-asm hardware loop (no per-iter FlyDSL boundary), 2 LDS buffers ping-pong
    (unroll-2), with NEXT-K in-place operand refill and VGPR-direct scales."""

    def __init__(self, n_tiles_a, n_tiles_b, packed=False, wlv=10, elgk=9, coop=False, tacc=False):
        self.res_ty = Vec.make_type(4, fx.Float32)
        self.zero_value = Vec.filled(4, 0.0, fx.Float32)
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.packed = packed
        # tacc: swap MMA operands so the accumulator holds C^T (4 consecutive columns/lane) for a wide store.
        self.tacc = tacc
        self.wlv = wlv
        self.elgk = elgk
        self.coop = coop

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def call_mxfp4_wholeloop(
        self,
        a_base,
        bl_base,
        br_base,
        ts_a,
        ts_b,
        abase,
        blbase,
        brbase,
        gl_a,
        gl_b,
        rsrc_a,
        rsrc_b,
        kstep,
        scv,
        cL,
        cR,
        n_sub,
        nsa,
        nsb,
        nval,
        soff0,
        soff0_bl,
        soff0_br,
        sc_rb,
        sc_gb,
        sc_rsa,
        sc_rsb,
        sc_voff,
        sc_soff0,
        ki=None,
        sc_buf_stride=0,
        half_n=None,
        quarter_n=False,
        half_g2s=True,
        half_k=False,
        split=None,
        cst=None,
        cst_gap=0,
        cst_ilv=0,
        cst_nt=False,
        b_base_even=None,
        g2s_wm=None,
        apre=False,  # caller left the k=1 A slot to this prologue (its first wait then spans buf0 only)
        g2s_step=0,  # wave-major g2s: LDS bytes per step, carried in the buffer immediate
        g2s_grp=(0, 0),  # steps per M0 window, per (A, B) stream
        kstep_val=0,  # value of ``kstep`` (compile-time), so buf1's +1 block can ride that immediate
        acc_dead=False,  # caller never reads the returned accumulators, so the fused store may recycle them
        k1_watermark=False,  # caller's watermark covers the k=1 fill; only a peeled head defers that read
        defer_b_drain=False,  # full-tile body only: the dense GEMM's deferred B drain (_MXFP4_DEFER_B_DRAIN)
        # Drain every counter before the blob returns. The compiler's waitcnt pass cannot see
        # the loads issued inside the asm (scale prefetches into the pinned set, g2s past K),
        # so compiler code right after the blob must not inherit them in flight.
        tail_drain=False,
        # Pin the accumulators to named AGPRs and peel the head so each quad's first MFMA
        # takes src2 = 0 (the folded-store builds' _ZACC path) without a folded store. This
        # also drops the 256-AGPR clear the compiler emits for tied zero accumulators.
        acc_pin=False,
        # glu silu fold: the first ``silu_l`` gate units (A sub-tiles) get silu(gate) =
        # g * rcp(1 + exp2(g * -log2e)) -- the epilogue's own instruction sequence, so the
        # result is bit-identical -- written back over their accumulators inside the peel's
        # MFMA stream, once their l1 pack has read them. ``silu_rate`` lines ride each MFMA,
        # round-robin over ``silu_chains`` independent temp pairs. 0 = off (every other path).
        silu_l=0,
        silu_rate=1,
        silu_chains=1,
        # Peel the last k-block pair (no g2s past K's end) on a full-K build without a folded
        # store too: the dglu epilogue's entry barrier otherwise drains a pair of dead fills.
        full_peel=False,
        # glu-only: MFMA indices after which a phase's two next-phase scale prefetches issue,
        # instead of ahead of its first MFMA, where their issue sits on the post-barrier
        # critical path. They stay ahead of the phase's g2s in VMEM order, so every
        # watermark covers the same loads. None = at the phase head (every other path).
        sc_slots=None,
        # glu-only: in-loop g2s issue slots moved this many MFMAs later (0 = every other path).
        g2s_shift=0,
        # dglu row-only: the same shift on the phases without staged reads only (the other
        # phase's g2s already sit past its staged-read barrier).
        g2s_shift_np=0,
        # glu-only: ``s_nop 0`` lines ahead of the blob -- 4 bytes each -- placing the K-loop
        # (whose fetch alignment moves its time) independently of the compiler code before it.
        pad_nops=0,
        # LoRA rank-16 fold (folded-store builds only): (rank_a SRD, rank_b SRD, A/BL/BR byte
        # soffsets). The block loads the bf16x4 MFMA operand fragments itself (in the fold
        # peel), so the compiler never drains vmcnt for them in front of the block. Each store
        # unit is rounded to bf16 in place and takes one v_mfma_f32_16x16x16_bf16
        # accumulate-into per quad before its pack, i.e. bf16(bf16(base) + rank) exactly as
        # the post-loop fold computes it.
        rank=None,
        # g2s slot parity: 0 = any free slot (every other path); 2 = only right after a
        # same-accumulator pair's last k sub-step. A VMEM issue between the two dependent
        # MFMAs of a pair costs the K-loop about 1% on the big plain shapes.
        gpar=0,
        # K-loop instruction placement (big plain shapes): None = wherever the code before the
        # loop leaves it. (log2 align, byte offset, literal M0, barrier nops) pins the loop's back-
        # branch target at that offset (s_nop 0 fill the loop never runs), writes M0 with an
        # 8-byte literal form even for offset 0, and puts that many s_nop 0 after the phase
        # barrier. With every loop line then 8 or 16 bytes, all MFMAs keep one 8-byte phase.
        lpin=None,
        # dglu row-only: the loop's soffset / trip-counter SALU adds (and the compare) go ahead
        # of the closing phase barrier, into its wait, instead of after it. Every g2s of the
        # phase has issued by then and neither s_waitcnt nor s_barrier touches SCC.
        adv_pre=False,
        # dglu row-only: snake the K-loop phases' column sweep row by row (odd rows reversed in
        # phase A, even rows in phase B). Per-accumulator MFMA order -- and so C -- is unchanged.
        snake=0,
        # glu row-only (acc = C^T): (LDS write address, LDS read address) VGPRs of the wave's
        # l1 transpose staging (16 rows x 144 B). Each C^T unit goes LDS-write -> LDS-read
        # into cst_wide's transposed layout (no DPP / ds_bpermute), and its two stores ride
        # the next unit's lines. None = cst_wide as is (every other path).
        tacc_lds=None,
        # Per-tile K direction (dglu row-only persistent walk): SGPR (pair g2s advance, k=1
        # pre-fill skew, pair scale advance) + the odd phase's scale voffset VGPR, replacing
        # the immediates so one code copy walks K forward or in reverse pair order.
        krev=None,
    ):
        """WHOLE-LOOP bare-asm K-loop: one inline-asm hw-loop, unroll-2 ping-pong with
        VGPR-direct or COOP scales. half_n/half_k/split/cst/half_g2s select boundary/odd-K/
        parity-split/fused-store/live-R-half variants; returns (accL, accR)."""
        assert self.packed
        nta, ntb = self.n_tiles_a, self.n_tiles_b
        nq = nta * ntb
        NT = 2 * nq
        # quarter_n: a boundary block narrower than ONE wave's column band leaves the
        # second N-wave with nothing but padding, so the caller re-tiles the four waves
        # 4x1 over M for that block -- each wave takes half the M sub-tiles of its own
        # column band.  Only the half-N body changes, and only in how many A rows it
        # walks; the g2s streams keep every issue slot.  Its phase is half as long,
        # though, which is why that body gets its own phase-boundary drain (_WLVQ).
        _QN = bool(quarter_n)
        assert not _QN or (half_n is not None and nta % 2 == 0)
        nta_h = nta // 2 if _QN else nta  # A sub-tiles the boundary body walks
        nq_h = nta_h * ntb  # accumulator quads it writes (all in the L half)
        na, nb = nta * n_sub, ntb * n_sub
        # Phase traversal block: each block has to tile its axis, so a tile narrower than 256
        # on either axis takes one block there (which is what (4, 8) already is on the 256 tile).
        _MBM, _MBN = _MXFP4_MBLK
        _MBM = _MBM if nta % _MBM == 0 else nta
        _MBN = _MBN if (2 * ntb) % _MBN == 0 else 2 * ntb
        # A's packed scale dword holds one group of nta/2 m-fragments (the two groups a wave
        # owns are its 4-dword load), so a narrower M tile narrows the group, not the load.
        _ANG = nta // 2
        # Merging the peeled pair keeps both k-blocks' B live, which only the A window's spare slots can hold.
        _FOLD2 = (
            cst is not None and not half_k and not self.coop and ki is not None and ki >= 4 and not (ki & 1)
        )
        # The merged peel's rolling A window takes 2*(n_sub+2) of the A temps; a short A region
        # (narrow M tile) has no spare left for the trailing block's first B sub-step, so that
        # sub-step gets its own slots in the reserved region instead.
        _AWIN = 2 * (n_sub + 2)
        _XB0 = 2 * ntb if (na - _AWIN) < 2 * ntb else 0
        ntmp = na + 2 * nb + (nb + _XB0 if _FOLD2 else 0)
        _NWc = 4  # n_waves (4-wave kernel)
        nbuf = len(a_base)  # A pool size (= 2, unroll-2 ping-pong)
        nbuf_b = len(bl_base)  # B pool size (= 2)
        _nscbuf = nbuf_b  # scale LDS pool (unused under VGPR-direct, but operand slots are reserved)
        NSET = 1
        _WLV = self.wlv  # cap on the unread g2s a boundary body's phase barrier leaves in flight
        _ELGK = self.elgk  # lgkmcnt left at the phase barrier (late refills stay in flight)
        # Cooperative LDS scale staging (vs per-wave VGPR-direct): 4 waves co-load the 4 groups once.
        _COOP = self.coop
        _TACC = self.tacc  # transposed accumulator: swap MMA operands -> acc = C^T
        _PINBASE = 8
        # Wave-major g2s: steps per M0 window for A / B (0 = step-major, one M0 per load).
        # The caller owns both halves -- the LDS bases and the pre-subtracted voffsets have
        # to agree with what is emitted here, so it also picks the windows.
        _WMA, _WMB = g2s_wm if g2s_wm is not None else (0, 0)
        _SPLIT = split is not None
        _RK = rank is not None
        assert not _RK or (cst is not None and cst_ilv and not self.tacc and not silu_l)
        assert not _RK or (len(rank) == 5 and cst_ilv == 4)
        _CST = cst is not None
        # lpin's optional fields: 8-byte (literal) M0 writes, and the s_nop count after the phase barrier.
        _LPM0 = bool(lpin and len(lpin) > 2 and lpin[2])
        _LPBN = lpin[3] if (lpin and len(lpin) > 3) else 1
        _CILV = cst_ilv
        assert not _CILV or (_CST and _CILV == ntb and ntb == 4)
        _BSPL = bool(_CILV) and _SPLIT
        assert _BSPL == (b_base_even is not None)
        # The fused store needs a g2s-free tail phase to ride (unified vmcnt): a peel or odd KI.
        assert not _CST or (not self.coop and (ki is None or ki >= 4) and (half_k or not (ki and ki & 1)))
        _RUNTIME = ki is None
        _RTPEEL = _CST and _RUNTIME
        # Wave-major g2s: `_GSTEP` LDS bytes per step ride the buffer's 12-bit immediate, so
        # a stream's `_GGA`/`_GGB` steps share one M0 write. `_KSV` lets buf1's block skew
        # ride it too.
        _GSTEP = 0 if _SPLIT else g2s_step
        _GGA, _GGB = tuple(g2s_grp) if _GSTEP else (1, 1)
        _KSV = kstep_val
        _GBSK = _KSV if _GSTEP else 0
        # Static trip count: start the counter at (first - bound) so its own carry-out ends the
        # loop and the separate `s_cmp_lt_u32` goes away.
        _CARRY = bool(_KSV) and not _RUNTIME
        assert (max(_GGA, _GGB) - 1) * _GSTEP + _GBSK <= 4095, "g2s LDS step + buf skew overflows offset:"
        # 3-slot odd ring (skewed rows) rotates ds_read bases; a 2-slot ring is byte-exact/static.
        _ROT = _SPLIT and len(split[0]) == 3
        _NOD = len(split[0]) if _SPLIT else 0
        if _SPLIT:
            assert n_sub == 2 and nbuf == 2 and nbuf_b == 2 and nsa % 2 == 0 and nsb % 2 == 0
        # Which iteration gets peeled follows the trip count's parity; without a fused store only half_k wants one.
        _KPEEL = (
            (half_k or _CST or full_peel) and not _COOP and (ki is not None) and (ki >= 4) and not (ki & 1)
        )
        _OPEEL = _CST and half_k and not _COOP and (ki is not None) and (ki >= 5) and bool(ki & 1)
        _has_loop = (ki is None) or (ki >= 2)
        _has_tail = (ki is not None) and bool(ki & 1) and not _OPEEL
        # The odd-KI trailing phase below is shared by both N variants, so it would run
        # the rows the quarter-N body hands to another wave.
        assert not (_QN and _has_tail), "quarter-N needs the tail phase inside the variant"
        # Accumulator init folded into the first MFMA's src2 immediate 0: the head phase is peeled
        # so every quad's opening MFMA writes instead of accumulating, which drops the 256-dword
        # AGPR pre-clear (one VALU per accumulator dword) from every tile's prologue.  Needs the
        # accumulators pinned to named AGPRs (_CST); a runtime trip count that skips the head
        # keeps an explicit clear on that branch alone (emit_acc_clear).
        _ZACC = (_CST or acc_pin) and (_has_loop or _has_tail)
        _PSTAGE = _ZACC and not _COOP and not _RUNTIME and not _SPLIT  # needs one static entry
        o_acc = list(range(NT))
        t_a = NT
        t_bl = t_a + na
        t_br = t_bl + nb  # ds_read temp outputs
        t_x = t_br + nb  # merged-fold trailing B (_FOLD2); no in-place refill reaches it
        nsct = 4 * n_sub  # scale temps: A-g0, A-g1, BL, BR x n_sub
        t_sc = t_x + (nb + _XB0 if _FOLD2 else 0)  # scale temp base
        _scextra = nsct  # VGPR-direct 2nd scale set (ping-pong)
        set_sz = ntmp + nsct + _scextra
        ntmp2 = NSET * set_sz
        # Accumulator tuples traded into arch VGPR (see _MXFP4_ARCH_ACC).  Needs the
        # named-register pinning the fused store brings; a multiple of ntb keeps each
        # store unit's four accumulators in one file, so every unit emits uniformly.
        _NAV = min(NT, ntmp) if _MXFP4_ARCH_ACC < 0 else min(_MXFP4_ARCH_ACC, NT, ntmp)
        _NAV = (_NAV - _NAV % ntb) if (_CST and NSET == 1) else 0
        # A traded accumulator must be early-clobber: an arch-VGPR one that is only "=" lets
        # the RA seat an input there, which the loop overwrites. Early-clobber excludes tied,
        # so the trade needs _ZACC -- implied by _CST, since _CST demands a hardware loop.
        assert not (_NAV and not _ZACC), "traded accumulators cannot be tied to an input"
        _ACCV = _PINBASE + 2 * nsct  # traded slice sits right above the pinned scales

        def acc_base(q):
            """(register file, first register) of accumulator tuple ``q``: the low _NAV
            tuples were traded into arch VGPR, the rest keep their place in AGPR."""
            return ("v", _ACCV + 4 * q) if q < _NAV else ("a", 4 * (q - _NAV))

        def acc_reg(q, e):
            f, b = acc_base(q)
            return f"{f}{b + e}"

        _nvx = 19 if _ROT else 0  # split: 12 rotating ds_read bases + 2x3 ring offsets + scratch
        _nbase = NT + ntmp2
        o_nb = [[[_nbase + t * 4 + b * 2 + s for s in range(2)] for b in range(2)] for t in range(3)]
        o_nq = [[_nbase + 12 + t * 3 + j for j in range(3)] for t in range(2)]
        o_vtm = _nbase + 18
        o_cnt = NT + ntmp2 + _nvx  # =&s loop counter
        o_sa = o_cnt + 1
        o_sbl = o_sa + 1
        o_sbr = o_sbl + 1  # advancing gmem soffsets A/BL/BR
        o_ta = o_sbr + 1
        o_tbl = o_ta + 1
        o_tbr = o_tbl + 1  # buf1 (=+kstep) scratch soffsets
        o_sca = [o_tbr + 1 + g for g in range(4)]  # 4 scale soffsets (A-g0, A-g1, BL, BR)
        o_sct = o_sca[3] + 1  # scale scratch soffset
        o_pod = [[o_sct + 1 + t * 3 + j for j in range(3)] for t in range(3)]  # 3 odd-ring g2s dests/operand
        o_stm = o_sct + 10
        nout = o_sct + 1 + (10 if _ROT else 0)
        o_csc = nout
        o_crw = [[nout + 1 + p * 4 + e for e in range(4)] for p in range(2)]
        if _CST:
            nout += 9
        _CDV = _PINBASE + NSET * (2 * nsct + 4 * ntmp)
        # dedicated pack banks; the rest come from packed-out accumulators (the rank fold's
        # operand fragments take the second bank's registers)
        _NCBK = 1 if _RK else 2
        # + the 2-dword AGPR shuttle scratch (+ the silu fold's temp pairs)
        _NCDV = (8 * _NCBK + 2 + (2 * silu_chains if silu_l else 0)) if _CILV else 0
        nout += _NCDV
        o_npv = nout  # runtime peel: hw-loop bound = trip count - 2
        if _RTPEEL:
            nout += 1
        o_par = nout  # runtime dispatch: parity scratch, never the loop bound
        if _RUNTIME:
            nout += 1
        assert not _RK or (_CDV + _NCDV) % 2 == 0, "64-bit fragments need an even VGPR"
        o_rka = [nout + j for j in range(nta)]  # rank fold fragments (64-bit, early-clobber)
        o_rkb = [[nout + nta + sl * ntb + j for j in range(ntb)] for sl in range(2)]
        if _RK:
            nout += nta + 2 * ntb
        # scale temp accessors (group: 0=A-g0, 1=A-g1, 2=BL, 3=BR; slot=grp*n_sub+s)
        # _scb[0] = ping-pong scale-set base (0 or nsct), set per phase.
        _scb = [0]

        def sa_t(s, g):
            return t_sc + _scb[0] + g * n_sub + s

        def sbl_t(s):
            return t_sc + _scb[0] + 2 * n_sub + s

        def sbr_t(s):
            return t_sc + _scb[0] + 3 * n_sub + s

        # inputs (after outputs):
        i = nout
        i_ab = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf)]
        i += nbuf * n_sub  # A ds_read base
        i_blb = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf_b)]
        i += nbuf_b * n_sub
        i_brb = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf_b)]
        i += nbuf_b * n_sub
        i_g_ab = [i + b for b in range(nbuf)]
        i += nbuf  # g2s A LDS dest base (sgpr)
        i_g_blb = [i + b for b in range(nbuf_b)]
        i += nbuf_b
        i_g_brb = [i + b for b in range(nbuf_b)]
        i += nbuf_b
        i_gla = [i + s for s in range(nsa)]
        i += nsa  # gmem voffsets A
        i_glb = [i + s for s in range(nsb)]
        i += nsb  # gmem voffsets B
        i_rsa = i
        i += 1
        i_rsb = i
        i += 1  # rsrc
        i_kstep = i
        i += 1
        i += 1  # reserved operand slot (const scale dummy)
        i_nval = i
        i += 1
        i_sa0 = i
        i += 1
        i_sbl0 = i
        i += 1
        i_sbr0 = i
        i += 1  # soffset inits A/BL/BR (region base k=0)
        i_scrb = [i + b for b in range(_nscbuf)]
        i += _nscbuf  # scale LDS read base (A,B for buf0; coop ds_read source)
        i_scgb = [i + b for b in range(_nscbuf)]
        i += _nscbuf  # scale LDS g2s dest base (per-buf, coop g2s dest)
        i_scrsa = i
        i += 1
        i_scrsb = i
        i += 1  # scale rsrc (A_scale, B_scale)
        i_scvoff = i
        i += 1  # scale per-lane gmem voffset
        i_sca0 = [i + g for g in range(4)]
        i += 4  # scale soffset inits (A-g0, A-g1, BL, BR)
        i_hn = i
        i += 1 if half_n is not None else 0  # half-N variant selector
        i_od = [[i + t * _NOD + j for j in range(_NOD)] for t in range(3)]  # odd g2s dest
        i += 3 * _NOD
        i_qu = [i, i + 1]  # per-lane odd-ring slot stride (0 on aligned rows)
        i += 2 if _ROT else 0
        i_cl, i_cr, i_cvo, i_crb = i, i + 1, i + 2, i + 3  # fused store: SRDs, voff, row bytes
        i += 4 if _CST else 0
        i_ble = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf_b)]
        i += nbuf_b * n_sub if _BSPL else 0
        i_bre = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf_b)]
        i += nbuf_b * n_sub if _BSPL else 0
        i_rk = [i + j for j in range(5)]  # SRD a/b, soffset a/bl/br
        i += 5 if _RK else 0
        _TLDS = bool(_TACC and tacc_lds is not None)
        i_tl = [i, i + 1]  # l1 transpose staging: per-lane LDS write / read byte address
        i += 2 if _TLDS else 0
        _KREV = krev is not None
        # g2s pair advance, pre skew, scale pair advance, odd scale voff, peel scale rebias
        i_kr = [i, i + 1, i + 2, i + 3, i + 4]
        i += 5 if _KREV else 0
        if _ROT:
            f_ab, f_blb, f_brb = i_ab, i_blb, i_brb
            i_ab, i_blb, i_brb = o_nb[0], o_nb[1], o_nb[2]

        def b_rd(sl, buf, s, ji):
            """LDS read operands of B's N sub-block ``ji`` (base register, byte offset)."""
            if _BSPL:
                odd, even = (i_blb, i_ble) if sl == 0 else (i_brb, i_bre)
                return (odd if ji % 2 else even)[buf][s], (ji // 2) * ts_b
            return (i_blb if sl == 0 else i_brb)[buf][s], ji * ts_b

        def emit_ds(buf, off=0):
            # operands only; scales are VGPR-direct (emit_sc_vgpr in the loop).
            r = []
            for ii in range(nta):
                for s in range(n_sub):
                    r.append(
                        f"ds_read_b128 ${t_a + ii * n_sub + s + off}, ${i_ab[buf][s]} offset:{ii * ts_a}"
                    )
            for sl, tb in ((0, t_bl), (1, t_br)):
                for ji in range(ntb):
                    for s in range(n_sub):
                        bb, bo = b_rd(sl, buf, s, ji)
                        r.append(f"ds_read_b128 ${tb + ji * n_sub + s + off}, ${bb} offset:{bo}")
            return r

        def _g2s_wm(dst, voffs, rs, so, w):
            """One stream's g2s under the wave-major LDS layout: a single M0 write per
            ``w``-step window, the step carried by the MUBUF 12-bit immediate. That
            immediate also lands on the memory address, which is why ``voffs`` arrives
            pre-subtracted by it (fp4_g2s_offsets*)."""
            assert (w - 1) * G2S_CHUNK <= 4095  # llvm-mc silently truncates a wider offset
            out = []
            for st, gl in enumerate(voffs):
                imm = (st % w) * G2S_CHUNK
                ln = f"buffer_load_dwordx4 ${gl}, ${rs}, ${so} offen"
                out.append(
                    (f"s_add_u32 m0, ${dst}, {(st // w) * w * G2S_CHUNK}\n" if st % w == 0 else "")
                    + ln
                    + (f" offset:{imm}" if imm else "")
                    + " lds"
                )
            return out

        def emit_g2s(buf, sa_op, sbl_op, sbr_op, half=False, only_rg=None, b_only=False):
            if _SPLIT:
                # Two streams/operand: aligned rows into slot buf, skewed rows into the 3-slot ring head.
                ne, nbe = nsa // 2, nsb // 2
                od = o_pod if _ROT else i_od
                r = []
                for de, do, gl, rs, so, n, w in (
                    (i_g_ab[buf], od[0][buf], i_gla, i_rsa, sa_op, 0 if b_only else ne, _WMA),
                    (i_g_blb[buf], od[1][buf], i_glb, i_rsb, sbl_op, nbe, _WMB),
                    (i_g_brb[buf], od[2][buf], i_glb, i_rsb, sbl_op if half else sbr_op, nbe, _WMB),
                ):
                    if w:  # a region's steps share one M0 window, so they issue together
                        for rg, dst in enumerate((de, do)):
                            if only_rg is None or rg == only_rg:
                                r += _g2s_wm(dst, [gl[rg * n + st] for st in range(n)], rs, so, w)
                        continue
                    for st in range(n):
                        for rg, dst in enumerate((de, do)):
                            if only_rg is not None and rg != only_rg:
                                continue
                            r.append(
                                f"s_add_u32 m0, ${dst}, {st * _NWc * 1024}\n"
                                f"buffer_load_dwordx4 ${gl[rg * n + st]}, ${rs}, ${so} offen lds"
                            )
                return r
            r = []
            for dst, gl, rs, so, n, w, gg in (
                (i_g_ab[buf], i_gla, i_rsa, sa_op, 0 if b_only else nsa, _WMA, _GGA),
                (i_g_blb[buf], i_glb, i_rsb, sbl_op, nsb, _WMB, _GGB),
                (i_g_brb[buf], i_glb, i_rsb, sbl_op if half else sbr_op, nsb, _WMB, _GGB),
            ):
                if w:
                    r += _g2s_wm(dst, [gl[st] for st in range(n)], rs, so, w)
                    continue
                for st in range(n):
                    if not _GSTEP:
                        r.append(
                            f"s_add_u32 m0, ${dst}, {st * _NWc * 1024}\n"
                            f"buffer_load_dwordx4 ${gl[st]}, ${rs}, ${so} offen lds"
                        )
                        continue
                    # M0 moves only when this stream's immediate window rolls over; the
                    # buf skew rides the same field, so buf1 shares buf0's soffset.
                    _m0v = (st // gg) * gg * _GSTEP
                    _m0s = "lit(0)" if (_m0v == 0 and _LPM0) else f"{_m0v}"
                    m0 = f"s_add_u32 m0, ${dst}, {_m0s}\n" if st % gg == 0 else ""
                    r.append(
                        f"{m0}buffer_load_dwordx4 ${gl[st]}, ${rs}, ${so} "
                        f"offen offset:{g2s_lds_imm(st, _GSTEP, gg) + buf * _GBSK} lds"
                    )
            return r

        def emit_rot():
            mv = []
            for t in range(2):
                q = o_nq[t]
                mv += [
                    f"v_mov_b32 ${o_vtm}, ${q[1]}",
                    f"v_mov_b32 ${q[1]}, ${q[0]}",
                    f"v_mov_b32 ${q[0]}, ${q[2]}",
                    f"v_mov_b32 ${q[2]}, ${o_vtm}",
                ]
            sv = []
            for t in range(3):
                p = o_pod[t]
                sv += [
                    f"s_mov_b32 ${o_stm}, ${p[1]}",
                    f"s_mov_b32 ${p[1]}, ${p[0]}",
                    f"s_mov_b32 ${p[0]}, ${p[2]}",
                    f"s_mov_b32 ${p[2]}, ${o_stm}",
                ]
            return ["\n".join(mv), "\n".join(sv)]

        def emit_bases(buf):
            jj = (2, 0) if buf == 0 else (0, 1)
            r = []
            for t, fr in enumerate((f_ab, f_blb, f_brb)):
                q = o_nq[0 if t == 0 else 1]
                for s in range(2):
                    r.append(f"v_add_u32 ${o_nb[t][buf][s]}, ${fr[buf][s]}, ${q[jj[s]]}")
            return r

        def mix_g2s(g2s, extra):
            if not extra:
                return g2s
            out = []
            gap = max(len(g2s) // len(extra), 1)
            ei = 0
            for k, ln in enumerate(g2s):
                out.append(ln)
                if ei < len(extra) and k % gap == gap - 1:
                    out.append(extra[ei])
                    ei += 1
            return out + extra[ei:]

        def ds_line(buf, tt):
            if tt < t_bl:
                rel = tt - t_a
                ii = rel // n_sub
                s = rel % n_sub
                return f"ds_read_b128 ${tt}, ${i_ab[buf][s]} offset:{ii * ts_a}"
            if tt < t_x:
                sl = 0 if tt < t_br else 1
                rel = tt - (t_bl if sl == 0 else t_br)
                bb, bo = b_rd(sl, buf, rel % n_sub, rel // n_sub)
                return f"ds_read_b128 ${tt}, ${bb} offset:{bo}"
            return ""

        # fused C store folded into the g2s-free tail MFMA stream, paced _CRATE lines/MFMA per acc.
        _CAGE = 4
        _CRATE = 6 if _CILV else 2
        assert not silu_l or (_CILV and 1 <= silu_rate <= silu_chains)
        _CST_HAZ = ["s_nop 15", "s_nop 15"]
        _ARD = 8
        _SLOOK = 8  # lead MFMAs per staged read; keeps graded waits inside lgkmcnt's 4 bits

        def cst_rows(ii, p):
            r = o_crw[p]
            if ii:
                ls = [
                    f"s_mul_i32 ${o_csc}, ${i_crb}, {ii * 16}",
                    f"v_add_u32 ${r[0]}, ${o_csc}, ${i_cvo}",
                ]
            else:
                ls = [f"v_mov_b32 ${r[0]}, ${i_cvo}"]
            if _TACC:  # acc = C^T: rows 0-7 / 8-15 of the unit, one address each (see cst_wide)
                return ls + [
                    f"s_lshl_b32 ${o_csc}, ${i_crb}, 3",
                    f"v_add_u32 ${r[1]}, ${o_csc}, ${r[0]}",
                ]
            for e in range(1, 4):
                ls.append(f"v_add_u32 ${r[e]}, ${i_crb}, ${r[e - 1]}")
            return ls

        # C is write-only and evicts shared operand lines; ``nt`` keeps operands resident.
        # A string ``cst_nt`` is used verbatim as the store's cache-policy suffix.
        _CNT = cst_nt if isinstance(cst_nt, str) else (" nt" if cst_nt else "")

        def cst_group(ii, sl, ji, p):
            # bf16 is the accumulator's high half, so the store sources it directly.
            q = sl * nq + ii * ntb + ji
            imm = (cst_gap if sl else 0) + ji * 32
            rs = i_cr if sl else i_cl
            return [
                f"buffer_store_short_d16_hi {acc_reg(q, e)}, ${o_crw[p][e]}, ${rs}, 0 offen"
                + (f" offset:{imm}" if imm else "")
                + _CNT
                for e in range(4)
            ]

        def cst_wide(ii, sl, p, b, acc_reg=acc_reg):
            # Interleaved: each C row packs to a dwordx2 via v_cvt_pk_bf16_f32.  An
            # accumulator dword still in AGPR is shuttled over first (no VALU reads
            # AGPR); a traded one is packed straight out of its arch VGPR.
            q0 = sl * nq + ii * ntb
            imm = cst_gap if sl else 0
            rs = i_cr if sl else i_cl
            ls = []

            def pack(q_lo, q_hi, e, dst, tmp):
                """``v_cvt_pk_bf16_f32`` of two quads' dword ``e``, staging whatever is an AGPR."""
                out = []
                srcs = []
                for q, into in ((q_lo, dst), (q_hi, tmp)):
                    r = acc_reg(q, e)
                    if r[0] == "a":
                        out.append(f"v_accvgpr_read_b32 v{into}, {r}")
                        r = f"v{into}"
                    srcs.append(r)
                return out + [f"v_cvt_pk_bf16_f32 v{dst}, {srcs[0]}, {srcs[1]}"]

            for e in range(4):
                for h in range(2):
                    d = b + 2 * e + h
                    src = []
                    for q, t in ((q0 + 2 * h, d), (q0 + 2 * h + 1, _CDV + 8 * _NCBK + h)):
                        r = acc_reg(q, e)
                        if r[0] == "a":
                            ls.append(f"v_accvgpr_read_b32 v{t}, {r}")
                            r = f"v{t}"
                        src.append(r)
                    ls.append(f"v_cvt_pk_bf16_f32 v{d}, {src[0]}, {src[1]}")
            if _TLDS:
                # lane (g, r) writes row r, columns 16g..16g+15 (two 16-byte chunks); lane
                # l reads back row l/8 (+8), columns 8*(l%8)..+7 -- cst_wide's transposed
                # store layout. The stores are deferred (CstSched.td_def).
                ls += [
                    f"ds_write_b128 ${i_tl[0]}, v[{b}:{b + 3}]",
                    f"ds_write_b128 ${i_tl[0]}, v[{b + 4}:{b + 7}] offset:16",
                    f"ds_read_b128 v[{b}:{b + 3}], ${i_tl[1]}",
                    f"ds_read_b128 v[{b + 4}:{b + 7}], ${i_tl[1]} offset:1152",
                ]
                return ls
            if _TACC:
                # acc = C^T with interleaved B: lane (g, r) = (lane/16, lane%16) holds row r,
                # columns 16g..16g+15 as v[b..b+7]. A row_ror:8 exchange per dword pair moves
                # row bit 3 into the register index (v[b..b+3] rows 0-7, v[b+4..b+7] rows
                # 8-15; lane = (g, c8, r%8), c8 = 8-column half). An 8x8 lane transpose
                # (ds_bpermute) then puts the eight 16-byte chunks of one 128-byte row on
                # eight consecutive lanes, so each dwordx4 store coalesces like the stock one:
                # lane l writes row l/8 (+8 for the second store), cols 8*(l%8)..+7.
                _t0 = _CDV + 8 * _NCBK
                ls.append("s_nop 1")
                for k0 in (0, 2):
                    ks = (k0, k0 + 1)
                    for j, k in enumerate(ks):
                        ls.append(f"v_mov_b32_dpp v{_t0 + j}, v{b + k} row_ror:8 row_mask:0xf bank_mask:0xf")
                    for k in ks:
                        ls.append(
                            f"v_mov_b32_dpp v{b + k}, v{b + k + 4} row_ror:8 row_mask:0xf bank_mask:0xc"
                        )
                    for j, k in enumerate(ks):
                        ls.append(
                            f"v_mov_b32_dpp v{b + k + 4}, v{_t0 + j} quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0x3"
                        )
                ls += [
                    f"v_mbcnt_lo_u32_b32 v{_t0}, -1, 0",
                    f"v_mbcnt_hi_u32_b32 v{_t0}, -1, v{_t0}",
                    f"v_and_b32 v{_t0 + 1}, 7, v{_t0}",
                    f"v_lshlrev_b32 v{_t0 + 1}, 5, v{_t0 + 1}",
                    f"v_lshrrev_b32 v{_t0}, 3, v{_t0}",
                    f"v_lshl_or_b32 v{_t0}, v{_t0}, 2, v{_t0 + 1}",
                ]
                for k in range(8):
                    ls.append(f"ds_bpermute_b32 v{b + k}, v{_t0}, v{b + k}")
                ls.append("s_waitcnt lgkmcnt(0)")
                for hh in range(2):
                    ls.append(
                        f"buffer_store_dwordx4 v[{b + 4 * hh}:{b + 4 * hh + 3}], ${o_crw[p][hh]}, ${rs}, 0 offen"
                        + (f" offset:{imm}" if imm else "")
                        + _CNT
                    )
                return ls
            for e in range(4):
                d = b + 2 * e
                ls.append(
                    f"buffer_store_dwordx2 v[{d}:{d + 1}], ${o_crw[p][e]}, ${rs}, 0 offen"
                    + (f" offset:{imm}" if imm else "")
                    + _CNT
                )
            return ls

        def _nds(lines):
            """_TLDS: LDS ops among the store lines, for the graded lgkmcnt bookkeeping."""
            return sum(1 for _l in lines if _l.startswith("ds_")) if _TLDS else 0

        def tl_stores(sl, p, b):
            imm = cst_gap if sl else 0
            rs = i_cr if sl else i_cl
            return [
                f"buffer_store_dwordx4 v[{b + 4 * hh}:{b + 4 * hh + 3}], ${o_crw[p][hh]}, ${rs}, 0 offen"
                + (f" offset:{imm}" if imm else "")
                + _CNT
                for hh in range(2)
            ]

        # _RK: unit (0, 0)'s traded accumulator registers become the fold scratch of the
        # AGPR-resident units instead of two recycled pack banks. Units alternate sl, and
        # only sl = 1 units sit in AGPR, so one scratch is never needed twice at once.
        _RKS = _ACCV
        _RKSCR = _RK and _NAV >= 2 * ntb

        def rank_scr(q0):
            return _RKSCR and acc_base(q0)[0] == "a"

        def rank_src(q0):
            if not rank_scr(q0):
                return acc_reg
            return lambda q, e: f"v{_RKS + 4 * (q - q0) + e}"

        def rank_fold(ii, sl):
            """Unit (ii, sl): round each accumulator to bf16 in place (v_cvt_pk_bf16_f32,
            the compiler's own f32->bf16, then back to f32 by placement), then accumulate
            the rank-16 product into it with one bf16 MFMA per quad. The packs that follow
            read the result, so the store applies the second rounding."""
            t0 = f"v{_CDV + 8 * _NCBK}"
            t1 = f"v{_CDV + 8 * _NCBK + 1}"
            q0 = sl * nq + ii * ntb
            ls = []
            if rank_scr(q0):
                # AGPR unit: round into the VGPR scratch, fold there, pack from there
                for ji in range(ntb):
                    q = q0 + ji
                    for p in range(2):
                        s0, s1 = f"v{_RKS + 4 * ji + 2 * p}", f"v{_RKS + 4 * ji + 2 * p + 1}"
                        # cvt_pk(0, x) puts bf16(x) in the high half over a zero low
                        # half: the rounded value as an f32, in one VALU per dword
                        ls += [
                            f"v_accvgpr_read_b32 {s0}, {acc_reg(q, 2 * p)}",
                            f"v_accvgpr_read_b32 {s1}, {acc_reg(q, 2 * p + 1)}",
                            f"v_cvt_pk_bf16_f32 {s0}, 0, {s0}",
                            f"v_cvt_pk_bf16_f32 {s1}, 0, {s1}",
                        ]
                for ji in range(ntb):
                    rr = f"v[{_RKS + 4 * ji}:{_RKS + 4 * ji + 3}]"
                    if ji == ntb - 1:
                        ls.append("s_nop 1")
                    ls.append(f"v_mfma_f32_16x16x16_bf16 {rr}, ${o_rka[ii]}, ${o_rkb[sl][ji]}, {rr}")
                return ls
            for ji in range(ntb):
                q = q0 + ji
                for p in range(2):
                    r0, r1 = acc_reg(q, 2 * p), acc_reg(q, 2 * p + 1)
                    if r0[0] == "a":
                        ls += [
                            f"v_accvgpr_read_b32 {t0}, {r0}",
                            f"v_accvgpr_read_b32 {t1}, {r1}",
                            f"v_cvt_pk_bf16_f32 {t0}, {t0}, {t1}",
                            f"v_lshlrev_b32 {t1}, 16, {t0}",
                            f"v_accvgpr_write_b32 {r0}, {t1}",
                            f"v_and_b32 {t1}, 0xffff0000, {t0}",
                            f"v_accvgpr_write_b32 {r1}, {t1}",
                        ]
                    else:
                        ls += [
                            f"v_cvt_pk_bf16_f32 {r0}, 0, {r0}",
                            f"v_cvt_pk_bf16_f32 {r1}, 0, {r1}",
                        ]
            # Quad ji's MFMA follows the rounding of every later quad, so its src2 is >= 4
            # VALU past its last write; the last quad's sits behind three MFMAs plus a nop.
            for ji in range(ntb):
                f, b = acc_base(q0 + ji)
                rr = f"{f}[{b}:{b + 3}]"
                if ji == ntb - 1:
                    ls.append("s_nop 1")
                ls.append(f"v_mfma_f32_16x16x16_bf16 {rr}, ${o_rka[ii]}, ${o_rkb[sl][ji]}, {rr}")
            return ls

        def silu_lines(ii):
            """silu(gate) over unit (ii, L)'s accumulators, one dependent chain per
            element on the temp pair of chain ``k % silu_chains``."""
            out = []
            els = [(q, e) for q in range(ii * ntb, ii * ntb + ntb) for e in range(4)]
            for k, (q, e) in enumerate(els):
                t0 = _CDV + 8 * _NCBK + 2 + 2 * (k % silu_chains)
                t1 = t0 + 1
                r = acc_reg(q, e)
                x = r
                ls = []
                if r[0] == "a":
                    ls.append(f"v_accvgpr_read_b32 v{t0}, {r}")
                    x = f"v{t0}"
                ls += [
                    f"v_mul_f32 v{t1}, 0xbfb8aa3b, {x}",  # fp32(-LOG2E)
                    f"v_exp_f32 v{t1}, v{t1}",
                    f"v_add_f32 v{t1}, 1.0, v{t1}",
                    f"v_rcp_f32 v{t1}, v{t1}",
                    f"v_mul_f32 {x}, {x}, v{t1}",
                ]
                if r[0] == "a":
                    ls.append(f"v_accvgpr_write_b32 {r}, v{t0}")
                out.append((k % silu_chains, ls))
            return out

        class CstSched:
            """Paced FIFO of the accumulators the tail's MFMA stream has finished."""

            def __init__(self):
                self.sq = [[] for _c in range(max(silu_chains, 1))]  # per-chain silu lines
                self.rr = 0  # round-robin chain pointer
                self.sq_next = None  # silu lines of the unit whose pack is draining
                self.q = []  # finished store units, in MFMA order
                self.ln = []  # store lines of the unit being drained
                self.cur = None
                self.pend = {}  # interleaved: (ii, sl) -> accumulators finished
                self.bk = [_CDV + 8 * j for j in range(_NCBK)]  # banks never yet stored from
                self.old = []  # banks already sourcing stores, oldest first
                self.rk_def = []  # _RK: the folded unit whose rows/pack/store wait one unit
                self.rk_seen = False
                self.td_def = []  # _TLDS: the previous unit's stores (wait for its LDS reads first)

            def bank(self, ii, sl):
                """This unit's 8-dword pack bank, and the WAR watermark it needs. A bank
                no store has read yet needs none, and a unit's accumulators die as it
                packs them, so each traded unit hands two private banks back."""
                if self.bk:
                    b, wm = self.bk.pop(0), None
                else:  # oldest bank back: only the newer units' stores may be in flight
                    b, wm = self.old.pop(0), min((2 if _TACC else 4) * len(self.old), 60)
                    if _TLDS:
                        wm = None  # its stores issued a unit ago; VMEM reads store data at issue
                self.old.append(b)
                q0 = sl * nq + ii * ntb
                # Only when the caller has promised not to read the accumulators back.
                # A GLU caller does -- the fused store writes l1, and the epilogue then
                # builds the activation from the same registers -- so recycling them
                # there hands it registers later packs have already overwritten.
                if acc_dead and q0 + ntb <= _NAV and not (_RKSCR and q0 == 0):
                    self.bk += [_ACCV + 4 * q0, _ACCV + 4 * q0 + 8]
                return b, wm

            def done(self, mi, ii, sl, ji):
                if _CILV:
                    n = self.pend.get((ii, sl), 0) + 1
                    self.pend[(ii, sl)] = n
                    if n == ntb:
                        self.q.append((mi, ii, sl, None))
                    return
                self.q.append((mi, ii, sl, ji))

            def emit(self, mi, n=_CRATE):
                out = []
                while n > 0:
                    if not self.ln:
                        # _RKLATE: the first fold waits on the peel's fragment loads, and
                        # the peel's opening MFMAs wait on its staged reads; starting the
                        # store/fold queue 64 MFMAs late measured -2 us on qkv/proj fwd
                        # (48: -0.5/-1.7, 96: 0/-2.3, 160: +1.3/-1.1 us).
                        _dly = _RKDLY if (_RKLATE and not self.rk_seen) else 0
                        if not self.q or (mi is not None and self.q[0][0] + _CAGE + _dly > mi):
                            break
                        _, ii, sl, ji = self.q.pop(0)
                        if _CILV:
                            _b, _wm = self.bank(ii, sl)
                            if _wm is not None:
                                self.ln.append(f"s_waitcnt vmcnt({_wm})")
                        if _RK:
                            # Fold this unit, then pack + store the PREVIOUS one: its bf16
                            # MFMAs are a whole fold behind, so no XDL->VALU nops are needed.
                            if not self.rk_seen:
                                self.ln.append("s_waitcnt vmcnt(0)")  # fragments landed
                                self.rk_seen = True
                            self.ln += rank_fold(ii, sl) + self.rk_def
                            self.rk_def = []
                            if ii != self.cur:
                                self.rk_def += cst_rows(ii, ii % 2)
                                self.cur = ii
                            self.rk_def += cst_wide(ii, sl, ii % 2, _b, rank_src(sl * nq + ii * ntb))
                        elif ii != self.cur:
                            self.ln += cst_rows(ii, ii % 2)
                            self.cur = ii
                        if _RK:
                            pass
                        elif _CILV and _TLDS:
                            self.ln += cst_wide(ii, sl, ii % 2, _b)
                            if self.td_def:
                                # the previous unit's 2 reads are older than this unit's 4 LDS ops
                                self.ln += ["s_waitcnt lgkmcnt(4)"] + self.td_def + ["s_nop 0"]
                            self.td_def = tl_stores(sl, ii % 2, _b)
                            if silu_l and sl == 0 and ii < silu_l:
                                self.sq_next = silu_lines(ii)
                        elif _CILV:
                            self.ln += cst_wide(ii, sl, ii % 2, _b)
                            if silu_l and sl == 0 and ii < silu_l:
                                self.sq_next = silu_lines(ii)
                        else:
                            self.ln += cst_group(ii, sl, ji, ii % 2)
                    k = min(n, len(self.ln))
                    out += self.ln[:k]
                    self.ln = self.ln[k:]
                    n -= k
                    if not self.ln and self.sq_next:
                        # the unit's pack has read every accumulator: silu may overwrite
                        for _c, _ls in self.sq_next:
                            self.sq[_c] += _ls
                        self.sq_next = None
                if not silu_l:
                    return out
                if mi is None:
                    # back to back from here: a trans result needs one wait state
                    while any(self.sq):
                        for _c in range(len(self.sq)):
                            if self.sq[_c]:
                                _l = self.sq[_c].pop(0)
                                out.append(_l)
                                # (the round-robin may be down to one chain)
                                if _l.startswith(("v_exp_f32", "v_rcp_f32")):
                                    out.append("s_nop 0")
                    return out
                # silu_rate lines per MFMA, round-robin over the chains: a chain's next
                # line lands at least one MFMA after its last (rate <= chains)
                _left = silu_rate
                for _t in range(len(self.sq)):
                    if _left == 0:
                        break
                    _c = (self.rr + _t) % len(self.sq)
                    if self.sq[_c]:
                        out.append(self.sq[_c].pop(0))
                        _left -= 1
                        self.rr = (_c + 1) % len(self.sq)
                return out

            def flush(self):
                out = self.emit(None, 1 << 30)
                if self.td_def:
                    out += ["s_waitcnt lgkmcnt(0)"] + self.td_def
                    self.td_def = []
                if self.rk_def:
                    # last folded unit: XDL write -> VALU / accvgpr_read of its result
                    out += ["s_nop 7", "s_nop 7", "s_nop 7"] + self.rk_def
                    self.rk_def = []
                return out

        def emit_inplace(
            nxt_buf,
            g2sl,
            half=False,
            drop_s=False,
            refill=True,
            cstq=None,
            zero=False,
            pre_buf=None,
            defer=None,
            scl=None,
        ):
            """NEXT-K in-place refill, blocked-diagonal (see `_MXFP4_MBLK`); g2s takes the
            no-refill slots.  ``pre_buf`` folds this set's own prime reads into the same
            MFMA stream, so their LDS port time and latency hide in the opening MFMAs."""
            bm, bn = _MBM, _MBN
            ncol = 2 * ntb
            nib = nta // bm
            ncb = ncol // bn
            quads = []
            for D in range(nib + ncb - 1):
                for iib in range(nib):
                    cb = D - iib
                    if 0 <= cb < ncb:
                        for di in range(bm):
                            for dj in range(bn):
                                ii = iib * bm + di
                                col = cb * bn + dj
                                if half and col // ntb:
                                    continue  # R half: padding columns
                                if half and ii >= nta_h:
                                    continue  # quarter-N: M sub-tiles another wave took
                                quads.append((ii, col // ntb, col % ntb))
            if snake and not half:
                assert _MBN == 2 * ntb, "snake: a phase row has to be one whole column sweep"
                # dglu row-only: snake the column sweep row by row, so the MFMA two slots
                # after a row's last cell still reads that cell's B fragment. Phase B mirrors
                # phase A, so every phase opens on the column the previous one refilled first
                # (the late refills the phase barrier's lgkmcnt leaves in flight are read last).
                _rows = {}
                for _qd in quads:
                    _rows.setdefault(_qd[0], []).append(_qd)
                quads = []
                for _ri in sorted(_rows):
                    _rq = _rows[_ri]
                    quads += _rq[::-1] if ((_ri & 1) == (1 if nxt_buf else 0)) else _rq
            nsub_e = n_sub - 1 if drop_s else n_sub
            cells = []
            for q in quads:
                for s in range(nsub_e):
                    cells.append(q + (s,))
            mlist = []
            for ii, sl, ji, s in cells:
                tb = t_bl if sl == 0 else t_br
                sbfn = sbl_t if sl == 0 else sbr_t
                q = sl * nq + ii * ntb + ji
                oa, ob = ii % _ANG, ji
                at = t_a + ii * n_sub + s
                bt = tb + ji * n_sub + s
                sat = sa_t(s, ii // _ANG)
                sbt = sbfn(s)
                # A quad's opening k sub-step (cells run s-ascending per quad) may take the
                # src2 immediate 0 instead of its own accumulator: same result bit for bit,
                # and it makes the pre-loop AGPR clear dead.
                acc_in = "0" if (zero and s == 0) else f"${q}"
                if _TACC:  # acc = C^T: src0<->src1, scales, op_sel[0]<->op_sel[1]
                    osel = f"op_sel:[{ob & 1},{oa & 1},0] op_sel_hi:[{(ob >> 1) & 1},{(oa >> 1) & 1},0]"
                    mline = (
                        f"v_mfma_scale_f32_16x16x128_f8f6f4 ${q}, ${bt}, ${at}, {acc_in}, "
                        f"${sbt}, ${sat} {osel} cbsz:4 blgp:4"
                    )
                else:
                    osel = f"op_sel:[{oa & 1},{ob & 1},0] op_sel_hi:[{(oa >> 1) & 1},{(ob >> 1) & 1},0]"
                    mline = (
                        f"v_mfma_scale_f32_16x16x128_f8f6f4 ${q}, ${at}, ${bt}, {acc_in}, "
                        f"${sat}, ${sbt} {osel} cbsz:4 blgp:4"
                    )
                mlist.append((mline, at, bt, sat, sbt))
            last = {}
            for mi, (_ml, at, bt, sat, sbt) in enumerate(mlist):
                last[at] = mi
                last[bt] = mi
                last[sat] = mi
                last[sbt] = mi
            mid = set(t for t in last if t_a <= t < t_sc)  # operands (scales VGPR-direct)
            _pre = []  # staged in first-consumer order; the batch's WAR barrier moves to `_pbar`
            if pre_buf is not None:
                _fst = {}
                for mi, (_ml, at, bt, sat, sbt) in enumerate(mlist):
                    for rt in (at, bt, sat, sbt):
                        if rt in mid and rt not in _fst:
                            _fst[rt] = mi
                _pre = sorted((_fst[t], t) for t in mid)
            _pbar = min(len(mlist) - 1, len(_pre) + _SLOOK)
            _gset = {}
            if g2sl:
                _rfslot = set()
                _rf = set()
                for mi, (ml, at, bt, sat, sbt) in enumerate(mlist):
                    for rt in (at, bt, sat, sbt):
                        if rt in mid and last[rt] == mi and rt not in _rf:
                            _rfslot.add(mi)
                            _rf.add(rt)
                _g0 = _pbar + 1 if _pre else 0
                _free = [mi for mi in range(_g0, len(mlist)) if mi not in _rfslot]
                if gpar and n_sub == 2 and not drop_s:
                    _fp = [mi for mi in _free if mi % 2 == (gpar - 1)]
                    _free = _fp if len(_fp) >= len(g2sl) else _free
                _n = len(g2sl)
                if not (_DEFB and not half):
                    _free = _free[: max(_n, int(len(_free) * _MXFP4_G2S_SPAN))]
                _fgap = max(len(_free) // max(_n, 1), 1)
                for _k, _fi in enumerate(_free):
                    if (_k % _fgap == 0) and len(_gset) < _n:
                        _gsh = g2s_shift + (0 if _pre else g2s_shift_np)
                        _gset[min(_fi + _gsh, len(mlist) - 1)] = len(_gset)
            assert not scl or max(sc_slots) < len(mlist), "scale prefetch slot past the phase"
            # Deferred B drain (_DEFB): the previous phase's barrier left its B g2s in flight;
            # every vmem this phase issued before here is younger, so vmcnt(that count) retires
            # them, and the barrier makes the other waves' ones visible too.
            # Mid-phase scale prefetches (scl) count as they issue; the phase-end wait leaves only
            # the last 2*nsb vmem in flight, so they must all issue ahead of this phase's B g2s.
            _bw = [(defer is not None or bool(scl)) and _DEFB and refill and not half and pre_buf is None]
            _vsc = [defer or 0]
            _gB0 = _nvm(g2sl) - 2 * nsb if g2sl else 0

            def _bwait(tt, ng):
                if not _bw[0] or tt < t_bl:
                    return []
                _bw[0] = False
                return [f"s_waitcnt vmcnt({min(63, _vsc[0] + ng)})", "s_barrier"]

            out = []
            gi = 0
            refilled = set()
            _hold = []  # refills whose slot precedes the staged barrier (see below)
            _nlg = _pi = _pw = 0  # lgkm ops issued / staged reads issued / reads waited for
            _pat = {}
            for mi, (ml, at, bt, sat, sbt) in enumerate(mlist):
                while _pi < len(_pre) and min(_pre[_pi][0], _pbar) <= mi + _SLOOK:
                    _pat[_pi] = _nlg
                    out.append(ds_line(pre_buf, _pre[_pi][1]))
                    _pi += 1
                    _nlg += 1
                _due = max((r for r in range(_pw, _pi) if _pre[r][0] <= mi), default=-1)
                if _due >= 0:
                    out.append(f"s_waitcnt lgkmcnt({min(15, _nlg - 1 - _pat[_due])})")
                    _pw = _due + 1
                out.append(ml)
                if scl:
                    for _j, _l in enumerate(scl):
                        if sc_slots[_j] == mi:
                            # in VMEM order the prefetch has to stay among the loads the
                            # phase-end watermark drains, or the next phase reads it early
                            assert gi + _j < len(g2sl) + len(scl) - _WLV, "scale prefetch past the watermark"
                            if _DEFB and not half:
                                assert _nvm(g2sl[:gi]) <= _gB0, "deferred B: scale prefetch after a B g2s"
                            out.append(_l)
                            _vsc[0] += _nvm([_l])
                if refill:
                    for rt in (at, bt, sat, sbt):
                        if rt in mid and last[rt] == mi and rt not in refilled:
                            refilled.add(rt)
                            if _pre and mi <= _pbar:
                                _hold.append(ds_line(nxt_buf, rt))
                            else:
                                out += _bwait(rt, gi)
                                out.append(ds_line(nxt_buf, rt))
                                _nlg += 1
                if _pre and mi == _pbar:
                    # The peeled head's held refills read the prologue's k=1 fill. Every vmem
                    # this phase issued so far (its scale prefetches; its g2s start after this
                    # slot) is younger than that fill, and loads retire in issue order (see the
                    # deferred B drain above), so vmcnt(that count) retires the fill and leaves
                    # only the scale prefetches -- read a phase later -- in flight.
                    assert gi == 0 and cstq is None, "peeled head: vmem ahead of the staged barrier"
                    out += [f"s_waitcnt vmcnt({min(63, _vsc[0])}) lgkmcnt(0)", "s_barrier"]
                    out += _hold
                    _hold = []
                    _pw = len(_pre)
                if g2sl and mi in _gset and gi < len(g2sl):
                    out.append(g2sl[gi])
                    gi += 1
                if cstq is not None:
                    _ii, _sl, _ji, _s = cells[mi]
                    if _s == nsub_e - 1:
                        cstq.done(mi, _ii, _sl, _ji)
                    _em = cstq.emit(mi)
                    out += _em
                    _nlg += _nds(_em)
            while gi < len(g2sl):
                out.append(g2sl[gi])
                gi += 1
            if refill:
                for tt in range(t_a, NT + set_sz):  # end drain: refill still-pending temps
                    if half and t_br <= tt < t_sc:
                        continue  # R half: the variant never reads these fragments
                    if half and t_a + nta_h * n_sub <= tt < t_bl:
                        continue  # quarter-N: A fragments of another wave's M sub-tiles
                    if tt not in refilled:
                        out += _bwait(tt, gi)
                        out.append(ds_line(nxt_buf, tt))
            if cstq is not None:
                out += _CST_HAZ + cstq.flush()
            return out

        # With a 2-slot ring the next phase ds_reads the block this phase's g2s staged, from
        # chunks other waves issued, and nothing after the barrier waits on vmcnt: drain them all.
        # s_nop: keeps the first post-barrier issue off the cycle every wave leaves the barrier on
        # (lpin builds drop it: its 4 bytes would split the loop's MFMAs over two 8-byte
        # phases, and two s_nop there measured +0.5% on the big plain shapes).
        _ipend = f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})\ns_barrier" + "\ns_nop 0" * _LPBN

        # Under half_g2s the boundary body's BR g2s (issued last) fill a copy no ds_read touches,
        # so only they may stay in flight past its barrier.
        _WLVQ = min(_WLV, nsb) if half_g2s else 0
        _ipend_q = f"s_waitcnt vmcnt({_WLVQ}) lgkmcnt({_ELGK})\ns_barrier\ns_nop 0"

        # Deferred B drain: only for the full-tile body whose g2s list is (A, BL, BR) and whose
        # next phase defers its B refills behind its own wait (emit_inplace's ``defer``).
        _DEFB = defer_b_drain and _MXFP4_DEFER_B_DRAIN and not _SPLIT and not _ROT and not _COOP
        # Mid-phase scale prefetches (sc_slots): emit_inplace counts them into the deferred-B
        # wait as they issue and asserts each one issues ahead of the phase's first B g2s, so
        # "only B g2s left in flight" at the phase barrier still holds.
        _DEFB = _DEFB and (not sc_slots or _MXFP4_DEFB_SC)
        _ipend_d = f"s_waitcnt vmcnt({2 * nsb}) lgkmcnt({_ELGK})\ns_barrier" + "\ns_nop 0" * _LPBN

        def _ip(half):
            if half:
                return _ipend_q
            return _ipend_d if _DEFB else _ipend

        def _nvm(lines):
            return sum(ln.count("buffer_load") for ln in lines)

        # VGPR-direct scale prefetch: emit_sc_vgpr loads scale dwords to the pinned set (no LDS/ds_read).
        _pbsc = _PINBASE  # scale VGPRs pinned first (PINSC), at PINBASE
        _scw = 2 * n_sub  # scale dwords per operand (2 region groups x n_sub subs)
        _scwx = {1: "", 2: "x2", 4: "x4"}.get(_scw, f"x{_scw}")  # buffer_load width suffix

        _scvstep = 64 * (2 * n_sub) * 4  # lane-contig kk stride in bytes
        # A pair's two phases sit one kk stride apart, so the odd phase reads at an
        # immediate off the even phase's soffset and the pair advances once, not twice.
        _SCIMM = _KSV and not _COOP and _scvstep <= 4095

        def emit_sc_vgpr(tb, odd=False):
            p = _pbsc + tb
            o = f" offset:{_scvstep}" if (_SCIMM and odd) else ""
            _sv = i_scvoff
            if _KREV and odd:
                o, _sv = "", i_kr[3]  # the direction lives in the odd voffset
            return [
                f"buffer_load_dword{_scwx} v[{p}:{p + _scw - 1}], ${_sv}, ${i_scrsa}, ${o_sca[0]} offen{o}",
                f"buffer_load_dword{_scwx} v[{p + _scw}:{p + 2 * _scw - 1}], ${_sv}, ${i_scrsb}, ${o_sca[2]} offen{o}",
            ]

        def _scv_adv(n=1):
            if not n:
                return []
            return [
                f"s_add_u32 ${o_sca[0]}, ${o_sca[0]}, {n * _scvstep}",
                f"s_add_u32 ${o_sca[2]}, ${o_sca[2]}, {n * _scvstep}",
            ]

        # COOP 2-deep pipeline: each wave loads one group to SC_lds, s_barrier, then ds_reads A+B.
        def emit_sc_coop_g2s(buf):
            # one wave -> one group (4 dwords/lane) into SC_lds[buf] slot=wave_id.
            return [
                f"s_add_u32 m0, ${i_scgb[buf]}, 0\n"
                f"buffer_load_dwordx4 ${i_scvoff}, ${i_scrsa}, ${o_sca[0]} offen lds"
            ]

        def emit_sc_coop_ds(tb, buf):
            # ds_read this wave's A (slot wave_m) + B (slot 2+wave_n) groups from
            # SC_lds[buf] into the pinned scale set at PINBASE+tb.
            p = _pbsc + tb
            off = buf * sc_buf_stride
            _o = f" offset:{off}" if off else ""
            return [
                f"ds_read_b128 v[{p}:{p + _scw - 1}], ${i_scrb[0]}{_o}",
                f"ds_read_b128 v[{p + _scw}:{p + 2 * _scw - 1}], ${i_scrb[1]}{_o}",
            ]

        # coop phase barrier: full drain so the 1-ahead scale ds_read (lgkm, shares
        # the counter with operand ds_reads) is guaranteed complete before the next
        # phase's first MFMA.
        _ipend_coop = "s_waitcnt vmcnt(0) lgkmcnt(0)\ns_barrier"

        # deferred tail of the operand prefill: last ring slot issued after k=0 scale loads (hides latency).
        # With `apre` the caller also left k=1's A slot here, so the prologue's first wait spans
        # buf0 alone (64 KB/WG) instead of buf0 + k=1's A (96 KB): the k=0 LDS reads start one
        # A slot's worth of fill earlier and the rest of the prefill rides behind them.
        _APRE = _SPLIT or apre
        _NPRE = (nsa if _APRE else 0) + 2 * nsb

        def emit_g2s_pre():
            _bo = not _APRE
            # buf1 stages the k=1 block; when its instructions add a k-block themselves,
            # the soffset they get has to start one block lower again.
            _pk = f"{2 * _GBSK}" if _GBSK else f"${i_kstep}"
            if _KREV:
                assert _GBSK and _SCIMM and _KSV and not _SPLIT and not _COOP
                _pk = f"${i_kr[1]}"
            _sb = [
                f"s_sub_u32 ${o_ta}, ${i_sa0}, {_pk}",
                f"s_sub_u32 ${o_tbl}, ${i_sbl0}, {_pk}",
                f"s_sub_u32 ${o_tbr}, ${i_sbr0}, {_pk}",
            ]
            if not _SPLIT:
                return _sb + emit_g2s(1, o_ta, o_tbl, o_tbr, b_only=_bo)
            r = _sb + emit_g2s(1, o_ta, o_tbl, o_tbr, only_rg=0, b_only=_bo)
            if _NOD == 3:
                r += [
                    f"s_sub_u32 ${o_ta}, ${i_sa0}, 128",
                    f"s_sub_u32 ${o_tbl}, ${i_sbl0}, 128",
                    f"s_sub_u32 ${o_tbr}, ${i_sbr0}, 128",
                ]
            return r + emit_g2s(1, o_ta, o_tbl, o_tbr, only_rg=1, b_only=_bo)

        # The fragments' loads ride the fold peel when the static fold peel is the only
        # exit: issued behind its trailing-scale loads, they never sit in front of a K-loop
        # wait (from the prologue they cost qkv/proj fwd ~2 us per call). Any other shape
        # loads them in the prologue.
        _RKLATE = _RK and _KPEEL and _CST and not _RUNTIME
        _RKDLY = 64

        def rank_loads():
            L = []
            # Younger than every load the prologue waits on, older than every loop
            # g2s: each later partial wait only gets stronger. Consumed in the peel.
            # Per-lane offsets go through the pack pool, idle until the peel: lane
            # l reads rank_a row 16 ti + l%16 and rank_b row ilv*(l%16) + tj, bf16
            # 4*(l/16) .. +3 (bytes 8*(l/16)).
            _t0, _t1 = f"v{_CDV + 8 * _NCBK}", f"v{_CDV + 8 * _NCBK + 1}"
            _va, _vb = f"v{_CDV}", f"v{_CDV + 1}"
            L += [
                f"v_mbcnt_lo_u32_b32 {_t0}, -1, 0",
                f"v_mbcnt_hi_u32_b32 {_t0}, -1, {_t0}",
                f"v_lshrrev_b32 {_t1}, 4, {_t0}",
                f"v_lshlrev_b32 {_t1}, 3, {_t1}",
                f"v_and_b32 {_t0}, 15, {_t0}",
                f"v_lshl_add_u32 {_va}, {_t0}, 5, {_t1}",
                f"v_lshl_add_u32 {_vb}, {_t0}, 7, {_t1}",
            ]
            for _j in range(nta):
                L.append(
                    f"buffer_load_dwordx2 ${o_rka[_j]}, {_va}, ${i_rk[0]}, ${i_rk[2]} offen"
                    + (f" offset:{_j * 512}" if _j else "")
                )
            for _sl in range(2):
                for _j in range(ntb):
                    L.append(
                        f"buffer_load_dwordx2 ${o_rkb[_sl][_j]}, {_vb}, ${i_rk[1]}, "
                        f"${i_rk[3 + _sl]} offen" + (f" offset:{_j * 32}" if _j else "")
                    )
            return L

        _cnt0 = 2 if (_KPEEL or _OPEEL) else 0
        L = [
            f"s_sub_u32 ${o_cnt}, {_cnt0}, ${i_nval}" if _CARRY else f"s_mov_b32 ${o_cnt}, {_cnt0}",
            f"s_mov_b32 ${o_sa}, ${i_sa0}",
            f"s_mov_b32 ${o_sbl}, ${i_sbl0}",
            f"s_mov_b32 ${o_sbr}, ${i_sbr0}",
        ]
        for g in range(4):
            L.append(f"s_mov_b32 ${o_sca[g]}, ${i_sca0[g]}")
        if _ROT:
            for t in range(3):
                for j in range(3):
                    L.append(f"s_mov_b32 ${o_pod[t][j]}, ${i_od[t][(j + 1) % 3]}")
            for t in range(2):
                q = o_nq[t]
                L.append(f"v_mov_b32 ${q[0]}, ${i_qu[t]}")
                L.append(f"v_lshlrev_b32 ${q[1]}, 1, ${i_qu[t]}")
                L.append(f"v_mov_b32 ${q[2]}, 0")
            L += emit_bases(0) + emit_bases(1)
        # in-place double-buffer prologue: read buf0 (k=0) into set0 before the loop.
        if _COOP:
            L += emit_g2s_pre()
            L.append("s_waitcnt vmcnt(0) lgkmcnt(0)")
            L.append("s_barrier")
            L += emit_ds(0, 0)
            L += emit_sc_coop_g2s(0)
            L += _scv_adv()
            if (ki is None) or (ki >= 2):
                L += emit_sc_coop_g2s(1)
                L += _scv_adv()
            L.append("s_waitcnt vmcnt(0)")
            L.append("s_barrier")
            L += emit_sc_coop_ds(0, 0)
            L.append("s_waitcnt lgkmcnt(0)")
        else:
            # VGPR-direct scale prologue: set A = phase-A iter0 scales.
            L += emit_sc_vgpr(0) + _scv_adv()
            L += emit_g2s_pre()
            # The k=1 fill is still the only vmem in flight and lands in a slot the loop
            # reads a phase later, so it can ride behind a watermark the CALLER picks --
            # but only where the peeled head phase stands between here and that read.
            L.append(f"s_waitcnt vmcnt({_NPRE}) lgkmcnt(0)")
            L.append("s_barrier")
            if _RK and not _RKLATE:
                L += rank_loads()
            if not _PSTAGE:
                # No head phase here: the loop's opening phase refills set1 straight out of
                # the k=1 slot, so this drain has to count that whole fill. A watermark over
                # it leaves the earliest A fragments reading the slot before the DMA lands.
                L += emit_ds(0, 0)
                L.append("s_waitcnt vmcnt(0) lgkmcnt(0)")
                L.append("s_barrier")
            elif not k1_watermark:
                L.append("s_waitcnt vmcnt(0)")
                L.append("s_barrier")
        # K%256 (odd KI): the do-while processes 256-blocks in PAIRS; an odd trailing block is an MFMA tail (or _OPEEL).
        _has_loop = _RUNTIME or (ki >= 2)
        _has_tail = (ki is not None) and bool(ki & 1) and not _OPEEL

        if _has_loop:
            # unroll-2 body (phase A even-k, phase B odd-k); scale loads lead the mfma stream.
            def emit_phase_a(half, zero=False, pre_buf=None):
                # phase A: consume set0; g2s P+2 -> LDS0, ds_read P+1 (LDS1) -> set1.
                _scb[0] = 0
                if _COOP:
                    _scA = emit_sc_coop_g2s(0) + emit_sc_coop_ds(nsct, 1)
                else:
                    _scA = emit_sc_vgpr(nsct)
                _gA = emit_g2s(0, o_sa, o_sbl, o_sbr, half and half_g2s)
                if _ROT:  # rotate first (phase A's own g2s dest is the new head)
                    _gA = emit_rot() + mix_g2s(_gA, emit_bases(0))
                if sc_slots and not _COOP:
                    return emit_inplace(1, _gA, half, zero=zero, pre_buf=pre_buf, scl=_scA) + _scv_adv(
                        0 if _SCIMM else 1
                    )
                return (
                    _scA
                    + emit_inplace(1, _gA, half, zero=zero, pre_buf=pre_buf, defer=_nvm(_scA))
                    + _scv_adv(0 if _SCIMM else 1)
                )

            def emit_bsoff():
                # phase B's g2s soffsets (this pair's odd 256-K block); with the buf skew
                # its instructions add the block themselves and phase A's soffsets serve.
                if _GBSK:
                    return []
                return [
                    f"s_add_u32 ${o_ta}, ${o_sa}, ${i_kstep}",
                    f"s_add_u32 ${o_tbl}, ${o_sbl}, ${i_kstep}",
                    f"s_add_u32 ${o_tbr}, ${o_sbr}, ${i_kstep}",
                ]

            def emit_acc_clear(lo, hi):
                # Explicit clear for accumulators no src2-immediate MFMA reaches (see emit_head).
                ls = []
                for q in range_constexpr(lo, hi):
                    for e in range_constexpr(4):
                        r = acc_reg(q, e)
                        ls.append(f"v_accvgpr_write_b32 {r}, 0" if r[0] == "a" else f"v_mov_b32 {r}, 0")
                return ls

            def emit_head(half, l_head=7, pre_buf=None):
                """Peeled copy of the first phase A with the accumulators written rather than
                accumulated, then a jump into the loop body at phase B.  The dynamic phase
                order (A B A B ...) and the trip count are unchanged, so every soffset/ring
                rotation still advances exactly once per phase."""
                B = emit_phase_a(half, zero=True, pre_buf=pre_buf)
                if half and _has_tail:
                    # The R half sits out this body but the shared tail still accumulates into it.
                    B += emit_acc_clear(nq, NT)
                return B + [_ip(half)] + emit_bsoff() + [f"s_branch {l_head}f"]

            def _mid_sync(lines):
                n = _MXFP4_MID_SYNC
                if not n or len(lines) < 2 * (n + 1):
                    return lines
                out, step = [], len(lines) // (n + 1)
                for i in range(n + 1):
                    out += lines[i * step : (i + 1) * step if i < n else len(lines)]
                    if i < n:
                        out.append("s_barrier")
                return out

            def emit_loop(lbl, half, l_head=7, early_sc=False):
                B = [f".p2align {lpin[0]}"] + ["s_nop 0"] * (lpin[1] // 4) if lpin else []
                B += [f"{lbl}:"]
                B += _mid_sync(emit_phase_a(half))
                B.append(_ip(half))
                B += emit_bsoff()
                if _ZACC:
                    B.append(f"{l_head}:")  # loop entry for the peeled head phase A
                # phase B: consume set1; g2s P+2 -> LDS1, ds_read P+1 (LDS0) -> set0.
                _scb[0] = nsct
                if _COOP:
                    _scB = emit_sc_coop_g2s(1) + emit_sc_coop_ds(0, 0)
                else:
                    _scB = emit_sc_vgpr(0, odd=True)
                _bs = (o_sa, o_sbl, o_sbr) if _GBSK else (o_ta, o_tbl, o_tbr)
                _gB = emit_g2s(1, *_bs, half and half_g2s)
                if _ROT:
                    _gB = mix_g2s(_gB, emit_bases(1))
                if sc_slots and not _COOP:
                    B += _mid_sync(emit_inplace(0, _gB, half, scl=_scB))
                else:
                    B += _scB + _mid_sync(emit_inplace(0, _gB, half, defer=_nvm(_scB)))
                if _KREV:
                    B += [
                        f"s_add_u32 ${o_sca[0]}, ${o_sca[0]}, ${i_kr[2]}",
                        f"s_add_u32 ${o_sca[2]}, ${o_sca[2]}, ${i_kr[2]}",
                    ]
                else:
                    B += _scv_adv(2 if _SCIMM else 1)
                _adv = []
                for _so in (o_sa, o_sbl, o_sbr):
                    if _KREV:
                        _adv.append(f"s_add_u32 ${_so}, ${_so}, ${i_kr[0]}")
                    elif _KSV:
                        _adv.append(f"s_add_u32 ${_so}, ${_so}, {2 * _KSV}")
                    else:
                        _adv.append(f"s_add_u32 ${_so}, ${_so}, ${i_kstep}")
                        _adv.append(f"s_add_u32 ${_so}, ${_so}, ${i_kstep}")
                # The counter started at (first - bound), so its own carry-out is the exit.
                _adv.append(f"s_add_u32 ${o_cnt}, ${o_cnt}, 2")
                if not _CARRY:
                    _loop_bound = o_npv if _RTPEEL else (o_sct if _RUNTIME else i_nval)
                    _adv.append(f"s_cmp_lt_u32 ${o_cnt}, ${_loop_bound}")
                B += (_adv + [_ip(half)]) if adv_pre else ([_ip(half)] + _adv)
                B.append(f"s_cbranch_scc0 {lbl}b" if _CARRY else f"s_cbranch_scc1 {lbl}b")
                # Loop exit (fall-through): the last phase's deferred B g2s retire here, so no
                # tail, peel or code after the asm block ever sees one in flight. ``early_sc``:
                # the folded peel's trailing scale loads issue here instead, and the peel's own
                # opening wait + barrier (a count over them: they are younger than every g2s)
                # is that drain.
                if early_sc:
                    return B + emit_sc_vgpr(nsct)
                return B + (["s_waitcnt vmcnt(0)", "s_barrier"] if _DEFB and not half else [])

            def emit_peel(half):
                # Peeled last iteration: keeps phase A's refill + scale prefetch, drops the g2s (past K's end).
                B = [f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})", "s_barrier"]
                _scb[0] = 0
                if _KREV:
                    # A reverse walk's scale soffset ends below the region base here: rebias
                    # it (SGPR math wraps; the buffer address would not) and read at the odd voff.
                    B += [
                        f"s_add_u32 ${o_sca[0]}, ${o_sca[0]}, ${i_kr[4]}",
                        f"s_add_u32 ${o_sca[2]}, ${o_sca[2]}, ${i_kr[4]}",
                    ]
                    B += emit_sc_vgpr(nsct, odd=True) + emit_inplace(1, [], half)
                else:
                    B += emit_sc_vgpr(nsct) + emit_inplace(1, [], half)
                B.append(f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})")
                _scb[0] = nsct
                B += emit_inplace(0, [], half, drop_s=bool(half_k) or not full_peel, refill=False)
                return B

            def emit_peel_fold(half, sw=0, early_sc=False):
                """Peeled last iteration with the C store folded into its MFMA stream, so each
                accumulator is final after n_st MFMAs and its stores ride all the later ones.
                Per-accumulator MFMA order is unchanged, so C is bit-identical."""
                nsl = 1 if half else 2
                nta_e = nta_h if half else nta
                n_tail = 1 if half_k else n_sub  # sub-steps taken from the block after sw
                n_st = n_sub + n_tail  # MFMA sub-steps this peel consumes per accumulator
                cq = CstSched()
                sc_f, sc_t = (0, nsct) if sw == 0 else (nsct, 0)

                def aw(ii, s):  # rolling A window: k sub-steps + the trailing block's
                    return t_a + (ii % 2) * (n_sub + 2) + s

                def b1(sl, ji, s):  # trailing block's B: sub-step 0 in the A window's spare
                    if s == 0:  # slots (or _XB0 when it has none), the rest after them
                        base = t_x + (n_sub - 1) * 2 * ntb if _XB0 else t_a + _AWIN
                        return base + sl * ntb + ji
                    return t_x + (s - 1) * 2 * ntb + sl * ntb + ji

                def rd_a(ii, s):
                    buf, ss = (sw, s) if s < n_sub else (1 - sw, s - n_sub)
                    return f"ds_read_b128 ${aw(ii, s)}, ${i_ab[buf][ss]} offset:{ii * ts_a}"

                def rd_b1(sl, ji, s):
                    bb, bo = b_rd(sl, 1 - sw, s, ji)
                    return f"ds_read_b128 ${b1(sl, ji, s)}, ${bb} offset:{bo}"

                def mfl(ii, sl, ji, s):
                    q = sl * nq + ii * ntb + ji
                    oa, ob = ii % _ANG, ji
                    se = s if s < n_sub else s - n_sub
                    scb = sc_f if s < n_sub else sc_t
                    at = aw(ii, s)
                    bt = (t_bl if sl == 0 else t_br) + ji * n_sub + se if s < n_sub else b1(sl, ji, se)
                    sat = t_sc + scb + (ii // _ANG) * n_sub + se
                    sbt = t_sc + scb + (2 + sl) * n_sub + se
                    if _TACC:  # acc = C^T (swap operands/scales/op_sel)
                        osel = f"op_sel:[{ob & 1},{oa & 1},0] op_sel_hi:[{(ob >> 1) & 1},{(oa >> 1) & 1},0]"
                        return (
                            f"v_mfma_scale_f32_16x16x128_f8f6f4 ${q}, ${bt}, ${at}, ${q}, "
                            f"${sbt}, ${sat} {osel} cbsz:4 blgp:4"
                        )
                    osel = f"op_sel:[{oa & 1},{ob & 1},0] op_sel_hi:[{(oa >> 1) & 1},{(ob >> 1) & 1},0]"
                    return (
                        f"v_mfma_scale_f32_16x16x128_f8f6f4 ${q}, ${at}, ${bt}, ${q}, "
                        f"${sat}, ${sbt} {osel} cbsz:4 blgp:4"
                    )

                _rq = [(s * ntb, rd_a(0, s)) for s in range(n_sub, n_st)]  # row 0 reuses live regs
                for sl in range(nsl):
                    for s in range(n_tail):
                        for ji in range(ntb):
                            _rq.append((sl * n_st * ntb + (n_sub + s) * ntb + ji, rd_b1(sl, ji, s)))
                _rq.sort(key=lambda r: r[0])
                _RLOOK = _SLOOK
                _sg = {"n": 0, "i": 0, "lgk": 0, "vm": False, "at": {}}

                def stage(j):
                    """Issue row 0's staged reads up to _RLOOK MFMAs ahead of MFMA ``j``, then
                    the waits MFMA ``j`` needs.  lgkmcnt retires in order, so a read's issue
                    slot is all the accounting a partial wait takes."""
                    ls = []
                    while _sg["i"] < len(_rq) and _rq[_sg["i"]][0] <= j + _RLOOK:
                        _sg["at"][_sg["i"]] = _sg["n"]
                        ls.append(_rq[_sg["i"]][1])
                        _sg["i"] += 1
                        _sg["n"] += 1
                    due = [r for r in range(_sg["i"]) if _rq[r][0] <= j]
                    if due and due[-1] + 1 > _sg["lgk"]:
                        ls.append(f"s_waitcnt lgkmcnt({_sg['n'] - 1 - _sg['at'][due[-1]]})")
                        _sg["lgk"] = due[-1] + 1
                    if not _sg["vm"] and j >= n_sub * ntb:
                        # trailing scales; no store in flight (the rank fragments, younger, may be)
                        ls.append(f"s_waitcnt vmcnt({(nta + 2 * ntb) if _RKLATE else 0})")
                        _sg["vm"] = True
                    return ls

                if early_sc:  # trailing scales already in flight (emit_loop's exit)
                    assert sw == 0
                    B = [f"s_waitcnt vmcnt({_nvm(emit_sc_vgpr(sc_t))}) lgkmcnt(0)", "s_barrier"]
                else:
                    B = ["s_waitcnt vmcnt(0) lgkmcnt(0)", "s_barrier"]
                    B += emit_sc_vgpr(sc_t)
                if _RKLATE:
                    B += rank_loads()
                mi = 0
                for ii in range(nta_e):
                    if ii:
                        B.append("s_waitcnt lgkmcnt(0)")
                    j = 0
                    for sl in range(nsl):
                        # k sub-step outer: the tail's per-accumulator chain is shorter than the body's, so blocked-diagonal it.
                        for s in range(n_st):
                            for ji in range(ntb):
                                if not ii:
                                    B += stage(j)
                                B.append(mfl(ii, sl, ji, s))
                                if s == n_st - 1:
                                    cq.done(mi, ii, sl, ji)
                                _em = cq.emit(mi)
                                B += _em
                                _sg["n"] += _nds(_em)
                                mi += 1
                                j += 1
                                if j == _ARD and ii + 1 < nta_e:
                                    for ss in range(n_st):
                                        B.append(rd_a(ii + 1, ss))
                                    if not ii:
                                        _sg["n"] += n_st
                B += _CST_HAZ + cq.flush()
                return B

            def emit_peel_rt(half, lbl, l_clr=8, l_end=9, l_head=7, l_body=None):
                """Hw-loop stopped two phases early plus the peeled copy, for a runtime trip
                count. The peel consumes k-blocks already in LDS, so it issues no g2s and
                an in-flight store cannot serialise a wait through the unified vmcnt.
                A trip count too small for the loop also skips the src2-immediate head, so
                that branch clears the accumulators itself."""
                B = [
                    f"s_cmp_lt_u32 ${i_nval}, 4",
                    f"s_cbranch_scc1 {l_clr if _ZACC else lbl}f",
                ]
                if _ZACC:
                    B += emit_head(half, l_head)
                B += emit_loop(l_body if l_body is not None else ("2" if half else "1"), half, l_head)
                B.append(f"{lbl}:")
                B.append(f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})")
                B.append("s_barrier")
                _scb[0] = 0
                B += emit_sc_vgpr(nsct) + emit_inplace(1, [], half)
                B.append(f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})")
                _scb[0] = nsct
                B += emit_inplace(0, [], half, refill=False, cstq=CstSched())
                if _ZACC:
                    # kept out of line so the loop-taken path never fetches through it
                    B += (
                        [f"s_branch {l_end}f", f"{l_clr}:"]
                        + emit_acc_clear(0, nq_h if half else NT)
                        + [f"s_branch {lbl}b", f"{l_end}:"]
                    )
                return B

            def emit_runtime_zero(half):
                """Drain speculative prologue traffic and materialize zero accumulators.

                An empty group runs no MFMA at all, so nothing has written the
                accumulators -- not even the src2-immediate head.  They have to be
                cleared explicitly before the store drains them, or the group writes
                out whatever the previous tile left in the AGPRs."""
                B = ["s_waitcnt vmcnt(0) lgkmcnt(0)"]
                if not _CST:
                    return B
                B += emit_acc_clear(0, nq_h if half else NT)
                cq = CstSched()
                mi = 0
                for ii in range(nta_h if half else nta):
                    for sl in range(1 if half else 2):
                        for ji in range(ntb):
                            cq.done(mi, ii, sl, ji)
                            mi += 1
                return B + _CST_HAZ + cq.flush()

            def emit_runtime_odd_tail(half, no_loop=False):
                """Consume the staged final phase-A block without issuing a refill.

                Set 0 already holds this block's scales on both entries -- the nval=1 one
                still carries the prologue's set, and the loop runs an even phase count
                here, so the ring lands back on set 0 with its last prefetch aimed at this
                block (the compile-time odd tail relies on the same thing).  Reloading them
                is not merely redundant: the load goes to the OTHER ping-pong set, which
                nothing below reads, and it is still in flight when the block ends.

                ``no_loop`` marks the nval=1 entry: it has not run the src2-immediate head,
                so under _ZACC the accumulators have to be materialized here.  Without
                _ZACC they arrive as tied zero operands and need no clear."""
                _scb[0] = 0
                B = ["s_waitcnt vmcnt(0) lgkmcnt(0)"]
                if no_loop and _ZACC:
                    B += emit_acc_clear(0, nq_h if half else NT)
                # The g2s that staged this block is per-wave: s_waitcnt retires only the
                # issuing wave's loads, while the ds_reads below consume LDS the whole
                # workgroup filled.
                B.append("s_barrier")
                return B + emit_inplace(
                    0,
                    [],
                    half,
                    refill=False,
                    cstq=CstSched() if _CST else None,
                )

            def emit_runtime(half, tag):
                """Uniform zero/even/odd dispatcher for a raw count of 256-K phases."""
                bound = o_npv if _RTPEEL else o_sct
                base = 30 if half else 5
                (
                    zero,
                    even,
                    odd_tail,
                    even_peel,
                    done,
                    odd_one,
                    p_clr,
                    p_end,
                    h_odd,
                    h_even,
                    h_peel,
                    b_odd,
                    b_even,
                    b_peel,
                ) = range(base, base + 14)
                B = [
                    f"s_cmp_eq_u32 ${i_nval}, 0",
                    f"s_cbranch_scc1 {zero}f",
                    f"s_and_b32 ${o_par}, ${i_nval}, 1",
                    f"s_cmp_eq_u32 ${o_par}, 0",
                    f"s_cbranch_scc1 {even}f",
                    f"s_sub_u32 ${bound}, ${i_nval}, 1",
                    f"s_cmp_eq_u32 ${bound}, 0",
                    f"s_cbranch_scc1 {odd_one}f",
                ]
                # nval >= 3 and odd: the loop runs, so it needs the same accumulator
                # init every other branch gets.
                if _ZACC:
                    B += emit_head(half, h_odd)
                B += emit_loop(b_odd, half, h_odd)
                B.append(f"{odd_tail}:")
                B += emit_runtime_odd_tail(half)
                B += [f"s_branch {done}f", f"{odd_one}:"]
                B += emit_runtime_odd_tail(half, no_loop=True)
                B += [f"s_branch {done}f", f"{even}:"]
                if _RTPEEL:
                    B.append(f"s_sub_u32 ${bound}, ${i_nval}, 2")
                    B += emit_peel_rt(half, even_peel, p_clr, p_end, h_peel, b_peel)
                else:
                    B.append(f"s_mov_b32 ${bound}, ${i_nval}")
                    B += emit_loop(b_even, half, h_even)
                B += [f"s_branch {done}f", f"{zero}:"]
                B += emit_runtime_zero(half)
                B.append(f"{done}:")
                return B

            def emit_peel_odd(half):
                """Odd trip count (so a 128-tail K only): peel the last full pair's phase A
                so the trailing half k-block merges into the phase behind it, giving the
                fused store an even KI's whole-peel window. The peeled phase A is a copy."""
                # Inside the loop a pair's scale advance belongs to phase B; out here this
                # phase A stands alone and the trailing half block reads one step past it.
                return emit_phase_a(half) + _scv_adv(1 if _SCIMM else 0) + emit_peel_fold(half, sw=1)

            # Boundary N-block variant: same drain/barrier sequence, R-half MFMAs dropped.
            if half_n is not None:
                L.append(f"s_cmp_lg_u32 ${i_hn}, 0")
                L.append("s_cbranch_scc1 3f")
            _peel = emit_peel_fold if _CST else emit_peel

            def emit_body(lbl, half):
                if _RUNTIME:
                    return emit_runtime(half, lbl)
                _esc = bool(_KPEEL and _CST and _DEFB and not half and not _KREV)
                B = (emit_head(half, pre_buf=0 if _PSTAGE else None) if _ZACC else []) + emit_loop(
                    "2" if half else "1", half, early_sc=_esc
                )
                if _KPEEL:
                    B += emit_peel_fold(half, early_sc=True) if _esc else _peel(half)
                elif _OPEEL:
                    B += emit_peel_odd(half)
                return B

            L += emit_body("5", False)
            if half_n is not None:
                L.append("s_branch 4f")
                L.append("3:")
                L += emit_body("6", True)
                L.append("4:")

        if _has_tail:
            # odd-KI trailing phase-A (MFMA-only): operands + set0 scales already staged, just drain and run.
            L.append("s_waitcnt vmcnt(0) lgkmcnt(0)")
            _scb[0] = 0
            _nst = n_sub - 1 if half_k else n_sub
            _cq = CstSched() if _CST else None
            _mi = 0
            _bm, _bn = _MBM, _MBN  # match loop-body block (see emit_inplace)
            _ncol = 2 * ntb
            _nib = nta // _bm
            _ncb = _ncol // _bn
            for _D in range(_nib + _ncb - 1):
                for _iib in range(_nib):
                    _cb = _D - _iib
                    if 0 <= _cb < _ncb:
                        for _di in range(_bm):
                            for _dj in range(_bn):
                                for _s in range(_nst):
                                    _ii = _iib * _bm + _di
                                    _col = _cb * _bn + _dj
                                    _sl = _col // ntb
                                    _ji = _col % ntb
                                    _tb = t_bl if _sl == 0 else t_br
                                    _sbfn = sbl_t if _sl == 0 else sbr_t
                                    _q = _sl * nq + _ii * ntb + _ji
                                    _oa, _ob = _ii % _ANG, _ji
                                    _at = t_a + _ii * n_sub + _s
                                    _bt = _tb + _ji * n_sub + _s
                                    _sat = sa_t(_s, _ii // _ANG)
                                    _sbt = _sbfn(_s)
                                    # tail-only body (no loop ran): its opening sub-step is the
                                    # quad's first MFMA, so it can carry the src2 immediate 0.
                                    _ai = "0" if (_ZACC and not _has_loop and _s == 0) else f"${_q}"
                                    if _TACC:  # acc = C^T (swap operands/scales/op_sel)
                                        _osel = (
                                            f"op_sel:[{_ob & 1},{_oa & 1},0] "
                                            f"op_sel_hi:[{(_ob >> 1) & 1},{(_oa >> 1) & 1},0]"
                                        )
                                        L.append(
                                            f"v_mfma_scale_f32_16x16x128_f8f6f4 ${_q}, ${_bt}, "
                                            f"${_at}, {_ai}, ${_sbt}, ${_sat} {_osel} cbsz:4 blgp:4"
                                        )
                                    else:
                                        _osel = (
                                            f"op_sel:[{_oa & 1},{_ob & 1},0] "
                                            f"op_sel_hi:[{(_oa >> 1) & 1},{(_ob >> 1) & 1},0]"
                                        )
                                        L.append(
                                            f"v_mfma_scale_f32_16x16x128_f8f6f4 ${_q}, ${_at}, "
                                            f"${_bt}, {_ai}, ${_sat}, ${_sbt} {_osel} cbsz:4 blgp:4"
                                        )
                                    if _cq is not None:
                                        if _s == _nst - 1:
                                            _cq.done(_mi, _ii, _sl, _ji)
                                        L += _cq.emit(_mi)
                                    _mi += 1
            if _cq is not None:
                L += _CST_HAZ + _cq.flush()
        # Every exit can leave ds_reads in flight: a phase barrier waits only to lgkmcnt(_ELGK), and the
        # last phase still prefetches the next k-block's operands into this block's temps. LLVM cannot see
        # them, so it takes the temps for dead outputs and hands their VGPRs to the next value it computes
        # -- which a late LDS return then overwrites (AIMA-354: the dglu epilogue's row index, under
        # concurrent HBM traffic). Retire them before the registers are given back.
        L.append("s_waitcnt lgkmcnt(0)")
        if tail_drain:
            # ... and the last MFMAs' results settle before compiler VALU reads them
            # (an XDL-write -> VALU-read gap the hazard recognizer cannot see in asm).
            L += ["s_waitcnt vmcnt(0) lgkmcnt(0)", "s_nop 15", "s_nop 15"]
        # ── register pinning (PIN + PINSC): scales LOW (PINBASE), then the traded
        # accumulator slice, then whatever frags did not move to AGPR ──
        # Bypasses the LLVM RA "Cannot decrease cascade number" crash and aligns
        # the scale literals to the PINBASE base that emit_sc_vgpr writes.  The trade
        # swaps equal dword counts, so _CDV -- and the whole arch-VGPR extent -- is
        # exactly where it was before any accumulator moved.
        _vtmp = ["=&v"] * ntmp2
        bv = _PINBASE
        _trd = 0  # fragment tuples traded into AGPR, stacked above the AGPR accumulators
        for s in range(NSET):
            order = list(range(ntmp))
            _nsc2 = nsct * 2  # 2 ping-pong scale sets (VGPR-direct)
            for j in range(_nsc2):
                _vtmp[s * set_sz + ntmp + j] = f"=&{{v{bv}}}"
                bv += 1
            bv += 4 * _NAV  # the accumulator tuples traded into arch VGPR sit here
            for j in order:  # frags: vector<4xi32> = 4 registers of the file they landed in
                if _trd < _NAV:
                    _ab = 4 * (NT - _NAV + _trd)
                    _vtmp[s * set_sz + j] = f"=&{{a[{_ab}:{_ab + 3}]}}"
                    _trd += 1
                else:
                    _vtmp[s * set_sz + j] = f"=&{{v[{bv}:{bv + 3}]}}"
                    bv += 4
        _vtmp += ["=&v"] * _nvx  # split: rotating ds_read bases + ring offsets
        cons = ",".join(
            (
                [f"={'&' if f == 'v' else ''}{{{f}[{b}:{b + 3}]}}" for f, b in map(acc_base, o_acc)]
                if (_CST or _ZACC)
                else ["=a"] * NT
            )
            + _vtmp
            + ["=&s"] * (12 + (10 if _ROT else 0))  # cnt+3soff+3tmp+4scsoff+1sctmp(+ring)
            + ((["=&s"] + ["=&v"] * 8) if _CST else [])  # fused store scratch
            + [f"=&{{v{_CDV + j}}}" for j in range(_NCDV)]  # wide store data pool
            + (["=&s"] if _RTPEEL else [])  # runtime peel loop bound
            + (["=&s"] if _RUNTIME else [])  # runtime dispatch parity scratch
            # rank fold fragments, pinned right above the pack pool (an unpinned 64-bit
            # early-clobber here trips the same RA cascade assert the pinning avoids)
            + (
                [f"=&{{v[{_CDV + _NCDV + 2 * j}:{_CDV + _NCDV + 2 * j + 1}]}}" for j in range(nta + 2 * ntb)]
                if _RK
                else []
            )
            + ["v"] * ((nbuf + 2 * nbuf_b) * n_sub)  # a(nbuf)/bl/br(nbuf_b) ds_read bases
            + ["s"] * (nbuf + 2 * nbuf_b)  # g2s dest bases
            + ["v"] * (nsa + nsb)  # voffsets
            + ["s", "s", "s", "v", "s"]  # rsrc_a, rsrc_b, kstep, scv, nval
            + ["s", "s", "s"]  # operand soffset inits A/BL/BR
            + ["v"] * _nscbuf  # scale LDS read base (reserved)
            + ["s"] * _nscbuf  # scale LDS g2s dest base (reserved)
            + ["s", "s"]  # scale rsrc A, B
            + ["v"]  # scale voffset
            + ["s", "s", "s", "s"]  # scale soffset inits (A-g0, A-g1, BL, BR)
            + (["s"] if half_n is not None else [])  # half-N variant selector
            + ["s"] * (3 * _NOD)  # odd-ring g2s dest bases
            + (["v"] * 2 if _ROT else [])  # odd-ring per-lane slot strides
            + (["s", "s", "v", "s"] if _CST else [])  # C SRDs (L,R), voffset, row bytes
            + (["v"] * (2 * nbuf_b * n_sub) if _BSPL else [])  # even-region B bases
            + (["s", "s", "s", "s", "s"] if _RK else [])  # rank fragment addressing
            + (["v", "v"] if _TLDS else [])  # l1 transpose staging addresses
            + (["s", "s", "s", "v", "s"] if _KREV else [])  # per-tile K direction
            + ([] if _ZACC else [str(q) for q in o_acc])  # tied accs (src2 imm 0 instead)
            # The K-loop's own s_cmp/carry rewrites SCC. Without the clobber a caller that
            # wraps this body in a loop keeps its back-edge condition in SCC across the blob.
            + ["~{scc}"]
        )
        st = (
            "!llvm.struct<("
            + ", ".join(
                ["vector<4xf32>"] * NT
                + (["vector<4xi32>"] * ntmp + ["i32"] * nsct + ["i32"] * _scextra) * NSET
                + ["i32"] * _nvx
                + ["i32"] * (12 + (10 if _ROT else 0))
                + ["i32"] * (9 if _CST else 0)
                + ["i32"] * _NCDV
                + ["i32"] * (1 if _RTPEEL else 0)
                + ["i32"] * (1 if _RUNTIME else 0)
                + ["vector<2xi32>"] * ((nta + 2 * ntb) if _RK else 0)
            )
            + ")>"
        )
        asm = "\n".join(["s_nop 0"] * pad_nops + L)
        ins = []
        for b in range_constexpr(nbuf):  # A pool
            for s in range_constexpr(n_sub):
                ins.append(_raw(a_base[b][s]))
        for fr in (bl_base, br_base):  # B pool
            for b in range_constexpr(nbuf_b):
                for s in range_constexpr(n_sub):
                    ins.append(_raw(fr[b][s]))
        for b in range_constexpr(nbuf):  # g2s A dest
            ins.append(_raw(abase[b]))
        for fr in (blbase, brbase):  # g2s B dest
            for b in range_constexpr(nbuf_b):
                ins.append(_raw(fr[b]))
        for v in gl_a:
            ins.append(_raw(v))
        for v in gl_b:
            ins.append(_raw(v))
        ins.append(_raw(rsrc_a))
        ins.append(_raw(rsrc_b))
        ins.append(_raw(kstep))
        ins.append(_raw(scv))
        ins.append(_raw(nval))
        ins.append(_raw(soff0))
        ins.append(_raw(soff0_bl))
        ins.append(_raw(soff0_br))
        for b in range_constexpr(_nscbuf):
            ins.append(_raw(sc_rb[b]))  # scale LDS read base (reserved)
        for b in range_constexpr(_nscbuf):
            ins.append(_raw(sc_gb[b]))  # scale LDS g2s dest base (reserved)
        ins.append(_raw(sc_rsa))
        ins.append(_raw(sc_rsb))  # scale rsrc
        ins.append(_raw(sc_voff))  # scale voffset
        for g in range_constexpr(4):
            ins.append(_raw(sc_soff0[g]))  # scale soffset inits
        if half_n is not None:
            ins.append(_raw(half_n))
        if _SPLIT:
            for _fr in range_constexpr(3):
                for _j in range_constexpr(_NOD):
                    ins.append(_raw(split[_fr][_j]))  # odd-ring g2s dest bases
            if _ROT:
                ins.append(_raw(split[3]))
                ins.append(_raw(split[4]))  # odd-ring slot strides (A, B)
        if _CST:
            for _ci in range_constexpr(4):
                ins.append(_raw(cst[_ci]))  # C SRD L/R, per-lane voffset, row bytes
        if _BSPL:
            for _fr in b_base_even:  # even-region B bases (BL, BR)
                for _b in range_constexpr(nbuf_b):
                    for _s in range_constexpr(n_sub):
                        ins.append(_raw(_fr[_b][_s]))
        if _RK:
            for _v in rank:
                ins.append(_raw(_v))  # SRD a/b, soffset a/bl/br, voffset a/b
        if self.tacc and tacc_lds is not None:
            for _v in tacc_lds:
                ins.append(_raw(_v))  # l1 transpose staging write / read address
        if krev is not None:
            for _v in krev:
                ins.append(_raw(_v))  # K direction: g2s adv, pre skew, scale adv, odd scale voff
        if not _ZACC:
            for q in range_constexpr(nq):
                ins.append(_raw(cL[q]))
            for q in range_constexpr(nq):
                ins.append(_raw(cR[q]))
        r = _llvm.inline_asm(ir.Type.parse(st), ins, asm, cons, has_side_effects=True)
        o = [Vec(_llvm.extractvalue(ir.Type.parse("vector<4xf32>"), r, [q])) for q in range_constexpr(nq * 2)]
        return o[:nq], o[nq:]

    def call_mxfp4_wholeloop_rmask(
        self,
        a_base,
        bl_base,
        br_base,
        ts_a,
        ts_b,
        abase,
        blbase,
        brbase,
        gl_a,
        gl_b,
        rsrc_a,
        rsrc_b,
        kstep,
        scv,
        cL,
        cR,
        n_sub,
        nsa,
        nsb,
        nval,
        soff0,
        soff0_bl,
        soff0_br,
        sc_rb,
        sc_gb,
        sc_rsa,
        sc_rsb,
        sc_voff,
        sc_soff0,
        ki=None,
        sc_buf_stride=0,
        half_n=None,
        quarter_n=False,
        half_g2s=True,
        half_k=False,
        split=None,
        cst=None,
        cst_gap=0,
        cst_ilv=0,
        cst_nt=False,
        b_base_even=None,
        g2s_wm=None,
        apre=False,  # caller left the k=1 A slot to this prologue (its first wait then spans buf0 only)
        g2s_step=0,  # wave-major g2s: LDS bytes per step, carried in the buffer immediate
        g2s_grp=(0, 0),  # steps per M0 window, per (A, B) stream
        kstep_val=0,  # value of ``kstep`` (compile-time), so buf1's +1 block can ride that immediate
        acc_dead=False,  # caller never reads the returned accumulators, so the fused store may recycle them
        k1_watermark=False,  # caller's watermark covers the k=1 fill; only a peeled head defers that read
        defer_b_drain=False,  # full-tile body only: the dense GEMM's deferred B drain (_MXFP4_DEFER_B_DRAIN)
        # Drain every counter before the blob returns. The compiler's waitcnt pass cannot see
        # the loads issued inside the asm (scale prefetches into the pinned set, g2s past K),
        # so compiler code right after the blob must not inherit them in flight.
        tail_drain=False,
        # Pin the accumulators to named AGPRs and peel the head so each quad's first MFMA
        # takes src2 = 0 (the folded-store builds' _ZACC path) without a folded store. This
        # also drops the 256-AGPR clear the compiler emits for tied zero accumulators.
        acc_pin=False,
        # glu silu fold: the first ``silu_l`` gate units (A sub-tiles) get silu(gate) =
        # g * rcp(1 + exp2(g * -log2e)) -- the epilogue's own instruction sequence, so the
        # result is bit-identical -- written back over their accumulators inside the peel's
        # MFMA stream, once their l1 pack has read them. ``silu_rate`` lines ride each MFMA,
        # round-robin over ``silu_chains`` independent temp pairs. 0 = off (every other path).
        silu_l=0,
        silu_rate=1,
        silu_chains=1,
        # Peel the last k-block pair (no g2s past K's end) on a full-K build without a folded
        # store too: the dglu epilogue's entry barrier otherwise drains a pair of dead fills.
        full_peel=False,
        # glu-only: MFMA indices after which a phase's two next-phase scale prefetches issue,
        # instead of ahead of its first MFMA, where their issue sits on the post-barrier
        # critical path. They stay ahead of the phase's g2s in VMEM order, so every
        # watermark covers the same loads. None = at the phase head (every other path).
        sc_slots=None,
        # glu-only: in-loop g2s issue slots moved this many MFMAs later (0 = every other path).
        g2s_shift=0,
        # dglu row-only: the same shift on the phases without staged reads only (the other
        # phase's g2s already sit past its staged-read barrier).
        g2s_shift_np=0,
        # glu-only: ``s_nop 0`` lines ahead of the blob -- 4 bytes each -- placing the K-loop
        # (whose fetch alignment moves its time) independently of the compiler code before it.
        pad_nops=0,
        # LoRA rank-16 fold (folded-store builds only): (rank_a SRD, rank_b SRD, A/BL/BR byte
        # soffsets). The block loads the bf16x4 MFMA operand fragments itself (in the fold
        # peel), so the compiler never drains vmcnt for them in front of the block. Each store
        # unit is rounded to bf16 in place and takes one v_mfma_f32_16x16x16_bf16
        # accumulate-into per quad before its pack, i.e. bf16(bf16(base) + rank) exactly as
        # the post-loop fold computes it.
        rank=None,
        # g2s slot parity: 0 = any free slot (every other path); 2 = only right after a
        # same-accumulator pair's last k sub-step. A VMEM issue between the two dependent
        # MFMAs of a pair costs the K-loop about 1% on the big plain shapes.
        gpar=0,
        # K-loop instruction placement (big plain shapes): None = wherever the code before the
        # loop leaves it. (log2 align, byte offset, literal M0, barrier nops) pins the loop's back-
        # branch target at that offset (s_nop 0 fill the loop never runs), writes M0 with an
        # 8-byte literal form even for offset 0, and puts that many s_nop 0 after the phase
        # barrier. With every loop line then 8 or 16 bytes, all MFMAs keep one 8-byte phase.
        lpin=None,
        # dglu row-only: the loop's soffset / trip-counter SALU adds (and the compare) go ahead
        # of the closing phase barrier, into its wait, instead of after it. Every g2s of the
        # phase has issued by then and neither s_waitcnt nor s_barrier touches SCC.
        adv_pre=False,
        # dglu row-only: snake the K-loop phases' column sweep row by row (odd rows reversed in
        # phase A, even rows in phase B). Per-accumulator MFMA order -- and so C -- is unchanged.
        snake=0,
        # glu row-only (acc = C^T): (LDS write address, LDS read address) VGPRs of the wave's
        # l1 transpose staging (16 rows x 144 B). Each C^T unit goes LDS-write -> LDS-read
        # into cst_wide's transposed layout (no DPP / ds_bpermute), and its two stores ride
        # the next unit's lines. None = cst_wide as is (every other path).
        tacc_lds=None,
        # masked LoRA dgrad fold: masked fold in the peel -- (mask SRD, mask
        # soffset, wave LDS staging base); the fp32 KEEP and rank_b's row bytes.
        rmask=None,
        rmask_keep=None,
        rmask_rowb=0,
    ):
        """WHOLE-LOOP bare-asm K-loop: one inline-asm hw-loop, unroll-2 ping-pong with
        VGPR-direct or COOP scales. half_n/half_k/split/cst/half_g2s select boundary/odd-K/
        parity-split/fused-store/live-R-half variants; returns (accL, accR)."""
        assert self.packed
        nta, ntb = self.n_tiles_a, self.n_tiles_b
        nq = nta * ntb
        NT = 2 * nq
        # quarter_n: a boundary block narrower than ONE wave's column band leaves the
        # second N-wave with nothing but padding, so the caller re-tiles the four waves
        # 4x1 over M for that block -- each wave takes half the M sub-tiles of its own
        # column band.  Only the half-N body changes, and only in how many A rows it
        # walks; the g2s streams keep every issue slot.  Its phase is half as long,
        # though, which is why that body gets its own phase-boundary drain (_WLVQ).
        _QN = bool(quarter_n)
        assert not _QN or (half_n is not None and nta % 2 == 0)
        nta_h = nta // 2 if _QN else nta  # A sub-tiles the boundary body walks
        nq_h = nta_h * ntb  # accumulator quads it writes (all in the L half)
        na, nb = nta * n_sub, ntb * n_sub
        # Phase traversal block: each block has to tile its axis, so a tile narrower than 256
        # on either axis takes one block there (which is what (4, 8) already is on the 256 tile).
        _MBM, _MBN = _MXFP4_MBLK
        _MBM = _MBM if nta % _MBM == 0 else nta
        _MBN = _MBN if (2 * ntb) % _MBN == 0 else 2 * ntb
        # A's packed scale dword holds one group of nta/2 m-fragments (the two groups a wave
        # owns are its 4-dword load), so a narrower M tile narrows the group, not the load.
        _ANG = nta // 2
        # Merging the peeled pair keeps both k-blocks' B live, which only the A window's spare slots can hold.
        _FOLD2 = (
            cst is not None
            and not half_k
            and not self.coop
            and ki is not None
            and ki >= 4
            and not (ki & 1)
            and rmask is None
        )
        # The merged peel's rolling A window takes 2*(n_sub+2) of the A temps; a short A region
        # (narrow M tile) has no spare left for the trailing block's first B sub-step, so that
        # sub-step gets its own slots in the reserved region instead.
        _AWIN = 2 * (n_sub + 2)
        _XB0 = 2 * ntb if (na - _AWIN) < 2 * ntb else 0
        ntmp = na + 2 * nb + (nb + _XB0 if _FOLD2 else 0)
        _NWc = 4  # n_waves (4-wave kernel)
        nbuf = len(a_base)  # A pool size (= 2, unroll-2 ping-pong)
        nbuf_b = len(bl_base)  # B pool size (= 2)
        _nscbuf = nbuf_b  # scale LDS pool (unused under VGPR-direct, but operand slots are reserved)
        NSET = 1
        _WLV = self.wlv  # cap on the unread g2s a boundary body's phase barrier leaves in flight
        _ELGK = self.elgk  # lgkmcnt left at the phase barrier (late refills stay in flight)
        # Cooperative LDS scale staging (vs per-wave VGPR-direct): 4 waves co-load the 4 groups once.
        _COOP = self.coop
        _TACC = self.tacc  # transposed accumulator: swap MMA operands -> acc = C^T
        _PINBASE = 8
        # Wave-major g2s: steps per M0 window for A / B (0 = step-major, one M0 per load).
        # The caller owns both halves -- the LDS bases and the pre-subtracted voffsets have
        # to agree with what is emitted here, so it also picks the windows.
        _WMA, _WMB = g2s_wm if g2s_wm is not None else (0, 0)
        _SPLIT = split is not None
        _RK = rank is not None
        _RM = rmask is not None
        assert not _RM or _RK
        assert not _RK or (cst is not None and cst_ilv and not self.tacc and not silu_l)
        assert not _RK or (len(rank) == 5 and cst_ilv == 4)
        _CST = cst is not None
        # lpin's optional fields: 8-byte (literal) M0 writes, and the s_nop count after the phase barrier.
        _LPM0 = bool(lpin and len(lpin) > 2 and lpin[2])
        _LPBN = lpin[3] if (lpin and len(lpin) > 3) else 1
        _CILV = cst_ilv
        assert not _CILV or (_CST and _CILV == ntb and ntb == 4)
        _BSPL = bool(_CILV) and _SPLIT
        assert _BSPL == (b_base_even is not None)
        # The fused store needs a g2s-free tail phase to ride (unified vmcnt): a peel or odd KI.
        assert not _CST or (not self.coop and (ki is None or ki >= 4) and (half_k or not (ki and ki & 1)))
        _RUNTIME = ki is None
        _RTPEEL = _CST and _RUNTIME
        # Wave-major g2s: `_GSTEP` LDS bytes per step ride the buffer's 12-bit immediate, so
        # a stream's `_GGA`/`_GGB` steps share one M0 write. `_KSV` lets buf1's block skew
        # ride it too.
        _GSTEP = 0 if _SPLIT else g2s_step
        _GGA, _GGB = tuple(g2s_grp) if _GSTEP else (1, 1)
        _KSV = kstep_val
        _GBSK = _KSV if _GSTEP else 0
        # Static trip count: start the counter at (first - bound) so its own carry-out ends the
        # loop and the separate `s_cmp_lt_u32` goes away.
        _CARRY = bool(_KSV) and not _RUNTIME
        assert (max(_GGA, _GGB) - 1) * _GSTEP + _GBSK <= 4095, "g2s LDS step + buf skew overflows offset:"
        # 3-slot odd ring (skewed rows) rotates ds_read bases; a 2-slot ring is byte-exact/static.
        _ROT = _SPLIT and len(split[0]) == 3
        _NOD = len(split[0]) if _SPLIT else 0
        if _SPLIT:
            assert n_sub == 2 and nbuf == 2 and nbuf_b == 2 and nsa % 2 == 0 and nsb % 2 == 0
        # Which iteration gets peeled follows the trip count's parity; without a fused store only half_k wants one.
        _KPEEL = (
            (half_k or _CST or full_peel) and not _COOP and (ki is not None) and (ki >= 4) and not (ki & 1)
        )
        _OPEEL = _CST and half_k and not _COOP and (ki is not None) and (ki >= 5) and bool(ki & 1)
        _has_loop = (ki is None) or (ki >= 2)
        _has_tail = (ki is not None) and bool(ki & 1) and not _OPEEL
        # The odd-KI trailing phase below is shared by both N variants, so it would run
        # the rows the quarter-N body hands to another wave.
        assert not (_QN and _has_tail), "quarter-N needs the tail phase inside the variant"
        # Accumulator init folded into the first MFMA's src2 immediate 0: the head phase is peeled
        # so every quad's opening MFMA writes instead of accumulating, which drops the 256-dword
        # AGPR pre-clear (one VALU per accumulator dword) from every tile's prologue.  Needs the
        # accumulators pinned to named AGPRs (_CST); a runtime trip count that skips the head
        # keeps an explicit clear on that branch alone (emit_acc_clear).
        _ZACC = (_CST or acc_pin) and (_has_loop or _has_tail)
        _PSTAGE = _ZACC and not _COOP and not _RUNTIME and not _SPLIT  # needs one static entry
        o_acc = list(range(NT))
        t_a = NT
        t_bl = t_a + na
        t_br = t_bl + nb  # ds_read temp outputs
        t_x = t_br + nb  # merged-fold trailing B (_FOLD2); no in-place refill reaches it
        nsct = 4 * n_sub  # scale temps: A-g0, A-g1, BL, BR x n_sub
        t_sc = t_x + (nb + _XB0 if _FOLD2 else 0)  # scale temp base
        _scextra = nsct  # VGPR-direct 2nd scale set (ping-pong)
        set_sz = ntmp + nsct + _scextra
        ntmp2 = NSET * set_sz
        # Accumulator tuples traded into arch VGPR (see _MXFP4_ARCH_ACC).  Needs the
        # named-register pinning the fused store brings; a multiple of ntb keeps each
        # store unit's four accumulators in one file, so every unit emits uniformly.
        _NAV = min(NT, ntmp) if _MXFP4_ARCH_ACC < 0 else min(_MXFP4_ARCH_ACC, NT, ntmp)
        _NAV = (_NAV - _NAV % ntb) if (_CST and NSET == 1) else 0
        # A traded accumulator must be early-clobber: an arch-VGPR one that is only "=" lets
        # the RA seat an input there, which the loop overwrites. Early-clobber excludes tied,
        # so the trade needs _ZACC -- implied by _CST, since _CST demands a hardware loop.
        assert not (_NAV and not _ZACC), "traded accumulators cannot be tied to an input"
        _ACCV = _PINBASE + 2 * nsct  # traded slice sits right above the pinned scales

        def acc_base(q):
            """(register file, first register) of accumulator tuple ``q``: the low _NAV
            tuples were traded into arch VGPR, the rest keep their place in AGPR."""
            return ("v", _ACCV + 4 * q) if q < _NAV else ("a", 4 * (q - _NAV))

        def acc_reg(q, e):
            f, b = acc_base(q)
            return f"{f}{b + e}"

        _nvx = 19 if _ROT else 0  # split: 12 rotating ds_read bases + 2x3 ring offsets + scratch
        _nbase = NT + ntmp2
        o_nb = [[[_nbase + t * 4 + b * 2 + s for s in range(2)] for b in range(2)] for t in range(3)]
        o_nq = [[_nbase + 12 + t * 3 + j for j in range(3)] for t in range(2)]
        o_vtm = _nbase + 18
        o_cnt = NT + ntmp2 + _nvx  # =&s loop counter
        o_sa = o_cnt + 1
        o_sbl = o_sa + 1
        o_sbr = o_sbl + 1  # advancing gmem soffsets A/BL/BR
        o_ta = o_sbr + 1
        o_tbl = o_ta + 1
        o_tbr = o_tbl + 1  # buf1 (=+kstep) scratch soffsets
        o_sca = [o_tbr + 1 + g for g in range(4)]  # 4 scale soffsets (A-g0, A-g1, BL, BR)
        o_sct = o_sca[3] + 1  # scale scratch soffset
        o_pod = [[o_sct + 1 + t * 3 + j for j in range(3)] for t in range(3)]  # 3 odd-ring g2s dests/operand
        o_stm = o_sct + 10
        nout = o_sct + 1 + (10 if _ROT else 0)
        o_csc = nout
        o_crw = [[nout + 1 + p * 4 + e for e in range(4)] for p in range(2)]
        if _CST:
            nout += 9
        _CDV = _PINBASE + NSET * (2 * nsct + 4 * ntmp)
        # dedicated pack banks; the rest come from packed-out accumulators (the rank fold's
        # operand fragments take the second bank's registers)
        _NCBK = 1 if _RK else 2
        # + the 2-dword AGPR shuttle scratch (+ the silu fold's temp pairs)
        _NCDV = (8 * _NCBK + 2 + (2 * silu_chains if silu_l else 0)) if _CILV else 0
        nout += _NCDV
        o_npv = nout  # runtime peel: hw-loop bound = trip count - 2
        if _RTPEEL:
            nout += 1
        o_par = nout  # runtime dispatch: parity scratch, never the loop bound
        if _RUNTIME:
            nout += 1
        assert not _RK or (_CDV + _NCDV) % 2 == 0, "64-bit fragments need an even VGPR"
        o_rka = [nout + j for j in range(nta)]  # rank fold fragments (64-bit, early-clobber)
        o_rkb = [[nout + nta + sl * ntb + j for j in range(ntb)] for sl in range(2)]
        if _RK:
            nout += nta + 2 * ntb
        # masked fold registers, pinned above the rank fragments: P quads (16), mask
        # words (4), the KEEP pair, the mask LDS read address and the lane's bit shift
        _RMV = (_CDV + _NCDV + 2 * (nta + 2 * ntb) + 3) // 4 * 4
        _NRM = 24 if _RM else 0
        _XV, _MV, _KPV, _VRV, _VSV = _RMV, _RMV + 16, _RMV + 20, _RMV + 22, _RMV + 23
        o_rms = nout + _NRM
        nout += (_NRM + 1) if _RM else 0
        # scale temp accessors (group: 0=A-g0, 1=A-g1, 2=BL, 3=BR; slot=grp*n_sub+s)
        # _scb[0] = ping-pong scale-set base (0 or nsct), set per phase.
        _scb = [0]

        def sa_t(s, g):
            return t_sc + _scb[0] + g * n_sub + s

        def sbl_t(s):
            return t_sc + _scb[0] + 2 * n_sub + s

        def sbr_t(s):
            return t_sc + _scb[0] + 3 * n_sub + s

        # inputs (after outputs):
        i = nout
        i_ab = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf)]
        i += nbuf * n_sub  # A ds_read base
        i_blb = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf_b)]
        i += nbuf_b * n_sub
        i_brb = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf_b)]
        i += nbuf_b * n_sub
        i_g_ab = [i + b for b in range(nbuf)]
        i += nbuf  # g2s A LDS dest base (sgpr)
        i_g_blb = [i + b for b in range(nbuf_b)]
        i += nbuf_b
        i_g_brb = [i + b for b in range(nbuf_b)]
        i += nbuf_b
        i_gla = [i + s for s in range(nsa)]
        i += nsa  # gmem voffsets A
        i_glb = [i + s for s in range(nsb)]
        i += nsb  # gmem voffsets B
        i_rsa = i
        i += 1
        i_rsb = i
        i += 1  # rsrc
        i_kstep = i
        i += 1
        i += 1  # reserved operand slot (const scale dummy)
        i_nval = i
        i += 1
        i_sa0 = i
        i += 1
        i_sbl0 = i
        i += 1
        i_sbr0 = i
        i += 1  # soffset inits A/BL/BR (region base k=0)
        i_scrb = [i + b for b in range(_nscbuf)]
        i += _nscbuf  # scale LDS read base (A,B for buf0; coop ds_read source)
        i_scgb = [i + b for b in range(_nscbuf)]
        i += _nscbuf  # scale LDS g2s dest base (per-buf, coop g2s dest)
        i_scrsa = i
        i += 1
        i_scrsb = i
        i += 1  # scale rsrc (A_scale, B_scale)
        i_scvoff = i
        i += 1  # scale per-lane gmem voffset
        i_sca0 = [i + g for g in range(4)]
        i += 4  # scale soffset inits (A-g0, A-g1, BL, BR)
        i_hn = i
        i += 1 if half_n is not None else 0  # half-N variant selector
        i_od = [[i + t * _NOD + j for j in range(_NOD)] for t in range(3)]  # odd g2s dest
        i += 3 * _NOD
        i_qu = [i, i + 1]  # per-lane odd-ring slot stride (0 on aligned rows)
        i += 2 if _ROT else 0
        i_cl, i_cr, i_cvo, i_crb = i, i + 1, i + 2, i + 3  # fused store: SRDs, voff, row bytes
        i += 4 if _CST else 0
        i_ble = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf_b)]
        i += nbuf_b * n_sub if _BSPL else 0
        i_bre = [[i + b * n_sub + s for s in range(n_sub)] for b in range(nbuf_b)]
        i += nbuf_b * n_sub if _BSPL else 0
        i_rk = [i + j for j in range(5)]  # SRD a/b, soffset a/bl/br
        i += 5 if _RK else 0
        i_rm = [i, i + 1, i + 2]  # mask SRD, mask soffset, LDS staging base
        i += 3 if _RM else 0
        _TLDS = bool(_TACC and tacc_lds is not None)
        i_tl = [i, i + 1]  # l1 transpose staging: per-lane LDS write / read byte address
        i += 2 if _TLDS else 0
        if _ROT:
            f_ab, f_blb, f_brb = i_ab, i_blb, i_brb
            i_ab, i_blb, i_brb = o_nb[0], o_nb[1], o_nb[2]

        def b_rd(sl, buf, s, ji):
            """LDS read operands of B's N sub-block ``ji`` (base register, byte offset)."""
            if _BSPL:
                odd, even = (i_blb, i_ble) if sl == 0 else (i_brb, i_bre)
                return (odd if ji % 2 else even)[buf][s], (ji // 2) * ts_b
            return (i_blb if sl == 0 else i_brb)[buf][s], ji * ts_b

        def emit_ds(buf, off=0):
            # operands only; scales are VGPR-direct (emit_sc_vgpr in the loop).
            r = []
            for ii in range(nta):
                for s in range(n_sub):
                    r.append(
                        f"ds_read_b128 ${t_a + ii * n_sub + s + off}, ${i_ab[buf][s]} offset:{ii * ts_a}"
                    )
            for sl, tb in ((0, t_bl), (1, t_br)):
                for ji in range(ntb):
                    for s in range(n_sub):
                        bb, bo = b_rd(sl, buf, s, ji)
                        r.append(f"ds_read_b128 ${tb + ji * n_sub + s + off}, ${bb} offset:{bo}")
            return r

        def _g2s_wm(dst, voffs, rs, so, w):
            """One stream's g2s under the wave-major LDS layout: a single M0 write per
            ``w``-step window, the step carried by the MUBUF 12-bit immediate. That
            immediate also lands on the memory address, which is why ``voffs`` arrives
            pre-subtracted by it (fp4_g2s_offsets*)."""
            assert (w - 1) * G2S_CHUNK <= 4095  # llvm-mc silently truncates a wider offset
            out = []
            for st, gl in enumerate(voffs):
                imm = (st % w) * G2S_CHUNK
                ln = f"buffer_load_dwordx4 ${gl}, ${rs}, ${so} offen"
                out.append(
                    (f"s_add_u32 m0, ${dst}, {(st // w) * w * G2S_CHUNK}\n" if st % w == 0 else "")
                    + ln
                    + (f" offset:{imm}" if imm else "")
                    + " lds"
                )
            return out

        def emit_g2s(buf, sa_op, sbl_op, sbr_op, half=False, only_rg=None, b_only=False):
            if _SPLIT:
                # Two streams/operand: aligned rows into slot buf, skewed rows into the 3-slot ring head.
                ne, nbe = nsa // 2, nsb // 2
                od = o_pod if _ROT else i_od
                r = []
                for de, do, gl, rs, so, n, w in (
                    (i_g_ab[buf], od[0][buf], i_gla, i_rsa, sa_op, 0 if b_only else ne, _WMA),
                    (i_g_blb[buf], od[1][buf], i_glb, i_rsb, sbl_op, nbe, _WMB),
                    (i_g_brb[buf], od[2][buf], i_glb, i_rsb, sbl_op if half else sbr_op, nbe, _WMB),
                ):
                    if w:  # a region's steps share one M0 window, so they issue together
                        for rg, dst in enumerate((de, do)):
                            if only_rg is None or rg == only_rg:
                                r += _g2s_wm(dst, [gl[rg * n + st] for st in range(n)], rs, so, w)
                        continue
                    for st in range(n):
                        for rg, dst in enumerate((de, do)):
                            if only_rg is not None and rg != only_rg:
                                continue
                            r.append(
                                f"s_add_u32 m0, ${dst}, {st * _NWc * 1024}\n"
                                f"buffer_load_dwordx4 ${gl[rg * n + st]}, ${rs}, ${so} offen lds"
                            )
                return r
            r = []
            for dst, gl, rs, so, n, w, gg in (
                (i_g_ab[buf], i_gla, i_rsa, sa_op, 0 if b_only else nsa, _WMA, _GGA),
                (i_g_blb[buf], i_glb, i_rsb, sbl_op, nsb, _WMB, _GGB),
                (i_g_brb[buf], i_glb, i_rsb, sbl_op if half else sbr_op, nsb, _WMB, _GGB),
            ):
                if w:
                    r += _g2s_wm(dst, [gl[st] for st in range(n)], rs, so, w)
                    continue
                for st in range(n):
                    if not _GSTEP:
                        r.append(
                            f"s_add_u32 m0, ${dst}, {st * _NWc * 1024}\n"
                            f"buffer_load_dwordx4 ${gl[st]}, ${rs}, ${so} offen lds"
                        )
                        continue
                    # M0 moves only when this stream's immediate window rolls over; the
                    # buf skew rides the same field, so buf1 shares buf0's soffset.
                    _m0v = (st // gg) * gg * _GSTEP
                    _m0s = "lit(0)" if (_m0v == 0 and _LPM0) else f"{_m0v}"
                    m0 = f"s_add_u32 m0, ${dst}, {_m0s}\n" if st % gg == 0 else ""
                    r.append(
                        f"{m0}buffer_load_dwordx4 ${gl[st]}, ${rs}, ${so} "
                        f"offen offset:{g2s_lds_imm(st, _GSTEP, gg) + buf * _GBSK} lds"
                    )
            return r

        def emit_rot():
            mv = []
            for t in range(2):
                q = o_nq[t]
                mv += [
                    f"v_mov_b32 ${o_vtm}, ${q[1]}",
                    f"v_mov_b32 ${q[1]}, ${q[0]}",
                    f"v_mov_b32 ${q[0]}, ${q[2]}",
                    f"v_mov_b32 ${q[2]}, ${o_vtm}",
                ]
            sv = []
            for t in range(3):
                p = o_pod[t]
                sv += [
                    f"s_mov_b32 ${o_stm}, ${p[1]}",
                    f"s_mov_b32 ${p[1]}, ${p[0]}",
                    f"s_mov_b32 ${p[0]}, ${p[2]}",
                    f"s_mov_b32 ${p[2]}, ${o_stm}",
                ]
            return ["\n".join(mv), "\n".join(sv)]

        def emit_bases(buf):
            jj = (2, 0) if buf == 0 else (0, 1)
            r = []
            for t, fr in enumerate((f_ab, f_blb, f_brb)):
                q = o_nq[0 if t == 0 else 1]
                for s in range(2):
                    r.append(f"v_add_u32 ${o_nb[t][buf][s]}, ${fr[buf][s]}, ${q[jj[s]]}")
            return r

        def mix_g2s(g2s, extra):
            if not extra:
                return g2s
            out = []
            gap = max(len(g2s) // len(extra), 1)
            ei = 0
            for k, ln in enumerate(g2s):
                out.append(ln)
                if ei < len(extra) and k % gap == gap - 1:
                    out.append(extra[ei])
                    ei += 1
            return out + extra[ei:]

        def ds_line(buf, tt):
            if tt < t_bl:
                rel = tt - t_a
                ii = rel // n_sub
                s = rel % n_sub
                return f"ds_read_b128 ${tt}, ${i_ab[buf][s]} offset:{ii * ts_a}"
            if tt < t_x:
                sl = 0 if tt < t_br else 1
                rel = tt - (t_bl if sl == 0 else t_br)
                bb, bo = b_rd(sl, buf, rel % n_sub, rel // n_sub)
                return f"ds_read_b128 ${tt}, ${bb} offset:{bo}"
            return ""

        # fused C store folded into the g2s-free tail MFMA stream, paced _CRATE lines/MFMA per acc.
        _CAGE = _RMASK_CAGE if _RM else 4
        _CRATE = _RMASK_CRATE if _RM else (6 if _CILV else 2)
        assert not silu_l or (_CILV and 1 <= silu_rate <= silu_chains)
        _CST_HAZ = ["s_nop 15", "s_nop 15"]
        _ARD = 8
        _SLOOK = 8  # lead MFMAs per staged read; keeps graded waits inside lgkmcnt's 4 bits

        def cst_rows(ii, p):
            r = o_crw[p]
            if ii:
                ls = [
                    f"s_mul_i32 ${o_csc}, ${i_crb}, {ii * 16}",
                    f"v_add_u32 ${r[0]}, ${o_csc}, ${i_cvo}",
                ]
            else:
                ls = [f"v_mov_b32 ${r[0]}, ${i_cvo}"]
            if _TACC:  # acc = C^T: rows 0-7 / 8-15 of the unit, one address each (see cst_wide)
                return ls + [
                    f"s_lshl_b32 ${o_csc}, ${i_crb}, 3",
                    f"v_add_u32 ${r[1]}, ${o_csc}, ${r[0]}",
                ]
            for e in range(1, 4):
                ls.append(f"v_add_u32 ${r[e]}, ${i_crb}, ${r[e - 1]}")
            return ls

        # C is write-only and evicts shared operand lines; ``nt`` keeps operands resident.
        # A string ``cst_nt`` is used verbatim as the store's cache-policy suffix.
        _CNT = cst_nt if isinstance(cst_nt, str) else (" nt" if cst_nt else "")

        def cst_group(ii, sl, ji, p):
            # bf16 is the accumulator's high half, so the store sources it directly.
            q = sl * nq + ii * ntb + ji
            imm = (cst_gap if sl else 0) + ji * 32
            rs = i_cr if sl else i_cl
            return [
                f"buffer_store_short_d16_hi {acc_reg(q, e)}, ${o_crw[p][e]}, ${rs}, 0 offen"
                + (f" offset:{imm}" if imm else "")
                + _CNT
                for e in range(4)
            ]

        def cst_wide(ii, sl, p, b, acc_reg=acc_reg):
            # Interleaved: each C row packs to a dwordx2 via v_cvt_pk_bf16_f32.  An
            # accumulator dword still in AGPR is shuttled over first (no VALU reads
            # AGPR); a traded one is packed straight out of its arch VGPR.
            q0 = sl * nq + ii * ntb
            imm = cst_gap if sl else 0
            rs = i_cr if sl else i_cl
            ls = []

            def pack(q_lo, q_hi, e, dst, tmp):
                """``v_cvt_pk_bf16_f32`` of two quads' dword ``e``, staging whatever is an AGPR."""
                out = []
                srcs = []
                for q, into in ((q_lo, dst), (q_hi, tmp)):
                    r = acc_reg(q, e)
                    if r[0] == "a":
                        out.append(f"v_accvgpr_read_b32 v{into}, {r}")
                        r = f"v{into}"
                    srcs.append(r)
                return out + [f"v_cvt_pk_bf16_f32 v{dst}, {srcs[0]}, {srcs[1]}"]

            for e in range(4):
                for h in range(2):
                    d = b + 2 * e + h
                    src = []
                    for q, t in ((q0 + 2 * h, d), (q0 + 2 * h + 1, _CDV + 8 * _NCBK + h)):
                        r = acc_reg(q, e)
                        if r[0] == "a":
                            ls.append(f"v_accvgpr_read_b32 v{t}, {r}")
                            r = f"v{t}"
                        src.append(r)
                    ls.append(f"v_cvt_pk_bf16_f32 v{d}, {src[0]}, {src[1]}")
            if _TLDS:
                # lane (g, r) writes row r, columns 16g..16g+15 (two 16-byte chunks); lane
                # l reads back row l/8 (+8), columns 8*(l%8)..+7 -- cst_wide's transposed
                # store layout. The stores are deferred (CstSched.td_def).
                ls += [
                    f"ds_write_b128 ${i_tl[0]}, v[{b}:{b + 3}]",
                    f"ds_write_b128 ${i_tl[0]}, v[{b + 4}:{b + 7}] offset:16",
                    f"ds_read_b128 v[{b}:{b + 3}], ${i_tl[1]}",
                    f"ds_read_b128 v[{b + 4}:{b + 7}], ${i_tl[1]} offset:1152",
                ]
                return ls
            if _TACC:
                # acc = C^T with interleaved B: lane (g, r) = (lane/16, lane%16) holds row r,
                # columns 16g..16g+15 as v[b..b+7]. A row_ror:8 exchange per dword pair moves
                # row bit 3 into the register index (v[b..b+3] rows 0-7, v[b+4..b+7] rows
                # 8-15; lane = (g, c8, r%8), c8 = 8-column half). An 8x8 lane transpose
                # (ds_bpermute) then puts the eight 16-byte chunks of one 128-byte row on
                # eight consecutive lanes, so each dwordx4 store coalesces like the stock one:
                # lane l writes row l/8 (+8 for the second store), cols 8*(l%8)..+7.
                _t0 = _CDV + 8 * _NCBK
                ls.append("s_nop 1")
                for k0 in (0, 2):
                    ks = (k0, k0 + 1)
                    for j, k in enumerate(ks):
                        ls.append(f"v_mov_b32_dpp v{_t0 + j}, v{b + k} row_ror:8 row_mask:0xf bank_mask:0xf")
                    for k in ks:
                        ls.append(
                            f"v_mov_b32_dpp v{b + k}, v{b + k + 4} row_ror:8 row_mask:0xf bank_mask:0xc"
                        )
                    for j, k in enumerate(ks):
                        ls.append(
                            f"v_mov_b32_dpp v{b + k + 4}, v{_t0 + j} quad_perm:[0,1,2,3] row_mask:0xf bank_mask:0x3"
                        )
                ls += [
                    f"v_mbcnt_lo_u32_b32 v{_t0}, -1, 0",
                    f"v_mbcnt_hi_u32_b32 v{_t0}, -1, v{_t0}",
                    f"v_and_b32 v{_t0 + 1}, 7, v{_t0}",
                    f"v_lshlrev_b32 v{_t0 + 1}, 5, v{_t0 + 1}",
                    f"v_lshrrev_b32 v{_t0}, 3, v{_t0}",
                    f"v_lshl_or_b32 v{_t0}, v{_t0}, 2, v{_t0 + 1}",
                ]
                for k in range(8):
                    ls.append(f"ds_bpermute_b32 v{b + k}, v{_t0}, v{b + k}")
                ls.append("s_waitcnt lgkmcnt(0)")
                for hh in range(2):
                    ls.append(
                        f"buffer_store_dwordx4 v[{b + 4 * hh}:{b + 4 * hh + 3}], ${o_crw[p][hh]}, ${rs}, 0 offen"
                        + (f" offset:{imm}" if imm else "")
                        + _CNT
                    )
                return ls
            for e in range(4):
                d = b + 2 * e
                ls.append(
                    f"buffer_store_dwordx2 v[{d}:{d + 1}], ${o_crw[p][e]}, ${rs}, 0 offen"
                    + (f" offset:{imm}" if imm else "")
                    + _CNT
                )
            return ls

        def _nds(lines):
            """_TLDS: LDS ops among the store lines, for the graded lgkmcnt bookkeeping."""
            return sum(1 for _l in lines if _l.startswith("ds_")) if _TLDS else 0

        def tl_stores(sl, p, b):
            imm = cst_gap if sl else 0
            rs = i_cr if sl else i_cl
            return [
                f"buffer_store_dwordx4 v[{b + 4 * hh}:{b + 4 * hh + 3}], ${o_crw[p][hh]}, ${rs}, 0 offen"
                + (f" offset:{imm}" if imm else "")
                + _CNT
                for hh in range(2)
            ]

        # _RK: unit (0, 0)'s traded accumulator registers become the fold scratch of the
        # AGPR-resident units instead of two recycled pack banks. Units alternate sl, and
        # only sl = 1 units sit in AGPR, so one scratch is never needed twice at once.
        _RKS = _ACCV
        _RKSCR = _RK and _NAV >= 2 * ntb

        def rank_scr(q0):
            return _RKSCR and acc_base(q0)[0] == "a"

        def rank_src(q0):
            if not rank_scr(q0):
                return acc_reg
            return lambda q, e: f"v{_RKS + 4 * (q - q0) + e}"

        def rank_fold(ii, sl):
            """Unit (ii, sl): round each accumulator to bf16 in place (v_cvt_pk_bf16_f32,
            the compiler's own f32->bf16, then back to f32 by placement), then accumulate
            the rank-16 product into it with one bf16 MFMA per quad. The packs that follow
            read the result, so the store applies the second rounding."""
            t0 = f"v{_CDV + 8 * _NCBK}"
            t1 = f"v{_CDV + 8 * _NCBK + 1}"
            q0 = sl * nq + ii * ntb
            ls = []
            if rank_scr(q0):
                # AGPR unit: round into the VGPR scratch, fold there, pack from there
                for ji in range(ntb):
                    q = q0 + ji
                    for p in range(2):
                        s0, s1 = f"v{_RKS + 4 * ji + 2 * p}", f"v{_RKS + 4 * ji + 2 * p + 1}"
                        # cvt_pk(0, x) puts bf16(x) in the high half over a zero low
                        # half: the rounded value as an f32, in one VALU per dword
                        ls += [
                            f"v_accvgpr_read_b32 {s0}, {acc_reg(q, 2 * p)}",
                            f"v_accvgpr_read_b32 {s1}, {acc_reg(q, 2 * p + 1)}",
                            f"v_cvt_pk_bf16_f32 {s0}, 0, {s0}",
                            f"v_cvt_pk_bf16_f32 {s1}, 0, {s1}",
                        ]
                for ji in range(ntb):
                    rr = f"v[{_RKS + 4 * ji}:{_RKS + 4 * ji + 3}]"
                    if ji == ntb - 1:
                        ls.append("s_nop 1")
                    ls.append(f"v_mfma_f32_16x16x16_bf16 {rr}, ${o_rka[ii]}, ${o_rkb[sl][ji]}, {rr}")
                return ls
            for ji in range(ntb):
                q = q0 + ji
                for p in range(2):
                    r0, r1 = acc_reg(q, 2 * p), acc_reg(q, 2 * p + 1)
                    if r0[0] == "a":
                        ls += [
                            f"v_accvgpr_read_b32 {t0}, {r0}",
                            f"v_accvgpr_read_b32 {t1}, {r1}",
                            f"v_cvt_pk_bf16_f32 {t0}, {t0}, {t1}",
                            f"v_lshlrev_b32 {t1}, 16, {t0}",
                            f"v_accvgpr_write_b32 {r0}, {t1}",
                            f"v_and_b32 {t1}, 0xffff0000, {t0}",
                            f"v_accvgpr_write_b32 {r1}, {t1}",
                        ]
                    else:
                        ls += [
                            f"v_cvt_pk_bf16_f32 {r0}, 0, {r0}",
                            f"v_cvt_pk_bf16_f32 {r1}, 0, {r1}",
                        ]
            # Quad ji's MFMA follows the rounding of every later quad, so its src2 is >= 4
            # VALU past its last write; the last quad's sits behind three MFMAs plus a nop.
            for ji in range(ntb):
                f, b = acc_base(q0 + ji)
                rr = f"{f}[{b}:{b + 3}]"
                if ji == ntb - 1:
                    ls.append("s_nop 1")
                ls.append(f"v_mfma_f32_16x16x16_bf16 {rr}, ${o_rka[ii]}, ${o_rkb[sl][ji]}, {rr}")
            return ls

        _KEEPH = None
        if _RM:
            import struct as _st

            _KEEPH = "0x%08x" % _st.unpack("<I", _st.pack("<f", float(rmask_keep)))[0]
        _RMT = [f"v{_CDV + 8 * _NCBK}", f"v{_CDV + 8 * _NCBK + 1}"]
        _RMK = [_MV, _MV + 1, _MV + 2, _MV + 3, _KPV, _KPV + 1, _VRV, _VSV]  # mask load targets

        def rm_loads():
            """Masked fold operands, issued at the head of the peel's first phase (the phase
            boundary's vmcnt(0) lands them): rank_a fragments, rank_b [R, N] rows as one
            dwordx2 (4 consecutive N) per (half, R row) into the P quads, and the wave's
            128 x (64 + 64) keep bits as 8 dwords per lane, staged through LDS at entry."""
            _P = [f"v{_CDV + j}" for j in range(10)]
            _mrow = rmask_rowb // 16  # mask bytes per row (N / 8)
            L = [
                f"v_mbcnt_lo_u32_b32 {_P[8]}, -1, 0",
                f"v_mbcnt_hi_u32_b32 {_P[8]}, -1, {_P[8]}",
                f"v_lshrrev_b32 {_P[9]}, 4, {_P[8]}",  # g = lane / 16
                f"v_and_b32 {_P[6]}, 15, {_P[8]}",  # c = lane % 16
                f"v_lshlrev_b32 {_P[7]}, 3, {_P[9]}",
                f"v_lshl_add_u32 {_P[0]}, {_P[6]}, 5, {_P[7]}",  # rank_a: 32 c + 8 g
                f"v_mul_u32_u24 {_P[1]}, {4 * rmask_rowb}, {_P[9]}",
                f"v_lshl_add_u32 {_P[1]}, {_P[6]}, 3, {_P[1]}",  # rank_b row 4 g: + 8 c
                f"v_add_u32 {_P[2]}, {rmask_rowb}, {_P[1]}",
                f"v_add_u32 {_P[3]}, {rmask_rowb}, {_P[2]}",
                f"v_add_u32 {_P[4]}, {rmask_rowb}, {_P[3]}",
                # mask slot l of load k: row 16 k + 4 ((l >> 3) & 3) + (l & 3), byte 16 (l >> 5) + 4 ((l >> 2) & 1)
                f"v_bfe_u32 {_P[6]}, {_P[8]}, 3, 2",
                f"v_and_b32 {_P[7]}, 3, {_P[8]}",
                f"v_lshl_add_u32 {_P[6]}, {_P[6]}, 2, {_P[7]}",
                f"v_mul_u32_u24 {_P[6]}, {_mrow}, {_P[6]}",
                f"v_lshrrev_b32 {_P[7]}, 5, {_P[8]}",
                f"v_lshl_add_u32 {_P[5]}, {_P[7]}, 4, {_P[6]}",
                f"v_bfe_u32 {_P[6]}, {_P[8]}, 2, 1",
                f"v_lshl_add_u32 {_P[5]}, {_P[6]}, 2, {_P[5]}",
            ]
            for _j in range(nta):
                L.append(
                    f"buffer_load_dwordx2 ${o_rka[_j]}, {_P[0]}, ${i_rk[0]}, ${i_rk[2]} offen"
                    + (f" offset:{_j * 512}" if _j else "")
                )
            for _sl in range(2):
                for _r in range(4):
                    _x = _XV + 2 * (4 * _sl + _r)
                    L.append(
                        f"buffer_load_dwordx2 v[{_x}:{_x + 1}], {_P[1 + _r]}, ${i_rk[1]}, ${i_rk[3 + _sl]} offen"
                    )
            for _k in range(8):
                _va = _P[5]
                if _k:
                    _va = _P[6 + _k % 2]
                    L.append(f"v_add_u32 {_va}, {_k * 16 * _mrow}, {_P[5]}")
                L.append(f"buffer_load_dword v{_RMK[_k]}, {_va}, ${i_rm[0]}, ${i_rm[1]} offen")
            return L

        def rm_entry():
            """First fold: rank_b fragments from the staged rows (v_perm), the keep bits
            into the wave's LDS staging (unit u = 2 ii + sl at 128 u, lane (g, h) at
            32 g + 16 h, row e at 4 e), then the read address, bit shift and KEEP pair."""
            T0, T1 = _RMT
            ls = ["s_waitcnt vmcnt(0)"]
            for _od in range(2):  # VOP3 takes no literal: the byte selector rides an SGPR
                ls.append(f"s_mov_b32 ${o_rms}, {'0x07060302' if _od else '0x05040100'}")
                for _sl in range(2):
                    for _ji in range(_od, ntb, 2):
                        _fr = _CDV + _NCDV + 2 * (nta + _sl * ntb + _ji)
                        for _h in range(2):
                            _lo = _XV + 2 * (4 * _sl + 2 * _h) + _ji // 2
                            _hi = _XV + 2 * (4 * _sl + 2 * _h + 1) + _ji // 2
                            ls.append(f"v_perm_b32 v{_fr + _h}, v{_hi}, v{_lo}, ${o_rms}")
            ls += [
                f"v_mbcnt_lo_u32_b32 {T0}, -1, 0",
                f"v_mbcnt_hi_u32_b32 {T0}, -1, {T0}",
                f"v_lshl_add_u32 {T1}, {T0}, 2, ${i_rm[2]}",
            ]
            for _k in range(8):
                ls.append(f"ds_write_b32 {T1}, v{_RMK[_k]}" + (f" offset:{256 * _k}" if _k else ""))
            ls += [
                "s_waitcnt lgkmcnt(0)",
                f"v_lshrrev_b32 {T1}, 4, {T0}",
                f"v_lshlrev_b32 {T1}, 5, {T1}",
                f"v_bfe_u32 v{_VRV}, {T0}, 3, 1",
                f"v_lshl_add_u32 v{_VRV}, v{_VRV}, 4, {T1}",
                f"v_add_u32 v{_VRV}, ${i_rm[2]}, v{_VRV}",
                f"v_and_b32 v{_VSV}, 7, {T0}",
                f"v_lshlrev_b32 v{_VSV}, 2, v{_VSV}",
                f"v_mov_b32 v{_KPV}, {_KEEPH}",
                f"v_mov_b32 v{_KPV + 1}, {_KEEPH}",
            ]
            return ls

        def rm_fold(ii, sl):
            """Unit (ii, sl): the base rounded to bf16 (as an f32, in place, or into the
            AGPR units' scratch), this unit's keep bits read, and P = rank_a @ rank_b as
            four zero-seeded bf16 MFMAs into the P quads."""
            q0 = sl * nq + ii * ntb
            ls = []
            if rank_scr(q0):
                for ji in range(ntb):
                    for e in range(4):
                        ls.append(f"v_accvgpr_read_b32 v{_RKS + 4 * ji + e}, {acc_reg(q0 + ji, e)}")
                for ji in range(ntb):
                    for e in range(4):
                        _s = f"v{_RKS + 4 * ji + e}"
                        ls.append(f"v_cvt_pk_bf16_f32 {_s}, 0, {_s}")
            else:
                for ji in range(ntb):
                    for e in range(4):
                        _r = acc_reg(q0 + ji, e)
                        ls.append(f"v_cvt_pk_bf16_f32 {_r}, 0, {_r}")
            ls.append(f"ds_read_b128 v[{_MV}:{_MV + 3}], v{_VRV} offset:{(2 * ii + sl) * 128}")
            for ji in range(ntb):
                _x = _XV + 4 * ji
                ls.append(f"v_mfma_f32_16x16x16_bf16 v[{_x}:{_x + 3}], ${o_rka[ii]}, ${o_rkb[sl][ji]}, 0")
            return ls

        def rm_combine(ii, sl):
            """Unit (ii, sl), a unit later: base + where(keep bit, P * KEEP, 0), fp32."""
            q0 = sl * nq + ii * ntb
            src = rank_src(q0)
            ls = ["s_waitcnt lgkmcnt(0)"]
            for e in range(4):
                ls.append(f"v_lshrrev_b32 v{_MV + e}, v{_VSV}, v{_MV + e}")
            for ji in range(ntb):
                for e in (0, 2):
                    _x = _XV + 4 * ji + e
                    ls.append(f"v_pk_mul_f32 v[{_x}:{_x + 1}], v[{_x}:{_x + 1}], v[{_KPV}:{_KPV + 1}]")
            _k = 0
            for ji in range(ntb):
                for e in range(4):
                    _t = _RMT[_k % 2]
                    _k += 1
                    _x = _XV + 4 * ji + e
                    ls += [f"v_bfe_i32 {_t}, v{_MV + e}, {ji}, 1", f"v_and_b32 v{_x}, {_t}, v{_x}"]
            for ji in range(ntb):
                for e in (0, 2):
                    _d = src(q0 + ji, e)
                    assert _d[0] == "v"
                    _dn = int(_d[1:])
                    _x = _XV + 4 * ji + e
                    ls.append(f"v_pk_add_f32 v[{_dn}:{_dn + 1}], v[{_dn}:{_dn + 1}], v[{_x}:{_x + 1}]")
            return ls

        def silu_lines(ii):
            """silu(gate) over unit (ii, L)'s accumulators, one dependent chain per
            element on the temp pair of chain ``k % silu_chains``."""
            out = []
            els = [(q, e) for q in range(ii * ntb, ii * ntb + ntb) for e in range(4)]
            for k, (q, e) in enumerate(els):
                t0 = _CDV + 8 * _NCBK + 2 + 2 * (k % silu_chains)
                t1 = t0 + 1
                r = acc_reg(q, e)
                x = r
                ls = []
                if r[0] == "a":
                    ls.append(f"v_accvgpr_read_b32 v{t0}, {r}")
                    x = f"v{t0}"
                ls += [
                    f"v_mul_f32 v{t1}, 0xbfb8aa3b, {x}",  # fp32(-LOG2E)
                    f"v_exp_f32 v{t1}, v{t1}",
                    f"v_add_f32 v{t1}, 1.0, v{t1}",
                    f"v_rcp_f32 v{t1}, v{t1}",
                    f"v_mul_f32 {x}, {x}, v{t1}",
                ]
                if r[0] == "a":
                    ls.append(f"v_accvgpr_write_b32 {r}, v{t0}")
                out.append((k % silu_chains, ls))
            return out

        class CstSched:
            """Paced FIFO of the accumulators the tail's MFMA stream has finished."""

            def __init__(self):
                self.sq = [[] for _c in range(max(silu_chains, 1))]  # per-chain silu lines
                self.rr = 0  # round-robin chain pointer
                self.sq_next = None  # silu lines of the unit whose pack is draining
                self.q = []  # finished store units, in MFMA order
                self.ln = []  # store lines of the unit being drained
                self.cur = None
                self.pend = {}  # interleaved: (ii, sl) -> accumulators finished
                self.bk = [_CDV + 8 * j for j in range(_NCBK)]  # banks never yet stored from
                self.old = []  # banks already sourcing stores, oldest first
                self.rk_def = []  # _RK: the folded unit whose rows/pack/store wait one unit
                self.rk_seen = False
                self.rm_lasta = False
                self.td_def = []  # _TLDS: the previous unit's stores (wait for its LDS reads first)

            def bank(self, ii, sl):
                """This unit's 8-dword pack bank, and the WAR watermark it needs. A bank
                no store has read yet needs none, and a unit's accumulators die as it
                packs them, so each traded unit hands two private banks back."""
                if self.bk:
                    b, wm = self.bk.pop(0), None
                else:  # oldest bank back: only the newer units' stores may be in flight
                    b, wm = self.old.pop(0), min((2 if _TACC else 4) * len(self.old), 60)
                    if _TLDS:
                        wm = None  # its stores issued a unit ago; VMEM reads store data at issue
                self.old.append(b)
                q0 = sl * nq + ii * ntb
                # Only when the caller has promised not to read the accumulators back.
                # A GLU caller does -- the fused store writes l1, and the epilogue then
                # builds the activation from the same registers -- so recycling them
                # there hands it registers later packs have already overwritten.
                if acc_dead and q0 + ntb <= _NAV and not (_RKSCR and q0 == 0):
                    self.bk += [_ACCV + 4 * q0, _ACCV + 4 * q0 + 8]
                return b, wm

            def done(self, mi, ii, sl, ji):
                if _CILV:
                    n = self.pend.get((ii, sl), 0) + 1
                    self.pend[(ii, sl)] = n
                    if n == ntb:
                        self.q.append((mi, ii, sl, None))
                    return
                self.q.append((mi, ii, sl, ji))

            def emit(self, mi, n=_CRATE):
                out = []
                while n > 0:
                    if not self.ln:
                        # _RKLATE: the first fold waits on the peel's fragment loads, and
                        # the peel's opening MFMAs wait on its staged reads; starting the
                        # store/fold queue 64 MFMAs late measured -2 us on qkv/proj fwd
                        # (48: -0.5/-1.7, 96: 0/-2.3, 160: +1.3/-1.1 us).
                        _dly = _RKDLY if (_RKLATE and not _RM and not self.rk_seen) else 0
                        if not self.q or (mi is not None and self.q[0][0] + _CAGE + _dly > mi):
                            break
                        _, ii, sl, ji = self.q.pop(0)
                        if _CILV:
                            _b, _wm = self.bank(ii, sl)
                            if _wm is not None:
                                self.ln.append(f"s_waitcnt vmcnt({_wm})")
                        if _RK and _RM:
                            # masked: the PREVIOUS unit's combine + pack + store (its P MFMAs
                            # are a whole unit behind), then this unit's rounding and P MFMAs
                            _isa = acc_base(sl * nq + ii * ntb)[0] == "a"
                            if not self.rk_seen:
                                assert (ii, sl) == (0, 0), "the AGPR units' scratch is unit (0, 0)"
                                self.ln += rm_entry()
                                self.rk_seen = True
                            assert not (_isa and self.rm_lasta), "two AGPR units in a row share the scratch"
                            self.rm_lasta = _isa
                            self.ln += self.rk_def + rm_fold(ii, sl)
                            self.rk_def = rm_combine(ii, sl)
                            if ii != self.cur:
                                self.rk_def += cst_rows(ii, ii % 2)
                                self.cur = ii
                            self.rk_def += cst_wide(ii, sl, ii % 2, _b, rank_src(sl * nq + ii * ntb))
                        elif _RK:
                            # Fold this unit, then pack + store the PREVIOUS one: its bf16
                            # MFMAs are a whole fold behind, so no XDL->VALU nops are needed.
                            if not self.rk_seen:
                                self.ln.append("s_waitcnt vmcnt(0)")  # fragments landed
                                self.rk_seen = True
                            self.ln += rank_fold(ii, sl) + self.rk_def
                            self.rk_def = []
                            if ii != self.cur:
                                self.rk_def += cst_rows(ii, ii % 2)
                                self.cur = ii
                            self.rk_def += cst_wide(ii, sl, ii % 2, _b, rank_src(sl * nq + ii * ntb))
                        elif ii != self.cur:
                            self.ln += cst_rows(ii, ii % 2)
                            self.cur = ii
                        if _RK:
                            pass
                        elif _CILV and _TLDS:
                            self.ln += cst_wide(ii, sl, ii % 2, _b)
                            if self.td_def:
                                # the previous unit's 2 reads are older than this unit's 4 LDS ops
                                self.ln += ["s_waitcnt lgkmcnt(4)"] + self.td_def + ["s_nop 0"]
                            self.td_def = tl_stores(sl, ii % 2, _b)
                            if silu_l and sl == 0 and ii < silu_l:
                                self.sq_next = silu_lines(ii)
                        elif _CILV:
                            self.ln += cst_wide(ii, sl, ii % 2, _b)
                            if silu_l and sl == 0 and ii < silu_l:
                                self.sq_next = silu_lines(ii)
                        else:
                            self.ln += cst_group(ii, sl, ji, ii % 2)
                    k = min(n, len(self.ln))
                    out += self.ln[:k]
                    self.ln = self.ln[k:]
                    n -= k
                    if not self.ln and self.sq_next:
                        # the unit's pack has read every accumulator: silu may overwrite
                        for _c, _ls in self.sq_next:
                            self.sq[_c] += _ls
                        self.sq_next = None
                if not silu_l:
                    return out
                if mi is None:
                    # back to back from here: a trans result needs one wait state
                    while any(self.sq):
                        for _c in range(len(self.sq)):
                            if self.sq[_c]:
                                _l = self.sq[_c].pop(0)
                                out.append(_l)
                                # (the round-robin may be down to one chain)
                                if _l.startswith(("v_exp_f32", "v_rcp_f32")):
                                    out.append("s_nop 0")
                    return out
                # silu_rate lines per MFMA, round-robin over the chains: a chain's next
                # line lands at least one MFMA after its last (rate <= chains)
                _left = silu_rate
                for _t in range(len(self.sq)):
                    if _left == 0:
                        break
                    _c = (self.rr + _t) % len(self.sq)
                    if self.sq[_c]:
                        out.append(self.sq[_c].pop(0))
                        _left -= 1
                        self.rr = (_c + 1) % len(self.sq)
                return out

            def flush(self):
                out = self.emit(None, 1 << 30)
                if self.td_def:
                    out += ["s_waitcnt lgkmcnt(0)"] + self.td_def
                    self.td_def = []
                if self.rk_def:
                    # last folded unit: XDL write -> VALU / accvgpr_read of its result
                    out += ["s_nop 7", "s_nop 7", "s_nop 7"] + self.rk_def
                    self.rk_def = []
                return out

        def emit_inplace(
            nxt_buf,
            g2sl,
            half=False,
            drop_s=False,
            refill=True,
            cstq=None,
            zero=False,
            pre_buf=None,
            defer=None,
            scl=None,
        ):
            """NEXT-K in-place refill, blocked-diagonal (see `_MXFP4_MBLK`); g2s takes the
            no-refill slots.  ``pre_buf`` folds this set's own prime reads into the same
            MFMA stream, so their LDS port time and latency hide in the opening MFMAs."""
            bm, bn = _MBM, _MBN
            ncol = 2 * ntb
            nib = nta // bm
            ncb = ncol // bn
            quads = []
            for D in range(nib + ncb - 1):
                for iib in range(nib):
                    cb = D - iib
                    if 0 <= cb < ncb:
                        for di in range(bm):
                            for dj in range(bn):
                                ii = iib * bm + di
                                col = cb * bn + dj
                                if half and col // ntb:
                                    continue  # R half: padding columns
                                if half and ii >= nta_h:
                                    continue  # quarter-N: M sub-tiles another wave took
                                quads.append((ii, col // ntb, col % ntb))
            if snake and not half:
                assert _MBN == 2 * ntb, "snake: a phase row has to be one whole column sweep"
                # dglu row-only: snake the column sweep row by row, so the MFMA two slots
                # after a row's last cell still reads that cell's B fragment. Phase B mirrors
                # phase A, so every phase opens on the column the previous one refilled first
                # (the late refills the phase barrier's lgkmcnt leaves in flight are read last).
                _rows = {}
                for _qd in quads:
                    _rows.setdefault(_qd[0], []).append(_qd)
                quads = []
                for _ri in sorted(_rows):
                    _rq = _rows[_ri]
                    quads += _rq[::-1] if ((_ri & 1) == (1 if nxt_buf else 0)) else _rq
            nsub_e = n_sub - 1 if drop_s else n_sub
            cells = []
            for q in quads:
                for s in range(nsub_e):
                    cells.append(q + (s,))
            mlist = []
            for ii, sl, ji, s in cells:
                tb = t_bl if sl == 0 else t_br
                sbfn = sbl_t if sl == 0 else sbr_t
                q = sl * nq + ii * ntb + ji
                oa, ob = ii % _ANG, ji
                at = t_a + ii * n_sub + s
                bt = tb + ji * n_sub + s
                sat = sa_t(s, ii // _ANG)
                sbt = sbfn(s)
                # A quad's opening k sub-step (cells run s-ascending per quad) may take the
                # src2 immediate 0 instead of its own accumulator: same result bit for bit,
                # and it makes the pre-loop AGPR clear dead.
                acc_in = "0" if (zero and s == 0) else f"${q}"
                if _TACC:  # acc = C^T: src0<->src1, scales, op_sel[0]<->op_sel[1]
                    osel = f"op_sel:[{ob & 1},{oa & 1},0] op_sel_hi:[{(ob >> 1) & 1},{(oa >> 1) & 1},0]"
                    mline = (
                        f"v_mfma_scale_f32_16x16x128_f8f6f4 ${q}, ${bt}, ${at}, {acc_in}, "
                        f"${sbt}, ${sat} {osel} cbsz:4 blgp:4"
                    )
                else:
                    osel = f"op_sel:[{oa & 1},{ob & 1},0] op_sel_hi:[{(oa >> 1) & 1},{(ob >> 1) & 1},0]"
                    mline = (
                        f"v_mfma_scale_f32_16x16x128_f8f6f4 ${q}, ${at}, ${bt}, {acc_in}, "
                        f"${sat}, ${sbt} {osel} cbsz:4 blgp:4"
                    )
                mlist.append((mline, at, bt, sat, sbt))
            last = {}
            for mi, (_ml, at, bt, sat, sbt) in enumerate(mlist):
                last[at] = mi
                last[bt] = mi
                last[sat] = mi
                last[sbt] = mi
            mid = set(t for t in last if t_a <= t < t_sc)  # operands (scales VGPR-direct)
            _pre = []  # staged in first-consumer order; the batch's WAR barrier moves to `_pbar`
            if pre_buf is not None:
                _fst = {}
                for mi, (_ml, at, bt, sat, sbt) in enumerate(mlist):
                    for rt in (at, bt, sat, sbt):
                        if rt in mid and rt not in _fst:
                            _fst[rt] = mi
                _pre = sorted((_fst[t], t) for t in mid)
            _pbar = min(len(mlist) - 1, len(_pre) + _SLOOK)
            _gset = {}
            if g2sl:
                _rfslot = set()
                _rf = set()
                for mi, (ml, at, bt, sat, sbt) in enumerate(mlist):
                    for rt in (at, bt, sat, sbt):
                        if rt in mid and last[rt] == mi and rt not in _rf:
                            _rfslot.add(mi)
                            _rf.add(rt)
                _g0 = _pbar + 1 if _pre else 0
                _free = [mi for mi in range(_g0, len(mlist)) if mi not in _rfslot]
                if gpar and n_sub == 2 and not drop_s:
                    _fp = [mi for mi in _free if mi % 2 == (gpar - 1)]
                    _free = _fp if len(_fp) >= len(g2sl) else _free
                _n = len(g2sl)
                if not (_DEFB and not half):
                    _free = _free[: max(_n, int(len(_free) * _MXFP4_G2S_SPAN))]
                _fgap = max(len(_free) // max(_n, 1), 1)
                for _k, _fi in enumerate(_free):
                    if (_k % _fgap == 0) and len(_gset) < _n:
                        _gsh = g2s_shift + (0 if _pre else g2s_shift_np)
                        _gset[min(_fi + _gsh, len(mlist) - 1)] = len(_gset)
            assert not scl or max(sc_slots) < len(mlist), "scale prefetch slot past the phase"
            # Deferred B drain (_DEFB): the previous phase's barrier left its B g2s in flight;
            # every vmem this phase issued before here is younger, so vmcnt(that count) retires
            # them, and the barrier makes the other waves' ones visible too.
            # Mid-phase scale prefetches (scl) count as they issue; the phase-end wait leaves only
            # the last 2*nsb vmem in flight, so they must all issue ahead of this phase's B g2s.
            _bw = [(defer is not None or bool(scl)) and _DEFB and refill and not half and pre_buf is None]
            _vsc = [defer or 0]
            _gB0 = _nvm(g2sl) - 2 * nsb if g2sl else 0

            def _bwait(tt, ng):
                if not _bw[0] or tt < t_bl:
                    return []
                _bw[0] = False
                return [f"s_waitcnt vmcnt({min(63, _vsc[0] + ng)})", "s_barrier"]

            out = []
            gi = 0
            refilled = set()
            _hold = []  # refills whose slot precedes the staged barrier (see below)
            _nlg = _pi = _pw = 0  # lgkm ops issued / staged reads issued / reads waited for
            _pat = {}
            for mi, (ml, at, bt, sat, sbt) in enumerate(mlist):
                while _pi < len(_pre) and min(_pre[_pi][0], _pbar) <= mi + _SLOOK:
                    _pat[_pi] = _nlg
                    out.append(ds_line(pre_buf, _pre[_pi][1]))
                    _pi += 1
                    _nlg += 1
                _due = max((r for r in range(_pw, _pi) if _pre[r][0] <= mi), default=-1)
                if _due >= 0:
                    out.append(f"s_waitcnt lgkmcnt({min(15, _nlg - 1 - _pat[_due])})")
                    _pw = _due + 1
                out.append(ml)
                if scl:
                    for _j, _l in enumerate(scl):
                        if sc_slots[_j] == mi:
                            # in VMEM order the prefetch has to stay among the loads the
                            # phase-end watermark drains, or the next phase reads it early
                            assert gi + _j < len(g2sl) + len(scl) - _WLV, "scale prefetch past the watermark"
                            if _DEFB and not half:
                                assert _nvm(g2sl[:gi]) <= _gB0, "deferred B: scale prefetch after a B g2s"
                            out.append(_l)
                            _vsc[0] += _nvm([_l])
                if refill:
                    for rt in (at, bt, sat, sbt):
                        if rt in mid and last[rt] == mi and rt not in refilled:
                            refilled.add(rt)
                            if _pre and mi <= _pbar:
                                _hold.append(ds_line(nxt_buf, rt))
                            else:
                                out += _bwait(rt, gi)
                                out.append(ds_line(nxt_buf, rt))
                                _nlg += 1
                if _pre and mi == _pbar:
                    # The peeled head's held refills read the prologue's k=1 fill. Every vmem
                    # this phase issued so far (its scale prefetches; its g2s start after this
                    # slot) is younger than that fill, and loads retire in issue order (see the
                    # deferred B drain above), so vmcnt(that count) retires the fill and leaves
                    # only the scale prefetches -- read a phase later -- in flight.
                    assert gi == 0 and cstq is None, "peeled head: vmem ahead of the staged barrier"
                    out += [f"s_waitcnt vmcnt({min(63, _vsc[0])}) lgkmcnt(0)", "s_barrier"]
                    out += _hold
                    _hold = []
                    _pw = len(_pre)
                if g2sl and mi in _gset and gi < len(g2sl):
                    out.append(g2sl[gi])
                    gi += 1
                if cstq is not None:
                    _ii, _sl, _ji, _s = cells[mi]
                    if _s == nsub_e - 1:
                        cstq.done(mi, _ii, _sl, _ji)
                    _em = cstq.emit(mi)
                    out += _em
                    _nlg += _nds(_em)
            while gi < len(g2sl):
                out.append(g2sl[gi])
                gi += 1
            if refill:
                for tt in range(t_a, NT + set_sz):  # end drain: refill still-pending temps
                    if half and t_br <= tt < t_sc:
                        continue  # R half: the variant never reads these fragments
                    if half and t_a + nta_h * n_sub <= tt < t_bl:
                        continue  # quarter-N: A fragments of another wave's M sub-tiles
                    if tt not in refilled:
                        out += _bwait(tt, gi)
                        out.append(ds_line(nxt_buf, tt))
            if cstq is not None:
                out += _CST_HAZ + cstq.flush()
            return out

        # With a 2-slot ring the next phase ds_reads the block this phase's g2s staged, from
        # chunks other waves issued, and nothing after the barrier waits on vmcnt: drain them all.
        # s_nop: keeps the first post-barrier issue off the cycle every wave leaves the barrier on
        # (lpin builds drop it: its 4 bytes would split the loop's MFMAs over two 8-byte
        # phases, and two s_nop there measured +0.5% on the big plain shapes).
        _ipend = f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})\ns_barrier" + "\ns_nop 0" * _LPBN

        # Under half_g2s the boundary body's BR g2s (issued last) fill a copy no ds_read touches,
        # so only they may stay in flight past its barrier.
        _WLVQ = min(_WLV, nsb) if half_g2s else 0
        _ipend_q = f"s_waitcnt vmcnt({_WLVQ}) lgkmcnt({_ELGK})\ns_barrier\ns_nop 0"

        # Deferred B drain: only for the full-tile body whose g2s list is (A, BL, BR) and whose
        # next phase defers its B refills behind its own wait (emit_inplace's ``defer``).
        _DEFB = defer_b_drain and _MXFP4_DEFER_B_DRAIN and not _SPLIT and not _ROT and not _COOP
        # Mid-phase scale prefetches (sc_slots): emit_inplace counts them into the deferred-B
        # wait as they issue and asserts each one issues ahead of the phase's first B g2s, so
        # "only B g2s left in flight" at the phase barrier still holds.
        _DEFB = _DEFB and (not sc_slots or _MXFP4_DEFB_SC)
        _ipend_d = f"s_waitcnt vmcnt({2 * nsb}) lgkmcnt({_ELGK})\ns_barrier" + "\ns_nop 0" * _LPBN

        def _ip(half):
            if half:
                return _ipend_q
            return _ipend_d if _DEFB else _ipend

        def _nvm(lines):
            return sum(ln.count("buffer_load") for ln in lines)

        # VGPR-direct scale prefetch: emit_sc_vgpr loads scale dwords to the pinned set (no LDS/ds_read).
        _pbsc = _PINBASE  # scale VGPRs pinned first (PINSC), at PINBASE
        _scw = 2 * n_sub  # scale dwords per operand (2 region groups x n_sub subs)
        _scwx = {1: "", 2: "x2", 4: "x4"}.get(_scw, f"x{_scw}")  # buffer_load width suffix

        _scvstep = 64 * (2 * n_sub) * 4  # lane-contig kk stride in bytes
        # A pair's two phases sit one kk stride apart, so the odd phase reads at an
        # immediate off the even phase's soffset and the pair advances once, not twice.
        _SCIMM = _KSV and not _COOP and _scvstep <= 4095

        def emit_sc_vgpr(tb, odd=False):
            p = _pbsc + tb
            o = f" offset:{_scvstep}" if (_SCIMM and odd) else ""
            return [
                f"buffer_load_dword{_scwx} v[{p}:{p + _scw - 1}], ${i_scvoff}, ${i_scrsa}, ${o_sca[0]} offen{o}",
                f"buffer_load_dword{_scwx} v[{p + _scw}:{p + 2 * _scw - 1}], ${i_scvoff}, ${i_scrsb}, ${o_sca[2]} offen{o}",
            ]

        def _scv_adv(n=1):
            if not n:
                return []
            return [
                f"s_add_u32 ${o_sca[0]}, ${o_sca[0]}, {n * _scvstep}",
                f"s_add_u32 ${o_sca[2]}, ${o_sca[2]}, {n * _scvstep}",
            ]

        # COOP 2-deep pipeline: each wave loads one group to SC_lds, s_barrier, then ds_reads A+B.
        def emit_sc_coop_g2s(buf):
            # one wave -> one group (4 dwords/lane) into SC_lds[buf] slot=wave_id.
            return [
                f"s_add_u32 m0, ${i_scgb[buf]}, 0\n"
                f"buffer_load_dwordx4 ${i_scvoff}, ${i_scrsa}, ${o_sca[0]} offen lds"
            ]

        def emit_sc_coop_ds(tb, buf):
            # ds_read this wave's A (slot wave_m) + B (slot 2+wave_n) groups from
            # SC_lds[buf] into the pinned scale set at PINBASE+tb.
            p = _pbsc + tb
            off = buf * sc_buf_stride
            _o = f" offset:{off}" if off else ""
            return [
                f"ds_read_b128 v[{p}:{p + _scw - 1}], ${i_scrb[0]}{_o}",
                f"ds_read_b128 v[{p + _scw}:{p + 2 * _scw - 1}], ${i_scrb[1]}{_o}",
            ]

        # coop phase barrier: full drain so the 1-ahead scale ds_read (lgkm, shares
        # the counter with operand ds_reads) is guaranteed complete before the next
        # phase's first MFMA.
        _ipend_coop = "s_waitcnt vmcnt(0) lgkmcnt(0)\ns_barrier"

        # deferred tail of the operand prefill: last ring slot issued after k=0 scale loads (hides latency).
        # With `apre` the caller also left k=1's A slot here, so the prologue's first wait spans
        # buf0 alone (64 KB/WG) instead of buf0 + k=1's A (96 KB): the k=0 LDS reads start one
        # A slot's worth of fill earlier and the rest of the prefill rides behind them.
        _APRE = _SPLIT or apre
        _NPRE = (nsa if _APRE else 0) + 2 * nsb

        def emit_g2s_pre():
            _bo = not _APRE
            # buf1 stages the k=1 block; when its instructions add a k-block themselves,
            # the soffset they get has to start one block lower again.
            _pk = f"{2 * _GBSK}" if _GBSK else f"${i_kstep}"
            _sb = [
                f"s_sub_u32 ${o_ta}, ${i_sa0}, {_pk}",
                f"s_sub_u32 ${o_tbl}, ${i_sbl0}, {_pk}",
                f"s_sub_u32 ${o_tbr}, ${i_sbr0}, {_pk}",
            ]
            if not _SPLIT:
                return _sb + emit_g2s(1, o_ta, o_tbl, o_tbr, b_only=_bo)
            r = _sb + emit_g2s(1, o_ta, o_tbl, o_tbr, only_rg=0, b_only=_bo)
            if _NOD == 3:
                r += [
                    f"s_sub_u32 ${o_ta}, ${i_sa0}, 128",
                    f"s_sub_u32 ${o_tbl}, ${i_sbl0}, 128",
                    f"s_sub_u32 ${o_tbr}, ${i_sbr0}, 128",
                ]
            return r + emit_g2s(1, o_ta, o_tbl, o_tbr, only_rg=1, b_only=_bo)

        # The fragments' loads ride the fold peel when the static fold peel is the only
        # exit: issued behind its trailing-scale loads, they never sit in front of a K-loop
        # wait (from the prologue they cost qkv/proj fwd ~2 us per call). Any other shape
        # loads them in the prologue.
        _RKLATE = _RK and _KPEEL and _CST and not _RUNTIME
        _RKDLY = 64

        def rank_loads():
            L = []
            # Younger than every load the prologue waits on, older than every loop
            # g2s: each later partial wait only gets stronger. Consumed in the peel.
            # Per-lane offsets go through the pack pool, idle until the peel: lane
            # l reads rank_a row 16 ti + l%16 and rank_b row ilv*(l%16) + tj, bf16
            # 4*(l/16) .. +3 (bytes 8*(l/16)).
            _t0, _t1 = f"v{_CDV + 8 * _NCBK}", f"v{_CDV + 8 * _NCBK + 1}"
            _va, _vb = f"v{_CDV}", f"v{_CDV + 1}"
            L += [
                f"v_mbcnt_lo_u32_b32 {_t0}, -1, 0",
                f"v_mbcnt_hi_u32_b32 {_t0}, -1, {_t0}",
                f"v_lshrrev_b32 {_t1}, 4, {_t0}",
                f"v_lshlrev_b32 {_t1}, 3, {_t1}",
                f"v_and_b32 {_t0}, 15, {_t0}",
                f"v_lshl_add_u32 {_va}, {_t0}, 5, {_t1}",
                f"v_lshl_add_u32 {_vb}, {_t0}, 7, {_t1}",
            ]
            for _j in range(nta):
                L.append(
                    f"buffer_load_dwordx2 ${o_rka[_j]}, {_va}, ${i_rk[0]}, ${i_rk[2]} offen"
                    + (f" offset:{_j * 512}" if _j else "")
                )
            for _sl in range(2):
                for _j in range(ntb):
                    L.append(
                        f"buffer_load_dwordx2 ${o_rkb[_sl][_j]}, {_vb}, ${i_rk[1]}, "
                        f"${i_rk[3 + _sl]} offen" + (f" offset:{_j * 32}" if _j else "")
                    )
            return L

        _cnt0 = 2 if (_KPEEL or _OPEEL) else 0
        L = [
            f"s_sub_u32 ${o_cnt}, {_cnt0}, ${i_nval}" if _CARRY else f"s_mov_b32 ${o_cnt}, {_cnt0}",
            f"s_mov_b32 ${o_sa}, ${i_sa0}",
            f"s_mov_b32 ${o_sbl}, ${i_sbl0}",
            f"s_mov_b32 ${o_sbr}, ${i_sbr0}",
        ]
        for g in range(4):
            L.append(f"s_mov_b32 ${o_sca[g]}, ${i_sca0[g]}")
        if _ROT:
            for t in range(3):
                for j in range(3):
                    L.append(f"s_mov_b32 ${o_pod[t][j]}, ${i_od[t][(j + 1) % 3]}")
            for t in range(2):
                q = o_nq[t]
                L.append(f"v_mov_b32 ${q[0]}, ${i_qu[t]}")
                L.append(f"v_lshlrev_b32 ${q[1]}, 1, ${i_qu[t]}")
                L.append(f"v_mov_b32 ${q[2]}, 0")
            L += emit_bases(0) + emit_bases(1)
        # in-place double-buffer prologue: read buf0 (k=0) into set0 before the loop.
        if _COOP:
            L += emit_g2s_pre()
            L.append("s_waitcnt vmcnt(0) lgkmcnt(0)")
            L.append("s_barrier")
            L += emit_ds(0, 0)
            L += emit_sc_coop_g2s(0)
            L += _scv_adv()
            if (ki is None) or (ki >= 2):
                L += emit_sc_coop_g2s(1)
                L += _scv_adv()
            L.append("s_waitcnt vmcnt(0)")
            L.append("s_barrier")
            L += emit_sc_coop_ds(0, 0)
            L.append("s_waitcnt lgkmcnt(0)")
        else:
            # VGPR-direct scale prologue: set A = phase-A iter0 scales.
            L += emit_sc_vgpr(0) + _scv_adv()
            L += emit_g2s_pre()
            # The k=1 fill is still the only vmem in flight and lands in a slot the loop
            # reads a phase later, so it can ride behind a watermark the CALLER picks --
            # but only where the peeled head phase stands between here and that read.
            L.append(f"s_waitcnt vmcnt({_NPRE}) lgkmcnt(0)")
            L.append("s_barrier")
            if _RK and not _RKLATE:
                L += rank_loads()
            if not _PSTAGE:
                # No head phase here: the loop's opening phase refills set1 straight out of
                # the k=1 slot, so this drain has to count that whole fill. A watermark over
                # it leaves the earliest A fragments reading the slot before the DMA lands.
                L += emit_ds(0, 0)
                L.append("s_waitcnt vmcnt(0) lgkmcnt(0)")
                L.append("s_barrier")
            elif not k1_watermark:
                L.append("s_waitcnt vmcnt(0)")
                L.append("s_barrier")
        # K%256 (odd KI): the do-while processes 256-blocks in PAIRS; an odd trailing block is an MFMA tail (or _OPEEL).
        _has_loop = _RUNTIME or (ki >= 2)
        _has_tail = (ki is not None) and bool(ki & 1) and not _OPEEL

        if _has_loop:
            # unroll-2 body (phase A even-k, phase B odd-k); scale loads lead the mfma stream.
            def emit_phase_a(half, zero=False, pre_buf=None):
                # phase A: consume set0; g2s P+2 -> LDS0, ds_read P+1 (LDS1) -> set1.
                _scb[0] = 0
                if _COOP:
                    _scA = emit_sc_coop_g2s(0) + emit_sc_coop_ds(nsct, 1)
                else:
                    _scA = emit_sc_vgpr(nsct)
                _gA = emit_g2s(0, o_sa, o_sbl, o_sbr, half and half_g2s)
                if _ROT:  # rotate first (phase A's own g2s dest is the new head)
                    _gA = emit_rot() + mix_g2s(_gA, emit_bases(0))
                if sc_slots and not _COOP:
                    return emit_inplace(1, _gA, half, zero=zero, pre_buf=pre_buf, scl=_scA) + _scv_adv(
                        0 if _SCIMM else 1
                    )
                return (
                    _scA
                    + emit_inplace(1, _gA, half, zero=zero, pre_buf=pre_buf, defer=_nvm(_scA))
                    + _scv_adv(0 if _SCIMM else 1)
                )

            def emit_bsoff():
                # phase B's g2s soffsets (this pair's odd 256-K block); with the buf skew
                # its instructions add the block themselves and phase A's soffsets serve.
                if _GBSK:
                    return []
                return [
                    f"s_add_u32 ${o_ta}, ${o_sa}, ${i_kstep}",
                    f"s_add_u32 ${o_tbl}, ${o_sbl}, ${i_kstep}",
                    f"s_add_u32 ${o_tbr}, ${o_sbr}, ${i_kstep}",
                ]

            def emit_acc_clear(lo, hi):
                # Explicit clear for accumulators no src2-immediate MFMA reaches (see emit_head).
                ls = []
                for q in range_constexpr(lo, hi):
                    for e in range_constexpr(4):
                        r = acc_reg(q, e)
                        ls.append(f"v_accvgpr_write_b32 {r}, 0" if r[0] == "a" else f"v_mov_b32 {r}, 0")
                return ls

            def emit_head(half, l_head=7, pre_buf=None):
                """Peeled copy of the first phase A with the accumulators written rather than
                accumulated, then a jump into the loop body at phase B.  The dynamic phase
                order (A B A B ...) and the trip count are unchanged, so every soffset/ring
                rotation still advances exactly once per phase."""
                B = emit_phase_a(half, zero=True, pre_buf=pre_buf)
                if half and _has_tail:
                    # The R half sits out this body but the shared tail still accumulates into it.
                    B += emit_acc_clear(nq, NT)
                return B + [_ip(half)] + emit_bsoff() + [f"s_branch {l_head}f"]

            def _mid_sync(lines):
                n = _MXFP4_MID_SYNC
                if not n or len(lines) < 2 * (n + 1):
                    return lines
                out, step = [], len(lines) // (n + 1)
                for i in range(n + 1):
                    out += lines[i * step : (i + 1) * step if i < n else len(lines)]
                    if i < n:
                        out.append("s_barrier")
                return out

            def emit_loop(lbl, half, l_head=7):
                B = [f".p2align {lpin[0]}"] + ["s_nop 0"] * (lpin[1] // 4) if lpin else []
                B += [f"{lbl}:"]
                B += _mid_sync(emit_phase_a(half))
                B.append(_ip(half))
                B += emit_bsoff()
                if _ZACC:
                    B.append(f"{l_head}:")  # loop entry for the peeled head phase A
                # phase B: consume set1; g2s P+2 -> LDS1, ds_read P+1 (LDS0) -> set0.
                _scb[0] = nsct
                if _COOP:
                    _scB = emit_sc_coop_g2s(1) + emit_sc_coop_ds(0, 0)
                else:
                    _scB = emit_sc_vgpr(0, odd=True)
                _bs = (o_sa, o_sbl, o_sbr) if _GBSK else (o_ta, o_tbl, o_tbr)
                _gB = emit_g2s(1, *_bs, half and half_g2s)
                if _ROT:
                    _gB = mix_g2s(_gB, emit_bases(1))
                if sc_slots and not _COOP:
                    B += _mid_sync(emit_inplace(0, _gB, half, scl=_scB))
                else:
                    B += _scB + _mid_sync(emit_inplace(0, _gB, half, defer=_nvm(_scB)))
                B += _scv_adv(2 if _SCIMM else 1)
                _adv = []
                for _so in (o_sa, o_sbl, o_sbr):
                    if _KSV:
                        _adv.append(f"s_add_u32 ${_so}, ${_so}, {2 * _KSV}")
                    else:
                        _adv.append(f"s_add_u32 ${_so}, ${_so}, ${i_kstep}")
                        _adv.append(f"s_add_u32 ${_so}, ${_so}, ${i_kstep}")
                # The counter started at (first - bound), so its own carry-out is the exit.
                _adv.append(f"s_add_u32 ${o_cnt}, ${o_cnt}, 2")
                if not _CARRY:
                    _loop_bound = o_npv if _RTPEEL else (o_sct if _RUNTIME else i_nval)
                    _adv.append(f"s_cmp_lt_u32 ${o_cnt}, ${_loop_bound}")
                B += (_adv + [_ip(half)]) if adv_pre else ([_ip(half)] + _adv)
                B.append(f"s_cbranch_scc0 {lbl}b" if _CARRY else f"s_cbranch_scc1 {lbl}b")
                # Loop exit (fall-through): the last phase's deferred B g2s retire here, so no
                # tail, peel or code after the asm block ever sees one in flight.
                return B + (["s_waitcnt vmcnt(0)", "s_barrier"] if _DEFB and not half else [])

            def emit_peel(half):
                # Peeled last iteration: keeps phase A's refill + scale prefetch, drops the g2s (past K's end).
                B = [f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})", "s_barrier"]
                _scb[0] = 0
                B += emit_sc_vgpr(nsct) + emit_inplace(1, [], half)
                B.append(f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})")
                _scb[0] = nsct
                B += emit_inplace(0, [], half, drop_s=bool(half_k) or not full_peel, refill=False)
                return B

            def emit_peel_fold(half, sw=0):
                """Peeled last iteration with the C store folded into its MFMA stream, so each
                accumulator is final after n_st MFMAs and its stores ride all the later ones.
                Per-accumulator MFMA order is unchanged, so C is bit-identical."""
                nsl = 1 if half else 2
                nta_e = nta_h if half else nta
                n_tail = 1 if half_k else n_sub  # sub-steps taken from the block after sw
                n_st = n_sub + n_tail  # MFMA sub-steps this peel consumes per accumulator
                cq = CstSched()
                sc_f, sc_t = (0, nsct) if sw == 0 else (nsct, 0)

                def aw(ii, s):  # rolling A window: k sub-steps + the trailing block's
                    return t_a + (ii % 2) * (n_sub + 2) + s

                def b1(sl, ji, s):  # trailing block's B: sub-step 0 in the A window's spare
                    if s == 0:  # slots (or _XB0 when it has none), the rest after them
                        base = t_x + (n_sub - 1) * 2 * ntb if _XB0 else t_a + _AWIN
                        return base + sl * ntb + ji
                    return t_x + (s - 1) * 2 * ntb + sl * ntb + ji

                def rd_a(ii, s):
                    buf, ss = (sw, s) if s < n_sub else (1 - sw, s - n_sub)
                    return f"ds_read_b128 ${aw(ii, s)}, ${i_ab[buf][ss]} offset:{ii * ts_a}"

                def rd_b1(sl, ji, s):
                    bb, bo = b_rd(sl, 1 - sw, s, ji)
                    return f"ds_read_b128 ${b1(sl, ji, s)}, ${bb} offset:{bo}"

                def mfl(ii, sl, ji, s):
                    q = sl * nq + ii * ntb + ji
                    oa, ob = ii % _ANG, ji
                    se = s if s < n_sub else s - n_sub
                    scb = sc_f if s < n_sub else sc_t
                    at = aw(ii, s)
                    bt = (t_bl if sl == 0 else t_br) + ji * n_sub + se if s < n_sub else b1(sl, ji, se)
                    sat = t_sc + scb + (ii // _ANG) * n_sub + se
                    sbt = t_sc + scb + (2 + sl) * n_sub + se
                    if _TACC:  # acc = C^T (swap operands/scales/op_sel)
                        osel = f"op_sel:[{ob & 1},{oa & 1},0] op_sel_hi:[{(ob >> 1) & 1},{(oa >> 1) & 1},0]"
                        return (
                            f"v_mfma_scale_f32_16x16x128_f8f6f4 ${q}, ${bt}, ${at}, ${q}, "
                            f"${sbt}, ${sat} {osel} cbsz:4 blgp:4"
                        )
                    osel = f"op_sel:[{oa & 1},{ob & 1},0] op_sel_hi:[{(oa >> 1) & 1},{(ob >> 1) & 1},0]"
                    return (
                        f"v_mfma_scale_f32_16x16x128_f8f6f4 ${q}, ${at}, ${bt}, ${q}, "
                        f"${sat}, ${sbt} {osel} cbsz:4 blgp:4"
                    )

                _rq = [(s * ntb, rd_a(0, s)) for s in range(n_sub, n_st)]  # row 0 reuses live regs
                for sl in range(nsl):
                    for s in range(n_tail):
                        for ji in range(ntb):
                            _rq.append((sl * n_st * ntb + (n_sub + s) * ntb + ji, rd_b1(sl, ji, s)))
                _rq.sort(key=lambda r: r[0])
                _RLOOK = _SLOOK
                _sg = {"n": 0, "i": 0, "lgk": 0, "vm": False, "at": {}}

                def stage(j):
                    """Issue row 0's staged reads up to _RLOOK MFMAs ahead of MFMA ``j``, then
                    the waits MFMA ``j`` needs.  lgkmcnt retires in order, so a read's issue
                    slot is all the accounting a partial wait takes."""
                    ls = []
                    while _sg["i"] < len(_rq) and _rq[_sg["i"]][0] <= j + _RLOOK:
                        _sg["at"][_sg["i"]] = _sg["n"]
                        ls.append(_rq[_sg["i"]][1])
                        _sg["i"] += 1
                        _sg["n"] += 1
                    due = [r for r in range(_sg["i"]) if _rq[r][0] <= j]
                    if due and due[-1] + 1 > _sg["lgk"]:
                        ls.append(f"s_waitcnt lgkmcnt({_sg['n'] - 1 - _sg['at'][due[-1]]})")
                        _sg["lgk"] = due[-1] + 1
                    if not _sg["vm"] and j >= n_sub * ntb:
                        # trailing scales; no store in flight (the rank fragments, younger, may be)
                        ls.append(f"s_waitcnt vmcnt({(nta + 2 * ntb) if _RKLATE else 0})")
                        _sg["vm"] = True
                    return ls

                B = ["s_waitcnt vmcnt(0) lgkmcnt(0)", "s_barrier"]
                B += emit_sc_vgpr(sc_t)
                if _RKLATE:
                    B += rank_loads()
                mi = 0
                for ii in range(nta_e):
                    if ii:
                        B.append("s_waitcnt lgkmcnt(0)")
                    j = 0
                    for sl in range(nsl):
                        # k sub-step outer: the tail's per-accumulator chain is shorter than the body's, so blocked-diagonal it.
                        for s in range(n_st):
                            for ji in range(ntb):
                                if not ii:
                                    B += stage(j)
                                B.append(mfl(ii, sl, ji, s))
                                if s == n_st - 1:
                                    cq.done(mi, ii, sl, ji)
                                _em = cq.emit(mi)
                                B += _em
                                _sg["n"] += _nds(_em)
                                mi += 1
                                j += 1
                                if j == _ARD and ii + 1 < nta_e:
                                    for ss in range(n_st):
                                        B.append(rd_a(ii + 1, ss))
                                    if not ii:
                                        _sg["n"] += n_st
                B += _CST_HAZ + cq.flush()
                return B

            def emit_peel_rt(half, lbl, l_clr=8, l_end=9, l_head=7, l_body=None):
                """Hw-loop stopped two phases early plus the peeled copy, for a runtime trip
                count. The peel consumes k-blocks already in LDS, so it issues no g2s and
                an in-flight store cannot serialise a wait through the unified vmcnt.
                A trip count too small for the loop also skips the src2-immediate head, so
                that branch clears the accumulators itself."""
                B = [
                    f"s_cmp_lt_u32 ${i_nval}, 4",
                    f"s_cbranch_scc1 {l_clr if _ZACC else lbl}f",
                ]
                if _ZACC:
                    B += emit_head(half, l_head)
                B += emit_loop(l_body if l_body is not None else ("2" if half else "1"), half, l_head)
                B.append(f"{lbl}:")
                B.append(f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})")
                B.append("s_barrier")
                _scb[0] = 0
                B += emit_sc_vgpr(nsct) + emit_inplace(1, [], half)
                B.append(f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})")
                _scb[0] = nsct
                B += emit_inplace(0, [], half, refill=False, cstq=CstSched())
                if _ZACC:
                    # kept out of line so the loop-taken path never fetches through it
                    B += (
                        [f"s_branch {l_end}f", f"{l_clr}:"]
                        + emit_acc_clear(0, nq_h if half else NT)
                        + [f"s_branch {lbl}b", f"{l_end}:"]
                    )
                return B

            def emit_runtime_zero(half):
                """Drain speculative prologue traffic and materialize zero accumulators.

                An empty group runs no MFMA at all, so nothing has written the
                accumulators -- not even the src2-immediate head.  They have to be
                cleared explicitly before the store drains them, or the group writes
                out whatever the previous tile left in the AGPRs."""
                B = ["s_waitcnt vmcnt(0) lgkmcnt(0)"]
                if not _CST:
                    return B
                B += emit_acc_clear(0, nq_h if half else NT)
                cq = CstSched()
                mi = 0
                for ii in range(nta_h if half else nta):
                    for sl in range(1 if half else 2):
                        for ji in range(ntb):
                            cq.done(mi, ii, sl, ji)
                            mi += 1
                return B + _CST_HAZ + cq.flush()

            def emit_runtime_odd_tail(half, no_loop=False):
                """Consume the staged final phase-A block without issuing a refill.

                Set 0 already holds this block's scales on both entries -- the nval=1 one
                still carries the prologue's set, and the loop runs an even phase count
                here, so the ring lands back on set 0 with its last prefetch aimed at this
                block (the compile-time odd tail relies on the same thing).  Reloading them
                is not merely redundant: the load goes to the OTHER ping-pong set, which
                nothing below reads, and it is still in flight when the block ends.

                ``no_loop`` marks the nval=1 entry: it has not run the src2-immediate head,
                so under _ZACC the accumulators have to be materialized here.  Without
                _ZACC they arrive as tied zero operands and need no clear."""
                _scb[0] = 0
                B = ["s_waitcnt vmcnt(0) lgkmcnt(0)"]
                if no_loop and _ZACC:
                    B += emit_acc_clear(0, nq_h if half else NT)
                # The g2s that staged this block is per-wave: s_waitcnt retires only the
                # issuing wave's loads, while the ds_reads below consume LDS the whole
                # workgroup filled.
                B.append("s_barrier")
                return B + emit_inplace(
                    0,
                    [],
                    half,
                    refill=False,
                    cstq=CstSched() if _CST else None,
                )

            def emit_runtime(half, tag):
                """Uniform zero/even/odd dispatcher for a raw count of 256-K phases."""
                bound = o_npv if _RTPEEL else o_sct
                base = 30 if half else 5
                (
                    zero,
                    even,
                    odd_tail,
                    even_peel,
                    done,
                    odd_one,
                    p_clr,
                    p_end,
                    h_odd,
                    h_even,
                    h_peel,
                    b_odd,
                    b_even,
                    b_peel,
                ) = range(base, base + 14)
                B = [
                    f"s_cmp_eq_u32 ${i_nval}, 0",
                    f"s_cbranch_scc1 {zero}f",
                    f"s_and_b32 ${o_par}, ${i_nval}, 1",
                    f"s_cmp_eq_u32 ${o_par}, 0",
                    f"s_cbranch_scc1 {even}f",
                    f"s_sub_u32 ${bound}, ${i_nval}, 1",
                    f"s_cmp_eq_u32 ${bound}, 0",
                    f"s_cbranch_scc1 {odd_one}f",
                ]
                # nval >= 3 and odd: the loop runs, so it needs the same accumulator
                # init every other branch gets.
                if _ZACC:
                    B += emit_head(half, h_odd)
                B += emit_loop(b_odd, half, h_odd)
                B.append(f"{odd_tail}:")
                B += emit_runtime_odd_tail(half)
                B += [f"s_branch {done}f", f"{odd_one}:"]
                B += emit_runtime_odd_tail(half, no_loop=True)
                B += [f"s_branch {done}f", f"{even}:"]
                if _RTPEEL:
                    B.append(f"s_sub_u32 ${bound}, ${i_nval}, 2")
                    B += emit_peel_rt(half, even_peel, p_clr, p_end, h_peel, b_peel)
                else:
                    B.append(f"s_mov_b32 ${bound}, ${i_nval}")
                    B += emit_loop(b_even, half, h_even)
                B += [f"s_branch {done}f", f"{zero}:"]
                B += emit_runtime_zero(half)
                B.append(f"{done}:")
                return B

            def emit_peel_odd(half):
                """Odd trip count (so a 128-tail K only): peel the last full pair's phase A
                so the trailing half k-block merges into the phase behind it, giving the
                fused store an even KI's whole-peel window. The peeled phase A is a copy."""
                # Inside the loop a pair's scale advance belongs to phase B; out here this
                # phase A stands alone and the trailing half block reads one step past it.
                return emit_phase_a(half) + _scv_adv(1 if _SCIMM else 0) + emit_peel_fold(half, sw=1)

            # Boundary N-block variant: same drain/barrier sequence, R-half MFMAs dropped.
            if half_n is not None:
                L.append(f"s_cmp_lg_u32 ${i_hn}, 0")
                L.append("s_cbranch_scc1 3f")

            def emit_peel_rm(half):
                # Masked LoRA dgrad fold: emit_peel with the masked fold riding the last phase.
                B = [f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})", "s_barrier"]
                _scb[0] = 0
                B += emit_sc_vgpr(nsct) + rm_loads() + emit_inplace(1, [], half)
                B.append(f"s_waitcnt vmcnt(0) lgkmcnt({_ELGK})")
                _scb[0] = nsct
                B += emit_inplace(
                    0, [], half, drop_s=bool(half_k) or not full_peel, refill=False, cstq=CstSched()
                )
                return B

            _peel = emit_peel_rm if _RM else (emit_peel_fold if _CST else emit_peel)

            def emit_body(lbl, half):
                if _RUNTIME:
                    return emit_runtime(half, lbl)
                B = (emit_head(half, pre_buf=0 if _PSTAGE else None) if _ZACC else []) + emit_loop(
                    "2" if half else "1", half
                )
                if _KPEEL:
                    B += _peel(half)
                elif _OPEEL:
                    B += emit_peel_odd(half)
                return B

            L += emit_body("5", False)
            if half_n is not None:
                L.append("s_branch 4f")
                L.append("3:")
                L += emit_body("6", True)
                L.append("4:")

        if _has_tail:
            # odd-KI trailing phase-A (MFMA-only): operands + set0 scales already staged, just drain and run.
            L.append("s_waitcnt vmcnt(0) lgkmcnt(0)")
            _scb[0] = 0
            _nst = n_sub - 1 if half_k else n_sub
            _cq = CstSched() if _CST else None
            _mi = 0
            _bm, _bn = _MBM, _MBN  # match loop-body block (see emit_inplace)
            _ncol = 2 * ntb
            _nib = nta // _bm
            _ncb = _ncol // _bn
            for _D in range(_nib + _ncb - 1):
                for _iib in range(_nib):
                    _cb = _D - _iib
                    if 0 <= _cb < _ncb:
                        for _di in range(_bm):
                            for _dj in range(_bn):
                                for _s in range(_nst):
                                    _ii = _iib * _bm + _di
                                    _col = _cb * _bn + _dj
                                    _sl = _col // ntb
                                    _ji = _col % ntb
                                    _tb = t_bl if _sl == 0 else t_br
                                    _sbfn = sbl_t if _sl == 0 else sbr_t
                                    _q = _sl * nq + _ii * ntb + _ji
                                    _oa, _ob = _ii % _ANG, _ji
                                    _at = t_a + _ii * n_sub + _s
                                    _bt = _tb + _ji * n_sub + _s
                                    _sat = sa_t(_s, _ii // _ANG)
                                    _sbt = _sbfn(_s)
                                    # tail-only body (no loop ran): its opening sub-step is the
                                    # quad's first MFMA, so it can carry the src2 immediate 0.
                                    _ai = "0" if (_ZACC and not _has_loop and _s == 0) else f"${_q}"
                                    if _TACC:  # acc = C^T (swap operands/scales/op_sel)
                                        _osel = (
                                            f"op_sel:[{_ob & 1},{_oa & 1},0] "
                                            f"op_sel_hi:[{(_ob >> 1) & 1},{(_oa >> 1) & 1},0]"
                                        )
                                        L.append(
                                            f"v_mfma_scale_f32_16x16x128_f8f6f4 ${_q}, ${_bt}, "
                                            f"${_at}, {_ai}, ${_sbt}, ${_sat} {_osel} cbsz:4 blgp:4"
                                        )
                                    else:
                                        _osel = (
                                            f"op_sel:[{_oa & 1},{_ob & 1},0] "
                                            f"op_sel_hi:[{(_oa >> 1) & 1},{(_ob >> 1) & 1},0]"
                                        )
                                        L.append(
                                            f"v_mfma_scale_f32_16x16x128_f8f6f4 ${_q}, ${_at}, "
                                            f"${_bt}, {_ai}, ${_sat}, ${_sbt} {_osel} cbsz:4 blgp:4"
                                        )
                                    if _cq is not None:
                                        if _s == _nst - 1:
                                            _cq.done(_mi, _ii, _sl, _ji)
                                        L += _cq.emit(_mi)
                                    _mi += 1
            if _cq is not None:
                L += _CST_HAZ + _cq.flush()
        # Every exit can leave ds_reads in flight: a phase barrier waits only to lgkmcnt(_ELGK), and the
        # last phase still prefetches the next k-block's operands into this block's temps. LLVM cannot see
        # them, so it takes the temps for dead outputs and hands their VGPRs to the next value it computes
        # -- which a late LDS return then overwrites (AIMA-354: the dglu epilogue's row index, under
        # concurrent HBM traffic). Retire them before the registers are given back.
        L.append("s_waitcnt lgkmcnt(0)")
        if tail_drain:
            # ... and the last MFMAs' results settle before compiler VALU reads them
            # (an XDL-write -> VALU-read gap the hazard recognizer cannot see in asm).
            L += ["s_waitcnt vmcnt(0) lgkmcnt(0)", "s_nop 15", "s_nop 15"]
        # ── register pinning (PIN + PINSC): scales LOW (PINBASE), then the traded
        # accumulator slice, then whatever frags did not move to AGPR ──
        # Bypasses the LLVM RA "Cannot decrease cascade number" crash and aligns
        # the scale literals to the PINBASE base that emit_sc_vgpr writes.  The trade
        # swaps equal dword counts, so _CDV -- and the whole arch-VGPR extent -- is
        # exactly where it was before any accumulator moved.
        _vtmp = ["=&v"] * ntmp2
        bv = _PINBASE
        _trd = 0  # fragment tuples traded into AGPR, stacked above the AGPR accumulators
        for s in range(NSET):
            order = list(range(ntmp))
            _nsc2 = nsct * 2  # 2 ping-pong scale sets (VGPR-direct)
            for j in range(_nsc2):
                _vtmp[s * set_sz + ntmp + j] = f"=&{{v{bv}}}"
                bv += 1
            bv += 4 * _NAV  # the accumulator tuples traded into arch VGPR sit here
            for j in order:  # frags: vector<4xi32> = 4 registers of the file they landed in
                if _trd < _NAV:
                    _ab = 4 * (NT - _NAV + _trd)
                    _vtmp[s * set_sz + j] = f"=&{{a[{_ab}:{_ab + 3}]}}"
                    _trd += 1
                else:
                    _vtmp[s * set_sz + j] = f"=&{{v[{bv}:{bv + 3}]}}"
                    bv += 4
        _vtmp += ["=&v"] * _nvx  # split: rotating ds_read bases + ring offsets
        cons = ",".join(
            (
                [f"={'&' if f == 'v' else ''}{{{f}[{b}:{b + 3}]}}" for f, b in map(acc_base, o_acc)]
                if (_CST or _ZACC)
                else ["=a"] * NT
            )
            + _vtmp
            + ["=&s"] * (12 + (10 if _ROT else 0))  # cnt+3soff+3tmp+4scsoff+1sctmp(+ring)
            + ((["=&s"] + ["=&v"] * 8) if _CST else [])  # fused store scratch
            + [f"=&{{v{_CDV + j}}}" for j in range(_NCDV)]  # wide store data pool
            + (["=&s"] if _RTPEEL else [])  # runtime peel loop bound
            + (["=&s"] if _RUNTIME else [])  # runtime dispatch parity scratch
            # rank fold fragments, pinned right above the pack pool (an unpinned 64-bit
            # early-clobber here trips the same RA cascade assert the pinning avoids)
            + (
                [f"=&{{v[{_CDV + _NCDV + 2 * j}:{_CDV + _NCDV + 2 * j + 1}]}}" for j in range(nta + 2 * ntb)]
                if _RK
                else []
            )
            + (([f"=&{{v{_RMV + j}}}" for j in range(_NRM)] + ["=&s"]) if _RM else [])
            + ["v"] * ((nbuf + 2 * nbuf_b) * n_sub)  # a(nbuf)/bl/br(nbuf_b) ds_read bases
            + ["s"] * (nbuf + 2 * nbuf_b)  # g2s dest bases
            + ["v"] * (nsa + nsb)  # voffsets
            + ["s", "s", "s", "v", "s"]  # rsrc_a, rsrc_b, kstep, scv, nval
            + ["s", "s", "s"]  # operand soffset inits A/BL/BR
            + ["v"] * _nscbuf  # scale LDS read base (reserved)
            + ["s"] * _nscbuf  # scale LDS g2s dest base (reserved)
            + ["s", "s"]  # scale rsrc A, B
            + ["v"]  # scale voffset
            + ["s", "s", "s", "s"]  # scale soffset inits (A-g0, A-g1, BL, BR)
            + (["s"] if half_n is not None else [])  # half-N variant selector
            + ["s"] * (3 * _NOD)  # odd-ring g2s dest bases
            + (["v"] * 2 if _ROT else [])  # odd-ring per-lane slot strides
            + (["s", "s", "v", "s"] if _CST else [])  # C SRDs (L,R), voffset, row bytes
            + (["v"] * (2 * nbuf_b * n_sub) if _BSPL else [])  # even-region B bases
            + (["s", "s", "s", "s", "s"] if _RK else [])  # rank fragment addressing
            + (["s", "s", "s"] if _RM else [])  # mask SRD, soffset, LDS base
            + (["v", "v"] if _TLDS else [])  # l1 transpose staging addresses
            + ([] if _ZACC else [str(q) for q in o_acc])  # tied accs (src2 imm 0 instead)
            # The K-loop's own s_cmp/carry rewrites SCC. Without the clobber a caller that
            # wraps this body in a loop keeps its back-edge condition in SCC across the blob.
            + ["~{scc}"]
            + (["~{m0}"] if _RM else [])  # the peel fold may follow a persistent walk
        )
        st = (
            "!llvm.struct<("
            + ", ".join(
                ["vector<4xf32>"] * NT
                + (["vector<4xi32>"] * ntmp + ["i32"] * nsct + ["i32"] * _scextra) * NSET
                + ["i32"] * _nvx
                + ["i32"] * (12 + (10 if _ROT else 0))
                + ["i32"] * (9 if _CST else 0)
                + ["i32"] * _NCDV
                + ["i32"] * (1 if _RTPEEL else 0)
                + ["i32"] * (1 if _RUNTIME else 0)
                + ["vector<2xi32>"] * ((nta + 2 * ntb) if _RK else 0)
                + ["i32"] * ((_NRM + 1) if _RM else 0)
            )
            + ")>"
        )
        asm = "\n".join(["s_nop 0"] * pad_nops + L)
        ins = []
        for b in range_constexpr(nbuf):  # A pool
            for s in range_constexpr(n_sub):
                ins.append(_raw(a_base[b][s]))
        for fr in (bl_base, br_base):  # B pool
            for b in range_constexpr(nbuf_b):
                for s in range_constexpr(n_sub):
                    ins.append(_raw(fr[b][s]))
        for b in range_constexpr(nbuf):  # g2s A dest
            ins.append(_raw(abase[b]))
        for fr in (blbase, brbase):  # g2s B dest
            for b in range_constexpr(nbuf_b):
                ins.append(_raw(fr[b]))
        for v in gl_a:
            ins.append(_raw(v))
        for v in gl_b:
            ins.append(_raw(v))
        ins.append(_raw(rsrc_a))
        ins.append(_raw(rsrc_b))
        ins.append(_raw(kstep))
        ins.append(_raw(scv))
        ins.append(_raw(nval))
        ins.append(_raw(soff0))
        ins.append(_raw(soff0_bl))
        ins.append(_raw(soff0_br))
        for b in range_constexpr(_nscbuf):
            ins.append(_raw(sc_rb[b]))  # scale LDS read base (reserved)
        for b in range_constexpr(_nscbuf):
            ins.append(_raw(sc_gb[b]))  # scale LDS g2s dest base (reserved)
        ins.append(_raw(sc_rsa))
        ins.append(_raw(sc_rsb))  # scale rsrc
        ins.append(_raw(sc_voff))  # scale voffset
        for g in range_constexpr(4):
            ins.append(_raw(sc_soff0[g]))  # scale soffset inits
        if half_n is not None:
            ins.append(_raw(half_n))
        if _SPLIT:
            for _fr in range_constexpr(3):
                for _j in range_constexpr(_NOD):
                    ins.append(_raw(split[_fr][_j]))  # odd-ring g2s dest bases
            if _ROT:
                ins.append(_raw(split[3]))
                ins.append(_raw(split[4]))  # odd-ring slot strides (A, B)
        if _CST:
            for _ci in range_constexpr(4):
                ins.append(_raw(cst[_ci]))  # C SRD L/R, per-lane voffset, row bytes
        if _BSPL:
            for _fr in b_base_even:  # even-region B bases (BL, BR)
                for _b in range_constexpr(nbuf_b):
                    for _s in range_constexpr(n_sub):
                        ins.append(_raw(_fr[_b][_s]))
        if _RK:
            for _v in rank:
                ins.append(_raw(_v))  # SRD a/b, soffset a/bl/br, voffset a/b
        if _RM:
            for _v in rmask:
                ins.append(_raw(_v))
        if self.tacc and tacc_lds is not None:
            for _v in tacc_lds:
                ins.append(_raw(_v))  # l1 transpose staging write / read address
        if not _ZACC:
            for q in range_constexpr(nq):
                ins.append(_raw(cL[q]))
            for q in range_constexpr(nq):
                ins.append(_raw(cR[q]))
        r = _llvm.inline_asm(ir.Type.parse(st), ins, asm, cons, has_side_effects=True)
        o = [Vec(_llvm.extractvalue(ir.Type.parse("vector<4xf32>"), r, [q])) for q in range_constexpr(nq * 2)]
        return o[:nq], o[nq:]


# ── Compile factory (NT, BLOCK_M=BLOCK_N=BLOCK_K=256) ─────────────────────────


# The packed B-scale layout hangs off one switch -- whether the C store folds into the tail
# MFMA stream -- so the GEMM build and the standalone scale preshuffle both read it from here.
# A copy of this rule elsewhere could drift, and the GEMM would then misread correctly packed scales.

import primus_turbo.flydsl.utils.gemm_epilogue_helper_mlperf as _geh  # noqa: E402
import primus_turbo.flydsl.utils.prims as _prims  # noqa: E402


def _cvt8_word(vf8, scale_native_f32, seed=None):
    """``_cvt_8_to_word`` with the non-SR word started from undef: the four converts
    write all four bytes, so a zeroed start only costs a ``v_mov`` per word."""
    if seed is not None:
        return _geh._cvt_8_to_word(vf8, scale_native_f32, seed)
    acc = _llvm.mlir_undef(T.i32)
    for pair in range_constexpr(4):
        i = 2 * pair
        acc = rocdl.cvt_scalef32_pk_fp4_f32(T.i32, acc, vf8[i], vf8[i + 1], scale_native_f32, pair)
    return acc


def _bf16_word_absmax_bits(words):
    """f32 bits of max |v| over the bf16 pairs packed in ``words`` (i32 each).

    A bf16 is the top half of the f32 it widens to, so |v| ordered as an f32 is its
    15 magnitude bits ordered as an unsigned int: mask the two sign bits, take a
    packed u16 max across the words, fold the two halves, and the max half shifted
    to the top is exactly the f32 ``_amax_i32`` builds from the widened values."""
    from flydsl._mlir.dialects import arith as _sa

    v2 = ir.VectorType.get([2], T.i16)
    m = None
    for w in words:
        x = _llvm.BitcastOp(v2, _raw(fx.Int32(w) & 0x7FFF7FFF)).result
        m = x if m is None else _sa.MaxUIOp(m, x).result
    mi = fx.Int32(_llvm.BitcastOp(T.i32, m).result)
    hi = mi & fx.Int32(-65536)
    lo = mi << fx.Int32(16)
    return fx.Int32(arith.select(hi > lo, _raw(hi), _raw(lo)))


def _rht16_mfma_a_par(lane_id):
    """``srcA`` pair for the col RHT that reads the staged words as they are.

    A staged word holds one row's two columns, (even, odd). Read straight into ``srcB``,
    ``k`` walks (row, column parity), so ``A[rho][k]`` carries ``H16[o][row]`` on the
    parity ``P`` of its row ``rho`` and zero on the other: ``o = 4 * (rho // 8) + rho % 4``
    and ``P = (rho // 4) % 2``, which hands lane ``l``'s sixteen ``D`` items the transform
    outputs 0..15, in order, of column parity ``l // 32``. Two ``K = 16`` chunks (``c``)
    cover a 16-row half: rows ``8 * c + 4 * (l // 32) + t``, ``t`` the dword. The sign is
    ``parity(o & row)`` = ``l3 & l5 ^ t0 & l0 ^ t1 & l1 ^ c & l4``."""
    l = lane_id
    one = fx.Int32(1)
    shift = ((l >> fx.Int32(2)) & one) << fx.Int32(4)
    b0 = (l >> fx.Int32(3)) & (l >> fx.Int32(5)) & one
    l0 = l & one
    l1 = (l >> one) & one
    l4 = (l >> fx.Int32(4)) & one
    out = []
    for c in range_constexpr(2):
        words = []
        for t in range_constexpr(4):
            sg = b0
            if const_expr(t & 1):
                sg = sg ^ l0
            if const_expr(t & 2):
                sg = sg ^ l1
            if const_expr(c):
                sg = sg ^ l4
            words.append((fx.Int32(0x3F80) | (sg << fx.Int32(15))) << shift)
        out.append(_raw(Vec.from_elements(words, fx.Int32).bitcast(fx.BFloat16)))
    return tuple(out)


def _amax16_bits(vf):
    """``_geh._amax_i32`` with ``nnan`` on the max chain: the compiler then drops the
    canonicalising ``v_max x, x`` heads it puts in front of a ``maxnum`` on MFMA results
    and closes the chain in ``v_max3_f32`` with ``|.|`` modifiers. ``max`` returns one of
    its operands, so the bits are the same for every non-NaN input."""
    from flydsl._mlir.dialects import arith as _sa

    fmf = ir.Attribute.parse("#arith.fastmath<nnan>")
    amax = None
    for v in vf:
        a = _raw(fm.absf(v))
        amax = a if amax is None else _sa.MaxNumFOp(amax, a, fastmath=fmf).result
    return Vec.from_elements([fx.Float32(amax)], fx.Float32).bitcast(fx.Int32)[0]


class _GluQuantStore(MXFP4DualQuantStore):
    """The glu dual-quant store this file's dense fc1 runs. Same values and bytes as the
    helper's ``MXFP4DualQuantStore``; the non-SR paths issue fewer instructions:

    * row-wise: the staged words are bf16 pairs already, so they go straight into
      ``v_cvt_scalef32_pk_fp4_bf16`` (one per word, the same nibble pair the f32
      converter makes from the two widened halves) and the block amax is a packed u16
      max over the masked words -- no per-value widening;
    * col-wise: the RHT's ``srcB`` is the staged words as they are (no byte permutes),
      with the column parity folded into ``srcA`` (:func:`_rht16_mfma_a_par`), so a lane
      ends with both halves of one column's block: in-lane amax, one 16-byte store;
    * both paths start each converter word from undef, not a zeroed VGPR.
    The SR paths are the helper's, unchanged.

    The glu epilogue (``_GluQuantEpi``) tells the store which of the wave's bands it is
    on (``_band`` of ``_nband``). With 4 bands -- 128 rows, 4 consecutive col-wise
    micro-blocks per column -- a column's 4 E8M0 bytes go out as one dword."""

    _band = 0
    _nband = 0
    _rht_ap = None  # the parity-split col RHT's srcA pair, materialised at first use

    def _store_colwise(self, base_col, pad_row0):
        """Lane ``l`` owns column ``2 * (l % 32) + l // 32`` of the band: both 16-row
        halves of its 32-row block come out of the matrix pipe in this lane (see
        :func:`_rht16_mfma_a_par`), so the staged words go to ``srcB`` unpermuted, the
        block amax needs no lane exchange, and the block's 16 bytes are one store."""
        if const_expr(self.col_sr):
            return MXFP4DualQuantStore._store_colwise(self, base_col, pad_row0)
        if self._rht_ap is None:
            self._rht_ap = _rht16_mfma_a_par(self.lane_id)
        a_c = self._rht_ap
        g = self.lane_id // fx.Int32(_geh._RHT_MFMA_ROWS)
        cw = self.lane_id % fx.Int32(_geh._RHT_MFMA_ROWS)
        mblk = pad_row0 // fx.Int32(_geh.MB)
        acc_ty = ir.VectorType.get([16], T.f32)
        zero = _raw(Vec.from_elements([fx.Float32(0.0) for _ in range_constexpr(16)], fx.Float32))
        accs = [zero, zero]
        # chunk-major: the two halves' chains interleave, so neither MFMA waits on its own
        # predecessor back to back
        for c in range_constexpr(2):
            for h in range_constexpr(2):
                rows = [
                    _geh._lds_load1(
                        self.lds,
                        self.wave_off
                        + (g * fx.Int32(4) + fx.Int32(16 * h + 8 * c + t)) * fx.Int32(_geh.BAND_WORDS)
                        + cw,
                    )
                    for t in range_constexpr(4)
                ]
                frag = _raw(Vec.from_elements([fx.Int32(r) for r in rows], fx.Int32).bitcast(fx.BFloat16))
                accs[h] = rocdl.mfma_f32_32x32x16_bf16(acc_ty, [a_c[c], frag, accs[h], 0, 0, 0])
        vf = []
        for h in range_constexpr(2):
            vd = Vec(accs[h])
            vf += [vd[i] for i in range_constexpr(16)]
        native, biased = _geh._scale_from_amax(_amax16_bits(vf), self.scale_rounding_bias, log2_extra=2)
        gcol = base_col + fx.Int32(2) * cw + g
        ok = gcol < fx.Int32(self.n_cols)
        sc_off = gcol * fx.Int32(self.col_sc_w) + mblk
        nf = arith.bitcast(T.f32, native)
        words = Vec.from_elements(
            [fx.Int32(_cvt8_word(vf[8 * w : 8 * w + 8], nf)) for w in range_constexpr(4)],
            fx.Int32,
        )
        buffer_ops.buffer_store(
            words, self.col_out, gcol * fx.Int32(self.col_out_w) + mblk * fx.Int32(4), mask=ok
        )
        if const_expr(self._nband == 4):
            # The wave's 4 bands are 4 consecutive col micro-blocks (mblk0 % 4 == 0), so
            # their 4 E8M0 bytes of a column are one aligned dword: one store, not four.
            byte = biased & 0xFF
            if const_expr(self._band == 0):
                self._csc = byte
            else:
                self._csc = self._csc | (byte << fx.Int32(8 * self._band))
            if const_expr(self._band == 3):
                buffer_ops.buffer_store(fx.Int32(self._csc), self.col_sc, sc_off >> fx.Int32(2), mask=ok)
        else:
            buffer_ops.buffer_store(arith.trunci(T.i8, biased & 0xFF), self.col_sc, sc_off, mask=ok)

    def _store_rowwise(self, base_col, grow0, row_limit):
        if const_expr(self.row_sr):
            return MXFP4DualQuantStore._store_rowwise(self, base_col, grow0, row_limit)
        t = self.lane_id
        r = t // fx.Int32(2)
        mb = t - r * fx.Int32(2)
        w0 = self.wave_off + r * fx.Int32(_geh.BAND_WORDS) + mb * fx.Int32(_geh.MB // 2)
        raw_words = []
        for q in range_constexpr(4):
            v4 = _geh._lds_load_vec4(self.lds, w0 + fx.Int32(q * 4))
            for j in range_constexpr(4):
                raw_words.append(fx.Int32(v4[j]))
        native, biased = _geh._compute_scale_native(
            _bf16_word_absmax_bits(raw_words), self.scale_rounding_bias
        )
        nf = arith.bitcast(T.f32, native)
        v2bf = ir.VectorType.get([2], ir.BF16Type.get())
        words = []
        for wi in range_constexpr(4):
            acc = _llvm.mlir_undef(T.i32)
            for pair in range_constexpr(4):
                src = _llvm.BitcastOp(v2bf, _raw(raw_words[4 * wi + pair])).result
                acc = rocdl.cvt_scalef32_pk_fp4_bf16(T.i32, acc, src, nf, pair)
            words.append(fx.Int32(acc))
        grow = grow0 + r
        gcol = base_col + mb * fx.Int32(_geh.MB)
        gblk = gcol // fx.Int32(_geh.MB)
        sc_off = grow * fx.Int32(self.row_sc_w) + gblk
        ok = (grow < row_limit) & (gcol < fx.Int32(self.n_cols))
        off = grow * fx.Int32(self.row_out_w) + gblk * fx.Int32(4)
        buffer_ops.buffer_store(Vec.from_elements(words, fx.Int32), self.row_out, off, mask=ok)
        buffer_ops.buffer_store(arith.trunci(T.i8, biased & 0xFF), self.row_sc, sc_off, mask=ok)


class _GluQuantEpi(StoreCSwiGLUQuant):
    """``StoreCSwiGLUQuant`` whose ``probs`` can be loaded ahead of the epilogue: the
    caller issues every band's ``probs`` before its pre-epilogue barrier, so their
    latency runs alongside the in-loop ``l1`` stores' drain instead of after it. Same
    per-element math, in the same order."""

    def load_probs(self, base_row):
        quad = (self.lane_id // fx.Int32(16)) * fx.Int32(4)
        prs = []
        for ti in range_constexpr(self.n_tiles_a):
            row_local = fx.Int32(ti * 16) + quad
            prs.append([self._probs(base_row + row_local + fx.Int32(i)) for i in range_constexpr(4)])
        return prs

    def store_pair_quant(self, gate_frag, up_frag, base_row, base_col, pad_row_base, row_limit, prs=None):
        scale = self._scale()
        NTB = self.n_tiles_b
        quad = (self.lane_id // fx.Int32(16)) * fx.Int32(4)
        if prs is None:
            prs = self.load_probs(base_row)
        for band in range_constexpr(self.n_tiles_a // 2):
            rows = []
            for sub in range_constexpr(2):
                ti = band * 2 + sub
                pr = prs[ti]
                gv, uv = [], []
                for tj in range_constexpr(NTB):
                    g = Vec(gate_frag[self.c_idx_fn(ti, tj)])
                    u = Vec(up_frag[self.c_idx_fn(ti, tj)])
                    if self.scaled:
                        g = g * scale
                        u = u * scale
                    gv.append(g)
                    uv.append(u)
                pr_vec = Vec.from_elements(pr, fx.Float32)
                vals = []
                for tj in range_constexpr(NTB):
                    gc, uc, _, _ = _geh._glu_clamp(gv[tj], uv[tj], self.clamp_limit, 4)
                    if const_expr(ti < getattr(self, "pre_silu", 0)):
                        # the peel already left silu(gate) in these accumulators
                        vals.append(gc * uc * pr_vec)
                    else:
                        vals.append(_geh._glu_act(gc, self.activation, 4) * uc * pr_vec)
                for i in range_constexpr(4):
                    rows.append(
                        (
                            fx.Int32(sub * 16) + quad + fx.Int32(i),
                            [vals[tj][i] for tj in range_constexpr(NTB)],
                        )
                    )
            off = fx.Int32(band * _geh.BAND_ROWS)
            self.q._band = band
            self.q._nband = self.n_tiles_a // 2
            self.q.store_band(
                rows,
                grow0=base_row + off,
                pad_row0=pad_row_base + off,
                base_col=base_col,
                row_limit=row_limit,
            )


_GLU_RO_AMAXF = True  # _GluRowOnlyTEpi: block amax as an fp32 max chain + one permlane per ti pair


def _amax_f32_nnan(vf):
    """max |v| over ``vf`` (f32), ``nnan`` so the chain closes in ``v_max3_f32`` with |.|."""
    from flydsl._mlir.dialects import arith as _sa

    fmf = ir.Attribute.parse("#arith.fastmath<nnan>")
    amax = None
    for v in vf:
        a = _raw(fm.absf(v))
        amax = a if amax is None else _sa.MaxNumFOp(amax, a, fastmath=fmf).result
    return amax


class _GluRowOnlyTEpi(_GluQuantEpi):
    """The glu-quant epilogue of the native ``row_only`` build, on the swapped-operand
    accumulator (acc = C^T): lane ``(g, r) = (lane // 16, lane % 16)`` of unit ``(ti, tj)``
    holds row ``16 ti + r``, columns ``16 g + 4 i + tj`` (``i`` the dword) of the wave's
    64-column band, so a lane owns 16 consecutive columns of one row per ``ti``.

    No LDS staging: a ``ti`` pair's bf16 words meet in one ``v_permlane16_swap`` per word,
    which hands every lane one whole 32-column E8M0 block (``ti`` = 2b + g % 2, block
    g // 2) in column order. From there the row quant is ``_GluQuantStore._store_rowwise``'s
    exactly (packed-u16 amax, ``cvt_scalef32_pk_fp4_bf16`` per word, one 16-byte store and
    the scale byte), and the values are the old epilogue's: the same fp32 SwiGLU per
    element, rounded to bf16 once. ``probs`` is one value per lane per ``ti``."""

    def load_probs_t(self, base_row):
        r = self.lane_id % fx.Int32(16)
        return [self._probs(base_row + fx.Int32(ti * 16) + r) for ti in range_constexpr(self.n_tiles_a)]

    def store_rows_t(self, gate_frag, up_frag, base_row, base_col, row_limit, prs):
        scale = self._scale()
        NTB = self.n_tiles_b
        q = self.q
        g = self.lane_id // fx.Int32(16)
        r = self.lane_id % fx.Int32(16)
        odd = g & fx.Int32(1)
        blk = g >> fx.Int32(1)
        pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
        v2bf = ir.VectorType.get([2], ir.BF16Type.get())
        gcol = base_col + blk * fx.Int32(_geh.MB)
        gblk = gcol // fx.Int32(_geh.MB)
        col_ok = gcol < fx.Int32(q.n_cols)
        for b in range_constexpr(self.n_tiles_a // 2):
            wsets = []
            amx = []
            for sub in range_constexpr(2):
                ti = 2 * b + sub
                pr_vec = Vec.from_elements([prs[ti]] * 4, fx.Float32)
                vals = []
                for tj in range_constexpr(NTB):
                    gv = Vec(gate_frag[self.c_idx_fn(ti, tj)])
                    uv = Vec(up_frag[self.c_idx_fn(ti, tj)])
                    if self.scaled:
                        gv = gv * scale
                        uv = uv * scale
                    gc, uc, _, _ = _geh._glu_clamp(gv, uv, self.clamp_limit, 4)
                    if const_expr(ti < getattr(self, "pre_silu", 0)):
                        vals.append(gc * uc * pr_vec)
                    else:
                        vals.append(_geh._glu_act(gc, self.activation, 4) * uc * pr_vec)
                if const_expr(_GLU_RO_AMAXF):
                    # fp32 |.| max of the lane's 16 values: bf16 RNE is monotonic and odd, so
                    # bf16(max |v|) is the max |bf16(v)| the packed-u16 form takes
                    amx.append(
                        _raw(
                            _amax_f32_nnan(
                                [vals[tj][i] for tj in range_constexpr(NTB) for i in range_constexpr(4)]
                            )
                        )
                    )
                # word w = columns (2w, 2w + 1) of the lane's 16 = (i, tj) (w // 2, 2 (w % 2) + {0, 1})
                wsets.append(
                    [
                        _geh._bf16_pair_word(vals[2 * (w % 2)][w // 2], vals[2 * (w % 2) + 1][w // 2])
                        for w in range_constexpr(8)
                    ]
                )
            lo, hi = [], []
            for w in range_constexpr(8):
                sw = rocdl.permlane16_swap(
                    pair_ty, _raw(fx.Int32(wsets[0][w])), _raw(fx.Int32(wsets[1][w])), False, True
                )
                lo.append(fx.Int32(_llvm.extractvalue(T.i32, sw, [0])))
                hi.append(fx.Int32(_llvm.extractvalue(T.i32, sw, [1])))
            raw_words = lo + hi
            if const_expr(_GLU_RO_AMAXF):
                f32t = ir.F32Type.get()
                sw = rocdl.permlane16_swap(
                    pair_ty,
                    _raw(arith.bitcast(T.i32, amx[0])),
                    _raw(arith.bitcast(T.i32, amx[1])),
                    False,
                    True,
                )
                m0 = arith.bitcast(f32t, _llvm.extractvalue(T.i32, sw, [0]))
                m1 = arith.bitcast(f32t, _llvm.extractvalue(T.i32, sw, [1]))
                am = fx.Float32(arith.maxnumf(m0, m1))
                amax_bits = fx.Int32(_geh._bf16_pair_word(am, fx.Float32(0.0))) << fx.Int32(16)
            else:
                amax_bits = _bf16_word_absmax_bits(raw_words)
            native, biased = _geh._compute_scale_native(amax_bits, q.scale_rounding_bias)
            nf = arith.bitcast(T.f32, native)
            words = []
            for wi in range_constexpr(4):
                acc = _llvm.mlir_undef(T.i32)
                for pair in range_constexpr(4):
                    src = _llvm.BitcastOp(v2bf, _raw(raw_words[4 * wi + pair])).result
                    acc = rocdl.cvt_scalef32_pk_fp4_bf16(T.i32, acc, src, nf, pair)
                words.append(fx.Int32(acc))
            grow = base_row + fx.Int32(32 * b) + odd * fx.Int32(16) + r
            ok = (grow < row_limit) & col_ok
            off = grow * fx.Int32(q.row_out_w) + gblk * fx.Int32(4)
            buffer_ops.buffer_store(Vec.from_elements(words, fx.Int32), q.row_out, off, mask=ok)
            sc_off = grow * fx.Int32(q.row_sc_w) + gblk
            buffer_ops.buffer_store(arith.trunci(T.i8, biased & 0xFF), q.row_sc, sc_off, mask=ok)


def _cvt_pk_bf16_xn(vs):
    """f32 pairs -> i32 words of their RNE bf16s (``v_cvt_pk_bf16_f32``, first element in the
    low half), for bf16 MFMA operands. One block, one trailing ``s_nop 2``: it covers the
    VALU write -> MFMA source read wait states, which the compiler cannot see through
    inline asm."""
    n = len(vs) // 2
    r = _llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(" + ", ".join(["i32"] * n) + ")>"),
        [_raw(v) for v in vs],
        "\n".join(f"v_cvt_pk_bf16_f32 ${k}, ${n + 2 * k}, ${n + 2 * k + 1}" for k in range(n)) + "\ns_nop 2",
        ",".join(["=&v"] * n + ["v"] * (2 * n)),
        has_side_effects=False,
    )
    return [fx.Int32(_llvm.extractvalue(T.i32, r, [k])) for k in range(n)]


class _GluRowOnlyMEpi(_GluQuantEpi):
    """The glu-quant epilogue of the native ``row_only`` build on the unswapped accumulator
    (the K-loop, peel and l1 store stay the full build's). Each 16x16 sub-tile of h --
    rounded to bf16 exactly as the LDS staging rounds it -- is transposed on the matrix
    pipe: ``v_mfma_f32_16x16x16_bf16`` with h as ``srcA`` and the identity as ``srcB``
    returns h^T in the accumulator layout, i.e. lane ``(g, r)`` = row ``r``, columns
    ``16 g + 4 i + tj`` (products by 1 and sums of zeros are exact). A 32-column E8M0
    block is then lanes ``g`` and ``g ^ 1``: an in-lane f32 |.| max, one
    ``v_permlane16_swap`` for the pair, the f32 fp4 converter on the (bf16-exact) values
    and one 8-byte store per lane and sub-tile row. No LDS staging.

    Same scales and values as the staged path; the one difference is the sign of zero: the
    MFMA sums a -0 (or a flushed negative bf16 denormal) with +0 products, so such an h
    leaves as fp4 +0 where the staged converter writes -0."""

    def _eye_b(self):
        # srcB lane l, element j = I[4 (l / 16) + j][l % 16]
        l = self.lane_id
        r = l % fx.Int32(16)
        k0 = (l // fx.Int32(16)) * fx.Int32(4)
        one = fx.Int32(0x3F80)
        ws = []
        for w in range_constexpr(2):
            lo = arith.select(_raw(r == k0 + fx.Int32(2 * w)), _raw(one), _raw(fx.Int32(0)))
            hi = arith.select(
                _raw(r == k0 + fx.Int32(2 * w + 1)), _raw(one << fx.Int32(16)), _raw(fx.Int32(0))
            )
            ws.append(fx.Int32(lo) | fx.Int32(hi))
        return _raw(Vec.from_elements(ws, fx.Int32).bitcast(fx.Int16))

    def store_rows_m(self, gate_frag, up_frag, base_row, base_col, row_limit, prs):
        from flydsl._mlir.dialects import arith as _sa

        fmf = ir.Attribute.parse("#arith.fastmath<nnan>")
        scale = self._scale()
        NTB = self.n_tiles_b
        q = self.q
        g = self.lane_id // fx.Int32(16)
        r = self.lane_id % fx.Int32(16)
        eye = self._eye_b()
        acc_ty = ir.VectorType.get([4], T.f32)
        zero4 = _raw(Vec.filled(4, 0.0, fx.Float32))
        f32t = ir.F32Type.get()
        pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
        col_ok = base_col < fx.Int32(q.n_cols)
        gblk = (base_col + (g >> fx.Int32(1)) * fx.Int32(_geh.MB)) // fx.Int32(_geh.MB)
        hoff = base_col // fx.Int32(8) + g * fx.Int32(2)
        for ti in range_constexpr(self.n_tiles_a):
            pr_vec = Vec.from_elements(prs[ti], fx.Float32)
            hvs = []
            for tj in range_constexpr(NTB):
                gv = Vec(gate_frag[self.c_idx_fn(ti, tj)])
                uv = Vec(up_frag[self.c_idx_fn(ti, tj)])
                if self.scaled:
                    gv = gv * scale
                    uv = uv * scale
                gc, uc, _, _ = _geh._glu_clamp(gv, uv, self.clamp_limit, 4)
                if const_expr(ti < getattr(self, "pre_silu", 0)):
                    hv = gc * uc * pr_vec
                else:
                    hv = _geh._glu_act(gc, self.activation, 4) * uc * pr_vec
                hvs += [hv[k] for k in range_constexpr(4)]
            # RNE f32 -> bf16, two per word, the staging's own v_cvt_pk_bf16_f32 (the vector
            # fptrunc lowers to one convert per element plus a v_perm per word)
            hw = _cvt_pk_bf16_xn(hvs)
            outs = []
            for tj in range_constexpr(NTB):
                a_op = _raw(Vec.from_elements(hw[2 * tj : 2 * tj + 2], fx.Int32).bitcast(fx.Int16))
                outs.append(Vec(rocdl.mfma_f32_16x16x16bf16_1k(acc_ty, [a_op, eye, zero4, 0, 0, 0])))
            # column 4 i + tj of the lane's 16
            vf = [outs[c % 4][c // 4] for c in range_constexpr(16)]
            am = _amax_f32_nnan(vf)
            ai = arith.bitcast(T.i32, am)
            sw = rocdl.permlane16_swap(pair_ty, _raw(ai), _raw(ai), False, True)
            m0 = arith.bitcast(f32t, _llvm.extractvalue(T.i32, sw, [0]))
            m1 = arith.bitcast(f32t, _llvm.extractvalue(T.i32, sw, [1]))
            amax_bits = fx.Int32(arith.bitcast(T.i32, _sa.MaxNumFOp(m0, m1, fastmath=fmf).result))
            native, biased = _geh._compute_scale_native(amax_bits, q.scale_rounding_bias)
            nf = arith.bitcast(T.f32, native)
            words = [fx.Int32(_cvt8_word(vf[8 * wi : 8 * wi + 8], nf)) for wi in range_constexpr(2)]
            grow = base_row + fx.Int32(16 * ti) + r
            ok = (grow < row_limit) & col_ok
            buffer_ops.buffer_store(
                Vec.from_elements(words, fx.Int32), q.row_out, grow * fx.Int32(q.row_out_w) + hoff, mask=ok
            )
            buffer_ops.buffer_store(
                arith.trunci(T.i8, biased & 0xFF),
                q.row_sc,
                grow * fx.Int32(q.row_sc_w) + gblk,
                mask=ok & ((g & fx.Int32(1)) == fx.Int32(0)),
            )


class _GluRowOnlyStore(_GluQuantStore):
    """``_GluQuantStore`` without the col pair (the native row-only build's SR fallback)."""

    def store_band(self, rows, grow0, pad_row0, base_col, row_limit=None):
        if row_limit is None:
            row_limit = fx.Int32(0x7FFFFFFF)
        self._stage(rows, grow0, row_limit)
        self._store_rowwise(base_col, grow0, row_limit)


def _dglu_amax16_i32(vf):
    """Max |v| over a block half's 16 f32, as i32 bits. ``maximumf`` (IEEE maximum,
    NaN-propagating) needs no canonicalised operands, unlike the ``maxnum`` chain of
    ``_geh._amax_i32``, which opens each chain with ``v_max |x|, |x|`` because the
    matrix-pipe results it reads are not provably canonical. For finite values both
    select the same operand, so the bits are the same."""
    amax = None
    for i in range_constexpr(len(vf)):
        a = _raw(fm.absf(vf[i]))
        amax = a if amax is None else _geh._res_of(arith.MaximumFOp(amax, a))
    return Vec.from_elements([fx.Float32(amax)], fx.Float32).bitcast(fx.Int32)[0]


def _dglu_pk_fma(a0, a1, b0, b1, c):
    """``(a0, a1) * (b0, b1) + c`` as one ``v_pk_fma_f32``; ``c`` is a 2-wide f32 value."""
    pair_t = ir.VectorType.get([2], ir.F32Type.get())
    return _llvm.inline_asm(
        pair_t,
        [
            _raw(Vec.from_elements([a0, a1], fx.Float32)),
            _raw(Vec.from_elements([b0, b1], fx.Float32)),
            _raw(c),
        ],
        "v_pk_fma_f32 $0, $1, $2, $3",
        "=v,v,v,v",
        has_side_effects=False,
    )


def _dglu_silu_act_grad(x, lanes):
    """``(silu(x), silu'(x))`` for the dglu epilogue in one op fewer per pair:
    ``s * ((1 + x) - s x)`` is formed as ``fma(s, x - s x, s)`` (one ``v_pk_add`` with
    a negated source, then one ``v_pk_fma``) instead of add, subtract, multiply.
    fp32 throughout; the derivative differs from the helper's only by rounding."""
    s = _geh._sigmoid_rcp(x, lanes)
    act = s * x
    pair_t = ir.VectorType.get([2], ir.F32Type.get())
    out = [None] * lanes
    for p in range_constexpr(lanes // 2):
        sv = Vec.from_elements([s[2 * p], s[2 * p + 1]], fx.Float32)
        t = _llvm.inline_asm(
            pair_t,
            [
                _raw(Vec.from_elements([x[2 * p], x[2 * p + 1]], fx.Float32)),
                _raw(Vec.from_elements([act[2 * p], act[2 * p + 1]], fx.Float32)),
            ],
            "v_pk_add_f32 $0, $1, $2 neg_lo:[0,1] neg_hi:[0,1]",
            "=v,v,v",
            has_side_effects=False,
        )
        d = Vec(
            _llvm.inline_asm(
                pair_t,
                [_raw(sv), t, _raw(sv)],
                "v_pk_fma_f32 $0, $1, $2, $3",
                "=v,v,v,v",
                has_side_effects=False,
            )
        )
        out[2 * p], out[2 * p + 1] = d[0], d[1]
    return act, Vec.from_elements(out, fx.Float32)


def _dglu_l1_sel_a(lane_id):
    """``srcA`` pair for :func:`_dglu_l1_mfma`: 0/1 selection matrices (bf16 1.0 is exact).

    ``v_mfma_f32_32x32x16_bf16`` gives lane ``l`` row ``m = 8*(i//4) + 4*(l//32) + i%4``
    of column ``l % 32`` as item ``i``; ``srcB`` column ``n`` is lane ``n``'s eight
    bf16 (k 0-7) then lane ``n + 32``'s (k 8-15). Row ``m`` selecting
    ``k = 4*(m//8) + m%4`` makes item ``i`` equal ``k = i``, so the lower lanes read
    back load 0's two segments and the upper lanes load 1's -- the permlane32 swap
    of the VALU path -- as f32. The first matrix keeps only the lower lanes' rows,
    the second only the upper lanes'; both ride one accumulator."""
    p = lane_id % fx.Int32(32)
    j = (p // fx.Int32(8)) * fx.Int32(4) + (p % fx.Int32(4))
    r = j - (lane_id // fx.Int32(32)) * fx.Int32(8)  # position of the 1 in this lane's eight k
    lo_rows = (p % fx.Int32(8)) < fx.Int32(4)
    one = fx.Int32(0x3F80) << ((r & fx.Int32(1)) * fx.Int32(16))
    zero = _raw(fx.Int32(0))
    lo_words, hi_words = [], []
    for d in range_constexpr(4):
        w = fx.Int32(arith.select(r == fx.Int32(2 * d) | (r == fx.Int32(2 * d + 1)), _raw(one), zero))
        lo_words.append(fx.Int32(arith.select(lo_rows, _raw(w), zero)))
        hi_words.append(fx.Int32(arith.select(lo_rows, zero, _raw(w))))
    return (
        _raw(Vec.from_elements(lo_words, fx.Int32).bitcast(fx.BFloat16)),
        _raw(Vec.from_elements(hi_words, fx.Int32).bitcast(fx.BFloat16)),
    )


def _dglu_l1_mfma(sel, raw_x0, raw_x1):
    """bf16 -> f32 of two l1 loads plus the lane-half swap, on the matrix pipe.

    Each item is one exact product with 1.0 plus zero products, so the values are the
    bf16 ones exactly (finite inputs). Returns lane's (segment 2run, segment 2run+1)
    as two 8-wide f32 vectors: lower lanes from load 0, upper lanes from load 1."""
    acc_ty = ir.VectorType.get([16], T.f32)
    acc = _raw(Vec.from_elements([fx.Float32(0.0) for _ in range_constexpr(16)], fx.Float32))
    acc = rocdl.mfma_f32_32x32x16_bf16(acc_ty, [sel[0], raw_x0, acc, 0, 0, 0])
    acc = rocdl.mfma_f32_32x32x16_bf16(acc_ty, [sel[1], raw_x1, acc, 0, 0, 0])
    v = Vec(acc)
    return (
        Vec.from_elements([v[i] for i in range_constexpr(8)], fx.Float32),
        Vec.from_elements([v[8 + i] for i in range_constexpr(8)], fx.Float32),
    )


class _DgluQuantStore(MXFP4DualQuantStoreDglu):
    """The dglu dual-quant store this file's dense dgrad runs. Same values and bytes as
    the helper's; only the col-out write-back differs when a wave_m group holds back
    all four of its bands (``co_bands == 4``): a feature's four micro-blocks are then
    64 contiguous bytes, a whole write request, and its four E8M0 bytes one aligned
    dword, so they leave as one dwordx4 per (feature, band) run and one dword per
    feature instead of a byte store per (feature, band)."""

    @staticmethod
    def _cvt_8_to_word_nz(vf8, scale_native_f32, seed=None):
        """``_cvt_8_to_word`` without the zeroed seed word: the four pairs write all four
        bytes, so the accumulator needs no initial value (the SR path keeps the helper's)."""
        if seed is not None:
            return _geh._cvt_8_to_word(vf8, scale_native_f32, seed)
        i32 = ir.IntegerType.get_signless(32)
        acc = _llvm.mlir_undef(i32) if hasattr(_llvm, "mlir_undef") else _llvm.UndefOp(i32).result
        for pair in range_constexpr(4):
            acc = rocdl.cvt_scalef32_pk_fp4_f32(
                T.i32, acc, vf8[2 * pair], vf8[2 * pair + 1], scale_native_f32, pair
            )
        return fx.Int32(acc)

    def row_quant_word(self, vals8, grow, gcol, ok, voff_bytes, soff_bytes):
        """``store_rowwise`` less its E8M0 byte store: the fp4 word leaves as before and
        the block's biased scale -- which every lane of the DPP quad holds -- is returned
        for the caller to stage and write back as whole per-row runs. The word's byte
        address is the caller's per-lane ``voff_bytes`` plus the compile-time
        ``soff_bytes`` of its (row, column) step, so no address math runs per store."""
        amax = _geh._quad_max_i32(_geh._amax_i32(vals8))
        native, biased = _geh._compute_scale_native(amax, self.scale_rounding_bias)
        seed = None
        if const_expr(self.row_sr):
            gblk = gcol // fx.Int32(_geh.MB)
            seed = _geh._sr_hash(self.sr_seed ^ (grow * fx.Int32(self.row_sc_w) + gblk))
        word = _geh._cvt_8_to_word(vals8, arith.bitcast(T.f32, native), seed)
        buffer_ops.buffer_store(
            word, self.row_out, voff_bytes, mask=ok, soffset_bytes=soff_bytes, offset_is_bytes=True
        )
        return fx.Int32(biased & 0xFF)

    @staticmethod
    def _pair_max_i32(v):
        """Max an i32 across lanes ``2k`` and ``2k + 1``; both end with the total."""
        raw0 = _raw(fx.Int32(0))
        raw = _raw(v)
        o = _geh.ArithValue(
            _geh._res_of(rocdl.update_dpp(raw.type, raw0, raw, _geh._DPP_QUAD_SWAP1, 0xF, 0xF, True))
        )
        return _geh._imax(v, o)

    def row_quant_word2(self, vals16, grow, gcol, ok, voff_bytes, soff_bytes):
        """:meth:`row_quant_word` for a lane holding half a micro-block (16 columns):
        the block is a lane pair, so its amax takes one DPP step instead of two, and
        the lane's two fp4 words leave as one dwordx2. Same scale, seed and bytes."""
        amax = self._pair_max_i32(_geh._amax_i32(vals16))
        # _compute_scale_native in three ops. With e = (amax + bias) >> 23 it is
        # biased = clamp(e - 2, 0, 255), native = biased << 23. The bias is one of
        # 2^21, 2^22, 3*2^19 (_mxfp4_scale_rounding_bias) and amax <= 0x7FFFFFFF, so
        # x = amax + bias - 2^24 never overflows: x < 0 exactly when e < 2 (biased 0),
        # and otherwise x >> 23 = e - 2 <= 255 with bit 31 clear, so masking x's
        # exponent field is native. The caller recovers biased as native >> 23.
        x = amax + (self.scale_rounding_bias - fx.Int32(1 << 24))
        native = _geh._imax(x, fx.Int32(0)) & fx.Int32(0x7F800000)
        nf = arith.bitcast(T.f32, native)
        if const_expr(self.row_sr):
            gblk = gcol // fx.Int32(_geh.MB)
            seed = _geh._sr_hash(self.sr_seed ^ (grow * fx.Int32(self.row_sc_w) + gblk))
            ws = [_geh._cvt_8_to_word(vals16[8 * w : 8 * w + 8], nf, seed) for w in range_constexpr(2)]
        else:
            # The four pairs fill all four bytes of a word: no zeroed start value needed.
            i32 = ir.IntegerType.get_signless(32)
            ws = []
            for w in range_constexpr(2):
                acc = _llvm.mlir_undef(i32) if hasattr(_llvm, "mlir_undef") else _llvm.UndefOp(i32).result
                for pair in range_constexpr(4):
                    acc = rocdl.cvt_scalef32_pk_fp4_f32(
                        T.i32, acc, vals16[8 * w + 2 * pair], vals16[8 * w + 2 * pair + 1], nf, pair
                    )
                ws.append(fx.Int32(acc))
        words = Vec.from_elements(ws, fx.Int32)
        buffer_ops.buffer_store(
            words, self.row_out, voff_bytes, mask=ok, soffset_bytes=soff_bytes, offset_is_bytes=True
        )
        return native

    def row_quant_group(self, items, voff_bytes):
        """:meth:`row_quant_word2` for several blocks at once, emitted stage by stage
        (amax, pair max, scale, converts, stores) across the blocks, so each stage's
        dependent chains interleave instead of one block's chain stalling on itself
        (one wave per SIMD has nothing else to issue). Same values and bytes.
        ``items`` holds ``(vals16, grow, gcol, ok, soff_bytes)``; returns the natives."""
        if const_expr(self.row_sr):
            return [self.row_quant_word2(v, gr, gc, ok, voff_bytes, so) for v, gr, gc, ok, so in items]
        nb = len(items)
        # amax: two interleaved max chains per block -- values 0-7 and 8-14 -- joined
        # with value 15 in one max3 (8 ops a block instead of 9; max is order-free).
        accs = [[None, None] for _ in range_constexpr(nb)]
        for k in range_constexpr(8):
            for b in range_constexpr(nb):
                for hh in range_constexpr(2):
                    if const_expr(hh == 1 and k == 7):
                        continue
                    a = _raw(fm.absf(items[b][0][8 * hh + k]))
                    acc = accs[b][hh]
                    accs[b][hh] = a if acc is None else _geh._res_of(arith.MaxNumFOp(acc, a))
        amaxs = []
        for b in range_constexpr(nb):
            m = _geh._res_of(arith.MaxNumFOp(accs[b][0], accs[b][1]))
            m = fx.Float32(_geh._res_of(arith.MaxNumFOp(m, _raw(fm.absf(items[b][0][15])))))
            amaxs.append(Vec.from_elements([m], fx.Float32).bitcast(fx.Int32)[0])
        amaxs = [self._pair_max_i32(a) for a in amaxs]
        sb = self.scale_rounding_bias - fx.Int32(1 << 24)
        natives = [_geh._imax(a + sb, fx.Int32(0)) & fx.Int32(0x7F800000) for a in amaxs]
        nfs = [arith.bitcast(T.f32, n) for n in natives]
        i32 = ir.IntegerType.get_signless(32)
        accw = [
            [
                _llvm.mlir_undef(i32) if hasattr(_llvm, "mlir_undef") else _llvm.UndefOp(i32).result
                for _w in range(2)
            ]
            for _b in range(nb)
        ]
        for pair in range_constexpr(4):
            for b in range_constexpr(nb):
                for w in range_constexpr(2):
                    v = items[b][0]
                    accw[b][w] = rocdl.cvt_scalef32_pk_fp4_f32(
                        T.i32, accw[b][w], v[8 * w + 2 * pair], v[8 * w + 2 * pair + 1], nfs[b], pair
                    )
        for b in range_constexpr(nb):
            _v, _gr, _gc, ok, so = items[b]
            buffer_ops.buffer_store(
                Vec.from_elements([fx.Int32(accw[b][0]), fx.Int32(accw[b][1])], fx.Int32),
                self.row_out,
                voff_bytes,
                mask=ok,
                soffset_bytes=so,
                offset_is_bytes=True,
            )
        return natives

    def flush_col_blocks(self, pair, pad_row_base, base_cols):
        if const_expr(self.co_bands != 4):
            return MXFP4DualQuantStoreDglu.flush_col_blocks(self, pair, pad_row_base, base_cols)
        _geh.wait_lgkmcnt(0)
        nb = self.co_bands
        run = 64 // nb  # lanes dealt to one band
        b = self.lane_id // fx.Int32(run)
        c0 = self.lane_id % fx.Int32(run)
        mblk0 = pad_row_base // fx.Int32(_geh.MB) + fx.Int32(pair * nb)
        mblk = mblk0 + b
        band_o = b * fx.Int32(_geh._DGLU_CO_BAND_W)
        for quad in range_constexpr(2):
            for st in range_constexpr(2):
                out_w, _sc0 = self._co_slot(quad * 2 + st, 0)
                for h in range_constexpr(nb):
                    local = self.wave_n * fx.Int32(64) + fx.Int32(h * run) + c0
                    col = base_cols[quad] + local
                    ok = col < fx.Int32(self.glu_i)
                    gcol = col + fx.Int32(st * self.glu_i)
                    buffer_ops.buffer_store(
                        self._lds_read4(out_w + band_o + local * fx.Int32(4)),
                        self.col_out,
                        gcol * fx.Int32(self.col_out_w) + mblk * fx.Int32(4),
                        mask=ok,
                    )
        # Scales: a lane per feature; its four bands' bytes (staged one per word,
        # already masked to 8 bits) pack little-endian into the aligned dword the
        # standalone layout holds at [feature, mblk0 .. mblk0 + 3].
        local = self.wave_n * fx.Int32(64) + self.lane_id
        for quad in range_constexpr(2):
            col = base_cols[quad] + local
            ok = col < fx.Int32(self.glu_i)
            for st in range_constexpr(2):
                word = None
                for bb in range_constexpr(nb):
                    _o, sc_w = self._co_slot(quad * 2 + st, bb)
                    v = fx.Int32(self._lds_read1(sc_w + local))
                    word = v if word is None else (word | (v << fx.Int32(8 * bb)))
                gcol = col + fx.Int32(st * self.glu_i)
                buffer_ops.buffer_store(
                    word,
                    self.col_sc,
                    (gcol * fx.Int32(self.col_sc_w) + mblk0),
                    mask=ok,
                    offset_is_bytes=True,
                )

    # Words between the two wave_m groups' col-out staging regions (set by the builder).
    co_group_stride = None

    # Transpose layout (own-region staging only; an aliased transpose keeps the
    # helper's): stream-major, a row pair's 128 group columns padded to 132 words. The
    # pad puts stage_col's two row pairs of a 16-lane phase on disjoint banks (the
    # helper's 256-word pitch is a bank multiple), and a column's row pairs sit in one
    # stream's run, so the RHT operand reads pair up as ds_read2.
    _COL_RP = _geh.DGLU_CO_COLS + 4
    _COL_ST = (DGLU_BAND_ROWS // 2) * _COL_RP

    @staticmethod
    def col_words_per_group():
        return 2 * _DgluQuantStore._COL_ST

    def _col_word(self, rp, bcol):
        # The helper's (row pair, band column) addressing, on this layout.
        if self.col_aliases_dact:
            return MXFP4DualQuantStoreDglu._col_word(self, rp, bcol)
        cc = fx.Int32(_geh.DGLU_CO_COLS)
        return (
            self.col_words + (bcol // cc) * fx.Int32(self._COL_ST) + rp * fx.Int32(self._COL_RP) + bcol % cc
        )

    def _col_word2(self, rp, st, local):
        return self.col_words + fx.Int32(st * self._COL_ST) + rp * fx.Int32(self._COL_RP) + local

    def stage_col(self, rp_local, bcol0, streams):
        if self.col_aliases_dact:
            return MXFP4DualQuantStoreDglu.stage_col(self, rp_local, bcol0, streams)
        base = self.col_words + rp_local * fx.Int32(self._COL_RP) + bcol0
        for st in range_constexpr(len(streams)):
            for w in range_constexpr(2):
                self._lds_write4(
                    base + fx.Int32(st * self._COL_ST + w * 4),
                    Vec.from_elements(streams[st][4 * w : 4 * w + 4], fx.Int32),
                )

    def _col_frag2(self, rp0, st, local):
        if self.col_aliases_dact:
            return self._col_frag(rp0, fx.Int32(st * _geh.DGLU_CO_COLS) + local)
        return _raw(
            Vec.from_elements(
                [self._lds_read1(self._col_word2(rp0 + fx.Int32(j), st, local)) for j in range_constexpr(4)],
                fx.Int32,
            ).bitcast(fx.BFloat16)
        )

    def store_col_quad(self, quad, slot, a_lo, a_hi, pad_row0, base_col):
        """:meth:`store_col_stream` for both streams of a quadrant at once (staged
        path only). Every RHT operand of the quadrant is read before the first
        transform, so the four read -> MFMA -> quant chains overlap instead of each
        waiting out its own LDS and MFMA latency. Same values, same bytes."""
        MB_ = _geh.MB
        R = _geh._RHT_MFMA_ROWS
        HR = _geh.DGLU_HALF_ROWS
        half = self.lane_id // fx.Int32(R)
        lane32 = self.lane_id % fx.Int32(R)
        rp0 = half * fx.Int32(HR // 4)
        mblk = pad_row0 // fx.Int32(MB_)
        jobs = []
        for st in range_constexpr(2):
            for g in range_constexpr(2):
                local = self.wave_n * fx.Int32(64) + fx.Int32(g * R) + lane32
                jobs.append(
                    (
                        st,
                        local,
                        self._col_frag2(rp0, st, local),
                        self._col_frag2(rp0 + fx.Int32(HR // 2), st, local),
                    )
                )
        # Every block's MFMA pair goes out before any amax waits on a result.
        vds = [_geh._rht16_mfma(a_lo, a_hi, b_lo, b_hi) for _st, _local, b_lo, b_hi in jobs]
        pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
        for st in range_constexpr(2):
            blocks = []
            vfs = [[vds[2 * st + ji][i] for i in range_constexpr(16)] for ji in range_constexpr(2)]
            # Both blocks' lane-pair amax in one swap: lanes 0-31 end with block 0's,
            # lanes 32-63 with block 1's -- which is also the byte each half stages --
            # so the scale math runs once for the two, and a second swap hands each
            # block its native scale on all 64 lanes.
            am = [_raw(_dglu_amax16_i32(vf)) for vf in vfs]
            sw = rocdl.permlane32_swap(pair_ty, am[0], am[1], False, True)
            amax2 = _geh._imax(
                fx.Int32(_llvm.extractvalue(T.i32, sw, [0])),
                fx.Int32(_llvm.extractvalue(T.i32, sw, [1])),
            )
            native2, biased2 = _geh._scale_from_amax(amax2, self.scale_rounding_bias, log2_extra=2)
            nraw = _raw(fx.Int32(native2))
            sw2 = rocdl.permlane32_swap(pair_ty, nraw, nraw, False, True)
            natives = [_llvm.extractvalue(T.i32, sw2, [k]) for k in range_constexpr(2)]
            for ji in range_constexpr(2):
                _st, local, _b_lo, _b_hi = jobs[2 * st + ji]
                vf = vfs[ji]
                native = natives[ji]
                biased = biased2
                gcol = base_col + local + fx.Int32(st * self.glu_i)
                sc_off = gcol * fx.Int32(self.col_sc_w) + mblk
                seed = _geh._sr_hash((self.sr_seed ^ _geh._SR_COL_SALT) ^ sc_off) if self.col_sr else None
                nf = arith.bitcast(T.f32, native)
                words = Vec.from_elements(
                    [self._cvt_8_to_word_nz(vf[8 * w : 8 * w + 8], nf, seed) for w in range_constexpr(2)],
                    fx.Int32,
                )
                blocks.append((local, biased, words))
            out_w, sc_w = self._co_slot(quad * 2 + st, slot)
            for local, _biased, words in blocks:
                self._lds_write2(out_w + local * fx.Int32(4) + half * fx.Int32(2), words)
            # biased is clamped to 0..255 by the scale rule: the byte needs no mask.
            self._lds_write1(sc_w + self.wave_n * fx.Int32(64) + self.lane_id, fx.Int32(biased2))

    def flush_col_tile(self, wave_m, tile_row_base, base_cols, col_safe=False):
        """Write back the whole tile's col-out, both wave_m groups' bands at once.

        Called past the epilogue's cross-wave barrier, when both groups' four staged
        bands are in LDS. A feature's eight micro-blocks (group 0's four, then group
        1's) are 128 contiguous bytes of COL_OUT, so a store now fills whole lines
        instead of each group writing its own 64 B half, and the feature's eight E8M0
        bytes leave as one aligned dwordx2. The wave takes its own wave_n columns of
        quadrant ``wave_m``. Values and bytes are those of :meth:`flush_col_blocks`.
        """
        nb = self.co_bands
        gs = fx.Int32(self.co_group_stride)
        co0 = self.co_words - wave_m * gs
        sc0 = self.co_sc_words - wave_m * gs
        quad_base = fx.Int32(arith.select(wave_m == fx.Int32(0), _raw(base_cols[0]), _raw(base_cols[1])))
        mblk_t = tile_row_base // fx.Int32(_geh.MB)
        # Lane deal: eight consecutive lanes carry one feature's eight bands, so each
        # run of eight lanes stores one whole 128 B line (non-temporal: a whole line
        # needs no merge, and the tile's col-out is never read back by this kernel).
        b = self.lane_id % fx.Int32(8)
        p = b % fx.Int32(nb)
        h = b // fx.Int32(nb)
        c0 = self.lane_id // fx.Int32(8)
        mblk = mblk_t + b
        rd0 = co0 + h * gs + p * fx.Int32(_geh._DGLU_CO_BAND_W)
        # Per-lane byte offset of the (st 0, j 0) line; every other line adds a uniform
        # (scalar) step of whole feature rows, so no per-store vector address math runs.
        row_b = fx.Int32(self.col_out_w) * fx.Int32(4)
        col0 = quad_base + self.wave_n * fx.Int32(64) + c0
        vbase = col0 * row_b + mblk * fx.Int32(16)
        # Every LDS read of the flush is issued before the first store needs one: the
        # epilogue's registers are free by now, and a read -> store pair at a time leaves
        # each of the 16 stores waiting out its own LDS latency.
        lines = []
        for st in range_constexpr(2):
            qs4 = (wave_m * fx.Int32(2) + fx.Int32(st)) * fx.Int32(nb)
            rd = rd0 + qs4 * fx.Int32(_geh._DGLU_CO_BAND_W)
            for j in range_constexpr(8):
                local = self.wave_n * fx.Int32(64) + fx.Int32(j * 8) + c0
                lines.append(self._lds_read4(rd + local * fx.Int32(4)))
        local = self.wave_n * fx.Int32(64) + self.lane_id
        scv = []
        for st in range_constexpr(2):
            qs4 = (wave_m * fx.Int32(2) + fx.Int32(st)) * fx.Int32(nb)
            for g in range_constexpr(2):
                for bb in range_constexpr(nb):
                    scv.append(
                        fx.Int32(
                            self._lds_read1(
                                sc0
                                + fx.Int32(g) * gs
                                + (qs4 + fx.Int32(bb)) * fx.Int32(_geh.DGLU_CO_COLS)
                                + local
                            )
                        )
                    )
        for st in range_constexpr(2):
            for j in range_constexpr(8):
                ok = None if col_safe else (col0 + fx.Int32(j * 8)) < fx.Int32(self.glu_i)
                buffer_ops.buffer_store(
                    lines[st * 8 + j],
                    self.col_out,
                    vbase,
                    mask=ok,
                    soffset_bytes=fx.Int32(st * self.glu_i + j * 8) * row_b,
                    offset_is_bytes=True,
                    cache_modifier=2,
                )
        col = quad_base + local
        ok = col < fx.Int32(self.glu_i)
        for st in range_constexpr(2):
            words = []
            for g in range_constexpr(2):
                word = None
                for bb in range_constexpr(nb):
                    v = scv[(st * 2 + g) * nb + bb]
                    word = v if word is None else (word | (v << fx.Int32(8 * bb)))
                words.append(word)
            gcol = col + fx.Int32(st * self.glu_i)
            buffer_ops.buffer_store(
                Vec.from_elements(words, fx.Int32),
                self.col_sc,
                (gcol * fx.Int32(self.col_sc_w) + mblk_t),
                mask=ok,
                offset_is_bytes=True,
            )


class _DgluQuadQuantEpi(StoreCdSwiGLUQuadQuant):
    """The dglu-quant epilogue this file's dense dgrad runs: the helper's
    ``StoreCdSwiGLUQuadQuant`` with a wave-local read-back.

    The helper splits a band's rows between the two waves of a wave_m group and gives
    each lane eight columns out of the group's 128, so every band crosses waves twice
    (dact staged -> read back, transpose staged -> read back) and needs two
    ``s_barrier`` per band and quadrant. Here a lane takes eight columns of its *own*
    wave's 64 and a wave reads back all 32 rows of the band: the dact it reads and the
    transpose it writes are then exactly the words it staged itself, so neither crossing
    needs more than an ``lgkmcnt`` wait. Every value, block and byte is unchanged -- a
    row micro-block is still a DPP quad (lanes 4k..4k+3 hold 32 contiguous columns), and
    the transpose has the helper's layout, its RHT read-back already being per wave.

    ``grad_probs`` is the one cross-wave sum. A row's 16 column runs lived on one DPP row
    whose ROW_SHR 1/2/4/8 scan ends in ``S(8..15) + S(0..7)``; here each wave's ROW_SHR
    1/2/4 scan over its 8 runs gives exactly that ``S`` (the shifted-in neighbour row
    never reaches lane 7 of an 8-lane run), and the two are added once per tile, through
    LDS, behind the epilogue's only barrier.
    """

    gp_words = None  # LDS word offset of the grad_probs partials, set by the builder
    # Set by the builder when M is static and a whole number of tiles: every row of every
    # tile is real, so the per-row ``< row_limit`` keep/mask work is compile-time true.
    rows_full = False

    @staticmethod
    def gp_words_needed():
        return 2 * 2 * (DGLU_BAND_ROWS * 4)  # wave_m x wave_n x the group's 128 rows

    @staticmethod
    def rs_words_needed():
        # Row-wise E8M0 staging: per wave_m group, 64 row pairs x 8 blocks, one word
        # holding the (row, stream) pair's four bytes.
        return 2 * (DGLU_BAND_ROWS * 2) * 8

    def lds_bytes(self):
        # + the partials and the 128-word scratch the non-summing lanes write to,
        # + the row-wise scale staging behind them.
        return super().lds_bytes() + (self.gp_words_needed() + 128 + self.rs_words_needed()) * 4

    def _wide_ok(self):
        n_bands = self.n_tiles_a // 2
        return (
            bool(self.col_safe)
            and self.NRUN == 2
            and self.VEC == 8
            and n_bands == 4
            and self.q.co_bands == 4
            and self.q.co_group_stride is not None
        )

    def store_pair_quant(self, c_lo, c_hi, base_row, base_col_l, base_col_r, pad_row_base, row_limit):
        if const_expr(self._wide_ok()):
            return self._store_pair_quant_wide(
                c_lo, c_hi, base_row, base_col_l, base_col_r, pad_row_base, row_limit
            )
        DGLU_HALF_ROWS = _geh.DGLU_HALF_ROWS
        _wait = _geh.S2RLoaderTr._wait_lgkmcnt
        lds_base = fx.Int32(fx.ptrtoint(self.c_lds.ptr))
        zero = fx.Float32(0.0)
        wave_n = self.wave_id % 2
        wave_m = self.wave_id // 2
        group_base = wave_m * (DGLU_BAND_ROWS * self.row_stride)
        c8 = self.lane_id % 8  # the lane's 8-column run within its wave's 64
        rgrp = self.lane_id // 8  # the lane's row pair within a 16-row sub-tile
        col_in = wave_n * self.Cc + c8 * self.VEC  # group column of the run
        lds_col = wave_n * self.Cc + self.lane_id % 16
        rows_in = [rgrp * 2 + c for c in range_constexpr(self.NRUN)]
        n_bands = self.n_tiles_a // 2
        gp_base = fx.Int32(self.gp_words)
        # Both groups stage all their bands: the tile's col-out leaves once, past the barrier.
        tile_flush = self.q.co_bands == 4 and n_bands == 4 and self.q.co_group_stride is not None
        # Row-wise E8M0 staged in LDS and written after the tile's one barrier as an
        # 8-byte run per (row, stream) instead of a byte store per block. Needs every
        # block column in range (the run spans the tile's 256 columns).
        rs_fast = bool(self.col_safe) and self.NRUN == 2 and n_bands == 4
        if const_expr(rs_fast):
            rs_base = (
                gp_base + fx.Int32(self.gp_words_needed() + 128) + wave_m * fx.Int32(DGLU_BAND_ROWS * 2 * 8)
            )
            qq = self.lane_id % 4
            # Quad lane qq writes sub-tile (quad, sub) = (qq >> 1, qq & 1) of the band.
            rs_lane = rs_base + ((qq % 2) * 8 + rgrp) * 8 + (qq // 2) * 4 + wave_n * 2 + c8 // 4
            # Row-out byte address of the lane's word at band 0, sub 0, row 0 of its pair,
            # quadrant L, stream dg; every other store adds a compile-time soffset.
            ro_lane = (
                (base_row + rgrp * 2) * fx.Int32(self.q.row_out_w)
                + (base_col_l - wave_n * self.Cc) // fx.Int32(8)
                + wave_n * fx.Int32(8)
                + c8
            ) * fx.Int32(4)

        seq = [
            (band, quad, sub)
            for band in range_constexpr(n_bands)
            for quad in range_constexpr(2)
            for sub in range_constexpr(2)
        ]

        def issue(idx):
            if idx >= len(seq):
                return None
            band, quad, sub = seq[idx]
            gcol = (base_col_l if quad == 0 else base_col_r) - wave_n * self.Cc + col_in
            valid = None if self.col_safe else (gcol + fx.Int32(self.VEC)) <= self.glu_i
            row0 = base_row + (band * 2 + sub) * 16
            l1_rs = _geh.make_row_band_resource(self.l1_base, row0, self.c_rows, self.c_cols, 2)
            pr_rs = _geh.make_row_band_resource(self.probs_base, row0, self.c_rows, 1, 4)
            return dict(
                gcol=gcol,
                valid=valid,
                row0=row0,
                prs=[fx.Float32(buffer_ops.buffer_load(pr_rs, r, vec_width=1, dtype=T.f32)) for r in rows_in],
                l1=[
                    (
                        self._l1v(l1_rs, r * self.c_cols + gcol, valid),
                        self._l1v(l1_rs, r * self.c_cols + gcol + self.glu_i, valid),
                    )
                    for r in rows_in
                ],
            )

        idx = 0
        pending = issue(0)
        for band in range_constexpr(n_bands):
            gp_acc = None
            band_sc = []  # one packed scale word per (quad, sub)
            for quad in range_constexpr(2):
                frag = c_lo if quad == 0 else c_hi
                gcol = (base_col_l if quad == 0 else base_col_r) - wave_n * self.Cc + col_in
                valid = None if self.col_safe else (gcol + fx.Int32(self.VEC)) <= self.glu_i

                # Stage the wave's own 64 columns of the band's 32 rows.
                for sub in range_constexpr(2):
                    for tj in range_constexpr(self.n_tiles_b):
                        vec = Vec(frag[self.c_idx_fn(band * 2 + sub, tj)])
                        for i in range_constexpr(4):
                            e = (
                                group_base
                                + (sub * DGLU_HALF_ROWS + (self.lane_id // 16) * 4 + i) * self.row_stride
                                + lds_col
                                + tj * 16
                            )
                            fx.inttoptr(self._store_ptr_t, lds_base + e * 4).store(vec[i])
                _wait(0)  # wave-local: the read-back below is of words this wave wrote

                gp_run = []
                for sub in range_constexpr(2):
                    s = pending
                    idx += 1
                    pending = issue(idx)
                    rows, keeps = [], []
                    for c in range_constexpr(self.NRUN):
                        dact = Vec(
                            fx.make_view(
                                fx.inttoptr(
                                    self._read_ptr_t,
                                    lds_base
                                    + (
                                        group_base
                                        + (sub * DGLU_HALF_ROWS + rows_in[c]) * self.row_stride
                                        + col_in
                                    )
                                    * 4,
                                ),
                                fx.make_layout(self.VEC, 1),
                            ).load()
                        )
                        g_raw, u_raw = s["l1"][c]
                        g = Vec(g_raw).to(fx.Float32)
                        u = Vec(u_raw).to(fx.Float32)
                        keep = (s["row0"] + rows_in[c]) < row_limit
                        pr = fx.Float32(arith.select(keep, s["prs"][c], zero))
                        gc, uc, kept_g, kept_u = _geh._glu_clamp(g, u, self.clamp_limit, self.VEC)
                        act, dact_dg = _geh._glu_act_grad(gc, self.activation, self.VEC)
                        grad_probs = _geh._vec_sum_f32(dact * act * uc, self.VEC)
                        d = dact * pr
                        du_v = _geh._glu_kept(d * act, kept_u, self.VEC)
                        dg_v = _geh._glu_kept(d * uc * dact_dg, kept_g, self.VEC)
                        du = [du_v[k] for k in range_constexpr(self.VEC)]
                        dg = [dg_v[k] for k in range_constexpr(self.VEC)]
                        if valid is not None:
                            grad_probs = fx.Float32(arith.select(valid, grad_probs, zero))
                        gp_run.append(grad_probs)
                        rows.append((dg, du))
                        keeps.append(keep)

                    streams = [self.q.pack_pair(rows[0][st], rows[1][st]) for st in range_constexpr(2)]
                    if const_expr(rs_fast):
                        bq = []
                        for c in range_constexpr(self.NRUN):
                            grow = s["row0"] + rows_in[c]
                            ok = keeps[c] if valid is None else (keeps[c] & valid)
                            for st in range_constexpr(2):
                                soff = (
                                    ((band * 2 + sub) * 16 + c) * self.q.row_out_w
                                    + quad * (_geh.DGLU_COL_BAND // 2 // 8)
                                    + st * (self.glu_i // 8)
                                ) * 4
                                bq.append(
                                    self.q.row_quant_word(
                                        rows[c][st], grow, gcol + fx.Int32(st * self.glu_i), ok, ro_lane, soff
                                    )
                                )
                        # byte c*2+st: (row c, stream st) of this lane's block
                        band_sc.append(
                            bq[0] | (bq[1] << fx.Int32(8)) | (bq[2] << fx.Int32(16)) | (bq[3] << fx.Int32(24))
                        )
                    else:
                        for c in range_constexpr(self.NRUN):
                            grow = s["row0"] + rows_in[c]
                            ok = keeps[c] if valid is None else (keeps[c] & valid)
                            for st in range_constexpr(2):
                                self.q.store_rowwise(rows[c][st], grow, gcol + fx.Int32(st * self.glu_i), ok)
                    self.q.stage_col(fx.Int32(sub * (DGLU_HALF_ROWS // 2)) + rgrp, col_in, streams)
                    rocdl.sched_barrier(0)

                _wait(0)  # wave-local: the RHT reads only this wave's own columns
                a_lo, a_hi = self.q.rht_mfma_a()
                if const_expr(self.q.co_bands > 1):
                    self.q.store_col_quad(
                        quad,
                        band % self.q.co_bands,
                        a_lo,
                        a_hi,
                        pad_row_base + fx.Int32(band * _geh.MB),
                        gcol - col_in,
                    )
                else:
                    for st in range_constexpr(2):
                        self.q.store_col_stream(
                            quad * 2 + st,
                            st,
                            band % self.q.co_bands,
                            a_lo,
                            a_hi,
                            pad_row_base + fx.Int32(band * _geh.MB),
                            gcol - col_in,
                        )
                gp_acc = gp_run if gp_acc is None else [a + b for a, b in zip(gp_acc, gp_run)]
                rocdl.sched_barrier(0)

            if band % self.q.co_bands == self.q.co_bands - 1 and not tile_flush:
                self.q.flush_col_blocks(
                    band // self.q.co_bands,
                    pad_row_base,
                    [base_col_l - wave_n * self.Cc, base_col_r - wave_n * self.Cc],
                )

            if const_expr(rs_fast):
                # The quad's four lanes hold the same four words; lane qq stages word qq.
                sel = band_sc[0]
                for s_i in range_constexpr(1, 4):
                    sel = fx.Int32(arith.select(qq == fx.Int32(s_i), _raw(band_sc[s_i]), _raw(sel)))
                self.q._lds_write1(rs_lane + fx.Int32(band * 16 * 8), sel)

            # This wave's half of each row: the 8-run scan's last lane holds it.
            for sub in range_constexpr(2):
                part = []
                for c in range_constexpr(self.NRUN):
                    v = gp_acc[sub * self.NRUN + c]
                    for _sh in (1, 2, 4):
                        v = _prims._dpp_add_f32(v, _prims._DPP_ROW_SHR + _sh)
                    part.append(v)
                w = (
                    gp_base
                    + (wave_m * 2 + wave_n) * fx.Int32(DGLU_BAND_ROWS * 4)
                    + fx.Int32(band * DGLU_BAND_ROWS + sub * DGLU_HALF_ROWS)
                    + rows_in[0]
                )
                # Only the run's last lane holds the sum; the others write a scratch
                # word no one reads, so the store needs no mask.
                dummy = gp_base + fx.Int32(self.gp_words_needed()) + self.lane_id * fx.Int32(2)
                w = fx.Int32(arith.select(c8 == fx.Int32(7), _raw(w), _raw(dummy)))
                self.q._lds_write2(
                    w,
                    Vec.from_elements([fx.Int32(arith.bitcast(T.i32, _raw(p))) for p in part], fx.Int32),
                )

        # The one cross-wave step: both halves of every row are in LDS.
        _wait(0)
        rocdl.s_barrier()
        row = wave_n * fx.Int32(64) + self.lane_id  # this wave sums half the group's rows
        pw = gp_base + wave_m * fx.Int32(2 * DGLU_BAND_ROWS * 4) + row
        p0 = fx.Float32(arith.bitcast(T.f32, _raw(fx.Int32(self.q._lds_read1(pw)))))
        p1 = fx.Float32(
            arith.bitcast(T.f32, _raw(fx.Int32(self.q._lds_read1(pw + fx.Int32(DGLU_BAND_ROWS * 4)))))
        )
        rs = _geh.make_row_band_resource(
            self.grad_probs_base + _geh._as_index(self.grad_probs_row * self.grad_probs_stride * 4),
            base_row,
            self.c_rows,
            1,
            4,
        )
        buffer_ops.buffer_store(p1 + p0, rs, row * fx.Int32(4), offset_is_bytes=True)
        if const_expr(rs_fast):
            # Row-wise E8M0 write-back: a lane per (row pair, row); its row's eight block
            # bytes per stream are byte (c*2 + st) of the row pair's eight staged words.
            rp = wave_n * fx.Int32(32) + self.lane_id % fx.Int32(32)
            cr = self.lane_id // fx.Int32(32)
            w = rs_base + rp * fx.Int32(8)
            lo = self.q._lds_read4(w)
            hi = self.q._lds_read4(w + fx.Int32(4))
            grow = base_row + rp * fx.Int32(2) + cr
            ok = grow < row_limit
            tile_blk = (base_col_l - wave_n * self.Cc) // fx.Int32(_geh.MB)
            row_off = grow * fx.Int32(self.q.row_sc_w) + tile_blk
            for st in range_constexpr(2):
                sh = cr * fx.Int32(16) + fx.Int32(st * 8)
                words = []
                for src in (lo, hi):
                    d = None
                    for j in range_constexpr(4):
                        b = (fx.Int32(src[j]) >> sh) & fx.Int32(0xFF)
                        d = b if d is None else (d | (b << fx.Int32(8 * j)))
                    words.append(d)
                buffer_ops.buffer_store(
                    Vec.from_elements(words, fx.Int32),
                    self.q.row_sc,
                    row_off + fx.Int32(st * (self.glu_i // _geh.MB)),
                    mask=ok,
                    offset_is_bytes=True,
                )
        if const_expr(tile_flush):
            self.q.flush_col_tile(
                wave_m,
                pad_row_base - wave_m * fx.Int32(n_bands * DGLU_BAND_ROWS),
                [base_col_l - wave_n * self.Cc, base_col_r - wave_n * self.Cc],
                col_safe=bool(self.col_safe),
            )

    def _store_pair_quant_wide(self, c_lo, c_hi, base_row, base_col_l, base_col_r, pad_row_base, row_limit):
        """:meth:`store_pair_quant` with a lane owning 16 columns x 2 rows of a band.

        A lane takes one row pair of the band's 32 rows and a 16-column run of its
        wave's 64 (both sub-tiles at once), instead of 8 columns per sub-tile. A row
        micro-block is then a lane pair: one DPP step for its amax, one scale per lane
        per block instead of one per quarter, and the lane's two fp4 words of a row
        leave as one dwordx2. The dSwiGLU math, the col staging words and every byte
        are unchanged; ``grad_probs`` keeps the exact summation tree (the lane adds
        its two 8-column partials, the run's scan then takes two DPP steps, not three).
        """
        _wait = _geh.S2RLoaderTr._wait_lgkmcnt
        lds_base = fx.Int32(fx.ptrtoint(self.c_lds.ptr))
        zero = fx.Float32(0.0)
        VEC = self.VEC
        HR = _geh.DGLU_HALF_ROWS
        wave_n = self.wave_id % 2
        wave_m = self.wave_id // 2
        group_base = wave_m * (DGLU_BAND_ROWS * self.row_stride)
        run = self.lane_id % 4  # the lane's 16-column run within its wave's 64
        rp = self.lane_id // 4  # the lane's row pair within the 32-row band
        col_in = wave_n * self.Cc + run * (2 * VEC)  # group column of the run
        lds_col = wave_n * self.Cc + self.lane_id % 16
        rows_in = [rp * 2 + c for c in range_constexpr(2)]
        n_bands = self.n_tiles_a // 2
        gp_base = fx.Int32(self.gp_words)
        rs_base = gp_base + fx.Int32(self.gp_words_needed() + 128) + wave_m * fx.Int32(DGLU_BAND_ROWS * 2 * 8)
        # Lane (run & 1) of a block's pair stages quadrant (run & 1)'s scale word.
        rs_lane = rs_base + rp * 8 + (run % 2) * 4 + wave_n * 2 + run // 2
        ro_lane = (
            (base_row + rp * 2) * fx.Int32(self.q.row_out_w)
            + (base_col_l - wave_n * self.Cc) // fx.Int32(8)
            + wave_n * fx.Int32(8)
            + run * fx.Int32(2)
        ) * fx.Int32(4)

        seq = [(band, quad) for band in range_constexpr(n_bands) for quad in range_constexpr(2)]
        prs_cache = {}

        def issue(idx):
            if idx >= len(seq):
                return None
            band, quad = seq[idx]
            gcol = (base_col_l if quad == 0 else base_col_r) - wave_n * self.Cc + col_in
            row0 = base_row + band * DGLU_BAND_ROWS
            l1_rs = _geh.make_row_band_resource(self.l1_base, row0, self.c_rows, self.c_cols, 2)
            pr_rs = _geh.make_row_band_resource(self.probs_base, row0, self.c_rows, 1, 4)
            # l1 leaves HBM in whole 128 B rows per load: load x of row c covers the
            # row pairs of lane half x, the lower 32 lanes taking a run's even 8-column
            # segment and the upper 32 its odd one. One permlane32 swap per dword pair
            # (at use, see ``_l1_pair``) then hands every lane its own two segments.
            # (A direct 16-column load per lane would touch 16 half lines per load.)
            seg_off = gcol - col_in + wave_n * self.Cc + (run * 2 + self.lane_id // 32) * VEC
            rp_half = (self.lane_id % 32) // 4
            # A band's two quadrants share its rows: their probs are one load.
            if band not in prs_cache:
                prs_cache[band] = Vec(buffer_ops.buffer_load(pr_rs, rows_in[0], vec_width=2, dtype=T.f32))
            return dict(
                row0=row0,
                # The lane's two rows are adjacent: one dwordx2 for both probs.
                prs=prs_cache[band],
                l1=[
                    [
                        (
                            self._l1v(
                                l1_rs, (fx.Int32(x * 16 + c) + rp_half * 2) * self.c_cols + seg_off, None
                            ),
                            self._l1v(
                                l1_rs,
                                (fx.Int32(x * 16 + c) + rp_half * 2) * self.c_cols + seg_off + self.glu_i,
                                None,
                            ),
                        )
                        for x in range_constexpr(2)
                    ]
                    for c in range_constexpr(2)
                ],
            )

        pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")

        def _l1_pair(raw_x0, raw_x1):
            # [x0 lo | x0 hi], [x1 lo | x1 hi] -> [x0 lo | x1 lo] (segment 2run), [x0 hi | x1 hi]
            a = Vec(raw_x0).bitcast(fx.Int32)
            b = Vec(raw_x1).bitcast(fx.Int32)
            h0, h1 = [], []
            for k in range_constexpr(VEC // 2):
                sw = rocdl.permlane32_swap(pair_ty, _raw(fx.Int32(a[k])), _raw(fx.Int32(b[k])), False, True)
                h0.append(fx.Int32(_llvm.extractvalue(T.i32, sw, [0])))
                h1.append(fx.Int32(_llvm.extractvalue(T.i32, sw, [1])))
            return (
                Vec.from_elements(h0, fx.Int32).bitcast(fx.BFloat16),
                Vec.from_elements(h1, fx.Int32).bitcast(fx.BFloat16),
            )

        # A lane's four accumulator rows of a column sit ``row_stride`` words apart, so a
        # row pair fits one ds_write2_b32 (8-bit dword offsets) straight from the AGPRs:
        # half the LDS write instructions of a b32 store per row.
        rs_w = self.row_stride
        w2 = const_expr(self.n_tiles_b * 16 - 16 + rs_w <= 255)
        st_lane = lds_base + (group_base + (self.lane_id // 16) * (4 * rs_w) + lds_col) * 4
        st_rows = [st_lane + fx.Int32((sub * HR + 2 * p) * rs_w * 4) for sub in range(2) for p in range(2)]

        def stage(band, quad):
            # Stage the wave's own 64 columns of the band's 32 rows.
            frag = c_lo if quad == 0 else c_hi
            for sub in range_constexpr(2):
                for tj in range_constexpr(self.n_tiles_b):
                    vec = Vec(frag[self.c_idx_fn(band * 2 + sub, tj)])
                    if const_expr(w2):
                        for p in range_constexpr(2):
                            _llvm.inline_asm(
                                None,
                                [_raw(st_rows[sub * 2 + p]), _raw(vec[2 * p]), _raw(vec[2 * p + 1])],
                                f"ds_write2_b32 $0, $1, $2 offset0:{tj * 16} offset1:{tj * 16 + rs_w}",
                                "v,a,a",
                                has_side_effects=True,
                            )
                    else:
                        for i in range_constexpr(4):
                            e = (
                                group_base
                                + (sub * HR + (self.lane_id // 16) * 4 + i) * self.row_stride
                                + lds_col
                                + tj * 16
                            )
                            fx.inttoptr(self._store_ptr_t, lds_base + e * 4).store(vec[i])

        idx = 0
        pending = issue(0)
        stage(0, 0)
        l1_sel = _dglu_l1_sel_a(self.lane_id)
        silu_fma = self.activation == "silu"
        for band in range_constexpr(n_bands):
            # grad_probs per row c: one v_pk_fma chain over the band's 32 columns
            # (both quadrants) instead of multiply + fold trees per 8-column run.
            gp_ch = [None, None]
            band_sc = []
            for quad in range_constexpr(2):
                gcol = (base_col_l if quad == 0 else base_col_r) - wave_n * self.Cc + col_in

                # This quadrant's dact was staged behind the previous one's read-back (the
                # ds_write2 are inline asm the compiler does not count; this full wait covers them).
                _wait(0)  # wave-local: the read-back below is of words this wave wrote

                s = pending
                idx += 1
                pending = issue(idx)
                rows, keeps = [], []
                dacts = [
                    [
                        Vec(
                            fx.make_view(
                                fx.inttoptr(
                                    self._read_ptr_t,
                                    lds_base
                                    + (group_base + rows_in[c] * self.row_stride + col_in + h * VEC) * 4,
                                ),
                                fx.make_layout(VEC, 1),
                            ).load()
                        )
                        for h in range_constexpr(2)
                    ]
                    for c in range_constexpr(2)
                ]
                # All of the quadrant's dact reads are issued: LDS runs a wave's ops in order,
                # so the next quadrant's rows go into the same words behind them, under the math.
                nq = band * 2 + quad + 1
                if nq < n_bands * 2:
                    stage(nq // 2, nq % 2)
                for c in range_constexpr(2):
                    if const_expr(self.rows_full):
                        keep = None
                        pr = fx.Float32(s["prs"][c])
                    else:
                        keep = (s["row0"] + rows_in[c]) < row_limit
                        pr = fx.Float32(arith.select(keep, _raw(fx.Float32(s["prs"][c])), _raw(zero)))
                    dg16, du16 = [], []
                    g_h = _dglu_l1_mfma(l1_sel, s["l1"][c][0][0], s["l1"][c][1][0])
                    u_h = _dglu_l1_mfma(l1_sel, s["l1"][c][0][1], s["l1"][c][1][1])
                    for h in range_constexpr(2):
                        dact = dacts[c][h]
                        g = g_h[h]
                        u = u_h[h]
                        gc, uc, kept_g, kept_u = _geh._glu_clamp(g, u, self.clamp_limit, VEC)
                        if const_expr(silu_fma):
                            act, dact_dg = _dglu_silu_act_grad(gc, VEC)
                        else:
                            act, dact_dg = _geh._glu_act_grad(gc, self.activation, VEC)
                        pa = dact * act
                        for k in range_constexpr(VEC // 2):
                            if gp_ch[c] is None:
                                gp_ch[c] = _raw(
                                    Vec.from_elements([pa[0], pa[1]], fx.Float32)
                                    * Vec.from_elements([uc[0], uc[1]], fx.Float32)
                                )
                            else:
                                gp_ch[c] = _dglu_pk_fma(
                                    pa[2 * k], pa[2 * k + 1], uc[2 * k], uc[2 * k + 1], gp_ch[c]
                                )
                        d = dact * pr
                        du_v = _geh._glu_kept(d * act, kept_u, VEC)
                        dg_v = _geh._glu_kept(d * uc * dact_dg, kept_g, VEC)
                        dg16 += [dg_v[k] for k in range_constexpr(VEC)]
                        du16 += [du_v[k] for k in range_constexpr(VEC)]
                    rows.append((dg16, du16))
                    keeps.append(keep)

                for h in range_constexpr(2):
                    streams = [
                        self.q.pack_pair(
                            rows[0][st][h * VEC : h * VEC + VEC], rows[1][st][h * VEC : h * VEC + VEC]
                        )
                        for st in range_constexpr(2)
                    ]
                    self.q.stage_col(rp, col_in + fx.Int32(h * VEC), streams)
                rocdl.sched_barrier(0)
                items = []
                for c in range_constexpr(2):
                    grow = s["row0"] + rows_in[c]
                    for st in range_constexpr(2):
                        soff = (
                            (band * DGLU_BAND_ROWS + c) * self.q.row_out_w
                            + quad * (_geh.DGLU_COL_BAND // 2 // 8)
                            + st * (self.glu_i // 8)
                        ) * 4
                        items.append((rows[c][st], grow, gcol + fx.Int32(st * self.glu_i), keeps[c], soff))
                bq = self.q.row_quant_group(items, ro_lane)
                # byte c*2+st: (row c, stream st) of this lane pair's block; bq holds
                # native = biased << 23 (bits 23..30 only), so byte j is native >> (23 - 8j).
                band_sc.append(
                    (bq[0] >> fx.Int32(23))
                    | (bq[1] >> fx.Int32(15))
                    | (bq[2] >> fx.Int32(7))
                    | (bq[3] << fx.Int32(1))
                )
                rocdl.sched_barrier(0)

                _wait(0)  # wave-local: the RHT reads only this wave's own columns
                a_lo, a_hi = self.q.rht_mfma_a()
                self.q.store_col_quad(
                    quad,
                    band % self.q.co_bands,
                    a_lo,
                    a_hi,
                    pad_row_base + fx.Int32(band * _geh.MB),
                    gcol - col_in,
                )
                rocdl.sched_barrier(0)

            sel = fx.Int32(arith.select(run % 2 == fx.Int32(0), _raw(band_sc[0]), _raw(band_sc[1])))
            self.q._lds_write1(rs_lane + fx.Int32(band * 16 * 8), sel)

            # This wave's half of each row: the 4-run scan's last lane holds it. The
            # lane's two 8-column partials are the old layout's adjacent run pair.
            part = []
            for c in range_constexpr(2):
                gv = Vec(gp_ch[c])
                v = fx.Float32(gv[0]) + fx.Float32(gv[1])
                for _sh in (1, 2):
                    v = _prims._dpp_add_f32(v, _prims._DPP_ROW_SHR + _sh)
                part.append(v)
            w = (
                gp_base
                + (wave_m * 2 + wave_n) * fx.Int32(DGLU_BAND_ROWS * 4)
                + fx.Int32(band * DGLU_BAND_ROWS)
                + rows_in[0]
            )
            dummy = gp_base + fx.Int32(self.gp_words_needed()) + self.lane_id * fx.Int32(2)
            w = fx.Int32(arith.select(run == fx.Int32(3), _raw(w), _raw(dummy)))
            self.q._lds_write2(
                w,
                Vec.from_elements([fx.Int32(arith.bitcast(T.i32, _raw(p))) for p in part], fx.Int32),
            )

        # The one cross-wave step: both halves of every row are in LDS.
        _wait(0)
        rocdl.s_barrier()
        row = wave_n * fx.Int32(64) + self.lane_id  # this wave sums half the group's rows
        pw = gp_base + wave_m * fx.Int32(2 * DGLU_BAND_ROWS * 4) + row
        p0 = fx.Float32(arith.bitcast(T.f32, _raw(fx.Int32(self.q._lds_read1(pw)))))
        p1 = fx.Float32(
            arith.bitcast(T.f32, _raw(fx.Int32(self.q._lds_read1(pw + fx.Int32(DGLU_BAND_ROWS * 4)))))
        )
        rs = _geh.make_row_band_resource(
            self.grad_probs_base + _geh._as_index(self.grad_probs_row * self.grad_probs_stride * 4),
            base_row,
            self.c_rows,
            1,
            4,
        )
        buffer_ops.buffer_store(p1 + p0, rs, row * fx.Int32(4), offset_is_bytes=True)
        # Row-wise E8M0 write-back: a lane per (row pair, row); its row's eight block
        # bytes per stream are byte (c*2 + st) of the row pair's eight staged words.
        rpw = wave_n * fx.Int32(32) + self.lane_id % fx.Int32(32)
        cr = self.lane_id // fx.Int32(32)
        wsc = rs_base + rpw * fx.Int32(8)
        lo = self.q._lds_read4(wsc)
        hi = self.q._lds_read4(wsc + fx.Int32(4))
        grow = base_row + rpw * fx.Int32(2) + cr
        ok = None if const_expr(self.rows_full) else grow < row_limit
        tile_blk = (base_col_l - wave_n * self.Cc) // fx.Int32(_geh.MB)
        row_off = grow * fx.Int32(self.q.row_sc_w) + tile_blk
        # Byte (cr*2 + st) of four staged words, gathered into one dword: the 4x4 byte
        # transpose of ``_mxfp4_pack_cell`` on ``v_perm_b32``, its zip step picking the
        # lane's byte pair (0/1 or 2/3 by ``cr``) -- 8 perms instead of ~56 shift/mask/or.
        zsel = fx.Int32(
            arith.select(cr == fx.Int32(0), _raw(fx.Int32(_PERM_ZIP_LO)), _raw(fx.Int32(_PERM_ZIP_HI)))
        )
        gathered = [[], []]
        for src in (lo, hi):
            za = fx.Int32(rocdl.perm_b32(fx.Int32(src[1]), fx.Int32(src[0]), zsel))
            zb = fx.Int32(rocdl.perm_b32(fx.Int32(src[3]), fx.Int32(src[2]), zsel))
            gathered[0].append(fx.Int32(rocdl.perm_b32(zb, za, fx.Int32(_PERM_MRG_LO))))
            gathered[1].append(fx.Int32(rocdl.perm_b32(zb, za, fx.Int32(_PERM_MRG_HI))))
        for st in range_constexpr(2):
            words = gathered[st]
            buffer_ops.buffer_store(
                Vec.from_elements(words, fx.Int32),
                self.q.row_sc,
                row_off + fx.Int32(st * (self.glu_i // _geh.MB)),
                mask=ok,
                offset_is_bytes=True,
            )
        self.q.flush_col_tile(
            wave_m,
            pad_row_base - wave_m * fx.Int32(n_bands * DGLU_BAND_ROWS),
            [base_col_l - wave_n * self.Cc, base_col_r - wave_n * self.Cc],
            col_safe=True,
        )


class _DgluRowOnlyEpi(_DgluQuadQuantEpi):
    """The dglu-quant epilogue of the native ``row_only`` build: the wide path's dact
    staging, l1 read, dSwiGLU, row quant and staged row E8M0, and nothing of the col pair
    (no pack, no transpose staging, no RHT, no col quant, no col stores or flushes). The
    col tensors it is handed are never read or written. Its LDS is the dact band plus
    the grad_probs partials and row-scale staging.

    ``with_gp`` False (the row-only call's contract, whose caller drops grad_probs) also
    leaves grad_probs unwritten: no ``dact * act * up`` chain, no scan, no partials."""

    with_gp = False
    # The K-loop ran with swapped MFMA operands: the accumulators hold C^T.
    tacc = False
    # Row-out staging: the tile's fp4 words go to LDS (a row's dg then du run, 32 words
    # each, rows RO_PITCH words apart) and leave after the tile's one barrier as whole
    # 128 B lines, one dwordx4 per lane -- instead of 32 B pieces under the l1 stream.
    RO_PITCH = 68
    # The next quad's dact staging (8 (sub, tj) pairs of two ds_write2 each) is spread over
    # the item: this many pairs at the item top, at row 1's start and ahead of the quant,
    # so the LDS writes do not back up in-order issue in one burst. On the reversed-K snake
    # walk (4, 4, 0) measured 0.8262 vs 0.8280 ms for (6, 2, 0) (same-process A/B, bitwise).
    ST_SPLIT = (4, 4, 0)

    @staticmethod
    def ro_words_needed():
        return 2 * 4 * DGLU_BAND_ROWS * _DgluRowOnlyEpi.RO_PITCH

    def ro_words(self):
        return self.gp_words + self.gp_words_needed() + 128 + self.rs_words_needed()

    def lds_bytes(self):
        return (
            2 * DGLU_BAND_ROWS * self.row_stride
            + self.gp_words_needed()
            + 128
            + self.rs_words_needed()
            + self.ro_words_needed()
        ) * 4

    def _row_quant_lds(self, items, lds_lane):
        """:meth:`_DgluQuantStore.row_quant_group` (non-SR) with the fp4 word pair written
        to LDS word ``lds_lane + off`` instead of row_out. Same values; returns the natives."""
        nb = len(items)
        accs = [[None, None] for _ in range_constexpr(nb)]
        for k in range_constexpr(8):
            for b in range_constexpr(nb):
                for hh in range_constexpr(2):
                    if const_expr(hh == 1 and k == 7):
                        continue
                    a = _raw(fm.absf(items[b][0][8 * hh + k]))
                    acc = accs[b][hh]
                    accs[b][hh] = a if acc is None else _geh._res_of(arith.MaxNumFOp(acc, a))
        amaxs = []
        for b in range_constexpr(nb):
            m = _geh._res_of(arith.MaxNumFOp(accs[b][0], accs[b][1]))
            m = fx.Float32(_geh._res_of(arith.MaxNumFOp(m, _raw(fm.absf(items[b][0][15])))))
            amaxs.append(Vec.from_elements([m], fx.Float32).bitcast(fx.Int32)[0])
        amaxs = [self.q._pair_max_i32(a) for a in amaxs]
        sb = self.q.scale_rounding_bias - fx.Int32(1 << 24)
        natives = [_geh._imax(a + sb, fx.Int32(0)) & fx.Int32(0x7F800000) for a in amaxs]
        nfs = [arith.bitcast(T.f32, n) for n in natives]
        i32 = ir.IntegerType.get_signless(32)
        accw = [
            [
                _llvm.mlir_undef(i32) if hasattr(_llvm, "mlir_undef") else _llvm.UndefOp(i32).result
                for _w in range(2)
            ]
            for _b in range(nb)
        ]
        for pair in range_constexpr(4):
            for b in range_constexpr(nb):
                for w in range_constexpr(2):
                    v = items[b][0]
                    accw[b][w] = rocdl.cvt_scalef32_pk_fp4_f32(
                        T.i32, accw[b][w], v[8 * w + 2 * pair], v[8 * w + 2 * pair + 1], nfs[b], pair
                    )
        for b in range_constexpr(nb):
            self.q._lds_write2(
                lds_lane + fx.Int32(items[b][1]),
                Vec.from_elements([fx.Int32(accw[b][0]), fx.Int32(accw[b][1])], fx.Int32),
            )
        return natives

    def _wide_ok(self):
        return bool(self.col_safe) and self.NRUN == 2 and self.VEC == 8 and self.n_tiles_a // 2 == 4

    def store_pair_quant(self, c_lo, c_hi, base_row, base_col_l, base_col_r, pad_row_base, row_limit):
        assert self._wide_ok(), (
            "the row-only dglu epilogue covers the wide layout only (I % 256 == 0, BM 256)"
        )
        return self._store_pair_quant_row(c_lo, c_hi, base_row, base_col_l, base_col_r, row_limit)

    def _store_pair_quant_row(self, c_lo, c_hi, base_row, base_col_l, base_col_r, row_limit):
        _wait = _geh.S2RLoaderTr._wait_lgkmcnt
        lds_base = fx.Int32(fx.ptrtoint(self.c_lds.ptr))
        zero = fx.Float32(0.0)
        VEC = self.VEC
        HR = _geh.DGLU_HALF_ROWS
        assert HR % 8 == 0 and DGLU_BAND_ROWS % 8 == 0, "the dact staging swizzle keys on row bit 2"
        wave_n = self.wave_id % 2
        wave_m = self.wave_id // 2
        group_base = wave_m * (DGLU_BAND_ROWS * self.row_stride)
        run = self.lane_id % 4  # the lane's 16-column run within its wave's 64
        rp = self.lane_id // 4  # the lane's row pair within the 32-row band
        col_in = wave_n * self.Cc + run * (2 * VEC)  # group column of the run
        # dact staging swizzle: rows with bit 2 set hold their columns XOR 4 (word bit 2), so
        # the read-back's ds_read_b128 (16 lanes = 4 row pairs x 4 runs) hits all 64 banks
        # once instead of 32 banks twice; the ds_write2 rows (4 per lane group) keep one
        # 16-word run per group, so the writes stay conflict-free. Bitwise; with the item-top
        # drain removed, 0.8246 vs 0.8256 ms (same-process A/B, 10 of 10 rounds faster).
        lds_col = wave_n * self.Cc + ((self.lane_id % 16) ^ (((self.lane_id // 16) % 2) * 4))
        rows_in = [rp * 2 + c for c in range_constexpr(2)]
        n_bands = self.n_tiles_a // 2
        gp_base = fx.Int32(self.gp_words)
        rs_base = gp_base + fx.Int32(self.gp_words_needed() + 128) + wave_m * fx.Int32(DGLU_BAND_ROWS * 2 * 8)
        rs_lane = rs_base + rp * 8 + (run % 2) * 4 + wave_n * 2 + run // 2
        ro_lane = (
            (base_row + rp * 2) * fx.Int32(self.q.row_out_w)
            + (base_col_l - wave_n * self.Cc) // fx.Int32(8)
            + wave_n * fx.Int32(8)
            + run * fx.Int32(2)
        ) * fx.Int32(4)
        RP = self.RO_PITCH
        ro_stage = not self.q.row_sr
        ro_base = fx.Int32(self.ro_words()) + wave_m * fx.Int32(4 * DGLU_BAND_ROWS * RP)
        ro_lds_lane = ro_base + rp * fx.Int32(2 * RP) + wave_n * fx.Int32(8) + run * fx.Int32(2)

        seq = [(band, quad) for band in range_constexpr(n_bands) for quad in range_constexpr(2)]
        prs_cache = {}

        def issue(idx):
            if idx >= len(seq):
                return None
            band, quad = seq[idx]
            gcol = (base_col_l if quad == 0 else base_col_r) - wave_n * self.Cc + col_in
            row0 = base_row + band * DGLU_BAND_ROWS
            l1_rs = _geh.make_row_band_resource(self.l1_base, row0, self.c_rows, self.c_cols, 2)
            pr_rs = _geh.make_row_band_resource(self.probs_base, row0, self.c_rows, 1, 4)
            seg_off = gcol - col_in + wave_n * self.Cc + (run * 2 + self.lane_id // 32) * VEC
            rp_half = (self.lane_id % 32) // 4
            if band not in prs_cache:
                prs_cache[band] = Vec(buffer_ops.buffer_load(pr_rs, rows_in[0], vec_width=2, dtype=T.f32))
            return dict(
                row0=row0,
                prs=prs_cache[band],
                l1=[
                    [
                        (
                            self._l1v(
                                l1_rs, (fx.Int32(x * 16 + c) + rp_half * 2) * self.c_cols + seg_off, None
                            ),
                            self._l1v(
                                l1_rs,
                                (fx.Int32(x * 16 + c) + rp_half * 2) * self.c_cols + seg_off + self.glu_i,
                                None,
                            ),
                        )
                        for x in range_constexpr(2)
                    ]
                    for c in range_constexpr(2)
                ],
            )

        rs_w = self.row_stride
        w2 = const_expr(self.n_tiles_b * 16 - 16 + rs_w <= 255)
        st_lane = lds_base + (group_base + (self.lane_id // 16) * (4 * rs_w) + lds_col) * 4
        st_rows = [st_lane + fx.Int32((sub * HR + 2 * p) * rs_w * 4) for sub in range(2) for p in range(2)]

        # acc = C^T (the swapped-operand K-loop): a lane holds row lane%16 of the fragment,
        # columns 4*(lane//16)..+3 -- one ds_write_b128 into the same dact layout.
        st_t = (
            lds_base
            + (
                group_base
                + (self.lane_id % 16) * rs_w
                + wave_n * self.Cc
                + (((self.lane_id // 16) * 4) ^ ((((self.lane_id % 16) // 4) % 2) * 4))
            )
            * 4
        )

        def stage(band, quad, lo=0, hi=None):
            frag = c_lo if quad == 0 else c_hi
            hi = 2 * self.n_tiles_b if hi is None else hi
            for sub in range_constexpr(2):
                for tj in range_constexpr(self.n_tiles_b):
                    if const_expr(not (lo <= sub * self.n_tiles_b + tj < hi)):
                        continue
                    vec = Vec(frag[self.c_idx_fn(band * 2 + sub, tj)])
                    if const_expr(self.tacc):
                        _llvm.inline_asm(
                            None,
                            [_raw(st_t), _raw(vec)],
                            f"ds_write_b128 $0, $1 offset:{(sub * HR * rs_w + tj * 16) * 4}",
                            "v,a",
                            has_side_effects=True,
                        )
                    elif const_expr(w2):
                        for p in range_constexpr(2):
                            _llvm.inline_asm(
                                None,
                                [_raw(st_rows[sub * 2 + p]), _raw(vec[2 * p]), _raw(vec[2 * p + 1])],
                                f"ds_write2_b32 $0, $1, $2 offset0:{tj * 16} offset1:{tj * 16 + rs_w}",
                                "v,a,a",
                                has_side_effects=True,
                            )
                    else:
                        for i in range_constexpr(4):
                            e = (
                                group_base
                                + (sub * HR + (self.lane_id // 16) * 4 + i) * self.row_stride
                                + lds_col
                                + tj * 16
                            )
                            fx.inttoptr(self._store_ptr_t, lds_base + e * 4).store(vec[i])

        # dact read-back bases: a row's logical 4-word chunk k sits at stored chunk k ^ (row bit 2)
        # (see ``lds_col``), so each 8-float read is two b128 loads from these two bases.
        rd_base = []
        for c in range_constexpr(2):
            _sw = ((rows_in[c] // 4) % 2) * 16
            _b = lds_base + (group_base + rows_in[c] * self.row_stride + col_in) * 4
            rd_base.append((_b + _sw, _b + fx.Int32(16) - _sw))
        idx = 0
        pending = issue(0)
        stage(0, 0)
        l1_sel = _dglu_l1_sel_a(self.lane_id)
        silu_fma = self.activation == "silu"
        for band in range_constexpr(n_bands):
            gp_ch = [None, None]
            band_sc = []
            for quad in range_constexpr(2):
                gcol = (base_col_l if quad == 0 else base_col_r) - wave_n * self.Cc + col_in
                # No lgkmcnt drain here: the dact read-back is of words this wave's own staging
                # wrote, and one wave's LDS ops execute in order (bitwise; 0.8253 vs 0.8260 ms).
                s = pending
                idx += 1
                pending = issue(idx)
                rows, keeps = [], []
                dacts = [[None, None], [None, None]]
                for c in range_constexpr(2):
                    for h in range_constexpr(2):
                        parts = [
                            Vec(
                                fx.make_view(
                                    fx.inttoptr(self._read_ptr_t, rd_base[c][part] + fx.Int32(h * VEC * 4)),
                                    fx.make_layout(VEC // 2, 1),
                                ).load()
                            )
                            for part in range_constexpr(2)
                        ]
                        dacts[c][h] = Vec.from_elements(
                            [parts[i // 4][i % 4] for i in range_constexpr(VEC)], fx.Float32
                        )
                nq = band * 2 + quad + 1
                _sa, _sb, _sc = self.ST_SPLIT
                if nq < n_bands * 2 and _sa > 0:
                    stage(nq // 2, nq % 2, 0, _sa)
                for c in range_constexpr(2):
                    if const_expr(self.rows_full):
                        keep = None
                        pr = fx.Float32(s["prs"][c])
                    else:
                        keep = (s["row0"] + rows_in[c]) < row_limit
                        pr = fx.Float32(arith.select(keep, _raw(fx.Float32(s["prs"][c])), _raw(zero)))
                    if const_expr(silu_fma and not self.with_gp):
                        # pr folded into the sigmoid (below): rA = 1/pr is inf at pr = 0, so
                        # sp = 0 there; -rB is -rA with pr = 0 mapped to 0, so 1 - s stays
                        # finite and every output of a masked or zero-prob row is 0.
                        rA = fx.Float32(rocdl.rcp(T.f32, _raw(pr)))
                        nrB = fx.Float32(arith.select(pr == zero, _raw(zero), _raw(-rA)))
                    dg16, du16 = [], []
                    g_h = _dglu_l1_mfma(l1_sel, s["l1"][c][0][0], s["l1"][c][1][0])
                    u_h = _dglu_l1_mfma(l1_sel, s["l1"][c][0][1], s["l1"][c][1][1])
                    if const_expr(c == 1 and nq < n_bands * 2 and _sb > 0):
                        stage(nq // 2, nq % 2, _sa, _sa + _sb)
                    for h in range_constexpr(2):
                        dact = dacts[c][h]
                        g = g_h[h]
                        u = u_h[h]
                        gc, uc, kept_g, kept_u = _geh._glu_clamp(g, u, self.clamp_limit, VEC)
                        if const_expr(silu_fma and not self.with_gp):
                            # d s (1 + x (1 - s)) as a + du (1 - s) with a = d s, du = a x:
                            # one packed op per pair fewer than act, x - act, fma, d * up * that.
                            # pr rides the sigmoid's reciprocal: sp = rcp(fma(e, rA, rA)) = pr s
                            # (= rcp(1 + e) exactly at pr = 1), so a = d sp needs no d * pr, and
                            # 1 - s = fma(sp, -rB, 1): one packed op per pair fewer again.
                            ex = _geh._lanewise(
                                lambda v: fx.Float32(rocdl.exp2(T.f32, _raw(v))),
                                gc * fx.Float32(-_geh.LOG2E),
                                VEC,
                            )
                            rAv = _geh._splat_f32(rA, VEC)
                            sp = _geh._lanewise(
                                lambda v: fx.Float32(rocdl.rcp(T.f32, _raw(v))),
                                Vec(fm.fma(ex, rAv, rAv)),
                                VEC,
                            )
                            a_v = dact * sp
                            du_r = a_v * gc
                            oms = Vec(
                                fm.fma(sp, _geh._splat_f32(nrB, VEC), _geh._splat_f32(fx.Float32(1.0), VEC))
                            )
                            r_v = Vec(fm.fma(du_r, oms, a_v))
                            du_v = _geh._glu_kept(du_r, kept_u, VEC)
                            dg_v = _geh._glu_kept(uc * r_v, kept_g, VEC)
                            dg16 += [dg_v[k] for k in range_constexpr(VEC)]
                            du16 += [du_v[k] for k in range_constexpr(VEC)]
                            continue
                        if const_expr(silu_fma):
                            act, dact_dg = _dglu_silu_act_grad(gc, VEC)
                        else:
                            act, dact_dg = _geh._glu_act_grad(gc, self.activation, VEC)
                        if const_expr(self.with_gp):
                            pa = dact * act
                            for k in range_constexpr(VEC // 2):
                                if gp_ch[c] is None:
                                    gp_ch[c] = _raw(
                                        Vec.from_elements([pa[0], pa[1]], fx.Float32)
                                        * Vec.from_elements([uc[0], uc[1]], fx.Float32)
                                    )
                                else:
                                    gp_ch[c] = _dglu_pk_fma(
                                        pa[2 * k], pa[2 * k + 1], uc[2 * k], uc[2 * k + 1], gp_ch[c]
                                    )
                        d = dact * pr
                        du_v = _geh._glu_kept(d * act, kept_u, VEC)
                        dg_v = _geh._glu_kept(d * uc * dact_dg, kept_g, VEC)
                        dg16 += [dg_v[k] for k in range_constexpr(VEC)]
                        du16 += [du_v[k] for k in range_constexpr(VEC)]
                    rows.append((dg16, du16))
                    keeps.append(keep)
                    if const_expr(c == 0):
                        rocdl.sched_barrier(0)

                rocdl.sched_barrier(0)
                if const_expr(nq < n_bands * 2 and _sc > 0):
                    stage(nq // 2, nq % 2, _sa + _sb, _sa + _sb + _sc)
                items = []
                for c in range_constexpr(2):
                    grow = s["row0"] + rows_in[c]
                    for st in range_constexpr(2):
                        soff = (
                            (band * DGLU_BAND_ROWS + c) * self.q.row_out_w
                            + quad * (_geh.DGLU_COL_BAND // 2 // 8)
                            + st * (self.glu_i // 8)
                        ) * 4
                        items.append((rows[c][st], grow, gcol + fx.Int32(st * self.glu_i), keeps[c], soff))
                if const_expr(ro_stage):
                    bq = self._row_quant_lds(
                        [
                            (rows[c][st], (band * DGLU_BAND_ROWS + c) * RP + st * 32 + quad * 16)
                            for c in range_constexpr(2)
                            for st in range_constexpr(2)
                        ],
                        ro_lds_lane,
                    )
                else:
                    bq = self.q.row_quant_group(items, ro_lane)
                band_sc.append(
                    (bq[0] >> fx.Int32(23))
                    | (bq[1] >> fx.Int32(15))
                    | (bq[2] >> fx.Int32(7))
                    | (bq[3] << fx.Int32(1))
                )
                rocdl.sched_barrier(0)

            sel = fx.Int32(arith.select(run % 2 == fx.Int32(0), _raw(band_sc[0]), _raw(band_sc[1])))
            self.q._lds_write1(rs_lane + fx.Int32(band * 16 * 8), sel)

            if const_expr(self.with_gp):
                part = []
                for c in range_constexpr(2):
                    gv = Vec(gp_ch[c])
                    v = fx.Float32(gv[0]) + fx.Float32(gv[1])
                    for _sh in (1, 2):
                        v = _prims._dpp_add_f32(v, _prims._DPP_ROW_SHR + _sh)
                    part.append(v)
                w = (
                    gp_base
                    + (wave_m * 2 + wave_n) * fx.Int32(DGLU_BAND_ROWS * 4)
                    + fx.Int32(band * DGLU_BAND_ROWS)
                    + rows_in[0]
                )
                dummy = gp_base + fx.Int32(self.gp_words_needed()) + self.lane_id * fx.Int32(2)
                w = fx.Int32(arith.select(run == fx.Int32(3), _raw(w), _raw(dummy)))
                self.q._lds_write2(
                    w,
                    Vec.from_elements([fx.Int32(arith.bitcast(T.i32, _raw(p))) for p in part], fx.Int32),
                )

        # The one cross-wave step: both halves of every row are in LDS.
        _wait(0)
        rocdl.s_barrier()
        if const_expr(self.with_gp):
            row = wave_n * fx.Int32(64) + self.lane_id
            pw = gp_base + wave_m * fx.Int32(2 * DGLU_BAND_ROWS * 4) + row
            p0 = fx.Float32(arith.bitcast(T.f32, _raw(fx.Int32(self.q._lds_read1(pw)))))
            p1 = fx.Float32(
                arith.bitcast(T.f32, _raw(fx.Int32(self.q._lds_read1(pw + fx.Int32(DGLU_BAND_ROWS * 4)))))
            )
            rs = _geh.make_row_band_resource(
                self.grad_probs_base + _geh._as_index(self.grad_probs_row * self.grad_probs_stride * 4),
                base_row,
                self.c_rows,
                1,
                4,
            )
            buffer_ops.buffer_store(p1 + p0, rs, row * fx.Int32(4), offset_is_bytes=True)
        rpw = wave_n * fx.Int32(32) + self.lane_id % fx.Int32(32)
        cr = self.lane_id // fx.Int32(32)
        wsc = rs_base + rpw * fx.Int32(8)
        lo = self.q._lds_read4(wsc)
        hi = self.q._lds_read4(wsc + fx.Int32(4))
        grow = base_row + rpw * fx.Int32(2) + cr
        ok = None if const_expr(self.rows_full) else grow < row_limit
        tile_blk = (base_col_l - wave_n * self.Cc) // fx.Int32(_geh.MB)
        row_off = grow * fx.Int32(self.q.row_sc_w) + tile_blk
        zsel = fx.Int32(
            arith.select(cr == fx.Int32(0), _raw(fx.Int32(_PERM_ZIP_LO)), _raw(fx.Int32(_PERM_ZIP_HI)))
        )
        gathered = [[], []]
        for src in (lo, hi):
            za = fx.Int32(rocdl.perm_b32(fx.Int32(src[1]), fx.Int32(src[0]), zsel))
            zb = fx.Int32(rocdl.perm_b32(fx.Int32(src[3]), fx.Int32(src[2]), zsel))
            gathered[0].append(fx.Int32(rocdl.perm_b32(zb, za, fx.Int32(_PERM_MRG_LO))))
            gathered[1].append(fx.Int32(rocdl.perm_b32(zb, za, fx.Int32(_PERM_MRG_HI))))
        for st in range_constexpr(2):
            words = gathered[st]
            buffer_ops.buffer_store(
                Vec.from_elements(words, fx.Int32),
                self.q.row_sc,
                row_off + fx.Int32(st * (self.glu_i // _geh.MB)),
                mask=ok,
                offset_is_bytes=True,
            )
        if const_expr(ro_stage):
            # Whole-line row-out: the wave takes 64 of its group's 128 rows; eight lanes
            # carry one (row, stream) line, a store instruction eight lines.
            o8 = self.lane_id // fx.Int32(8)
            j8 = self.lane_id % fx.Int32(8)
            r_lane = wave_n * fx.Int32(64) + o8
            rd_lane = ro_base + r_lane * fx.Int32(RP) + j8 * fx.Int32(4)
            lines = []
            for st in range_constexpr(2):
                for q in range_constexpr(8):
                    lines.append(self.q._lds_read4(rd_lane + fx.Int32(q * 8 * RP + st * 32)))
            g_lane = base_row + r_lane
            vb = (g_lane * fx.Int32(self.q.row_out_w) + tile_blk * fx.Int32(4) + j8 * fx.Int32(4)) * fx.Int32(
                4
            )
            for st in range_constexpr(2):
                for q in range_constexpr(8):
                    okl = None if const_expr(self.rows_full) else (g_lane + fx.Int32(q * 8)) < row_limit
                    buffer_ops.buffer_store(
                        lines[st * 8 + q],
                        self.q.row_out,
                        vb,
                        mask=okl,
                        soffset_bytes=fx.Int32((q * 8 * self.q.row_out_w + st * (self.glu_i // 8)) * 4),
                        offset_is_bytes=True,
                        cache_modifier=2,
                    )


def _dglu_epi_tag():
    # The JIT cache key covers the kernel body, not the helper classes it calls into, so
    # the dglu epilogue classes' source goes into the key through this closure value.
    import hashlib
    import inspect

    src = "".join(
        inspect.getsource(o)
        for o in (
            _dglu_amax16_i32,
            _dglu_pk_fma,
            _dglu_silu_act_grad,
            _dglu_l1_sel_a,
            _dglu_l1_mfma,
            _DgluQuantStore,
            _DgluQuadQuantEpi,
        )
    )
    return hashlib.sha256(src.encode()).hexdigest()[:16]


_DGLU_EPI_TAG = _dglu_epi_tag()


def _dglu_ro_tag():
    """The row-only dglu build's cache-key salt: the shared dglu tag plus the row-only
    epilogue's own source, so that build never shares an artifact with the full one."""
    import hashlib
    import inspect

    return (
        "ro" + hashlib.sha256((_DGLU_EPI_TAG + inspect.getsource(_DgluRowOnlyEpi)).encode()).hexdigest()[:16]
    )


_DGLU_RO_TAG = _dglu_ro_tag()


# LoRA-base K-loop (the four M = 8192 LoRA-base GEMMs, see the builder gate): next-phase
# scale prefetch MFMA slots and g2s shift (see ``sc_slots`` / ``g2s_shift``).
_LB_SC_SLOTS = (4, 10)
_LB_G2S_SHIFT = 1
# LoRA-base / masked-fold K-loop placement (``lpin``; None = unpinned). Same-process eager on the
# deferred-B loop (qkv/proj fold + fwd, ms/layer of the four): None 0.9463, (4, 0, 1, 0) 0.9396,
# (6, 0, 1, 0) 0.9399, (4, 0, 0, 0) 0.9426, (4, 8, 1, 0) 0.9440, (4, 0, 1, 1) 0.9462.
_LB_LPIN = (4, 0, 1, 0)

# glu K-loop: MFMA slots of the next-phase scale prefetches (see ``sc_slots``).
_GLU_SC_SLOTS = (4, 10)
# glu K-loop: g2s issue slots moved this many MFMAs later (see ``g2s_shift``).
_GLU_G2S_SHIFT = 1
# glu K-loop placement: s_nop 0 lines ahead of the wholeloop blob (see ``pad_nops``).
_GLU_PAD_NOPS = 2
# dglu row-only K-loop: g2s slots of the phases without staged reads moved this many MFMAs
# later, off the MFMA right after the phase barrier (see ``g2s_shift_np``). Eager, alternating:
# 1 -> 0.8284-0.8297 ms vs 0.8337-0.8428 for 0; 2 0.8336, 4 0.835; shifting both phases by 1
# 0.829-0.831, the staged-read phase alone 0.842, only the first g2s 0.832-0.833.
_DGLU_RO_G2S_SHIFT_NP = 1
# dglu row-only K-loop: MFMA operands swapped (B fragment as srcA, acc = C^T), as the big
# plain shapes (see ``_BIGT``); the row-only epilogue then stages C^T fragments as b128 rows
# (bitwise). Off: same-process A/B measured +0.2-0.3% slower at an unchanged 1400 W clock,
# with or without the slot/placement knobs below.
_DGLU_RO_TACC = False
# dglu row-only K-loop: next-phase scale loads at MFMA slots (3, 5) and the big-shape loop
# placement (see ``sc_slots`` / ``lpin``). Same-process A/B (4 x 3 s rounds): 0.8283 vs
# 0.8390 ms (-1.3%; the clock drops 1720 -> 1696 MHz, so about -2.7% cycles); slots (4, 10)
# 0.8328, (5, 9) 0.8319, lpin off 0.8352, g2s_shift_np 0 0.8376, g2s_shift 1 0.8352,
# pad_nops 1/2 tied.
_DGLU_RO_SC_SLOTS = (3, 5)
_DGLU_RO_LPIN = (4, 0, 1, 0)
# The loop's SALU soffset / counter adds ahead of the closing phase barrier (``adv_pre``):
# 20 paired same-process rounds, bitwise equal, faster in 19, mean -0.6 us.
_DGLU_RO_ADV_PRE = 1
# Scale preshuffle: packed-scale stores with sc0|sc1 (write-through), so the preshuffle leaves
# no dirty L2 lines for the kernel-end writeback ahead of the GEMM. Same-process A/B on the
# dglu row-only call: -0.7 to -0.9 us per call, faster in 32 of 34 paired rounds over 4 runs
# (sc1 alone -0.8 us; sc0 alone neutral; nt +4.4 us; sc1|nt and sc0|sc1|nt tied), bitwise
# equal. Every preshuffle takes it: the eight-role layer 0.9987-0.9994x (fc2 fwd with the `nt`
# C store: 0.6414 vs 0.6483 ms with the default policy, sc1 alone 0.6491, sc0 alone 0.6468).
_MXFP4_PRE_ST_AUX = 17
# Row-only K-loop: snaked column sweep (``snake``). Same-process A/B (12 x 3 s rounds, bitwise):
# 0.8277 vs 0.8295 ms, faster in 12 of 12. Same parity in both phases (the next phase opens on
# the column refilled last) is racy (1.5e-2 fp4 bytes differ); a k-snake on top 0.8263 vs 0.8263;
# the last 2 / 4 rows swept column-major (B refills spread) 0.8303 / 0.8301 vs 0.8295. Also
# measured on top (reverted): one dglu entry barrier instead of two 0.8283 vs 0.8277; item 0's l1
# loads issued in the last peel phase into its dead A fragments 0.8282 vs 0.8269.
_DGLU_RO_SNAKE = 1
# Row-only dglu: tiles one WG walks in a RUNTIME (scf.for) loop, so the module carries one copy
# of the K-loop + epilogue; 0/1 = one WG per tile (hardware-dispatched). Same-process A/B (8 x 2 s
# rounds, bitwise): 14 (grid 256, static walk b + 256 t) 0.8309 vs one WG per tile 0.8373 ms, 7
# 0.8322, 2 0.8395. s_memrealtime stamps: the end-to-start gap between tiles on a CU fell from
# 0.72 to 0.16 us. lpin re-pinned on it: (4,0,1,0) 0.8299, (4,8,1,0) 0.8303, (4,4)/(4,12) 0.834-0.835.
# Issuing the next tile's A slot at the epilogue's tail barrier (its dact band is dead there)
# measured 0.8330, plus warming its first B k-block through the dead BR1 slot 0.8370 (reverted).
# Static assignment: a WG that finds its CU busy at launch runs all of its tiles late.
_DGLU_RO_PTILES = 14
# Persistent walk K direction: 0 = forward immediates (stock blob); 1 = the SGPR-direction
# blob always forward; 2 = alternate tiles walk K in reverse pair order, so a tile starts on
# the k-blocks its predecessor (same A rows) just pulled into L2. Bitwise (the fp32 sums of
# the scaled fp4 products are exact). Same-process A/B: 1 0.8294 vs 0 0.8292 ms; 2 0.8284-0.8299
# vs 0.8292-0.8307 (every round faster, +1 MHz clock).
_DGLU_RO_KREV = 2
# With the reverse walk: visit each XCD's 8-row x 56-column region in a 2 x 7 snake of 4 x 8
# rounds, so every round shares its B panels (rows step) or A panels (columns step) with the last
# instead of only A. Same-process A/B: 0.8282-0.8286 vs 0.8299 (KREV 2 alone) vs 0.8307 ms (0),
# +2.7 MHz clock; lpin (4,8,1,0) tied it, (4,4,1,0) 0.8325.
_DGLU_RO_MAP = 1


def _glu_epi_tag():
    """The same cache-key fold for the in-file glu epilogue classes and helpers."""
    import hashlib
    import inspect

    # The wholeloop asm emitter carries the glu silu fold, so its source goes in too.
    src = "".join(
        inspect.getsource(c)
        for c in (
            _GluQuantStore,
            _GluQuantEpi,
            _bf16_word_absmax_bits,
            _cvt8_word,
            _rht16_mfma_a_par,
            _amax16_bits,
            MfmaScaleFp4.call_mxfp4_wholeloop,
        )
    )
    src += "|glu act staging: SC pool, barrier-free"
    src += f"|sc slots {_GLU_SC_SLOTS}|g2s shift {_GLU_G2S_SHIFT}|col amax nnan, parity-split col rht chunk-major|pad {_GLU_PAD_NOPS}"
    return hashlib.sha256(src.encode()).hexdigest()[:16]


_GLU_EPI_TAG = _glu_epi_tag()


def _glu_ro_tag():
    """The native row-only glu build's cache-key salt: the glu tag plus its own epilogue
    classes and the C^T l1 store voffset, so it never shares an artifact with the full build."""
    import hashlib
    import inspect

    src = _GLU_EPI_TAG + inspect.getsource(_GluRowOnlyTEpi) + inspect.getsource(_GluRowOnlyStore)
    src += inspect.getsource(_GluRowOnlyMEpi) + inspect.getsource(_cvt_pk_bf16_xn)
    src += inspect.getsource(_amax_f32_nnan) + f"|ro tacc v1|amaxf {_GLU_RO_AMAXF}"
    return "gro" + hashlib.sha256(src.encode()).hexdigest()[:16]


_GLU_RO_TAG = _glu_ro_tag()
# Native row-only glu build (``row_only=True``, fc1 M 8192, 2I 57344, K 8192):
# * _GLU_RO_MEPI (default): unswapped K-loop / peel / l1 store with an MFMA-transpose register
#   epilogue (_GluRowOnlyMEpi), about 1% faster than LDS staging on MI355X. l1 and E8M0 are
#   bitwise; h fp4 bytes differ only in the sign of zero (the bf16 transpose MFMA returns +0 for
#   a -0 / negative-denormal h, which the staged path writes as -0: the same value).
# * _GLU_RO_TACC (off): operand swap (acc = C^T) with _GluRowOnlyTEpi, bitwise, but the C^T l1
#   store needs a lane transpose in the peel that costs more than the swap saves.
_GLU_RO_TACC = False
_GLU_RO_MEPI = True
# glu row-only (C^T) K-loop issue placement: scale slots, g2s shift, gpar, lpin, blob pad.
_GLU_RO_KL = ((4, 10), 1, 0, None, 2)
_GLU_RO_SILU_U = 3  # glu row-only (C^T): gate units silu'd in the peel
# glu native row-only (unswapped, MFMA-transpose epilogue) K-loop placement (``lpin``), the plain
# path's pin. In-process eager A/B vs unpinned (8 rounds, bitwise): (4, 0, 1, 0) 1.0031/1.0035x,
# (6, 0, 1, 0) 1.0036x, (6, 8, 1, 0) 1.0031x, (6, 4) 1.0010x, (6, 12) 1.0016x, (4, 0) 0.9983x,
# (4, 0, 1, 1) 0.9989x; blob pad 0/1/3 with the pin within noise of 2. On top of the pin: gpar 2
# 0.992x, scale slots (3, 5) shift 0 + gpar 2 0.999x, (3, 5) shift 1 1.0005x.
_GLU_RO_LPIN = (4, 0, 1, 0)
# glu native row-only (unswapped) K-loop: next-phase scale prefetch MFMA slots (``sc_slots``;
# the full build keeps ``_GLU_SC_SLOTS``). Same-process eager A/B on the pinned loop, bitwise,
# vs (4, 10): (3, 9) 1.0011x in three runs, (3, 5) 1.0007-1.0010x, (5, 9) / (5, 11) 0.997-0.998x.
_GLU_RO_SC_SLOTS = (3, 9)

# Big plain shapes (MLP fc1 dgrad / fc2 fwd: N 8192, K 57344 / 28672), K-loop issue placement.
# Same-process sustained A/B (fc1_dgrad / fc2_fwd ms): stock 1.3335 / 0.6534, g2s after pairs
# 1.3200 / 0.6475, + scale prefetch at MFMA slots (3, 5) 1.3154 / 0.6443. A scale slot that
# also hosts a g2s ((5, 7), (7, 11)) loses it; (5, 9) ties (3, 5); (1, 1) is worse.
_BIG_GPAR = 2  # g2s only after a same-accumulator pair (``gpar``)
_BIG_SC_SLOTS = (3, 5)  # next-phase scale prefetch MFMA slots (``sc_slots``)
# K-loop placement (``lpin``): the 16-byte MFMA-scale encodings all at one 8-byte phase.
# Same-process sustained A/B (fc1_dgrad / fc2_fwd ms, all bitwise equal): as built (label at
# 4 mod 8; the 4-byte M0 writes and barrier s_nop put 60 of 256 MFMAs at 4 mod 8) 1.2949 /
# 0.6369; pinned (4, 0, 1, 0) 1.2901-1.2910 / 0.6347-0.6354. Pinned (3, 4, 1, 0) (every MFMA
# at 4 mod 8) 1.2986 / 0.6399; a 4-byte shift of the unpinned blob 1.3025 / 0.6421; s_nop
# padding to 8- or 16-byte-align each MFMA +0.6% / +8%; label at 8 mod 16 1.2927 / 0.6361.
_BIG_LPIN = (4, 0, 1, 0)
# Under #570's full phase-barrier drain the pinned loop lost to head's stock loop (same-process
# graph A/B vs head stock, fc1_dgrad / fc2_fwd: 0.958 / 0.954x). With #810's deferred B drain
# carried over its mid-phase scale slots (_MXFP4_DEFB_SC) it wins: eager, same process vs the
# stock loop, 1.2841-1.2860 vs 1.3141 ms / 0.6527-0.6538 vs 0.6694 ms, bitwise equal, 0/120
# repeat launches differ. Retuned on it (all flat or worse): gpar 0, scale slots (1, 3) / (5, 9),
# lpin (6, 0, 1, 0), phase-barrier lgkmcnt 5 / 13, g2s span 0.7 / 0.85 (+4.6%).
_BIG_PIN_LOOP = True


def _big_wl_tag():
    """Cache-key fold of the whole-loop emitter's source for the big plain builds only."""
    import hashlib
    import inspect

    src = (
        inspect.getsource(MfmaScaleFp4.call_mxfp4_wholeloop)
        + f"|gpar {_BIG_GPAR}|sc {_BIG_SC_SLOTS}|lpin {_BIG_LPIN}"
    )
    return hashlib.sha256(src.encode()).hexdigest()[:16]


_BIG_WL_TAG = _big_wl_tag()


def _wl_src_tag():
    """Cache-key fold of both whole-loop emitters' source for every build: the JIT key does not
    follow the MfmaScaleFp4 methods, so an emitter edit would otherwise reuse a stale binary."""
    import hashlib
    import inspect

    src = inspect.getsource(MfmaScaleFp4.call_mxfp4_wholeloop) + inspect.getsource(
        MfmaScaleFp4.call_mxfp4_wholeloop_rmask
    )
    src += repr((_MXFP4_DEFB_SC, _GLU_G2S_SHIFT, _GLU_PAD_NOPS))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


_WL_SRC_TAG = _wl_src_tag()


def _rank_cst_tag():
    """The same cache-key fold for the in-asm LoRA rank fold (_RANK_CST), which lives in the
    wholeloop asm emitter's CstSched."""
    import hashlib
    import inspect

    src = (
        inspect.getsource(MfmaScaleFp4.call_mxfp4_wholeloop)
        + "|rank16 in-asm fold v7 (peel loads, dly64, cvt0)"
    )
    return hashlib.sha256(src.encode()).hexdigest()[:16]


_RANK_CST_TAG = _rank_cst_tag()


# Masked in-peel fold (call_mxfp4_wholeloop_rmask) settings, measured on the
# training dgrads: release rate 6 lines/MFMA (4: +4.7 us/layer, 8/12: +1.5 us), 2 tiles per WG
# (1: +3 us/layer, 4: +11 us), store `nt` (sc1: +5 us, none: +7.5 us).
_RMASK_CRATE = 6  # fold/store lines released per peel MFMA (masked in-peel fold)
_RMASK_CAGE = 4  # MFMAs a finished unit waits before its fold starts
_RMASK_TPW = 2  # tiles per WG (masked in-peel fold)


def _rmask_cst_tag():
    """Cache-key salt of the masked in-peel fold (its own asm emitter copy)."""
    import hashlib
    import inspect

    src = (
        inspect.getsource(MfmaScaleFp4.call_mxfp4_wholeloop_rmask)
        + f"|rmask in-peel fold v1|{_RMASK_CRATE}|{_RMASK_CAGE}|{_RMASK_TPW}"
    )
    return hashlib.sha256(src.encode()).hexdigest()[:16]


_RMASK_CST_TAG = _rmask_cst_tag()


_MXFP4_PACK_ILV = 4  # BLOCK_N // 2 // 32: B's n-fragments per lane, and the packed layout's stride


def _mxfp4_cstore_on(*, out_fp16, beta_is_one, ki, half_k, coop=False, taccw=False):
    """Whether the C store folds. The peel is the only tail phase issuing no g2s, so it is the
    one place a store cannot be serialised against DMA; the twins and a beta=1 epilogue each
    take that place away."""
    return (
        (not out_fp16)
        and not beta_is_one
        and not coop
        and not taccw
        and (ki >= 4)
        and (ki % 2 == 0 or half_k)
    )


def mxfp4_packed_scale_ilv(K, *, out_fp16=False, accum=False, k_real=None, block_n=256):
    """`b_ilv` for the layout `gemm_mxfp4_flydsl_kernel(..., scales_prepacked=True)` reads.

    The interleave packs a lane's four n-fragments into one dword pair, so it only exists on
    the 256-wide tile. A beta=1 build keeps its beta=0 twin's interleave, so ``accum`` does not
    change the layout; it stays in the signature for callers that pass it.
    """
    kr = K if k_real is None else k_real
    ki = K // 256
    half_k = ceildiv(kr, 128) == 2 * (K // 256) - 1
    on = block_n // 64 == _MXFP4_PACK_ILV and _mxfp4_cstore_on(
        out_fp16=out_fp16, beta_is_one=False, ki=ki, half_k=half_k
    )
    return _MXFP4_PACK_ILV if on else 0


def _build_mxfp4_gemm_kernel(
    *,
    K: int,
    group_m: int = 4,
    num_xcds: int = 8,
    group_n: int = 0,
    wlv: int = 10,
    elgk: int = 9,
    coop: bool = False,
    ksplit: int = 1,
    taccw: bool = False,
    out_fp16: bool = False,
    beta_is_one: bool = False,  # epilogue accumulates (C += acc) instead of overwriting
    n_tail: int = 0,  # N % BLOCK_N: bounds the store to c_n, and gates the half-N variant
    k_real: int = None,  # operands' true contraction; K is the 256-rounded loop/scale extent
    # Operands' allocated row strides. An int means both strides match; a tuple carries
    # (A, B) when independently padded allocations have different pitches.
    row_bytes: "int | tuple[int, int] | None" = None,
    mn: tuple = None,  # host-known (M, N): folds the tile decode's divides and the tile bounds
    glu: bool = False,  # fused StoreCSwiGLU; N == glu_i, B is gate||up [2I, K]
    glu_i: int = 0,
    glu_act_quant: bool = False,  # StoreCSwiGLUQuant; requires _CSTORE
    dglu: bool = False,  # fused StoreCdSwiGLU; N == glu_i, B is w2_col [I, K]
    dglu_act_quant: bool = False,  # StoreCdSwiGLUQuadQuant; dglu, no _CSTORE
    epi_row_sr: bool = False,
    epi_col_sr: bool = False,
    epi_activation: str = "silu",
    epi_clamp_limit=None,
    dglu_row_only: bool = False,  # dglu-quant without the col pair (_DgluRowOnlyEpi)
    glu_row_only: bool = False,  # glu-quant without the col pair (_GluRowOnlyMEpi; _GluRowOnlyTEpi when _GLU_RO_TACC)
    persist: bool = False,  # let one WG walk several tiles (the caller divides the grid by _TPW)
    block_n: int = 256,  # N tile width; 192 trades tile area for a whole dispatch round
    block_m: int = 256,  # M tile height; the same trade on the other axis
    # LoRA rank width folded into this GEMM's own epilogue. 0 = plain
    # GEMM (default, no behaviour change). ACT/PROBS then carry rank_a [M, rank_seed] /
    # rank_b [N, rank_seed] (bf16, row-major) instead of being glu-only slots -- see
    # `_rank_prefetch`/`_rank_consume` below for the mechanism and why it forces _CSTORE off.
    rank_seed: int = 0,
    # LoRA dgrad rank fold with the dropout mask: C = bf16(bf16(A @ B^T) + where(keep bit,
    # rank_mask_keep * (rank_a @ rank_b), 0)), rank_b given as [rank, N] (lora_a as-is), MASK
    # the bit-packed keep mask u8 [M, N / 8] (bit n % 8 of byte n // 8; LORA_PACKED_MASK) in the
    # GRAD_PROBS slot. Compiler-level fold (_RANK_FUSED + TACCW store) only.
    # None = off (every other build unchanged).
    rank_mask_keep: "float | None" = None,
):
    BLOCK_M = block_m
    BLOCK_N = block_n
    BLOCK_K = 256
    # A wave owns BLOCK_N/4 columns as two half-slices of 16*N_TILES_BH, so the width has to
    # stay on the 64-column grid. Below 256 the tile decode is no longer a power of two, which
    # only the host-known (M, N) path can divide.
    assert BLOCK_N % 64 == 0 and 64 <= BLOCK_N <= 256
    assert BLOCK_N == 256 or mn is not None, "a non-pow2 N tile needs the host-known tile decode"
    # A wave owns BLOCK_M/2 rows as two packed scale groups of 16*(BLOCK_M//64) rows, so the
    # height has to stay on the 64-row grid for the same reason.
    assert BLOCK_M % 64 == 0 and 128 <= BLOCK_M <= 256
    assert BLOCK_M == 256 or mn is not None, "a non-pow2 M tile needs the host-known tile decode"
    n_pids = None  # set after _NCB (glu tiles 128 output columns, not 256)
    _NTILE = 0  # tile count for the persistent loop; set with n_pids
    # Split-K stores partials into a scratch row band that the host then folds into C, so the
    # accumulate belongs to that fold, not to this store.
    assert not (beta_is_one and ksplit > 1), "split-K accumulates in the host fold, not the epilogue"
    assert ksplit == 1 or k_real is None, "split-K cuts the 256-K blocks of an unpadded contraction"
    # const_expr() resolves compile-time branches from LOCALS/params, not reliably from
    # module globals -> alias the per-shape epilogue selection to locals before traced use.
    # TACCW's own win is timed against an UNSEEDED probe (_autotune_mxfp4_config never sees
    # rank_a/rank_b), so a cached winner can carry taccw=True into a rank-seeded build by
    # accident. store_tacc_wide needs acc=C^T (the MMA operand swap right below) -- measured:
    # feeding _rank_consume's plain (non-transposed) row/col addressing a transposed
    # accumulator drops a shape's rank-term SNR from ~101 dB to ~18 dB. Force it off here too
    # (not just at the call site) so a rank seed can never combine with it either way.
    # A rank seed may take TACCW too: `_rank_consume` swaps its MFMA operands under _l_tacc
    # (lora_b as src0, hs as src1), so the rank product lands in the same C^T layout.
    _l_taccw = taccw  # autotune-selected per shape (epilogue variant axis)
    _l_tacc = _l_taccw  # TACCW needs the acc=C^T MMA operand swap
    swizzle = True
    assert BLOCK_K % 128 == 0 and K % BLOCK_K == 0
    # Split-K: each WG computes a K/ksplit slice of its tile into workspace row band split*M.
    # Only the trip count and the per-split K-start bases change; the asm is untouched.
    assert K % (ksplit * BLOCK_K) == 0, f"K={K} is not ksplit={ksplit} whole 256-K slices"
    K_loop = K // ksplit
    # A rank seed owns the whole accumulator for its one shot at the epilogue -- split-K's
    # host fold and beta=1's read-back both add a second contribution the rank term can't
    # see, so either would silently fold it in twice or not at all.
    assert not (rank_seed and ksplit > 1), "a rank seed cannot be split-K reduced (adds once per split)"
    assert not (rank_seed and beta_is_one), (
        "a rank seed already owns the accumulate; beta=1 is for the caller's own C"
    )
    assert not (rank_seed and k_real is not None), "a rank seed is only validated on 256-aligned K"

    NBB = const_expr(2)  # B/SC pool (unroll-2)
    NABUF = const_expr(2)  # A pool (unroll-2)
    OCC = const_expr(1)  # 1 wave/SIMD -> full 256-AGPR file for the accumulator

    KI = K_loop // BLOCK_K  # loop trip count = per-split 256-K blocks (full K when ksplit=1)
    N_SUB = BLOCK_K // 128
    BPR = BLOCK_K // 2  # packed-fp4 bytes per K-iter row in LDS
    KSTEP = BPR
    # A trailing block reads past a row's K end, which the zero packed scale kills: E8M0 0 squared underflows fp32.
    _KR = K if k_real is None else k_real  # operands' true contraction
    # half_k drops the last sub-step rather than feed it a block of zeros.
    _HALF_K = ceildiv(_KR, 128) == 2 * KI - 1
    # The peel is the only tail phase issuing no g2s, so it is where a store cannot be serialised against DMA.
    _CSTORE = (
        (not out_fp16)
        and not beta_is_one
        and not coop
        and not taccw
        and (KI >= 4)
        and (KI % 2 == 0 or _HALF_K)
        and ((not glu) or (glu_i % 64 == 0))  # in-loop l1 store needs I on a 64-col band
        and (not dglu)  # dglu stages through LDS after the mainloop; no in-loop C store
        # Without the interleave the in-loop store has no pair to pack, so it would take the
        # accumulator's high half as-is: a truncated bf16. The epilogue rounds, so a tile
        # narrower than the pack keeps its store there.
        and (BLOCK_N // 64 == _MXFP4_PACK_ILV)
        # The folded store's cst_nt path writes straight out of the asm block's own AGPRs
        # with accL/accR dead (acc_dead=True) -- Python never sees real values to round and
        # re-seed. A rank seed needs the real post-loop accumulators, so it routes through
        # the plain StoreCPlain epilogue below instead (see `_rank_prefetch`/`_rank_consume`).
        # Exception (_RANK_CST): rank 16 on whole N tiles folds the rank term INSIDE the asm
        # block -- each finished unit is rounded to bf16 in place, takes one bf16 MFMA
        # accumulate-into per quad, and then rides the same folded store.
        and (
            not rank_seed
            or (rank_seed == 16 and n_tail == 0 and BLOCK_M == 256 and k_real is None and K >= 512)
        )
    )
    # Big MLP plain GEMMs (fc1 dgrad / fc2 fwd): swap the MFMA operands (acc = C^T) under the
    # folded store. Same products, same fp32 accumulation order; the B-fragment-as-srcA order
    # measured +0.9% sustained gfx clock at 1400 W at equal cycles per k-block.
    _BIGT = bool(
        _CSTORE
        and mn is not None
        and tuple(mn) == (8192, 8192)
        and K in (57344, 28672)
        and k_real in (None, K)
        and ksplit == 1
        and not (glu or dglu or rank_seed or taccw or coop)
        and BLOCK_M == 256
        and BLOCK_N == 256
    )
    # glu row-only (native ``row_only`` build, non-SR row quant): the same operand swap on the
    # glu K-loop and peel, with the folded l1 store on cst_wide's C^T path and the register
    # epilogue _GluRowOnlyTEpi. Same products and fp32 order: l1 and h are bitwise the old ones.
    _GLU_ROT = bool(
        glu_row_only
        and glu_act_quant
        and _CSTORE
        and not epi_row_sr
        and glu_i % 64 == 0
        and BLOCK_M == 256
        and BLOCK_N == 256
        and ksplit == 1
        and not (coop or taccw or rank_seed)
        and _GLU_RO_TACC
    )
    # glu row-only on the unswapped loop: the MFMA-transpose register epilogue (_GluRowOnlyMEpi)
    _GLU_ROM = bool(
        glu_row_only and glu_act_quant and _CSTORE and not epi_row_sr and not _GLU_ROT and _GLU_RO_MEPI
    )
    _ROKL = _GLU_RO_KL
    _l_tacc = _l_tacc or _BIGT or _GLU_ROT
    # Folded C store cache policy: `nt` everywhere. On the deferred-B pinned big loop, same-process
    # eager A/B: fc2 fwd (K=28672) `nt` 0.6447-0.6451 ms vs `sc1` 0.6525-0.6533 (`nt sc1` 0.6475,
    # `sc0 nt sc1` 0.6465, no hint 0.6547); fc1 dgrad (K=57344) `nt` 1.2871 vs `sc1` 1.2905, no
    # hint 1.2903, `sc0 nt` 1.2869. (Under the stock loop fc2 fwd had preferred `sc1`.) A builder
    # closure scalar, so the JIT cache key follows it.
    _CSTNT = True
    # The C store's cache policy follows its destination's lifetime: a final tile is
    # write-once and dead, so `nt` leaves the A/B band resident, while a split-K partial
    # is read straight back by the fold and stays cached.
    _CST_AUX = _NT_AUX if ksplit == 1 else 0
    n_partial = n_tail != 0
    # A row of K/2 bytes off the 128-byte line costs its G2S two requests; each
    # operand's allocation decides that independently.
    if row_bytes is None:
        K2A = K2B = _KR // 2
    elif isinstance(row_bytes, tuple):
        K2A, K2B = row_bytes
    else:
        K2A = K2B = row_bytes
    _AB_SPLIT_STEP = K_loop // 2
    _SC_SPLIT_STEP = KI * (64 * (2 * N_SUB) * 4)

    N_TILES_A = BLOCK_M // 32  # 8: wave_m covers 128 M-rows
    _SCGA = (N_TILES_A // 2) * 16  # 64: rows one packed A scale group covers (48 at BM=192)
    LDS_BN_HALF = BLOCK_N // 2  # 128: slice width
    # glu: output tile is 128 gate columns; the R B-pool is the matching up band at +I.
    _NCB = LDS_BN_HALF if glu else BLOCK_N
    _RSHIFT = glu_i if glu else LDS_BN_HALF
    if mn is not None:
        n_pids = (ceildiv(mn[0], BLOCK_M), ceildiv(mn[1], _NCB))
        _NTILE = n_pids[0] * n_pids[1]
    # A tile costs a fixed overhead on top of its k-blocks, and the counters place all of
    # it inside the wave (prologue and peel, not WG launch). Walking _TPW tiles amortises
    # it. What the next tile's fill may not overtake is the ring: the folded store already
    # sits behind the mainloop's last g2s, and so does an epilogue that stages through no
    # LDS of its own. The tile count comes from n_pids, so this has to be decided after
    # the decode above is known.
    _PERSIST = _CSTORE or not (glu or dglu or coop or beta_is_one or taccw)
    # round-09: force _TPW=1 for EVERY rank_seed build (not shape-conditional). Mechanism:
    # `_rank_prefetch` rebuilds `ra_rs`/`rb_rs` (fresh `create_buffer_resource(ACT/PROBS,
    # max_size=True)`) on every persistent-loop tile; rounds 4/6/7 all localised a correctness
    # residual on `proj` (naturally _TPW=4) to exactly this tile-boundary reuse, and NEVER on
    # `qkv` (naturally _TPW=1, where this code path is simply never reached). Two independent
    # repeated-launch diagnostics already pointed here before this round touched any code:
    # round-06's H5 (`km._mxfp4_tiles_per_wg = lambda *_: 1` on round-05's LDS-staged variant)
    # measured 0/400 bad vs ~1.1% at natural _TPW=4; round-08's own garbage-operand probe (on
    # this exact champion mechanism, before its B2 work was reverted) found the unmasked
    # rank-seeded kernel differs 3.10% between its TPW=4 and TPW=1 compiles, while a TPW=1-vs-
    # TPW=1 comparison came back bit-exact (0/67,108,864). Forcing TPW=1 removes the hazard's
    # only precondition (a second tile ever sharing a workgroup with the first) instead of
    # fencing around it the way round-07's added `vmcnt(0)` did (measured there: 5.52% -> 4.48%,
    # a partial drain, not a removal). This is a different, earlier-round finding than the
    # `_rank_prefetch`/`_rank_consume` load-placement fix (round-04's own note a few lines below
    # that "forcing _TPW=1 did not remove it" refers to: that was the *original* post-asm-load
    # hazard, fixed by relocating the loads before `_fill`/`_compute`, not this tile-boundary one).
    _TPW = (
        1 if const_expr(rank_seed) else _mxfp4_tiles_per_wg(n_pids, K, persist and _PERSIST and ksplit == 1)
    )
    # Row-only dglu: persistent WGs walking their tiles in a runtime loop (one code copy).
    _RO_PLOOP = bool(
        dglu_row_only
        and persist
        and _DGLU_RO_PTILES > 1
        and n_pids is not None
        and ksplit == 1
        and (n_pids[0] * n_pids[1]) % (_mxfp4_ncu() * _DGLU_RO_PTILES) == 0
    )
    if _RO_PLOOP:
        _TPW = _DGLU_RO_PTILES
    _KREV_MODE = _DGLU_RO_KREV if _RO_PLOOP else 0
    _RO_SNAKE_MAP = bool(
        _DGLU_RO_MAP
        and _KREV_MODE == 2
        and tuple(n_pids) == (32, 112)
        and (group_m, group_n, num_xcds) == (4, 56, 8)
        and _TPW == 14
    )
    _krev_dir = [None]  # this tile's K direction (0 fwd / 1 reverse), set by the walk
    # Rank fold interleaved with the store, one 16-row block at a time (`_rank_fold_store`).
    # The unmasked store path only: a ragged N keeps the two-pass fold + masked store.
    # It keeps _TPW=1: the persistent walk (TPW=4 on proj) measured correct but slower.
    # The in-asm fold (_RANK_CST) keeps _TPW=1 too: with the fold off, its TPW=1 build times
    # the same as the plain TPW=4 build on proj/qkv fwd (graph-captured, MI355X),
    # and the TPW>1 rank build wrote wrong tiles.
    _RANK_CST = bool(rank_seed) and bool(_CSTORE)
    _rank_tag = _RANK_CST_TAG if _RANK_CST else ""  # cache-key salt for the in-asm rank fold
    # LoRA-base GEMMs (M = 8192: plain dgrads N = 8192 at K = 8192 / 10240, rank-16 forwards
    # N = 10240 / 8192 at K = 8192): issue the next phase's two VGPR-direct scale prefetches
    # at MFMA slots (_LB_SC0, _LB_SC1) instead of at the phase head (on the post-barrier
    # critical path), and each in-loop g2s _LB_GSH MFMA later. Bitwise-equal C.
    # Same-process graph A/B, 7-8 alternating rounds: qkv_dgrad -3.3 us, proj_dgrad -2 us.
    # Measured flat around it: slots (2,8)/(6,10)/(4,8)/(6,12)/(8,14), shift 2/3, blob pad
    # 1-5, (wlv, elgk) 8-12/7-11, g2s spacing 3/4/6/7, refill ds_read delay 1-4, MBLK
    # (8,8)/(2,8)/(8,4), phase-barrier s_nop 0-5.
    _LB_SCS, _LB_SC0, _LB_SC1, _LB_GSH = 0, _LB_SC_SLOTS[0], _LB_SC_SLOTS[1], _LB_G2S_SHIFT
    if (
        not glu
        and not dglu
        and ksplit == 1
        and not beta_is_one
        and not out_fp16
        and k_real is None
        and n_tail == 0
        and BLOCK_M == 256
        and BLOCK_N == 256
        and not coop
        and not taccw
        and bool(_CSTORE)
    ):
        if rank_seed == 0 and mn == (8192, 8192) and K in (8192, 10240):
            _LB_SCS = 1
        elif _RANK_CST and rank_seed == 16 and mn in ((8192, 10240), (8192, 8192)) and K == 8192:
            # The in-asm rank-fold forwards (qkv N = 10240, proj N = 8192) run the same loop:
            # qkv_fwd_lora -2.3 us, proj_fwd_lora -3 us (same A/B, bitwise-equal, 0/20 repeats differ).
            _LB_SCS = 1
    _RANK_FUSED = bool(rank_seed) and ksplit == 1 and not beta_is_one and n_tail == 0 and not _RANK_CST
    _RMASK = rank_mask_keep is not None
    # The training dgrads (whole 256 tiles, M = N = 8192) fold the masked rank term inside the
    # asm block's last k-block (_RMC: call_mxfp4_wholeloop_rmask), riding its folded C store.
    _RMC = bool(_RMASK and _RANK_CST and mn == (8192, 8192) and K in (8192, 10240) and ksplit == 1)
    assert not _RMASK or (rank_seed == 16 and ((_RANK_FUSED and _l_taccw) or _RMC) and not out_fp16), (
        "the masked rank fold runs on the TACCW fused fold or the in-peel fold"
    )
    if _RMC:
        _rank_tag = _RMASK_CST_TAG
        # Its fold leaves no post-loop work, so a 2-tile walk (with the asm's ~{m0} clobber)
        # measured qkv -2 us, proj flat (3 alternating driver pairs, 0/12 repeats differ).
        _TPW = _RMASK_TPW if _NTILE % _RMASK_TPW == 0 else 1
    # Masked-only copy of the LoRA-base K-loop gate above (that one needs `not taccw and
    # _CSTORE`): the training dgrads (M = N = 8192, K = 8192 / 10240) run the same loop as
    # the plain dgrad, so they take the same scale-prefetch slots and g2s shift.
    if (
        _RMASK
        and ksplit == 1
        and k_real is None
        and n_tail == 0
        and BLOCK_M == 256
        and BLOCK_N == 256
        and not coop
        and mn == (8192, 8192)
        and K in (8192, 10240)
    ):
        _LB_SCS = 1
    N_TILES_BH = LDS_BN_HALF // 32  # 4: wave_n covers 64 N-cols/slice
    assert not glu or (glu_i > 0 and not beta_is_one and ksplit == 1 and not coop and not taccw)
    assert not glu or (mn is not None and mn[1] == glu_i), "glu needs mn=(M, I)"
    assert not (glu and dglu)
    assert not dglu or (glu_i > 0 and not beta_is_one and ksplit == 1 and not coop and not taccw)
    assert not dglu or (mn is not None and mn[1] == glu_i), "dglu needs mn=(M, I)"
    assert not glu_act_quant or (glu and _CSTORE and N_TILES_A % 2 == 0 and N_TILES_BH == 4), (
        "StoreCSwiGLUQuant needs in-loop l1 store, even n_tiles_a, n_tiles_b==4"
    )
    assert not dglu_act_quant or (dglu and N_TILES_A % 2 == 0 and N_TILES_BH == 4 and glu_i % 32 == 0), (
        "StoreCdSwiGLUQuadQuant needs dglu, even n_tiles_a, n_tiles_b==4, I%32==0"
    )
    assert not (epi_row_sr or epi_col_sr) or glu_act_quant or dglu_act_quant
    # B's g2s permutes source columns so a lane's n-fragments land adjacent and pack into dwordx2.
    # beta=1 keeps the interleave of the build it shadows: its epilogue then reads C back one
    # vector per row, and the packed scale layout stays independent of beta.
    _BILV = (
        N_TILES_BH
        if _CSTORE
        or (
            beta_is_one
            and BLOCK_N // 64 == _MXFP4_PACK_ILV
            and _mxfp4_cstore_on(
                out_fp16=out_fp16, beta_is_one=False, ki=KI, half_k=_HALF_K, coop=coop, taccw=taccw
            )
        )
        else 0
    )
    _HALF_N = (not glu) and (not dglu) and (0 < n_tail <= LDS_BN_HALF)

    LDS_ROW_STRIDE = BPR
    a_lds_size = BLOCK_M * LDS_ROW_STRIDE  # 256 rows
    bh_lds_size = LDS_BN_HALF * LDS_ROW_STRIDE  # 128 rows per B half

    _ROWS_PER_STEP = 64 // (BPR // 16) * (256 // 64)  # n_waves = 256//64 = 4
    N_LDS_STEPS_A = BLOCK_M // _ROWS_PER_STEP
    N_LDS_STEPS_BH = LDS_BN_HALF // _ROWS_PER_STEP
    _ROWSPLIT = _MXFP4_ROWSPLIT and K2A == K2B and (K2A % 128 == 64) and not coop
    _SK = 64 if _ROWSPLIT else 0
    _NOBUF = 3 if _ROWSPLIT else 2
    _A_SLOT = (BLOCK_M // 2) * LDS_ROW_STRIDE
    _B_SLOT = (LDS_BN_HALF // 2) * LDS_ROW_STRIDE
    NSA_H = N_LDS_STEPS_A // 2  # g2s steps per parity region
    NSB_H = N_LDS_STEPS_BH // 2

    # Wave-major g2s needs each step's gmem offsets to pre-subtract the LDS immediate, so
    # the step's lowest source row must already be that far into the operand. B's ilv
    # permutation makes that a real bound, and a short row pitch can break it for one step
    # alone, so each stream takes the widest M0 window its own rows can pay for instead of
    # the whole fill dropping back to one `s_add_u32 m0` per step.
    _GWSTEP = (64 // (BPR // 16)) * BPR  # LDS bytes one wave writes per g2s step
    _GSTREAM = ((N_LDS_STEPS_A, 0, K2A), (N_LDS_STEPS_BH, _BILV, K2B))
    _GIMM = _GWSTEP if ((_MXFP4_G2S_IMM & 2) and not _ROWSPLIT and 4096 % _GWSTEP == 0) else 0
    _GKSV = KSTEP if (_MXFP4_G2S_IMM & 1) else 0  # k-block soffset stride, known here

    def _g2s_grp(n_steps, ilv, k2):
        """Steps this stream can share one M0 write over: the window has to stay inside the
        12-bit immediate (the buf skew rides the same field) and inside every step's source
        headroom. 1 = an M0 write per step, which is always legal (its immediate is 0)."""
        for _g in range(min(n_steps, 4096 // _GIMM), 1, -1):
            if (_g - 1) * _GIMM + _GKSV <= 4095 and all(
                fp4_g2s_min_row(n_steps, 64 // (BPR // 16), 4, _r, ilv, True) * k2
                >= g2s_lds_imm(_r, _GIMM, _g)
                for _r in range(n_steps)
            ):
                return _g
        return 1

    _GGRP = tuple(_g2s_grp(*_s) for _s in _GSTREAM) if _GIMM else (1, 1)

    _PRELL = const_expr(2)  # operand buffers prefilled (k=0..PRELL-1)
    # glu silu fold (see call_mxfp4_wholeloop's ``silu_l``): only the act-quant build, only
    # silu without a clamp, and only with the folded interleaved l1 store.
    # fc1 (M 8192, 2I 57344, K 8192), graph replay, interleaved vs off: 3 gate units, 1 line
    # per MFMA, 4 chains -0.35..-0.63%; 1 unit 0%, 2 units -0.2..-0.6%, 4 units -0.5%,
    # 5 units -0.3%; 2 lines per MFMA or 8 units (4 lines) neutral to +0.8%.
    # No N-boundary tile either (I % 128 == 0): a half-N peel body would skip gate units the
    # epilogue then takes as already done.
    _SILU_PEEL = bool(
        glu_act_quant
        and _CSTORE
        and _BILV
        and epi_activation == "silu"
        and epi_clamp_limit is None
        and glu_i % 128 == 0
    )
    _SILU_U = (_GLU_RO_SILU_U if (glu_row_only and _GLU_RO_TACC) else 3) if _SILU_PEEL else 0
    _SILU_R = 1
    _SILU_C = 4
    # Hand the k=1 A slot to the asm prologue: the tile's first s_waitcnt then covers a
    # third less LDS fill, and that burst is device-wide and sits ahead of the first MFMA.
    # The parity-split prologue owns its ring fill and keeps its schedule.
    _APRE = not _ROWSPLIT
    _NSCBUF = const_expr(2)
    K128 = const_expr(K // 128)
    _SCBUF = 4 * 4 * (BLOCK_K // 128) * 64  # n_waves * groups * n_sub * 64 dwords
    _SCW = const_expr(4 * N_SUB * 64)  # dwords per wave-region per scale buffer

    # dglu quant epilogue: the transpose gets a region of its own and a wave_m group
    # holds back all four of its col-wise bands (_DGLU_COB) so col-out leaves as whole
    # 64 B requests. The staging runs from the dead A pool through BL, BR and the scale
    # pool -- every operand pool is dead once the mainloop drains (one tile per WG) --
    # plus a tail on the last scale pool.
    _DGLU_SEP = bool(dglu_act_quant) and not _ROWSPLIT
    _DGLU_RO = bool(dglu_row_only)
    # A closure scalar (so in the JIT key), not the module global the blob reads.
    _RO_G2S_NP = _DGLU_RO_G2S_SHIFT_NP if _DGLU_RO else 0
    # Row-only: swap the MFMA operands (acc = C^T); the epilogue's dact staging follows.
    _RO_TACC = bool(_DGLU_RO and _DGLU_RO_TACC)
    _RO_SC = _DGLU_RO_SC_SLOTS if _DGLU_RO else None
    _RO_LPIN = _DGLU_RO_LPIN if _DGLU_RO else None
    _l_tacc = _l_tacc or _RO_TACC
    _RO_ADV = 1 if (_DGLU_RO and _DGLU_RO_ADV_PRE) else 0
    _RO_SNAKE = _DGLU_RO_SNAKE if _DGLU_RO else 0
    assert not _DGLU_RO or _DGLU_SEP, "the row-only dglu epilogue needs the separate-staging build"
    _dglu_tag = (
        (_DGLU_RO_TAG if _DGLU_RO else _DGLU_EPI_TAG) if dglu else ""
    )  # cache-key salt for the dglu epilogue classes
    if _DGLU_RO:
        # the row-only K-loop knobs ride the salt too (the emitter's source and tuple closure
        # values are not in the dglu build's key)
        _dglu_tag = (
            _dglu_tag + f"|tacc {int(_RO_TACC)}|sc {_RO_SC}|lpin {_RO_LPIN}|adv {_RO_ADV}|snake {_RO_SNAKE}"
        )
        if _RO_PLOOP:
            _dglu_tag = (
                _dglu_tag
                + f"|ploop {_TPW}"
                + (f"|krev2 {_KREV_MODE}" if _KREV_MODE else "")
                + ("|rosnake" if _RO_SNAKE_MAP else "")
            )
    _glu_tag = (
        (
            _GLU_RO_TAG
            + repr((_GLU_RO_KL, _GLU_RO_SILU_U, _GLU_RO_TACC, _GLU_RO_MEPI, _GLU_RO_LPIN, _GLU_RO_SC_SLOTS))
            if glu_row_only
            else _GLU_EPI_TAG
        )
        if glu_act_quant
        else ""
    )  # the same for the glu epilogue classes
    _GLU_RO = bool(glu_row_only) and bool(glu_act_quant)
    # Big plain shapes only (MLP fc1 dgrad / fc2 fwd); every other build is unchanged.
    _BIGP = _BIG_PIN_LOOP and bool(
        mn is not None
        and tuple(mn) == (8192, 8192)
        and K in (57344, 28672)
        and k_real in (None, K)
        and not (glu or glu_act_quant or dglu or dglu_act_quant)
        and not rank_seed
        and ksplit == 1
        and not coop
        and block_n == 256
        and block_m == 256
        and _TPW == 1
    )
    # cache-key salt for the big-shape K-loop, and for every build's whole-loop emitter
    _big_tag = (_BIG_WL_TAG if _BIGP else "") + "|" + _WL_SRC_TAG + (f"|lb {_LB_LPIN}" if _LB_SCS else "")
    # glu-quant: stage the epilogue in the scale pool, which VGPR-direct scales leave unused
    # and no wave's peel reads, so the pre-epilogue barrier goes.
    _GLU_SCST = bool(glu_act_quant) and not _ROWSPLIT and not coop
    # A next tile's fill would land in BR/SC under this staging: one tile per WG only.
    assert not _DGLU_SEP or _TPW == 1 or _RO_PLOOP, "the dglu epilogue staging spans every operand pool"
    _DGLU_PAD_Q = 4
    # Pad between the two wave_m groups' col-out staging, so the tile flush's reads of
    # a feature's group-0 and group-1 bands land on disjoint banks.
    _DGLU_CO_GPAD = 32
    _DGLU_COB = 4 if (N_TILES_A // 2) % 4 == 0 else DGLU_CO_BANDS
    _DGLU_EPI_BYTES = 0
    _DGLU_POOLS = 0
    if _DGLU_SEP and _DGLU_RO:
        _DGLU_POOLS = NABUF * a_lds_size + 2 * NBB * bh_lds_size + _NSCBUF * _SCBUF * 4
        _need = (
            2 * DGLU_BAND_ROWS * (2 * N_TILES_BH * 16 + _DGLU_PAD_Q)
            + _DgluQuadQuantEpi.gp_words_needed()
            + 128
            + _DgluQuadQuantEpi.rs_words_needed()
            + _DgluRowOnlyEpi.ro_words_needed()
        ) * 4
        _DGLU_EPI_BYTES = max(0, ceildiv(_need - _DGLU_POOLS, 16) * 16)
    elif _DGLU_SEP:
        _DGLU_POOLS = NABUF * a_lds_size + 2 * NBB * bh_lds_size + _NSCBUF * _SCBUF * 4
        _need = (
            2
            * (
                DGLU_BAND_ROWS * (2 * N_TILES_BH * 16 + _DGLU_PAD_Q)
                + _DgluQuantStore.col_words_per_group()
                + MXFP4DualQuantStoreDglu.co_words_per_group(_DGLU_COB)
                + _DGLU_CO_GPAD
            )
            * 4
            + (_DgluQuadQuantEpi.gp_words_needed() + 128 + _DgluQuadQuantEpi.rs_words_needed()) * 4
        )
        _DGLU_EPI_BYTES = max(0, ceildiv(_need - _DGLU_POOLS, 16) * 16)

    if _ROWSPLIT:
        # The parity regions fill the CU's LDS, so the scale pool goes -- it is dead under VGPR-direct scales.
        _anns = {"A_e": fx.Array[fx.Float8E4M3FN, NABUF * _A_SLOT, 16]}
        _anns["A_o"] = fx.Array[fx.Float8E4M3FN, _NOBUF * _A_SLOT, 16]
        for _h in ("BL", "BR"):
            _anns[f"{_h}_e"] = fx.Array[fx.Float8E4M3FN, NBB * _B_SLOT, 16]
            _anns[f"{_h}_o"] = fx.Array[fx.Float8E4M3FN, _NOBUF * _B_SLOT, 16]
    else:
        _anns = {f"A_lds{i}": fx.Array[fx.Float8E4M3FN, a_lds_size, 16] for i in range_constexpr(NABUF)}
        for _b in range_constexpr(NBB):
            _anns[f"BL_lds{_b}"] = fx.Array[fx.Float8E4M3FN, bh_lds_size, 16]
        for _b in range_constexpr(NBB):
            _anns[f"BR_lds{_b}"] = fx.Array[fx.Float8E4M3FN, bh_lds_size, 16]
        for _b in range_constexpr(_NSCBUF):
            _tail = _DGLU_EPI_BYTES // 4 if _b == _NSCBUF - 1 else 0
            _anns[f"SC_lds{_b}"] = fx.Array[fx.Int32, _SCBUF + _tail, 16]
    SharedStorageFp4_4w = fx.struct(type("SharedStorageFp4_4w", (), {"__annotations__": _anns}))

    def _kernel_body(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        ACT: fx.Tensor,
        PROBS: fx.Tensor,
        GRAD_PROBS,
        AQ_OUT,
        AQ_SC,
        AQ_TOUT,
        AQ_TSC,
        aq_col_rows,
        sr_seed,
        srb,
    ):
        F8_IR_t = fx.Float8E4M3FN.ir_type
        lds = fx.SharedAllocator().allocate(SharedStorageFp4_4w).peek()
        if const_expr(_ROWSPLIT):  # [even region, odd region] instead of a per-k-block pool
            A_buf = [lds.A_e, lds.A_o]
            BL_buf = [lds.BL_e, lds.BL_o]
            BR_buf = [lds.BR_e, lds.BR_o]
        else:
            A_buf = [getattr(lds, f"A_lds{i}") for i in range_constexpr(NABUF)]
            BL_buf = [getattr(lds, f"BL_lds{i}") for i in range_constexpr(NBB)]
            BR_buf = [getattr(lds, f"BR_lds{i}") for i in range_constexpr(NBB)]

        _cm = fx.Int32(mn[0]) if const_expr(mn is not None) else c_m
        _cn = fx.Int32(mn[1]) if const_expr(mn is not None) else c_n
        lane_id = umod(fx.thread_idx.x, 64)
        wave_id = udiv(fx.thread_idx.x, 64)
        wave_m = udiv(wave_id, 2)
        wave_n = umod(wave_id, 2)
        # ── Tile-INDEPENDENT setup (hoisted out of the per-tile body; every value
        # below depends only on the fixed LDS buffers / wave id / whole-tensor
        # resources, NOT block_m/n) ──
        mfma = MfmaScaleFp4(N_TILES_A, N_TILES_BH, packed=True, wlv=wlv, elgk=elgk, coop=coop, tacc=_l_tacc)

        # Both offset builders stride by their K//2 argument, so they get the ALLOCATED width, one stream per parity.
        if const_expr(_ROWSPLIT):
            gl_a_e = fp4_g2s_offsets_split(lane_id, wave_id, K2A * 2, NSA_H, 0, 0)
            gl_a_o = fp4_g2s_offsets_split(lane_id, wave_id, K2A * 2, NSA_H, 1, _SK)
            gl_a_o0 = fp4_g2s_offsets_split(lane_id, wave_id, K2A * 2, NSA_H, 1, -_SK)
            gl_b_e = fp4_g2s_offsets_split(lane_id, wave_id, K2B * 2, NSB_H, 0, 0, ilv=_BILV)
            gl_b_o = fp4_g2s_offsets_split(lane_id, wave_id, K2B * 2, NSB_H, 1, _SK, ilv=_BILV)
            gl_b_o0 = fp4_g2s_offsets_split(lane_id, wave_id, K2B * 2, NSB_H, 1, -_SK, ilv=_BILV)
            gl_off_a, gl_off_b = gl_a_e + gl_a_o, gl_b_e + gl_b_o
        else:
            gl_off_a = fp4_g2s_offsets(
                lane_id,
                wave_id,
                K2A * 2,
                N_LDS_STEPS_A,
                BPR,
                swizzle=swizzle,
                lds_step=_GIMM,
                lds_grp=_GGRP[0],
            )
            gl_off_b = fp4_g2s_offsets(
                lane_id,
                wave_id,
                K2B * 2,
                N_LDS_STEPS_BH,
                BPR,
                swizzle=swizzle,
                ilv=_BILV,
                lds_step=_GIMM,
                lds_grp=_GGRP[1],
            )
        # Operand SRDs/loaders are rebased per-tile (_bind): the tile's row/col base exceeds int32 for large M*K/N*K.
        _ld: dict = {}

        def _bind(bm, bn):
            a_base_e = arith.index_cast(T.index, bm * fx.Int32(BLOCK_M)) * arith.index(K2A)
            if const_expr(glu):
                # B is gate||up [2I, K]. Rebase to this tile's 128 gate columns so
                # BL is offset 0 and BR is a residual I rows (the matching up band).
                b_base_e = arith.index_cast(T.index, bn * fx.Int32(_NCB)) * arith.index(K2B)
                b_nrec = arith.index_cast(T.index, fx.Int32(2) * _cn) * arith.index(K2B) - b_base_e
            else:
                b_base_e = arith.index_cast(T.index, bn * fx.Int32(BLOCK_N)) * arith.index(K2B)
                b_nrec = (
                    arith.index_cast(T.index, _cn) - arith.index_cast(T.index, bn * fx.Int32(BLOCK_N))
                ) * arith.index(K2B)
            a_nrec = (
                arith.index_cast(T.index, _cm) - arith.index_cast(T.index, bm * fx.Int32(BLOCK_M))
            ) * arith.index(K2A)
            gA, _ld["rsrc_a"] = make_fp8_rebased_tensor_and_srd(A, F8_IR_t, a_base_e, a_nrec)
            gB, _ld["rsrc_b"] = make_fp8_rebased_tensor_and_srd(B_T, F8_IR_t, b_base_e, b_nrec)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
            if const_expr(_ROWSPLIT):
                _ld["a_g2s"] = [G2SLoader(a_div, g, NSA_H, F8_IR_t, wave_id) for g in (gl_a_e, gl_a_o0)]
                _ld["bl_g2s"] = [G2SLoader(b_div, g, NSB_H, F8_IR_t, wave_id) for g in (gl_b_e, gl_b_o0)]
                _ld["br_g2s"] = [G2SLoader(b_div, g, NSB_H, F8_IR_t, wave_id) for g in (gl_b_e, gl_b_o0)]
                return
            _ga = dict(lds_step=_GIMM, lds_grp=_GGRP[0])
            _gb = dict(lds_step=_GIMM, lds_grp=_GGRP[1])
            _ld["a_g2s"] = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id, **_ga)
            _ld["bl_g2s"] = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_BH, F8_IR_t, wave_id, **_gb)
            _ld["br_g2s"] = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_BH, F8_IR_t, wave_id, **_gb)

        if const_expr(_ROWSPLIT):
            a_s2r = S2RLoaderFp4Split(wave_m, N_TILES_A, BLOCK_M, 0, 1)
            b_s2r = S2RLoaderFp4Split(wave_n, N_TILES_BH, LDS_BN_HALF, 0, 1, ilv=_BILV)
        else:
            a_s2r = S2RLoaderFp4(wave_m, N_TILES_A, LDS_ROW_STRIDE, swizzle=swizzle)
            b_s2r = S2RLoaderFp4(wave_n, N_TILES_BH, LDS_ROW_STRIDE, swizzle=swizzle)

        # The extent must be the PRESHUFFLE's group grid, not the loader's, or a mid-group tail reads another group's scales.
        _qm = n_pids[0] * 256 if n_pids else ceildiv_pow2(c_m, 256) * 256
        _qn = n_pids[1] * 256 if n_pids else ceildiv_pow2(c_n, 256) * 256
        sa_s2r = ScaleS2RPacked(A_scale, _qm, K, 4)
        sb_s2r = ScaleS2RPacked(B_scale, _qn, K, 4)
        # bf16/fp16 output: only the f32->out_ty cast in the store differs. Both the narrow
        # scalar store (generic ``.to``) and the wide TACCW store serve either dtype.
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16
        if const_expr(glu):
            _col_safe = glu_i % _NCB == 0
            _glu_kw = dict(
                col_safe=_col_safe,
                ilv=_BILV,
                band_drop=(not _col_safe) and (glu_i % 64 == 0),
                cst=_CSTORE,
                act_aux=2,
                activation=epi_activation,
                clamp_limit=epi_clamp_limit,
            )
            _glu_args = (
                None,
                None,
                C,
                C if const_expr(glu_act_quant) else ACT,
                PROBS,
                _cm,
                glu_i,
                mfma.idx,
                N_TILES_A,
                N_TILES_BH,
                _out_ty,
            )
            if const_expr(glu_act_quant):
                _ = _glu_tag
                _q = (_GluRowOnlyStore if const_expr(_GLU_RO) else _GluQuantStore)(
                    AQ_OUT,
                    AQ_SC,
                    AQ_TOUT,
                    AQ_TSC,
                    _cm,
                    glu_i,
                    ceildiv(glu_i, 128) * 128,
                    aq_col_rows,
                    fx.recast_iter(fx.Int32, (lds.SC_lds0 if const_expr(_GLU_SCST) else BL_buf[0]).ptr),
                    wave_id,
                    lane_id,
                    srb,
                    row_sr=epi_row_sr,
                    col_sr=epi_col_sr,
                    sr_seed=sr_seed,
                )
                if const_expr(_GLU_SCST):
                    # waves 0/1 stage in SC_lds0, waves 2/3 in SC_lds1 (word offsets from SC_lds0)
                    assert 2 * LDS_WORDS_PER_WAVE <= _SCBUF, "two waves' act staging per scale pool"
                    _sc0 = fx.Int32(fx.ptrtoint(lds.SC_lds0.ptr))
                    _scd = (fx.Int32(fx.ptrtoint(lds.SC_lds1.ptr)) - _sc0) // fx.Int32(4)
                    _q.wave_off = fx.Int32(
                        arith.select(
                            wave_id < fx.Int32(2),
                            _raw(wave_id * fx.Int32(_geh.LDS_WORDS_PER_WAVE)),
                            _raw(_scd + (wave_id - fx.Int32(2)) * fx.Int32(_geh.LDS_WORDS_PER_WAVE)),
                        )
                    )
                assert 4 * LDS_WORDS_PER_WAVE * 4 <= NBB * bh_lds_size
                store_c = (
                    _GluRowOnlyTEpi
                    if const_expr(_GLU_ROT)
                    else (_GluRowOnlyMEpi if const_expr(_GLU_ROM) else _GluQuantEpi)
                )(*_glu_args, quant_store=_q, **_glu_kw)
                assert not _GLU_ROT or not store_c.lane_drop, "the C^T l1 store has no lane drop"
                store_c.pre_silu = _SILU_U  # A sub-tiles whose gate the peel already silu'd
            else:
                store_c = StoreCSwiGLU(*_glu_args, **_glu_kw)
        elif const_expr(dglu):
            _ = ACT
            _ = _dglu_tag
            _pid0 = fx.block_idx.x
            _bm0, _bn0 = grouped_xcd_pid(
                _pid0,
                c_m,
                c_n,
                BLOCK_M,
                _NCB,
                group_m=group_m,
                num_xcds=num_xcds,
                group_n=group_n,
                n_pids=n_pids,
            )
            _dglu_pad = (_DGLU_PAD_Q if _DGLU_SEP else 0) if dglu_act_quant else 4
            _row_stride = 2 * N_TILES_BH * 16 + _dglu_pad
            _epi_buf = A_buf[0] if const_expr(_DGLU_SEP) else BL_buf[0]
            _dglu_args = (
                C,
                C,
                PROBS,
                GRAD_PROBS,
                _bn0,
                _cm,
                _cm,
                glu_i,
                mfma.idx,
                N_TILES_A,
                N_TILES_BH,
                _out_ty,
                _epi_buf,
                wave_id,
            )
            _dglu_kw = dict(
                row_pad=_dglu_pad,
                col_safe=(glu_i % BLOCK_N == 0),
                store_aux=2,
                activation=epi_activation,
                clamp_limit=epi_clamp_limit,
            )
            if const_expr(dglu_act_quant):
                _sep_kw = {}
                if const_expr(_DGLU_SEP):
                    _band_w = 2 * DGLU_BAND_ROWS * _row_stride
                    _cw = _DgluQuantStore.col_words_per_group()
                    _sep_kw = dict(
                        col_words=fx.Int32(_band_w) + wave_m * fx.Int32(_cw),
                        co_words=fx.Int32(_band_w + 2 * _cw)
                        + wave_m
                        * fx.Int32(MXFP4DualQuantStoreDglu.co_words_per_group(_DGLU_COB) + _DGLU_CO_GPAD),
                        co_bands=_DGLU_COB,
                    )
                _q = _DgluQuantStore(
                    AQ_OUT,
                    AQ_SC,
                    AQ_TOUT,
                    AQ_TSC,
                    _cm,
                    glu_i,
                    ceildiv(2 * glu_i, 128) * 128,
                    aq_col_rows,
                    fx.Int32(fx.ptrtoint(_epi_buf.ptr)),
                    wave_m * fx.Int32(DGLU_BAND_ROWS * _row_stride),
                    _row_stride,
                    lane_id,
                    wave_n,
                    srb,
                    row_sr=epi_row_sr,
                    col_sr=epi_col_sr,
                    sr_seed=sr_seed,
                    **_sep_kw,
                )
                if const_expr(_DGLU_RO):
                    # Row-only: the dact band, then the grad_probs partials and row scales.
                    store_c = _DgluRowOnlyEpi(*_dglu_args, quant_store=_q, **_dglu_kw)
                    store_c.tacc = _RO_TACC
                    store_c.rows_full = bool(mn is not None and mn[0] % BLOCK_M == 0 and ksplit == 1)
                    store_c.gp_words = 2 * DGLU_BAND_ROWS * _row_stride
                elif const_expr(_DGLU_SEP):
                    # Wave-local read-back: needs the transpose in a region of its own.
                    store_c = _DgluQuadQuantEpi(*_dglu_args, quant_store=_q, **_dglu_kw)
                    store_c.rows_full = bool(mn is not None and mn[0] % BLOCK_M == 0 and ksplit == 1)
                    store_c.gp_words = 2 * DGLU_BAND_ROWS * _row_stride + 2 * (
                        _DgluQuantStore.col_words_per_group()
                        + MXFP4DualQuantStoreDglu.co_words_per_group(_DGLU_COB)
                        + _DGLU_CO_GPAD
                    )
                    _q.co_group_stride = MXFP4DualQuantStoreDglu.co_words_per_group(_DGLU_COB) + _DGLU_CO_GPAD
                else:
                    store_c = StoreCdSwiGLUQuadQuant(*_dglu_args, quant_store=_q, **_dglu_kw)
            else:
                raise AssertionError("dense dglu without act quant is not wired")
            if const_expr(_DGLU_SEP):
                # The band runs A -> BL -> BR -> SC (declaration order, each 16 B sized).
                assert store_c.lds_bytes() <= _DGLU_POOLS + _DGLU_EPI_BYTES
            else:
                assert store_c.lds_bytes() <= NBB * bh_lds_size
        else:
            _ = ACT
            _ = PROBS
            store_c = StoreCPlain(
                C,
                # Split-K partials land in a [ksplit*M, N] workspace (row band split*M); the
                # rows only bound the SRD, so they widen to the whole workspace.
                _cm if const_expr(ksplit == 1) else _cm * fx.Int32(ksplit),
                _cn,
                mfma.idx,
                N_TILES_A,
                N_TILES_BH,
                _out_ty,
                ilv=_BILV,
                beta_is_one=beta_is_one,
                store_aux=_CST_AUX,
            )

        wave_m_off = wave_m * (N_TILES_A * 16)  # 0 or 128
        wave_n_off = wave_n * (N_TILES_BH * 16)  # 0 or 64
        SC_buf = [] if _ROWSPLIT else [getattr(lds, f"SC_lds{b}") for b in range_constexpr(_NSCBUF)]

        # LDS read/g2s-dest bases + scale resources: all derived from the fixed LDS
        # buffers / wave id, so identical for every output tile -> compute once.
        def _gbase(buf, slot=0, wstride=1024):
            v = fx.Int32(fx.ptrtoint(buf.ptr)) + fx.Int32(wave_id) * fx.Int32(wstride) + fx.Int32(slot)
            return rocdl.readfirstlane(T.i32, v)

        b_even6 = None
        a_od6 = bl_od6 = br_od6 = qu_a6 = qu_b6 = None
        if const_expr(_ROWSPLIT):

            def _b_bases(bufs, b):
                if const_expr(bool(_BILV)):
                    p = [b_s2r.f_base_ilv(bufs[0], bufs[1], b, s) for s in range_constexpr(N_SUB)]
                    return [x[1] for x in p], [x[0] for x in p]
                return [b_s2r.f_base(bufs[0], bufs[1], b, s) for s in range_constexpr(N_SUB)], None

            a_base6 = [
                [a_s2r.f_base(A_buf[0], A_buf[1], b, s) for s in range_constexpr(N_SUB)]
                for b in range_constexpr(NABUF)
            ]
            _bl = [_b_bases(BL_buf, b) for b in range_constexpr(NBB)]
            _br = [_b_bases(BR_buf, b) for b in range_constexpr(NBB)]
            bl_base6 = [x[0] for x in _bl]
            br_base6 = [x[0] for x in _br]
            if const_expr(bool(_BILV)):
                b_even6 = ([x[1] for x in _bl], [x[1] for x in _br])
            abase6 = [_gbase(A_buf[0], b * _A_SLOT) for b in range_constexpr(NABUF)]
            blbase6 = [_gbase(BL_buf[0], b * _B_SLOT) for b in range_constexpr(NBB)]
            brbase6 = [_gbase(BR_buf[0], b * _B_SLOT) for b in range_constexpr(NBB)]
            a_od6 = [_gbase(A_buf[1], j * _A_SLOT) for j in range_constexpr(_NOBUF)]
            bl_od6 = [_gbase(BL_buf[1], j * _B_SLOT) for j in range_constexpr(_NOBUF)]
            br_od6 = [_gbase(BR_buf[1], j * _B_SLOT) for j in range_constexpr(_NOBUF)]
            qu_a6, qu_b6 = a_s2r.q_unit(), b_s2r.q_unit()
        else:
            a_base6 = [
                [a_s2r.base_addr(A_buf[b], s) for s in range_constexpr(N_SUB)] for b in range_constexpr(NABUF)
            ]
            bl_base6 = [
                [b_s2r.base_addr(BL_buf[b], s) for s in range_constexpr(N_SUB)] for b in range_constexpr(NBB)
            ]
            br_base6 = [
                [b_s2r.base_addr(BR_buf[b], s) for s in range_constexpr(N_SUB)] for b in range_constexpr(NBB)
            ]
            # Wave-major: a wave owns one contiguous run of the buffer, and buf1's g2s adds a
            # whole k-block in its immediate, so its LDS base comes in that much lower.
            _gws = (_GIMM * N_LDS_STEPS_A, _GIMM * N_LDS_STEPS_BH) if _GIMM else (1024, 1024)
            _gsk = _GKSV if _GIMM else 0
            abase6 = [_gbase(A_buf[b], slot=-b * _gsk, wstride=_gws[0]) for b in range_constexpr(NABUF)]
            blbase6 = [_gbase(BL_buf[b], slot=-b * _gsk, wstride=_gws[1]) for b in range_constexpr(NBB)]
            brbase6 = [_gbase(BR_buf[b], slot=-b * _gsk, wstride=_gws[1]) for b in range_constexpr(NBB)]
        gl_a6 = [fx.Int32(o) for o in gl_off_a]
        gl_b6 = [fx.Int32(o) for o in gl_off_b]
        scv6 = fx.Int32(0x7F7F7F7F)
        _scrb_lane = lane_id
        if const_expr(_ROWSPLIT):  # scale pool dropped: the VGPR-direct path never reads it
            sc_rb6 = [fx.Int32(0) for _b in range_constexpr(_NSCBUF)]
            sc_gb6 = [fx.Int32(0) for _b in range_constexpr(_NSCBUF)]
        else:
            sc_rb6 = [
                fx.ptrtoint(
                    fx.add_offset(
                        SC_buf[b].ptr, fx.make_int_tuple(fx.Int32(wave_id) * fx.Int32(_SCW) + _scrb_lane)
                    )
                )
                for b in range_constexpr(_NSCBUF)
            ]
            sc_gb6 = [
                rocdl.readfirstlane(
                    T.i32,
                    fx.Int32(
                        fx.ptrtoint(
                            fx.add_offset(
                                SC_buf[b].ptr, fx.make_int_tuple(fx.Int32(wave_id) * fx.Int32(_SCW))
                            )
                        )
                    ),
                )
                for b in range_constexpr(_NSCBUF)
            ]
        _scrsa_v = sa_s2r.rsrc
        _scrsb_v = sb_s2r.rsrc
        sc_voff6 = lane_id * fx.Int32(8 * N_SUB)

        _SCSLOT = const_expr(4 * 64 * 4)  # 1024 B per LDS scale slot
        if const_expr(coop):
            # scalar wave_id so the cond is SCC (not VCC) -> arith.select on the two
            # SGPR rsrc descriptors lowers to s_cselect -> result stays in SGPR (a
            # buffer rsrc MUST be scalar; a VGPR rsrc is an invalid buffer operand).
            _wid_s = rocdl.readfirstlane(T.i32, wave_id)
            _w_lt2 = _wid_s < fx.Int32(2)
            coop_rsa = arith.select(_w_lt2, _scrsa_v, _scrsb_v)
            sc_gb6 = [
                rocdl.readfirstlane(
                    T.i32,
                    fx.Int32(
                        fx.ptrtoint(
                            fx.add_offset(
                                SC_buf[b].ptr,
                                fx.make_int_tuple(fx.Int32(wave_id) * fx.Int32(_SCSLOT // 4)),
                            )
                        )
                    ),
                )
                for b in range_constexpr(_NSCBUF)
            ]
            sc_rb6 = [
                fx.ptrtoint(
                    fx.add_offset(
                        SC_buf[0].ptr,
                        fx.make_int_tuple(_slot * fx.Int32(_SCSLOT // 4) + lane_id * fx.Int32(4)),
                    )
                )
                for _slot in (wave_m, fx.Int32(2) + wave_n)
            ]
        else:
            coop_rsa = _scrsa_v

        # Columns one packed B scale group covers (A's rows are _SCGA, the same rule on M).
        _SCGB = N_TILES_BH * 16

        def _scsoff(base, extra, gspan=64):
            grp = udiv(base + fx.Int32(extra), gspan)
            return rocdl.readfirstlane(
                T.i32, (grp * fx.Int32(K128) + fx.Int32(_PRELL * N_SUB)) * fx.Int32(256)
            )

        # ── Per-tile closures (block_m/block_n -> offsets; fill; compute; store) ──
        def _offs(_pid):
            if const_expr(_RO_SNAKE_MAP):
                # WG b on XCD x = b % 8, CU slot w = b // 8, round t: XCD x owns rows
                # 8 * (x % 4) .. +8 and columns 56 * (x // 4) .. +56 (the (4, 56, 8) map's
                # region); round t covers row group rg, column group cg (4 x 8 tiles) on a snake.
                _b = umod(_pid, 256)
                _t = udiv(_pid, 256)
                _x = umod(_b, 8)
                _w = udiv(_b, 8)
                _cg = udiv(_t, 2)
                _rg = umod(_t + _cg, 2)
                bm = umod(_x, 4) * fx.Int32(8) + _rg * fx.Int32(4) + umod(_w, 4)
                bn = udiv(_x, 4) * fx.Int32(56) + _cg * fx.Int32(8) + udiv(_w, 4)
            else:
                bm, bn = _offs_map(_pid)
            return _offs_rest(bm, bn)

        def _offs_map(_pid):
            return grouped_xcd_pid(
                _pid,
                c_m,
                c_n,
                BLOCK_M,
                _NCB,
                group_m=group_m,
                num_xcds=num_xcds,
                group_n=group_n,
                n_pids=n_pids,
            )

        def _offs_rest(bm, bn):
            _bind(bm, bn)  # rebase the operand SRDs/loaders on this tile's A/B base (int64)
            a_off = fx.Int32(0)  # tile A row / B col bases folded into the SRDs; only br's
            bl_off = fx.Int32(0)  # LDS-half column shift survives as an int32-safe residual.
            # glu: R pool is the up band at +I, not the next 128 output columns.
            br_off = fx.Int32(_RSHIFT * K2B)
            sa_b = fx.Int32(bm * BLOCK_M + wave_m_off)
            # Packed-scale coordinates stay in the 256-wide layout; the glu
            # preshuffle lays each up band where the R pool already looks.
            sbl_b = fx.Int32(bn * BLOCK_N + wave_n_off)
            sbr_b = fx.Int32(bn * BLOCK_N + LDS_BN_HALF + wave_n_off)
            return (bm, bn, a_off, bl_off, br_off, sa_b, sbl_b, sbr_b)

        def _fill(o):
            _, _, a_off, bl_off, br_off, _, _, _ = o
            if const_expr(_ROWSPLIT):
                # The odd ring fills its whole depth; the extra slot is the landing pad its in-place refill needs.
                for _rg, _nsl in ((0, _PRELL - 1), (1, _NOBUF - 1)):
                    for _pp in range_constexpr(0, _nsl):
                        _ld["a_g2s"][_rg].load(
                            A_buf[_rg], a_off + _pp * KSTEP, base_off=fx.Int32(_pp * _A_SLOT)
                        )
                for _rg, _nsl in ((0, _PRELL - 1), (1, _NOBUF - 1)):
                    for _pp in range_constexpr(0, _nsl):
                        _ld["bl_g2s"][_rg].load(
                            BL_buf[_rg], bl_off + _pp * KSTEP, base_off=fx.Int32(_pp * _B_SLOT)
                        )
                        _ld["br_g2s"][_rg].load(
                            BR_buf[_rg], br_off + _pp * KSTEP, base_off=fx.Int32(_pp * _B_SLOT)
                        )
                return
            for _pp in range_constexpr(0, 1 if _APRE else _PRELL):
                if const_expr(KI > _pp):
                    _ld["a_g2s"].load(A_buf[_pp], a_off + _pp * KSTEP)
            for _pp in range_constexpr(0, _PRELL - 1):
                if const_expr(KI > _pp):
                    _ld["bl_g2s"].load(BL_buf[_pp], bl_off + _pp * KSTEP)
                    _ld["br_g2s"].load(BR_buf[_pp], br_off + _pp * KSTEP)

        def _compute(o, _split=None, rank=None):
            _, _, a_off, bl_off, br_off, sa_b, sbl_b, sbr_b = o
            accL = [mfma.zero_value] * (N_TILES_A * N_TILES_BH)
            accR = [mfma.zero_value] * (N_TILES_A * N_TILES_BH)
            soff6_a = rocdl.readfirstlane(T.i32, a_off + fx.Int32(_PRELL * KSTEP))
            soff6_bl = rocdl.readfirstlane(T.i32, bl_off + fx.Int32(_PRELL * KSTEP))
            soff6_br = rocdl.readfirstlane(T.i32, br_off + fx.Int32(_PRELL * KSTEP))
            # VGPR-direct scale soffsets: A-group0 (_soa) and B (_sob) per the wave's
            # region-group id; A-group1 (+64 rows) and BR keep the packed-group soffset.
            _sc1 = _scsoff(sa_b, _SCGA, _SCGA)
            _sc3 = _scsoff(sbr_b, 0, _SCGB)
            _wia = udiv(sa_b, 2 * _SCGA)
            _wib = udiv(sbl_b, BLOCK_N) * fx.Int32(2) + udiv(umod(sbl_b, BLOCK_N), _SCGB)
            _soa = rocdl.readfirstlane(T.i32, _wia * fx.Int32(K128) * fx.Int32(512))
            _sob = rocdl.readfirstlane(T.i32, _wib * fx.Int32(K128) * fx.Int32(512))
            sc_soff06 = [_soa, _sc1, _sob, _sc3]
            _sc_rsa_arg = _scrsa_v
            if const_expr(coop):
                # per-wave group soffset: waves 0/1 -> A region (2*bm + wave_id),
                # waves 2/3 -> B region (2*bn + (wave_id-2)). The g2s reads ONE group
                # at this soffset; the in-asm coop path uses sc_soff0[0] only.
                bm_t, bn_t = o[0], o[1]
                _coop_reg = arith.select(
                    wave_id < fx.Int32(2),
                    fx.Int32(2) * bm_t + wave_id,
                    fx.Int32(2) * bn_t + (wave_id - fx.Int32(2)),
                )
                _coop_soff = rocdl.readfirstlane(T.i32, _coop_reg * fx.Int32(K128) * fx.Int32(512))
                sc_soff06 = [_coop_soff, _sc1, _sob, _sc3]
                _sc_rsa_arg = coop_rsa
            if const_expr(ksplit > 1):
                # The packed scale region is full-K contiguous, so a split starts KI blocks in.
                _scsh = rocdl.readfirstlane(T.i32, _split * fx.Int32(_SC_SPLIT_STEP))
                sc_soff06 = [rocdl.readfirstlane(T.i32, _x + _scsh) for _x in sc_soff06]
            _hn = None
            if const_expr(_HALF_N):
                _last_n = fx.Int32(n_pids[1] - 1) if n_pids else ceildiv_pow2(c_n, BLOCK_N) - fx.Int32(1)
                _hn = rocdl.readfirstlane(T.i32, arith.select(o[1] == _last_n, fx.Int32(1), fx.Int32(0)))
            _cst = None
            if const_expr(_CSTORE):
                if const_expr(glu):
                    # Up band rides its own SRD (I*2 overflows the store immediate).
                    _cbg = _cbase(o)
                    _cst = store_c.fused_operands(*_cbg)
                    if const_expr(_GLU_ROT):
                        # acc = C^T, transposed through LDS into cst_wide's layout: row lane/8,
                        # columns 8*(lane%8)..+7 of the wave's band; its second store adds 8 rows
                        _vot = (_cbg[1] + (store_c.lane_id % 8) * fx.Int32(8)) * fx.Int32(2) + (
                            store_c.lane_id // 8
                        ) * (store_c.c_cols * fx.Int32(2))
                        _cst = (_cst[0], _cst[1], _vot, _cst[3])
                else:
                    _nvc = _cn if const_expr(n_partial) else None
                    _cb = _cbase(o, _split)
                    _cst = store_c.fused_operands(*_cb, n_valid=_nvc)
                    if const_expr(_BIGT):
                        # acc = C^T: cst_wide's transposed layout -- row lane/8, columns
                        # 8*(lane%8)..+7; its second store adds 8 rows
                        _rbv = store_c.c_cols * fx.Int32(2)
                        _vot = (_cb[1] + (store_c.lane_id % 8) * fx.Int32(8)) * fx.Int32(2) + (
                            store_c.lane_id // 8
                        ) * _rbv
                        _cst = (_cst[0], _cst[1], _vot, _cst[3])
            _ = _big_tag
            _krev = None
            if const_expr(_KREV_MODE):
                # Reverse pair order: pair j covers k-blocks (KI-2-2j, KI-1-2j). The g2s soffsets
                # start at k-block KI-4 (fwd 2) and step -2 blocks; the k=1 pre-fill lands KI-1.
                # Scales: soffset sits 3 blocks below phase A's target (fwd: at it), phase A
                # reads at voff + 3 steps, phase B at voff (fwd: +1 step).
                _d = _krev_dir[0]
                _sgn = fx.Int32(1) - fx.Int32(2) * _d
                _scst = 64 * 2 * N_SUB * 4
                soff6_a = rocdl.readfirstlane(T.i32, soff6_a + _d * fx.Int32((KI - 6) * KSTEP))
                soff6_bl = rocdl.readfirstlane(T.i32, soff6_bl + _d * fx.Int32((KI - 6) * KSTEP))
                soff6_br = rocdl.readfirstlane(T.i32, soff6_br + _d * fx.Int32((KI - 6) * KSTEP))
                sc_soff06 = list(sc_soff06)
                for _g in (0, 2):
                    sc_soff06[_g] = rocdl.readfirstlane(
                        T.i32, sc_soff06[_g] + _d * fx.Int32((KI - 5) * _scst)
                    )
                _kadv = rocdl.readfirstlane(T.i32, _sgn * fx.Int32(2 * KSTEP))
                _scadv = rocdl.readfirstlane(T.i32, _sgn * fx.Int32(2 * _scst))
                _krev = (
                    _kadv,
                    _kadv,
                    _scadv,
                    sc_voff6 + (fx.Int32(1) - _d) * fx.Int32(_scst),
                    # peel: fwd soffset -1 block (odd voff +1), rev +3 (odd voff +0)
                    rocdl.readfirstlane(T.i32, fx.Int32(4 * _scst) * _d - fx.Int32(_scst)),
                )
                _scv_a = sc_voff6 + _d * fx.Int32(3 * _scst)
            else:
                _scv_a = sc_voff6
            _wl_fn = mfma.call_mxfp4_wholeloop
            _wl_kw = {}
            if const_expr(_RMC):  # Masked LoRA dgrad fold: the masked in-peel fold's emitter
                _wl_fn = mfma.call_mxfp4_wholeloop_rmask
                _wl_kw = {
                    "rmask": _rmask_ops(o),
                    "rmask_keep": float(rank_mask_keep),
                    "rmask_rowb": int(mn[1]) * 2,
                }
            return _wl_fn(
                a_base6,
                bl_base6,
                br_base6,
                a_s2r.tile_stride,
                b_s2r.tile_stride,
                abase6,
                blbase6,
                brbase6,
                gl_a6,
                gl_b6,
                _ld["rsrc_a"],
                _ld["rsrc_b"],
                fx.Int32(KSTEP),
                scv6,
                accL,
                accR,
                N_SUB,
                N_LDS_STEPS_A,
                N_LDS_STEPS_BH,
                fx.Int32((KI // 2) * 2),
                soff6_a,
                soff6_bl,
                soff6_br,
                sc_rb6,
                sc_gb6,
                _sc_rsa_arg,
                _scrsb_v,
                _scv_a,
                sc_soff06,
                ki=KI,
                half_k=_HALF_K,
                half_n=_hn,
                sc_buf_stride=(_SCBUF * 4),
                cst=_cst,
                cst_gap=0 if glu else LDS_BN_HALF * 2,
                cst_ilv=_BILV if _CSTORE else 0,
                cst_nt=_CSTNT,  # cached C would evict A/B lines the next tiles read
                split=(a_od6, bl_od6, br_od6, qu_a6, qu_b6) if const_expr(_ROWSPLIT) else None,
                b_base_even=b_even6,
                apre=_APRE,
                g2s_step=_GIMM,
                g2s_grp=_GGRP,
                kstep_val=_GKSV,
                # Mirrors the store below: the accumulators are read back after the loop
                # exactly when a GLU epilogue runs or there is no fused store.
                acc_dead=bool(_CSTORE) and not glu,
                # This builder's watermarks were set with the k=1 fill left in flight.
                k1_watermark=True,
                # The dense GEMM, and the native glu / dglu row-only builds (same A, BL, BR g2s
                # list; glu row-only 1.4661-1.4700 vs 1.4878 ms, bitwise); the other fused GLU /
                # dGLU builds (mlp_fp4) read another B pool and keep the full drain.
                defer_b_drain=not (glu or dglu) or _GLU_ROM or _DGLU_RO,
                # The rank fold reads and re-writes the accumulators in compiler code right
                # after the blob, so nothing the blob issued may still be landing.
                tail_drain=_RANK_FUSED,
                rank=rank,
                # Measured: with compiler-zeroed tied accumulators (the non-folded path) the
                # fused rank build -- and the stock TACCW twin, unseeded -- wrote one wrong
                # 16-row block in ~3-6% of calls (base GEMM values off, not the rank term);
                # stock's own rank build did not. Pinned ZACC accumulators: 0 in 1,000 calls.
                # dglu-quant pins too: the peeled head's src2 = 0 drops the 256-AGPR clear from
                # every tile's prologue (fc2 dgrad, graph replay: 0.954 vs 0.960 ms on the full peel).
                acc_pin=_RANK_FUSED or (bool(dglu_act_quant) and not _CSTORE and not _ROWSPLIT),
                silu_l=_SILU_U,
                silu_rate=_SILU_R,
                silu_chains=_SILU_C,
                # No g2s past K's end in the last pair (fc2 dgrad: 0.9587 vs 0.9624 ms).
                # masked LoRA dgrad fold: the masked dgrads peel too (proj -0.6 us).
                full_peel=(bool(dglu_act_quant) and not _CSTORE and not _ROWSPLIT)
                or bool(_LB_SCS and _RMASK),
                sc_slots=_ROKL[0]
                if _GLU_ROT
                else (
                    (_GLU_RO_SC_SLOTS if _GLU_ROM else _GLU_SC_SLOTS)
                    if glu
                    else (_BIG_SC_SLOTS if _BIGP else ((_LB_SC0, _LB_SC1) if const_expr(_LB_SCS) else _RO_SC))
                ),
                g2s_shift=_ROKL[1]
                if _GLU_ROT
                else (_GLU_G2S_SHIFT if glu else (_LB_GSH if const_expr(_LB_SCS) else 0)),
                g2s_shift_np=_RO_G2S_NP,
                pad_nops=_ROKL[4] if _GLU_ROT else (_GLU_PAD_NOPS if glu else 0),
                gpar=_ROKL[2] if _GLU_ROT else (_BIG_GPAR if _BIGP else 0),
                lpin=_ROKL[3]
                if _GLU_ROT
                else (
                    _BIG_LPIN
                    if _BIGP
                    else (_GLU_RO_LPIN if _GLU_ROM else (_LB_LPIN if _LB_SCS else _RO_LPIN))
                ),
                adv_pre=bool(_RO_ADV),
                snake=_RO_SNAKE,
                tacc_lds=_tl_addrs() if const_expr(_GLU_ROT) else None,
                **({"krev": _krev} if _krev is not None else {}),
                **_wl_kw,
            )

        def _tl_addrs():
            # l1 transpose staging (C^T row-only build): 16 rows x 144 B per wave in the scale pool,
            # which VGPR-direct scales leave unused -- waves 0/1 in SC_lds0, 2/3 in SC_lds1.
            _sc0 = fx.Int32(fx.ptrtoint(lds.SC_lds0.ptr))
            _sc1 = fx.Int32(fx.ptrtoint(lds.SC_lds1.ptr))
            _wb = fx.Int32(
                arith.select(
                    wave_id < fx.Int32(2),
                    _raw(_sc0 + wave_id * fx.Int32(2304)),
                    _raw(_sc1 + (wave_id - fx.Int32(2)) * fx.Int32(2304)),
                )
            )
            _wa = _wb + (lane_id % 16) * fx.Int32(144) + (lane_id // 16) * fx.Int32(32)
            _ra = _wb + (lane_id // 8) * fx.Int32(144) + (lane_id % 8) * fx.Int32(16)
            return (_wa, _ra)

        def _cbase(o, _split=None):
            bm, bn = o[0], o[1]
            base_row = bm * BLOCK_M + wave_m_off
            if const_expr(ksplit > 1):
                base_row = base_row + _split * c_m  # this split's workspace row band
            if const_expr(glu):
                return (base_row, bn * fx.Int32(_NCB) + wave_n_off)
            return (base_row, bn * BLOCK_N + wave_n_off, bn * BLOCK_N + LDS_BN_HALF + wave_n_off)

        def _store(o, accL, accR, _split=None):
            if const_expr(glu):
                base_row, base_col_l = _cbase(o)
                if const_expr(_GLU_ROM):
                    _prs = store_c.load_probs(base_row)
                    store_c.store_rows_m(accL, accR, base_row, base_col_l, _cm, _prs)
                    return
                if const_expr(_GLU_ROT):
                    _prs = store_c.load_probs_t(base_row)
                    store_c.store_rows_t(accL, accR, base_row, base_col_l, _cm, _prs)
                    return
                if const_expr(glu_act_quant):
                    # probs first, then (BL staging only) one LDS-only barrier: the peel issued
                    # no g2s, so nothing DMA-writes LDS any more, and draining vmcnt here would
                    # only serialise the in-loop l1 stores' drain ahead of the probs latency.
                    # Staged in the scale pool, a wave's region is its own and no wave's peel
                    # reads it, so no barrier at all.
                    _prs = store_c.load_probs(base_row)
                    if const_expr(not _GLU_SCST):
                        _lds_barrier()
                    store_c.store_pair_quant(accL, accR, base_row, base_col_l, base_row, _cm, prs=_prs)
                    return
                store_c.store_pair(accL, accR, base_row, base_col_l)
                return
            base_row, base_col_l, base_col_r = _cbase(o, _split)
            if const_expr(dglu):
                _lds_barrier(vmcnt=0)
                _lds_barrier(vmcnt=0)
                store_c.store_pair_quant(accL, accR, base_row, base_col_l, base_col_r, base_row, _cm)
                return
            _nv = _cn if const_expr(n_partial) else None
            if const_expr(_l_taccw):
                store_c.store_tacc_wide(accL, base_row, base_col_l, n_valid=_nv)
                store_c.store_tacc_wide(accR, base_row, base_col_r, n_valid=_nv)
                return
            store_c.store(accL, base_row, base_col_l, n_valid=_nv)
            store_c.store(accR, base_row, base_col_r, n_valid=_nv)

        def _rank_prefetch(o, _split=None, drain=True):
            """load this tile's
            rank_a/rank_b fragments BEFORE `_fill`/`_compute` run -- i.e. before the K-loop's
            opaque inline-asm block -- instead of after it. round-04's repeated-same-kernel
            probe measured intermittent corruption (same compiled kernel, same data, ~1-in-3
            to ~1-in-2 launches) when these loads sat right after that asm block, and neither
            a bare vmcnt(0), a memory-clobbered vmcnt(0), a full vmcnt(0)+lgkmcnt(0)+s_barrier
            drain (x1 or x2), nor 8x s_nop 15 pipeline-settling pad removed it -- see
            `_rank_consume` for the measured-ineffective mitigations kept as comments there.
            Addressing reuses `_cbase`'s own base_row/base_col so it tracks the store exactly.
            """
            _R = const_expr(rank_seed)
            assert _R == 16, "operand load below is hardcoded to 4 lane-groups x 4 R-values"
            # Built fresh per tile, not hoisted above the persistent loop: round-04 measured that
            # hoisting these so they stay live across multiple (_TPW) K-loop asm invocations turns
            # the rare (~2%) residual hazard into a deterministic, 100%-reproducible one (proj,
            # consistent ~2.09M/67.1M mismatches, 26.88 dB) -- the opaque asm block does not appear
            # to leave registers safe to hold a value live across more than one of its invocations.
            base_row, base_col_l, base_col_r = _cbase(o, _split)
            ra_rs = buffer_ops.create_buffer_resource(ACT, max_size=True)
            rb_rs = buffer_ops.create_buffer_resource(PROBS, max_size=True)
            lm = umod(lane_id, 16)  # MFMA operand row-select (A: hs row; B: lora_b row)
            lk = udiv(lane_id, 16) * fx.Int32(4)  # this lane's 4-wide slice of the R=16 axis

            def _ld4(rs, row):
                off = row * fx.Int32(_R) + lk
                v = buffer_ops.buffer_load(rs, off, vec_width=4, dtype=fx.BFloat16.ir_type)
                # v_mfma_*bf16_1k's A/B operands are declared i16x4 at the dialect binding
                # (unlike the plain, non-"_1k" bf16 MFMA, which takes the bf16 vector as-is).
                return _raw(Vec(v).bitcast(fx.Int16))

            # rank_b is [R, N] (lora_a), so a fragment's four
            # R-values are four rows apart; four bf16 loads per fragment, 8 fragments a tile.
            if const_expr(_RMASK):

                def _ld4t(rs, col):
                    vals = [
                        fx.BFloat16(
                            buffer_ops.buffer_load(
                                rs,
                                (lk + fx.Int32(i)) * store_c.c_cols + col,
                                vec_width=1,
                                dtype=fx.BFloat16.ir_type,
                            )
                        )
                        for i in range_constexpr(4)
                    ]
                    return _raw(Vec.from_elements(vals, fx.BFloat16).bitcast(fx.Int16))

                _ldb = _ld4t
            else:
                _ldb = _ld4
            bf_l = [_ldb(rb_rs, base_col_l + fx.Int32(tj * 16) + lm) for tj in range_constexpr(N_TILES_BH)]
            bf_r = [_ldb(rb_rs, base_col_r + fx.Int32(tj * 16) + lm) for tj in range_constexpr(N_TILES_BH)]
            a_all = [_ld4(ra_rs, base_row + fx.Int32(ti * 16) + lm) for ti in range_constexpr(N_TILES_A)]
            if const_expr(drain):
                _lds_barrier(vmcnt=0)
            return a_all, bf_l, bf_r

        def _rmask_ops(o):
            """Masked LoRA dgrad fold: the in-peel masked fold's (mask SRD, the wave's mask
            soffset -- row base_row, byte base_col_l / 8 -- and its LDS staging base)."""
            base_row, base_col_l, _ = _cbase(o)
            mk_rs = buffer_ops.create_buffer_resource(GRAD_PROBS, max_size=True)
            _mrow = fx.Int32(mn[1] // 8)
            return (
                mk_rs,
                rocdl.readfirstlane(T.i32, base_row * _mrow + base_col_l // fx.Int32(8)),
                rocdl.readfirstlane(T.i32, _rmask_wb()),
            )

        def _rank_frags_ilv(o):
            """_RANK_CST: this tile's rank_a / rank_b MFMA operand fragments, in the order the
            asm block's in-peel fold reads them (A: N_TILES_A row blocks, then B L/R x
            N_TILES_BH). The folded store packs a lane's N sub-blocks into adjacent columns
            (StoreCPlain._col under ilv), so B sub-block tj's row-select lane lm is output
            column ilv*lm + tj, not tj*16 + lm."""
            _RB = const_expr(rank_seed * 2)  # bytes per rank_a / rank_b row
            assert rank_seed == 16 and N_TILES_A * 16 * _RB <= 4096 + 16 * _RB
            base_row, base_col_l, base_col_r = _cbase(o)
            ra_rs = buffer_ops.create_buffer_resource(ACT, max_size=True)
            rb_rs = buffer_ops.create_buffer_resource(PROBS, max_size=True)
            assert _BILV == 4  # the asm's per-lane B offset is lm * 4 rows * 32 B
            if const_expr(_RMC):
                # Masked LoRA dgrad fold: rank_b is [R, N] (lora_a): the half's column base in bytes
                return (
                    ra_rs,
                    rb_rs,
                    rocdl.readfirstlane(T.i32, base_row * fx.Int32(_RB)),
                    rocdl.readfirstlane(T.i32, base_col_l * fx.Int32(2)),
                    rocdl.readfirstlane(T.i32, base_col_r * fx.Int32(2)),
                )
            # A row block ti: row base_row + 16 ti + lane%16 (16 ti rides the immediate);
            # B sub-block tj: row base_col + ilv*(lane%16) + tj (tj rides the immediate).
            return (
                ra_rs,
                rb_rs,
                rocdl.readfirstlane(T.i32, base_row * fx.Int32(_RB)),
                rocdl.readfirstlane(T.i32, base_col_l * fx.Int32(_RB)),
                rocdl.readfirstlane(T.i32, base_col_r * fx.Int32(_RB)),
            )

        def _rank_consume(accL, accR, _pref):
            """fold the prefetched LoRA rank-16 adapter product into
            this GEMM's own accumulator, reproducing production's rounding order
            bf16(bf16(base)+rank) bit-for-bit. r3's B1-as-built seeded the pre-loop fp32
            accumulator instead, which computes bf16(base_fp32+rank) -- one rounding instead
            of two, -2.74 dB SNR against the production reference. The fix rounds AFTER the
            loop: narrow each 4-wide accumulator fragment to bf16 and back (the exact
            narrowing `StoreCPlain` would apply at store time), then run ONE
            v_mfma_f32_16x16x16bf16_1k per 16x16 sub-block with that rounded fragment as the
            MFMA's own accumulate-into operand -- the add is the MFMA's, not a separate VALU
            pass -- and let the store right after this apply production's second (and only
            other) rounding, same as an unseeded call. Only reached when rank_seed forced
            _CSTORE off above, so accL/accR are the real per-lane accumulators `StoreCPlain`
            would otherwise consume directly, not the folded store's dead return
            (acc_dead=True).

            The sub-block MFMA *input* operand layout (row = lane % 16, four consecutive rank
            columns at 4 * (lane // 16)) is the standard v_mfma_*bf16_1k operand map and is
            unrelated to the *accumulator* layout `_store_rowaddr` uses -- the two are
            independent by the ISA, not a copy-paste of the same formula.

            Measured-ineffective mitigations tried in round-04 for the corruption this
            replaced (all on the "loads right after the opaque K-loop asm" placement, same
            compiled kernel + same data, failing on ~1-in-3 to ~1-in-2 repeated launches):
            a bare `s_waitcnt vmcnt(0)` inline-asm; the same with a `~{memory}` clobber
            (mega/fp8/prims.py's `_wait_mem` idiom); `_lds_barrier(vmcnt=0)` once and twice
            back to back (the project's own trusted full vmcnt(0)+lgkmcnt(0)+s_barrier
            drain -- `_store`'s dglu/glu_act_quant epilogues call it twice too); and 8x
            `s_nop 15` pipeline-settling pad before touching any new SGPR/VGPR. Forcing
            `_TPW` (persistent tiles-per-workgroup) to 1 also did not remove it, ruling out a
            cross-tile-within-one-workgroup interaction. `_rank_prefetch` moving the loads to
            before `_fill`/`_compute` is the next lever, isolating whether the corruption is
            specific to this placement (immediately after the opaque asm) rather than any
            property of the loads or the MFMA-consume sequence themselves."""
            acc_ty = ir.VectorType.get([4], T.f32)
            a_all, bf_l, bf_r = _pref
            # Round-04: moving the loads before _fill/_compute cut the measured corruption rate
            # from ~40-50% of launches to ~2-3% (same probe, same data, fresh compiles), but did
            # not remove it -- the remainder has a different signature (the hs==0 idempotence
            # check stays clean; only the real-data SNR occasionally drops), consistent with a
            # hazard at this consume step itself (still positioned right after the opaque K-loop
            # asm) rather than at the vmem loads. Drain here too before reading any pre-loaded
            # value back, on the chance the hazard is any post-asm register read, not only a
            # freshly-issued one.
            _lds_barrier(vmcnt=0)
            _lds_barrier(vmcnt=0)

            def _half(acc, bf):
                out = list(acc)
                for ti in range_constexpr(N_TILES_A):
                    a_i = a_all[ti]
                    for tj in range_constexpr(N_TILES_BH):
                        idx = mfma.idx(ti, tj)
                        base_v = Vec(acc[idx])
                        rounded = Vec.from_elements(
                            [base_v[i].to(fx.BFloat16).to(fx.Float32) for i in range_constexpr(4)],
                            fx.Float32,
                        )
                        # acc = C^T under TACC: D^T = lora_b . hs^T, i.e. the same MFMA with
                        # its two operands swapped (each fragment is row=lane%16, 4 R-values).
                        _s0, _s1 = (bf[tj], a_i) if const_expr(_l_tacc) else (a_i, bf[tj])
                        out[idx] = Vec(
                            rocdl.mfma_f32_16x16x16bf16_1k(acc_ty, [_s0, _s1, _raw(rounded), 0, 0, 0])
                        )
                return out

            return _half(accL, bf_l), _half(accR, bf_r)

        def _rank_store_tacc(c_frag, base_row, base_col, ti):
            """`StoreCPlain.store_tacc_wide` for one 16-row block, bf16 out, with the pack and
            the two `v_permlane16_swap` in ONE asm that carries its own wait states: the swap is
            inline asm, so the hazard pass cannot space it from the `v_cvt_pk` writes it reads
            or from the store that reads it."""
            sc = store_c
            rsrc = make_row_band_resource(sc.c_base, base_row, sc.c_rows, sc.c_cols, 2)
            rg = sc.lane_id // 16
            col_off = (rg % 2) * 16 + (rg // 2) * 8  # rg0->0 rg1->16 rg2->8 rg3->24
            lane_base_e = base_col + (sc.lane_id % 16) * sc.c_cols + col_off
            i32t = ir.IntegerType.get_signless(32)
            st = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
            for p in range_constexpr(N_TILES_BH // 2):
                tj = 2 * p
                A = Vec(c_frag[mfma.idx(ti, tj)])
                B = Vec(c_frag[mfma.idx(ti, tj + 1)])
                r = _llvm.inline_asm(
                    st,
                    [
                        _raw(A[0]),
                        _raw(A[1]),
                        _raw(A[2]),
                        _raw(A[3]),
                        _raw(B[0]),
                        _raw(B[1]),
                        _raw(B[2]),
                        _raw(B[3]),
                    ],
                    "v_cvt_pk_bf16_f32 $0, $4, $5\n"
                    "v_cvt_pk_bf16_f32 $1, $6, $7\n"
                    "v_cvt_pk_bf16_f32 $2, $8, $9\n"
                    "v_cvt_pk_bf16_f32 $3, $10, $11\n"
                    "s_nop 4\n"
                    "v_permlane16_swap_b32 $0, $2\n"
                    "v_permlane16_swap_b32 $1, $3\n"
                    "s_nop 4",
                    "=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v",
                    has_side_effects=True,
                )
                w = [_llvm.extractvalue(i32t, r, [k]) for k in range(4)]
                vec_out = Vec.from_elements(w, fx.Int32).bitcast(fx.BFloat16)
                off_e = lane_base_e + fx.Int32(tj * 16)
                buffer_ops.buffer_store(
                    vec_out,
                    rsrc,
                    (off_e + sc.c_cols * fx.Int32(ti * 16)) * 2,
                    cache_modifier=sc.store_aux,
                    offset_is_bytes=True,
                )

        def _rmask_store_blk(outL, outR, base_row, base_col_l, base_col_r, ti):
            """Masked LoRA dgrad fold: `_rank_store_tacc` for both halves of one 16-row block with
            compiler-level packs (v_cvt_pk_bf16_f32) and `rocdl.permlane16.swap`: the compiler
            sees both, so it places the swap's wait states itself and feeds the stores' register
            quads without copies."""
            sc = store_c
            rg = sc.lane_id // 16
            col_off = (rg % 2) * 16 + (rg // 2) * 8  # rg0->0 rg1->16 rg2->8 rg3->24
            lane_e = (sc.lane_id % 16) * sc.c_cols + col_off
            i32t = ir.IntegerType.get_signless(32)
            swt = ir.Type.parse("!llvm.struct<(i32, i32)>")

            def _swap(a, b):
                r = rocdl.Permlane16SwapOp(swt, _raw(a), _raw(b), False, False).res
                return _llvm.extractvalue(i32t, r, [0]), _llvm.extractvalue(i32t, r, [1])

            grp = []
            for half, frag in ((0, outL), (1, outR)):
                for p in range_constexpr(N_TILES_BH // 2):
                    tj = 2 * p
                    da = Vec(frag[mfma.idx(ti, tj)]).to(fx.BFloat16).bitcast(fx.Int32)
                    db = Vec(frag[mfma.idx(ti, tj + 1)]).to(fx.BFloat16).bitcast(fx.Int32)
                    grp.append((half, tj, da, db))
            vecs = []
            for half, tj, da, db in grp:
                v16, v18 = _swap(da[0], db[0])
                v17, v19 = _swap(da[1], db[1])
                vecs.append(Vec.from_elements([v16, v17, v18, v19], fx.Int32).bitcast(fx.BFloat16))
            rsrc = make_row_band_resource(sc.c_base, base_row, sc.c_rows, sc.c_cols, 2)
            for (half, tj, _a, _b), vec_out in zip(grp, vecs):
                bc = base_col_l if half == 0 else base_col_r
                off_e = bc + lane_e + fx.Int32(tj * 16)
                buffer_ops.buffer_store(
                    vec_out,
                    rsrc,
                    (off_e + sc.c_cols * fx.Int32(ti * 16)) * 2,
                    cache_modifier=sc.store_aux,
                    offset_is_bytes=True,
                )

        def _rmask_wb():
            """Masked LoRA dgrad fold: this wave's 4 KB of the scale pool (unused by this build's
            K-loop): waves 0/1 in SC_lds0, 2/3 in SC_lds1."""
            assert 2 * 1024 <= _SCBUF, "two waves' 4 KB C staging per scale pool"
            _sc0 = fx.Int32(fx.ptrtoint(lds.SC_lds0.ptr))
            _sc1 = fx.Int32(fx.ptrtoint(lds.SC_lds1.ptr))
            return fx.Int32(
                arith.select(
                    wave_id < fx.Int32(2),
                    _raw(_sc0 + wave_id * fx.Int32(4096)),
                    _raw(_sc1 + (wave_id - fx.Int32(2)) * fx.Int32(4096)),
                )
            )

        def _rmask_lds_wr(outL, outR, ti, wb):
            """Masked LoRA dgrad fold: pack block ti (both halves) as `_rmask_store_blk` does -- lane
            (g, r) ends with chunk 4 p + 2 (g % 2) + g // 2 (8 bf16) of row r, pair p -- and
            write the chunks into the wave's staging: row r at 256 r, half h at 128 (h ^ r % 2 ^ r // 8),
            chunk c at 16 (c ^ r % 8) (bank swizzle). Read back by `_rmask_lds_st` as whole
            128-byte row segments, eight lanes per segment."""
            sc = store_c
            i32t = ir.IntegerType.get_signless(32)
            swt = ir.Type.parse("!llvm.struct<(i32, i32)>")

            def _swap(a, b):
                r = rocdl.Permlane16SwapOp(swt, _raw(a), _raw(b), False, False).res
                return _llvm.extractvalue(i32t, r, [0]), _llvm.extractvalue(i32t, r, [1])

            r16 = sc.lane_id % 16
            rg = sc.lane_id // 16
            perm = (rg % 2) * 2 + rg // 2
            st_t = fx.PointerType.get(T.i64, 2, 8)
            grp = []
            for half, frag in ((0, outL), (1, outR)):
                for p in range_constexpr(N_TILES_BH // 2):
                    tj = 2 * p
                    da = Vec(frag[mfma.idx(ti, tj)]).to(fx.BFloat16).bitcast(fx.Int32)
                    db = Vec(frag[mfma.idx(ti, tj + 1)]).to(fx.BFloat16).bitcast(fx.Int32)
                    grp.append((half, p, da, db))
            for half, p, da, db in grp:
                v16, v18 = _swap(da[0], db[0])
                v17, v19 = _swap(da[1], db[1])
                d = Vec.from_elements([v16, v17, v18, v19], fx.Int32).bitcast(fx.Int64)
                c = perm + fx.Int32(4 * p)
                wa = (
                    wb
                    + r16 * fx.Int32(256)
                    + ((r16 % 2) ^ (r16 // 8) ^ fx.Int32(half)) * fx.Int32(128)
                    + (c ^ (r16 % 8)) * fx.Int32(16)
                )
                fx.inttoptr(st_t, wa).store(d[0])
                fx.inttoptr(st_t, wa + fx.Int32(8)).store(d[1])

        def _rmask_lds_rd(wb):
            """Masked LoRA dgrad fold: the staged block as four 16 B-per-lane vectors (half h, row
            group i): lane t holds row 8 i + t // 8, chunk t % 8."""
            sc = store_c
            rd_t = fx.PointerType.get(T.i32, 2, 16)
            t8 = sc.lane_id // 8
            c8 = sc.lane_id % 8
            out = []
            for half in range_constexpr(2):
                for i in range_constexpr(2):
                    row = t8 + fx.Int32(8 * i)
                    ra = (
                        wb
                        + row * fx.Int32(256)
                        + ((row % 2) ^ fx.Int32(i ^ half)) * fx.Int32(128)
                        + (c8 ^ t8) * fx.Int32(16)
                    )
                    out.append(Vec(fx.make_view(fx.inttoptr(rd_t, ra), fx.make_layout(4, 1)).load()))
            return out

        def _rmask_lds_st(vecs, base_row, base_col_l, base_col_r, ti):
            """Masked LoRA dgrad fold: store `_rmask_lds_rd`'s vectors: each instruction writes 8 rows
            x 128 B, eight consecutive lanes per full line."""
            sc = store_c
            rsrc = make_row_band_resource(sc.c_base, base_row, sc.c_rows, sc.c_cols, 2)
            lane_e = (sc.lane_id // 8) * sc.c_cols + (sc.lane_id % 8) * fx.Int32(8)
            k = 0
            for half in range_constexpr(2):
                bc = base_col_l if half == 0 else base_col_r
                for i in range_constexpr(2):
                    off_e = bc + lane_e + sc.c_cols * fx.Int32(ti * 16 + 8 * i)
                    buffer_ops.buffer_store(
                        vecs[k].bitcast(fx.BFloat16),
                        rsrc,
                        off_e * 2,
                        cache_modifier=sc.store_aux,
                        offset_is_bytes=True,
                    )
                    k += 1

        def _rmask_blk(o, ti):
            """Masked LoRA dgrad fold: sub-block row ti's packed keep bits, one dwordx2 per half: the
            wave's 64 L (R) columns of row 16 ti + lane % 16 are 8 bytes = bits 0..63, column
            16 tj + c in dword tj // 2, bit 16 (tj % 2) + c. Returns [L dw0, L dw1, R dw0, R dw1]."""
            base_row, base_col_l, base_col_r = _cbase(o)
            mk_rs = buffer_ops.create_buffer_resource(GRAD_PROBS, max_size=True)
            _rw = store_c.c_cols // fx.Int32(32)  # dwords per mask row
            row = (base_row + store_c.lane_id % 16) * _rw
            out = []
            for bc in (base_col_l, base_col_r):  # multiples of 64: 8-byte aligned
                # the 16-row block step rides soffset (SALU), the lane offset is per tile
                v = Vec(
                    buffer_ops.buffer_load(
                        mk_rs,
                        row + bc // fx.Int32(32),
                        vec_width=2,
                        dtype=T.i32,
                        soffset_bytes=_rw * fx.Int32(ti * 64),
                    )
                )
                out += [v[0], v[1]]
            return out

        def _rank_fold_store(o, accL, accR, _pref):
            """`_rank_consume` + `_store` interleaved one 16-row block at a time: block ti's
            eight sub-blocks (L and R) are rounded, take their rank MFMA and are stored before
            block ti+1 starts. Folding every sub-block first keeps 256 rounded values plus 256
            MFMA results live at once, which pushes the register file into scratch spills.
            Same per-element math (round, MFMA accumulate-into, store rounding) as the
            two-pass form, so the output is bit-identical to it."""
            acc_ty = ir.VectorType.get([4], T.f32)
            a_all, bf_l, bf_r = _pref
            base_row, base_col_l, base_col_r = _cbase(o)
            outL, outR = list(accL), list(accR)

            def _fold(acc_q, a_i, b_j):
                base_v = Vec(acc_q)
                rounded = Vec.from_elements(
                    [base_v[i].to(fx.BFloat16).to(fx.Float32) for i in range_constexpr(4)],
                    fx.Float32,
                )
                _s0, _s1 = (b_j, a_i) if const_expr(_l_tacc) else (a_i, b_j)
                return Vec(rocdl.mfma_f32_16x16x16bf16_1k(acc_ty, [_s0, _s1, _raw(rounded), 0, 0, 0]))

            v4f = ir.VectorType.get([4], T.f32)

            def _settle(vals):
                # XDL write -> VALU/VMEM read of the same VGPRs: this build's hazard pass leaves
                # the bf16 MFMA's result readable straight away, so the packing VALU can see a
                # stale tuple. The results pass through one tied asm carrying the wait states
                # (>= 19 covers the longest MFMA here); the tie pins it between the two.
                n = len(vals)
                st = ir.Type.parse("!llvm.struct<(" + ", ".join(["vector<4xf32>"] * n) + ")>")
                r = _llvm.inline_asm(
                    st,
                    [_raw(v) for v in vals],
                    "s_nop 7\ns_nop 7\ns_nop 7",
                    ",".join(["=v"] * n + [str(i) for i in range(n)]),
                    has_side_effects=True,
                )
                return [Vec(_llvm.extractvalue(v4f, r, [i])) for i in range(n)]

            # Masked fold, the same fp32 math as lora_fp4_frozen._k_rank_acc_q:
            # bf16(where(mask != 0, KEEP * (rank_a @ rank_b), 0) + bf16(base)). The rank product
            # takes its own zero-seeded MFMA (it is scaled and selected before the add, so it
            # cannot accumulate into the rounded base). acc = C^T under TACCW: lane l of
            # sub-block (ti, tj) holds row 16 ti + l%16, columns 16 tj + 4 (l/16) .. +3, so its
            # four keep bits are bits 16 (tj % 2) + 4 (l/16) .. +3 of the half's dword tj // 2.
            # Block ti+1's mask loads issue while ti folds.
            if const_expr(_RMASK):
                assert _l_tacc
                _keep = fx.Float32(float(rank_mask_keep))
                _zero4 = _raw(Vec.from_elements([fx.Float32(0.0) for _ in range_constexpr(4)], fx.Float32))
                _lsh = (store_c.lane_id // 16) * fx.Int32(4)

                def _rank_p(a_i, b_j):
                    return Vec(rocdl.mfma_f32_16x16x16bf16_1k(acc_ty, [b_j, a_i, _zero4, 0, 0, 0]))

                _keep4 = Vec.from_elements([_keep for _ in range_constexpr(4)], fx.Float32)

                def _comb(acc_q, p, mws, tj):
                    # Same per-element fp32 ops as the select form, fewer VALU (9.0 -> ~5.5 per
                    # element): the base is `v_cvt_pk_bf16_f32 d, 0, x` -- RNE bf16(x) in the high
                    # half over a zero low half IS the rounded value as fp32, one op, no unpack;
                    # p * KEEP and base + sel are v_pk_mul_f32 / v_pk_add_f32 (separate, never
                    # fused: the and-mask sits between them); the keep bit becomes an all-ones /
                    # zero mask (v_bfe_i32, a sign-extended 1-bit field) that ands the scaled
                    # product, so a dropped element adds +0.0, as the select did.
                    # mws is the dword already shifted right by this lane's 4 (l / 16).
                    av = Vec(acc_q)
                    base_r = Vec.from_elements(
                        [
                            _llvm.inline_asm(T.f32, [_raw(av[i])], "v_cvt_pk_bf16_f32 $0, 0, $1", "=v,v")
                            for i in range_constexpr(4)
                        ],
                        fx.Float32,
                    )
                    psi = (Vec(p) * _keep4).bitcast(fx.Int32)
                    sel = []
                    for i in range_constexpr(4):
                        k = 16 * (tj % 2) + i
                        m = (mws << (31 - k)) >> 31
                        sel.append(psi[i] & m)
                    return base_r + Vec.from_elements(sel, fx.Int32).bitcast(fx.Float32)

                def _rank_blk(t):
                    out = []
                    for tj in range_constexpr(N_TILES_BH):
                        out.append(_rank_p(a_all[t], bf_l[tj]))
                        out.append(_rank_p(a_all[t], bf_r[tj]))
                    return out

                def _tie(vals):
                    # the pipelined results only need the tie (the pad is the block in between)
                    n = len(vals)
                    st = ir.Type.parse("!llvm.struct<(" + ", ".join(["vector<4xf32>"] * n) + ")>")
                    r = _llvm.inline_asm(
                        st,
                        [_raw(v) for v in vals],
                        "",
                        ",".join(["=v"] * n + [str(i) for i in range(n)]),
                        has_side_effects=True,
                    )
                    return [Vec(_llvm.extractvalue(v4f, r, [i])) for i in range(n)]

                _pr_next = None
                _mk_all = {0: _rmask_blk(o, 0)}
                _st_wb = _rmask_wb()
            for ti in range_constexpr(N_TILES_A):
                _blk = []
                if const_expr(_RMASK):
                    _mk = [w >> _lsh for w in _mk_all.pop(ti)]
                    if const_expr(ti + 1 < N_TILES_A):
                        _mk_all[ti + 1] = _rmask_blk(o, ti + 1)
                    # Software pipeline: block ti+1's eight rank MFMAs issue here, ahead of block
                    # ti's VALU (pinned by the sched barrier), so their results are read a whole
                    # block (> 150 instructions) later and only block 0 pays the settle pad.
                    if const_expr(ti == 0):
                        _pr = _settle(_rank_blk(0))
                    else:
                        _pr = _tie(_pr_next)
                    if const_expr(ti + 1 < N_TILES_A):
                        _pr_next = _rank_blk(ti + 1)
                        rocdl.sched_barrier(0)
                    for tj in range_constexpr(N_TILES_BH):
                        idx = mfma.idx(ti, tj)
                        _blk.append(_comb(accL[idx], _pr[2 * tj], _mk[tj // 2], tj))
                        _blk.append(_comb(accR[idx], _pr[2 * tj + 1], _mk[2 + tj // 2], tj))
                else:
                    for tj in range_constexpr(N_TILES_BH):
                        idx = mfma.idx(ti, tj)
                        _blk.append(_fold(accL[idx], a_all[ti], bf_l[tj]))
                        _blk.append(_fold(accR[idx], a_all[ti], bf_r[tj]))
                    _blk = _settle(_blk)
                for tj in range_constexpr(N_TILES_BH):
                    idx = mfma.idx(ti, tj)
                    outL[idx] = _blk[2 * tj]
                    outR[idx] = _blk[2 * tj + 1]
                if const_expr(_RMASK):  # Masked LoRA dgrad fold: full-line stores through the LDS staging
                    # Block ti goes into the wave's staging and comes straight back as whole-line row
                    # runs, stored at once (deferring the stores a block measured no better).
                    # Same-process eager A/B vs the register-only `_rmask_store_blk` (16 rows x 64 B
                    # per store, 4-lane runs): qkv -0.8..-1.8 us, proj -0.3..-1.8 us; bitwise.
                    _rmask_lds_wr(outL, outR, ti, _st_wb)
                    _rmask_lds_st(_rmask_lds_rd(_st_wb), base_row, base_col_l, base_col_r, ti)
                elif const_expr(_l_taccw and not out_fp16):
                    _rank_store_tacc(outL, base_row, base_col_l, ti)
                    _rank_store_tacc(outR, base_row, base_col_r, ti)
                elif const_expr(_l_taccw):
                    store_c.store_tacc_wide(outL, base_row, base_col_l, tis=[ti])
                    store_c.store_tacc_wide(outR, base_row, base_col_r, tis=[ti])
                else:
                    store_c.store(outL, base_row, base_col_l, tis=[ti])
                    store_c.store(outR, base_row, base_col_r, tis=[ti])
                # masked LoRA dgrad fold: the masked fold lets the scheduler run block
                # ti+1's mask loads / rank MFMAs under block ti's VALU (bitwise-equal; same-process
                # eager A/B: qkv -1.85 us, proj -2.0 us).
                if const_expr(not _RMASK):
                    rocdl.sched_barrier(0)

        if const_expr(ksplit > 1):
            # grid = tiles * ksplit, bid -> (tile, split): each WG computes one K/ksplit partial
            # of its tile, starting _AB_SPLIT_STEP operand bytes per split into the rows.
            _bid = fx.block_idx.x
            _ntile = (
                n_pids[0] * n_pids[1] if n_pids else ceildiv_pow2(c_m, BLOCK_M) * ceildiv_pow2(c_n, BLOCK_N)
            )
            _split = udiv(_bid, _ntile)
            bm, bn, a_off, bl_off, br_off, sa_b, sbl_b, sbr_b = _offs(umod(_bid, _ntile))
            _sh = _split * fx.Int32(_AB_SPLIT_STEP)
            o = (bm, bn, a_off + _sh, bl_off + _sh, br_off + _sh, sa_b, sbl_b, sbr_b)
            _fill(o)
            accL, accR = _compute(o, _split)
            if const_expr(not _CSTORE):
                _store(o, accL, accR, _split)
        else:
            # Persistent tile loop: one WG walks _TPW tiles, paying launch/teardown once per _TPW.
            # The stride is the grid, not 1, so a dispatch round's tiles stay in one swizzle band:
            # the band is what lets the WGs co-resident on an XCD share one B tile out of L2, and
            # that concurrent sharing prices above the sequential reuse a per-WG walk would buy
            # (a post-remap-consecutive walk widens the live n band by _TPW and costs 2.7-4.0%).
            _pid0 = fx.block_idx.x
            if const_expr(_RO_PLOOP):
                # Runtime walk: WG b takes tiles b, b + G, b + 2G, ... (G = grid), the same tile
                # set per dispatch round as the one-WG-per-tile grid, one code copy.
                from flydsl._mlir.dialects import scf as _scf

                _ixt = ir.IndexType.get()
                _lp = _scf.ForOp(
                    arith.constant(0, type=_ixt),
                    arith.constant(_TPW, type=_ixt),
                    arith.constant(1, type=_ixt),
                )
                with ir.InsertionPoint(_lp.body):
                    _it = fx.Int32(arith.index_cast(T.i32, _lp.induction_variable))
                    o = _offs(_pid0 + _it * fx.Int32(_NTILE // _TPW))
                    if const_expr(_KREV_MODE):
                        _krev_dir[0] = umod(_it, 2) if const_expr(_KREV_MODE == 2) else fx.Int32(0)
                        _ksh = _krev_dir[0] * fx.Int32((KI - 2) * KSTEP)  # k=0 slot: block KI-2
                        _fill(o[:2] + (o[2] + _ksh, o[3] + _ksh, o[4] + _ksh) + o[5:])
                    else:
                        _fill(o)
                    accL, accR = _compute(o)
                    _store(o, accL, accR)
                    _lds_barrier()  # the next fill overwrites the pools this tile's epilogue staged in
                    _scf.YieldOp([])
            for _t in range_constexpr(0, 0 if _RO_PLOOP else _TPW):
                if const_expr(_t > 0):
                    _lds_barrier()  # the next fill overwrites the ring the last tile just read
                    _pid0 = _pid0 + fx.Int32(_NTILE // _TPW)
                o = _offs(_pid0)
                if const_expr(rank_seed and not _RANK_FUSED and not _RANK_CST):
                    _rank_pref = _rank_prefetch(o)
                _rkf = None
                if const_expr(_RANK_CST):
                    _ = _rank_tag
                    _rkf = _rank_frags_ilv(o)
                _fill(o)
                accL, accR = _compute(o, rank=_rkf)
                if const_expr(_RANK_CST):
                    pass  # the asm block folded the rank term and stored the whole tile
                elif const_expr(rank_seed and _RANK_FUSED):
                    # The blob drains itself (tail_drain), so loads issued here cannot race it.
                    _rank_fold_store(o, accL, accR, _rank_prefetch(o, drain=False))
                else:
                    if const_expr(rank_seed):
                        accL, accR = _rank_consume(accL, accR, _rank_pref)
                    if const_expr(glu) or const_expr(not _CSTORE):
                        _store(o, accL, accR)

    if glu_act_quant:

        @flyc.kernel(name="kernel_gemm_4w_glu_quant", known_block_size=[256, 1, 1])
        def kernel_gemm_4w(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            PROBS: fx.Tensor,
            AQ_OUT: fx.Tensor,
            AQ_SC: fx.Tensor,
            AQ_TOUT: fx.Tensor,
            AQ_TSC: fx.Tensor,
            aq_col_rows: fx.Int32,
            sr_seed: fx.Int32,
            scale_rounding_bias: fx.Int32,
        ):
            _kernel_body(
                A,
                B_T,
                C,
                A_scale,
                B_scale,
                c_m,
                c_n,
                C,
                PROBS,
                None,
                AQ_OUT,
                AQ_SC,
                AQ_TOUT,
                AQ_TSC,
                aq_col_rows,
                sr_seed,
                scale_rounding_bias,
            )

    elif dglu_act_quant:

        @flyc.kernel(name="kernel_gemm_4w_dglu_quant", known_block_size=[256, 1, 1])
        def kernel_gemm_4w(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            PROBS: fx.Tensor,
            GRAD_PROBS: fx.Tensor,
            AQ_OUT: fx.Tensor,
            AQ_SC: fx.Tensor,
            AQ_TOUT: fx.Tensor,
            AQ_TSC: fx.Tensor,
            aq_col_rows: fx.Int32,
            sr_seed: fx.Int32,
            scale_rounding_bias: fx.Int32,
        ):
            _kernel_body(
                A,
                B_T,
                C,
                A_scale,
                B_scale,
                c_m,
                c_n,
                C,
                PROBS,
                GRAD_PROBS,
                AQ_OUT,
                AQ_SC,
                AQ_TOUT,
                AQ_TSC,
                aq_col_rows,
                sr_seed,
                scale_rounding_bias,
            )

    elif rank_mask_keep is not None:  # + the packed mask ---

        @flyc.kernel(name="kernel_gemm_4w_rank_mask", known_block_size=[256, 1, 1])
        def kernel_gemm_4w(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            ACT: fx.Tensor,
            PROBS: fx.Tensor,
            MASK: fx.Tensor,
        ):
            _kernel_body(
                A,
                B_T,
                C,
                A_scale,
                B_scale,
                c_m,
                c_n,
                ACT,
                PROBS,
                MASK,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

    else:

        @flyc.kernel(name="kernel_gemm_4w", known_block_size=[256, 1, 1])
        def kernel_gemm_4w(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            ACT: fx.Tensor,
            PROBS: fx.Tensor,
        ):
            _kernel_body(
                A,
                B_T,
                C,
                A_scale,
                B_scale,
                c_m,
                c_n,
                ACT,
                PROBS,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

    # agpr-alloc=256 lets the backend place the 256-f32 accumulator in AGPR;
    # waves_per_eu=1 -> the full 512-VGPR file is one wave's (no spill).
    _pt = {"llvm.passthrough": [["amdgpu-agpr-alloc", "256"]]}
    gemm_value_attrs = {"rocdl.flat_work_group_size": "256,256", "rocdl.waves_per_eu": OCC, **_pt}

    # Return the BARE kernel (NOT a launch): the fused factory issues preshuffle + this GEMM from one host stub.
    # BN is the output-column step (128 under glu, 256 otherwise) so the fused stub's grid matches n_pids.
    return kernel_gemm_4w, BLOCK_M, _NCB, gemm_value_attrs, _BILV, _TPW


# ── Primus-Turbo host wrapper ────────────────────────────────────────────────

_MXFP4_LAUNCH_CACHE: dict = {}  # every _compile_mxfp4_fused argument, defaults filled in -> fused launch


def _mxfp4_nt_config(M, N, K):
    """Per-shape (group_m, group_n, num_xcds) for the BN256 path (2D N-band L2
    swizzle): wide-N (nb>=96) bands nb//8; big-K down-projections band on top (K>=28672 ->
    16 narrow aligned bands; K>=11008 -> width-4 bands); else 1D GROUP_M swizzle."""
    nb = N // 256
    num_xcds = 8
    group_m = 4
    if nb >= 96:
        group_n = nb // 8
    elif K >= 57344 and nb == 32:
        # Measured on 8192x8192x57344 (graph replay, 60 iters): (8, 4, 16) 1.295-1.298 ms
        # against the old autotune pick (4, 4, 16) 1.304-1.330; (4, 2, 16) 1.318, (8, 2, 16)
        # 1.319, (8, 8, 16) 1.312-1.323, (8, 0, 16) 1.335, (16, 4, 16) 1.335, (8, 4, 8) 1.317,
        # (8, 4, 2) 1.321, (8, 4, 16) at (wlv, elgk) = (16, 15) 1.328.
        group_m, group_n, num_xcds = 8, 4, 16
    elif K >= 28672:
        group_n = 2
        num_xcds = 16
    elif K >= 11008:
        group_n = 4
    else:
        group_n = 0
    return group_m, group_n, num_xcds


_MXFP4_L2_PER_XCD = 4 << 20  # bytes of L2 one XCD sees


def _mxfp4_l2_band(N, K):
    """Widest power-of-two N band whose fp4 B slice still fits one XCD's L2, so the band stays
    resident while its workgroups sweep M. Returns 0 (no banding) once a single N tile already
    fills L2, because a band that cannot hold two tiles buys no residency."""
    per_tile = 256 * ((K + 1) // 2)  # fp4 B bytes behind one N tile
    band = min(_MXFP4_L2_PER_XCD // max(per_tile, 1), max(N // 256, 1))
    return (1 << (band.bit_length() - 1)) if band >= 2 else 0


def _mxfp4_swizzle_candidates(M, N, K):
    """L2-swizzle configs for the timed autotune, heuristic pick first (so autotune never
    regresses below it) and the speculative ones last; the caller charges the tail a margin.
    The swizzle is a pure WG->tile bijection (correctness-invariant), so widening the sweep
    only costs compile time.

    Free tail: two group_n neighbors, the dominant L2-residency axis.
    Charged tail: the L2-sized band, which the heuristic only reaches for wide-N or big-K
    shapes, and -- where the heuristic left the physical XCD count -- a narrower interleave.
    """
    gm, gn, xcd = _mxfp4_nt_config(M, N, K)
    nb = max(N // 256, 1)
    cands = [(gm, gn, xcd)]
    charged = []

    def _add(dst, c):
        if c not in cands and c not in charged and 0 <= c[1] <= nb:
            dst.append(c)

    for gn2 in (0, gn * 2 if gn else 4):
        _add(cands, (gm, gn2, xcd))
    _add(charged, (gm, _mxfp4_l2_band(N, K), xcd))
    if xcd != 8:
        _add(charged, (gm, gn, 2))
    return cands + charged, len(cands)


# Every candidate is kept at its min over short round-robin windows. Deeper whole-loop pipes and
# speculative swizzles are charged a margin, so they have to win by more than the noise: the swizzle margin is smaller on purpose,
# since the candidate *ordering* is stable well inside this band even while the absolute times
# drift, so it is what the timing can actually resolve between two swizzles.
_MXFP4_WL_MARGIN = 1.02
_MXFP4_SWZ_MARGIN = 1.005
_GEMM_MXFP4 = Op("gemm_mxfp4", compile=_ONCE)
# (taccw, coop) epilogue twins raced against the plain winner. Their wins are small but real and
# stack -- stable mechanism swaps, unlike the pipe depth -- so the reps go up for a tight min and
# a 0.5% margin suffices (a noise-equal twin costs nothing). Each must match the winner's output.
_MXFP4_TWINS = ((True, False), (False, True), (True, True))
_MXFP4_TWIN_RACE = Race.interleaved(16, 20, warmup=5, palindrome=False, margin=0.995, check="match")


def _pick_mxfp4(key, M, N, K, prepacked, launch_of, ops, out, beta_is_one):
    """The beta=0 Entry for this call, ``launch_of(cfg)`` building a config's launch. Its config
    (group_m, group_n, num_xcds, wlv, elgk, taccw, coop): a quick timed sweep over
    ``_mxfp4_swizzle_candidates`` x whole-loop depth on the real operands, then the epilogue twins
    against its winner. Untuned it is the static heuristic at the default pipe depth, twins off.

    The swizzle only remaps which workgroup computes which output tile, so every candidate is
    bit-identical -- we are purely chasing L2 residency / tail balance. Prepacked scales skip the
    twins: the launch pins them off, since they would change the packed B-scale layout. Tuning
    launches dozens of times, which a beta=1 build would fold into the caller's buffer, so under
    beta=1 the race runs this beta=0 build into a zeroed scratch instead of ``out``."""
    base = (*_mxfp4_nt_config(M, N, K), 10, 9, False, False)

    _wl_opts = ((10, 9), (16, 15)) if K >= 8192 else ((10, 9),)
    _swz, _n_free = _mxfp4_swizzle_candidates(M, N, K)
    _free_swz = set(_swz[:_n_free])
    cands = [(gm, gn, xcd, wlv, elgk, False, False) for wlv, elgk in _wl_opts for gm, gn, xcd in _swz]

    def charge(cfg):
        c = _MXFP4_WL_MARGIN if cfg[3:5] != (10, 9) else 1.0
        return c * _MXFP4_SWZ_MARGIN if cfg[:3] not in _free_swz else c

    def build(cfg):
        return _ONCE.scratch(launch_of(cfg), args[0])

    def probe():
        c = torch.zeros_like(out) if beta_is_one else out
        args.append(_mxfp4_args(ops, c, prepacked))
        return [Point(args[0], c)]

    args = []
    steps = [Refine(lambda _prev: cands, Race.interleaved(8, 20, warmup=5, palindrome=False, charge=charge))]
    if not prepacked:
        steps.append(
            Refine(lambda prev: [prev] + [(*prev[:5], tw, cp) for tw, cp in _MXFP4_TWINS], _MXFP4_TWIN_RACE)
        )
    res = _GEMM_MXFP4.pick(key, staged(*steps, base=base), probe=Synthetic(probe), build=build)
    return Entry(res.config, launch_of(res.config), tuned=res.tuned)


_MXFP4_NCU: list = []  # device CU count, read once (a per-launch query costs host time)


def _mxfp4_ncu():
    """Device CU count, read once: a per-launch device query costs host time."""
    if not _MXFP4_NCU:
        _MXFP4_NCU.append(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    return _MXFP4_NCU[0]


def _mxfp4_mn_specialise(M, N, block_n=256, block_m=256):
    """Host-known ``(M, N)`` for the compile-time tile decode, or None to keep it runtime.
    Folding the decode deletes per-tile scalar work, so it only pays where a CU runs several
    tiles; at one dispatch round the decode already hides behind the launch ramp. A tile extent
    that is not a power of two has no runtime form at all -- the decode's divides are shifts."""
    if block_n != 256 or block_m != 256:
        return (M, N)
    return (M, N) if ceildiv(M, 256) * ceildiv(N, 256) > _mxfp4_ncu() else None


# The one alternative N tile width. 256 is the arithmetic-intensity optimum and stays the
# default everywhere; 192 exists only to turn a grid whose dispatch rounds end ragged into one
# that fills them, and pays a quarter of the tile's area for it.
_MXFP4_BLOCK_N_ALT = 192
# What the narrow tile also gives up, in k-blocks of its own tile: `_CSTORE` needs
# ``BLOCK_N // 64 == _MXFP4_PACK_ILV``, so a 192 tile cannot fold its C store into the peel
# and pays it exposed. That is a per-TILE epilogue, so it is a share of the tile that grows
# as 1/K, which is why the trade reverses on short contractions. Fitted on 8192x3072x3072
# (12 k-blocks, 192 is 12.6% slower); it predicts five other measured cells within 1.6 points.
_MXFP4_BN_ALT_CSTORE_KB = 3


def _mxfp4_pick_block_n(M, N, K, glu=False):
    """N tile width for this shape.

    A narrower tile buys CU fill and sells arithmetic intensity, so it can only win where it
    removes a whole ragged dispatch round: both grids then run the same number of rounds and
    the narrow one's round is the shorter. Priced in tile-times, in k-blocks: the narrow
    tile's k-block costs the FEED ratio ``(BM + BN) / 2*BM`` -- the pessimistic end, since a
    tile bound by its operand fill saves only 12.5% where one bound by MFMA saves 25% -- plus
    the one exposed C store it can no longer fold. ``N % BN`` must be 0: a ragged N tile would
    put the packed scale group's boundary off the column grid the preshuffle writes.
    """
    bn = _MXFP4_BLOCK_N_ALT
    if glu or N % bn or M % 256:
        return 256
    mt, ncu, kb = M // 256, _mxfp4_ncu(), K // 256
    r256 = ceildiv(mt * ceildiv(N, 256), ncu)
    ralt = ceildiv(mt * (N // bn), ncu)
    t256 = r256 * 512 * kb
    talt = ralt * ((256 + bn) * kb + 512 * _MXFP4_BN_ALT_CSTORE_KB)
    return bn if talt < t256 else 256


def _mxfp4_pick_block_m(M, N, K, glu=False):
    """M tile height: always 256. The narrowing trade only pays on the N axis.

    A 192-high tile priced like `_mxfp4_pick_block_n` loses to N alone (eighteen-cell ablation:
    N only 1.0123, both 1.0114, M only 1.0095): the M gate can only fire where
    `_mxfp4_pick_block_n` declined, so it takes shapes away from the axis that serves them
    better rather than adding any of its own.

    Kept as a function rather than folded into its callers so the pair reads as one policy; a
    shape family where the M trade pays goes here.
    """
    del M, N, K, glu
    return 256


# Tiles one persistent WG walks.  The loop is a range_constexpr, so this is also how many
# copies of prologue + head + k-loop + peel the module carries; _MXFP4_TPW_KBLK already keeps
# the long-K rows (whose bodies are the big ones) out of the persistent path entirely.
_MXFP4_TPW_MAX = 4
_MXFP4_TPW_KBLK = 56  # K/256 above which the per-tile launch is already amortised


def _mxfp4_tiles_per_wg(n_pids, K, persist):
    """Tiles per WG for the persistent loop, or 1 to keep one WG per tile. The grid has to
    stay an exact multiple of the CU count so no dispatch round runs short, and the tile
    decode has to be host-known -- a runtime decode would re-derive the divides per tile."""
    if not persist or n_pids is None or K // 256 > _MXFP4_TPW_KBLK:
        return 1
    tiles, ncu = n_pids[0] * n_pids[1], _mxfp4_ncu()
    for tpw in range(_MXFP4_TPW_MAX, 1, -1):
        if tiles % (ncu * tpw) == 0:
            return tpw
    return 1


def _compile_mxfp4_fused(
    K,
    gm,
    xcd,
    gn,
    wlv=10,
    elgk=9,
    ksplit=1,
    taccw=False,
    coop=False,
    out_fp16=False,
    beta_is_one=False,
    n_tail=0,
    k_real=None,
    row_bytes=None,
    mn=None,
    glu=False,
    glu_i=0,
    glu_act_quant=False,
    dglu=False,
    dglu_act_quant=False,
    epi_row_sr=False,
    epi_col_sr=False,
    epi_activation="silu",
    epi_clamp_limit=None,
    prepacked=False,  # caller supplies scales already in the packed layout: skip the repack
    dglu_row_only=False,  # dglu-quant without the col pair
    glu_row_only=False,  # glu-quant without the col pair (acc = C^T build)
    block_n=256,  # N tile width (see _mxfp4_pick_block_n); sets B's packed scale group too
    block_m=256,  # M tile height (see _mxfp4_pick_block_m); sets A's packed scale group too
    rank_seed=0,  # LoRA rank width folded into the GEMM epilogue; 0 = plain GEMM
    rank_mask_keep=None,  # masked LoRA dgrad fold: masked dgrad rank fold; None = off
):
    """Fused @flyc.jit stub: ONE host dispatch enqueues the A scale
    preshuffle, the B scale preshuffle, then the NT GEMM on the same stream (no separate
    preshuffle launch, no CPU sync). The preshuffle kernels repack raw E8M0 (int32-viewed)
    into the caller-owned a_sp/b_sp packed-int32 workspace; the GEMM reads it in stream
    order. ksplit>1 writes K/ksplit partials into a [ksplit*M, N] workspace C, which the host
    folds outside the stub."""
    K128 = K // 128
    # A scale row of K_real/32 bytes that is not a whole number of dwords has to be read a byte at a time.
    _sc_row = (K if k_real is None else k_real) // 32
    _su = _mxfp4_sc_unit(_sc_row)
    gemm_kern, BM, BN, gemm_value_attrs, _bilv, _TPW = _build_mxfp4_gemm_kernel(
        K=K,
        group_m=gm,
        num_xcds=xcd,
        group_n=gn,
        wlv=wlv,
        elgk=elgk,
        coop=coop,
        ksplit=ksplit,
        taccw=taccw,
        out_fp16=out_fp16,
        beta_is_one=beta_is_one,
        n_tail=n_tail,
        k_real=k_real,
        row_bytes=row_bytes,
        mn=mn,
        glu=glu,
        glu_i=glu_i,
        glu_act_quant=glu_act_quant,
        dglu=dglu,
        dglu_act_quant=dglu_act_quant,
        epi_row_sr=epi_row_sr,
        epi_col_sr=epi_col_sr,
        epi_activation=epi_activation,
        epi_clamp_limit=epi_clamp_limit,
        dglu_row_only=dglu_row_only,
        glu_row_only=glu_row_only,
        persist=True,
        block_n=block_n,
        block_m=block_m,
        rank_seed=rank_seed,
        **({"rank_mask_keep": rank_mask_keep} if rank_mask_keep is not None else {}),
    )
    pre_ab = _build_mxfp4_preshuffle_kernel_ab(
        b_ilv=_bilv,
        byte_src=_sc_row != K128 * 4,
        src_unit=_su,
        k128=K128,
        glu_i=glu_i if glu else 0,
        b_nt=block_n // 64,
        a_nt=block_m // 64,
        st_aux=_MXFP4_PRE_ST_AUX,
    )
    _PKU, _PBLK = _mxfp4_preshuf_geom(K128)
    _PGRID = _MXFP4_PRESHUF_FO * _PBLK * _PKU  # output dwords one block packs

    def _gemm_grid(c_m, c_n):
        grid_x = ceildiv(c_m, BM) * ceildiv(c_n, BN)
        if const_expr(ksplit > 1):
            grid_x = grid_x * fx.Int32(ksplit)  # split-K: one WG per (tile, split)
        elif const_expr(_TPW > 1):
            grid_x = udiv(grid_x, fx.Int32(_TPW))  # persistent: one WG per _TPW tiles
        return grid_x

    def _emit_gemm(A, B_T, C, A_scale, B_scale, c_m, c_n, stream):
        # NT GEMM over the packed scales; on one stream it is ordered after any preshuffle.
        grid_x = _gemm_grid(c_m, c_n)
        # ACT/PROBS are required by the kernel's glu signature and unused here; alias C, as the
        # plain launch does, so the packed stub needs no second kernel signature.
        gemm_kern(A, B_T, C, A_scale, B_scale, c_m, c_n, C, C, value_attrs=gemm_value_attrs).launch(
            grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
        )

    # Two stubs, not one with a flag: same signature means the second to be traced is handed
    # the first one's module -- preshuffle included, overwriting the caller's packed scales.
    # Dropping the raw operands the packed path never reads makes the signatures differ.
    if prepacked:

        @flyc.jit
        def launch_mxfp4_fused_prepacked(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            stream: fx.Stream,
        ):
            _emit_gemm(A, B_T, C, A_scale, B_scale, c_m, c_n, stream)

        return launch_mxfp4_fused_prepacked

    def _preshuf(A_raw, A_scale, B_raw, B_scale, c_m, c_n, stream):
        # The packed slab is one 256-dword cell per (B region, 256-K block), and a region is
        # two column groups of one N tile -- so its extent steps with the tile, not with 256.
        qm = ceildiv(c_m, fx.Int32(block_m)) * fx.Int32(256)
        qn = ceildiv(c_n * fx.Int32(2 if glu else 1), fx.Int32(block_n)) * fx.Int32(256)
        rd_b = c_n * fx.Int32(2 if glu else 1)
        grid_a = ceildiv(qm * fx.Int32(K128), _PGRID)
        grid_b = ceildiv(qn * fx.Int32(K128), _PGRID)
        pre_ab(
            A_raw,
            A_scale,
            B_raw,
            B_scale,
            qm,
            qn,
            c_m,
            rd_b,
            fx.Int32(K128),
            grid_a,
            fx.Int32(_sc_row),
        ).launch(
            grid=(grid_a + grid_b, 1, 1),
            block=(_PBLK, 1, 1),
            stream=stream,
        )
        return _gemm_grid(c_m, c_n)

    if glu_act_quant:

        @flyc.jit
        def launch_mxfp4_fused(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_raw: fx.Tensor,
            B_raw: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            PROBS: fx.Tensor,
            AQ_OUT: fx.Tensor,
            AQ_SC: fx.Tensor,
            AQ_TOUT: fx.Tensor,
            AQ_TSC: fx.Tensor,
            aq_col_rows: fx.Int32,
            sr_seed: fx.Int32,
            scale_rounding_bias: fx.Int32,
            stream: fx.Stream,
        ):
            grid_x = _preshuf(A_raw, A_scale, B_raw, B_scale, c_m, c_n, stream)
            gemm_kern(
                A,
                B_T,
                C,
                A_scale,
                B_scale,
                c_m,
                c_n,
                PROBS,
                AQ_OUT,
                AQ_SC,
                AQ_TOUT,
                AQ_TSC,
                aq_col_rows,
                sr_seed,
                scale_rounding_bias,
                value_attrs=gemm_value_attrs,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    elif dglu_act_quant:

        @flyc.jit
        def launch_mxfp4_fused(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_raw: fx.Tensor,
            B_raw: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            PROBS: fx.Tensor,
            GRAD_PROBS: fx.Tensor,
            AQ_OUT: fx.Tensor,
            AQ_SC: fx.Tensor,
            AQ_TOUT: fx.Tensor,
            AQ_TSC: fx.Tensor,
            aq_col_rows: fx.Int32,
            sr_seed: fx.Int32,
            scale_rounding_bias: fx.Int32,
            stream: fx.Stream,
        ):
            grid_x = _preshuf(A_raw, A_scale, B_raw, B_scale, c_m, c_n, stream)
            gemm_kern(
                A,
                B_T,
                C,
                A_scale,
                B_scale,
                c_m,
                c_n,
                PROBS,
                GRAD_PROBS,
                AQ_OUT,
                AQ_SC,
                AQ_TOUT,
                AQ_TSC,
                aq_col_rows,
                sr_seed,
                scale_rounding_bias,
                value_attrs=gemm_value_attrs,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    elif rank_mask_keep is not None:  # + the packed mask ---

        @flyc.jit
        def launch_mxfp4_fused_rank_mask(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_raw: fx.Tensor,
            B_raw: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            ACT: fx.Tensor,
            PROBS: fx.Tensor,
            MASK: fx.Tensor,
            stream: fx.Stream,
        ):
            grid_x = _preshuf(A_raw, A_scale, B_raw, B_scale, c_m, c_n, stream)
            gemm_kern(
                A, B_T, C, A_scale, B_scale, c_m, c_n, ACT, PROBS, MASK, value_attrs=gemm_value_attrs
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

        return launch_mxfp4_fused_rank_mask

    else:

        @flyc.jit
        def launch_mxfp4_fused(
            A: fx.Tensor,
            B_T: fx.Tensor,
            C: fx.Tensor,
            A_raw: fx.Tensor,
            B_raw: fx.Tensor,
            A_scale: fx.Tensor,
            B_scale: fx.Tensor,
            c_m: fx.Int32,
            c_n: fx.Int32,
            ACT: fx.Tensor,
            PROBS: fx.Tensor,
            stream: fx.Stream,
        ):
            grid_x = _preshuf(A_raw, A_scale, B_raw, B_scale, c_m, c_n, stream)
            gemm_kern(A, B_T, C, A_scale, B_scale, c_m, c_n, ACT, PROBS, value_attrs=gemm_value_attrs).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream
            )

    return launch_mxfp4_fused


# _compile_mxfp4_fused's options after (K, gm, xcd, gn, wlv, elgk), with their defaults: the cache
# key fills in an omitted one, so passing an option at its default does not build a second launch.
_MXFP4_FUSED_OPTS = tuple(
    (p.name, p.default) for p in list(inspect.signature(_compile_mxfp4_fused).parameters.values())[6:]
)


def _get_mxfp4_fused_launch(K, gm, xcd, gn, wlv=10, elgk=9, **opts):
    lk = (K, gm, xcd, gn, wlv, elgk, *(opts.get(n, d) for n, d in _MXFP4_FUSED_OPTS))
    launch = _MXFP4_LAUNCH_CACHE.get(lk)
    if launch is None:
        launch = _MXFP4_LAUNCH_CACHE[lk] = _compile_mxfp4_fused(K, gm, xcd, gn, wlv, elgk, **opts)
    return launch


# Scale preshuffle (separate FlyDSL kernel): the quant emits canonical E8M0 [DIM, K/32]; this
# repacks them into the lane-contiguous packed int32 layout ScaleS2RPacked consumes, run once
# on-stream before the GEMM. Gather form: one thread per output dword; decoding the packed
# index (wi,kk,lane,last) + inverting the A/B group map gives the 4 source rows grp*64 + t*16 + r.


# Byte-gather selectors for the 4x4 transpose below. v_perm_b32's pool is
# {src0 bytes -> selectors 4..7, src1 bytes -> selectors 0..3} and selector byte i
# names the source of result byte i, so each constant is read low byte first.
_PERM_ZIP_LO = 0x05010400  # (hi, lo) -> {hi.b1, lo.b1, hi.b0, lo.b0}
_PERM_ZIP_HI = 0x07030602  # (hi, lo) -> {hi.b3, lo.b3, hi.b2, lo.b2}
_PERM_MRG_LO = 0x05040100  # (hi, lo) -> {hi.b1, hi.b0, lo.b1, lo.b0}
_PERM_MRG_HI = 0x07060302  # (hi, lo) -> {hi.b3, hi.b2, lo.b3, lo.b2}


def _mxfp4_pack_cell(dws, n_sub, nd, ng):
    """Byte-transpose one preshuffle cell so each output dword gathers byte g across
    source rows. Returns ng lists of nd dwords, each contiguous in the packed layout
    so it stores as one vector.

    For the deployed 4x4 cell the transpose is pure byte movement, so it rides
    ``v_perm_b32``: two rounds of byte-interleave turn 4 source dwords into all 4
    outputs in 8 instructions, where the shift/mask/or form needs ~40. Same bytes
    in the same output positions, so the packed cell is bit-identical."""
    I32 = fx.Int32
    if nd == 4 and ng == 4:  # trace-time Python branch on the launch geometry

        def _perm(hi, lo, sel):
            return I32(rocdl.perm_b32(hi, lo, I32(sel)))

        out = [[None] * nd for _g in range_constexpr(ng)]
        for last in range_constexpr(nd):
            s = [dws[(last // n_sub) * nd + t][last % n_sub] for t in range_constexpr(nd)]
            z0 = _perm(s[1], s[0], _PERM_ZIP_LO)
            z1 = _perm(s[1], s[0], _PERM_ZIP_HI)
            z2 = _perm(s[3], s[2], _PERM_ZIP_LO)
            z3 = _perm(s[3], s[2], _PERM_ZIP_HI)
            out[0][last] = _perm(z2, z0, _PERM_MRG_LO)
            out[1][last] = _perm(z2, z0, _PERM_MRG_HI)
            out[2][last] = _perm(z3, z1, _PERM_MRG_LO)
            out[3][last] = _perm(z3, z1, _PERM_MRG_HI)
        return out
    out = []
    for g in range_constexpr(ng):
        sh = I32(g * 8)
        grp = []
        for last in range_constexpr(nd):
            p = I32(0)
            for t in range_constexpr(nd):
                p = p | (((dws[(last // n_sub) * nd + t][last % n_sub] >> sh) & I32(0xFF)) << I32(t * 8))
            grp.append(p)
        out.append(grp)
    return out


def _mxfp4_grp_from(wi, r_region, mode):
    # Inverse of the packed layout's group map. Plain Python helper
    # (NOT inside the @flyc.kernel body) so the mode branch is a trace-time Python if.
    if mode == 0:  # A: grp = 2*wi + r_region
        return 2 * wi + r_region
    # B: stride-2 groups with block interleave (g0 = 4*(wi//2)+(wi%2); grp = g0 + 2*r_region)
    return 4 * (wi // 2) + (wi % 2) + 2 * r_region


def _mxfp4_sc_unit(sc_row):
    """Widest load width that divides a canonical scale row's byte pitch (K_real // 32), so
    `_load_sc_dwords` assembles an output dword from as few loads as the pitch allows."""
    return 4 if sc_row % 4 == 0 else (2 if sc_row % 2 == 0 else 1)


def _load_sc_dwords(rin, row_base, k4, n_sub, sc_row, ok, unit=1, tail_mask=False):
    """``n_sub`` packed E8M0 dwords assembled ``unit`` bytes at a time. A canonical row is
    K/32 bytes, so a row stride that is not a multiple of the load width would fault or reach
    into the next row; ``unit`` is the widest that divides it. Bounding each piece at the row's
    true width also gives the zeros past K. A dword-aligned row needs one load per output
    dword, which is the same instruction count as the aligned path.

    ``tail_mask`` (with ``unit`` 4): the row *pitch* is a multiple of 4 but the width is not
    (a quantiser's padded rows, K/32 = 6314 in a 6316-byte row), so the dword holding the
    row's last scales also holds pad bytes; they are cleared here, so the packed bytes are
    the ones the 2-byte loads produced."""
    dty, mask_v = {1: (T.i8, 0xFF), 2: (T.i16, 0xFFFF), 4: (T.i32, 0)}[unit]
    assert not tail_mask or unit == 4
    words = []
    for w in range_constexpr(n_sub):
        acc = fx.Int32(0)
        if const_expr(tail_mask):
            in_row = k4 + fx.Int32(w * 4)
            piece = fx.Int32(
                buffer_ops.buffer_load(
                    rin,
                    (row_base + in_row) // fx.Int32(4),
                    vec_width=1,
                    dtype=T.i32,
                    mask=ok & (in_row < sc_row),
                )
            )
            rem = sc_row - in_row  # bytes of this dword inside the row (>= 1 when loaded)
            # Clamp the shift count to [0, 3] bytes: past the row (rem <= 0, the load is masked
            # to 0) a negative shift would be poison, and rem >= 4 keeps the whole dword below.
            rem_c = arith.select(
                rem < fx.Int32(0), fx.Int32(0), arith.select(rem > fx.Int32(3), fx.Int32(3), rem)
            )
            keep = (fx.Int32(1) << (rem_c * fx.Int32(8))) - fx.Int32(1)
            words.append(piece & arith.select(rem >= fx.Int32(4), fx.Int32(-1), keep))
            continue
        for j in range_constexpr(0, 4, unit):
            in_row = k4 + fx.Int32(w * 4 + j)  # byte index WITHIN the row, not within the group
            addr = row_base + in_row
            piece = buffer_ops.buffer_load(
                rin,
                addr // fx.Int32(unit) if unit != 1 else addr,  # offset is in units of dtype
                vec_width=1,
                dtype=dty,
                mask=ok & (in_row < sc_row),
            )
            if unit == 4:
                acc = fx.Int32(piece)
            else:
                acc = acc | ((fx.Int32(piece) & fx.Int32(mask_v)) << fx.Int32(j * 8))
        words.append(acc)
    return Vec.from_elements(words, fx.Int32)


def _build_mxfp4_preshuffle_kernel_ab(
    b_ilv=0,
    byte_src=False,
    src_unit=1,
    k128=None,
    glu_i=0,
    b_nt=4,
    a_nt=4,
    src_pitch=0,
    tail_mask=False,
    st_aux=0,
):
    # Merged A+B scale preshuffle: ONE grid repacks BOTH operands so the fused stub issues a
    # single preshuffle launch instead of two -> one fewer launch + gap per GEMM (bigger win
    # on small-M/N). Blocks [0, grid_a) do A (mode 0); [grid_a, ...) do B (mode 1); the A/B
    # group map, buffer resources and dim are segment-selected from the WG-uniform block index
    # (readfirstlane -> SGPR arith.select). Per-thread packing math = the single-operand map.
    n_sub = 2
    nd = _MXFP4_PRESHUF_ND
    n_rr = nd // n_sub
    NG = _MXFP4_PRESHUF_NG
    FO = _MXFP4_PRESHUF_FO
    assert not b_ilv or b_ilv == nd
    # B's column group narrows with the N tile (b_nt == BLOCK_N // 64) and A's row group with
    # the M tile (a_nt == BLOCK_M // 64); the packed dword index is unchanged, the fragments
    # past the group just have no source and stay zero.
    assert 1 <= b_nt <= nd and (b_nt == nd or not (b_ilv or glu_i))
    assert 1 <= a_nt <= nd and (a_nt == nd or not glu_i)
    # `src_pitch` (bytes, host constant; 0 = the row width `sc_row`): the stride between source rows
    # when a quantiser padded them past K/32. Only the byte path addresses a row by its stride.
    assert not src_pitch or byte_src
    _PITCH = int(src_pitch)
    _wide = b_nt == nd and a_nt == nd  # both groups span the full 64 rows: one shared map
    KU, BLK = _mxfp4_preshuf_geom(k128)
    NW = n_sub * KU  # contiguous source dwords one thread pulls out of each of its rows
    _KK = None if k128 is None else k128 // n_sub  # K/256, host-known -> folds the decode divides
    _KH = None if _KK is None else _KK // KU  # cell BATCHES along K

    @flyc.kernel(name="mxfp4_scale_preshuffle_ab", known_block_size=[BLK, 1, 1])
    def kern(
        a_raw: fx.Tensor,
        a_out: fx.Tensor,
        b_raw: fx.Tensor,
        b_out: fx.Tensor,
        dim_a: fx.Int32,
        dim_b: fx.Int32,
        rd_a: fx.Int32,
        rd_b: fx.Int32,
        K128: fx.Int32,
        grid_a: fx.Int32,
        sc_row: fx.Int32,  # bytes per SOURCE row (K_real // 32); == K128 * 4 when aligned
    ):
        KK = _KK if const_expr(_KK is not None) else K128 // n_sub  # K/256
        KH = _KH if const_expr(_KH is not None) else KK  # KU is 1 unless the host knows K
        pitch = fx.Int32(_PITCH) if const_expr(_PITCH != 0) else sc_row
        a_rin = buffer_ops.create_buffer_resource(a_raw, max_size=False, num_records_bytes=rd_a * pitch)
        a_rout = buffer_ops.create_buffer_resource(a_out, max_size=False, num_records_bytes=dim_a * K128 * 4)
        b_rin = buffer_ops.create_buffer_resource(b_raw, max_size=False, num_records_bytes=rd_b * pitch)
        b_rout = buffer_ops.create_buffer_resource(b_out, max_size=False, num_records_bytes=dim_b * K128 * 4)
        # workgroup-uniform block index -> SGPR so the segment cond is SCC (scalar), which
        # lets arith.select route the SGPR buffer descriptors (a VGPR rsrc is invalid).
        bid = rocdl.readfirstlane(T.i32, fx.block_idx.x)
        is_b = bid >= grid_a
        local_bid = arith.select(is_b, bid - grid_a, bid)
        dim = arith.select(is_b, dim_b, dim_a)
        rd = arith.select(is_b, rd_b, rd_a)
        rin = arith.select(is_b, b_rin, a_rin)
        rout = arith.select(is_b, b_rout, a_rout)

        gid = local_bid * BLK + fx.thread_idx.x
        total = dim * K128  # output int32 dwords for the active operand
        ok = gid < total // (FO * KU)

        r = gid % 16
        e2 = gid // 16
        kh = e2 % KH  # the thread's cell BATCH along K
        wi = e2 // KH
        k128 = kh * NW  # the batch's K sub-blocks are adjacent source dwords
        base = ((wi * KK + kh * KU) * 64 + r) * nd
        _bq = wi // 2  # packed 128-row band pair; glu remaps B reads below

        dws = []
        for r_region in range_constexpr(n_rr):
            # both A/B group maps emitted then segment-selected at runtime (trace-time Python if).
            grp_b = _mxfp4_grp_from(wi, r_region, 1)
            grp_a = _mxfp4_grp_from(wi, r_region, 0)
            grp = arith.select(is_b, grp_b, grp_a) if _wide else None
            for t in range_constexpr(nd):
                loc = arith.select(is_b, r * b_ilv + t, t * 16 + r) if b_ilv else (t * 16 + r)
                if const_expr(_wide):
                    row = grp * 64 + loc
                else:
                    # A narrow group spans 16*nt rows; fragment t past it has no source row,
                    # so pointing it at rd masks the load and leaves that byte zero.
                    b_row = grp_b * (16 * b_nt) + loc if t < b_nt else rd
                    a_row = grp_a * (16 * a_nt) + loc if t < a_nt else rd
                    row = arith.select(is_b, b_row, a_row)
                b_ok = row < rd
                if const_expr(bool(glu_i)):
                    # Packed row space alternates 128-row gate/up bands so the R pool
                    # (a fixed 128 rows past L) lands on up for any I. r_region is
                    # that band's parity.
                    b_row = row - (_bq + fx.Int32(r_region)) * fx.Int32(128)
                    b_ok = b_row < fx.Int32(glu_i)
                    b_row = b_row + fx.Int32(r_region * glu_i)
                    row = arith.select(is_b, b_row, row)
                _in = ok & arith.select(is_b, b_ok, row < rd)
                if const_expr(byte_src):
                    dws.append(
                        _load_sc_dwords(
                            rin, row * pitch, k128 * 4, NW, sc_row, _in, unit=src_unit, tail_mask=tail_mask
                        )
                    )
                else:
                    dws.append(
                        Vec(
                            buffer_ops.buffer_load(
                                rin, row * K128 + k128, vec_width=NW, dtype=T.i32, mask=_in
                            )
                        )
                    )
        # One cell per batch slot: same pack, sliced out of the wide load, one cell apart
        # in the packed layout (a cell is 64 * nd dwords).
        for u in range_constexpr(KU):
            cell = [[d[u * n_sub + j] for j in range_constexpr(n_sub)] for d in dws]
            words = _mxfp4_pack_cell(cell, n_sub, nd, NG)
            for g in range_constexpr(NG):
                buffer_ops.buffer_store(
                    Vec.from_elements(words[g]),
                    rout,
                    base + u * (64 * nd) + g * 64,
                    mask=ok,
                    cache_modifier=st_aux,
                )

    return kern


# Allocated per call from the caching allocator, not cached at module level (as main's #800): the contents are rewritten
# every call, a cache keyed without the stream would share one buffer across streams, a cache keyed without the tile
# would hand a 192-wide-tile call a buffer sized for 256, and a module-level cache keeps tensors that CUDA graph trees
# allocate in a graph's private pool alive outside the graph.
def _get_mxfp4_scale_ws(M, N, K, device, block_n=256, block_m=256):
    """Packed-scale workspace (a_sp/b_sp), sized to the ScaleS2RPacked extent (dim * K/128
    int32); the preshuffle writes it and the GEMM reads it in stream order."""
    K128 = K // 128
    # One 256-dword region pair per tile, not per 256 rows/columns: a narrow tile keeps the
    # region and leaves its high bytes unused, so the extent only grows with the tile count.
    qm = ceildiv(M, block_m) * 256
    qn = ceildiv(N, block_n) * 256
    a_sp = torch.empty(qm * K128, dtype=torch.int32, device=device)
    b_sp = torch.empty(qn * K128, dtype=torch.int32, device=device)
    return a_sp, b_sp


def _fp4_pitched(t):
    """``t`` [rows, K/2] fp4 as a contiguous view whose width is its row pitch.

    A row-strided operand (the dual quant seats each row on a 128 B line) widens over its own
    allocation, so the kernel gets the pitch as ``row_bytes`` with no copy; the bytes past K/2
    are masked by the contraction taken off the scales. Anything else is compacted.
    """
    rows, w = t.shape
    p = t.stride(0)
    if (
        rows > 0
        and t.stride(1) == 1
        and p > w
        and t.storage_offset() + rows * p <= t.untyped_storage().nbytes() // t.element_size()
    ):
        return t.as_strided((rows, p), (p, 1))
    return t.contiguous()


def _mxfp4_fused_launch(
    cfg,
    M,
    N,
    K,
    k_real,
    row_bytes,
    out_fp16,
    prepacked,
    block_n,
    block_m,
    accum=False,
    ksplit=1,
    rank_seed=0,
    rank_mask_keep=None,
):
    """The one-dispatch stub (scale preshuffle + GEMM) running ``cfg`` on one dense call; ``K`` is
    the padded loop extent, ``k_real`` the true K when it differs. ``accum`` accumulates into C.
    Both twins turn the folded C store off, which decides the packed B-scale layout: a caller
    holding packed scales would have them reinterpreted by a later re-tune picking a twin, so the
    packed path pins them off. A split keeps the tile body and only cuts the trip count, so the
    beta=0 pick still holds for it; its twins stay off, unvalidated with a partial store.
    ``rank_mask_keep``: the masked rank-16 dgrad fold, see `rank_mask_fold_ok`."""
    gm, gn, xcd, wlv, elgk, taccw, coop = cfg
    if (
        rank_mask_keep is not None
        and M == 8192
        and N == 8192
        and K in (8192, 10240)
        and block_m == 256
        and block_n == 256
    ):
        # Masked LoRA dgrad fold: the masked fold's tile walk. The shared config is the plain
        # dgrad's; with the post-loop epilogue a wider N group wins (same-process eager A/B
        # vs (4, 4, 8): qkv -2.8 / -4.7 us, proj 0 / -2.3 us).
        gm, gn, xcd = _RMASK_SWZ
    if prepacked or ksplit > 1:
        taccw = coop = False
    if rank_seed:
        # The race times an unseeded probe, so its TACCW pick says nothing about a rank build.
        # The rank build stores after the loop anyway (no folded C store), so the wide acc=C^T
        # store (dwordx4 rows) replaces 4x as many short stores there (`_rank_consume` swaps its
        # MFMA operands under TACC); it needs whole 64-column spans, which a ragged N does not give.
        taccw = N % block_n == 0 and not out_fp16
        # Rank 16 on whole 256x256 tiles folds the rank term into the asm block's own
        # folded store (_RANK_CST), which needs the plain accumulator and no COOP twin.
        if (
            rank_seed == 16
            and rank_mask_keep is None  # the masked fold is the TACCW fused build only
            and taccw
            and k_real is None
            and K >= 512
            and block_n == 256
            and block_m == 256
            and mxfp4_packed_scale_ilv(K, out_fp16=out_fp16, accum=accum, k_real=k_real) != 0
        ):
            taccw = coop = False
        if rank_mask_keep is not None:  # fused fold + TACCW store, no COOP twin
            coop = False
            if (
                M == 8192
                and N == 8192
                and K in (8192, 10240)
                and block_m == 256
                and block_n == 256
                and k_real is None
                and not out_fp16
                and not accum
                and mxfp4_packed_scale_ilv(K, out_fp16=out_fp16, accum=accum, k_real=k_real) != 0
            ):
                taccw = False  # the training dgrads: in-peel fold on the folded store (_RMC)
    return _get_mxfp4_fused_launch(
        K,
        gm,
        xcd,
        gn,
        wlv,
        elgk,
        ksplit=ksplit,
        taccw=taccw,
        coop=coop,
        beta_is_one=accum,
        n_tail=N % block_n,
        mn=_mxfp4_mn_specialise(M, N, block_n, block_m),
        block_n=block_n,
        block_m=block_m,
        out_fp16=out_fp16,
        k_real=k_real,
        row_bytes=row_bytes,
        prepacked=prepacked,
        rank_seed=rank_seed,
        rank_mask_keep=rank_mask_keep,
    )


def _get_mxfp4_split_ws(ksplit, M, N, dtype, device):
    """Split-K partial workspace [ksplit*M, N], allocated per call from the caching allocator
    (stream-ordered reuse; no module-level cache, as for the packed-scale workspace)."""
    return torch.empty((ksplit * M, N), dtype=dtype, device=device)


def _fold_mxfp4_partials(ws, ksplit, target):
    """``target += `` the sum of the ``ksplit`` row bands of ``ws``. Two-operand ``add(out=)``
    runs at the write floor where ``sum(dim=0)`` reaches half of it, so the bands fold pairwise."""
    bands = list(ws.view(ksplit, *target.shape))
    while len(bands) > 1:
        folded = [torch.add(bands[i], bands[i + 1], out=bands[i]) for i in range(0, len(bands) - 1, 2)]
        bands = folded + bands[len(bands) - len(bands) % 2 :]
    target.add_(bands[0])


# The accumulating epilogue reads C back after the K loop, so it can not fold its store into the
# peel and pays a fixed, exposed read-modify-write per tile (~16-20 us per dispatch round on
# MI350X, whatever K is). A grid that leaves half the CUs idle can instead cut K in two: each
# half runs the beta=0 build (store folded into the peel) into a workspace, and two adds fold
# it into C. Past half a round the doubled grid spills into a second round, and 4+ slices add
# more fold passes than the shorter K loop saves, so the split is a fixed 2 or nothing.
_MXFP4_ACCUM_KSPLIT = 2
_MXFP4_ACCUM_SPLIT_MIN_KI = 8  # 256-K blocks per slice: fewer and the fold outweighs the K loop


def _mxfp4_accum_ksplit(M, N, K, k_real, block_n, block_m):
    """K split of a beta=1 call: 0 keeps the accumulating epilogue, ``_MXFP4_ACCUM_KSPLIT``
    when the split grid fits one dispatch round and each slice keeps an even trip count of at
    least ``_MXFP4_ACCUM_SPLIT_MIN_KI`` (even, so the slice keeps its folded C store). Packed
    scales fit the slices as they are: the region is full-K contiguous, and a slice's even trip
    count keeps the interleave `mxfp4_packed_scale_ilv` laid them out with."""
    if k_real is not None:
        # A padded K has a ragged last block no slice can own.
        return 0
    s = _MXFP4_ACCUM_KSPLIT
    tiles = ceildiv(M, block_m) * ceildiv(N, block_n)
    ki, rem = divmod(K // 256, s)
    if s * tiles > _mxfp4_ncu() or rem or ki % 2 or ki < _MXFP4_ACCUM_SPLIT_MIN_KI:
        return 0
    return s


def _mxfp4_accum_entry(e, s, launch_of, out_fp16, prepacked):
    """The beta=1 Entry built from the beta=0 pick ``e``: the accumulating epilogue (``s`` = 0), or
    the beta=0 GEMM split ``s`` ways into a workspace folded into C (see `_mxfp4_accum_ksplit`)."""
    if s == 0:
        return Entry(e.config, launch_of(e.config, accum=True), tuned=e.tuned)
    gemm = Entry(e.config, launch_of(e.config, ksplit=s), tuned=e.tuned)
    dtype = torch.float16 if out_fp16 else torch.bfloat16

    def run(a8, b8, c, *rest):
        # The inverse of `_mxfp4_args`: the packed stub carries no raw scales and no ACT/PROBS.
        if prepacked:
            a_raw = b_raw = None
            a_sp, b_sp, M, N, stream = rest
        else:
            a_raw, b_raw, a_sp, b_sp, M, N, _act, _probs, stream = rest
        ws = _get_mxfp4_split_ws(s, M, N, dtype, c.device)
        ops = (a8, b8, a_raw, b_raw, a_sp, b_sp, M, N, stream)
        _GEMM_MXFP4.launch(gemm, _mxfp4_args(ops, ws, prepacked))
        _fold_mxfp4_partials(ws, s, c)

    return Entry(e.config, run, tuned=e.tuned, extra=s)


def _mxfp4_args(ops, c, prepacked):
    """The fused stub's arguments with ``c`` as C, from ``ops`` = (A, B, A_raw, B_raw, A_sp, B_sp,
    M, N, stream). C stays 2D (StoreCPlain re-bases per row band from C's base + c_n); a 1D M*N
    view overflows the CABI for large M*N. ACT/PROBS are unused on the plain path: aliasing C keeps
    the stub ABI the glu launch's. The packed stub has neither those nor the raw scales: it never
    fuses a glu epilogue and has nothing to repack."""
    a8, b8, a_raw, b_raw, a_sp, b_sp, M, N, stream = ops
    if prepacked:
        return (a8, b8, c, a_sp, b_sp, M, N, stream)
    return (a8, b8, c, a_raw, b_raw, a_sp, b_sp, M, N, c, c, stream)


# Callers probe this attribute / helper before passing rank_mask (builds without the fold have neither).
RANK_MASK_FOLD = True
import struct as _struct  # noqa: E402

# Masked-fold dgrads (M = N = 8192, K = 8192 / 10240): (gm, gn, xcd) of the tile walk.
# Same-process eager A/B: (4, 8, 8) and (2, 8, 8) best; (4, 4, 8) [the plain dgrad's pick]
# +3-5 us qkv / +0-2 us proj, (4, 16, 8) +1 us qkv, (8, 8, 8) / (4, 8, 16) / (8, 4, 8) /
# (4, 2, 8) / (2, 4, 8) +1-6 us.
_RMASK_SWZ = (4, 8, 8)


def rank_mask_fold_ok(
    a,
    b,
    rank_a,
    rank_b,
    rank_mask,
    *,
    out_dtype=torch.bfloat16,
    trans_c=False,
    beta=0.0,
    out=None,
    scales_prepacked=False,
    k=None,
):
    """Can gemm_mxfp4_flydsl_kernel(..., rank_a, rank_b, rank_mask=, rank_keep=) take this call?
    Whole 256x256 tiles, aligned K, bf16 out, rank 16, contiguous [M, 16] / [16, N] operands and the
    bit-packed keep mask u8 [M, N / 8]."""
    if rank_a is None or rank_b is None or rank_mask is None:
        return False
    M, N = a.shape[0], b.shape[0]
    K = k if k is not None else a.shape[1] * 2
    return (
        out_dtype == torch.bfloat16
        and not trans_c
        and beta == 0.0
        and out is None
        and not scales_prepacked
        and M % 256 == 0
        and N % 256 == 0
        and K % 256 == 0
        and K >= 512
        and a.shape[1] * 2 == K
        and b.shape[1] * 2 == K
        and _mxfp4_pick_block_n(M, N, K) == 256
        and _mxfp4_pick_block_m(M, N, K) == 256
        and rank_a.dtype == torch.bfloat16
        and rank_b.dtype == torch.bfloat16
        and tuple(rank_a.shape) == (M, 16)
        and tuple(rank_b.shape) == (16, N)
        and rank_a.is_contiguous()
        and rank_b.is_contiguous()
        and rank_mask.dtype == torch.uint8
        and tuple(rank_mask.shape) == (M, N // 8)
        and rank_mask.is_contiguous()
        and M * N < 2**31
    )


def gemm_mxfp4_flydsl_kernel(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    trans_c: bool = False,
    beta: float = 0.0,
    out: "torch.Tensor | None" = None,
    scales_prepacked: bool = False,
    k: "int | None" = None,
    # fold a LoRA rank-R adapter product into this GEMM's own epilogue,
    # out = bf16(bf16(a @ b^T) + rank_a @ rank_b^T) -- production's own rounding order, bit
    # for bit. rank_a is [M, R] bf16, rank_b is [N, R] bf16 (same R on both; R must be 16).
    rank_a: "torch.Tensor | None" = None,
    rank_b: "torch.Tensor | None" = None,
    # LoRA dgrad with its dropout mask,
    # out = bf16(bf16(a @ b^T) + where(rank_mask != 0, rank_keep * (rank_a @ rank_b), 0)),
    # rank_a [M, 16] (dh), rank_b [16, N] (lora_a as stored), rank_mask u8 [M, N / 8] bit-packed
    # (bit n % 8 of byte n // 8) -- lora_dropout_fold.rank_acc_packed's math in this GEMM's epilogue.
    # See rank_mask_fold_ok.
    rank_mask: "torch.Tensor | None" = None,
    rank_keep: "float | None" = None,
) -> torch.Tensor:
    """MXFP4 dense NT GEMM for gfx950: A [M, K] and B [N, K] fp4, C = a @ b^T, M/N/K on 64.
    The contraction comes from ``a_scale``/``b_scale`` (canonical E8M0, [dim, K/32]) and the
    row stride from the fp4 tensors, so a caller may seat its rows on the line with no copy."""
    assert a.dim() == 2 and b.dim() == 2, "a, b must be 2D"
    assert out_dtype in (torch.bfloat16, torch.float16), "mxfp4 FlyDSL store emits bf16/fp16"
    out_fp16 = out_dtype == torch.float16
    assert not (beta == 1.0 and trans_c), (
        "beta=1.0 cannot be combined with trans_c: the transpose is a post-kernel copy, "
        "so the accumulation would land in a buffer the caller never sees."
    )
    if not ((not trans_a) and trans_b):
        raise NotImplementedError(
            "mxfp4 FlyDSL GEMM is NT only (trans_a=False, trans_b=True); "
            f"got trans_a={trans_a}, trans_b={trans_b}."
        )

    a, b = _fp4_pitched(a), _fp4_pitched(b)
    M, Kb_a = a.shape
    N, Kb_b = b.shape
    # The true contraction comes from the SCALE and only the row stride from the fp4 tensors, so a caller can seat its rows on the line without a copy.
    if scales_prepacked:
        # A packed scale tensor is flat, so it no longer carries the contraction: the caller
        # states it. The fp4 row stride still cannot serve -- it may be padded.
        assert k is not None, "scales_prepacked=True requires the true K via k="
        K = k
    else:
        K = a_scale.shape[1] * 32
        assert b_scale.shape[1] * 32 == K, f"scale K mismatch: {a_scale.shape} vs {b_scale.shape}"
    max_row_bytes = (K + 255) // 256 * 128
    assert K // 2 <= Kb_a <= max_row_bytes, (
        f"fp4 A row stride {Kb_a} bytes is not between K/2 = {K // 2} and "
        f"ceil256(K)/2 = {max_row_bytes} for K={K}"
    )
    assert K // 2 <= Kb_b <= max_row_bytes, (
        f"fp4 B row stride {Kb_b} bytes is not between K/2 = {K // 2} and "
        f"ceil256(K)/2 = {max_row_bytes} for K={K}"
    )
    assert K % 64 == 0, f"K must be a multiple of 64, got {K}"
    # A mid-tile M is already bounded by num_records and the store band; a mid-tile N needs n_tail's column drop.
    assert M % 64 == 0, f"M must be a multiple of 64, got {M}"
    assert N % 64 == 0, f"N must be a multiple of 64, got {N}"

    # A packed-scale caller's fused stub has no ACT/PROBS slot at all (nothing to repack,
    # nothing to fuse) -- fail loudly rather than silently drop the rank term.
    assert not (scales_prepacked and rank_a is not None), "rank folding needs canonical (unpacked) scales"
    _rank_seed = 0
    _rmk = None
    if rank_mask is not None:
        if rank_keep is None or not rank_mask_fold_ok(
            a,
            b,
            rank_a,
            rank_b,
            rank_mask,
            out_dtype=out_dtype,
            trans_c=trans_c,
            beta=beta,
            out=out,
            scales_prepacked=scales_prepacked,
            k=a_scale.shape[1] * 32,
        ):
            raise ValueError(
                "masked rank fold: unsupported call (rank_keep is required; check rank_mask_fold_ok first)"
            )
        _rmk = _struct.unpack("f", _struct.pack("f", float(rank_keep)))[
            0
        ]  # the fp32 KEEP the Triton pass uses
        _rmask_u8 = rank_mask
        _rank_seed = 16
    if rank_a is not None and _rmk is None:
        assert beta == 0.0, "rank folding already owns the accumulate; beta=1.0 is for the caller's own C"
        assert rank_b is not None, "rank_a was given without rank_b"
        assert rank_a.dim() == 2 and rank_b.dim() == 2, "rank_a/rank_b must be 2D [rows, R]"
        assert rank_a.shape[0] == M and rank_b.shape[0] == N, (
            f"rank_a/rank_b rows must be M={M}/N={N}, got {rank_a.shape[0]}/{rank_b.shape[0]}"
        )
        assert rank_a.shape[1] == rank_b.shape[1], "rank_a/rank_b must share the same rank width"
        assert rank_a.dtype == torch.bfloat16 and rank_b.dtype == torch.bfloat16, "rank_a/rank_b must be bf16"
        assert rank_a.is_contiguous() and rank_b.is_contiguous(), (
            "rank_a/rank_b are read as flat row-major [rows, R] buffers; a non-contiguous "
            "view would address the wrong elements"
        )
        assert K % 256 == 0, f"rank folding needs a 256-aligned K, got {K}"
        _rank_seed = rank_a.shape[1]

    stream = torch.cuda.current_stream()
    # Fused path: a single @flyc.jit stub enqueues the A+B scale preshuffle
    # then the GEMM on this stream -- one host dispatch, no separate launch/sync. The preshuffle
    # repacks canonical E8M0 into the caller-owned packed workspace (a_sp/b_sp); the quant stays
    # generic. Workspace cached per shape (stable across graph replays); the timed autotune
    # includes the fixed preshuffle so the config ranking is preserved.
    Kw = (K + 255) // 256 * 256  # loop + packed-scale extent
    _k_real = None if K == Kw else K  # None keeps the aligned shapes' launch key unchanged
    if Kb_a == K // 2 and Kb_b == K // 2:
        _row_b = None
    elif Kb_a == Kb_b:
        _row_b = Kb_a
    else:
        _row_b = (Kb_a, Kb_b)
    # Tile extents for this shape: pure functions of (M, N, K), so every cache keyed on those
    # already separates the geometries, and `preshuffle_mxfp4_scales` derives the same ones.
    _bn = _mxfp4_pick_block_n(M, N, Kw)
    _bm = _mxfp4_pick_block_m(M, N, Kw)
    if scales_prepacked:
        # The caller already holds the packed layout, so there is nothing to repack and no
        # workspace to own: the scale tensors go straight in as the GEMM's packed operands.
        a_sp = a_scale.contiguous().view(torch.int32).reshape(-1)
        b_sp = b_scale.contiguous().view(torch.int32).reshape(-1)
    else:
        a_sp, b_sp = _get_mxfp4_scale_ws(M, N, Kw, a.device, _bn, _bm)
    # E8M0 has no memref element type and a row of K/32 bytes need not be a whole number of dwords, so the bytes go in as u8.
    a_raw = a_scale.contiguous().view(torch.uint8).reshape(-1)
    b_raw = b_scale.contiguous().view(torch.uint8).reshape(-1)
    out = resolve_accum_out(out, beta, (M, N), a.device, out_dtype)
    beta_is_one = beta == 1.0
    # Keep the fp4 operands 2D (do NOT flatten): M*K/2 / N*K/2 exceed 2^31 int8s for
    # large M*K / N*K, which flydsl packs as an int32 dim (host CABI overflow). Both the
    # prologue G2S and the in-loop asm refill address off the rebased flat base
    # (make_fp8_rebased_tensor_and_srd), so the operand's own shape is irrelevant.
    a8 = a.contiguous().view(torch.int8)
    b8 = b.contiguous().view(torch.int8)

    ops = (a8, b8, a_raw, b_raw, a_sp, b_sp, M, N, stream)
    # k_real: the twins are checked (MatchBase) on the true K, so a pick holds for that K only.
    key = (M, N, Kw, _k_real, _row_b, out_fp16, scales_prepacked)

    def launch_of(cfg, accum=False, ksplit=1):
        return _mxfp4_fused_launch(
            cfg, M, N, Kw, _k_real, _row_b, out_fp16, scales_prepacked, _bn, _bm, accum=accum, ksplit=ksplit
        )

    entry = _GEMM_MXFP4.entry(
        key, lambda: _pick_mxfp4(key, M, N, Kw, scales_prepacked, launch_of, ops, out, beta_is_one)
    )
    if beta_is_one:
        entry = _GEMM_MXFP4.derived(
            key,
            True,
            entry,
            lambda e: _mxfp4_accum_entry(
                e, _mxfp4_accum_ksplit(M, N, Kw, _k_real, _bn, _bm), launch_of, out_fp16, scales_prepacked
            ),
        )
    if _rank_seed:
        # The seeded build reuses the plain pick: the race times an unseeded probe, so its TACCW
        # choice is the rank build's own (`_mxfp4_fused_launch`). The masked
        # fold is its own derived build, keyed on its keep factor (a literal in the kernel).
        entry = _GEMM_MXFP4.derived(
            key,
            ("rank", _rank_seed) if _rmk is None else ("rank_mask", _rmk),
            entry,
            lambda e: Entry(
                e.config,
                _mxfp4_fused_launch(
                    e.config,
                    M,
                    N,
                    Kw,
                    _k_real,
                    _row_b,
                    out_fp16,
                    scales_prepacked,
                    _bn,
                    _bm,
                    rank_seed=_rank_seed,
                    rank_mask_keep=_rmk,
                ),
                tuned=e.tuned,
            ),
        )
        _mask = (_rmask_u8,) if _rmk is not None else ()  # the masked build's extra MASK operand
        _GEMM_MXFP4.launch(
            entry, (a8, b8, out, a_raw, b_raw, a_sp, b_sp, M, N, rank_a, rank_b, *_mask, stream)
        )
        return out.t().contiguous() if trans_c else out
    _GEMM_MXFP4.launch(entry, _mxfp4_args(ops, out, scales_prepacked))
    return out.t().contiguous() if trans_c else out


_MXFP4_PRESHUF_LAUNCH_CACHE: dict = {}
_MXFP4_PRESHUF_COMPILED: dict = {}


def _mxfp4_canonical_scale_rows(a_scale, b_scale, K):
    """``(width, a_pitch, b_pitch)`` in bytes of the canonical E8M0 scale rows a contraction
    of ``K`` reads: ``width = K/32`` columns are read, rows are ``pitch = stride(0)`` apart.

    Turbo's MXFP4 quantisers pad the scale columns: the HIP quant to ``ceil(K/128)*4``, the
    FlyDSL dual quant likewise, so at ``K % 128 != 0`` a row holds more than ``K/32`` scales
    (``K = 202048``: 6316 for 6314). The pad scales are zero and so is the fp4 data under them,
    but only the first ``K/32`` columns belong to the contraction; the rest are skipped. Any
    column count from ``K/32`` up to the GEMM's 256-padded extent ``ceil(K/256)*8`` is
    accepted, which covers every padding the quantisers emit.
    """
    assert K % 64 == 0, f"K must be a multiple of 64, got {K}"
    width = K // 32
    max_cols = (K + 255) // 256 * 8
    for name, s in (("a", a_scale), ("b", b_scale)):
        assert s.dim() == 2 and s.element_size() == 1, (
            f"{name}_scale must be 2D E8M0, got {s.dtype} {tuple(s.shape)}"
        )
        assert width <= s.shape[1] <= max_cols, (
            f"scale K mismatch: {name}_scale has {s.shape[1]} columns, expected K/32 = {width} "
            f"(up to {max_cols} with the quantiser's padding) for K={K}; "
            f"a {tuple(a_scale.shape)}, b {tuple(b_scale.shape)}"
        )
        assert s.shape[0] <= 1 or s.stride(1) == 1, (
            f"{name}_scale rows must be contiguous, got strides {s.stride()}"
        )
    pitch = [s.stride(0) if s.shape[0] > 1 else s.shape[1] for s in (a_scale, b_scale)]
    return width, pitch[0], pitch[1]


def _get_mxfp4_preshuffle_launch(
    *, b_ilv, sc_row, src_unit, k128, block_n=256, block_m=256, src_pitch=0, tail_mask=False
):
    """The A+B scale preshuffle on its own, with no GEMM behind it. ``src_pitch`` as in
    `_build_mxfp4_preshuffle_kernel_ab` (0: the source rows are ``sc_row`` bytes apart)."""
    key = (b_ilv, sc_row, src_unit, k128, block_n, block_m, src_pitch, tail_mask)
    launch = _MXFP4_PRESHUF_LAUNCH_CACHE.get(key)
    if launch is not None:
        return launch

    pre_ab = _build_mxfp4_preshuffle_kernel_ab(
        b_ilv=b_ilv,
        byte_src=sc_row != k128 * 4 or bool(src_pitch),
        src_unit=src_unit,
        k128=k128,
        b_nt=block_n // 64,
        a_nt=block_m // 64,
        src_pitch=src_pitch,
        tail_mask=tail_mask,
    )
    pku, pblk = _mxfp4_preshuf_geom(k128)
    pgrid = _MXFP4_PRESHUF_FO * pblk * pku

    @flyc.jit
    def launch_mxfp4_preshuffle(
        A_raw: fx.Tensor,
        A_scale: fx.Tensor,
        B_raw: fx.Tensor,
        B_scale: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        qm = ceildiv(c_m, fx.Int32(block_m)) * fx.Int32(256)
        qn = ceildiv(c_n, fx.Int32(block_n)) * fx.Int32(256)
        grid_a = ceildiv(qm * fx.Int32(k128), pgrid)
        grid_b = ceildiv(qn * fx.Int32(k128), pgrid)
        pre_ab(
            A_raw,
            A_scale,
            B_raw,
            B_scale,
            qm,
            qn,
            c_m,
            c_n,
            fx.Int32(k128),
            grid_a,
            fx.Int32(sc_row),
        ).launch(grid=(grid_a + grid_b, 1, 1), block=(pblk, 1, 1), stream=stream)

    _MXFP4_PRESHUF_LAUNCH_CACHE[key] = launch_mxfp4_preshuffle
    return launch_mxfp4_preshuffle


def preshuffle_mxfp4_scales(
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    M: int,
    N: int,
    K: int,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    accum: bool = False,
) -> "tuple[torch.Tensor, torch.Tensor]":
    """Repack canonical E8M0 scales into the layout ``scales_prepacked=True`` reads back.

    For a caller that already holds canonical scales -- from the C++ quant, from a checkpoint,
    from anything that is not this file's quant kernel -- and wants to stop paying the repack
    on every launch. Worth a bit over 1% of the GEMM on the Llama training shapes.

    There are three supported ways to get the GEMM its scales, and none of them replaces
    another:

      * canonical throughout -- hand the GEMM ``[dim, K/32]`` and let it repack per launch.
        The default, and the only option when the shape is not known at quantisation time.
      * this function -- canonical scales in hand, packed once, reused across launches.
      * ``mxfp4_quant_kernel``'s ``pack_row`` -- the quant writes the packed layout directly,
        so nothing repacks at all. Needs the GEMM shape at quantisation time.

        a_sp, b_sp = preshuffle_mxfp4_scales(a_scale, b_scale, M, N, K)
        c = gemm_mxfp4_flydsl_kernel(a, a_sp, b, b_sp, scales_prepacked=True, k=K)

    ``M``/``N``/``K`` are the GEMM's logical extents -- the packed layout is tiled, so it is
    only meaningful against the shape it was packed for. A packed scale tensor is flat and no
    longer carries the contraction, hence the explicit ``k`` at the call.

    The scales may carry more than ``K/32`` columns, as the quantisers emit them when
    ``K % 128 != 0`` (see `_mxfp4_canonical_scale_rows`): the first ``K/32`` are packed and the
    rest are not read, so a quantiser's scales go in as they are, with the true ``K``.
    """
    sc_row, a_pitch, b_pitch = _mxfp4_canonical_scale_rows(a_scale, b_scale, K)
    if a_pitch != b_pitch:
        # One launch reads both operands at one row stride: give both their bare K/32 rows.
        a_scale = a_scale[:, :sc_row].contiguous()
        b_scale = b_scale[:, :sc_row].contiguous()
        a_pitch = sc_row
    src_pitch = 0 if a_pitch == sc_row else a_pitch
    Kw = (K + 255) // 256 * 256
    k_real = None if K == Kw else K
    out_fp16 = out_dtype == torch.float16
    # The GEMM picks its tile from the shape alone, and the tile decides both the interleave
    # and how many rows/columns one packed group covers -- so the same pick drives the pack here.
    block_n = _mxfp4_pick_block_n(M, N, Kw)
    block_m = _mxfp4_pick_block_m(M, N, Kw)
    ilv = mxfp4_packed_scale_ilv(Kw, out_fp16=out_fp16, accum=accum, k_real=k_real, block_n=block_n)
    k128 = Kw // 128
    # A load must neither cross the row's K/32 end nor straddle two rows. A padded row whose
    # pitch is a whole number of dwords (the quantisers' ceil(K/128)*4) takes dword loads and
    # clears the pad bytes of its last dword (`_load_sc_dwords`'s tail_mask): same bytes, a
    # quarter / half of the load instructions of the width-limited 1- / 2-byte path.
    tail_mask = bool(src_pitch) and a_pitch % 4 == 0 and sc_row % 4 != 0
    src_unit = 4 if tail_mask else _mxfp4_sc_unit(math.gcd(sc_row, a_pitch))
    launch = _get_mxfp4_preshuffle_launch(
        b_ilv=ilv,
        sc_row=sc_row,
        src_unit=src_unit,
        k128=k128,
        block_n=block_n,
        block_m=block_m,
        src_pitch=src_pitch,
        tail_mask=tail_mask,
    )
    a_sp = torch.empty(ceildiv(M, block_m) * 256 * k128, dtype=torch.int32, device=a_scale.device)
    b_sp = torch.empty(ceildiv(N, block_n) * 256 * k128, dtype=torch.int32, device=b_scale.device)
    # This kernel repacks a few MB of scale bytes, so calling the launch directly makes the call
    # all dispatch -- its host time swamps the work, and the GEMM it feeds. Go through the
    # compiled object (see ``run_compiled``). The launch derives its grid and its qm/qn from
    # c_m/c_n, so those two are baked into the artifact and join the launch cache's own key.
    run_compiled(
        _MXFP4_PRESHUF_COMPILED,
        (ilv, sc_row, k128, block_n, block_m, M, N, src_unit, src_pitch, tail_mask),
        launch,
        a_scale.view(torch.int8),
        a_sp,
        b_scale.view(torch.int8),
        b_sp,
        M,
        N,
        torch.cuda.current_stream(),
    )
    return a_sp, b_sp


def dense_glu_epi_quant_supported(K: int, I: int, M: int = 0, out_dtype=torch.bfloat16) -> bool:
    """Whether :func:`gemm_mxfp4_glu_quant_flydsl_kernel` covers this shape.

    Dense ``_CSTORE`` (needed by ``StoreCSwiGLUQuant``) wants KI>=4 and an even
    K-loop or a trailing 128-K, plus I on a 64-col band. Llama-3.1-8B
    ``K=4096, I=14336, M=32768`` passes. Grouped ``glu_epi_quant_supported``
    rejects this K.
    """
    if out_dtype != torch.bfloat16 or I % 64 or (M and M % 256):
        return False
    Kw = (K + 255) // 256 * 256
    KI = Kw // 256
    if KI < 4:
        return False
    if KI % 2 == 0:
        return True
    return ceildiv(K, 128) == 2 * KI - 1


# One blocking per shape, the dense NT heuristic's; nothing is raced.
_GEMM_MXFP4_GLU_QUANT = Op("gemm_mxfp4_glu_quant", compile=_ONCE)
_GEMM_MXFP4_DGLU_QUANT = Op("gemm_mxfp4_dglu_quant", compile=_ONCE)


def _glu_quant_entry(cfg, key, glu, tuned=True):
    """``glu`` False is the dgrad. ``row_only`` (key[8]) builds the row-pair-only epilogue."""
    M, I, K, row_b, row_use_sr, col_use_sr, activation, clamp_limit, row_only = key
    gm, gn, xcd, wlv, elgk = cfg
    Kw = (K + 255) // 256 * 256
    launch = _get_mxfp4_fused_launch(
        Kw,
        gm,
        xcd,
        gn,
        wlv,
        elgk,
        taccw=False,
        coop=False,
        out_fp16=False,
        beta_is_one=False,
        n_tail=0 if glu else I % 256,
        k_real=None if K == Kw else K,
        row_bytes=row_b,
        mn=(M, I),
        glu=glu,
        glu_i=I,
        glu_act_quant=glu,
        dglu=not glu,
        dglu_act_quant=not glu,
        epi_row_sr=row_use_sr,
        epi_col_sr=col_use_sr,
        epi_activation=activation,
        epi_clamp_limit=clamp_limit,
        dglu_row_only=row_only and not glu,
        glu_row_only=row_only and glu,
    )
    return Entry(cfg, launch, tuned=tuned)


def _pick_glu_quant(op, key, glu):
    """The pick is the shape's static blocking, (group_m, group_n, num_xcds, wlv, elgk):
    `_mxfp4_glu_config` for the glu build, `_mxfp4_dglu_config` for the dgrad."""
    M, I, K = key[:3]
    Kw = (K + 255) // 256 * 256
    cfg = _mxfp4_glu_config(M, I, Kw) if glu else (*_mxfp4_dglu_config(M, I, Kw, row_only=key[8]), 10, 9)
    space = staged(Reference(lambda _prev: [cfg], check=None), base=cfg)
    build = op.build(lambda c: _glu_quant_entry(c, key, glu))
    res = op.pick(key, space, probe=NoArgs(), build=build)
    return build.winner(res)


def _mxfp4_glu_config(M, I, Kw):
    """glu-only (group_m, group_n, num_xcds, wlv, elgk). glu tiles are 128 gate (+128 up)
    columns, so group_n counts 128-wide tiles over an I // 128 grid."""
    gm, gn, xcd = _mxfp4_nt_config(M, I, Kw)
    if M == 8192 and I == 28672 and Kw == 8192:
        # llama2-70b fc1 (32 x 224 grid of 128-col tiles), graph replay, 100 iters x3:
        # (4, 8, 8) 1.528 ms vs the BN256 pick (4, 14, 8) 1.543; (2, 8) 1.528, (8, 8) 1.539,
        # (4, 4) 1.542, (8, 4) 1.542, (4, 0) 1.535-1.59, (4, 2) 1.597, (4, 16) 1.542,
        # (16, *) >= 1.589, (32, 1) 1.783; xcd 4 1.532, 16 1.537, 2 1.549, 1 1.584, 32 1.614.
        # (wlv, elgk) in (6..14, 5..13) all within 0.3% of (10, 9).
        gm, gn, xcd = 4, 8, 8
    return gm, gn, xcd, 10, 9


def gemm_mxfp4_glu_quant_flydsl_kernel(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    l1: torch.Tensor,
    probs: torch.Tensor,
    row_out: torch.Tensor,
    row_sc: torch.Tensor,
    col_out: torch.Tensor,
    col_sc: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    row_use_sr: bool = False,
    col_use_sr: bool = False,
    scale_rounding_mode: int = 0,
    activation: str = "silu",
    clamp_limit=None,
    row_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense MXFP4 NT GEMM + StoreCSwiGLUQuant: act never hits BF16 HBM.

    Writes ``l1[M, 2I]`` BF16 and the row/col MXFP4 pair fc2 / wgrad consume.
    ``row_only=True`` runs a build that writes only ``l1`` and the row pair (its own
    binary: the unswapped K-loop with an MFMA-transpose register row-quant epilogue);
    ``col_out`` / ``col_sc`` are then never written (placeholders are fine).
    """
    from primus_turbo.flydsl.quantization.mxfp4_quant_kernel import (
        _mxfp4_scale_rounding_bias,
        _next_sr_seed,
    )

    assert a.dim() == 2 and b.dim() == 2, "a, b must be 2D"
    assert out_dtype == torch.bfloat16, "fused act quant is bf16-accumulator only"
    assert (not trans_a) and trans_b, "mxfp4 glu FlyDSL GEMM is NT only"

    a, b = _fp4_pitched(a), _fp4_pitched(b)
    if a.shape[1] != b.shape[1]:  # one pitch serves both operands here
        kh = a_scale.shape[1] * 16
        a, b = a[:, :kh].contiguous(), b[:, :kh].contiguous()
    M, Kb_a = a.shape
    two_i, Kb_b = b.shape
    assert two_i % 2 == 0, f"B rows must be 2I (gate||up), got {two_i}"
    I = two_i // 2
    K = a_scale.shape[1] * 32
    assert dense_glu_epi_quant_supported(K, I, M, out_dtype), (
        f"dense glu-quant epilogue does not cover K={K} I={I} M={M} dtype={out_dtype}"
    )
    assert b_scale.shape[1] * 32 == K
    assert a_scale.shape[0] == M and b_scale.shape[0] == two_i
    assert Kb_a == Kb_b
    assert l1.shape == (M, two_i) and l1.dtype == out_dtype
    assert probs.shape == (M,) and probs.dtype == torch.float32

    M_pad = ceildiv(M, 256) * 256
    stream = torch.cuda.current_stream()
    Kw = (K + 255) // 256 * 256
    _row_b = None if Kb_a == K // 2 else Kb_a
    a_sp, b_sp = _get_mxfp4_scale_ws(M, two_i, Kw, a.device)
    a_raw = a_scale.contiguous().view(torch.uint8).reshape(-1)
    b_raw = b_scale.contiguous().view(torch.uint8).reshape(-1)
    a8 = a.contiguous().view(torch.int8)
    b8 = b.contiguous().view(torch.int8)

    sr_seed = _next_sr_seed() if (row_use_sr or col_use_sr) else 0
    scale_rounding_bias = _mxfp4_scale_rounding_bias(scale_rounding_mode)
    fused_args = (
        a8,
        b8,
        l1,
        a_raw,
        b_raw,
        a_sp,
        b_sp,
        M,
        I,
        probs,
        row_out.view(torch.int32),
        row_sc.view(torch.uint8),
        col_out.view(torch.int32),
        col_sc.view(torch.uint8),
        M_pad,
        sr_seed,
        scale_rounding_bias,
        stream,
    )
    key = (M, I, K, _row_b, row_use_sr, col_use_sr, activation, clamp_limit, bool(row_only))
    entry = _GEMM_MXFP4_GLU_QUANT.entry(key, lambda: _pick_glu_quant(_GEMM_MXFP4_GLU_QUANT, key, True))
    _GEMM_MXFP4_GLU_QUANT.launch(entry, fused_args)
    return l1, row_out, row_sc, col_out, col_sc


def dense_dglu_epi_quant_supported(K: int, I: int, M: int = 0, out_dtype=torch.bfloat16) -> bool:
    """Whether :func:`gemm_mxfp4_dglu_quant_flydsl_kernel` covers this shape.

    dGLU does not need ``_CSTORE`` (it stages after the mainloop). A row-wise
    MX block of 32 columns must not straddle the dg/du halves of ``grad_l1``,
    so ``I % 32 == 0``. Llama-3.1-8B ``I=14336`` passes. ``K`` is free.
    """
    del K
    if out_dtype != torch.bfloat16 or I % 32 or (M and M % 256):
        return False
    return True


def _mxfp4_dglu_config(M, I, Kw, row_only=False):
    """dglu-only (group_m, group_n, num_xcds); the other paths keep _mxfp4_nt_config."""
    gm, gn, xcd = _mxfp4_nt_config(M, I, Kw)
    if row_only and M == 8192 and I == 28672 and Kw == 8192:
        # The row-only build (eager, 7 alternating pairs): (4, 56, 8) 0.8323-0.8344 ms vs
        # (4, 28, 8) 0.8343-0.8430; (4, 112) 0.834, (8, 56) 0.835, (2, 56) 0.849, (4, 0) 0.836-0.845.
        return 4, 56, 8
    if M == 8192 and I == 28672 and Kw == 8192:
        # llama2-70b fc2 dgrad (32 x 112 grid), graph replay, 200 iters x2-8 alternating:
        # (4, 28, 8) 0.954-0.957 ms vs the shared BN256 pick (4, 14, 8) 0.957-0.960; (4, 16) 0.957,
        # (8, 14) 0.956, (2, 14) 0.967, (4, 7) 0.963, (8, 7) 0.966, (4, 0) 0.969, (16, 14) 1.005,
        # (8, 28) 0.963, (2, 28) 0.966, (4, 56) 0.961-0.965, xcd 4/16 0.965-0.968.
        gm, gn, xcd = 4, 28, 8
    return gm, gn, xcd


def gemm_mxfp4_dglu_quant_flydsl_kernel(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    l1: torch.Tensor,
    probs: torch.Tensor,
    grad_probs: torch.Tensor,
    row_out: torch.Tensor,
    row_sc: torch.Tensor,
    col_out: torch.Tensor,
    col_sc: torch.Tensor,
    *,
    trans_a: bool = False,
    trans_b: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    row_use_sr: bool = False,
    col_use_sr: bool = False,
    scale_rounding_mode: int = 0,
    activation: str = "silu",
    clamp_limit=None,
    row_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense MXFP4 NT dgrad + dSwiGLU + dual-quant of ``grad_l1``.

    ``a`` is fc2 ``dY`` row-quant, ``b`` is ``w2`` col-quant. Accumulator is
    ``dact[M, I]``; ``grad_l1[M, 2I]`` never hits BF16 HBM.

    ``row_only=True`` runs a build that computes and writes only the row pair: the col
    pair is never computed (``col_out`` / ``col_sc`` are placeholders that are never
    touched), and neither is ``grad_probs`` (the row-only caller drops it; it is left as
    passed in). ``probs`` still scales the gradient.
    """
    from primus_turbo.flydsl.quantization.mxfp4_quant_kernel import (
        _mxfp4_scale_rounding_bias,
        _next_sr_seed,
    )

    assert a.dim() == 2 and b.dim() == 2, "a, b must be 2D"
    assert out_dtype == torch.bfloat16
    assert (not trans_a) and trans_b, "mxfp4 dglu FlyDSL GEMM is NT only"

    a, b = _fp4_pitched(a), _fp4_pitched(b)
    if a.shape[1] != b.shape[1]:  # one pitch serves both operands here
        kh = a_scale.shape[1] * 16
        a, b = a[:, :kh].contiguous(), b[:, :kh].contiguous()
    M, Kb_a = a.shape
    I, Kb_b = b.shape
    K = a_scale.shape[1] * 32
    assert dense_dglu_epi_quant_supported(K, I, M, out_dtype), (
        f"dense dglu-quant epilogue does not cover K={K} I={I} M={M} dtype={out_dtype}"
    )
    assert b_scale.shape[1] * 32 == K
    assert a_scale.shape[0] == M and b_scale.shape[0] == I
    assert Kb_a == Kb_b
    assert l1.shape == (M, 2 * I) and l1.dtype == out_dtype
    assert probs.shape == (M,) and probs.dtype == torch.float32
    n_n = ceildiv(I, 256)
    assert grad_probs.shape == (n_n, M) and grad_probs.dtype == torch.float32
    if row_only and I % 256:
        # The row-only epilogue covers the wide layout only; elsewhere run the full build
        # into private col buffers and leave the caller's placeholders untouched.
        from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl import _alloc_dense_act_buffers

        _ro, _rs, co_tmp, cs_tmp = _alloc_dense_act_buffers(M, 2 * I, a.device)
        del _ro, _rs
        gemm_mxfp4_dglu_quant_flydsl_kernel(
            a,
            a_scale,
            b,
            b_scale,
            l1,
            probs,
            grad_probs,
            row_out,
            row_sc,
            co_tmp,
            cs_tmp,
            trans_a=trans_a,
            trans_b=trans_b,
            out_dtype=out_dtype,
            row_use_sr=row_use_sr,
            col_use_sr=col_use_sr,
            scale_rounding_mode=scale_rounding_mode,
            activation=activation,
            clamp_limit=clamp_limit,
        )
        return row_out, row_sc, col_out, col_sc
    row_only = bool(row_only)

    M_pad = ceildiv(M, 256) * 256
    stream = torch.cuda.current_stream()
    Kw = (K + 255) // 256 * 256
    _row_b = None if Kb_a == K // 2 else Kb_a
    a_sp, b_sp = _get_mxfp4_scale_ws(M, I, Kw, a.device)
    a_raw = a_scale.contiguous().view(torch.uint8).reshape(-1)
    b_raw = b_scale.contiguous().view(torch.uint8).reshape(-1)
    a8 = a.contiguous().view(torch.int8)
    b8 = b.contiguous().view(torch.int8)

    sr_seed = _next_sr_seed() if (row_use_sr or col_use_sr) else 0
    scale_rounding_bias = _mxfp4_scale_rounding_bias(scale_rounding_mode)
    fused_args = (
        a8,
        b8,
        l1,
        a_raw,
        b_raw,
        a_sp,
        b_sp,
        M,
        I,
        probs,
        grad_probs,
        row_out.view(torch.int32),
        row_sc.view(torch.uint8),
        col_out.view(torch.int32),
        col_sc.view(torch.uint8),
        M_pad,
        sr_seed,
        scale_rounding_bias,
        stream,
    )
    key = (M, I, K, _row_b, row_use_sr, col_use_sr, activation, clamp_limit, row_only)
    entry = _GEMM_MXFP4_DGLU_QUANT.entry(key, lambda: _pick_glu_quant(_GEMM_MXFP4_DGLU_QUANT, key, False))
    _GEMM_MXFP4_DGLU_QUANT.launch(entry, fused_args)
    return row_out, row_sc, col_out, col_sc
