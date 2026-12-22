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

"""Native FlyDSL AdaLN modulation GEMMs (skinny M, gfx950): no inline asm.

The kernels behind :mod:`primus_turbo.flydsl.gemm.adaln_gemm_kernel`, with its contract:

* ``fwd``:   ``out[M, N] = x[M, K] @ w[N, K]^T + bias``
* ``dgrad``: ``out[M, K] = dy[M, N] @ w[N, K]``
* ``wgrad``: ``out[N, K] = dy[M, N]^T @ x[M, K]``

bf16 in and out, fp32 accumulation, deterministic. The kernels take M <= 64, K a multiple of 128, N a multiple of
256; the shapes they are used for (where they measured at least as fast as hipBLASLt) are
``adaln_gemm_kernel.adaln_gemm_supported``. M is padded to the M tile ``MP`` (32 for M <= 32, else 64): rows
past M read as zeros (they lie past the end of the operand's buffer resource) and their stores are dropped (past the
end of the output's), so the kernels never touch memory outside the operands. Every configuration comes from a rule
on (M, N, K) and the CU count (``_fwd_rule``, ``_dgrad_splits``; the wgrad has one). At M 32, K 3072, N 9216 / 18432
the rule gives the configurations tuned for those shapes, and the kernels keep the summation order of hipBLASLt's
kernels there (the MFMA, the 32 K values of each MFMA and their lane slots, the order of the K steps, the K-split
boundaries and the order the splits are summed in); see "Summation order" below.

Design (all ``v_mfma_f32_16x16x32_bf16``; a lane of a 16x16x32 operand holds 8 consecutive K values,
lane group ``g = lane // 16`` the K values ``[8g, 8g + 8)`` of the step):

* **fwd** -- one workgroup per ``BN`` output columns, ``BN / (16 NT)`` waves; a wave owns ``16 * NT`` columns and
  all ``MP`` rows (``MP / 16 x NT`` accumulator tiles), the whole K. ``w`` and ``x`` go straight from global
  memory into the MFMA operand registers (``buffer_load_dwordx4``, no LDS, no barriers); the K loop is unrolled and
  the loads of step ``i + PF`` are issued before the MFMAs of step ``i``, fenced with ``sched_barrier`` so that the
  backend keeps ``PF`` steps in flight. ``w`` is read once; ``x`` (L2-resident) once per wave. Bias in the epilogue.
* **fwd, LDS-staged** (``STG`` >= 2, the default: ``_fwd_lds_launcher``) -- ``2 BN / (16 NT)`` waves share the
  workgroup's ``w`` columns and ``x`` through ``STG`` LDS stages of ``SK`` K values, filled by LDS-DMA in whole
  rows (full 128-byte lines, 16-byte chunks XOR-swizzled for conflict-free ``ds_read_b128``), one barrier per stage;
  the stages are separate LDS arrays so that the backend does not wait for every DMA in flight before a read. A wave
  owns one row half (``MP / 32`` row tiles) and ``NT`` column tiles. ``w`` is *not* loaded ``nt`` (slower here).
* **dgrad** -- a stream-K split: ``K / 128`` output tiles of ``MP`` x 128 times ``S`` slices of N, one workgroup
  each, 2 waves of ``MP`` x 64 (``CPL`` 4) or 1 of ``MP`` x 128 (``CPL`` 8, the default).
  ``w[n, k]`` is read with ``k`` contiguous, so a lane loads ``CPL`` columns of 8 consecutive rows (8 x
  ``buffer_load_dwordx2`` / ``x4``, full 128-byte lines per row) and the MFMA B operands of ``CPL`` column
  tiles are assembled from them in registers. Each wave writes its fp32 partial; a second launch sums the
  partials in slice order (hipBLASLt's PostGSU16; default), or (``FUSED``) the last wave to finish a
  (tile, wave) -- a device-scope counter, reset by that wave -- does. The fused tail costs an agent-scope
  release (``buffer_wbl2``: an L2 writeback) per wave and an L2 invalidate plus ``8 * CPL / 4`` serialised
  partial round trips in the last wave, which made it slower than the second launch in our measurements.
* **wgrad** -- the micro-batch is the MFMA's K: ``MP / 32`` MFMAs per output (one at M <= 32); a 128 x 256 (K x N)
  block per workgroup, 4 waves of 64 N columns; ``x`` and ``dy`` are read 4 columns x 8 rows per lane like the
  dgrad's ``w``; 32 B contiguous ``bf16`` per lane per row, stored as 64 contiguous bytes per row and instruction
  (``STORE64``, the default). fp32 denormals are flushed (MODE register, set by the intrinsic
  ``llvm.amdgcn.s.setreg``), as in hipBLASLt's kernel.

Configuration rule (``CUS`` compute units; the defaults, a ``cfg`` prefix overrides them for sweeps):

* fwd: ``BN`` = the smallest multiple of 32 that divides N and keeps the grid ``N / BN`` within one workgroup per
  CU (when none does, as for N 18432 on 64 CUs: the largest one <= 256 that divides N, a grid of more workgroups
  than CUs); ``NT = BN / 32`` (4 waves); ``STG = min(4, stages that fit in 160 KiB)`` of ``SK`` 128; the K blocks start
  rotated per workgroup (hipBLASLt's StaggerU 8, stagger tile = ``BN``) when K is a multiple of 256 and the grid
  covers at least 3/4 of the CUs.
* dgrad: ``S`` slices, at most one workgroup per CU: ``min(CUS // (K / 128), N / 1024)`` (slices of at least 8 blocks
  of 128 rows of N) when that grid covers at least 3/4 of the CUs, else ``min(CUS // (K / 128), N / 512)`` (at least
  4 blocks); one wave of 128 columns (``CPL`` 8), register prefetch 2, the two-launch reduce.
* wgrad: ``STORE64`` with the ``x`` tile through LDS.

Summation order (hipBLASLt's at M 32, K 3072, N 9216 / 18432; the same construction elsewhere):

* fwd: one MFMA chain per output over the K steps in increasing K inside each 256-wide K block; with the stagger the
  blocks in the order ``(b + s) % (K / 256)``, ``s = (n // BN) % 8`` (N 18432: BN 96, hipBLASLt's StaggerU 8; N 9216:
  no stagger); ``bf16(acc + float(bias))`` (round to nearest even).
* dgrad: slice ``q`` of tile ``t`` sums the 128-row blocks ``[q * b + min(q, e), ...)`` of N (``b, e = divmod(N /
  128, S)``; N 18432: S 10, ``b = 14, e = 4``; N 9216: S 9, ``b = 8, e = 0``) as one MFMA chain in increasing N; the
  output is ``bf16(((0 + p0) + p1) + ...)`` in slice order.
* wgrad: one MFMA chain per output over the micro-batch rows in increasing order, fp32 denormals flushed, ``bf16``
  RNE.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils import buffer_ops

CUS = 256  # compute units of a gfx950 (MI350X / MI355X): the rule's default when no device is given
_OOB = 0x7FFFFFFF  # a byte offset past every buffer: the load returns 0


def _mp(M):
    """The M tile: rows padded to 32 (M <= 32) or 64."""
    return 32 if M <= 32 else 64


# ── configurations ───────────────────────────────────────────────────────────
# Per pass a tuple of scalars (they select generated code, so they are lru_cache keys and closure scalars of
# the FlyDSL kernels -- never a dict / dataclass, which FlyDSL's cache key skips):
#   fwd   (BN columns per workgroup, NT 16-column tiles per wave, PF steps of register prefetch, WNT, LDS, STG, SK)
#   dgrad (PF, CPL columns per lane: 4 -> 2 waves of 64 columns, 8 -> 1 wave of 128, FUSED, WNT, LDS, DSTG, DSS)
#   wgrad (STORE64, LDS, XLDS)
# WNT: ``w`` loaded non-temporal (``nt``, as hipBLASLt's forward); LDS: dynamic LDS bytes requested
# at launch and not used (an occupancy limit: > 80 KiB keeps one workgroup per CU, as hipBLASLt's
# LDS does); FUSED: the dgrad's reduce in the same launch (last-arriving wave) instead of a second launch;
# STORE64: wgrad stores 64 contiguous bytes per output row and instruction (hipBLASLt's pattern)
# instead of 4 x 16 B at a 32-byte stride.
# ``cfg`` arguments of the entries override a prefix of the tuple (sweeps). None of the fields changes the
# summation order: that is fixed by the shape (the forward's stagger, the dgrad's K split).
# Defaults (the rule in the module docstring), picked from sweeps of device time alone and under a concurrent 64-CTA
# all-gather / reduce-scatter: the LDS-staged forward (faster than the register kernel); the two-launch dgrad (faster
# than FUSED) with one wave of 128 columns (CPL 8: best under the all-gather) and register prefetch 2; the LDS-staged
# dgrad is not the default; wgrad STORE64 with the x tile through LDS and no LDS reservation.
_DGRAD = (2, 8, 0, 0, 0, 0, 4)
_WGRAD = (1, 0, 1)
_LDS_MAX = 160 * 1024
_SK = 128  # the forward's K values per LDS stage
_DEEP, _SHALLOW = 8, 4  # the dgrad's minimum slice depths, in 128-row blocks of N


def _fwd_rule(M, N, K, cus=CUS):
    """(the default forward config, the stagger tile: 0 = none) for (M, N, K) on ``cus`` CUs.

    ``BN`` is the smallest multiple of 32 (<= 256) that divides N and keeps the grid within one workgroup per CU.
    When no such ``BN`` exists (N / 256 > ``cus``, e.g. N 18432 on a 64-CU compute partition) it is the largest
    multiple of 32 (<= 256) that divides N and fits two LDS stages: the grid then has more workgroups than CUs,
    which the kernels allow (one workgroup per ``BN`` columns, no persistence or CU-count assumption)."""
    mp = _mp(M)

    def fits(b):  # N tiles by b, and at least 2 LDS stages fit
        return N % b == 0 and _LDS_MAX // ((b + mp) * 2 * _SK) >= 2

    bn = next((b for b in range(32, 257, 32) if N % b == 0 and N // b <= cus), None)
    if bn is None:
        bn = next((b for b in range(256, 31, -32) if fits(b)), None)
    if bn is None:
        raise ValueError(f"adaln native fwd: no column block for N {N} on {cus} CUs")
    stg = min(4, _LDS_MAX // ((bn + mp) * 2 * _SK))
    stagger = bn if K % 256 == 0 and 4 * (N // bn) >= 3 * cus else 0
    return (bn, bn // 32, 0, 0, 0, stg, _SK), stagger


def _dgrad_splits(M, N, K, cus=CUS):
    """The dgrad's K split S (part of the summation order): at most one workgroup per CU; slices of at least 8
    blocks of 128 rows of N while that still occupies 3/4 of the CUs, else of at least 4 (fewer partials to sum
    against more workgroups streaming ``w``)."""
    tiles = K // 128
    deep = min(cus // tiles, N // (128 * _DEEP))
    if 4 * tiles * deep >= 3 * cus:
        return deep
    return max(1, min(cus // tiles, N // (128 * _SHALLOW)))


def _override(default, cfg, name):
    """``default`` with a prefix replaced by ``cfg`` (a tuple)."""
    if cfg is None:
        return tuple(default)
    cfg = tuple(int(v) for v in cfg)
    if len(cfg) > len(default):
        raise ValueError(f"adaln native: the {name} config takes at most {len(default)} values, got {cfg}")
    return cfg + tuple(default[len(cfg) :])


def _check_lds(lds):
    if not 0 <= lds <= _LDS_MAX:
        raise ValueError(f"adaln native: LDS reservation {lds} not in [0, {_LDS_MAX}]")


def _fwd_cfg(M, N, K, cfg=None, cus=CUS):
    """(BN, NT, PF, WNT, LDS, STG, SK) for (M, N, K); ``cfg`` (a prefix) overrides. STG 0: the
    register kernel; STG >= 2: the LDS-staged kernel with STG stages of SK K values (PF, LDS unused)."""
    default, st = _fwd_rule(M, N, K, cus)
    bn, nt, pf, wnt, lds, stg, sk = _override(default, cfg, "fwd")
    if (N // bn) * bn != N or bn % (16 * nt):
        raise ValueError(f"adaln native fwd: BN {bn} / NT {nt} do not tile N {N}")
    if st and (st % bn if stg else st % (16 * nt)):
        raise ValueError(
            f"adaln native fwd: a workgroup's (wave's) columns must stay inside one {st}-column stagger tile"
        )
    if stg:
        nw, skb = 2 * (bn // 16) // nt, 2 * sk
        stage = (bn + _mp(M)) * skb
        if (
            stg < 2
            or sk not in (32, 64, 128, 256)
            or K % sk
            or stage % (1024 * nw)
            or (bn * skb) % (1024 * nw)
        ):
            raise ValueError(
                f"adaln native fwd: LDS stages {stg} x K {sk} do not fit BN {bn} / NT {nt} / K {K}"
            )
        _check_lds(stg * stage)  # the stage arrays (the LDS field is the register kernel's reservation)
    _check_lds(lds)
    return bn, nt, pf, wnt, lds, stg, sk


def _dgrad_cfg(M, N, K, cfg=None):
    """(PF, CPL, FUSED, WNT, LDS, DSTG, DSS); ``cfg`` (a prefix) overrides. The K split (``_dgrad_splits``) is
    part of the summation order and not a knob. DSTG 0: ``w`` straight into registers PF steps ahead; DSTG >= 2:
    ``w`` through DSTG LDS stages of DSS MFMA steps (LDS-DMA, one wave of CPL 8, two launches; PF then prefetches
    only ``dy``)."""
    pf, cpl, fused, wnt, lds, dstg, dss = _override(_DGRAD, cfg, "dgrad")
    if cpl not in (4, 8):
        raise ValueError(f"adaln native dgrad: CPL must be 4 or 8, got {cpl}")
    if dstg:
        if dstg < 2 or cpl != 8 or fused or dss not in (1, 2, 4) or dstg * dss * 8192 > _LDS_MAX:
            raise ValueError(
                f"adaln native dgrad: LDS stages {dstg} x {dss} steps need CPL 8, unfused, <= 160 KiB"
            )
        lds = dstg * dss * 8192
    _check_lds(lds)
    return pf, cpl, fused, wnt, lds, dstg, dss


def _wgrad_cfg(M, N, K, cfg=None):
    """(STORE64, LDS, XLDS); ``cfg`` (a prefix) overrides. XLDS: the workgroup's x tile goes through LDS once
    (LDS-DMA, full rows) instead of once per wave."""
    store64, lds, xlds = _override(_WGRAD, cfg, "wgrad")
    _check_lds(lds)
    return store64, lds, xlds


# ── helpers (traced inside the kernels) ──────────────────────────────────────


def _i32(v):
    return fx.as_ir_value(fx.Int32(v)) if isinstance(v, int) else buffer_ops._as_i32(v)


_AUX_NT = 2  # buffer instruction cache policy (gfx942/950): bit 0 sc0, bit 1 nt, bit 4 sc1


def _load(rsrc, voff, ndw, soff=0, mask=None, dtype=None, aux=0):
    """``buffer_load`` of ``ndw`` dwords per lane at byte offset ``voff`` (+ the uniform ``soff``); a false
    ``mask`` moves the lane past the buffer (the load returns zeros); ``aux`` the cache policy bits. Returns
    ``vector<ndw x i32>``."""
    off = _i32(voff)
    if mask is not None:
        off = _arith.select(fx.as_ir_value(mask), off, _i32(_OOB))
    i32 = ir.IntegerType.get_signless(32)
    ty = i32 if ndw == 1 else ir.VectorType.get([ndw], i32)
    if dtype is not None:
        ty = dtype
    return rocdl.raw_ptr_buffer_load(ty, fx.as_ir_value(rsrc), off, _i32(soff), aux=buffer_ops._aux_attr(aux))


def _store(data, rsrc, voff, soff=0):
    rocdl.raw_ptr_buffer_store(
        fx.as_ir_value(data), fx.as_ir_value(rsrc), _i32(voff), _i32(soff), aux=buffer_ops._aux_attr(0)
    )


def _bf16x(v32):
    """``vector<n x i32>`` -> ``vector<2n x bf16>``."""
    return Vec(v32).bitcast(fx.BFloat16)


def _mfma(a, b, c):
    """``c + a @ b`` on one 16x16x32 bf16 tile: ``a`` rows = D rows, ``b`` columns = D columns."""
    res = Vec.make_type(4, fx.Float32)
    return Vec(
        rocdl.mfma_f32_16x16x32_bf16(res, [fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(c), 0, 0, 0])
    )


def _gather8(rows, t):
    """MFMA operand from 8 row vectors (``rows[i]``: ``vector<4 x bf16>``, 4 consecutive columns of row i):
    element ``i`` = column ``t`` of row ``i`` (8 consecutive rows of one column)."""
    return Vec.from_elements([rows[i][t] for i in range(8)], fx.BFloat16)


def _wave_id(tid):
    """The wave index as a wave-uniform (SGPR) value: thread_idx // 64 is uniform per wave, but the backend
    cannot prove it, and a "divergent" buffer soffset would cost a waterfall loop per load."""
    return fx.Int32(rocdl.readfirstlane(T.i32, buffer_ops._as_i32(tid // 64)))


def _zeros4():
    return Vec.filled(4, 0.0, fx.Float32)


# ── forward ──────────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=None)
def _fwd_launcher(M, N, K, BN, NT, PF, ST, WNT=0, LDS=0):
    """Register forward (``STG`` 0); ``ST``: the stagger tile in columns (0: no stagger)."""
    MT = _mp(M) // 16  # row tiles
    KSTEPS = K // 32  # MFMA K steps (32 each)
    KBLOCKS = -(-K // 256)  # 256-wide K blocks (hipBLASLt's depth U)
    assert not ST or K % 256 == 0
    NW = BN // (16 * NT)
    threads = 64 * NW
    grid = N // BN
    WAUX = _AUX_NT if WNT else 0

    @flyc.kernel(name=f"adaln_fwd_native_m{M}n{N}k{K}_{BN}x{NT}p{PF}w{WNT}", known_block_size=[threads, 1, 1])
    def adaln_fwd_native(X: fx.Tensor, W: fx.Tensor, BIAS: fx.Tensor, OUT: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % 64
        r16 = lane % 16
        g = lane // 16
        n0 = fx.Int32(fx.block_idx.x) * BN  # this wave's first column
        if const_expr(NW > 1):
            n0 = n0 + _wave_id(tid) * (16 * NT)
        x_rsrc = buffer_ops.create_buffer_resource(X, num_records_bytes=M * K * 2)
        w_rsrc = buffer_ops.create_buffer_resource(W, num_records_bytes=N * K * 2)
        b_rsrc = buffer_ops.create_buffer_resource(BIAS, num_records_bytes=N * 2)
        o_rsrc = buffer_ops.create_buffer_resource(OUT, num_records_bytes=M * N * 2)

        # Lane bases (bytes): row (lane % 16) of each 16-row tile, K group 8 * (lane // 16).
        xv = [((h * 16 + r16) * K + g * 8) * 2 for h in range_constexpr(MT)]
        wv = [((n0 + t * 16 + r16) * K + g * 8) * 2 for t in range_constexpr(NT)]
        # K block order: hipBLASLt's StaggerU rotation (start block = the ST-column tile index mod 8).
        if const_expr(ST):
            s = (n0 // ST) % 8
            kboff = [((s + b) % KBLOCKS) * 512 for b in range_constexpr(KBLOCKS)]
        else:
            kboff = [b * 512 for b in range_constexpr(KBLOCKS)]

        def issue(i):
            b, j = divmod(i, 8)
            xs = [_load(x_rsrc, xv[h] + j * 64, 4, kboff[b]) for h in range_constexpr(MT)]
            ws = [_load(w_rsrc, wv[t] + j * 64, 4, kboff[b], aux=WAUX) for t in range_constexpr(NT)]
            return xs, ws

        # bias first (one bf16 per lane and column tile): its latency hides under the K loop
        bf16 = fx.BFloat16.ir_type
        ncol = [n0 + t * 16 + r16 for t in range_constexpr(NT)]
        braw = [_load(b_rsrc, ncol[t] * 2, 1, dtype=bf16) for t in range_constexpr(NT)]

        acc = [[_zeros4() for _ in range_constexpr(NT)] for _ in range_constexpr(MT)]
        q = {}
        for i in range_constexpr(min(PF, KSTEPS)):
            q[i] = issue(i)
        for i in range_constexpr(KSTEPS):
            if const_expr(i + PF < KSTEPS):
                q[i + PF] = issue(i + PF)
            rocdl.sched_barrier(0)
            xs, ws = q.pop(i)
            for h in range_constexpr(MT):
                for t in range_constexpr(NT):
                    acc[h][t] = _mfma(_bf16x(xs[h]), _bf16x(ws[t]), acc[h][t])
            rocdl.sched_barrier(0)

        # Epilogue: out[m, n] = bf16(acc + float(bias[n])); lane holds rows 16h + 4g + r of column n (rows past M:
        # past the output buffer, dropped).
        for t in range_constexpr(NT):
            bias = Vec.from_elements([braw[t]], fx.BFloat16).to(fx.Float32)[0]
            for h in range_constexpr(MT):
                v = (acc[h][t] + bias).to(fx.BFloat16)
                for r in range_constexpr(4):
                    m = h * 16 + g * 4 + r
                    _store(v[r], o_rsrc, (m * N + ncol[t]) * 2)

    @flyc.jit
    def launch(X: fx.Tensor, W: fx.Tensor, BIAS: fx.Tensor, OUT: fx.Tensor, stream: fx.Stream):
        adaln_fwd_native(
            X, W, BIAS, OUT, value_attrs={"rocdl.flat_work_group_size": f"{threads},{threads}"}
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), smem=LDS, stream=stream)

    return launch


def _swz(row, slots):
    """16-byte slot XOR of an LDS row (``slots`` 16-byte slots per row): the 16 lanes of a lane group (rows
    ``r16`` 0..15 of one tile, one slot) land in 16 different 16-byte bank groups."""
    if slots >= 16:
        return row % 16
    return (row // (16 // slots)) % slots


@functools.lru_cache(maxsize=None)
def _fwd_lds_launcher(M, N, K, BN, NT, ST, WNT, NST, SK):
    """LDS-staged forward (``STG`` = NST >= 2): ``NW = 2 BN / (16 NT)`` waves share the workgroup's ``BN``
    columns of ``w`` and all of ``x`` through ``NST`` LDS stages of ``SK`` K values each, filled by LDS-DMA
    (``buffer_load_dwordx4 ... lds``) in whole rows: one instruction moves ``1024 / (2 SK)`` complete row
    segments of ``2 SK`` bytes (full 128-byte lines), the source 16-byte chunks permuted by ``_swz`` so that the
    MFMA-layout ``ds_read_b128`` of 16 rows is free of bank conflicts. A wave owns row half ``wave % 2`` and
    ``NT`` column tiles (row tiles ``h + 2 i``, ``i < MP / 32``). One ``s_barrier`` per stage: wait for this wave's fill of stage ``b``, barrier (every
    wave's fill landed, every wave done reading stage ``b - 1``), refill stage ``b - 1`` with block ``b + NST -
    1``, then read and multiply stage ``b``. Summation order: as the register kernel (per output one MFMA chain
    in the StaggerU block order; ``ST`` the stagger tile, 0: none)."""
    MP = _mp(M)
    RT = MP // 32  # row tiles per wave
    KBLOCKS = -(-K // 256)
    assert not ST or K % 256 == 0
    NCT = BN // 16  # column tiles
    assert NCT % NT == 0
    NW = 2 * NCT // NT
    threads = 64 * NW
    grid = N // BN
    SKB = SK * 2  # bytes per row per stage
    SLOTS = SKB // 16
    ROWS = BN + MP  # w rows, then the MP x rows
    STAGE = ROWS * SKB
    NI = STAGE // 1024  # LDS-DMA instructions per stage
    RPI = 1024 // SKB  # rows per instruction
    WI = BN * SKB // 1024  # instructions of w (the rest are x)
    assert 1024 % SKB == 0 and NI % NW == 0 and WI % NW == 0 and 256 % SK == 0 and K % SK == 0
    NPW = NI // NW  # per wave per stage
    NB = K // SK  # stages over K
    SPB = 256 // SK  # stages per 256-wide K block (the StaggerU unit)
    STEPS = SK // 32  # MFMA steps per stage
    LDS = NST * STAGE
    assert NST >= 2 and LDS <= _LDS_MAX
    WAUX = _AUX_NT if WNT else 0

    @flyc.kernel(
        name=f"adaln_fwd_native_m{M}n{N}k{K}_lds{BN}x{NT}s{NST}k{SK}w{WNT}", known_block_size=[threads, 1, 1]
    )
    def adaln_fwd_native_lds(X: fx.Tensor, W: fx.Tensor, BIAS: fx.Tensor, OUT: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % 64
        r16 = lane % 16
        g = lane // 16
        wave = _wave_id(tid)
        h = wave % 2  # row half of x this wave multiplies (row tiles h + 2 i)
        ct0 = (wave // 2) * NT  # first column tile
        nb = fx.Int32(fx.block_idx.x) * BN  # the workgroup's first column
        x_rsrc = buffer_ops.create_buffer_resource(X, num_records_bytes=M * K * 2)
        w_rsrc = buffer_ops.create_buffer_resource(W, num_records_bytes=N * K * 2)
        b_rsrc = buffer_ops.create_buffer_resource(BIAS, num_records_bytes=N * 2)
        o_rsrc = buffer_ops.create_buffer_resource(OUT, num_records_bytes=M * N * 2)
        # one LDS array per stage: the backend can then tell a stage being read from the stage being filled
        # (LDS-DMA into an array the reads may alias makes it wait for every DMA in flight before each read)
        alloc = fx.SharedAllocator()
        stg = [alloc.allocate(STAGE).peek() for _ in range_constexpr(NST)]

        # K block order (StaggerU): stage b covers K bytes kboff[b // SPB] + (b % SPB) * SKB of each row
        if const_expr(ST):
            s = (nb // ST) % 8
            kboff = [((s + b) % KBLOCKS) * 512 for b in range_constexpr(KBLOCKS)]
        else:
            kboff = [b * 512 for b in range_constexpr(KBLOCKS)]

        # DMA: instruction i = j * NW + wave of a stage (rows i * RPI ..), lane -> (row, slot), source chunk
        # slot ^ swz(row). w rows first (instructions < WI), then x (rows past M: past the buffer, zeros).
        dvo = []
        for j in range_constexpr(NPW):
            i = wave * 1 + j * NW
            row = i * RPI + lane // SLOTS
            slot = lane % SLOTS
            chunk = slot ^ _swz_dyn(row, SLOTS)
            if const_expr(j * NW < WI):
                dvo.append((nb + row) * (K * 2) + chunk * 16)
            else:
                dvo.append((row - BN) * (K * 2) + chunk * 16)

        def fill(b):
            st = b % NST
            koff = kboff[b // SPB] + (b % SPB) * SKB
            for j in range_constexpr(NPW):
                dst = _lds_ptr(fx.Int32(fx.ptrtoint(stg[st].ptr)) + wave * 1024, j * NW * 1024)
                isw = j * NW < WI
                rocdl.raw_ptr_buffer_load_lds(
                    w_rsrc if const_expr(isw) else x_rsrc,
                    dst,
                    _i32(16),
                    _i32(dvo[j]),
                    _i32(koff),
                    _i32(0),
                    WAUX if const_expr(isw) else 0,
                )

        # reads: lane (r16, g) of step j reads chunk 4 j + g of its row at slot chunk ^ swz(row); all rows of
        # a lane share r16, so one per-lane slot offset per step serves x and every w tile
        sw = _swz_dyn(r16, SLOTS)
        roff = [r16 * SKB + (((4 * j + g) ^ sw) * 16) for j in range_constexpr(STEPS)]
        xoff = [
            [roff[j] + (BN + (h + 2 * i) * 16) * SKB for j in range_constexpr(STEPS)]
            for i in range_constexpr(RT)
        ]
        woff = [roff[j] + ct0 * (16 * SKB) for j in range_constexpr(STEPS)]

        bf16 = fx.BFloat16.ir_type
        ncol = [nb + (ct0 + t) * 16 + r16 for t in range_constexpr(NT)]
        braw = [_load(b_rsrc, ncol[t] * 2, 1, dtype=bf16) for t in range_constexpr(NT)]

        acc = [[_zeros4() for _ in range_constexpr(NT)] for _ in range_constexpr(RT)]
        for b in range_constexpr(min(NST - 1, NB)):
            fill(b)
        for b in range_constexpr(NB):
            # this wave's fill of stage b landed (later fills may stay in flight), then every wave's
            rocdl.s_waitcnt(vmcnt=NPW * max(0, min(b + NST - 2, NB - 1) - b))
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            if const_expr(b + NST - 1 < NB):
                fill(b + NST - 1)
            st = b % NST
            for j in range_constexpr(STEPS):
                xa = [_lds_read16(stg[st], xoff[i][j], 0) for i in range_constexpr(RT)]
                for t in range_constexpr(NT):
                    wb = _lds_read16(stg[st], woff[j], t * 16 * SKB)
                    for i in range_constexpr(RT):
                        acc[i][t] = _mfma(_bf16x(xa[i]), _bf16x(wb), acc[i][t])
            rocdl.sched_barrier(0)

        for t in range_constexpr(NT):
            bias = Vec.from_elements([braw[t]], fx.BFloat16).to(fx.Float32)[0]
            for i in range_constexpr(RT):
                v = (acc[i][t] + bias).to(fx.BFloat16)
                for r in range_constexpr(4):
                    m = (h + 2 * i) * 16 + g * 4 + r
                    _store(v[r], o_rsrc, (m * N + ncol[t]) * 2)

    @flyc.jit
    def launch(X: fx.Tensor, W: fx.Tensor, BIAS: fx.Tensor, OUT: fx.Tensor, stream: fx.Stream):
        adaln_fwd_native_lds(  # static LDS (the stage arrays): no dynamic share
            X, W, BIAS, OUT, value_attrs={"rocdl.flat_work_group_size": f"{threads},{threads}"}
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


def _swz_dyn(row, slots):
    """``_swz`` on a traced row index."""
    if slots >= 16:
        return row % 16
    return (row // (16 // slots)) % slots


def _lds_ptr(base_i32, off):
    """``!llvm.ptr<3>`` at ``base_i32 + off`` (a Python int, folded into the address)."""
    from primus_turbo.flydsl.utils.prims import _lds_ptr_from_i32

    return _lds_ptr_from_i32(base_i32, off)


def _lds_read8(arr, lane_off, off):
    """8 bytes (``ds_read_b64``) of LDS array ``arr`` at ``lane_off`` + ``off``: ``vector<2 x i32>``."""
    p = fx.add_offset(fx.add_offset(arr.ptr, fx.make_int_tuple(lane_off)), fx.make_int_tuple(off))
    return Vec(fx.make_view(fx.recast_iter(fx.Uint8, p), fx.make_layout(8, 1)).load()).bitcast(fx.Int32)


def _lds_read16(arr, lane_off, off):
    """16 bytes (``ds_read_b128``) of LDS array ``arr`` at ``lane_off`` (per lane) + ``off`` (a Python int):
    ``vector<4 x i32>``. Addressed off the array itself, so the backend knows which array it reads."""
    p = fx.add_offset(fx.add_offset(arr.ptr, fx.make_int_tuple(lane_off)), fx.make_int_tuple(off))
    return Vec(fx.make_view(fx.recast_iter(fx.Uint8, p), fx.make_layout(16, 1)).load()).bitcast(fx.Int32)


# ── dgrad ────────────────────────────────────────────────────────────────────


def _dgrad_split(N, S):
    """(blocks per slice, slices with one extra block): N is cut in 128-row blocks (hipBLASLt's depth U),
    slice q starts at block ``q * base + min(q, extra)``."""
    return divmod(N // 128, S)


def _xcd_remap(bid, grid):
    """hipBLASLt's XCC remap (WGMXCC 8): workgroups round-robin over the 8 XCDs; the logical index ``L`` numbers
    the workgroups of XCD 0 first, then XCD 1, ... (``grid % 8`` XCDs hold one more), so consecutive ``L`` (the
    slices of a tile) share an XCD."""
    per, rem = divmod(grid, 8)
    if rem == 0:
        return (bid % 8) * per + bid // 8
    x = bid % 8
    return x * per + fx.Int32(_arith.minsi(fx.as_ir_value(x), fx.as_ir_value(fx.Int32(rem)))) + bid // 8


@functools.lru_cache(maxsize=None)
def _dgrad_launcher(M, N, K, S, PF, fused=True, CPL=4, WNT=0, LDS=0):
    MP = _mp(M)
    MT = MP // 16  # row tiles
    base, extra = _dgrad_split(N, S)
    STEPS = 4 * (base + (1 if extra else 0))  # 32-row MFMA steps of the longest slice
    TILES = K // 128
    grid = TILES * S
    NW = 128 // (16 * CPL)  # waves per workgroup: a wave owns 16 * CPL output columns
    threads = 64 * NW
    WROW = K * 2  # bytes per row of w
    WAUX = _AUX_NT if WNT else 0
    tag = "" if fused else "_partials"

    @flyc.kernel(
        name=f"adaln_dgrad_native_m{M}n{N}k{K}s{S}_c{CPL}p{PF}w{WNT}{tag}", known_block_size=[threads, 1, 1]
    )
    def adaln_dgrad_native(DY: fx.Tensor, W: fx.Tensor, OUT: fx.Tensor, WS: fx.Tensor, CNT: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = _wave_id(tid) if const_expr(NW > 1) else fx.Int32(0)
        r16 = lane % 16
        g = lane // 16
        bid = fx.Int32(fx.block_idx.x)
        # the XCC remap puts the S slices of a tile on one XCD; then tile = L // S, slice = L % S as in
        # hipBLASLt's stream-K split
        L = _xcd_remap(bid, grid)
        tile = L // S
        q = L % S
        if const_expr(extra):
            blk0 = q * base + fx.Int32(_arith.minsi(fx.as_ir_value(q), fx.as_ir_value(fx.Int32(extra))))
            longer = q < extra  # this slice has the extra block
        else:
            blk0 = q * base
        kc0 = tile * 128 + wave * (16 * CPL)  # this wave's first output column
        dy_rsrc = buffer_ops.create_buffer_resource(DY, num_records_bytes=M * N * 2)
        w_rsrc = buffer_ops.create_buffer_resource(W, num_records_bytes=N * K * 2)
        o_rsrc = buffer_ops.create_buffer_resource(OUT, num_records_bytes=M * K * 2)
        ws_rsrc = buffer_ops.create_buffer_resource(WS, num_records_bytes=S * MP * K * 4)

        # A (dy): rows 16h + lane % 16, K group 8 * (lane // 16); the slice start in soffset, the step in the
        # immediate. B (w): row 8 * (lane // 16) + i of the step, columns kc0 + CPL * (lane % 16) .. + CPL - 1
        # (CPL 4: dwordx2, 64 columns per wave; CPL 8: dwordx4, the whole 128-column tile in one wave).
        dyv = [((h * 16 + r16) * N + g * 8) * 2 for h in range_constexpr(MT)]
        dys0 = blk0 * 256
        wv = [(g * 8 + i) * WROW + (kc0 + r16 * CPL) * 2 for i in range_constexpr(8)]
        ws0 = blk0 * (128 * WROW)

        def issue(st):
            mask = longer if const_expr(st >= 4 * base) else None  # the extra block: zeros in the others
            ws_ = [
                _load(w_rsrc, wv[i], CPL // 2, ws0 + st * (32 * WROW), mask=mask, aux=WAUX)
                for i in range_constexpr(8)
            ]
            ds_ = [_load(dy_rsrc, dyv[h] + st * 64, 4, dys0, mask=mask) for h in range_constexpr(MT)]
            return ds_, ws_

        acc = [[_zeros4() for _ in range_constexpr(CPL)] for _ in range_constexpr(MT)]
        pend = {}
        for st in range_constexpr(min(PF, STEPS)):
            pend[st] = issue(st)
        for st in range_constexpr(STEPS):
            if const_expr(st + PF < STEPS):
                pend[st + PF] = issue(st + PF)
            rocdl.sched_barrier(0)
            ds_, ws_ = pend.pop(st)
            rows = [_bf16x(ws_[i]) for i in range_constexpr(8)]
            for t in range_constexpr(CPL):  # column tile t: output columns kc0 + CPL * (lane % 16) + t
                b = _gather8(rows, t)
                for h in range_constexpr(MT):
                    acc[h][t] = _mfma(_bf16x(ds_[h]), b, acc[h][t])
            rocdl.sched_barrier(0)

        # fp32 partial of slice q: ws[q, m, k] (MP rows); a lane holds rows 16h + 4g + r, columns kc0 + CPL r16 + t.
        col = kc0 + r16 * CPL
        for h in range_constexpr(MT):
            for r in range_constexpr(4):
                m = h * 16 + g * 4 + r
                for c in range_constexpr(CPL // 4):
                    part = Vec.from_elements([acc[h][4 * c + t][r] for t in range_constexpr(4)], fx.Float32)
                    _store(part, ws_rsrc, ((q * MP + m) * K + col + 4 * c) * 4)

        if const_expr(not fused):
            return

        # Arrive on the (tile, wave) counter: every lane adds 1 (a uniform add: the backend's atomic optimizer
        # issues one atomic of 64 per wave), so a (tile, wave) is complete at 64 * S. The wave whose lane
        # receives 64 * S - 1 did the last increment: every other wave released its partial before its own
        # increments, which precede that one. It sums the S partials in slice order and resets the counter.
        fx.llvm.memory_fence(syncscope=rocdl.SyncScope.Agent, ordering=fx.AtomicOrdering.Release)
        cidx = tile * NW + wave
        cnt = fx.add_offset(fx.get_iter(CNT), cidx)
        old = fx.llvm.atomic_add(
            cnt, fx.Int32(1), syncscope=rocdl.SyncScope.Agent, ordering=fx.AtomicOrdering.Monotonic
        )
        last = fx.Int64(rocdl.ballot(T.i64, fx.as_ir_value(old == 64 * S - 1)))
        if last != 0:
            fx.llvm.memory_fence(syncscope=rocdl.SyncScope.Agent, ordering=fx.AtomicOrdering.Acquire)
            for h in range_constexpr(MT):
                for r in range_constexpr(4):
                    m = h * 16 + g * 4 + r
                    for c in range_constexpr(CPL // 4):
                        tot = _zeros4()  # (0 + p0) + p1 + ...: the reduce kernel's order
                        for qq in range_constexpr(S):
                            off = ((qq * MP + m) * K + col + 4 * c) * 4
                            tot = tot + Vec(_load(ws_rsrc, off, 4)).bitcast(fx.Float32)
                        _store(tot.to(fx.BFloat16).bitcast(fx.Int32), o_rsrc, (m * K + col + 4 * c) * 2)
            # lane 0 resets the counter (the other lanes' stores land past the buffer and are dropped)
            c_rsrc = buffer_ops.create_buffer_resource(CNT, num_records_bytes=2 * TILES * 4)
            coff = _arith.select(fx.as_ir_value(lane == 0), _i32(cidx * 4), _i32(_OOB))
            _store(fx.Int32(0), c_rsrc, coff)

    adaln_dgrad_native_reduce = _dgrad_reduce(M, N, K, S)
    red_grid = _red_grid(M, K)

    @flyc.jit
    def launch(DY: fx.Tensor, W: fx.Tensor, OUT: fx.Tensor, WS: fx.Tensor, CNT: fx.Tensor, stream: fx.Stream):
        adaln_dgrad_native(
            DY, W, OUT, WS, CNT, value_attrs={"rocdl.flat_work_group_size": f"{threads},{threads}"}
        ).launch(grid=(grid, 1, 1), block=(threads, 1, 1), smem=LDS, stream=stream)
        if const_expr(not fused):
            adaln_dgrad_native_reduce(
                OUT, WS, value_attrs={"rocdl.flat_work_group_size": f"{_RED_THREADS},{_RED_THREADS}"}
            ).launch(grid=(red_grid, 1, 1), block=(_RED_THREADS, 1, 1), stream=stream)

    return launch


_RED_THREADS = 256


def _red_grid(M, K):
    """Workgroups of the reduce: 4 of the MP x K outputs per lane."""
    return _mp(M) * K // (4 * _RED_THREADS)


@functools.lru_cache(maxsize=None)
def _dgrad_reduce(M, N, K, S):
    """The unfused dgrad's second launch (hipBLASLt's PostGSU16): 4 outputs per lane, slices summed in
    order from +0, one bf16 rounding (rows past M: past the output buffer, dropped)."""
    MP = _mp(M)

    @flyc.kernel(name=f"adaln_dgrad_native_m{M}n{N}k{K}s{S}_reduce", known_block_size=[_RED_THREADS, 1, 1])
    def adaln_dgrad_native_reduce(OUT: fx.Tensor, WS: fx.Tensor):
        e = (fx.Int32(fx.block_idx.x) * _RED_THREADS + fx.Int32(fx.thread_idx.x)) * 4
        ws_rsrc = buffer_ops.create_buffer_resource(WS, num_records_bytes=S * MP * K * 4)
        o_rsrc = buffer_ops.create_buffer_resource(OUT, num_records_bytes=M * K * 2)
        tot = _zeros4()
        for qq in range_constexpr(S):
            tot = tot + Vec(_load(ws_rsrc, (e + qq * MP * K) * 4, 4)).bitcast(fx.Float32)
        _store(tot.to(fx.BFloat16).bitcast(fx.Int32), o_rsrc, e * 2)

    return adaln_dgrad_native_reduce


@functools.lru_cache(maxsize=None)
def _dgrad_lds_launcher(M, N, K, S, PF, WNT, DSTG, DSS):
    """LDS-staged dgrad (DSTG >= 2): one wave of 128 columns (CPL 8) per workgroup, as the register kernel, but
    ``w`` goes global -> LDS by LDS-DMA (whole 256-byte row segments, 4 rows per instruction) DSTG stages of DSS
    MFMA steps ahead, and from LDS into the same registers the register kernel loads (8 rows x 16 B per lane,
    ``ds_read_b128``); ``dy`` stays a register load PF steps ahead. One wave per workgroup: no barrier, only this
    wave's ``vmcnt``. The extra 128-row block of the longer slices: out-of-range voffsets in the shorter ones
    (the DMA writes zeros), as the register kernel. Writes the fp32 partials; the second launch sums them."""
    MP = _mp(M)
    MT = MP // 16
    base, extra = _dgrad_split(N, S)
    STEPS = 4 * (base + (1 if extra else 0))
    assert STEPS % DSS == 0
    NBS = STEPS // DSS  # stages over the slice
    TILES = K // 128
    grid = TILES * S
    WROW = K * 2
    STAGE = DSS * 8192
    WAUX = _AUX_NT if WNT else 0

    @flyc.kernel(
        name=f"adaln_dgrad_native_m{M}n{N}k{K}s{S}_lds{DSTG}x{DSS}p{PF}w{WNT}", known_block_size=[64, 1, 1]
    )
    def adaln_dgrad_native_lds(DY: fx.Tensor, W: fx.Tensor, WS: fx.Tensor):
        lane = fx.thread_idx.x % 64
        r16 = lane % 16
        g = lane // 16
        bid = fx.Int32(fx.block_idx.x)
        L = _xcd_remap(bid, grid)
        tile = L // S
        q = L % S
        if const_expr(extra):
            blk0 = q * base + fx.Int32(_arith.minsi(fx.as_ir_value(q), fx.as_ir_value(fx.Int32(extra))))
            longer = q < extra
        else:
            blk0 = q * base
        kc0 = tile * 128
        dy_rsrc = buffer_ops.create_buffer_resource(DY, num_records_bytes=M * N * 2)
        w_rsrc = buffer_ops.create_buffer_resource(W, num_records_bytes=N * K * 2)
        ws_rsrc = buffer_ops.create_buffer_resource(WS, num_records_bytes=S * MP * K * 4)
        alloc = fx.SharedAllocator()
        stg = [alloc.allocate(STAGE).peek() for _ in range_constexpr(DSTG)]

        dyv = [((h * 16 + r16) * N + g * 8) * 2 for h in range_constexpr(MT)]
        dys0 = blk0 * 256
        ws0 = blk0 * (128 * WROW)
        # DMA instruction i of a stage: rows 4 i + lane // 16 of the stage, 16 B slot lane % 16 of the tile's
        # 256-byte row segment (lane groups read a whole row: no bank conflicts, no swizzle)
        dvo = [(4 * i + lane // 16) * WROW + kc0 * 2 + (lane % 16) * 16 for i in range_constexpr(8 * DSS)]

        ev = []  # this wave's vector-memory issue order (trace time): the explicit vmcnt of each stage

        def fill(b):
            st = b % DSTG
            xb = b * DSS >= 4 * base  # the extra block (only when extra)
            ev.extend([b] * (8 * DSS))
            for i in range_constexpr(8 * DSS):
                vo = _i32(dvo[i])
                if const_expr(xb):
                    vo = _arith.select(fx.as_ir_value(longer), vo, _i32(_OOB))
                rocdl.raw_ptr_buffer_load_lds(
                    w_rsrc,
                    _lds_ptr(fx.Int32(fx.ptrtoint(stg[st].ptr)), i * 1024),
                    _i32(16),
                    vo,
                    _i32(ws0 + b * (DSS * 32 * WROW)),
                    _i32(0),
                    WAUX,
                )

        def dy_issue(st_):
            ev.extend([None] * MT)
            mask = longer if const_expr(st_ >= 4 * base) else None
            return [_load(dy_rsrc, dyv[h] + st_ * 64, 4, dys0, mask=mask) for h in range_constexpr(MT)]

        acc = [[_zeros4() for _ in range_constexpr(8)] for _ in range_constexpr(MT)]
        for b in range_constexpr(min(DSTG - 1, NBS)):
            fill(b)
        pend = {}
        for st_ in range_constexpr(min(PF, STEPS)):
            pend[st_] = dy_issue(st_)
        for b in range_constexpr(NBS):
            # vmcnt: this stage's DMAs are older than every dy load issued since and every later fill
            if const_expr(b + DSTG - 1 < NBS):
                fill(b + DSTG - 1)
            last = max(k for k, e in enumerate(ev) if e == b)
            rocdl.s_waitcnt(vmcnt=min(63, len(ev) - 1 - last))  # stage b's DMAs landed
            rocdl.sched_barrier(0)
            for j in range_constexpr(DSS):
                st_ = b * DSS + j
                if const_expr(st_ + PF < STEPS):
                    pend[st_ + PF] = dy_issue(st_ + PF)
                ds_ = pend.pop(st_)
                rows = [
                    _bf16x(_lds_read16(stg[b % DSTG], (g * 8 + i) * 256 + r16 * 16, j * 8192))
                    for i in range_constexpr(8)
                ]
                for t in range_constexpr(8):
                    bb = _gather8(rows, t)
                    for h in range_constexpr(MT):
                        acc[h][t] = _mfma(_bf16x(ds_[h]), bb, acc[h][t])
            rocdl.sched_barrier(0)

        col = kc0 + r16 * 8
        for h in range_constexpr(MT):
            for r in range_constexpr(4):
                m = h * 16 + g * 4 + r
                for c in range_constexpr(2):
                    part = Vec.from_elements([acc[h][4 * c + t][r] for t in range_constexpr(4)], fx.Float32)
                    _store(part, ws_rsrc, ((q * MP + m) * K + col + 4 * c) * 4)

    red = _dgrad_reduce(M, N, K, S)
    red_grid = _red_grid(M, K)

    @flyc.jit
    def launch(DY: fx.Tensor, W: fx.Tensor, OUT: fx.Tensor, WS: fx.Tensor, CNT: fx.Tensor, stream: fx.Stream):
        adaln_dgrad_native_lds(DY, W, WS, value_attrs={"rocdl.flat_work_group_size": "64,64"}).launch(
            grid=(grid, 1, 1), block=(64, 1, 1), stream=stream
        )
        red(OUT, WS, value_attrs={"rocdl.flat_work_group_size": f"{_RED_THREADS},{_RED_THREADS}"}).launch(
            grid=(red_grid, 1, 1), block=(_RED_THREADS, 1, 1), stream=stream
        )

    return launch


# ── wgrad ────────────────────────────────────────────────────────────────────

_MODE_FP32_DENORM = 1 | (4 << 6) | (1 << 11)  # hwreg(HW_REG_MODE, 4, 2): MODE.FP_DENORM[1:0], fp32


def _wgrad_operands(DY, X, OUT, M, N, K, STORE64, XLDS):
    """The wgrad's operands (traced inside a kernel): sets the fp32 denormal flush, loads ``x`` / ``dy`` and
    gathers the MFMA operands of the ``MP / 32`` row chunks (rows past M read as zeros: past the buffers). Returns
    (xop[c][sp][t], dop[c][u], output resource, kb, nb, r16, g)."""
    NC = _mp(M) // 32  # 32-row chunks of the micro-batch: MFMA K steps
    # fp32 denormals flushed (in and out), hipBLASLt's mode: it decides v_cvt_pk_bf16_f32 of an
    # fp32 denormal. The intrinsic sets the register, as hipBLASLt's s_setreg does (only a bare
    # ``denormal_fpenv`` key is dropped by FlyDSL; ``llvm.denormal_fpenv`` would reach the descriptor).
    i32 = ir.IntegerType.get_signless(32)
    _llvm.call_intrinsic(
        None,
        "llvm.amdgcn.s.setreg",
        [_arith.constant(i32, _MODE_FP32_DENORM), _arith.constant(i32, 0)],
        [],
        [],
    )
    tid = fx.thread_idx.x
    lane = tid % 64
    wave = _wave_id(tid)
    r16 = lane % 16
    g = lane // 16
    kb = fx.Int32(fx.block_idx.x) * 128  # output columns kb .. kb + 127
    nb = fx.Int32(fx.block_idx.y) * 256 + wave * 64  # this wave's 64 output rows
    dy_rsrc = buffer_ops.create_buffer_resource(DY, num_records_bytes=M * N * 2)
    x_rsrc = buffer_ops.create_buffer_resource(X, num_records_bytes=M * K * 2)
    o_rsrc = buffer_ops.create_buffer_resource(OUT, num_records_bytes=N * K * 2)

    # Lane group g holds micro-batch rows 32c + 8g .. + 7 (the MFMA's K slots); per row 4 consecutive
    # columns: x columns kb + 64 sp + xc(lane % 16) .. + 3, dy columns nb + 4 * (lane % 16) .. + 3.
    # Tile (sp, t), D row i <- x column kb + 64 sp + xc(i) + t (only the tile position of an output
    # changes with the layout, not its MFMA or K slots):
    #   STORE64 0: xc(i) = 4 i -> a lane's 16 values of (sp, row n) are 16 contiguous columns, stored as
    #              2 x 16 B; a store instruction covers 4 x 16 B at a 32-byte stride per row;
    #   STORE64 1: xc(i) = 32 ((i >> 1) & 1) + 8 (i >> 2) + 4 (i & 1) -> the values of D rows 4g + r,
    #              r in {2rr, 2rr + 1}, are the 8 columns 64 sp + 32 rr + 8 g .. + 7: the 4 lanes g of a
    #              row store 64 contiguous bytes per instruction (hipBLASLt's store pattern).
    if const_expr(STORE64):
        xc = 32 * ((r16 // 2) % 2) + 8 * (r16 // 4) + 4 * (r16 % 2)
    else:
        xc = r16 * 4
    if const_expr(XLDS):
        # x[0:MP, kb:kb+128] (8 KiB per chunk) once per workgroup: 8 LDS-DMA instructions of 4 whole 256-byte rows
        # per chunk (2 per wave), the 16-byte chunks of rows 8..15 / 24..31 (mod 32) swapped between halves (XOR 8) so
        # that lane groups g and g + 1 read different banks
        xs = fx.SharedAllocator().allocate(NC * 32 * 256).peek()
        for j in range_constexpr(2 * NC):
            i = wave + 4 * j
            row = i * 4 + lane // 16
            chunk = (lane % 16) ^ (((row // 8) % 2) * 8)
            dst = _lds_ptr(fx.Int32(fx.ptrtoint(xs.ptr)) + wave * 1024, j * 4096)
            rocdl.raw_ptr_buffer_load_lds(
                x_rsrc, dst, _i32(16), _i32((row * K + kb) * 2 + chunk * 16), _i32(0), _i32(0), 0
            )
    else:
        xr = [
            [
                [
                    _bf16x(_load(x_rsrc, ((c * 32 + g * 8 + e) * K + kb + xc) * 2 + sp * 128, 2))
                    for e in range_constexpr(8)
                ]
                for sp in range_constexpr(2)
            ]
            for c in range_constexpr(NC)
        ]
    dr = [
        [_bf16x(_load(dy_rsrc, ((c * 32 + g * 8 + e) * N + nb + r16 * 4) * 2, 2)) for e in range_constexpr(8)]
        for c in range_constexpr(NC)
    ]
    if const_expr(XLDS):
        rocdl.s_waitcnt(vmcnt=8 * NC)  # this wave's DMAs (issued before the 8 NC dy loads)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)
        xr = []
        for c in range_constexpr(NC):
            xr.append([])
            for sp in range_constexpr(2):
                byte = (sp * 64 + xc) * 2
                lofs = g * (8 * 256) + (((byte // 16) ^ ((g % 2) * 8)) * 16) + byte % 16
                xr[c].append([_bf16x(_lds_read8(xs, lofs, (c * 32 + e) * 256)) for e in range_constexpr(8)])
    xop = [
        [[_gather8(xr[c][sp], t) for t in range_constexpr(4)] for sp in range_constexpr(2)]
        for c in range_constexpr(NC)
    ]
    # D columns: output rows n = nb + 4 * (lane % 16) + u
    dop = [[_gather8(dr[c], u) for u in range_constexpr(4)] for c in range_constexpr(NC)]
    return xop, dop, o_rsrc, kb, nb, r16, g


@functools.lru_cache(maxsize=None)
def _wgrad_launcher(M, N, K, STORE64=0, LDS=0, XLDS=0):
    NC = _mp(M) // 32
    threads = 256
    grid = (K // 128, N // 256)

    @flyc.kernel(name=f"adaln_wgrad_native_m{M}n{N}k{K}_s{STORE64}x{XLDS}", known_block_size=[threads, 1, 1])
    def adaln_wgrad_native(DY: fx.Tensor, X: fx.Tensor, OUT: fx.Tensor):
        xop, dop, o_rsrc, kb, nb, r16, g = _wgrad_operands(DY, X, OUT, M, N, K, STORE64, XLDS)
        zero = _zeros4()
        for u in range_constexpr(4):
            n = nb + r16 * 4 + u
            for sp in range_constexpr(2):
                d = [_mfma(xop[0][sp][t], dop[0][u], zero) for t in range_constexpr(4)]
                for c in range_constexpr(1, NC):  # the next 32 rows of the micro-batch, chained
                    d = [_mfma(xop[c][sp][t], dop[c][u], d[t]) for t in range_constexpr(4)]
                if const_expr(STORE64):
                    # value (r, t) -> column 64 sp + 32 (r >> 1) + 8 g + 4 (r & 1) + t
                    for rr in range_constexpr(2):
                        v = Vec.from_elements(
                            [d[t][2 * rr + hi] for hi in range_constexpr(2) for t in range_constexpr(4)],
                            fx.Float32,
                        )
                        packed = v.to(fx.BFloat16).bitcast(fx.Int32)
                        _store(packed, o_rsrc, (n * K + kb + sp * 64 + rr * 32 + g * 8) * 2)
                else:
                    # D rows of tile t: columns kb + 64 sp + 4 * i + t, i = 4g + r for the lane's 4 values
                    v = Vec.from_elements(
                        [d[t][r] for r in range_constexpr(4) for t in range_constexpr(4)], fx.Float32
                    )
                    packed = v.to(fx.BFloat16).bitcast(fx.Int32)  # 16 columns kb + 64 sp + 16 g .. + 15
                    base = (n * K + kb + sp * 64 + g * 16) * 2
                    for half in range_constexpr(2):
                        half_ = packed.shuffle(packed, [4 * half + c for c in range(4)])
                        _store(half_, o_rsrc, base + half * 16)

    @flyc.jit
    def launch(DY: fx.Tensor, X: fx.Tensor, OUT: fx.Tensor, stream: fx.Stream):
        adaln_wgrad_native(
            DY, X, OUT, value_attrs={"rocdl.flat_work_group_size": f"{threads},{threads}"}
        ).launch(grid=(grid[0], grid[1], 1), block=(threads, 1, 1), smem=LDS, stream=stream)

    return launch


# ── entries (operands validated by adaln_gemm_kernel._check) ─────────────────

_COMPILED: dict = {}
_WS: dict = {}


def _launch(key, launcher, args):
    """Run ``launcher(*args)``. The first call per key compiles, and a FlyDSL compile runs the launch once (it
    builds its artefact from a real call): that run is this call's."""
    fn = _COMPILED.get(key)
    if fn is None:
        _COMPILED[key] = flyc.compile(launcher, *args)
    else:
        fn(*args)


def _dgrad_workspace(device, M, N, K, S):
    """(fp32 partials [S, MP, K], int32 arrival counters [2 per output tile], zero and left at zero by the
    kernel). One pair per stream (calls on two streams may overlap); under CUDA-graph capture they are
    allocated for the graph (from its pool, captured zeroing included)."""

    def new():
        return (
            torch.empty(S * _mp(M) * K, dtype=torch.float32, device=device),
            torch.zeros(2 * (K // 128), dtype=torch.int32, device=device),
        )

    if torch.cuda.is_current_stream_capturing():
        return new()
    key = (device, torch.cuda.current_stream(device).cuda_stream, _mp(M), K, S)
    if key not in _WS:
        _WS[key] = new()
    return _WS[key]


@functools.lru_cache(maxsize=None)
def _device_cus(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


def _cus(device):
    """CUs of ``device`` (the rule's input)."""
    index = torch.device(device).index
    return _device_cus(torch.cuda.current_device() if index is None else index)


def _fwd_build(M, N, K, cfg=None, cus=CUS):
    c = _fwd_cfg(M, N, K, cfg, cus)
    bn, nt, pf, wnt, lds, stg, sk = c
    st = _fwd_rule(M, N, K, cus)[1]
    if stg:
        return (c, st), _fwd_lds_launcher(M, N, K, bn, nt, st, wnt, stg, sk)
    return (c, st), _fwd_launcher(M, N, K, bn, nt, pf, st, wnt, lds)


def _dgrad_build(M, N, K, cfg=None, pf=None, fused=None, cus=CUS):
    c = _dgrad_cfg(M, N, K, cfg)
    if pf is not None:
        c = (int(pf),) + c[1:]
    if fused is not None:
        c = c[:2] + (int(bool(fused)),) + c[3:]
    pf_, cpl, fz, wnt, lds, dstg, dss = c
    S = _dgrad_splits(M, N, K, cus)
    if dstg:
        return S, c, _dgrad_lds_launcher(M, N, K, S, pf_, wnt, dstg, dss)
    return S, c, _dgrad_launcher(M, N, K, S, pf_, bool(fz), cpl, wnt, lds)


def _wgrad_build(M, N, K, cfg=None):
    c = _wgrad_cfg(M, N, K, cfg)
    return c, _wgrad_launcher(M, N, K, *c)


def _checked_operands(pass_, a, b, out, bias=None):
    """The entry's operand checks (``adaln_gemm_kernel._check``), so that a direct call cannot launch on
    operands the kernels do not handle."""
    from primus_turbo.flydsl.gemm import adaln_gemm_kernel

    adaln_gemm_kernel._check(pass_, a, b, out, bias)


def fwd(x, w, bias, out, cfg=None, _checked=False):
    """``out[M, N] = x @ w^T + bias``; ``cfg`` = a prefix of (BN, NT, PF, WNT, LDS, STG, SK) (default: the rule).
    Operands as ``adaln_gemm_kernel.adaln_fwd`` requires (checked unless the caller already did)."""
    if not _checked:
        _checked_operands("fwd", x, w, out, bias)
    M, (N, K) = x.size(0), w.shape
    c, launcher = _fwd_build(M, N, K, cfg, _cus(x.device))
    stream = torch.cuda.current_stream(x.device)
    _launch(("fwd", x.device.index, M, N, K, c), launcher, (x, w, bias, out, stream))
    return out


def dgrad(dy, w, out, pf=None, fused=None, cfg=None, _checked=False):
    """``out[M, K] = dy @ w``: fp32 partials per K slice, summed in slice order by a second launch (default)
    or, with ``fused`` (or FUSED in ``cfg``), by the last-arriving wave of the same
    launch.
    ``cfg`` = a prefix of (PF, CPL, FUSED, WNT, LDS, DSTG, DSS); ``pf`` / ``fused`` override single fields.
    Operands checked as for ``fwd``."""
    if not _checked:
        _checked_operands("dgrad", dy, w, out)
    M, (N, K) = dy.size(0), w.shape
    S, c, launcher = _dgrad_build(M, N, K, cfg, pf, fused, _cus(dy.device))
    ws, cnt = _dgrad_workspace(dy.device, M, N, K, S)
    stream = torch.cuda.current_stream(dy.device)
    _launch(("dgrad", dy.device.index, M, N, K, S, c), launcher, (dy, w, out, ws, cnt, stream))
    return out


def wgrad(dy, x, out, cfg=None, _checked=False):
    """``out[N, K] = dy^T @ x`` (written, not accumulated); ``cfg`` = a prefix of (STORE64, LDS, XLDS). Operands
    checked as for ``fwd``."""
    if not _checked:
        _checked_operands("wgrad", dy, x, out)
    M, N, K = dy.size(0), dy.size(1), x.size(1)
    c, launcher = _wgrad_build(M, N, K, cfg)
    stream = torch.cuda.current_stream(dy.device)
    _launch(("wgrad", dy.device.index, M, N, K, c), launcher, (dy, x, out, stream))
    return out


# ── GPU-less builds ──────────────────────────────────────────────────────────


class _NoStream:
    cuda_stream = 0


def compile_only(pass_, M, N, K, cfg=None, cus=CUS):
    """Build the native ``pass_`` kernel for (M, N, K) (``cfg``: as the entries'; ``cus``: the rule's CU count)
    without running it (ISA checks, precompilation). Needs FlyDSL's compile-only mode (0.3.4.1:
    ``COMPILE_ONLY=1``) and, without a GPU, ``FLYDSL_GPU_ARCH=gfx950``."""
    from flydsl.utils import env

    if not env.compile.compile_only:
        raise RuntimeError("compile_only needs FlyDSL's compile-only mode (COMPILE_ONLY=1)")
    bf = dict(dtype=torch.bfloat16)
    if pass_ == "fwd":
        args = (
            torch.zeros(M, K, **bf),
            torch.zeros(N, K, **bf),
            torch.zeros(N, **bf),
            torch.zeros(M, N, **bf),
        )
        _, launch = _fwd_build(M, N, K, cfg, cus)
    elif pass_ == "dgrad":
        S, _, launch = _dgrad_build(M, N, K, cfg, cus=cus)
        args = (
            torch.zeros(M, N, **bf),
            torch.zeros(N, K, **bf),
            torch.zeros(M, K, **bf),
            torch.zeros(S * _mp(M) * K, dtype=torch.float32),
            torch.zeros(2 * (K // 128), dtype=torch.int32),
        )
    elif pass_ == "wgrad":
        args = (torch.zeros(M, N, **bf), torch.zeros(M, K, **bf), torch.zeros(N, K, **bf))
        _, launch = _wgrad_build(M, N, K, cfg)
    else:
        raise ValueError(pass_)
    flyc.compile(launch, *args, _NoStream())
