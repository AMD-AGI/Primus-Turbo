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

"""8-wave MXFP6 (A6W6: E2M3 x E2M3, one E8M0 scale per 32 K) dense NT GEMM for gfx950, written
in native FlyDSL: no inline-asm block anywhere in the kernel.

It is ``gemm_mxfp8_kernel.py``'s tile with FP6 operands and a leaner K loop. What is kept: the
256x256 tile, the 8 waves (2 x 4, 2 waves per SIMD), the 128x64 wave tile in four 64x32 quadrants
(two M and two N regions of 128), the four MFMA phases per K128 step, LDS-DMA fills, the
GROUP_M / 2D N-band / XCD tile walk, and the row-merged C store lapped into the last step. What
changes:

  * MFMA: ``v_mfma_scale_f32_16x16x128_f8f6f4`` with cbsz = blgp = 2 (E2M3). An FP6 operand is
    6 VGPRs: a lane holds the 32 consecutive K values of K32 group ``lane // 16`` of row
    ``lane % 16`` as a 24-byte little-endian 6-bit stream, read as a 16-byte C0 piece
    (``ds_read_b128``) and an 8-byte C1 piece (``ds_read_b64``) joined into ``vector<6xi32>``.
  * Operand layout: AITER's ``mxfp6_c0c1_256_padk2`` blobs, which is also what Primus-Turbo's
    MXFP6 packer (``quantize_mxfp6_*``, ``Float6QuantConfig``) emits; there is no row-major
    packed FP6 layout in that path. Per (256-row tile, K128 step) one 24 KiB unit
    ``[C0 16 KiB | C1 8 KiB]``; within it the 16-row fragment ``f`` is C0 bytes
    ``f*1024 + 16*lane`` and C1 bytes ``16384 + f*512 + 8*lane``, already in MFMA lane order,
    and a tile row has ``ceil(K/128) + 2`` units (two guard units). So a K128 stage is the unit
    copied verbatim (three 1 KiB LDS-DMA instructions per wave, no source permutation), every
    LDS read is a lane-linear 16 / 8 B run (bank-conflict free with no swizzle), and the C1 of
    both M regions shares one DMA instruction (C1 of one region is 4 KiB, half a step).
  * Scales: read straight from AITER's scale blob (1 KiB per (tile, step); byte
    ``(row//128)*512 + lane*8 + (row%128)//16`` for the lane's K32 group): no preshuffle
    kernel. A wave's four A fragments of a region are one dword (op_sel picks the fragment's
    byte), its two B fragments one ushort. One step ahead, four loads per step.
  * K loop: the steady-state K128 steps (all of them refill and none is the last) run as an
    ``scf.for`` of ``nstage`` steps per iteration, so every stage offset in the body is a
    constant and unrolling is disabled; the remaining steps (at most ``2 * nstage - 2``) are
    unrolled after it. The generated code is about 10 KB at any K, where a fully unrolled K 12288
    kernel is about 95 KB, more than the 64 KB instruction cache.
  * One barrier per K128 step. The step starts with ``s_waitcnt vmcnt(n) lgkmcnt(0)`` and one
    ``s_barrier``: the wait lands this step's own fill (the wave's LDS-DMA loads retire on vmcnt,
    in issue order) and the previous step's LDS reads, so after the barrier every wave's share of
    the stage has landed and nobody still reads the stage the step refills. The step then issues
    the next fill into that stage, spread over its first three MFMA phases, and runs its four
    quadrant MFMA blocks with no further barrier and no ``s_setprio``: the two waves of a SIMD
    interleave freely. ``vmcnt`` comes from an issue-order count of the wave's LDS-DMA instructions
    (scale loads are left out, which only over-waits).
  * LDS: three K128 stages of the whole tile (A 24 KiB + B 24 KiB each, 144 KiB), each operand's C0
    and C1 planes in separate arrays (``_Planes``): a stage of one 144 KiB array reaches past the
    64 KiB ``ds_read`` offset field, and LLVM then hoists one read-address VGPR per offset out of
    the loop and spills them. Step k + 2 refills the stage step k - 1 read, so a fill has two
    steps to land.
  * Read fences: ``rocdl.sched_barrier(0)`` between fragment reads, so LLVM does not merge two
    fragments' C1 reads into one ``ds_read2`` whose four registers fit neither 6-VGPR operand
    (each such pair costs ``v_mov`` joins that wait for the read right after it is issued).
  * Epilogue: bf16 pack by ``Vec.to(BFloat16)`` and ``rocdl.permlane16_swap`` (native; the
    shared ``StoreCPerTensorRowN`` uses the inline-asm ``cvt_pk_bf16_f32`` / ``permlane16_swap``).

Each output element is one MFMA chain over K in K128 order from zero, so the result is expected
to be bitwise equal to AITER's A6W6 kernels on the same codes (the benchmark checks it).

With a ``bias[N]`` (bf16) the store computes ``fp32(acc) + fp32(bias)`` and rounds once (RNE) to bf16 (never
twice, as an add after a bf16 store would).

Not carried over from MXFP8 (yet): split-K tail arm, beta = 1 accumulate, fp16 output, the B
column-pair permutation. NT only: ``C[M, N] = A[M, K] @ B[N, K]^T (+ bias)``, bf16 out. Any ``(gm, num_xcd,
gn)`` tile walk is picked by a first-call autotune per shape (kernel-level, as the other FlyDSL GEMMs do).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.common.logger import logger
from primus_turbo.flydsl.autotune.policies import robust_time
from primus_turbo.flydsl.utils import buffer_ops

# The stock helper, not the selector: FLUX_* settings must not swap a Flux fork under this kernel.
from primus_turbo.flydsl.utils.gemm_helper_stock import (
    G2SLoader,
    StoreCPerTensor,
    block_mn,
    compile_with_scratch_out,
    make_fp8_buffer_tensor_rebased,
    make_row_band_resource,
    make_value_attrs,
    xcd_remap_pid,
)
from primus_turbo.flydsl.utils.prims import ceildiv

__all__ = [
    "gemm_mxfp6_native_flydsl_kernel",
    "mxfp6_c0c1_pack_sizes",
    "pack_mxfp6_c0c1_ref",
    "unpack_mxfp6_c0c1_ref",
]

# ── operand layout (AITER mxfp6_c0c1_256_padk2) ─────────────────────────────────
_TILE = 256  # rows per tile
_KT = 128  # K per unit (one K128 step)
_GUARD = 2  # trailing guard units per tile row (never read)
_UNIT = 24576  # bytes per (tile, K128) unit: C0 16 KiB then C1 8 KiB
_C1 = 16384  # C1 plane offset inside a unit
_SC_UNIT = 1024  # scale bytes per (tile, K128) unit
_FMT_E2M3 = 2  # cbsz / blgp format code of FP6 E2M3

# ── kernel geometry (the MXFP8 kernel's) ─────────────────────────────────────────
_BLOCK_M = _BLOCK_N = 256
_NWAVES = 8
_NTA = 4  # A fragments per wave per M region
_NTB = 2  # B fragments per wave per N region
_REGION = 128  # rows per region (LDS_BLOCK_M / LDS_BLOCK_N of the MXFP8 kernel)
_G2S_STEPS = _UNIT // (_NWAVES * 1024)  # 3 LDS-DMA instructions per wave per operand per K128
# K128 LDS stages: 3 (144 KiB, a fill has two steps to land); 2 (96 KiB, one step) is also built and tested.
_NSTAGE = 3

_MX_EPI_LAP = 2  # quadrants stored inside the last step's MFMA shadow (as the MXFP8 kernel)
_MX_WAVE_MAP = 1  # SIMD-mate pair on different wave_m (they share B)


def _ceil(x, m):
    return -(-x // m) * m


def mxfp6_c0c1_pack_sizes(rows: int, k: int):
    """(operand bytes, scale bytes) of a ``[rows, k]`` operand in the c0c1_256_padk2 layout."""
    units = (_ceil(rows, _TILE) // _TILE) * (_ceil(k, _KT) // _KT + _GUARD)
    return units * _UNIT, units * _SC_UNIT


class _Planes:
    """Split LDS image of one operand: its C0 plane (16 KiB per K128 stage) and C1 plane (8 KiB)
    in separate arrays, so every LDS read is a short constant offset from one of a few
    per-lane base registers (a stage of the unit image is 24 KiB and three of them span
    beyond the 64 KiB ``ds_read`` offset field)."""

    def __init__(self, c0, c1):
        self.c0, self.c1 = c0, c1


class _G2SFp6(G2SLoader):
    """``G2SLoader`` with the steps of one fill issued in caller-chosen groups, so the three
    instructions of a K128 stage spread over the MFMA phases of a step.
    ``base_off``: the stage's byte offset in the unit image (stage * 24 KiB, a Python int); a
    ``_Planes`` destination puts each step's KiB in its plane (C0 = KiB 0-15, C1 = KiB 16-23)."""

    def load_steps(self, lds_dst, k_offset, base_off, steps):
        src_div, soff = self._src_div(k_offset)
        for step in steps:
            src = fx.slice(src_div, (None, fx.Int32(self.gl_offsets[step])))
            # step s of wave w moves KiB s * n_waves + w of the unit: C0 below 16 KiB, C1 above
            st, kib = base_off // _UNIT, step * _NWAVES
            if kib < _C1 // 1024:
                arr, off = lds_dst.c0, st * _C1 + kib * 1024
            else:
                arr, off = lds_dst.c1, st * (_UNIT - _C1) + (kib - _C1 // 1024) * 1024
            addr = fx.Int32(fx.ptrtoint(arr.ptr)) + fx.Int32(off) + self.wave_id * 1024
            dst = fx.make_view(fx.inttoptr(self.LdsPtr_t, addr), fx.make_layout(1, 1))
            fx.copy(self.g2lds_atom, src, dst, soffset=fx.Int32(soff))


class _S2RFp6:
    """LDS -> registers for a wave's FP6 fragments of one region: per fragment a C0 b128 and a
    C1 b64 read, joined into the 6-VGPR operand. The per-lane part of the address is one GEP
    per plane made once; stage, region and fragment are constant byte offsets."""

    def __init__(self, planes, frag0, n_tiles):
        lane = fx.thread_idx.x % 64
        self.n_tiles = n_tiles
        self.p0 = fx.add_offset(planes.c0.ptr, fx.make_int_tuple(frag0 * 1024 + lane * 16))
        self.p1 = fx.add_offset(planes.c1.ptr, fx.make_int_tuple(frag0 * 512 + lane * 8))
        self.st0, self.st1 = _C1, _UNIT - _C1  # per-stage plane strides

    @staticmethod
    def _ld(p, off, nbytes):
        ptr = fx.add_offset(p, fx.make_int_tuple(off))
        return Vec(fx.make_view(fx.recast_iter(fx.Uint8, ptr), fx.make_layout(nbytes, 1)).load()).bitcast(
            fx.Int32
        )

    def load(self, stage, region):
        """This wave's fragments of ``region`` from ``stage``. A sched_barrier after each fragment
        keeps LLVM's load merger from pairing two fragments' C1 reads into one ds_read2 (whose 4
        registers fit neither 6-VGPR operand, so it adds v_mov joins that wait for the read right
        after issuing it)."""
        frags = []
        for i in range_constexpr(self.n_tiles):
            f = region * (_REGION // 16) + i
            c0 = self._ld(self.p0, stage * self.st0 + f * 1024, 16)
            c1 = self._ld(self.p1, stage * self.st1 + f * 512, 8)
            frags.append(c0.shuffle(c1, list(range(6))))
            rocdl.sched_barrier(0)
        return frags


class _ScaleFp6:
    """E8M0 scales straight from the AITER scale blob. For K128 step k and region r a lane's
    fragment bytes sit at ``tile*nk_pad*1024 + k*1024 + r*512 + lane*8 + frag``: A reads its
    four fragments as one dword (op_sel = fragment), B its two as one ushort (op_sel = 0 / 1)."""

    def __init__(self, blob, nbytes, tile, nk_pad, frag0, is_b):
        lane = fx.thread_idx.x % 64
        self.is_b = is_b
        self.rsrc = buffer_ops.create_buffer_resource(blob, max_size=False, num_records_bytes=nbytes)
        self.tile_off = tile * (nk_pad * _SC_UNIT)
        # element index: dword (A) or ushort (B)
        self.idx = lane * 4 + frag0 if is_b else lane * 2 + frag0
        self.region_stride = 256 if is_b else 128

    def load(self, k, region):
        soff = self.tile_off + fx.Int32(k * _SC_UNIT)
        idx = self.idx + region * self.region_stride
        if const_expr(self.is_b):
            v = buffer_ops.buffer_load(self.rsrc, idx, vec_width=1, dtype=T.i16, soffset_bytes=soff)
            return arith.extui(T.i32, _raw(v))
        return buffer_ops.buffer_load(self.rsrc, idx, vec_width=1, dtype=T.i32, soffset_bytes=soff)


class _BiasFp6:
    """The bf16 ``bias[N]`` as fp32, for the columns of this wave's four quadrant stores: quadrant ``r`` (N region),
    fragment ``tj`` is column ``col0 + r * 128 + 16 * tj + lane % 16``. Loaded before the K loop, so the stores wait
    for nothing."""

    def __init__(self, bias, n, col0):
        lane = fx.thread_idx.x % 64
        self.rsrc = buffer_ops.create_buffer_resource(bias, max_size=False, num_records_bytes=n * fx.Int32(2))
        self.vals = [
            [
                fx.BFloat16(
                    buffer_ops.buffer_load(
                        self.rsrc,
                        col0 + r * _REGION + tj * 16 + lane % 16,
                        vec_width=1,
                        dtype=fx.BFloat16.ir_type,
                    )
                ).to(fx.Float32)
                for tj in range_constexpr(_NTB)
            ]
            for r in range_constexpr(2)
        ]

    def region(self, r):
        return self.vals[r]


def _mfma_quadrant(a, b, c, sa, sb):
    """One quadrant: n_a x n_b scaled FP6 MFMAs. A fragment i takes byte i of its region's
    scale dword, B fragment j byte j of its ushort (op_sel differs per operand per call)."""
    res_ty = Vec.make_type(4, fx.Float32)
    out = list(c)
    for i in range_constexpr(len(a)):
        for j in range_constexpr(len(b)):
            q = i * len(b) + j
            out[q] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                res_ty, [a[i], b[j], out[q], _FMT_E2M3, _FMT_E2M3, i, sa, j, sb]
            )
    return out


def _pack_bf16(lo, hi):
    """Two fp32 -> one dword of bf16 (RNE), natively (lowers to v_cvt_pk_bf16_f32)."""
    return Vec.from_elements([lo, hi], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]


def _permlane16_swap(a, b):
    """Native ``v_permlane16_swap_b32``; the backend's hazard recognizer pads the wait states."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm as _llvm

    st = ir.Type.parse("!llvm.struct<(i32, i32)>")
    r = rocdl.permlane16_swap(st, _raw(fx.Int32(a)), _raw(fx.Int32(b)), False, False)
    i32 = ir.IntegerType.get_signless(32)
    return _llvm.extractvalue(i32, r, [0]), _llvm.extractvalue(i32, r, [1])


class _StoreCRowNNative(StoreCPerTensor):
    """``StoreCPerTensorRowN`` (row-merged bf16 store: one permlane16_swap per fragment pair
    so a store covers a 32-column run) with the convert and the swap in native FlyDSL."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_tiles_b % 2 == 0 and self.col_safe and self.out_ty is fx.BFloat16
        self.merge_row = (self.lane_id // 32) * 8
        self.merge_col = self.lane_id % 32

    def store(self, c_frag, base_row, base_col, prev=None, bias=None):
        """``bias``: per N fragment ``tj`` the fp32 bias of this lane's column (``base_col + 16 * tj + lane % 16``),
        added to the fp32 accumulator before the one rounding to bf16."""
        rsrc = make_row_band_resource(self.c_base, base_row, self.c_rows, self.c_cols, 2)
        lane0 = self.merge_row * self.c_cols + base_col + self.merge_col
        for ti in range_constexpr(self.n_tiles_a):
            vecs = [Vec(c_frag[self.c_idx_fn(ti, tj)]) for tj in range_constexpr(self.n_tiles_b)]
            if const_expr(bias is not None):
                vecs = [
                    Vec.from_elements([vecs[tj][e] + bias[tj] for e in range_constexpr(4)], fx.Float32)
                    for tj in range_constexpr(self.n_tiles_b)
                ]
            dw = [
                [_pack_bf16(vecs[tj][2 * h], vecs[tj][2 * h + 1]) for h in range_constexpr(2)]
                for tj in range_constexpr(self.n_tiles_b)
            ]
            runs = [
                (Vec.from_elements([fx.Int32(v)], fx.Int32).bitcast(self.out_ty), p, r, h)
                for h in range_constexpr(2)
                for p in range_constexpr(self.n_tiles_b // 2)
                for v, r in zip(_permlane16_swap(dw[2 * p][h], dw[2 * p + 1][h]), (0, 4))
            ]
            for pair, p, r, h in runs:
                for e in range_constexpr(2):
                    row = ti * 16 + r + 2 * h + e
                    buffer_ops.buffer_store(
                        pair[e],
                        rsrc,
                        (lane0 + row * self.c_cols) * 2 + p * 64,
                        cache_modifier=self.store_aux,
                        offset_is_bytes=True,
                    )


class _StoreCBias(StoreCPerTensor):
    """The generic masked bf16 store (an N that is not a multiple of 256) with the bias added to the fp32
    accumulator before the one rounding, as ``_StoreCRowNNative`` does."""

    _bias = None

    def store(self, c_frag, base_row, base_col, prev=None, bias=None):
        self._bias = bias
        return super().store(c_frag, base_row, base_col, prev)

    def _accum(self, val, prev, ti, tj, i):
        val = super()._accum(val, prev, ti, tj, i)
        return val if self._bias is None else val + self._bias[tj]


def _inflight(waited, newest, k_iters):
    """LDS-DMA instructions still in flight once step ``waited``'s fill has landed, when the
    newest fill issued is step ``newest``'s: each fill is 6 instructions per wave (3 A + 3 B),
    issued in step order (scale loads are left out, which only over-waits)."""
    return 2 * _G2S_STEPS * max(0, min(newest, k_iters - 1) - waited)


def _scf_loop(n_iter, init, body):
    """``scf.for`` over ``n_iter`` (a Python int) iterations carrying the flat list ``init``;
    ``body(iv, carried) -> carried``. Unrolling is disabled: the point of the loop is code size.
    Returns the final carried values (raw)."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith as _ma
    from flydsl._mlir.dialects import scf

    idx = ir.IndexType.get()

    def c(v):
        return _ma.ConstantOp(idx, v).result

    op = scf.ForOp(c(0), c(n_iter), c(1), [_raw(v) for v in init])
    op.attributes["loop_annotation"] = ir.Attribute.parse(
        "#llvm.loop_annotation<unroll = <count = 1 : i32, disable = true>>"
    )
    with ir.InsertionPoint(op.body):
        out = body(op.induction_variable, list(op.inner_iter_args))
        scf.YieldOp([_raw(v) for v in out])
    return list(op.results)


def _loop_k(iv, period, j):
    """K128 step ``period * iv + j`` of loop iteration ``iv`` (an index), as i32."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith as _ma

    return fx.Int32(_ma.IndexCastOp(ir.IntegerType.get_signless(32), iv).result) * period + j


def _build_mxfp6_nt_kernel(
    K_ITERS: int,
    GROUP_M: int = 4,
    group_n: int = 0,
    num_xcd: int = 8,
    col_safe: bool = True,
    cstore_aux: int = 0,
    nstage: int = 3,
    has_bias: bool = False,
):
    """The kernel for ``K_ITERS`` K128 steps with ``nstage`` LDS stages. The steady-state steps
    run as an ``scf.for`` of ``nstage`` steps per iteration (constant stage offsets), the rest
    are unrolled; every step has one barrier at its top (wait for the step's own fill and the
    previous step's reads, barrier, then refill the stage the previous step read) and no
    ``s_setprio``. The C0 and C1 planes of an operand are separate LDS arrays (``_Planes``), so
    the reads need a few base registers instead of one per offset beyond 64 KiB (which the K
    loop would otherwise keep live, and spill)."""
    assert K_ITERS >= 1 and nstage in (2, 3)
    NK_PAD = K_ITERS + _GUARD
    D = nstage - 1  # fill distance in K128 steps
    # Loop over the first n_loop * nstage steps: those all refill (k + D < K_ITERS) and are not
    # the last step; the remaining steps (at most nstage - 1 + D) are unrolled after the loop.
    n_loop = (K_ITERS - D) // nstage
    if n_loop < 2:
        n_loop = 0

    @fx.struct
    class SharedStorage:
        A0: fx.Array[fx.Float8E4M3FN, nstage * _C1, 16]
        B0: fx.Array[fx.Float8E4M3FN, nstage * _C1, 16]
        A1: fx.Array[fx.Float8E4M3FN, nstage * (_UNIT - _C1), 16]
        B1: fx.Array[fx.Float8E4M3FN, nstage * (_UNIT - _C1), 16]

    @flyc.kernel(known_block_size=[_NWAVES * 64, 1, 1])
    def kernel_mxfp6_native_nt(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Bias: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
    ):
        F8_IR_t = fx.Float8E4M3FN.ir_type
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        a_lds, b_lds = _Planes(lds.A0, lds.A1), _Planes(lds.B0, lds.B1)

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 4
        wave_n = wave_id % 4
        if const_expr(_MX_WAVE_MAP == 1):
            wave_n = wave_n ^ (wave_m * 2)

        num_pid_m = ceildiv(c_m, _BLOCK_M)
        n_blocks = ceildiv(c_n, _BLOCK_N)
        pid = xcd_remap_pid(fx.block_idx.x, num_pid_m * n_blocks, num_xcd)
        block_m, block_n = block_mn(pid, num_pid_m, n_blocks, GROUP_M, group_n)

        # One tile row of units per operand; the per-tile base rides the 64-bit SRD base.
        row_bytes = arith.index(NK_PAD * _UNIT)
        gA = make_fp8_buffer_tensor_rebased(
            A, F8_IR_t, arith.index_cast(T.index, block_m) * row_bytes, row_bytes
        )
        gB = make_fp8_buffer_tensor_rebased(
            B, F8_IR_t, arith.index_cast(T.index, block_n) * row_bytes, row_bytes
        )
        a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
        b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
        # A unit is copied verbatim: wave w moves KiB w, 8 + w and 16 + w of it.
        gl_off = [fx.Int32(s * _NWAVES * 1024) + wave_id * 1024 + lane_id * 16 for s in range(_G2S_STEPS)]
        a_g2s = _G2SFp6(a_div, gl_off, _G2S_STEPS, F8_IR_t, wave_id)
        b_g2s = _G2SFp6(b_div, gl_off, _G2S_STEPS, F8_IR_t, wave_id)
        a_s2r = _S2RFp6(a_lds, wave_m * _NTA, _NTA)
        b_s2r = _S2RFp6(b_lds, wave_n * _NTB, _NTB)

        sc_rows_a = ceildiv(c_m, _TILE) * (NK_PAD * _SC_UNIT)
        sc_rows_b = ceildiv(c_n, _TILE) * (NK_PAD * _SC_UNIT)
        sa_ld = _ScaleFp6(A_scale, sc_rows_a, block_m, NK_PAD, wave_m, is_b=False)
        sb_ld = _ScaleFp6(B_scale, sc_rows_b, block_n, NK_PAD, wave_n, is_b=True)

        if const_expr(col_safe):
            _store_cls = _StoreCRowNNative
        else:
            _store_cls = _StoreCBias
        store_c = _store_cls(
            None,
            None,
            C,
            c_m,
            c_n,
            lambda i, j: i * _NTB + j,
            _NTA,
            _NTB,
            fx.BFloat16,
            col_safe=col_safe,
            store_aux=cstore_aux,
        )

        # bf16 bias -> fp32, for the stores of quadrants (region 0 | 1, N fragment 0 | 1)
        bias_f32 = None
        if const_expr(has_bias):
            bias_f32 = _BiasFp6(Bias, c_n, block_n * _BLOCK_N + wave_n * (_NTB * 16))
        bias0 = None if bias_f32 is None else bias_f32.region(0)
        bias1 = None if bias_f32 is None else bias_f32.region(1)

        a_fill_steps = {0: (0, 1), 1: (2,), 2: ()}
        b_fill_steps = {0: (), 1: (0,), 2: (1, 2)}

        def fill(kd, st, phase):
            """Issue phase ``phase``'s share of step ``kd``'s fill (3 A + 3 B instructions) into
            stage ``st``. ``kd``: a Python int or the loop's i32 step."""
            ko = fx.Int32(kd * _UNIT)
            so = st * _UNIT
            sa_, sb_ = a_fill_steps[phase], b_fill_steps[phase]
            if const_expr(len(sa_) > 0):
                a_g2s.load_steps(a_lds, ko, so, sa_)
            if const_expr(len(sb_) > 0):
                b_g2s.load_steps(b_lds, ko, so, sb_)

        def scales(kd):
            return [sa_ld.load(kd, 0), sa_ld.load(kd, 1), sb_ld.load(kd, 0), sb_ld.load(kd, 1)]

        base_row = block_m * _BLOCK_M + wave_m * (_NTA * 16)
        base_col = block_n * _BLOCK_N + wave_n * (_NTB * 16)

        def step(kd, kv, acc, sc):
            """One K128 step. ``kd``: the step as emitted (Python int, or the loop's i32), ``kv``:
            its static stand-in (the first loop iteration's step) for everything static --
            stage, refill, last step, wait counts. ``acc``: 4 x 8 accumulators, ``sc``: this
            step's 4 scale words. Returns (acc, next step's scales)."""
            st = kv % nstage
            last = kv == K_ITERS - 1
            refill = kv + D < K_ITERS
            lap = _MX_EPI_LAP if last else 0
            c00, c01, c10, c11 = acc
            sa0, sa1, sb0, sb1 = sc
            nsc = sc
            # Top of the step: this step's fill has landed in every wave, and every wave is past
            # the previous step (its reads of the stage refilled below retired).
            rocdl.s_waitcnt(vmcnt=_inflight(kv, kv + D - 1, K_ITERS), lgkmcnt=0)
            rocdl.s_barrier()
            # Next step's scales first: they are then older than this step's fills, so the
            # wait that lands step k + 1's fill covers them too.
            if const_expr(not last):
                nsc = scales(kd + 1)

            # phase 0: A0 x B0
            b0 = b_s2r.load(st, 0)
            a0 = a_s2r.load(st, 0)
            if const_expr(refill):
                fill(kd + D, (kv + D) % nstage, 0)
            c00 = _mfma_quadrant(a0, b0, c00, sa0, sb0)

            # phase 1: A0 x B1
            b1 = b_s2r.load(st, 1)
            if const_expr(refill):
                fill(kd + D, (kv + D) % nstage, 1)
            if const_expr(lap > 0):
                store_c.store(c00, base_row, base_col, bias=bias0)
                rocdl.sched_barrier(0)
            c01 = _mfma_quadrant(a0, b1, c01, sa0, sb1)

            # phase 2: A1 x B0
            a1 = a_s2r.load(st, 1)
            if const_expr(refill):
                fill(kd + D, (kv + D) % nstage, 2)
            if const_expr(lap > 1):
                store_c.store(c01, base_row, base_col + _REGION, bias=bias1)
                rocdl.sched_barrier(0)
            c10 = _mfma_quadrant(a1, b0, c10, sa1, sb0)

            # phase 3: A1 x B1
            c11 = _mfma_quadrant(a1, b1, c11, sa1, sb1)
            return [c00, c01, c10, c11], nsc

        zero = Vec.filled(4, 0.0, fx.Float32)
        acc = [[zero] * (_NTA * _NTB) for _ in range_constexpr(4)]

        # Prologue: scales of step 0 and the fills of steps 0 .. D-1. Step 0's own top-of-step
        # wait and barrier land step 0 in every wave before anyone reads it.
        sc = scales(0)
        for kk in range_constexpr(min(D, K_ITERS)):
            for ph in range_constexpr(3):
                fill(kk, kk % nstage, ph)

        k0 = 0
        if const_expr(n_loop > 0):
            n_acc = 4 * _NTA * _NTB

            def body(iv, carried):
                a_ = [carried[q * _NTA * _NTB : (q + 1) * _NTA * _NTB] for q in range_constexpr(4)]
                s_ = carried[n_acc:]
                for j in range_constexpr(nstage):
                    a_, s_ = step(_loop_k(iv, nstage, j), j, a_, s_)
                return [v for q in a_ for v in q] + list(s_)

            out = _scf_loop(n_loop, [v for q in acc for v in q] + sc, body)
            acc = [[Vec(v) for v in out[q * _NTA * _NTB : (q + 1) * _NTA * _NTB]] for q in range_constexpr(4)]
            sc = out[n_acc:]
            k0 = n_loop * nstage
        for k in range_constexpr(k0, K_ITERS):
            acc, sc = step(k, k, acc, sc)
        c00, c01, c10, c11 = acc

        if const_expr(_MX_EPI_LAP < 1):
            store_c.store(c00, base_row, base_col, bias=bias0)
        if const_expr(_MX_EPI_LAP < 2):
            store_c.store(c01, base_row, base_col + _REGION, bias=bias1)
        store_c.store(c10, base_row + _REGION, base_col, bias=bias0)
        store_c.store(c11, base_row + _REGION, base_col + _REGION, bias=bias1)

    return kernel_mxfp6_native_nt


_MXFP6_LAUNCH_CACHE: dict = {}
_MXFP6_COMPILED: dict = {}
_MXFP6_AUTOTUNE_CACHE: dict = {}

# (GROUP_M, num_xcd); the 2D N-band width is swept on top (see _gn_cands).
_MXFP6_CANDIDATES = [(4, 8), (8, 8)]


def _gn_cands(N):
    n_blocks = ceildiv(N, _BLOCK_N)
    return [g for g in (4, 8, 16) if n_blocks >= 2 * g]


def _get_launch(K_ITERS, gm, xcd, gn, col_safe, cstore_aux=0, nstage=None, has_bias=False):
    nstage = _NSTAGE if nstage is None else nstage
    key = (K_ITERS, gm, xcd, gn, col_safe, cstore_aux, nstage, _MX_EPI_LAP, _MX_WAVE_MAP, has_bias)
    launch = _MXFP6_LAUNCH_CACHE.get(key)
    if launch is not None:
        return launch
    kern = _build_mxfp6_nt_kernel(K_ITERS, gm, gn, xcd, col_safe, cstore_aux, nstage, has_bias)

    @flyc.jit
    def launch_mxfp6_native(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Bias: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        n_tiles: fx.Int32,
        stream: fx.Stream,
    ):
        kern(A, B, C, A_scale, B_scale, Bias, c_m, c_n, value_attrs=make_value_attrs(2, 0, "512,512")).launch(
            grid=(n_tiles, 1, 1), block=(_NWAVES * 64, 1, 1), stream=stream
        )

    _MXFP6_LAUNCH_CACHE[key] = launch_mxfp6_native
    return launch_mxfp6_native


def _autotune(M, N, K_ITERS, col_safe, args, has_bias):
    key = (M, N, K_ITERS, _NSTAGE, has_bias)
    best = _MXFP6_AUTOTUNE_CACHE.get(key)
    if best is not None:
        return best
    if (
        torch.cuda.is_current_stream_capturing()
    ):  # cannot time under capture: run each shape once eagerly first
        return _MXFP6_CANDIDATES[0][0], _MXFP6_CANDIDATES[0][1], 0
    scratch = torch.empty_like(args[2])
    targs = args[:2] + (scratch,) + args[3:]
    best_us, best, best_compiled = float("inf"), None, None
    failed = []
    cands = [(gm, xcd, 0) for gm, xcd in _MXFP6_CANDIDATES]
    for gm, xcd, gn in cands + [(_MXFP6_CANDIDATES[0][0], _MXFP6_CANDIDATES[0][1], g) for g in _gn_cands(N)]:
        try:
            launch = _get_launch(K_ITERS, gm, xcd, gn, col_safe, has_bias=has_bias)
            # Timed through a flyc.compile'd object: since flydsl 0.5 a bare @flyc.jit call retraces
            # the whole launcher at every launch, which would be most of each timed launch.
            compiled = flyc.compile(launch, *targs)
            us = robust_time(compiled or launch, targs, warmup=2, reps=3, iters=20)
        except Exception as exc:  # noqa: BLE001 -- a candidate that fails to build is skipped, and reported below
            failed.append(f"(walk, xcd, gn) = {(gm, xcd, gn)}: {type(exc).__name__}: {exc}")
            continue
        if us < best_us:
            best_us, best, best_compiled = us, (gm, xcd, gn), compiled
    if (
        failed
    ):  # never silent: a broken candidate is a build problem, and a GPU fault fails every later one too
        logger.warning(
            f"mxfp6 native autotune: {len(failed)} candidate(s) skipped for M={M} N={N} K128={K_ITERS}; first: {failed[0]}"
        )
    if best is None:
        raise RuntimeError(
            f"mxfp6 native: every candidate failed for M={M} N={N} K128={K_ITERS}; first: {failed[0]}"
        )
    _MXFP6_AUTOTUNE_CACHE[key] = best
    if best_compiled is not None:
        # the scratch output has the caller's shape and dtype, so the launch below can run it
        _MXFP6_COMPILED.setdefault((M, N, K_ITERS, best, col_safe, _NSTAGE, has_bias), best_compiled)
    return best


def gemm_mxfp6_native_flydsl_kernel(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    M: int,
    N: int,
    K: int,
    *,
    bias: "torch.Tensor | None" = None,
    out: "torch.Tensor | None" = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """MXFP6 (A6W6) dense NT GEMM on gfx950: ``C[M, N] = A[M, K] @ B[N, K]^T (+ bias)`` in bf16.

    ``a`` / ``b`` and ``a_scale`` / ``b_scale`` are the packed operand and scale blobs of the
    ``mxfp6_c0c1_256_padk2`` layout (``primus_turbo``'s ``quantize_mxfp6_*`` or AITER's
    ``quant_mxfp6_gemm``; sizes ``mxfp6_c0c1_pack_sizes``), M / N / K the logical sizes. Any M
    and N; K a multiple of 32 (the packer pads K to 128 with zero codes). ``bias`` (optional) is a
    contiguous bf16 ``[N]`` tensor, added in fp32 with one rounding. ``out`` (optional) is a
    contiguous ``[M, N]`` bf16 tensor the GEMM overwrites (beta = 0). The first call of a shape
    autotunes the tile walk: it builds and times every candidate walk (``_MXFP6_CANDIDATES`` and the ``_gn_cands`` of N) on a
    scratch copy of ``out`` (the size of the output again: 2 GiB at the largest row chunk), so run each shape once
    before a CUDA graph capture, where an untuned shape takes the default walk.
    """
    if out_dtype != torch.bfloat16:
        raise ValueError("the native MXFP6 GEMM stores bf16")
    if M < 1 or N < 1 or K < 32 or K % 32:
        raise ValueError(f"bad shape M={M} N={N} K={K}")
    for name, t, s_, rows in (("a", a, a_scale, M), ("b", b, b_scale, N)):
        nb, ns = mxfp6_c0c1_pack_sizes(rows, K)
        if t.numel() * t.element_size() != nb:
            raise ValueError(f"{name}: {t.numel() * t.element_size()} B, layout needs {nb}")
        if s_.numel() * s_.element_size() != ns:
            raise ValueError(f"{name}_scale: layout needs {ns} B")
    if bias is not None and (bias.dtype != torch.bfloat16 or bias.shape != (N,) or not bias.is_contiguous()):
        raise ValueError(f"bias must be a contiguous bf16 [{N}] tensor")
    K_ITERS = _ceil(K, _KT) // _KT
    if out is None:
        out = torch.empty(M, N, dtype=torch.bfloat16, device=a.device)
    if out.shape != (M, N) or out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError(f"out must be a contiguous bf16 [{M}, {N}] tensor")
    # 2D views: FlyDSL passes each dim as int32, and the kernel reads only the base pointers.
    a8 = a.view(torch.int8).view(-1, _UNIT)
    b8 = b.view(torch.int8).view(-1, _UNIT)
    sa = a_scale.view(torch.uint8).view(-1, _SC_UNIT)
    sb = b_scale.view(torch.uint8).view(-1, _SC_UNIT)
    has_bias = bias is not None
    bias_arg = bias.view(1, N) if has_bias else sb  # an unread tensor when there is no bias
    n_tiles = ceildiv(M, _BLOCK_M) * ceildiv(N, _BLOCK_N)
    col_safe = N % _BLOCK_N == 0
    args = (a8, b8, out, sa, sb, bias_arg, M, N, n_tiles, torch.cuda.current_stream())
    cfg = _autotune(M, N, K_ITERS, col_safe, args, has_bias)
    launch = _get_launch(K_ITERS, *cfg, col_safe, has_bias=has_bias)
    if torch.cuda.is_current_stream_capturing():
        launch(*args)
        return out
    ckey = (M, N, K_ITERS, cfg, col_safe, _NSTAGE, has_bias)
    compiled = _MXFP6_COMPILED.get(ckey)
    if compiled is None:
        compiled = compile_with_scratch_out(launch, args)
        _MXFP6_COMPILED[ckey] = compiled
    compiled(*args)
    return out


# ── reference layout helpers (torch, any device): tests and benchmarks ─────────────


def _unit_maps(rows, k, device):
    """Byte addresses of every (row, K32 group) of the c0c1_256_padk2 layout: C0 [R, G, 16],
    C1 [R, G, 8], scale [R, G] (padded rows / K included)."""
    pr, pk = _ceil(rows, _TILE), _ceil(k, _KT)
    nk_pad = pk // _KT + _GUARD
    r = torch.arange(pr, device=device).view(-1, 1)
    g = torch.arange(pk // 32, device=device).view(1, -1)
    tile_row, rem = r // _TILE, r % _TILE
    step, kg = g // 4, g % 4
    block = (rem // 16) * 64 + kg * 16 + rem % 16
    unit = tile_row * nk_pad + step
    c0 = (unit * _UNIT + block * 16).unsqueeze(-1) + torch.arange(16, device=device)
    c1 = (unit * _UNIT + _C1 + block * 8).unsqueeze(-1) + torch.arange(8, device=device)
    sc = unit * _SC_UNIT + (rem // 128) * 512 + kg * 128 + (rem % 16) * 8 + (rem % 128) // 16
    return c0, c1, sc


def pack_mxfp6_c0c1_ref(codes: torch.Tensor, scales: torch.Tensor):
    """``[R, K]`` E2M3 codes (uint8 0..63) + ``[R, K/32]`` E8M0 bytes -> (operand blob, scale
    blob) in the c0c1_256_padk2 layout; padding holds zero codes and scale byte 127, guard
    units zero. No quantization (no Hadamard): the codes are stored as given."""
    R, K = codes.shape
    assert K % 32 == 0 and scales.shape == (R, K // 32)
    pr, pk = _ceil(R, _TILE), _ceil(K, _KT)
    c = torch.zeros(pr, pk, dtype=torch.int32, device=codes.device)
    c[:R, :K] = codes.to(torch.int32) & 63
    w = c.view(pr, pk // 4, 4)
    w = w[..., 0] | w[..., 1] << 6 | w[..., 2] << 12 | w[..., 3] << 18
    by = torch.stack((w & 255, (w >> 8) & 255, (w >> 16) & 255), -1).to(torch.uint8).view(pr, pk // 32, 24)
    s = torch.full((pr, pk // 32), 127, dtype=torch.uint8, device=codes.device)
    s[:R, : K // 32] = scales.view(torch.uint8)
    nb, ns = mxfp6_c0c1_pack_sizes(R, K)
    blob = torch.zeros(nb, dtype=torch.uint8, device=codes.device)
    sblob = torch.zeros(ns, dtype=torch.uint8, device=codes.device)
    c0, c1, sc = _unit_maps(R, K, codes.device)
    blob[c0.reshape(-1)] = by[..., :16].reshape(-1)
    blob[c1.reshape(-1)] = by[..., 16:].reshape(-1)
    sblob[sc.reshape(-1)] = s.reshape(-1)
    return blob, sblob


def unpack_mxfp6_c0c1_ref(blob: torch.Tensor, sblob: torch.Tensor, rows: int, k: int):
    """Inverse of ``pack_mxfp6_c0c1_ref``: ``(codes [rows, k] uint8, scales [rows, k/32] uint8)``."""
    c0, c1, sc = _unit_maps(rows, k, blob.device)
    b = blob.view(torch.uint8)
    by = torch.cat((b[c0], b[c1]), -1).to(torch.int32)  # [PR, G, 24]
    pr, g = by.shape[0], by.shape[1]
    by = by.view(pr, g * 8, 3)
    w = by[..., 0] | by[..., 1] << 8 | by[..., 2] << 16
    codes = torch.stack([(w >> (6 * i)) & 63 for i in range(4)], -1).reshape(pr, g * 32)
    scales = sblob.view(torch.uint8)[sc]
    return codes[:rows, :k].to(torch.uint8).contiguous(), scales[:rows, : k // 32].contiguous()
