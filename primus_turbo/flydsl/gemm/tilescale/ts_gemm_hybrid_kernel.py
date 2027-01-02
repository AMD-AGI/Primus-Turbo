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

"""Tilescale MXFP6-A GEMMs for gfx950 as FlyDSL kernels: ``out[M, N] = A @ B^T`` in bf16 on tilescale operands.

Each kernel is FlyDSL code that sets up one 256 x 256 output tile -- LDS stages, per-lane DMA and LDS-read offsets
(with the bank-conflict-free C0 / C1 swizzles), buffer resources, the tile's (bm, bn) from the grouped / XCD-aware
tile order -- and then runs the tile in one inline-asm block written by ``ts_gemm_hybrid_asm``. Kernels are compiled on
first use through FlyDSL (and its on-disk cache) and kept per device.

* ``ts_gemm_a6_generic``: A and B FP6 (A6W6), optional bias; one compiled kernel per (K-loop class, bias) serves
  every M, N multiple of 256 and every K of its class (a multiple of 512, K/128 = class mod 12, at least
  ``generic_kmin``). Its symbol is ``generic_kernel_name(kcls, bias)``, the name
  ``gemm_tilescale_utils.TILESCALE_KERNELS`` lists.
* ``ts_gemm_a6w6_cat``: the two-segment A6W6 GEMM with the gated-residual epilogue, one kernel per shape (M, N, both
  K and the gate-row count; any shape of ``ts_gemm_hybrid_asm.cat_shape_ok``).

Operand buffers are the tilescale packs as bytes (``primus_turbo.pytorch.core.tilescale``): an FP6 operand is its C0
plane ([rows, K/2]) followed by its C1 plane ([rows, K/4]); scale slabs are the packed per-tile slabs
(``rows * K / 128`` dwords). The callers (``ts_gemm_hybrid_op``, ``gemm_tilescale_impl``) validate shapes, sizes,
alignment and devices; the functions here assume valid operands.
"""

import functools
import threading
from typing import Dict, Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import T

# The stock module, not the selector: FLUX_* settings must not swap a Flux fork or the P3 backend under the MXFP6 paths.
from primus_turbo.flydsl.gemm.gemm_mxfp4_kernel_stock import grouped_xcd_pid
from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_common import (
    A0_STAGE,
    A1_STAGE,
    B0_STAGE,
    B1_STAGE,
    BM,
    BN,
    NS_A0,
    NS_A1,
    NS_B0,
    NS_B1,
    NSTAGE,
    NTA,
    NTB,
    c0_g2s_src,
    c0_read_off,
    c1_g2s_src,
    c1_read_off,
)
from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_asm import (
    CAT_PRELOAD_GATE_ROWS,
    TsCat,
    cat_gate_rows_ok,
    cat_shape_ok,
    generic_ref_nb,
    ts_gemm_asm,
    ts_gemm_cat_asm,
)
from primus_turbo.flydsl.utils import buffer_ops
from primus_turbo.flydsl.utils.gemm_helper_stock import address_kernel, current_stream, ir_value
from primus_turbo.flydsl.utils.prims import udiv, umod

__all__ = ["cat_kernel_name", "generic_kernel_name", "ts_gemm_a6_generic", "ts_gemm_a6w6_cat"]

# One workgroup per tile, one wave per SIMD.
_ATTRS = {
    "rocdl.flat_work_group_size": "256,256",
    "rocdl.waves_per_eu": 1,
}
# Tile order: groups of 4 tile rows, tiles spread over the 8 XCDs.
_GROUP_M, _NUM_XCDS = 4, 8


def _lds_storage():
    """Three LDS stages per plane (144 KiB)."""
    anns = {
        "A0": fx.Array[fx.Float8E4M3FN, NSTAGE * A0_STAGE, 16],
        "A1": fx.Array[fx.Float8E4M3FN, NSTAGE * A1_STAGE, 16],
        "B0": fx.Array[fx.Float8E4M3FN, NSTAGE * B0_STAGE, 16],
        "B1": fx.Array[fx.Float8E4M3FN, NSTAGE * B1_STAGE, 16],
    }
    return fx.struct(type("TsGemmLds", (), {"__annotations__": anns}))


class _Lanes:
    """Per-lane coordinates and the operand offsets every variant passes to the block first."""

    def __init__(self, lds):
        tid = fx.thread_idx.x
        self.lane_id = umod(tid, 64)
        self.wave_id = udiv(tid, 64)
        self.wave_m = udiv(self.wave_id, 2)
        self.wave_n = umod(self.wave_id, 2)
        self.lane16 = umod(self.lane_id, 16)
        self.g = udiv(self.lane_id, 16)
        self.lds = lds

    @staticmethod
    def lds_addr(arr):
        return fx.Int32(fx.ptrtoint(arr.ptr))

    def read_bases(self):
        """LDS read bases of A0, A1, B0, B1 (this lane's row and k-group, swizzled)."""
        ra = self.wave_m * fx.Int32(NTA * 16) + self.lane16
        rb = self.wave_n * fx.Int32(NTB * 16) + self.lane16
        a = self.lds_addr
        return [
            a(self.lds.A0) + c0_read_off(ra, self.g),
            a(self.lds.A1) + c1_read_off(ra, self.g),
            a(self.lds.B0) + c0_read_off(rb, self.g),
            a(self.lds.B1) + c1_read_off(rb, self.g),
        ]

    def dma_bases(self):
        """M0 values of the four planes' DMA (this wave's 1 KiB per step)."""
        return [
            rocdl.readfirstlane(T.i32, self.lds_addr(arr) + self.wave_id * fx.Int32(1024))
            for arr in (self.lds.A0, self.lds.A1, self.lds.B0, self.lds.B1)
        ]

    def dma_voffsets(self, k2_0, k2_1):
        """Per-lane DMA source offsets of every step: A0 (4), A1 (2), B0 (2), B1 (1)."""
        lane, wave = self.lane_id, self.wave_id
        return (
            [fx.Int32(c0_g2s_src(lane, wave, s, k2_0)) for s in range(NS_A0)]
            + [fx.Int32(c1_g2s_src(lane, wave, s, k2_1)) for s in range(NS_A1)]
            + [fx.Int32(c0_g2s_src(lane, wave, s, k2_0)) for s in range(NS_B0)]
            + [fx.Int32(c1_g2s_src(lane, wave, s, k2_1)) for s in range(NS_B1)]
        )

    def store_cols(self):
        """This lane's first output column in a tile (after the permlane16 swaps of the store)."""
        rg = udiv(self.lane_id, 16)  # rg 0 -> 0, 1 -> 16, 2 -> 8, 3 -> 24
        return self.wave_n * fx.Int32(NTB * 16) + umod(rg, 2) * fx.Int32(16) + udiv(rg, 2) * fx.Int32(8)

    def full_line_deltas(self, ldc_b):
        """Voffset deltas of the full-line stores (``ts_gemm_hybrid_asm`` fl_merge): lanes 8-15 of a 16-lane row move up
        8 rows and 64 B right in the rows 0-7 store; lanes 0-7 move down 8 rows in the rows 8-15 store."""
        hi8 = udiv(self.lane16, 8)
        return [
            hi8 * (fx.Int32(64) - fx.Int32(8) * ldc_b),
            (fx.Int32(1) - hi8) * (fx.Int32(8) * ldc_b) + hi8 * fx.Int32(64),
        ]

    def store_voffsets(self, ldc_b, col0):
        """C byte offsets of this lane's 8 rows (one per m-fragment) at column ``col0``."""
        return [
            (self.wave_m * fx.Int32(NTA * 16) + fx.Int32(ii * 16) + self.lane16) * ldc_b + col0 * fx.Int32(2)
            for ii in range(NTA)
        ]


def _srd(addr, nbytes):
    """Buffer resource of ``nbytes`` at device address ``addr`` (an Int64 kernel argument)."""
    return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


# ── kernel arguments ───────────────────────────────────────────────────────────────────────────────────────────────
# The kernels take every operand as its device address (``address_kernel``): the host passes data_ptr() integers.
_kernel = address_kernel


_GENERIC_OPERANDS = [("A0", 2), ("A1", 2), ("B0", 2), ("B1", 2), ("C", 2), ("A_scale", 1), ("B_scale", 1),
                     ("c_m", 0), ("c_n", 0), ("c_k", 0)]  # fmt: skip
_CAT_OPERANDS = _GENERIC_OPERANDS[:9] + [
    ("A2", 1), ("B20", 1), ("B21", 1), ("SA2", 1), ("SB2", 1), ("X", 1), ("G", 1), ("Bias", 1), ("H", 1), ("ldg", 0),
]  # fmt: skip


def _run_block(blk, ins):
    _llvm.inline_asm(ir.Type.parse(blk.result_type), [ir_value(x) for x in ins], blk.text, blk.constraints,
                     has_side_effects=True)  # fmt: skip


# ── shape-generic A6W6 ──────────────────────────────────────────────────────────────────────────────────────


def generic_kernel_name(kcls: int, bias: bool) -> str:
    """Symbol of the generic kernel of K-loop class ``kcls`` (one per variant)."""
    return f"ts_gemm_a6w6_generic_kc{kcls}" + ("_bias" if bias else "")


@functools.lru_cache(maxsize=None)
def _generic_launch(kcls: int, bias: bool):
    blk = ts_gemm_asm(generic_ref_nb(kcls), bias=bias)
    Lds = _lds_storage()
    name = generic_kernel_name(kcls, bias)
    attrs = dict(_ATTRS)  # a launch reads no mutable global: FlyDSL snapshots those into its cache key

    def body(A0, A1, B0, B1, C, A_scale, B_scale, c_m, c_n, c_k, Bias):
        ln = _Lanes(fx.SharedAllocator().allocate(Lds).peek())
        k2_0, k2_1, k128 = udiv(c_k, 2), udiv(c_k, 4), udiv(c_k, 128)
        rd = ln.read_bases()
        mb = ln.dma_bases()
        vo = ln.dma_voffsets(k2_0, k2_1)
        rs = [_srd(A0, c_m * k2_0), _srd(A1, c_m * k2_1), _srd(B0, c_n * k2_0), _srd(B1, c_n * k2_1)]
        # packed scales: (rows / 64) * (K / 128) * 256 bytes per operand
        sa_rsrc = _srd(A_scale, c_m * k128 * 4)
        sb_rsrc = _srd(B_scale, c_n * k128 * 4)
        scv = ln.lane_id * fx.Int32(16)
        wA = rocdl.readfirstlane(T.i32, ln.wave_m * k128 * fx.Int32(512))
        wB = rocdl.readfirstlane(T.i32, ln.wave_n * k128 * fx.Int32(512))
        ldc_b = c_n * fx.Int32(2)
        srC = _srd(C, c_m * ldc_b)
        vc = ln.store_voffsets(ldc_b, ln.store_cols())
        bm, bn = grouped_xcd_pid(
            fx.block_idx.x, c_m, c_n, BM, BN, group_m=_GROUP_M, num_xcds=_NUM_XCDS, group_n=0
        )
        slot = rocdl.readfirstlane(T.i32, bm + bn * fx.Int32(65536))
        unused_l2pf = [fx.Int32(0)] * 4
        ins = rd + mb + vo + rs + [sa_rsrc, sb_rsrc, scv, wA, wB, srC] + vc + [slot, slot] + unused_l2pf
        if bias:
            ins = ins + [
                _srd(Bias, c_n * fx.Int32(2)),
                (ln.wave_n * fx.Int32(NTB * 16) + udiv(ln.lane_id, 16) * fx.Int32(4)) * fx.Int32(2),
            ]
        sg = lambda v: rocdl.readfirstlane(T.i32, v)  # noqa: E731
        ins = ins + [
            sg(fx.Int32(256) * k2_0),  # A / B C0 tile stride
            sg(fx.Int32(256) * k2_1),  # C1 tile stride
            sg(fx.Int32(128) * k2_0),  # B's right half, C0
            sg(fx.Int32(128) * k2_1),  # B's right half, C1
            sg(k128 * fx.Int32(1024)),  # scale tile stride
            sg(fx.Int32(256) * ldc_b),  # C tile stride
            sg(udiv(k128 - fx.Int32(blk.steps_emitted), 12) + fx.Int32(1)),  # K-loop trips
        ]
        ins = ins + ln.full_line_deltas(ldc_b)
        _run_block(blk, ins)

    if bias:
        ts_gemm_a6_generic_bias = _kernel(name, _GENERIC_OPERANDS + [("Bias", 1)], body)

        @flyc.jit
        def launch_bias(
            A0: fx.Int64, A1: fx.Int64, B0: fx.Int64, B1: fx.Int64, C: fx.Int64, A_scale: fx.Int64,
            B_scale: fx.Int64, c_m: fx.Int32, c_n: fx.Int32, c_k: fx.Int32, Bias: fx.Int64, grid: fx.Int32,
            stream: fx.Stream,
        ):  # fmt: skip
            ts_gemm_a6_generic_bias(
                A0, A1, B0, B1, C, A_scale, B_scale, c_m, c_n, c_k, Bias, value_attrs=attrs
            ).launch(grid=(grid, 1, 1), block=(256, 1, 1), stream=stream)

        return launch_bias

    ts_gemm_a6_generic = _kernel(name, _GENERIC_OPERANDS, lambda *v: body(*v, None))

    @flyc.jit
    def launch(
        A0: fx.Int64, A1: fx.Int64, B0: fx.Int64, B1: fx.Int64, C: fx.Int64, A_scale: fx.Int64,
        B_scale: fx.Int64, c_m: fx.Int32, c_n: fx.Int32, c_k: fx.Int32, grid: fx.Int32, stream: fx.Stream,
    ):  # fmt: skip
        ts_gemm_a6_generic(A0, A1, B0, B1, C, A_scale, B_scale, c_m, c_n, c_k, value_attrs=attrs).launch(
            grid=(grid, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch


# ── two-segment A6W6 with the gated-residual epilogue ──────────────────────────────────────────────────────────────

# Tile order of the two-segment kernel: groups of 4 tile rows and 4 tile columns over the 8 XCDs (the MXFP4 GEMM's
# pick for the same shape).
_CAT_GROUP_N = 4


def cat_kernel_name(m: int, n: int, k: int, k2: int, batch: int) -> str:
    """Symbol of the two-segment kernel of one shape and gate-table row count."""
    return f"ts_gemm_a6w6_cat_{m}x{n}x{k}x{k2}_b{batch}"


def _cat_gate_row(ln, batch: int):
    """``row % batch`` for this lane's row in its wave's first m-fragment (``wave_m * 128 + lane16``; a tile starts
    at a multiple of 256 rows, so the tile-relative row decides). The block reaches the other fragments' rows from
    it: + 16 rows for odd fragments when ``batch`` is 32, the same row when it is smaller (the 16-row step operand is
    0), + ``(16 ii) % batch`` rows per store unit when it is larger."""
    if 16 <= batch <= 128:
        return ln.lane16  # wave_m * 128 is a multiple of batch
    if batch > 128:
        return ln.wave_m * fx.Int32(128) + ln.lane16
    return umod(ln.lane16, batch)


# The launcher of one shape, kept for the 128 most recent shapes. ``_run`` calls this only when it compiles a kernel
# (a ``_COMPILED`` miss), so on one device the cache never hits (a second device compiling the same shape is its one
# hit): it does not bound what a variable M grows, which is ``_COMPILED``, never evicted.
@functools.lru_cache(maxsize=128)
def _cat_launch(m: int, n: int, k: int, k2: int, batch: int):
    """The launcher of the two-segment kernel of one shape. Keyed by the whole shape with M compiled into the kernel (as
    N, K, K2 and the gate rows are): each new M builds and compiles another kernel on its first call, and the compiled
    kernel is kept for the life of the process (``_COMPILED``: one per device and shape, never evicted, so a
    variable-M workload holds one per M). This cache holds the launchers of the 128 most recent shapes; ``_run`` asks
    for one only when it compiles, so the cache is consulted once per device and shape and does not limit that
    growth. A variable-M workload, or a CUDA graph capture (no compile inside it), needs a warm-up call per M."""
    if not cat_shape_ok(m, n, k, k2, batch):
        raise ValueError(f"no two-segment tilescale kernel for {m}x{n}x({k}+{k2}) with {batch} gate rows")
    k2_0, k2_1, k128 = k // 2, k // 4, k // 128
    attrs = dict(_ATTRS)  # a launch reads no mutable global (see _generic_launch)
    blk = ts_gemm_cat_asm(TsCat(k128, k2 // 128, m, n, batch))
    Lds = _lds_storage()
    n_pids = (m // BM, n // BN)

    def body(A0, A1, B0, B1, C, A_scale, B_scale, c_m, c_n, A2, B20, B21, SA2, SB2, X, G, Bias, H, ldg):
        ln = _Lanes(fx.SharedAllocator().allocate(Lds).peek())
        rd = ln.read_bases()
        mb = ln.dma_bases()
        vo = ln.dma_voffsets(k2_0, k2_1)
        rs = [_srd(A0, m * k2_0), _srd(A1, m * k2_1), _srd(B0, n * k2_0), _srd(B1, n * k2_1)]
        sa_rsrc = _srd(A_scale, m * k128 * 4)  # packed scales: (rows / 64) * (K / 128) * 256 bytes
        sb_rsrc = _srd(B_scale, n * k128 * 4)
        scv = ln.lane_id * fx.Int32(16)
        wA = rocdl.readfirstlane(T.i32, ln.wave_m * fx.Int32(k128 * 512))
        wB = rocdl.readfirstlane(T.i32, ln.wave_n * fx.Int32(k128 * 512))
        srC = _srd(C, m * n * 2)
        col0 = ln.store_cols()
        vc = ln.store_voffsets(fx.Int32(n * 2), col0)
        bm, bn = grouped_xcd_pid(
            fx.block_idx.x, c_m, c_n, BM, BN, group_m=_GROUP_M, num_xcds=_NUM_XCDS, group_n=_CAT_GROUP_N,
            n_pids=n_pids,
        )  # fmt: skip
        slot = rocdl.readfirstlane(T.i32, bm + bn * fx.Int32(65536))
        # L2-prefetch voffsets: the block takes them and reads none (no L2 prefetch); dropping them changes the code.
        lane, wave = ln.lane_id, ln.wave_id
        l8 = umod(lane, 8) * fx.Int32(128)
        q = udiv(lane, 8)
        unused_l2pf = [
            (umod(q, 4) * fx.Int32(4) + wave) * fx.Int32(16 * k2_0) + l8,
            (umod(q, 2) * fx.Int32(4) + wave) * fx.Int32(32 * k2_1) + l8,
            udiv(umod(q, 4), 2) * fx.Int32(128 * k2_0)
            + (umod(q, 2) * fx.Int32(4) + wave) * fx.Int32(16 * k2_0)
            + l8,
            umod(q, 2) * fx.Int32(128 * k2_1) + wave * fx.Int32(32 * k2_1) + l8,
        ]
        ins = rd + mb + vo + rs + [sa_rsrc, sb_rsrc, scv, wA, wB, srC] + vc + [slot, slot] + unused_l2pf
        # epilogue: x, the gate table (batch rows at row stride ldg from the gate column of row 0), bias, h. The gate's
        # byte size and its row offsets are Int32 here: ``_select_cat`` refuses a gate that spans more than an Int32.
        ins = ins + [_srd(X, m * n * 2), _srd(G, (fx.Int32(batch - 1) * ldg + fx.Int32(n)) * fx.Int32(2)),
                     _srd(Bias, n * 2), _srd(H, m * n * 2)]  # fmt: skip
        ins = ins + [_cat_gate_row(ln, batch) * (ldg * fx.Int32(2)) + col0 * fx.Int32(2), col0 * fx.Int32(2)]
        # segment 1: A2 (C0 then C1), B2's planes, the scale slabs; the wave id; 16 gate rows in bytes
        ins = ins + [
            _srd(A2, m * k2 * 3 // 4), _srd(B20, n * k2 // 2), _srd(B21, n * k2 // 4), _srd(SA2, m * k2 // 32),
            _srd(SB2, n * k2 // 32), rocdl.readfirstlane(T.i32, ln.wave_id),
            rocdl.readfirstlane(T.i32, ldg * fx.Int32(32) if batch >= CAT_PRELOAD_GATE_ROWS else fx.Int32(0)),
        ]  # fmt: skip
        ins = ins + ln.full_line_deltas(fx.Int32(n * 2))
        _run_block(blk, ins)

    ts_gemm_a6w6_cat = _kernel(cat_kernel_name(m, n, k, k2, batch), _CAT_OPERANDS, body)

    grid = n_pids[0] * n_pids[1]

    @flyc.jit
    def launch(
        A0: fx.Int64, A1: fx.Int64, B0: fx.Int64, B1: fx.Int64, C: fx.Int64, A_scale: fx.Int64,
        B_scale: fx.Int64, c_m: fx.Int32, c_n: fx.Int32, A2: fx.Int64, B20: fx.Int64, B21: fx.Int64,
        SA2: fx.Int64, SB2: fx.Int64, X: fx.Int64, G: fx.Int64, Bias: fx.Int64, H: fx.Int64, ldg: fx.Int32,
        stream: fx.Stream,
    ):  # fmt: skip
        ts_gemm_a6w6_cat(
            A0, A1, B0, B1, C, A_scale, B_scale, c_m, c_n, A2, B20, B21, SA2, SB2, X, G, Bias, H, ldg,
            value_attrs=attrs,
        ).launch(grid=(grid, 1, 1), block=(256, 1, 1), stream=stream)  # fmt: skip

    return launch


# ── host entries ───────────────────────────────────────────────────────────────────────────────────────────────────
# The kernels take every operand as its device address (Int64) and the plane bases are computed here, so a call
# builds no tensor views and FlyDSL packs plain integers: data_ptr() and integer arithmetic, then one launch.

# One compiled kernel per (device, key), never evicted: the two-segment kernel is keyed by M, so a variable-M workload
# adds an entry per M.
_COMPILED: Dict[tuple, object] = {}
_LOCK = threading.Lock()


def _run(key: tuple, build, args: tuple) -> None:
    """Run the kernel of ``key`` (device index first) on ``args``: the first call per key compiles ``build()`` --
    which also runs it once, as FlyDSL's compile does -- later calls go through the compiled object."""
    compiled = _COMPILED.get(key)
    if compiled is not None:
        compiled(*args)
        return
    with _LOCK:
        compiled = _COMPILED.get(key)
        if compiled is None:
            with torch.cuda.device(key[0]):
                _COMPILED[key] = flyc.compile(build(), *args)
            return
    compiled(*args)


def generic_args(a, a_scale, b, b_scale, out, k: int, bias=None) -> tuple:
    """Launch arguments of ``ts_gemm_a6_generic`` (without the stream): the planes' addresses (an FP6 operand's
    C0 plane [rows, K/2] then its C1 plane [rows, K/4]), C, the scale slabs, M, N, K, the bias, the grid."""
    m, n = out.shape
    pa, pb = a.data_ptr(), b.data_ptr()
    args = (pa, pa + m * k // 2, pb, pb + n * k // 2, out.data_ptr(), a_scale.data_ptr(),
            b_scale.data_ptr(), m, n, k)  # fmt: skip
    if bias is not None:
        args += (bias.data_ptr(),)
    return args + ((m // BM) * (n // BN),)


def cat_args(
    a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k: int, k2: int
) -> tuple:
    """Launch arguments of ``ts_gemm_a6w6_cat`` (without the stream); the gate from its row 0, rows at its row
    stride ``gate.stride(0)`` (for a one-row gate N stands in for it)."""
    m, n = out.shape
    pa, pb, pb2 = a.data_ptr(), b.data_ptr(), b2.data_ptr()
    # one gate row: the kernel reads no row stride, and the stride of a size-1 dimension is not constrained (it is an
    # Int32 argument), so N stands in for it
    ldg = gate.stride(0) if gate.shape[0] > 1 else n
    return (
        pa, pa + m * k // 2, pb, pb + n * k // 2, out.data_ptr(), a_scale.data_ptr(), b_scale.data_ptr(), m, n,
        a2.data_ptr(), pb2, pb2 + n * k2 // 2, a2_scale.data_ptr(), b2_scale.data_ptr(), x.data_ptr(),
        gate.data_ptr(), bias.data_ptr(), h.data_ptr(), ldg,
    )  # fmt: skip


def ts_gemm_a6_generic(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    k: int,
    *,
    kcls: int,
    bias: Optional[torch.Tensor] = None,
) -> None:
    """``out[M, N] = A @ B^T (+ bias)``, M and N from ``out``: A and B FP6 tilescale buffers (scales at
    interleave 0); K in class ``kcls`` (K/128 mod 12)."""
    dev = out.device
    has_bias = bias is not None
    args = generic_args(a, a_scale, b, b_scale, out, k, bias) + (current_stream(dev),)
    _run((dev.index, "generic", kcls, has_bias), lambda: _generic_launch(kcls, has_bias), args)


def ts_gemm_a6w6_cat(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    a2: torch.Tensor,
    a2_scale: torch.Tensor,
    b2: torch.Tensor,
    b2_scale: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    h: torch.Tensor,
    k: int,
    k2: int,
) -> None:
    """The two-segment GEMM (run by the FLYDSL_HYBRID entry of ``gemm_fp6_cat_out_impl``): segment 0 over ``k``, segment
    1 over ``k2``, both A6W6 tilescale buffers; ``gate`` [batch, N] (``ts_gemm_hybrid_asm.cat_gate_rows_ok``) at row
    stride ``gate.stride(0)``; M, N from ``out``.

    The kernel is compiled per (M, N, K, K2, gate rows) on its first call (``_cat_launch``): each new M compiles
    another kernel, so a variable-M workload or a CUDA graph capture needs a warm-up call per M."""
    dev = out.device
    m, n = out.shape
    batch = gate.shape[0]
    if not cat_gate_rows_ok(batch):
        raise ValueError(
            f"the two-segment tilescale kernel reads a power-of-two gate table of at most 256 rows, got {batch} "
            "gate rows"
        )
    args = cat_args(a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate, out, h, k, k2)
    _run(
        (dev.index, "cat", m, n, k, k2, batch),
        lambda: _cat_launch(m, n, k, k2, batch),
        args + (current_stream(dev),),
    )
