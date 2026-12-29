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

"""Main loop of the tilescale MXFP6-A GEMMs, as the text of one inline-asm block.

The kernels (``ts_gemm_hybrid_kernel``) are FlyDSL kernels: FlyDSL computes the per-lane addresses, buffer resources and
LDS bases, and hands them to one inline-asm block that runs the whole tile -- global->LDS DMA, LDS reads, the scaled
MFMAs and the store epilogue. This module writes that block. It is plain Python (no FlyDSL import), so the text,
its operand interface and its K-loop structure can be checked on any host.

Tile and pipeline
-----------------
One 256 x 256 output tile per 256-thread workgroup; 4 waves (2 x 2), a wave owns 128 rows x (2 x 64) columns as
8 x 8 MFMA quads (``v_mfma_scale_f32_16x16x128_f8f6f4``, issued C^T: B operand first), 256 fp32 accumulators in
AGPRs. A is FP6 (E2M3) in two planes per row, C0 (bytes 0-15 of each 32-value group, ``ds_read_b128``) and C1 (bytes
16-23, ``ds_read_b64``); B is FP6 the same way. Operands
are the tilescale layout's K128-blocked planes (every DMA instruction reads one contiguous KiB). The K loop runs
K128 steps through three LDS stages (144 KiB) with the DMA of step b + 3 issued during step b; two steps share one
packed scale load (two VGPR sets, ping-pong). Steady-state steps repeat with a period of 12 (3 stages x 2 scale
sets x 2 steps) and run as a hardware loop, entered at a computed step so that the steady steps left after the last
whole trip run as a partial trip instead of an unrolled copy (only the steps that differ from the loop body follow
it). The C store (``v_cvt_pk_bf16_f32`` + ``v_permlane16_swap`` +
``buffer_store_dwordx4``) is folded into the last K128 step as the accumulators retire; the two units of a 64-column
run swap half rows (DPP) so that every store writes whole 128-B lines.

Wait states: the generator places no ``s_nop`` itself. The text ends in ``asm_block.fill_hazards``, which inserts the
smallest padding that satisfies the gfx950 rules of LLVM's ``GCNHazardRecognizer`` as ``asm_block.WaitStates`` models
them (MFMA result -> VALU / memory read, permlane operand, DPP source, SALU write of M0 -> LDS-DMA); in the generic
blocks that is one wait state before each ``v_permlane16_swap`` and one before each of the 36 prologue DMAs (the loop's
DMAs issue an MFMA slot behind their M0 write, as the gap scheduler pushes them as two ops).

Every ``s_waitcnt`` is derived from an issue-order model of the vmcnt / lgkmcnt counters (``Counters``), not from
timing. The block is one ``llvm.inline_asm`` -- never one per instruction: LLVM does not see the hazards between
inline-asm MFMAs, so the block carries its own waits. It declares the registers it writes (the VGPR / AGPR ranges, SCC)
and memory as clobbered and drains its own LDS traffic before it ends. It also writes M0 (the LDS-DMA base), which
LLVM reserves and will not take as a clobber; that is safe because nothing of FlyDSL's code runs after the block.

Variants
--------
* Shape-generic (``ts_gemm_hybrid_asm``): one block serves every (M, N) and every K of a K-loop class (K/128 mod 12): the
  shape-dependent quantities (tile strides, B's right-half offsets, the scale and C tile strides, the K-loop trip
  count) are SGPR operands the kernel computes from the runtime shape. ``bias`` adds fp32(bias) before the one
  rounding.
* Two-segment (``ts_gemm_cat_asm``): an A6W6 GEMM over two operand segments -- K128 steps [0, NB0) read segment
  0's operands, steps [NB0, NB0 + NB1) segment 1's, through extra operands -- into one fp32 accumulator; the store
  epilogue writes ``h = bf16(bf16(acc) + bias)`` and ``out = bf16(fma(gate[row % G], h32, x))`` for sbhd rows. One
  block per shape (M, N, both K and the gate-row count G are immediates or select the code), generated for any
  shape of the rule ``cat_shape_ok``. G <= 32: every lane's gate rows are fixed for the whole tile and loaded once
  at its entry; G 64..256: each store unit loads its gate row next to its x (``gate[row % G]`` is the tile row
  modulo G, because a tile's first row is a multiple of 256).

Operand interface (in order; ``constraints`` lists them): scratch SGPR outputs, (two-segment: A's six DMA voffsets,
which the block rewrites for segment 1, each tied to its input,) the two tile-slot outputs tied to their inputs, then
the inputs: LDS read bases (4 v), LDS DMA bases (4 s, M0 values), DMA voffsets (9 v), operand
SRDs (4 s), scale SRDs (2 s), scale voffset (v), per-wave scale offsets (2 s), C SRD (s), C row voffsets (8 v),
tile slots (2, ``bm | bn << 16``), four L2-prefetch voffsets (unused here: no L2 prefetch; kept so the operand
list and the compiled code stay those of the tuned kernels), then the bias SRD + voffset (bias only) and the 7 shape
SGPRs (generic), or the epilogue's x / gate / bias / h SRDs, its gate and bias voffsets and segment 1's SRDs, wave
id and gate stride (two-segment); last the two per-lane voffset deltas of the full-line stores (v).
"""

from typing import List, NamedTuple, Optional

from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_common import (
    BM,
    BN,
    KLOOP_PERIOD,
    NQ,
    NS_A0,
    NS_A1,
    NS_B0,
    NS_B1,
    NSTAGE,
    NTA,
    NTB,
    SC_PAIR,
    ST_MOD,
    STORE_AGE,
    VBF,
    VBP,
    VSC,
    Counters,
    HybridAsm,
    clobbers,
    dma_pairs,
    find_kloop,
    finish,
    mfma_line,
    phase_cells,
    read_lines,
    step_plan,
    unit_order,
    unpack_slot,
)
from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_common import store_unit as store_unit_lines

__all__ = [
    "CAT_MAX_GATE_ROWS",
    "CAT_PRELOAD_GATE_ROWS",
    "TsCat",
    "cat_gate_rows_ok",
    "cat_shape_ok",
    "generic_kmin",
    "generic_ref_nb",
    "ts_gemm_asm",
    "ts_gemm_cat_asm",
]

# ── scheduler constants (the geometry and the register map are in gemm_mxfp6_hybrid_common) ─────────────────────
_KST = 1024  # K128-block stride of a 16- (C0) / 32-row (C1) group in the K128-blocked planes
# The per-step barrier sits after this MFMA (or the first refill, if earlier); 12 measured best, not 8 / 16. (The
# aiter / kblk generator's fixed DMA slots use 8, see gemm_mxfp6_hybrid_asm.)
_BAR_MFMA = 12
# Issue costs (cycles) for spreading non-MFMA work over the gaps between MFMAs (see the K128 steps in _block): a gap
# holds _GAP_BUDGET cycles of other issue next to one MFMA without delaying the next MFMA (measured in instruction traces).
_GAP_BUDGET = 8
_COST_LDS128, _COST_LDS64 = 8, 4  # ds_read_b128 / ds_read_b64
_COST_SALU = 4
_COST_VMEM = 8  # a scale load or an LDS-DMA buffer_load (its s_add m0 is a SALU op of its own)
# A refill overwrites the VGPRs its fragment's last MFMA reads: issued right behind that MFMA it waits ~12 cycles for
# the MFMA to read them (instruction traces), so it is released this many MFMAs later.
_REFILL_DELAY = 1
# Two-segment epilogue VGPRs: bias packed bf16 v144-159 [(half, n-pair)], gate packed bf16 v160-191 [(row parity,
# half, n-pair)] (per-unit gate rows: v160-175, one slot per unit in flight), fp32 temps v232-235, x / h unit slots
# (4 units in flight) from v192-207 and v236-251.
_EB, _EG, _ET = 144, 160, 232
_E_SLOTS = (192, 196, 200, 204, 236, 240, 244, 248)
_E_UNITS = len(_E_SLOTS) // 2  # x / h units in flight
_E_PRE = 3  # the first x loads issue at the start of K128 step NB - _E_PRE
_MSK = "0xffff0000"


# Gate tables of up to this many rows are loaded once per tile: a lane's rows are lane16 + 16 * (fragment parity),
# so its gate rows are (lane16 + 16 p) % G, two per lane. Larger tables (up to a tile's rows) are read per store unit.
CAT_PRELOAD_GATE_ROWS = 32
CAT_MAX_GATE_ROWS = BM


def cat_gate_rows_ok(batch: int) -> bool:
    """Gate-table row counts the two-segment epilogue serves: ``gate[row % batch]`` must be the same row for row r
    of every tile, i.e. ``batch`` divides the tile's 256 rows (a power of two, 1..256)."""
    return 1 <= batch <= CAT_MAX_GATE_ROWS and not batch & (batch - 1)


def cat_shape_ok(m: int, n: int, k: int, k2: int, batch: int) -> bool:
    """Shapes the two-segment generator accepts: M, N multiples of the 256 tile; each segment a multiple of 256 in K
    (a packed-scale pair never straddles the switch), segment 0 at least 768 and segment 1 at least 512 (the switch
    sits three steps ahead of segment 1, the scale switch one pair ahead), the sum a multiple of 512 (the scale sets
    alternate per K256 pair); a power-of-two gate table of at most 256 rows; every operand addressable by a 32-bit
    buffer offset."""
    return (
        m > 0 and n > 0 and m % BM == 0 and n % BN == 0
        and k % 256 == 0 and k2 % 256 == 0 and k >= 768 and k2 >= 512 and (k + k2) % 512 == 0
        and cat_gate_rows_ok(batch)
        and max(m, n) * max(k, k2) * 3 // 4 < 1 << 32 and m * n * 2 < 1 << 32
    )  # fmt: skip


class TsCat(NamedTuple):
    """A two-segment GEMM: segment 0 has ``nb0`` K128 steps, segment 1 ``nb1``; ``m`` x ``n`` output; a gate table
    of ``batch`` rows (``cat_gate_rows_ok``)."""

    nb0: int
    nb1: int
    m: int
    n: int
    batch: int = CAT_PRELOAD_GATE_ROWS


def ts_gemm_asm(nb: int, *, bias: bool = False) -> HybridAsm:
    """The shape-generic block of ``nb``'s K-loop class (``nb`` K128 steps: the text is the same for every
    ``nb`` of the class that the generator sees two loop trips in). ``bias``: bf16 bias in the store."""
    return _block(nb, bias=bias)


def ts_gemm_cat_asm(cat: TsCat) -> HybridAsm:
    """The two-segment block of ``cat`` (A6W6, exact shape, gated-residual epilogue)."""
    return _block(cat.nb0 + cat.nb1, cat=cat)


def _block(nb: int, *, bias: bool = False, cat: Optional[TsCat] = None) -> HybridAsm:
    kp = nb // 2
    if not (nb % 2 == 0 and kp % 2 == 0 and nb >= 2 * NSTAGE):
        raise ValueError(
            f"the tilescale generator takes K a multiple of 512, at least 768: got {nb} K128 steps"
        )
    generic = cat is None
    unit_gate = False  # two-segment: each store unit loads its own gate row (set below)
    if cat is not None:
        if not cat_gate_rows_ok(cat.batch):
            raise ValueError(
                f"the two-segment epilogue reads a power-of-two gate table of at most {CAT_MAX_GATE_ROWS} rows, "
                f"got {cat.batch} gate rows"
            )
        unit_gate = cat.batch > CAT_PRELOAD_GATE_ROWS  # each store unit loads its own gate row
        # Exact shape: segment 0's strides as immediates. Segment 1 (K1 = 128 * nb1): its A codes in ONE buffer (C0,
        # then C1 at + M * K1 / 2), its B C0 / C1 planes and both scale slabs through their own SRDs. Every plane keeps
        # the 1 KiB K128 stride, so moving to segment 1 changes only the tile bases, B's right-half offsets, the scale
        # tile stride and the per-lane DMA voffsets (16-row C0 / 32-row C1 group pitch 8 * K: a wave-uniform term
        # (st * 4 + wave) * 8 * (K1 - K0)).
        if (
            bias
            or cat.nb0 + cat.nb1 != nb
            or cat.nb0 % 2
            or cat.nb1 % 2
            or cat.nb0 < NSTAGE + 2
            or cat.nb1 < NSTAGE
        ):
            raise ValueError(f"inconsistent two-segment block: {cat} for {nb} K128 steps (bias={bias})")
        if not cat_shape_ok(cat.m, cat.n, cat.nb0 * 128, cat.nb1 * 128, cat.batch):
            raise ValueError(f"no two-segment block for {cat}")
        k2_0, k2_1, ldc_b = cat.nb0 * 64, cat.nb0 * 32, cat.n * 2
        ts0, ts1 = 256 * k2_0, 256 * k2_1  # tile (256-row) stride of the C0 / C1 operand
        br0, br1 = 128 * k2_0, 128 * k2_1  # B's right half (rows 128..255) within a tile
        sct = cat.nb0 * 1024  # packed-scale region stride per tile row
        k1 = cat.nb1 * 128
        ts0_1, ts1_1, br0_1, br1_1 = 256 * k1 // 2, 256 * k1 // 4, 128 * k1 // 2, 128 * k1 // 4
        sct_1 = cat.nb1 * 1024
        a1off_1 = cat.m * k1 // 2  # segment 1's A C1 plane within its buffer
        dk8 = 8 * (k1 - cat.nb0 * 128)  # voffset delta per (st * 4 + wave), wraps mod 2^32 when K1 < K0

    # ---- operands: "$n" in the text is operand n ----
    n = [0]

    def take(k):
        r = list(range(n[0], n[0] + k))
        n[0] += k
        return r

    # outputs: scratch SGPRs, then the two tile slots (tied to their inputs)
    oA0, oA1, oBL0, oBR0, oBL1, oBR1 = take(6)  # running DMA soffsets
    oscA, oscB = take(2)  # running scale soffsets
    (osC,) = take(1)  # C tile base
    onA0, onA1, onB0, onB1 = take(4)  # tile bases
    ot0, ot1, ot2 = take(3)  # temps
    (okc,) = take(1)  # K-loop counter
    if cat is not None:
        # epilogue soffsets: bn * 512, bn * 512 + 16 gate rows (per-unit gate rows: the unit's row)
        oEB, oEG1 = take(2)
    n_sout = n[0]
    # Two-segment: A's DMA voffsets are rewritten for segment 1 (seg1_dma_switch), so they are in / out operands,
    # each output tied to its input.
    o_vo = take(NS_A0 + NS_A1) if cat is not None else []
    o_slot = take(2)
    n_out = n[0]
    # inputs
    i_rd = dict(zip(("a0", "a1", "b0", "b1"), take(4)))
    i_mb = dict(zip(("a0", "a1", "b0", "b1"), take(4)))
    i_voa0, i_voa1, i_vob0, i_vob1 = take(NS_A0), take(NS_A1), take(NS_B0), take(NS_B1)
    i_rs = dict(zip(("a0", "a1", "b0", "b1"), take(4)))
    i_srA, i_srB = take(2)
    (i_scv,) = take(1)
    i_wA, i_wB = take(2)
    (i_srC,) = take(1)
    i_vc = take(NTA)
    take(2)  # the tile slots: inputs read through o_slot
    take(4)  # L2-prefetch voffsets (unused)
    if bias:
        i_bsrd, i_bvo = take(2)  # bias SRD; this lane's column byte offset in a tile
    if generic:  # shape: C0 / C1 tile strides, B's right-half offsets, scale and C tile strides, K-loop trips
        gTS0, gTS1, gBR0, gBR1, gSCT, gLDC, gLK = take(7)
    if cat is not None:
        i_exs, i_egs, i_ebs, i_eps = take(4)  # x, gate (at its column), bias, h SRDs
        # gate voffset (the lane's gate row * ldg * 2 + col0 * 2), bias voffset (col0 * 2)
        i_egvo, i_ebvo = take(2)
        i_cA, i_cB0, i_cB1, i_cSA, i_cSB, i_cw, i_cg16 = take(
            7
        )  # segment-1 SRDs, wave id, 16 gate rows' bytes
    i_dX, i_dY = take(2)  # full-line stores: voffset deltas of the rows 0-7 / rows 8-15 store (see fl_merge)

    # ---- SALU helpers ----
    def unpack(slot):
        return unpack_slot(slot, ot0, ot1)

    def running_from(bA0, bA1, bB0, bB1, j):
        """Running DMA soffsets for K128 block j of the tile whose bases are given (generic: B's right half sits at
        a runtime offset, add it, then the block's immediate)."""
        if not generic:
            return [
                f"s_add_u32 ${oA0}, {bA0}, {j * _KST}",
                f"s_add_u32 ${oA1}, {bA1}, {j * _KST}",
                f"s_add_u32 ${oBL0}, {bB0}, {j * _KST}",
                f"s_add_u32 ${oBR0}, {bB0}, {br0 + j * _KST}",
                f"s_add_u32 ${oBL1}, {bB1}, {j * _KST}",
                f"s_add_u32 ${oBR1}, {bB1}, {br1 + j * _KST}",
            ]
        return [
            f"s_add_u32 ${oA0}, {bA0}, {j * _KST}",
            f"s_add_u32 ${oA1}, {bA1}, {j * _KST}",
            f"s_add_u32 ${oBL0}, {bB0}, {j * _KST}",
            f"s_add_u32 ${oBR0}, {bB0}, ${gBR0}",
            f"s_add_u32 ${oBR0}, ${oBR0}, {j * _KST}",
            f"s_add_u32 ${oBL1}, {bB1}, {j * _KST}",
            f"s_add_u32 ${oBR1}, {bB1}, ${gBR1}",
            f"s_add_u32 ${oBR1}, ${oBR1}, {j * _KST}",
        ]

    def bases_into(dst, slot):
        """dst = (A0, A1, B0, B1) tile byte bases of the packed tile in ``slot``."""
        t0, t1 = (f"${gTS0}", f"${gTS1}") if generic else (ts0, ts1)
        return unpack(slot) + [
            f"s_mul_i32 ${dst[0]}, ${ot0}, {t0}",
            f"s_mul_i32 ${dst[1]}, ${ot0}, {t1}",
            f"s_mul_i32 ${dst[2]}, ${ot1}, {t0}",
            f"s_mul_i32 ${dst[3]}, ${ot1}, {t1}",
        ]

    def advance():
        return [f"s_add_u32 ${r}, ${r}, {_KST}" for r in (oA0, oA1, oBL0, oBR0, oBL1, oBR1)]

    _sct = f"${gSCT}" if generic else sct

    def tile_entry():
        """Running DMA soffsets at block 3, scale soffsets at pair 1, C base."""
        L = bases_into((onA0, onA1, onB0, onB1), f"{o_slot[0]}")
        L += running_from(f"${onA0}", f"${onA1}", f"${onB0}", f"${onB1}", NSTAGE)
        L += [
            f"s_mul_i32 ${oscA}, ${ot0}, {_sct}",
            f"s_add_u32 ${oscA}, ${oscA}, ${i_wA}",
            f"s_add_u32 ${oscA}, ${oscA}, {SC_PAIR}",
            f"s_mul_i32 ${oscB}, ${ot1}, {_sct}",
            f"s_add_u32 ${oscB}, ${oscB}, ${i_wB}",
            f"s_add_u32 ${oscB}, ${oscB}, {SC_PAIR}",
            f"s_mul_i32 ${osC}, ${ot0}, {f'${gLDC}' if generic else 256 * ldc_b}",
            f"s_mul_i32 ${ot2}, ${ot1}, 512",
            f"s_add_u32 ${osC}, ${osC}, ${ot2}",
        ]
        if cat is not None:
            L += [f"s_mov_b32 ${oEB}, ${ot2}", f"s_add_u32 ${oEG1}, ${ot2}, ${i_cg16}"]
        return L

    def seg1_dma_switch():
        """Start of step NB0 - 3 (its DMA fetches segment 1's block 0): segment-1 running soffsets and voffsets."""
        L = unpack(f"{o_slot[0]}") + [
            f"s_mul_i32 ${onA0}, ${ot0}, {ts0_1}",
            f"s_mul_i32 ${onA1}, ${ot0}, {ts1_1}",
            f"s_mul_i32 ${onB0}, ${ot1}, {ts0_1}",
            f"s_mul_i32 ${onB1}, ${ot1}, {ts1_1}",
            f"s_mov_b32 ${oA0}, ${onA0}",
            f"s_add_u32 ${oA1}, ${onA1}, {a1off_1}",
            f"s_mov_b32 ${oBL0}, ${onB0}",
            f"s_add_u32 ${oBR0}, ${onB0}, {br0_1}",
            f"s_mov_b32 ${oBL1}, ${onB1}",
            f"s_add_u32 ${oBR1}, ${onB1}, {br1_1}",
            f"s_mul_i32 ${ot2}, ${i_cw}, {dk8}",
        ]
        # B's DMA uses A's voffsets in this variant (equal by formula), so only A's move.
        for st in range(4):
            if st:
                L.append(f"s_add_u32 ${ot2}, ${ot2}, {4 * dk8 if dk8 >= 0 else hex(4 * dk8 & 0xFFFFFFFF)}")
            L += [f"v_add_u32 ${lst[st]}, ${ot2}, ${lst[st]}" for lst in (i_voa0, i_voa1) if st < len(lst)]
        return L

    def seg1_sc_switch():
        """Before the scale load of segment 1's pair 0: its slab's tile + wave soffsets (wave_m / wave_n regions)."""
        return unpack(f"{o_slot[0]}") + [
            f"s_lshr_b32 ${ot2}, ${i_cw}, 1",
            f"s_mul_i32 ${ot2}, ${ot2}, {cat.nb1 * 512}",
            f"s_mul_i32 ${oscA}, ${ot0}, {sct_1}",
            f"s_add_u32 ${oscA}, ${oscA}, ${ot2}",
            f"s_and_b32 ${ot2}, ${i_cw}, 1",
            f"s_mul_i32 ${ot2}, ${ot2}, {cat.nb1 * 512}",
            f"s_mul_i32 ${oscB}, ${ot1}, {sct_1}",
            f"s_add_u32 ${oscB}, ${oscB}, ${ot2}",
        ]

    cnt = Counters()

    dma_so = (oA0, oA1, oBL0, oBR0, oBL1, oBR1)

    def dma_ops(stage, tag):
        """The LDS-DMA instructions filling ``stage`` with the K128 block of ``tag``, as (M0 write, load, tag)."""
        rs = i_rs
        if cat is not None and tag[2] >= cat.nb0:  # a segment-1 block
            rs = dict(a0=i_cA, a1=i_cA, b0=i_cB0, b1=i_cB1)
        vo = (i_voa0, i_voa1) + ((i_voa0, i_voa1) if cat is not None else (i_vob0, i_vob1))
        return [(m0, ld, tag) for m0, ld in dma_pairs(stage, i_mb, vo, rs, dma_so)]

    def sc_load(L, setidx, sA, sB, tag):
        a = VSC + 8 * setidx
        srA, srB = (i_cSA, i_cSB) if cat is not None and tag[2] >= cat.nb0 // 2 else (i_srA, i_srB)
        cnt.issue(L, f"buffer_load_dwordx4 v[{a}:{a + 3}], ${i_scv}, ${srA}, {sA} offen", tag)
        cnt.issue(L, f"buffer_load_dwordx4 v[{a + 4}:{a + 7}], ${i_scv}, ${srB}, {sB} offen", tag)

    def reads(frag, stage):
        """LDS reads of one fragment from ``stage``."""
        cnt.nlg += 2
        cnt.rd[frag] = cnt.nlg - 1
        return read_lines(frag, stage, i_rd)

    cells = phase_cells()
    frags_all = [("a", ii) for ii in range(NTA)] + [("b", sl, ji) for sl in range(2) for ji in range(NTB)]
    last, bar_mi, dslot = step_plan(cells, _BAR_MFMA)  # fragment -> its last MFMA; barrier MFMA; DMA slots
    unit_q = unit_order(cells)  # store-unit accumulators (odd ji), in retirement order
    bank = [0]  # store temp bank, alternating per unit

    # ---- two-segment epilogue: h = bf16(acc) + bias stored; out = x + gate * h ----
    def e_slot(u):
        k = (u % _E_UNITS) * 2
        return _E_SLOTS[k], _E_SLOTS[k + 1]

    def e_load_x(L, u):
        q = unit_q[u]
        sl, rem = divmod(q, NQ)
        ii, ji = divmod(rem, NTB)
        xr, _ = e_slot(u)
        off = sl * 256 + (ji // 2) * 64
        cnt.issue(
            L,
            f"buffer_load_dwordx4 v[{xr}:{xr + 3}], ${i_vc[ii]}, ${i_exs}, ${osC} offen offset:{off}",
            (0, "x", u),
        )
        if unit_gate:  # this unit's gate row: (16 ii) % G rows past the lane's row of fragment 0 (i_egvo)
            g16 = (ii * 16) % cat.batch // 16
            so = oEB
            if g16:
                L += [f"s_mul_i32 ${oEG1}, ${i_cg16}, {g16}", f"s_add_u32 ${oEG1}, ${oEG1}, ${oEB}"]
                so = oEG1
            g_ = _EG + 4 * (u % _E_UNITS)
            cnt.issue(
                L,
                f"buffer_load_dwordx4 v[{g_}:{g_ + 3}], ${i_egvo}, ${i_egs}, ${so} offen offset:{off}",
                (0, "g", u),
            )

    def e_pre(E):
        """Tile entry: this lane's 32 bias columns and its 2 gate rows x 32 columns."""
        for sl in range(2):
            for jh in range(2):
                k = sl * 2 + jh
                off = sl * 256 + jh * 64
                b_ = _EB + 4 * k
                cnt.issue(
                    E,
                    f"buffer_load_dwordx4 v[{b_}:{b_ + 3}], ${i_ebvo}, ${i_ebs}, ${oEB} offen offset:{off}",
                    (0, "gb"),
                )
                for p_ in range(0 if unit_gate else 2):
                    g_ = _EG + (p_ * 4 + k) * 4
                    so = oEB if p_ == 0 else oEG1
                    cnt.issue(
                        E,
                        f"buffer_load_dwordx4 v[{g_}:{g_ + 3}], ${i_egvo}, ${i_egs}, ${so} offen offset:{off}",
                        (0, "gb"),
                    )

    # Full-line stores: the two units of one (half, A fragment) -- ji 1 and ji 3 -- hold columns 0-31 and 32-63 of the
    # same 16 rows, 64 B per row each. Stored as they are, every 128-B line is written in two halves by two
    # non-temporal stores, so the L2 writes partial lines to memory. fl_merge exchanges lanes
    # 8-15 of the first with lanes 0-7 of the second within each 16-lane row (DPP row_ror:8, bank masks), so that one
    # store writes rows 0-7 and the other rows 8-15, 8 rows x 128 B each: whole lines.
    fl_prev = []  # the ji 1 unit waiting for its ji 3 partner: (P, hr)

    def fl_merge(L, Pa, Pb, tmp):
        L += [f"v_mov_b32 v{tmp + e}, v{Pa + e}" for e in range(4)]
        L += [f"v_mov_b32_dpp v{Pa + e}, v{Pb + e} row_ror:8 row_mask:0xf bank_mask:0xc" for e in range(4)]
        L += [f"v_mov_b32_dpp v{Pb + e}, v{tmp + e} row_ror:8 row_mask:0xf bank_mask:0x3" for e in range(4)]

    def fl_addr(L, ii, va, vb):
        L += [f"v_add_u32 v{va}, ${i_vc[ii]}, ${i_dX}", f"v_add_u32 v{vb}, ${i_vc[ii]}, ${i_dY}"]

    def fl_store(L, P_, v_, srd, sl, tag):
        cnt.issue(
            L,
            f"buffer_store_dwordx4 v[{P_}:{P_ + 3}], v{v_}, ${srd}, ${osC} offen offset:{sl * 256}{ST_MOD}",
            tag,
        )

    def store_unit(L, qq):
        """Retire store unit ``qq``: plain store, or (two-segment) the gated residual on the packed bf16 unit; the
        stores of a ji 1 unit wait for its ji 3 partner (full lines)."""
        sl_, P, T_ = store_unit_lines(qq, bank[0], bias)
        L += sl_
        sl, rem = divmod(qq, NQ)
        ii, ji = divmod(rem, NTB)
        bank[0] ^= 1
        if cat is None:
            if ji == 1:
                fl_prev.append(P)
                return
            Pa = fl_prev.pop()
            fl_merge(L, Pa, P, T_)
            fl_addr(L, ii, T_ + 4, T_ + 5)
            fl_store(L, Pa, T_ + 4, i_srC, sl, (0, "st", qq - 2))
            fl_store(L, P, T_ + 5, i_srC, sl, (0, "st", qq))
            return
        u = unit_q.index(qq)
        jh = ji // 2
        xr, hr = e_slot(u)
        if unit_gate:
            L.append(f"s_waitcnt vmcnt({cnt.vm_wait({(0, 'x', u), (0, 'g', u), (0, 'gb')})})")
            g_ = _EG + 4 * (u % _E_UNITS)
        else:
            L.append(f"s_waitcnt vmcnt({cnt.vm_wait({(0, 'x', u), (0, 'gb')})})")
            g_ = _EG + ((ii % 2) * 4 + sl * 2 + jh) * 4
        b_ = _EB + (sl * 2 + jh) * 4
        for j in range(4):
            h0 = T_ + 2 * j
            L += [  # h32 = float(bf16(acc)) + float(bias); h = bf16(h32)
                f"v_lshlrev_b32 v{h0}, 16, v{P + j}",
                f"v_and_b32 v{h0 + 1}, {_MSK}, v{P + j}",
                f"v_lshlrev_b32 v{_ET}, 16, v{b_ + j}",
                f"v_and_b32 v{_ET + 1}, {_MSK}, v{b_ + j}",
                f"v_pk_add_f32 v[{h0}:{h0 + 1}], v[{h0}:{h0 + 1}], v[{_ET}:{_ET + 1}]",
                f"v_cvt_pk_bf16_f32 v{hr + j}, v{h0}, v{h0 + 1}",
            ]
            L += [  # out = bf16(fma(gate, h32, x))
                f"v_lshlrev_b32 v{_ET}, 16, v{g_ + j}",
                f"v_and_b32 v{_ET + 1}, {_MSK}, v{g_ + j}",
                f"v_lshlrev_b32 v{_ET + 2}, 16, v{xr + j}",
                f"v_and_b32 v{_ET + 3}, {_MSK}, v{xr + j}",
                f"v_pk_fma_f32 v[{h0}:{h0 + 1}], v[{_ET}:{_ET + 1}], v[{h0}:{h0 + 1}], v[{_ET + 2}:{_ET + 3}]",
                f"v_cvt_pk_bf16_f32 v{P + j}, v{h0}, v{h0 + 1}",
            ]
        if ji == 1:
            fl_prev.append((P, hr))
        else:
            Pa, ha = fl_prev.pop()
            fl_merge(L, Pa, P, T_)
            fl_merge(L, ha, hr, T_ + 4)
            fl_addr(L, ii, _ET, _ET + 1)
            fl_store(L, Pa, _ET, i_srC, sl, (0, "st", qq - 2))
            fl_store(L, P, _ET + 1, i_srC, sl, (0, "st", qq))
            fl_store(L, ha, _ET, i_eps, sl, (0, "st", "h", qq - 2))
            fl_store(L, hr, _ET + 1, i_eps, sl, (0, "st", "h", qq))
        if u + _E_UNITS < len(unit_q):
            e_load_x(L, u + _E_UNITS)

    # ---- prologue: tile bases, scale pair 0 and blocks 0..2 in flight ----
    PRO = ["s_waitcnt vmcnt(0) lgkmcnt(0)"]
    PRO += bases_into((onA0, onA1, onB0, onB1), f"{o_slot[0]}")
    PRO += [
        f"s_mul_i32 ${ot2}, ${ot0}, {_sct}",
        f"s_add_u32 ${ot2}, ${ot2}, ${i_wA}",
        f"s_mul_i32 ${ot1}, ${ot1}, {_sct}",
        f"s_add_u32 ${ot1}, ${ot1}, ${i_wB}",
    ]
    sc_load(PRO, 0, f"${ot2}", f"${ot1}", (0, "sc", 0))
    for j in range(NSTAGE):
        PRO += running_from(f"${onA0}", f"${onA1}", f"${onB0}", f"${onB1}", j)
        for m0, line, tag in dma_ops(j, (0, "g2s", j)):
            PRO.append(m0)
            cnt.issue(PRO, line, tag)

    # ---- tile entry: block 0's fragments ----
    E = tile_entry()
    if cat is not None:
        e_pre(E)
    if bias:  # this tile's 32 bias columns per lane, packed bf16 (s[ot2] = bn * 512 from tile_entry)
        for sl in range(2):
            for jj in range(NTB):
                p_ = VBP + (sl * NTB + jj) * 2
                cnt.issue(E, f"buffer_load_dwordx2 v[{p_}:{p_ + 1}], ${i_bvo}, ${i_bsrd}, ${ot2} offen "
                             f"offset:{sl * 256 + jj * 32}", (0, "bias"))  # fmt: skip
    E.append(f"s_waitcnt vmcnt({cnt.vm_wait({(0, 'g2s', 0), (0, 'sc', 0)})})")
    E.append("s_barrier")
    cnt.lg_done = cnt.nlg - 1
    for f in frags_all:
        E += reads(f, 0)

    # ---- K128 steps ----
    # Non-MFMA work is issued through a FIFO of pending ops and spread over the gaps between MFMAs: each gap takes
    # ops in order while their issue cost fits _GAP_BUDGET (an op that does not fit still goes first into an empty
    # gap). An op is released where the plain schedule would issue it (a fragment's refill after its last MFMA, a DMA
    # at its slot, the K-pointer advance at the end of the step, the next pair's scale load at the start of a step),
    # so work bunched at the end of a step spills into the free gaps at the start of the next. A refill is released
    # _REFILL_DELAY MFMAs late and ready ops may pass it. Hard limits: every pending refill and the scale load the
    # next barrier's wait needs are issued before that wait (a refill reads the stage the DMA after the barrier
    # overwrites), a fragment's refill before the MFMA that reads it, and a DMA's s_add m0 before its own load with no
    # other M0 write between (ops are issued in FIFO order, except that unreleased refills are skipped). The counter
    # model is updated as each op is issued, so every wait is computed from the actual issue order.
    # pend entries: [cost, emit(L), fragments refilled, first MFMA (running count) it may follow, key]
    pend: List[list] = []
    n_mfma = [0]

    def push(cost, fn, frags=(), delay=0, key=None):
        pend.append([cost, fn, frozenset(frags), n_mfma[0] + delay, key])

    def pop_emit(L, k=0):
        pend.pop(k)[1](L)

    def flush_frags(L, frags):
        while any(e[2] & frags for e in pend):
            pop_emit(L)

    def fill_gap(L):
        budget, k = _GAP_BUDGET, 0
        while k < len(pend) and budget > 0:
            cost, _, _, ready, _ = pend[k]
            if ready > n_mfma[0]:
                k += 1
                continue
            if cost > budget and budget < _GAP_BUDGET:
                break
            budget -= cost
            pop_emit(L, k)

    def push_refill(f, stage):
        """A fragment's refill as one op per LDS read (C0 b128, then C1 b64)."""
        prev = cnt.rd[f]
        lines = reads(f, stage)
        cnt.nlg -= len(lines)  # re-counted as each line is issued
        cnt.rd[f] = prev
        for k, line in enumerate(lines):
            lastline = k == len(lines) - 1

            def fn(L, line=line, lastline=lastline, f=f):
                L.append(line)
                cnt.nlg += 1
                if lastline:
                    cnt.rd[f] = cnt.nlg - 1

            push(_COST_LDS128 if "b128" in line else _COST_LDS64, fn, (f,), _REFILL_DELAY)

    def push_lines(lines, cost_each):
        for line in lines:
            push(cost_each, lambda L, line=line: L.append(line))

    steps = []
    for b in range(nb):
        L = []
        p, s = divmod(b, 2)
        tset = p % 2
        if cat is not None and b == cat.nb0 - NSTAGE:
            sw = seg1_dma_switch()
            push(_COST_SALU * len(sw), lambda L, sw=sw: L.extend(sw))
        if s == 0 and p + 1 < kp:  # the next pair's scales into the other set
            if cat is not None and p + 1 == cat.nb0 // 2:
                sw = seg1_sc_switch()
                push(_COST_SALU * len(sw), lambda L, sw=sw: L.extend(sw))
            push(
                2 * _COST_VMEM,
                lambda L, p=p: sc_load(L, (p + 1) % 2, f"${oscA}", f"${oscB}", (0, "sc", p + 1)),
                key=("sc", p + 1),
            )
            push_lines(
                [f"s_add_u32 ${oscA}, ${oscA}, {SC_PAIR}", f"s_add_u32 ${oscB}, ${oscB}, {SC_PAIR}"],
                _COST_SALU,
            )
        refill = b + 1 < nb
        cur_dma = b + NSTAGE < nb
        ops = dma_ops(b % NSTAGE, (0, "g2s", b + NSTAGE)) if cur_dma else []
        stq = []  # (ready MFMA, accumulator) store queue of the last step
        if cat is not None and b == nb - _E_PRE:
            for u in range(_E_UNITS):
                e_load_x(L, u)
        for mi, (ii, sl, ji) in enumerate(cells):
            fA, fB = ("a", ii), ("b", sl, ji)
            flush_frags(L, {fA, fB})
            cnt.lds_wait(fA, fB, L)
            q = sl * NQ + ii * NTB + ji
            L.append(mfma_line(ii, sl, ji, b == 0, tset, s, VSC + 8 * tset + (ii // 4) * 2 + s))
            n_mfma[0] += 1
            if mi == bar_mi:
                # before the barrier: every refill (it reads the stage the DMA after the barrier overwrites) and the
                # scale load the wait needs; the rest (K-pointer advance, the next pair's scales) may follow it
                need_sc = ("sc", (b + 1) // 2)
                while any(e[2] or e[4] == need_sc for e in pend):
                    pop_emit(L)
                if refill:
                    w = cnt.vm_wait({(0, "g2s", b + 1), (0, "sc", (b + 1) // 2)})
                    L.append(f"s_waitcnt vmcnt({w}) lgkmcnt(0)")
                else:
                    L.append("s_waitcnt lgkmcnt(0)")
                cnt.lg_done = cnt.nlg - 1
                L.append("s_barrier")
            if refill:
                for f in (fA, fB):
                    if last[f] == mi:
                        push_refill(f, (b + 1) % NSTAGE)
            if mi in dslot and ops:
                m0, ld, tag = ops[dslot[mi]]
                push(_COST_SALU, lambda L, m0=m0: L.append(m0))
                push(_COST_VMEM, lambda L, ld=ld, tag=tag: cnt.issue(L, ld, tag))
            if b == nb - 1 and bias and mi == 0:  # bias -> fp32 before the first store unit retires
                L.append(f"s_waitcnt vmcnt({cnt.vm_wait({(0, 'bias')})})")
                for k in range(2 * NTB):
                    p_, f_ = VBP + 2 * k, VBF + 4 * k
                    L += [
                        f"v_lshlrev_b32 v{f_}, 16, v{p_}",
                        f"v_and_b32 v{f_ + 1}, 0xffff0000, v{p_}",
                        f"v_lshlrev_b32 v{f_ + 2}, 16, v{p_ + 1}",
                        f"v_and_b32 v{f_ + 3}, 0xffff0000, v{p_ + 1}",
                    ]
            if b == nb - 1:
                if ji % 2:
                    stq.append((mi + STORE_AGE, q))
                while stq and stq[0][0] <= mi:
                    store_unit(L, stq.pop(0)[1])
            fill_gap(L)
        if cur_dma:
            push_lines(advance(), _COST_SALU)
        if b == nb - 1:
            assert not pend
            for _, qq in stq:
                store_unit(L, qq)
        steps.append(L)

    # ---- hardware K loop: the longest run of 12-periodic steps ----
    txt = ["\n".join(p) for p in steps]
    # (emitted steps, first looped step, trips); a short two-segment GEMM may have no loop at all
    emitted, r, trips = find_kloop(txt, nb, nb if cat is not None else KLOOP_PERIOD)
    if trips < 2:  # a short two-segment GEMM: no step repeats twice, every step is emitted once
        if cat is None:
            raise ValueError(f"no steady-state K loop at {nb} K128 steps")
        cons = _constraints(n_sout, o_vo, o_slot, bias, cat)
        text = "\n".join(finish(PRO + E + sum(steps, []) + [cnt.exit_wait()], cons))
        return HybridAsm(text, cons, _result_type(n_out), 0, 0, nb, nb)
    # Computed entry: the steps after the last whole trip that still repeat the loop body (its first ``x`` steps)
    # run as one more, partial, trip instead of an unrolled copy. The body is laid out rotated -- steps x..11, then
    # steps 0..x-1 with the back edge -- and entered at step 0 with one branch, so the loop leaves after step x-1
    # and only the steps that differ from the body follow it. Every instruction runs in the same order as with the
    # unrolled tail; the branch, the entry jump and the counter ops only sit at other step boundaries.
    t0 = r + KLOOP_PERIOD * trips
    x = 0  # the two-segment kernel (fixed trip count) keeps its unrolled tail
    while generic and t0 + x < nb and x < KLOOP_PERIOD - 1 and txt[t0 + x] == txt[r + x]:
        x += 1
    body = sum(steps[:r], [])
    if x:
        # the kernel's trip operand counts whole trips (K/128 - steps_emitted) / 12 + 1; the partial one is extra
        body += [f"s_add_u32 ${okc}, ${gLK}, 1", "s_branch 3f", "2:"] + sum(
            steps[r + x : r + KLOOP_PERIOD], []
        )
        body += ["3:"] + sum(steps[r : r + x], [])
    else:
        body += [f"s_mov_b32 ${okc}, {f'${gLK}' if generic else trips}", "2:"] + sum(
            steps[r : r + KLOOP_PERIOD], []
        )
    body += [f"s_sub_u32 ${okc}, ${okc}, 1", f"s_cmp_lg_u32 ${okc}, 0", "s_cbranch_scc1 2b"]
    body += sum(steps[t0 + x :], [])
    cons = _constraints(n_sout, o_vo, o_slot, bias, cat)
    text = "\n".join(finish(PRO + E + body + [cnt.exit_wait()], cons))
    return HybridAsm(text, cons, _result_type(n_out), r, trips, emitted, emitted - x)


def _constraints(n_sout: int, o_vo: List[int], o_slot: List[int], bias: bool, cat: Optional[TsCat]) -> str:
    """The block's LLVM constraint string, in operand order (see the module docstring)."""
    generic = cat is None
    cons = (
        ["=&s"] * n_sout
        + ["=v"] * len(o_vo)
        + ["=s"] * 2
        + ["v"] * 4
        + ["s"] * 4
        + ([str(o) for o in o_vo] if cat is not None else ["v"] * (NS_A0 + NS_A1))
        + ["v"] * (NS_B0 + NS_B1)
        + ["s"] * 4
        + ["s", "s", "v", "s", "s", "s"]
        + ["v"] * NTA
        + [str(o) for o in o_slot]
        + ["v"] * 4
        + (["s", "v"] if bias else [])
        + (["s"] * 7 if generic else [])
        + ((["s"] * 4 + ["v", "v"] + ["s"] * 7) if cat is not None else [])
        + ["v", "v"]
        + clobbers(range(_ET, 256) if cat is not None else ())
    )
    return ",".join(cons)


def _result_type(n_out: int) -> str:
    return "!llvm.struct<(" + ", ".join(["i32"] * n_out) + ")>"


def generic_ref_nb(kcls: int) -> int:
    """A K128 count of K-loop class ``kcls`` (K/128 mod 12) whose block text every K of the class shares. Only the
    classes 0, 4 and 8 exist (K a multiple of 512: K/128 is a multiple of 4; the class-2 / 6 / 10 counts are never
    two-trip counts, the search would not end)."""
    if kcls not in (0, 4, 8):
        raise ValueError(f"K-loop class must be 0, 4 or 8 (K a multiple of 512), got {kcls}")
    nb = 36 + kcls
    while (nb // 2) % 2:
        nb += KLOOP_PERIOD
    return nb


def generic_kmin(kcls: int, *, bias: bool = False) -> int:
    """The smallest K a generic kernel of class ``kcls`` serves: its emitted (unlooped) K128 steps x 128."""
    return ts_gemm_asm(generic_ref_nb(kcls), bias=bias).steps_emitted * 128
