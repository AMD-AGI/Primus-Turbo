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
them (MFMA result -> VALU / memory read, permlane operand, DPP source, SALU write of M0 -> LDS-DMA); in this block
that is one wait state before each ``v_permlane16_swap`` and one before each of the 36 prologue DMAs (the loop's DMAs
issue an MFMA slot behind their M0 write, as the gap scheduler pushes them as two ops).

Every ``s_waitcnt`` is derived from an issue-order model of the vmcnt / lgkmcnt counters (``_Counters``), not from
timing. The block is one ``llvm.inline_asm`` -- never one per instruction: LLVM does not see the hazards between
inline-asm MFMAs, so the block carries its own waits. It declares the registers it writes (the VGPR / AGPR ranges, SCC)
and memory as clobbered and drains its own LDS traffic before it ends. It also writes M0 (the LDS-DMA base), which
LLVM reserves and will not take as a clobber; that is safe because nothing of FlyDSL's code runs after the block.

Shape-generic
-------------
One block serves every (M, N) and every K of a K-loop class (K/128 mod 12): the shape-dependent quantities (tile
strides, B's right-half offsets, the scale and C tile strides, the K-loop trip count) are SGPR operands the kernel
computes from the runtime shape. ``bias`` adds fp32(bias) before the one rounding.

Operand interface (in order; ``constraints`` lists them): scratch SGPR outputs, the two tile-slot outputs tied to
their inputs, then the inputs: LDS read bases (4 v), LDS DMA bases (4 s, M0 values), DMA voffsets (9 v), operand
SRDs (4 s), scale SRDs (2 s), scale voffset (v), per-wave scale offsets (2 s), C SRD (s), C row voffsets (8 v),
tile slots (2, ``bm | bn << 16``), four L2-prefetch voffsets (unused here: no L2 prefetch; kept so the operand
list and the compiled code stay those of the tuned kernels), then the bias SRD + voffset (bias only) and the 7 shape
SGPRs, then the two per-lane voffset deltas of the full-line stores (v).
"""

from typing import List

from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_common import (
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
from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_common import (
    store_unit as store_unit_lines,
)

__all__ = [
    "generic_kmin",
    "generic_ref_nb",
    "ts_gemm_asm",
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


def ts_gemm_asm(nb: int, *, bias: bool = False) -> HybridAsm:
    """The shape-generic block of ``nb``'s K-loop class (``nb`` K128 steps: the text is the same for every
    ``nb`` of the class that the generator sees two loop trips in). ``bias``: bf16 bias in the store."""
    kp = nb // 2
    if not (nb % 2 == 0 and kp % 2 == 0 and nb >= 2 * NSTAGE):
        raise ValueError(
            f"the tilescale generator takes K a multiple of 512, at least 768: got {nb} K128 steps"
        )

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
    # shape: C0 / C1 tile strides, B's right-half offsets, scale and C tile strides, K-loop trips
    gTS0, gTS1, gBR0, gBR1, gSCT, gLDC, gLK = take(7)
    i_dX, i_dY = take(2)  # full-line stores: voffset deltas of the rows 0-7 / rows 8-15 store (see fl_merge)

    # ---- SALU helpers ----
    def running_from(bA0, bA1, bB0, bB1, j):
        """Running DMA soffsets for K128 block j of the tile whose bases are given (B's right half sits at a runtime
        offset: add it, then the block's immediate)."""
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
        return unpack_slot(slot, ot0, ot1) + [
            f"s_mul_i32 ${dst[0]}, ${ot0}, ${gTS0}",
            f"s_mul_i32 ${dst[1]}, ${ot0}, ${gTS1}",
            f"s_mul_i32 ${dst[2]}, ${ot1}, ${gTS0}",
            f"s_mul_i32 ${dst[3]}, ${ot1}, ${gTS1}",
        ]

    def advance():
        return [f"s_add_u32 ${r}, ${r}, {_KST}" for r in (oA0, oA1, oBL0, oBR0, oBL1, oBR1)]

    def tile_entry():
        """Running DMA soffsets at block 3, scale soffsets at pair 1, C base."""
        L = bases_into((onA0, onA1, onB0, onB1), f"{o_slot[0]}")
        L += running_from(f"${onA0}", f"${onA1}", f"${onB0}", f"${onB1}", NSTAGE)
        L += [
            f"s_mul_i32 ${oscA}, ${ot0}, ${gSCT}",
            f"s_add_u32 ${oscA}, ${oscA}, ${i_wA}",
            f"s_add_u32 ${oscA}, ${oscA}, {SC_PAIR}",
            f"s_mul_i32 ${oscB}, ${ot1}, ${gSCT}",
            f"s_add_u32 ${oscB}, ${oscB}, ${i_wB}",
            f"s_add_u32 ${oscB}, ${oscB}, {SC_PAIR}",
            f"s_mul_i32 ${osC}, ${ot0}, ${gLDC}",
            f"s_mul_i32 ${ot2}, ${ot1}, 512",
            f"s_add_u32 ${osC}, ${osC}, ${ot2}",
        ]
        return L

    cnt = Counters()

    dma_so = (oA0, oA1, oBL0, oBR0, oBL1, oBR1)

    def dma_ops(stage, tag):
        """The LDS-DMA instructions filling ``stage`` with the K128 block of ``tag``, as (M0 write, load) pairs."""
        return [
            (m0, ld, tag) for m0, ld in dma_pairs(stage, i_mb, (i_voa0, i_voa1, i_vob0, i_vob1), i_rs, dma_so)
        ]

    def sc_load(L, setidx, sA, sB, tag):
        a = VSC + 8 * setidx
        cnt.issue(L, f"buffer_load_dwordx4 v[{a}:{a + 3}], ${i_scv}, ${i_srA}, {sA} offen", tag)
        cnt.issue(L, f"buffer_load_dwordx4 v[{a + 4}:{a + 7}], ${i_scv}, ${i_srB}, {sB} offen", tag)

    def reads(frag, stage):
        """LDS reads of one fragment from ``stage``."""
        cnt.nlg += 2
        cnt.rd[frag] = cnt.nlg - 1
        return read_lines(frag, stage, i_rd)

    cells = phase_cells()
    frags_all = [("a", ii) for ii in range(NTA)] + [("b", sl, ji) for sl in range(2) for ji in range(NTB)]
    last, bar_mi, dslot = step_plan(cells, _BAR_MFMA)  # fragment -> its last MFMA; barrier MFMA; DMA slots
    unit_order(cells)
    bank = [0]  # store temp bank, alternating per unit

    # Full-line stores: the two units of one (half, A fragment) -- ji 1 and ji 3 -- hold columns 0-31 and 32-63 of the
    # same 16 rows, 64 B per row each. Stored as they are, every 128-B line is written in two halves by two
    # non-temporal stores, and the L2 writes 42 % more bytes to memory than the output has. fl_merge exchanges lanes
    # 8-15 of the first with lanes 0-7 of the second within each 16-lane row (DPP row_ror:8, bank masks), so that one
    # store writes rows 0-7 and the other rows 8-15, 8 rows x 128 B each: whole lines.
    fl_prev = []  # the ji 1 unit waiting for its ji 3 partner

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
        """Retire store unit ``qq``; the stores of a ji 1 unit wait for its ji 3 partner (full lines)."""
        sl_, P, T_ = store_unit_lines(qq, bank[0], bias)
        L += sl_
        sl, rem = divmod(qq, NQ)
        ii, ji = divmod(rem, NTB)
        bank[0] ^= 1
        if ji == 1:
            fl_prev.append(P)
            return
        Pa = fl_prev.pop()
        fl_merge(L, Pa, P, T_)
        fl_addr(L, ii, T_ + 4, T_ + 5)
        fl_store(L, Pa, T_ + 4, i_srC, sl, (0, "st", qq - 2))
        fl_store(L, P, T_ + 5, i_srC, sl, (0, "st", qq))

    # ---- prologue: tile bases, scale pair 0 and blocks 0..2 in flight ----
    PRO = ["s_waitcnt vmcnt(0) lgkmcnt(0)"]
    PRO += bases_into((onA0, onA1, onB0, onB1), f"{o_slot[0]}")
    PRO += [
        f"s_mul_i32 ${ot2}, ${ot0}, ${gSCT}",
        f"s_add_u32 ${ot2}, ${ot2}, ${i_wA}",
        f"s_mul_i32 ${ot1}, ${ot1}, ${gSCT}",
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
        if s == 0 and p + 1 < kp:  # the next pair's scales into the other set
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
    emitted, r, trips = find_kloop(txt, nb, KLOOP_PERIOD)  # (emitted steps, first looped step, trips)
    if trips < 2:
        raise ValueError(f"no steady-state K loop at {nb} K128 steps")
    # Computed entry: the steps after the last whole trip that still repeat the loop body (its first ``x`` steps)
    # run as one more, partial, trip instead of an unrolled copy. The body is laid out rotated -- steps x..11, then
    # steps 0..x-1 with the back edge -- and entered at step 0 with one branch, so the loop leaves after step x-1
    # and only the steps that differ from the body follow it. Every instruction runs in the same order as with the
    # unrolled tail; the branch, the entry jump and the counter ops only sit at other step boundaries.
    t0 = r + KLOOP_PERIOD * trips
    x = 0
    while t0 + x < nb and x < KLOOP_PERIOD - 1 and txt[t0 + x] == txt[r + x]:
        x += 1
    body = sum(steps[:r], [])
    if x:
        # the kernel's trip operand counts whole trips (K/128 - steps_emitted) / 12 + 1; the partial one is extra
        body += [f"s_add_u32 ${okc}, ${gLK}, 1", "s_branch 3f", "2:"] + sum(
            steps[r + x : r + KLOOP_PERIOD], []
        )
        body += ["3:"] + sum(steps[r : r + x], [])
    else:
        body += [f"s_mov_b32 ${okc}, ${gLK}", "2:"] + sum(steps[r : r + KLOOP_PERIOD], [])
    body += [f"s_sub_u32 ${okc}, ${okc}, 1", f"s_cmp_lg_u32 ${okc}, 0", "s_cbranch_scc1 2b"]
    body += sum(steps[t0 + x :], [])
    text = PRO + E + body + [cnt.exit_wait()]

    cons = (
        ["=&s"] * (n_out - 2)
        + ["=s"] * 2
        + ["v"] * 4
        + ["s"] * 4
        + ["v"] * (NS_A0 + NS_A1 + NS_B0 + NS_B1)
        + ["s"] * 4
        + ["s", "s", "v", "s", "s", "s"]
        + ["v"] * NTA
        + [str(o) for o in o_slot]
        + ["v"] * 4
        + (["s", "v"] if bias else [])
        + ["s"] * 7
        + ["v", "v"]
        + clobbers()
    )
    result_type = "!llvm.struct<(" + ", ".join(["i32"] * n_out) + ")>"
    cons = ",".join(cons)
    text = "\n".join(finish(text, cons))
    return HybridAsm(text, cons, result_type, r, trips, emitted, emitted - x)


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
