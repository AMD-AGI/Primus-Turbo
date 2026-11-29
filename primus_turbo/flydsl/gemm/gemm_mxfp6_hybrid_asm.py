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

"""Tile body of the aiter-layout / kblk MXFP6 GEMM (``gemm_mxfp6_hybrid_kernel``), as the text of one inline-asm block.

Plain Python (no FlyDSL import), so the text, its operand interface and its K-loop structure can be generated and
checked on any host. The geometry, the MFMA order, the counter model, the LDS reads and DMA table, the first half of a
store unit and the wait-state padding are shared with the tilescale generator (``gemm_mxfp6_hybrid_common``); this file
is what is specific to the two operand layouts of this kernel and to its scheduler:

* ``layout="aiter"``: AITER's ``mxfp6_c0c1_256_padk2`` blobs, one 24 KiB [C0 16 KiB | C1 8 KiB] unit per (256-row
  tile, K128 step), ``NB + 2`` steps per tile row, scales one 1 KiB unit per (tile, step);
* ``layout="kblk"``: the planes as row tensors, K128 blocked, scales in the MXFP4 kernel's packed layout.

Scheduler: the step's LDS-DMA instructions sit at fixed MFMA slots after the barrier (``step_plan``, barrier after
MFMA 8), the refills right after each fragment's last MFMA, the scale load of the next pair at the start of every
second step; the C store is folded into the last K128 step as the accumulators retire. One tile per workgroup. The
steady-state steps (a 12-step period) run as a hardware loop.

The text carries no wait state placed by hand: its ``s_nop`` lines are the ones ``asm_block.fill_hazards`` computes
from LLVM's gfx950 hazard rules (``gemm_mxfp6_hybrid_common.finish``).
"""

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
    store_unit,
    unpack_slot,
)

__all__ = ["AITER_PADK", "AITER_SC_UNIT", "AITER_UNIT", "k_supported", "mxfp6_hybrid_asm"]

AITER_UNIT = 24576  # aiter layout: bytes per (256-row tile, K128 step) operand unit
AITER_SC_UNIT = 1024  # aiter layout: scale bytes per (tile, K128 step)
AITER_PADK = 2  # aiter layout: padding K128 steps per tile row
# The per-step barrier sits after this MFMA (or the first refill, if earlier). At MFMA 8 the step's DMA spreads over 3/4
# of its MFMAs instead of crowding the second half, where the refills already load the vector-memory queue. (The
# tilescale generator's gap scheduler measured its best at 12.)
BAR_MFMA = 8

_ASM_CACHE: dict = {}  # key -> HybridAsm


def k_supported(NB):
    """Whether the emitter handles ``NB`` K128 steps: a whole number of K256 scale pairs."""
    return NB % 2 == 0 and NB >= 2


def mxfp6_hybrid_asm(NB, K2_0, K2_1, ldc_b, bias=False, layout="aiter"):
    """The tile body (a ``HybridAsm``) for ``NB`` K128 steps (one tile per workgroup).
    ``K2_0`` / ``K2_1``: C0 / C1 bytes per row (kblk), ``ldc_b``: C row pitch in bytes. The text carries no
    hand-placed wait states: the ``s_nop`` lines in it are the ones ``asm_block.fill_hazards`` computes from its model of LLVM's
    gfx950 hazard rules."""
    key = ("hybrid", NB, K2_0, K2_1, ldc_b, bias, layout)
    if key in _ASM_CACHE:
        return _ASM_CACHE[key]
    if not k_supported(NB):
        raise ValueError(
            f"the aiter / kblk generator takes an even number of K128 steps, at least 2: got {NB}"
        )
    if layout not in ("kblk", "aiter"):
        raise ValueError(f"layout must be 'aiter' or 'kblk', got {layout!r}")
    nst = NSTAGE
    KP = NB // 2
    if layout == "kblk":
        kst0 = kst1 = 1024  # K128-block stride of a 16- (C0) / 32-row (C1) group
        TS0, TS1 = 256 * K2_0, 256 * K2_1  # tile (256-row) stride of the C0 / C1 operand
        BR0, BR1 = 128 * K2_0, 128 * K2_1  # B's right half (rows 128..255) within a tile
        C1OFF = 0
        SCT, SCP = NB * 1024, SC_PAIR  # packed-scale region stride per tile row / per K256 pair
    else:
        # mxfp6_c0c1_256_padk2: one blob per operand, a 24 KiB [C0 16 KiB | C1 8 KiB] unit per
        # (256-row tile, K128 step), NB + 2 steps per tile row; scales 1 KiB per unit.
        kst0 = kst1 = AITER_UNIT
        TS0 = TS1 = (NB + AITER_PADK) * AITER_UNIT
        BR0, BR1 = 8192, 4096
        C1OFF = 16384
        SCT, SCP = (NB + AITER_PADK) * AITER_SC_UNIT, 2 * AITER_SC_UNIT
    n = [0]

    def take(k):
        r = list(range(n[0], n[0] + k))
        n[0] += k
        return r

    # asm operands: SGPR outputs (scratch), then the inputs
    oA0, oA1, oBL0, oBR0, oBL1, oBR1 = take(6)  # running DMA soffsets
    oscA, oscB = take(2)  # scale soffsets
    (osC,) = take(1)  # C soffset of the tile
    onA0, onA1, onB0, onB1 = take(4)  # tile operand bases
    ot0, ot1, ot2 = take(3)  # temps
    (okc,) = take(1)  # K-loop counter
    o_slot = take(1)  # packed (bm | bn << 16) of the tile
    n_out = n[0]
    i_rd = dict(zip(("a0", "a1", "b0", "b1"), take(4)))  # LDS read bases
    i_mb = dict(zip(("a0", "a1", "b0", "b1"), take(4)))  # LDS-DMA M0 bases
    i_vo = (take(NS_A0), take(NS_A1), take(NS_B0), take(NS_B1))  # LDS-DMA voffsets
    i_rs = dict(zip(("a0", "a1", "b0", "b1"), take(4)))  # operand SRDs
    i_srA, i_srB = take(2)  # scale SRDs
    (i_scv,) = take(1)  # scale voffset
    i_wA, i_wB = take(2)  # per-wave scale soffsets
    (i_srC,) = take(1)  # C SRD
    i_vc = take(NTA)  # C voffsets per A fragment
    take(1)  # the tile slot: an input tied to o_slot
    if bias:
        # bf16 bias[N]: SRD over the whole vector, and this lane's column byte offset in a tile
        # ((wave_n * 64 + 4 * (lane // 16)) * 2; the tile's bn * 512 rides the soffset).
        i_bsrd, i_bvo = take(2)
    dma_so = (oA0, oA1, oBL0, oBR0, oBL1, oBR1)

    # ---- SALU helpers ----
    def running_from(bA0, bA1, bB0, bB1, j):
        """Running DMA soffsets for K128 block j of the tile whose bases are given."""
        return [
            f"s_add_u32 ${oA0}, {bA0}, {j * kst0}",
            f"s_add_u32 ${oA1}, {bA1}, {C1OFF + j * kst1}",
            f"s_add_u32 ${oBL0}, {bB0}, {j * kst0}",
            f"s_add_u32 ${oBR0}, {bB0}, {BR0 + j * kst0}",
            f"s_add_u32 ${oBL1}, {bB1}, {C1OFF + j * kst1}",
            f"s_add_u32 ${oBR1}, {bB1}, {C1OFF + BR1 + j * kst1}",
        ]

    def bases_into(dst, slot):
        """dst = (A0, A1, B0, B1) tile byte bases of the packed tile in ``slot``."""
        return unpack_slot(slot, ot0, ot1) + [
            f"s_mul_i32 ${dst[0]}, ${ot0}, {TS0}",
            f"s_mul_i32 ${dst[1]}, ${ot0}, {TS1}",
            f"s_mul_i32 ${dst[2]}, ${ot1}, {TS0}",
            f"s_mul_i32 ${dst[3]}, ${ot1}, {TS1}",
        ]

    def advance():
        return [
            f"s_add_u32 ${r}, ${r}, {kst0 if r in (oA0, oBL0, oBR0) else kst1}"
            for r in (oA0, oA1, oBL0, oBR0, oBL1, oBR1)
        ]

    def tile_entry():
        """The tile: running DMA soffsets at block 3, scale soffsets at pair 1, C base."""
        L = bases_into((onA0, onA1, onB0, onB1), f"{o_slot[0]}")
        L += running_from(f"${onA0}", f"${onA1}", f"${onB0}", f"${onB1}", nst)
        L += [
            f"s_mul_i32 ${oscA}, ${ot0}, {SCT}",
            f"s_add_u32 ${oscA}, ${oscA}, ${i_wA}",
            f"s_add_u32 ${oscA}, ${oscA}, {SCP}",
            f"s_mul_i32 ${oscB}, ${ot1}, {SCT}",
            f"s_add_u32 ${oscB}, ${oscB}, ${i_wB}",
            f"s_add_u32 ${oscB}, ${oscB}, {SCP}",
            f"s_mul_i32 ${osC}, ${ot0}, {256 * ldc_b}",
            f"s_mul_i32 ${ot2}, ${ot1}, 512",
            f"s_add_u32 ${osC}, ${osC}, ${ot2}",
        ]
        return L

    # ---- counter model: every vector-memory op is issued with a tag, every LDS read counted ----
    cnt = Counters()

    def sc_load(L, setidx, sA, sB, tag):
        a = VSC + 8 * setidx
        if layout == "aiter":
            # AITER's scale unit: lane l's 8 bytes at half * 512 + 8 l are the 8 m- (n-) fragments'
            # scales of one K128 step, the byte order this kernel's op_sel already uses. A: both
            # dwords (fragment groups 0-3, 4-7) per step -> set [g0s0 g1s0 g0s1 g1s1]; B: this
            # wave's dword (n-fragments wave_n*4..+3) of each half per step -> [BLs0 BLs1 BRs0 BRs1].
            cnt.issue(L, f"buffer_load_dwordx2 v[{a}:{a + 1}], ${i_scv}, ${i_srA}, {sA} offen", tag)
            cnt.issue(
                L, f"buffer_load_dwordx2 v[{a + 2}:{a + 3}], ${i_scv}, ${i_srA}, {sA} offen offset:1024", tag
            )
            for k_, o_ in enumerate((0, 1024, 512, 1536)):
                cnt.issue(
                    L, f"buffer_load_dword v{a + 4 + k_}, ${i_scv}, ${i_srB}, {sB} offen offset:{o_}", tag
                )
            return
        cnt.issue(L, f"buffer_load_dwordx4 v[{a}:{a + 3}], ${i_scv}, ${i_srA}, {sA} offen", tag)
        cnt.issue(L, f"buffer_load_dwordx4 v[{a + 4}:{a + 7}], ${i_scv}, ${i_srB}, {sB} offen", tag)

    def reads(frag, stage):
        cnt.nlg += 2
        cnt.rd[frag] = cnt.nlg - 1
        return read_lines(frag, stage, i_rd)

    def g2s_ops(stage, tag):
        """(M0 write, LDS-DMA load, tag) per DMA of ``stage``: the write is emitted ahead of the slot's MFMA and the
        load after it (see the step loop), one MFMA apart as LLVM's rule wants."""
        return [(m0, ld, tag) for m0, ld in dma_pairs(stage, i_mb, i_vo, i_rs, dma_so)]

    cells = phase_cells()
    frags_all = [("a", ii) for ii in range(NTA)] + [("b", sl, ji) for sl in range(2) for ji in range(NTB)]
    last, bar_mi, gslot = step_plan(cells, BAR_MFMA)

    def emit_store(L, qq, bank):
        L_, P, _ = store_unit(qq, bank[0], bias)
        bank[0] ^= 1
        L += L_
        sl, rem = divmod(qq, NQ)
        ii, ji = divmod(rem, NTB)
        cnt.issue(
            L,
            f"buffer_store_dwordx4 v[{P}:{P + 3}], ${i_vc[ii]}, ${i_srC}, ${osC} offen "
            f"offset:{sl * 256 + (ji // 2) * 64}{ST_MOD}",
            ("st", qq),
        )

    def gen_tile():
        """(entry lines, [lines per K128 step]) of the tile."""
        E = tile_entry()
        if bias:  # this tile's 32 bias columns per lane, packed bf16 (s[ot2] = bn * 512 from tile_entry)
            for sl in range(2):
                for jj in range(NTB):
                    p_ = VBP + (sl * NTB + jj) * 2
                    cnt.issue(
                        E,
                        f"buffer_load_dwordx2 v[{p_}:{p_ + 1}], ${i_bvo}, ${i_bsrd}, ${ot2} offen offset:{sl * 256 + jj * 32}",
                        (0, "bias"),
                    )
        E.append(f"s_waitcnt vmcnt({cnt.vm_wait({(0, 'g2s', 0), (0, 'sc', 0)})})")
        E.append("s_barrier")
        cnt.lg_done = cnt.nlg - 1
        for f in frags_all:
            E += reads(f, 0)
        P_ = []
        bank = [0]
        for b in range(NB):
            L = []
            p, s = divmod(b, 2)
            tset = p % 2
            if s == 0 and p + 1 < KP:
                sc_load(L, (p + 1) % 2, f"${oscA}", f"${oscB}", (0, "sc", p + 1))
                L += [f"s_add_u32 ${oscA}, ${oscA}, {SCP}", f"s_add_u32 ${oscB}, ${oscB}, {SCP}"]
            refill = b + 1 < NB
            cur_g2s = b + nst < NB
            ops = g2s_ops(b % nst, (0, "g2s", b + nst)) if cur_g2s else []
            stq = []  # (ready_mi, q) store queue for the last step
            for mi, (ii, sl, ji) in enumerate(cells):
                fA, fB = ("a", ii), ("b", sl, ji)
                if mi in gslot and ops:
                    L.append(ops[gslot[mi]][0])  # M0 for the DMA issued after this MFMA
                cnt.lds_wait(fA, fB, L)
                q = sl * NQ + ii * NTB + ji
                sat = VSC + 8 * tset + ((ii // 4) * 2 + s if layout == "kblk" else s * 2 + ii // 4)
                L.append(mfma_line(ii, sl, ji, b == 0, tset, s, sat))
                if mi == bar_mi:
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
                            L += reads(f, (b + 1) % nst)
                if mi in gslot and ops:
                    _, line, tag = ops[gslot[mi]]
                    cnt.issue(L, line, tag)
                if b == NB - 1 and bias and mi == 0:  # bias -> fp32 before the first store unit retires
                    L.append(f"s_waitcnt vmcnt({cnt.vm_wait({(0, 'bias')})})")
                    for k in range(2 * NTB):
                        p_, f_ = VBP + 2 * k, VBF + 4 * k
                        L += [
                            f"v_lshlrev_b32 v{f_}, 16, v{p_}",
                            f"v_and_b32 v{f_ + 1}, 0xffff0000, v{p_}",
                            f"v_lshlrev_b32 v{f_ + 2}, 16, v{p_ + 1}",
                            f"v_and_b32 v{f_ + 3}, 0xffff0000, v{p_ + 1}",
                        ]
                if b == NB - 1:
                    if ji % 2:
                        stq.append((mi + STORE_AGE, q))
                    while stq and stq[0][0] <= mi:
                        emit_store(L, stq.pop(0)[1], bank)
            if cur_g2s:
                L += advance()
            if b == NB - 1:
                for _, qq in stq:
                    emit_store(L, qq, bank)
            P_.append(L)
        return E, P_

    # ---- prologue (blocks 0..2 and scale pair 0) ----
    PRO = ["s_waitcnt vmcnt(0) lgkmcnt(0)"]
    PRO += bases_into((onA0, onA1, onB0, onB1), f"{o_slot[0]}")
    PRO += [
        f"s_mul_i32 ${ot2}, ${ot0}, {SCT}",
        f"s_add_u32 ${ot2}, ${ot2}, ${i_wA}",
        f"s_mul_i32 ${ot1}, ${ot1}, {SCT}",
        f"s_add_u32 ${ot1}, ${ot1}, ${i_wB}",
    ]
    sc_load(PRO, 0, f"${ot2}", f"${ot1}", (0, "sc", 0))
    for j in range(min(nst, NB)):
        PRO += running_from(f"${onA0}", f"${onA1}", f"${onB0}", f"${onB1}", j)
        for m0, line, tag in g2s_ops(j, (0, "g2s", j)):
            PRO.append(m0)
            cnt.issue(PRO, line, tag)
    E1, P1 = gen_tile()

    # ---- hardware K loop: the largest run of 12-periodic steps ----
    emitted, r, trips = find_kloop(["\n".join(p) for p in P1], NB, KLOOP_PERIOD)
    body = []
    if trips >= 2:
        body += sum(P1[:r], [])
        body += [f"s_mov_b32 ${okc}, {trips}", "2:"] + sum(P1[r : r + KLOOP_PERIOD], [])
        body += [f"s_sub_u32 ${okc}, ${okc}, 1", f"s_cmp_lg_u32 ${okc}, 0", "s_cbranch_scc1 2b"]
        body += sum(P1[r + KLOOP_PERIOD * trips :], [])
    else:
        body += sum(P1, [])

    cons = (
        ["=&s"] * (n_out - 1)
        + ["=s"]
        + ["v"] * 4
        + ["s"] * 4
        + ["v"] * (NS_A0 + NS_A1 + NS_B0 + NS_B1)
        + ["s"] * 4
        + ["s", "s", "v", "s", "s", "s"]
        + ["v"] * NTA
        + [str(o) for o in o_slot]
        + (["s", "v"] if bias else [])
        + clobbers()
    )
    cons = ",".join(cons)
    st = "!llvm.struct<(" + ", ".join(["i32"] * n_out) + ")>"
    text = "\n".join(finish(PRO + E1 + body + [cnt.exit_wait()], cons))
    emitted = emitted if trips >= 2 else NB
    _ASM_CACHE[key] = HybridAsm(
        text, cons, st, r if trips >= 2 else 0, trips if trips >= 2 else 0, emitted, emitted
    )
    return _ASM_CACHE[key]
