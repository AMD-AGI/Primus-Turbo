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

"""What the two MXFP6 hybrid asm generators share (plain Python: no FlyDSL import at module level).

The aiter / kblk entry (``gemm_mxfp6_hybrid_asm.mxfp6_hybrid_asm``) and the tilescale blocks
(``tilescale.ts_gemm_hybrid_asm``) emit the same tile body: a 256 x 256 output tile per 256-thread workgroup, four
waves (2 x 2), each wave 8 x 8 ``v_mfma_scale_f32_16x16x128_f8f6f4`` quads accumulated in 256 AGPRs, K128 steps through
three LDS stages filled by global->LDS DMA, the C store folded into the last K step. They differ in their operand
layout (strides, scale layout), their scheduler (fixed DMA slots / a gap FIFO) and their store epilogue; everything
that does not is here, so a change to it is made once:

* the geometry and the pinned register map;
* the MFMA order (``phase_cells``), the fragment registers, the MFMA text, the barrier / DMA slot plan;
* the LDS swizzles of the K128-blocked planes (``c0_swz`` ... ``c1_g2s_src``: the kernels call them with traced
  values, the generators' tests with ints);
* the issue-order model of the vmcnt / lgkmcnt counters (``Counters``) and its waits;
* the LDS reads, the LDS-DMA operand table, the first half of a store unit (accumulator reads, bias, bf16 convert,
  permlane swap), the hardware K-loop search, the constraint tail and the wait-state padding of the finished block.

Wait states are not placed here or anywhere in the generators: ``finish`` runs ``asm_block.fill_hazards``.

Names (one per concept): **kblk** is the plane layout, the K128-blocked planes C0 ``[rows/16, K/128, 16, 64]`` and C1
``[rows/32, K/128, 32, 32]`` with the swizzled LDS image; the tilescale operand buffers of the dispatcher
(``operand_layout="tilescale"``) hold an FP6 operand in exactly this layout (plus the packed scale slabs), so an entry
with ``layout="kblk"`` and a tilescale kernel read the same bytes. **tilescale** names the kernel family
(``gemm/tilescale/ts_*``, which reads only that layout) and the dispatcher's operand-layout value, nothing else.
**aiter** is AITER's ``mxfp6_c0c1_256_padk2`` blob layout. **hybrid** = a FlyDSL kernel around a generated asm block
(the backend ``FLYDSL_HYBRID``); the native FlyDSL kernel (backend ``FLYDSL``) has no asm block.
"""

from typing import Dict, List, NamedTuple, Sequence, Tuple

from primus_turbo.flydsl.utils.asm_block import fill_hazards, operand_kinds

# ── geometry ─────────────────────────────────────────────────────────────────────────────────────────────────────
BM = BN = 256
NTA, NTB = 8, 4  # A m-fragments per wave; B n-fragments per wave per 128-column half
NQ = NTA * NTB  # quads per half
NSTAGE = 3  # K128 LDS stages
MBLK = (8, 4)  # MFMA order: blocks of (A fragments, B columns), see phase_cells
KLOOP_PERIOD = 12  # steady-state steps repeat every 3 stages x 2 scale sets x 2 steps
# Per-stage plane bytes. B holds both 128-column halves (L at +0, R at +half).
A0_STAGE, A1_STAGE = BM * 64, BM * 32
B0_STAGE, B1_STAGE = BN * 64, BN * 32
B0_HALF, B1_HALF = 128 * 64, 128 * 32
# LDS-DMA steps per wave per K128 block (1024 B per wave per step, 4 waves).
NS_A0 = A0_STAGE // 4096  # 4
NS_A1 = A1_STAGE // 4096  # 2
NS_B0 = B0_HALF // 4096  # 2 per half
NS_B1 = B1_HALF // 4096  # 1 per half
N_DMA = NS_A0 + NS_A1 + 2 * NS_B0 + 2 * NS_B1  # LDS-DMA instructions per K128 step
SC_PAIR = 1024  # packed-scale bytes per (wave region, K256 pair)
# Pinned VGPRs: two scale sets, then A fragments, then B fragments (6 VGPRs each), then store temps.
VSC = 8
VFA = VSC + 16
VFB = VFA + 6 * NTA
VST = VFB + 6 * 2 * NTB  # store temps: 2 banks x (4 accvgpr reads + 2 packed dwords)
VBP = VST + 24 + 16  # bias: 8 x 2 packed bf16
VBF = VST + 24 + 32  # bias: 32 fp32 columns, 4 per (half, n-fragment)
VLAST = VST + 24 + 64  # last VGPR of the clobbered range v[VSC : VLAST]
# MFMAs between an accumulator's last MFMA and its first accvgpr_read. The wait states the read still needs (LLVM's
# rule for an MFMA result read by a VALU: 8 after a 4-pass fp6 x fp6 MFMA) are not placed by the generators: the
# finished block goes through ``fill_hazards``, which pads whatever the order leaves short.
STORE_AGE = 4
ST_MOD = " nt"  # C store cache modifier


class HybridAsm(NamedTuple):
    """One generated block: its text, LLVM inline-asm constraints, result struct type and loop facts (what both the
    aiter / kblk and the tilescale generators return)."""

    text: str
    constraints: str
    result_type: str
    kloop_start: int  # first K128 step of the hardware loop (0: no loop, every step is emitted)
    kloop_trips: int  # whole loop trips at the generated K128 count (0: no loop)
    steps_emitted: (
        int  # K128 steps the text holds: head + one whole trip + tail (the smallest K served, / 128)
    )
    steps_in_text: int  # K128 steps in the text (the loop body counted once; a partial trip runs from it)


def phase_cells(mblk=MBLK) -> List[Tuple[int, int, int]]:
    """MFMA order within a K128 step: blocked-diagonal over (A rows, 8 B columns). Column c < 4 is left-half
    n-fragment c, c >= 4 right-half n-fragment c - 4. Returns (A fragment, B half, B fragment) per MFMA."""
    bm, bn = mblk
    nib, ncb = NTA // bm, 2 * NTB // bn
    cells = []
    for d in range(nib + ncb - 1):
        for iib in range(nib):
            cb = d - iib
            if 0 <= cb < ncb:
                for di in range(bm):
                    for dj in range(bn):
                        col = cb * bn + dj
                        cells.append((iib * bm + di, col // NTB, col % NTB))
    return cells


def frag_a(ii: int) -> int:
    """First VGPR of A fragment ``ii`` (6 VGPRs)."""
    return VFA + 6 * ii


def frag_b(sl: int, ji: int) -> int:
    """First VGPR of B fragment ``ji`` of half ``sl`` (6 VGPRs)."""
    return VFB + 6 * (sl * NTB + ji)


def acc(q: int) -> str:
    return f"a[{4 * q}:{4 * q + 3}]"


def mfma_line(ii: int, sl: int, ji: int, first: bool, tset: int, s: int, sat: int) -> str:
    """The scaled MFMA of cell (A fragment ``ii``, half ``sl``, B fragment ``ji``) of K128 step ``s``'s scale set
    ``tset``; ``sat``: the VGPR holding A's scales (the layouts place them differently). Accumulators hold C^T (B is
    src A of the MFMA), so a lane owns 4 consecutive columns."""
    q = sl * NQ + ii * NTB + ji
    oa, ob = ii % 4, ji
    sbt = VSC + 8 * tset + 4 + sl * 2 + s
    osel = f"op_sel:[{ob & 1},{oa & 1},0] op_sel_hi:[{ob >> 1},{oa >> 1},0]"
    return (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 {acc(q)}, v[{frag_b(sl, ji)}:{frag_b(sl, ji) + 5}], "
        f"v[{frag_a(ii)}:{frag_a(ii) + 5}], {'0' if first else acc(q)}, v{sbt}, v{sat} {osel} cbsz:2 blgp:2"
    )


def step_plan(cells, bar_mfma: int):
    """(last, bar_mi, dma_slot) of a K128 step: ``last[fragment]`` = the fragment's last MFMA (where its refill for
    the next step is issued); ``bar_mi`` = the MFMA after which the per-step barrier sits (after MFMA ``bar_mfma``,
    or the first refill if earlier: it must precede every refill, which reads the stage the DMA after the barrier
    overwrites); ``dma_slot[mi]`` = index of the LDS-DMA issued after MFMA ``mi``, spread over the MFMAs after the
    barrier that carry no refill instead of crowding the second half."""
    last = {}
    for mi, (ii, sl, ji) in enumerate(cells):
        last[("a", ii)] = mi
        last[("b", sl, ji)] = mi
    bar_mi = min(min(last.values()), bar_mfma)
    rf_slots = set(last.values())
    free = [mi for mi in range(bar_mi + 1, len(cells)) if mi not in rf_slots]
    gap = max(len(free) // N_DMA, 1)
    dma_slot = {}
    for k, mi in enumerate(free):
        if k % gap == 0 and len(dma_slot) < N_DMA:
            dma_slot[mi] = len(dma_slot)
    assert len(dma_slot) == N_DMA
    return last, bar_mi, dma_slot


class Counters:
    """Issue-order model of the vector-memory (vmcnt) and LDS (lgkmcnt) counters: every wait is the count of
    younger operations that may stay in flight when the ones a consumer needs have landed."""

    def __init__(self):
        self.vm: List[tuple] = []  # vector-memory ops in issue order, by tag
        self.nlg = 0  # LDS reads issued
        self.lg_done = -1  # the newest LDS read known complete
        self.rd: Dict[tuple, int] = {}  # fragment -> index of its last LDS read

    def issue(self, lines: List[str], line: str, tag: tuple) -> None:
        lines.append(line)
        self.vm.append(tag)

    def vm_wait(self, required) -> int:
        """vmcnt that guarantees every op tagged in ``required`` has completed."""
        idx = [k for k, t in enumerate(self.vm) if t in required]
        assert idx, required
        return max(0, min(63, len(self.vm) - 1 - max(idx)))

    def lds_wait(self, frag_a_: tuple, frag_b_: tuple, lines: List[str]) -> None:
        """Before an MFMA: ``s_waitcnt lgkmcnt`` for the newest LDS read of its two fragments, if not yet covered."""
        need = max(self.rd[frag_a_], self.rd[frag_b_])
        if need > self.lg_done:
            c = min(15, self.nlg - 1 - need)
            lines.append(f"s_waitcnt lgkmcnt({c})")
            self.lg_done = self.nlg - 1 - c

    def exit_wait(self) -> str:
        """Exit: every DMA into LDS and every scale load must land before the workgroup's LDS is released; the C
        stores, issued after all of them, may still be in flight."""
        w_exit = self.vm_wait({t_ for t_ in self.vm if t_[1] in ("g2s", "sc")})
        return f"s_waitcnt vmcnt({w_exit}) lgkmcnt(0)"


def read_lines(frag: tuple, stage: int, rd: Dict[str, int]) -> List[str]:
    """The two LDS reads (C0 ``ds_read_b128``, C1 ``ds_read_b64``) of one fragment from ``stage``; ``rd`` maps
    "a0" / "a1" / "b0" / "b1" to the operand holding that plane's LDS read base."""
    if frag[0] == "a":
        ii = frag[1]
        r, o0, o1 = frag_a(ii), stage * A0_STAGE + ii * 1024, stage * A1_STAGE + ii * 512
        b0, b1 = rd["a0"], rd["a1"]
    else:
        sl, ji = frag[1], frag[2]
        r = frag_b(sl, ji)
        o0 = stage * B0_STAGE + sl * B0_HALF + ji * 1024
        o1 = stage * B1_STAGE + sl * B1_HALF + ji * 512
        b0, b1 = rd["b0"], rd["b1"]
    return [
        f"ds_read_b128 v[{r}:{r + 3}], ${b0} offset:{o0}",
        f"ds_read_b64 v[{r + 4}:{r + 5}], ${b1} offset:{o1}",
    ]


def dma_pairs(stage: int, mb: Dict[str, int], vo, rs: Dict[str, int], so: Sequence[int]):
    """The LDS-DMA instructions that fill ``stage`` with one K128 block, as (M0 write, load) line pairs, in issue
    order: A C0 x4, A C1 x2, B C0 (left half, right half) x2 each, B C1 x1 each. ``mb``: operands holding the M0 base of
    each plane ("a0" ...), ``vo``: (A C0, A C1, B C0, B C1) voffset operand lists, ``rs``: the planes' buffer
    resources, ``so``: the running soffsets (A C0, A C1, B C0 left, B C0 right, B C1 left, B C1 right).
    LLVM wants one wait state between a SALU write of M0 and an LDS-DMA, so a generator places the write ahead of the
    load (and the model pads when it cannot)."""
    voa0, voa1, vob0, vob1 = vo
    oA0, oA1, oBL0, oBR0, oBL1, oBR1 = so
    G = []
    for st in range(NS_A0):
        G.append((mb["a0"], stage * A0_STAGE + st * 4096, voa0[st], rs["a0"], oA0))
    for st in range(NS_A1):
        G.append((mb["a1"], stage * A1_STAGE + st * 4096, voa1[st], rs["a1"], oA1))
    for sl, so_ in ((0, oBL0), (1, oBR0)):
        for st in range(NS_B0):
            G.append((mb["b0"], stage * B0_STAGE + sl * B0_HALF + st * 4096, vob0[st], rs["b0"], so_))
    for sl, so_ in ((0, oBL1), (1, oBR1)):
        for st in range(NS_B1):
            G.append((mb["b1"], stage * B1_STAGE + sl * B1_HALF + st * 4096, vob1[st], rs["b1"], so_))
    return [
        (f"s_add_u32 m0, ${m}, {imm}", f"buffer_load_dwordx4 ${v}, ${r}, ${s} offen lds")
        for m, imm, v, r, s in G
    ]


def unpack_slot(slot: int, ot0: int, ot1: int) -> List[str]:
    """Split a tile slot (``bm | bn << 16``) into its two halves."""
    return [f"s_and_b32 ${ot0}, ${slot}, 0xffff", f"s_lshr_b32 ${ot1}, ${slot}, 16"]


def store_unit(q: int, bank: int, bias: bool):
    """(lines, P, T) of the first half of the store unit for the n-fragment pair ending at accumulator ``q`` (odd
    ji): the eight accumulator reads (+ fp32(bias) with a bias, one RNE in the convert), the four
    ``v_cvt_pk_bf16_f32`` and the two ``v_permlane16_swap_b32`` that turn the pair into 8 consecutive bf16 columns per
    lane. ``P`` = the four packed dwords, ``T`` = the temp bank. The caller stores ``v[P:P+3]``."""
    sl, rem = divmod(q, NQ)
    ii, ji = divmod(rem, NTB)
    assert ji % 2 == 1
    T_ = VST + 12 * bank
    P = T_ + 8
    L = [f"v_accvgpr_read_b32 v{T_ + e}, a{4 * (q - 1) + e}" for e in range(4)]
    L += [f"v_accvgpr_read_b32 v{T_ + 4 + e}, a{4 * q + e}" for e in range(4)]
    if bias:  # fp32 accumulator + fp32(bias), then the one RNE of v_cvt_pk_bf16_f32
        for h, jj in ((0, ji - 1), (4, ji)):
            f_ = VBF + (sl * NTB + jj) * 4
            L += [
                f"v_pk_add_f32 v[{T_ + h}:{T_ + h + 1}], v[{T_ + h}:{T_ + h + 1}], v[{f_}:{f_ + 1}]",
                f"v_pk_add_f32 v[{T_ + h + 2}:{T_ + h + 3}], v[{T_ + h + 2}:{T_ + h + 3}], v[{f_ + 2}:{f_ + 3}]",
            ]
    L += [
        f"v_cvt_pk_bf16_f32 v{P}, v{T_}, v{T_ + 1}",
        f"v_cvt_pk_bf16_f32 v{P + 1}, v{T_ + 2}, v{T_ + 3}",
        f"v_cvt_pk_bf16_f32 v{P + 2}, v{T_ + 4}, v{T_ + 5}",
        f"v_cvt_pk_bf16_f32 v{P + 3}, v{T_ + 6}, v{T_ + 7}",
        f"v_permlane16_swap_b32 v{P}, v{P + 2}",
        f"v_permlane16_swap_b32 v{P + 1}, v{P + 3}",
    ]
    return L, P, T_


def unit_order(cells) -> List[int]:
    """Store-unit accumulators (odd ji) in retirement order: 32 per wave per tile."""
    unit_q = [sl * NQ + ii * NTB + ji for ii, sl, ji in cells if ji % 2]
    assert len(unit_q) == NQ
    return unit_q


def find_kloop(txt: Sequence[str], nb: int, r_max: int, period: int = KLOOP_PERIOD):
    """The hardware K loop: the longest run of ``period``-periodic steps. ``txt[b]`` = the text of step ``b``. Returns
    (emitted steps, first looped step, trips): ``emitted`` = the steps the text holds with the loop body once;
    trips < 2 means no step repeats twice (the caller then emits every step)."""
    best = (nb, 0, 0)
    for r in range(1, r_max + 1):
        trips = 1
        while r + period * (trips + 1) <= nb and all(
            txt[b] == txt[b - period] for b in range(r + period * trips, r + period * trips + period)
        ):
            trips += 1
        if trips >= 2 and nb - period * (trips - 1) < best[0]:
            best = (nb - period * (trips - 1), r, trips)
    return best


def clobbers(extra_vgprs: Sequence[int] = ()) -> List[str]:
    """The constraint tail: every VGPR the block writes (``extra_vgprs``: registers beyond the shared range, as the
    two-segment epilogue's), all 256 AGPRs, SCC and memory (the block writes LDS and the C tile). M0 is not listed: LLVM
    reserves it and refuses it as a clobber; the block writes it, which is safe because nothing of FlyDSL's code runs
    after the block (the ISA budget test checks that)."""
    return (
        [f"~{{v{r_}}}" for r_ in range(VSC, VLAST + 1)]
        + [f"~{{v{r_}}}" for r_ in extra_vgprs]
        + [f"~{{a{r_}}}" for r_ in range(256)]
        + ["~{scc}", "~{memory}"]
    )


def finish(lines: Sequence[str], constraints: str) -> List[str]:
    """The block's final lines: ``lines`` (which may hold several instructions per element) with the wait states
    LLVM's gfx950 hazard rules need, as ``asm_block.fill_hazards`` computes them."""
    return fill_hazards("\n".join(lines).split("\n"), kinds=operand_kinds(constraints))


# ── LDS swizzles of the K128-blocked planes (applied by permuting the DMA source; the LDS write stays linear) ─────
# C0, 64-B rows of four 16-B chunks: rows 8-15 of a 16-row group rotate their chunks by 2. gfx950's ds_read_b128
# serves 16 lanes per cycle in the groups {0-3, 12-15, 20-27} and {4-11, 16-19, 28-31} (+32), and under this rotation
# each group hits distinct banks. C1, 32-B rows of two 16-B halves: half flip ((r >> 2) ^ (r >> 3)) & 1, distinct over
# 32 lanes; 2-way at a 16-lane 128-B granule, which a 16-B DMA granule cannot avoid here.
# The functions take ints or traced FlyDSL values.


def _d(a, b):
    if isinstance(a, int):
        return a // b
    from primus_turbo.flydsl.utils.prims import udiv

    return udiv(a, b)


def _m(a, b):
    if isinstance(a, int):
        return a % b
    from primus_turbo.flydsl.utils.prims import umod

    return umod(a, b)


def c0_swz(r16):
    """C0 chunk rotation for row ``r16`` (= row % 16)."""
    return _d(r16, 8) * 2


def c1_swz(r16):
    """C1 half flip (0/1) for row ``r16`` (= row % 16)."""
    return _m(_d(r16, 4) + _d(r16, 8), 2)


def c0_read_off(row, g):
    """LDS byte offset (within one stage) of lane (row, k-group g)'s 16 C0 bytes."""
    return row * 64 + _m(g + c0_swz(_m(row, 16)), 4) * 16


def c1_read_off(row, g):
    """LDS byte offset (within one stage) of lane (row, k-group g)'s 8 C1 bytes."""
    return row * 32 + _m(_d(g, 2) + c1_swz(_m(row, 16)), 2) * 16 + _m(g, 2) * 8


def c0_g2s_src(lane_id, wave_id, st, row_pitch, kblk=True):
    """Source byte offset (tile-relative, K-block 0) a lane fetches for C0 DMA step ``st``.
    The DMA writes lane l at stage byte (st*4 + wave)*1024 + 16 l: row (..)*16 + l//4,
    physical chunk l%4, which holds logical chunk (p - swz) % 4. ``kblk``: the plane is
    [rows/16, K/128, 16, 64], a step's 16 rows x 64 B one contiguous 1 KiB."""
    r16 = _d(lane_id, 4)
    row = (st * 4 + wave_id) * 16 + r16
    chunk = _m(_m(lane_id, 4) + 4 - _m(c0_swz(r16), 4), 4)
    if kblk:
        return (st * 4 + wave_id) * (16 * row_pitch) + r16 * 64 + chunk * 16
    return row * row_pitch + chunk * 16


def c1_g2s_src(lane_id, wave_id, st, row_pitch, kblk=True):
    """C1 counterpart: lane l writes row (st*4 + wave)*32 + l//2, physical half l%2; [rows/32, K/128, 32, 32]."""
    rl = _d(lane_id, 2)
    row = (st * 4 + wave_id) * 32 + rl
    half = _m(_m(lane_id, 2) + c1_swz(_m(rl, 16)), 2)
    if kblk:
        return (st * 4 + wave_id) * (32 * row_pitch) + rl * 32 + half * 16
    return row * row_pitch + half * 16
