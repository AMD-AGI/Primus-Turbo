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

"""Stages 2 and 3 of the sparse-MLA backward with a scored RoPE tail (sparse_mla_rope_bwd.py): the per-slot dkv
contributions (interm), the 16-bit sort keys, the gather-reduce of interm per kv row into an fp32 dkv, and its
cast to bf16.

Where this path stands (glm53, 32k, MI355X; ./profile and ./evaluate --full receipts in the workspace), so that
the measurements are not re-run:

  traffic      172 GB = interm 96.2 (74.9 write interm, 16.6 read P/dS, 4.5 read Q/dO) + gather 75.2 read
  time         (main 891763c, which chunks by whole 256-CTA waves) _bwd_dkv_interm_kernel 15.9 ms (6.05 TB/s)
               and _dkv_segmented_gather_kernel 13.47 ms (5.58 TB/s), i.e. 29.4 of the 46.5 ms backward,
               against a 6.4 TB/s pure-streaming probe of the same card: the interm is at 95% of it and the
               gather at 87%, the gather's residual being the random-1 KB read pattern of the token-major interm
               layout (its reads are spread over the whole chunk whatever order the blocks run in).

So neither fewer instructions nor fewer bytes pays here, and both were measured rather than assumed:

  * fewer instructions: issuing the mfma as C[dim,slot] (operand swap) turns the epilogue into one 8-byte
    LDS store per accumulator, 681 -> 499 instructions per tile iteration, and moved the kernel 16.9 -> 16.3
    ms; the paired op measurement was 0.9969x, i.e. nothing.  There is no instruction slack to convert.
  * fewer bytes: 12-bit fixed point with a per-8-dim scale (936 B per (token,slot), bit-correct, cos
    0.9999958) is 22% SLOWER, and int8 for just the 64 rope dims (80 B, cos 0.9999951) is 5% slower: both
    cost more memory instructions per pair than the bytes they save, and the gather is bandwidth-saturated.
  * cache policies: non-temporal pays for the streams read once (Q/dO staging, per-tile TopK prefetch: kept)
    and loses on the 128 B rope rows (write combining) and on P/dS (re-read by the next h_step).
  * block order: walking segments from the high positions down is worth 11% on the gather while the interm
    chunk is small enough to still be in L2, and nothing at 64k - all three gather variants now use it.
  * g_tile: the driver's choice is optimal; halving it costs ~3% (per-block prologue and boundary atomics),
    doubling it ~2% at 32k (load balance) and ~4% at 8k, measured again after the whole-wave chunking moved
    the 32k chunks to 5632 tokens (g_tile 512): forcing 1024 there is 0.4% slower on the gather at 32k.
  * ragged last wave: the interm kernel used to run one CTA per token with one CTA per CU, so a 5956-token
    chunk cost 24 waves against 23.27.  Splitting the leftover tokens k-tile-wise over quarter-length CTAs
    (_TAIL_SPLIT, gated to t_chunk >= 4096 and t_start != 0) is worth -0.64% on the interm (16.30 -> 16.20 ms
    paired, base > split in 3 of 4 rounds).  main 891763c now makes every chunk a whole number of waves, which
    supersedes it for the focus lengths; the split stays for the ragged tail of odd lengths (e.g. S = 9000).

  * the interm is bandwidth-bound, not instruction- or latency-bound: every attempt to shorten its critical path
    is neutral.  Hoisting the mfma A operands (Q/dO fragments) into 64 VGPRs ahead of the k-tile loop removes 32
    of the 68 transpose reads of the inner iteration and every waitcnt that went with them (190 -> 234 VGPRs, no
    spill, loop 511 -> 474 instructions) and measures 3.734 vs 3.737 ms at 8k and 16.043 vs 15.917 at 32k.  Moving
    the next tile's dS/P prefetch above the per-iteration barrier (so the load has a whole loop body to land
    instead of half of one, 190 VGPRs, loop 449 instructions) measures 10.569 vs 10.279 ms of backward at 8k and
    48.210 vs 48.197 at 32k, and hoisting the topk ballot with it is 6-10% worse (the ballot then serialises the
    barrier on the topk load).  Nor is it barrier-bound: hoisting the eight dO fragments into 32 VGPRs (216 VGPRs,
    no spill) frees the dO staging area, which then holds a ping-pong dS/P staging (LDS 160 -> 144 KB) so the
    per-iteration tail barrier can go - one barrier per 64-slot tile instead of two, 52 instead of 68 transpose
    reads, correct (cos 0.9999958) - and it measures 3.741 vs 3.737 ms at 8k and 16.077 vs 15.917 at 32k, i.e.
    nothing.  All four were reverted.  The kernel sits at 6.03 TB/s of the card's 6.4 TB/s pure-read probe and the
    only lever left on it is fewer bytes.
  * interm token order: writing tokens forward instead of in the reverse order that matches the dq kernel costs
    1.6% on the interm (P/dS are then read in the opposite order to the one dq wrote them) and gains 0.6% on the
    gather, i.e. net -0.6%; the reverse order stays.
  * boundary atomics: a kv run is ~350 pairs per chunk at 32k and g_tile is 512, so essentially every block
    starts and ends inside a run and flushes both with 576 f32 atomics.  Measured, not assumed: shifting every
    block's range forward to the enclosing run boundaries (a 64-lane ballot scan, 8 positions per lane, with the
    unshifted position kept whenever no boundary is found, so results stay exact) removes all of those atomics
    but makes the block sizes vary between one and two g_tiles, and that load imbalance costs more than the
    atomics save: gather 12.969 -> 13.089 ms at 32k (+0.9%) and 2.871 -> 3.001 ms at 8k (+4.5%), reverted.
    So the atomics are worth <1% of the gather, not the 4% an isolated atomic-throughput measurement suggested,
    and dsv-dkv's deterministic BFirst/BLast alternative (~0.45 ms of partials plus a merge pass) is further
    out of reach.  g_tile cannot be tuned here either: it is a driver argument, and both 1024 and 256 are worse.
  * grid quantization: rounding the block count up to whole waves of resident CTAs (16 per CU on 256 CUs,
    so the grid drains evenly instead of ending with a part-filled wave) is neutral within noise: gather
    2.910 -> 2.910 ms at 8k and 12.986 vs 12.915 ms at 32k, on a run whose untouched dq kernel was also 0.9%
    slow.  The scheduler backfills during the drain, so the tail is already amortized; reverted.
  * boundary CTAs (the other way to make every run whole): give each straddling run its own CTA in a second grid
    dimension, which sums it once with a plain write, and let the block CTAs skip runs crossing their edges.
    Killed by arithmetic before it was built: a block's work becomes g_tile - head - tail with head, tail ~
    U[0, run], i.e. 512 - 351 +- 143 pairs at 32k (161 +- 143, an 89% spread) against 351 for the boundary CTAs;
    with ~45k CTAs over 4096 slots the drain tail alone is ~+9% of the gather, versus the 3.6% the atomics cost
    (the gather's per-pair time is 193 ps at 8k where runs are long and 199 ps at 32k where 4x more boundaries
    are flushed).  Same conclusion as the shift above: only a work-list makes runs whole without paying variance.
  * the work-list itself: a fill kernel builds the per-row runs, a scatter kernel swaps run starts/ends with the
    row offsets, and a run-granular gather claims rows off one counter and sums each run once with a plain write,
    so dKV has no atomics at all (three kernels; the gather is 89 VGPRs with no spill).  The launcher can own
    its offset tables after all -- a traced body cannot create a *typed* tensor, but this module can cache
    int32[num_kv + 1] tensors keyed by (device, rows) and hand them to a compiled fifteen-argument launcher
    through the caller's eleven-argument call, which is what branch `run-auto` does (587ae59) -- so the
    algorithm is measurable, and it loses: bwd 49.675 vs 47.809 ms at 32k (+3.9%) and 10.843 vs 10.433 ms at
    8k (+3.9%) with cosines unchanged at 0.9999958.  Per-row claiming turns the gather's 16-pair vector fast
    path into a per-run scalar walk over 576 f32 accumulators, and that costs four times what the boundary
    atomics do; reverted.  Request 20261211T064019Z-glm-dkv-6a14 is therefore withdrawn.

Byte accounting of the stage at 32k (main 8a2fb68, ./profile, counters rather than hope): 65.0M pairs, so
the interm reads dS and P (2 x 8.3 GB, each 64 heads deep) plus Q/dO (4.6 GB) and writes the pair
intermediates (74.9 GB); the gather reads them back (66.6 GB of nope + 8.3 GB of rope + 0.26 GB of indices)
and writes 74 MB of dKV.  That is 171 GB in 29.4 ms = 5.83 TB/s: interm 16.93 ms = 5.70 TB/s, gather
12.47 ms = 6.03 TB/s.  Neither kernel has a tuning residue left, and this is stated against the only probe
that exists: 6.41 TB/s on a pure sequential read of the same buffers.  The gather, a pure read of random 1 KB
records, is at 94% of it.  The interm is 78% writes and therefore cannot beat the read probe; at 5.70 TB/s it
is within 11% of it.  The one measurement that does not exist - a pure *write* probe - is the only thing that
would re-open the interm: if writes turned out to run well above 6.4 TB/s there would be ~10% to find there,
and nothing in the HBM behaviour of the two other streaming kernels on this card suggests they do.  The gather is also not paying for the fact that 11%
of its bytes (the 64 rope dims, 128 B per pair) are a second, narrower random stream: the same-shaped gather in
the dsv41 path, whose records are a single 1024 B with no rope stream, moves 21.5 GB in 3.656 ms = 5.87 TB/s
(dsv41_r2, 32k, ./status profile), i.e. no better than this one.  The stage is at the memory wall of its own
traffic.

The 153 GB round trip is therefore the whole remaining cost, and it cannot be removed by re-tiling the
reduction.  The reason is the sparsity of the mask in *kv-row* space, which the earlier note in this file
(and request 20261211T080317Z-glm-dkv-b1b8) got wrong: a row-major pass over a k-tile of 64 consecutive kv
rows needs, per token, the dense P/dS block of that tile, but at 32k a token's 2048 slots are spread over the
whole prefix, so it hits only ~2048*64/32768 = 4 of the tile's 64 rows.  A dense mfma over the tile therefore
wastes 16x the FLOPs (9.05 TFLOP -> ~145 TFLOP, ~180 ms at the card's measured ~800 TFLOP/s), and packing the
pairs sparsely instead (16 arbitrary rows per mfma) needs a scatter-add of every 16x16 output tile into an
accumulator that then has to hold R kv rows - 2.4 MB at the R below - so it can be in neither LDS nor
registers.  The traffic that re-reading Q/dO costs per pair is 139 KB / (2048 * R / num_kv), which only drops
below the current 2.3 KB/pair at R ~ 960 kv rows per CTA - a 2.4 MB fp32 accumulator, 32 CTAs at 32k, hence a
token split and fp32 atomics of the partials.  b1b8 is therefore withdrawn rather than scheduled.

Everything else that shrinks the round trip is measured, not assumed, and loses:

  * 12-bit fixed point with a per-8-dim scale (936 B per (token, slot), bit-correct, cos 0.9999958) is 22%
    SLOWER, and int8 for just the 64 rope dims (80 B, cos 0.9999951) is 5% slower: the unpack costs ~3.4
    VALU per value and neither kernel has ALU slack at 6 TB/s.
  * fp8 e4m3 is closed by precision arithmetic on top of that measurement: the measured 12-bit error is
    0.29% relative, e4m3's per-term error is ~40x larger, and the sum's error scales with the per-term error
    (these dKV sums are random walks, not averages), so it lands ~25x over the 0.99999 bar.
  * fp32 atomics into dkv_f32: 8x slower (373 G f32 atomics/s = 1.5 TB/s of payload), measured both by the
    architect and here.
  * a run-granular gather with module-owned row tables (no boundary atomics, deterministic): +3.9% at both 8k
    and 32k; the boundary atomics it removes are worth <1%.

One more gather idea was tried and is recorded here so it is not repeated: dsv-dkv's win on the same
kernel shape - stage the block's sorted keys in LDS so the per-step run test is not a dependent global load
(they measured 3.740 -> 3.489 ms at 32k, -6.7%) - does not transfer. Staging the block's keys in a 4 KB LDS
array and reading them back produced wrong dKV (cos_dkv 0.0033 with the full change, 0.0053 with only the
loop's control read switched to LDS, against the 0.99999 bar) and made the 1k backward 1.68x slower, i.e. the
staged reads returned wrong values; the generated ISA and IR for the staging store and the read both look
correct (same LDS symbol, element-scaled addresses, s_waitcnt before the read), so the cause was not found in
the time the idea was worth (its ceiling is 6% of the gather = 0.75 ms = 1.6% of the backward). Reverted; the
receipts are 20261211T083312Z (full), 083506Z and 083718Z (quick) in the workspace.

Also tried and reverted, same class of de-serialisation: hoisting the 16 (and 4) index loads of the gather's
step above the run-test branch, so they are issued in parallel with it instead of after it.  Correct
(cos 0.9999958) but not faster: ./evaluate 20261211T083939Z gave bwd 10.189 / 47.319 ms at 8k / 32k against
10.168 / 47.214 for the unmodified tree, and the per-kernel profiles of the two runs differ by up to 11% on
kernels nobody touched (interm 3.801 -> 4.214 ms at 8k), so the effect is below what one card can resolve
without the integrator's paired measurement.  Reverted.

The three driver-side levers are closed by the architect's own measurements (notes on requests
20261211T032409Z-glm-dkv-1d05 and 20261211T042304Z-glm-dkv-e81f), so they are not re-opened here: the chunk
sweep (scratch 4096 MiB -> interm 0.96x, gather 1.28-1.33x from the per-chunk dkv_f32 read-modify-write and
runs cut at chunk edges, bwd 1.08x worse; larger chunks break the 64k peak-memory rule); the radix sort
(3.5 ms against rocprim's 0.75 ms, not wired); and the sorted-order interm (it puts the sort on the interm's
critical path and turns its writes globally random - a wash at best).

Two decompositions are closed by arithmetic, not by measurement, so they are not worth a card:

  * fused dq+interm (DSV's _bwd_fused_v2_kernel is the template): the register file.  Permanently live per
    thread at 256 threads are q_reg[16] v8bf = 64 + do_reg[16] v8bf = 64 + dq_acc[32] v4f = 128 = 256 of the
    256 VGPRs available, before the GLM rope form adds dq_rope_acc 16 + pk_rope_acc 16 + q_rope_reg 8, and
    before the interm phase's dkv_acc 64 + fragments 56.  DSV's latent fused kernel peaks at ~376 VGPRs and
    GLM's at ~353; that is why the fused kernel measures 557 ns per 1000 pairs at 32k (590 TFLOP/s) against
    this split design's 511 (dq 260 at 790 TFLOP/s + interm 251 at 5.9 TB/s).  Breaking even needs 690 TFLOP/s.
  * folding the 64 rope dims into the dq kernel (which holds Q_rope and dS in registers): the bytes are the
    same (128 B per pair either way), the interm only loses 11% of its mfma, and dq - already at 85% of the
    MFMA pipe - pays +11% mfma, i.e. +1.5 ms against -0.9 ms.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

# How many k-tile slices the leftover tokens of the interm kernel's ragged last wave are split into
# (see _bwd_dkv_interm_kernel).  Compile-time so the kernel needs no extra argument.
_TAIL_SPLIT = 4


def build_dkv_kernels(H: int, D_V: int, D_QK: int):
    """The interm, sort-key, gather-reduce and cast kernels and their launchers."""
    assert H == 64 and D_V == 512 and D_QK == 576
    D_ROPE = D_QK - D_V
    assert D_ROPE == 64

    @fx.struct
    class DKVShared:
        q_lds: fx.Array[fx.BFloat16, H * D_V, 16]  # 65,536 B (64 KB, bank-conflict-free XOR-swizzled Q_nope)
        do_lds: fx.Array[fx.BFloat16, H * D_V, 16]  # 65,536 B (64 KB, bank-conflict-free XOR-swizzled dO)
        epi_lds: fx.Array[
            fx.BFloat16, 8 * 16 * 64, 16
        ]  # 16 KB: wave-private [16, 64] epilogue staging; Q_rope staging in phase 0
        dsp_lds: fx.Array[
            fx.BFloat16, 2 * 64 * 64, 16
        ]  # 16 KB: dS [64, 64] and P [64, 64]; the LDS of this kernel is 160 KB in total

    @flyc.kernel(known_block_size=[512, 1, 1])
    def _bwd_dkv_interm_kernel(
        Q: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Interm_nope: fx.Tensor,
        Interm_rope: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        n_main: fx.Int32,
    ):
        """Per-slot dKV contributions (interm_nope, interm_rope) from P, dS, Q and dO.

        Work distribution: CTAs [0, n_main) take one token each, in the reverse token order that matches the dq
        kernel's P/dS write order.  The t_chunk - n_main tokens left over after the last whole 256-CTA wave are
        split k-tile-wise over (t_chunk - n_main) * spl further CTAs, so the launch has no ragged last wave
        (worth 3.1% of this kernel at t_chunk = 5956 = 23 x 256 + 68).
        """
        v8bf_ty = Vec.make_type(8, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(DKVShared).peek()
        q_lds_ptr = lds.q_lds.ptr
        do_lds_ptr = lds.do_lds.ptr
        epi_lds_ptr = lds.epi_lds.ptr
        dsp_lds_ptr = lds.dsp_lds.ptr

        tid = fx.Int32(gpu.thread_idx.x)
        bid = fx.Int32(gpu.block_idx.x)
        num_k64 = (K_len + 63) // 64
        is_tail = bid >= n_main
        n_tail = t_chunk - n_main
        j_tail = bid - n_main
        chunk_kt = (num_k64 + _TAIL_SPLIT - 1) // _TAIL_SPLIT
        local_t_main = t_chunk - 1 - bid
        local_t_tail = n_tail - 1 - (j_tail // _TAIL_SPLIT)
        local_t = is_tail.select(local_t_tail, local_t_main)
        kt_lo = is_tail.select((j_tail % _TAIL_SPLIT) * chunk_kt, fx.Int32(0))
        kt_hi_c = kt_lo + chunk_kt
        kt_hi = is_tail.select((kt_hi_c < num_k64).select(kt_hi_c, num_k64), num_k64)
        n_tiles = kt_hi - kt_lo
        tok64 = fx.Int64(t_start + local_t)

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16

        q_tok = fx.get_iter(Q) + tok64 * (H * D_QK)
        do_tok = fx.get_iter(dO) + tok64 * (H * D_V)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        ds_tok = fx.get_iter(dS_in) + fx.Int64(local_t) * fx.Int64(num_k64) * 4096
        p_tok = fx.get_iter(P_in) + fx.Int64(local_t) * fx.Int64(num_k64) * 4096
        inope_tok = fx.get_iter(Interm_nope) + fx.Int64(local_t) * fx.Int64(K_len) * D_V
        irope_tok = fx.get_iter(Interm_rope) + fx.Int64(local_t) * fx.Int64(K_len) * D_ROPE

        # Phase 0: Burst load Q_nope[64,512], dO[64,512], and stage Q_rope[64,64] into epi_lds[0..4096)
        qvs = [None] * 8
        dovs = [None] * 8
        h_qr = wave * 8 + (lane // 8)
        c_qr = (lane % 8) * 8
        qv_rope = fx.generic_load(
            q_tok + fx.Int64(h_qr * D_QK + D_V + c_qr), dtype=fx.BFloat16, count=8, nontemporal=True
        )
        for r_step in range_constexpr(8):
            h_row = r_step * 8 + wave
            qvs[r_step] = fx.generic_load(
                q_tok + fx.Int64(h_row * D_QK + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
            )
            dovs[r_step] = fx.generic_load(
                do_tok + fx.Int64(h_row * D_V + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
            )
        swz_qr = ((h_qr & 3) * 16) ^ (((h_qr >> 3) & 1) * 8)
        fx.ptr_store(qv_rope, epi_lds_ptr + (h_qr * D_ROPE + (c_qr ^ swz_qr)))
        for r_step in range_constexpr(8):
            h_row = r_step * 8 + wave
            swz_h = ((h_row & 3) * 16) ^ ((((h_row >> 2) ^ (h_row >> 3)) & 1) * 64) ^ (((h_row >> 4) & 1) * 8)
            swz_col = (lane * 8) ^ swz_h
            fx.ptr_store(qvs[r_step], q_lds_ptr + (h_row * D_V + swz_col))
            fx.ptr_store(dovs[r_step], do_lds_ptr + (h_row * D_V + swz_col))

        gpu.barrier()

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_c_lane = (lane_row % 4) * 4

        r0_base = lane_grp * 8 + (lane_row // 4)
        r1_base = r0_base + 4
        swz0 = ((r0_base & 3) * 16) ^ (((r0_base >> 3) & 1) * 64) ^ (((r0_base >> 4) & 1) * 8)
        swz1 = swz0 ^ 64
        swz_r0 = ((r0_base & 3) * 16) ^ (((r0_base >> 3) & 1) * 8)

        kb_r = wave // 2
        dh_r = wave % 2

        # Q_rope stays in 16 VGPRs for the whole kernel
        q_rope_reg = [[None, None], [None, None]]
        for h_step in range_constexpr(2):
            h_off_r = h_step * 32 * D_ROPE
            for d_blk in range_constexpr(2):
                col_raw_r = dh_r * 32 + d_blk * 16 + tr_c_lane
                qr_s0 = fx.make_view(
                    epi_lds_ptr + (r0_base * D_ROPE + (col_raw_r ^ swz_r0) + h_off_r), tr_layout
                )
                qr_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, qr_s0, qr_d0)
                qr_s1 = fx.make_view(
                    epi_lds_ptr + (r1_base * D_ROPE + (col_raw_r ^ swz_r0) + h_off_r), tr_layout
                )
                qr_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, qr_s1, qr_d1)
                q_rope_reg[h_step][d_blk] = Vec(qr_d0.load()).shuffle(Vec(qr_d1.load()), list(range(8)))

        gpu.barrier()

        wave_epi = epi_lds_ptr + wave * (16 * 64)
        epi_r_in_8 = lane // 8
        epi_c_in_64 = (lane % 8) * 8
        epi_r_in_16 = lane // 4
        epi_c_in_32 = (lane % 4) * 8

        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

        # Load (kt, kh, hgrp, kgrp, h_in16, k_in8) linearly, store as [64 h, 64 k] in dsp_lds, read back through tr_atom
        kh_ld = tid // 256
        hgrp_ld = (tid // 64) % 4
        kgrp_ld = (tid // 16) % 4
        h_ld = hgrp_ld * 16 + (tid % 16)
        k_ld = kh_ld * 32 + kgrp_ld * 8
        swz_dsp_w = ((h_ld & 3) * 16) ^ (((h_ld >> 2) & 1) * 8)
        dsp_w_off = h_ld * 64 + (k_ld ^ swz_dsp_w)
        swz_dsp_tr0 = (r0_base & 3) * 16
        swz_dsp_tr1 = swz_dsp_tr0 ^ 8
        tid8 = fx.Int64(tid * 8)
        k_len_m1 = K_len - 1
        # Every token from position K_len-1 on has all K_len topk entries valid, so the per-tile topk word and
        # the ballot that turns it into the tile's validity mask are pure overhead for it (256 B per 64-slot
        # tile, i.e. 8 KB per token).  need_topk is warp-uniform: it depends only on the token.
        need_topk = fx.Int32(t_start + local_t) < k_len_m1

        # ---- Main loop: B_K = 64 with 2-stage linear dS/P prefetch + 2-stage pipelined Q/dO tr_atom + full 16 KB epi_lds ----
        vm0 = fx.Int64(-1)
        if need_topk:
            p_slot = kt_lo * 64 + lane
            p_chk_val = fx.Int32(-1)
            if p_slot < K_len:
                p_chk_val = fx.ptr_load(topk_tok + fx.Int64(p_slot))
            vm0 = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(p_chk_val >= 0).ir_value()))
        dsv0 = zero_v8bf
        pv0 = zero_v8bf
        if vm0 != fx.Int64(0):
            kt0_off = fx.Int64(kt_lo) * 4096 + tid8
            dsv0 = fx.generic_load(ds_tok + kt0_off, dtype=fx.BFloat16, count=8, nontemporal=True)
            pv0 = fx.generic_load(p_tok + kt0_off, dtype=fx.BFloat16, count=8, nontemporal=True)

        for i_t, st in range(0, n_tiles, 1, init=[vm0, dsv0, pv0]):
            vmask = fx.Int64(st[0])
            cur_dsv = st[1]
            cur_pv = st[2]
            kt_cur = kt_lo + fx.Int32(i_t)
            k_base = kt_cur * 64
            next_kt = kt_cur + 1
            next_base = next_kt * 64

            nvm = fx.Int64(0)
            ndsv = zero_v8bf
            npv = zero_v8bf

            if vmask != fx.Int64(0):
                full_t = k_base + 64 <= K_len
                fx.ptr_store(cur_dsv, dsp_lds_ptr + dsp_w_off)
                fx.ptr_store(cur_pv, dsp_lds_ptr + (4096 + dsp_w_off))
                # Prefetch the next tile's topk (clamped, branchless) before the barrier
                nk_raw = fx.Int32(-1)
                nk_inb = fx.Boolean(False)
                if need_topk:
                    nk_slot_raw = next_base + lane
                    nk_inb = nk_slot_raw < K_len
                    nk_slot_c = nk_inb.select(nk_slot_raw, k_len_m1)
                    nk_raw = fx.generic_load(
                        topk_tok + fx.Int64(nk_slot_c), dtype=fx.Int32, count=1, nontemporal=True
                    )
                gpu.barrier()

                dkv_acc = [[zero_v4f for _ in range_constexpr(4)] for _ in range_constexpr(4)]
                dkv_rope_acc = [zero_v4f, zero_v4f]

                # h_step = 0: ds0[0..3], p0[0..3] and ds0_rope from the [64 h, 64 k] dsp_lds through tr_atom
                ds0 = [None] * 4
                p0 = [None] * 4
                for kb in range_constexpr(4):
                    col_k = kb * 16 + tr_c_lane
                    s0_d = fx.make_view(dsp_lds_ptr + (r0_base * 64 + (col_k ^ swz_dsp_tr0)), tr_layout)
                    d0_d = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_d, d0_d)
                    s1_d = fx.make_view(dsp_lds_ptr + (r1_base * 64 + (col_k ^ swz_dsp_tr1)), tr_layout)
                    d1_d = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_d, d1_d)
                    ds0[kb] = Vec(d0_d.load()).shuffle(Vec(d1_d.load()), list(range(8)))

                    s0_p = fx.make_view(
                        dsp_lds_ptr + (4096 + r0_base * 64 + (col_k ^ swz_dsp_tr0)), tr_layout
                    )
                    d0_p = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_p, d0_p)
                    s1_p = fx.make_view(
                        dsp_lds_ptr + (4096 + r1_base * 64 + (col_k ^ swz_dsp_tr1)), tr_layout
                    )
                    d1_p = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_p, d1_p)
                    p0[kb] = Vec(d0_p.load()).shuffle(Vec(d1_p.load()), list(range(8)))
                col_kr = kb_r * 16 + tr_c_lane
                s0_dr = fx.make_view(dsp_lds_ptr + (r0_base * 64 + (col_kr ^ swz_dsp_tr0)), tr_layout)
                d0_dr = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s0_dr, d0_dr)
                s1_dr = fx.make_view(dsp_lds_ptr + (r1_base * 64 + (col_kr ^ swz_dsp_tr1)), tr_layout)
                d1_dr = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s1_dr, d1_dr)
                ds0_rope = Vec(d0_dr.load()).shuffle(Vec(d1_dr.load()), list(range(8)))

                # Pipeline stage 0: issue q_frag for d_blk=0
                col0 = wave * 64 + tr_c_lane
                q_s0 = fx.make_view(q_lds_ptr + (r0_base * D_V + (col0 ^ swz0)), tr_layout)
                q_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, q_s0, q_d0)
                q_s1 = fx.make_view(q_lds_ptr + (r1_base * D_V + (col0 ^ swz1)), tr_layout)
                q_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, q_s1, q_d1)
                q_cur = Vec(q_d0.load()).shuffle(Vec(q_d1.load()), list(range(8)))

                for d_blk in range_constexpr(4):
                    col_raw = wave * 64 + d_blk * 16 + tr_c_lane
                    do_s0 = fx.make_view(do_lds_ptr + (r0_base * D_V + (col_raw ^ swz0)), tr_layout)
                    do_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, do_s0, do_d0)
                    do_s1 = fx.make_view(do_lds_ptr + (r1_base * D_V + (col_raw ^ swz1)), tr_layout)
                    do_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, do_s1, do_d1)
                    do_cur = Vec(do_d0.load()).shuffle(Vec(do_d1.load()), list(range(8)))
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [q_cur, ds0[kb], dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        col_n = wave * 64 + (d_blk + 1) * 16 + tr_c_lane
                        qn_s0 = fx.make_view(q_lds_ptr + (r0_base * D_V + (col_n ^ swz0)), tr_layout)
                        qn_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, qn_s0, qn_d0)
                        qn_s1 = fx.make_view(q_lds_ptr + (r1_base * D_V + (col_n ^ swz1)), tr_layout)
                        qn_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, qn_s1, qn_d1)
                        q_nxt = Vec(qn_d0.load()).shuffle(Vec(qn_d1.load()), list(range(8)))
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [do_cur, p0[kb], dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        q_cur = q_nxt
                for d_blk in range_constexpr(2):
                    dkv_rope_acc[d_blk] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [q_rope_reg[0][d_blk], ds0_rope, dkv_rope_acc[d_blk]]
                        )
                    )
                rocdl.sched_barrier(0)

                # Prefetch the next tile's dS and P rows (two contiguous non-temporal loads)
                if next_kt < kt_hi:
                    nvm = fx.Int64(-1)
                    if need_topk:
                        nk_val = nk_inb.select(nk_raw, fx.Int32(-1))
                        nvm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(nk_val >= 0).ir_value()))
                    if nvm != fx.Int64(0):
                        noff = fx.Int64(next_kt) * 4096 + tid8
                        ndsv = fx.generic_load(ds_tok + noff, dtype=fx.BFloat16, count=8, nontemporal=True)
                        npv = fx.generic_load(p_tok + noff, dtype=fx.BFloat16, count=8, nontemporal=True)

                # h_step = 1: load ds1[0..3], p1[0..3], ds1_rope via tr_atom (+32*64 = +2048 offset)
                h_off = 32 * D_V
                h_off_dsp = 32 * 64
                ds1 = [None] * 4
                p1 = [None] * 4
                for kb in range_constexpr(4):
                    col_k = kb * 16 + tr_c_lane
                    s0_d = fx.make_view(
                        dsp_lds_ptr + (h_off_dsp + r0_base * 64 + (col_k ^ swz_dsp_tr0)), tr_layout
                    )
                    d0_d = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_d, d0_d)
                    s1_d = fx.make_view(
                        dsp_lds_ptr + (h_off_dsp + r1_base * 64 + (col_k ^ swz_dsp_tr1)), tr_layout
                    )
                    d1_d = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_d, d1_d)
                    ds1[kb] = Vec(d0_d.load()).shuffle(Vec(d1_d.load()), list(range(8)))

                    s0_p = fx.make_view(
                        dsp_lds_ptr + (4096 + h_off_dsp + r0_base * 64 + (col_k ^ swz_dsp_tr0)), tr_layout
                    )
                    d0_p = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_p, d0_p)
                    s1_p = fx.make_view(
                        dsp_lds_ptr + (4096 + h_off_dsp + r1_base * 64 + (col_k ^ swz_dsp_tr1)), tr_layout
                    )
                    d1_p = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_p, d1_p)
                    p1[kb] = Vec(d0_p.load()).shuffle(Vec(d1_p.load()), list(range(8)))
                s0_dr = fx.make_view(
                    dsp_lds_ptr + (h_off_dsp + r0_base * 64 + (col_kr ^ swz_dsp_tr0)), tr_layout
                )
                d0_dr = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s0_dr, d0_dr)
                s1_dr = fx.make_view(
                    dsp_lds_ptr + (h_off_dsp + r1_base * 64 + (col_kr ^ swz_dsp_tr1)), tr_layout
                )
                d1_dr = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s1_dr, d1_dr)
                ds1_rope = Vec(d0_dr.load()).shuffle(Vec(d1_dr.load()), list(range(8)))

                q_s0 = fx.make_view(q_lds_ptr + (r0_base * D_V + (col0 ^ swz0) + h_off), tr_layout)
                q_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, q_s0, q_d0)
                q_s1 = fx.make_view(q_lds_ptr + (r1_base * D_V + (col0 ^ swz1) + h_off), tr_layout)
                q_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, q_s1, q_d1)
                q_cur = Vec(q_d0.load()).shuffle(Vec(q_d1.load()), list(range(8)))

                for d_blk in range_constexpr(4):
                    col_raw = wave * 64 + d_blk * 16 + tr_c_lane
                    do_s0 = fx.make_view(do_lds_ptr + (r0_base * D_V + (col_raw ^ swz0) + h_off), tr_layout)
                    do_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, do_s0, do_d0)
                    do_s1 = fx.make_view(do_lds_ptr + (r1_base * D_V + (col_raw ^ swz1) + h_off), tr_layout)
                    do_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, do_s1, do_d1)
                    do_cur = Vec(do_d0.load()).shuffle(Vec(do_d1.load()), list(range(8)))
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [q_cur, ds1[kb], dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        col_n = wave * 64 + (d_blk + 1) * 16 + tr_c_lane
                        qn_s0 = fx.make_view(q_lds_ptr + (r0_base * D_V + (col_n ^ swz0) + h_off), tr_layout)
                        qn_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, qn_s0, qn_d0)
                        qn_s1 = fx.make_view(q_lds_ptr + (r1_base * D_V + (col_n ^ swz1) + h_off), tr_layout)
                        qn_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, qn_s1, qn_d1)
                        q_nxt = Vec(qn_d0.load()).shuffle(Vec(qn_d1.load()), list(range(8)))
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [do_cur, p1[kb], dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        q_cur = q_nxt
                for d_blk in range_constexpr(2):
                    dkv_rope_acc[d_blk] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [q_rope_reg[1][d_blk], ds1_rope, dkv_rope_acc[d_blk]]
                        )
                    )
                rocdl.sched_barrier(0)

                # Epilogue: the mfma is issued as C[dim, slot] = Q^T dS (operands swapped), so lane l holds
                # four consecutive dims 4*lane_grp+e of the slot lane_row. Stage [16 slot][64 dim] in LDS with
                # one 8-byte store per accumulator and read back 8 contiguous dims of a slot per lane.
                if full_t:
                    for kb in range_constexpr(4):
                        for d_blk in range_constexpr(4):
                            v = dkv_acc[kb][d_blk]
                            epi_col = (d_blk * 16 + 4 * lane_grp) ^ ((lane_row & 7) * 8)
                            fx.ptr_store(
                                Vec.from_elements(
                                    [
                                        v[0].to(fx.BFloat16),
                                        v[1].to(fx.BFloat16),
                                        v[2].to(fx.BFloat16),
                                        v[3].to(fx.BFloat16),
                                    ],
                                    fx.BFloat16,
                                ),
                                wave_epi + (lane_row * 64 + epi_col),
                            )
                        # No sched_barrier around the staging round trip: the store/load pair is
                        # already ordered by the compiler's dependence analysis and its lgkmcnt, and
                        # the barrier only stopped one phase's reads/stores overlapping the next.
                        v8s = [None, None]
                        for rh in range_constexpr(2):
                            k_local = rh * 8 + epi_r_in_8
                            epi_c_swz = epi_c_in_64 ^ ((k_local & 7) * 8)
                            v8s[rh] = fx.ptr_load(wave_epi + (k_local * 64 + epi_c_swz), result_type=v8bf_ty)
                        for rh in range_constexpr(2):
                            k_slot = k_base + kb * 16 + rh * 8 + epi_r_in_8
                            fx.generic_store(
                                inope_tok + fx.Int64(k_slot * D_V + wave * 64 + epi_c_in_64),
                                v8s[rh],
                                nontemporal=True,
                            )
                    for d_blk in range_constexpr(2):
                        v = dkv_rope_acc[d_blk]
                        epi_col_r = (d_blk * 16 + 4 * lane_grp) ^ ((lane_row & 3) * 8)
                        fx.ptr_store(
                            Vec.from_elements(
                                [
                                    v[0].to(fx.BFloat16),
                                    v[1].to(fx.BFloat16),
                                    v[2].to(fx.BFloat16),
                                    v[3].to(fx.BFloat16),
                                ],
                                fx.BFloat16,
                            ),
                            wave_epi + (lane_row * 32 + epi_col_r),
                        )
                    c_swz_r = epi_c_in_32 ^ ((epi_r_in_16 & 3) * 8)
                    v8_r = fx.ptr_load(wave_epi + (epi_r_in_16 * 32 + c_swz_r), result_type=v8bf_ty)
                    k_slot_r = k_base + kb_r * 16 + epi_r_in_16
                    fx.generic_store(
                        irope_tok + fx.Int64(k_slot_r * D_ROPE + dh_r * 32 + epi_c_in_32),
                        v8_r,
                        nontemporal=True,
                    )
                else:
                    for kb in range_constexpr(4):
                        for d_blk in range_constexpr(4):
                            v = dkv_acc[kb][d_blk]
                            epi_col = (d_blk * 16 + 4 * lane_grp) ^ ((lane_row & 7) * 8)
                            fx.ptr_store(
                                Vec.from_elements(
                                    [
                                        v[0].to(fx.BFloat16),
                                        v[1].to(fx.BFloat16),
                                        v[2].to(fx.BFloat16),
                                        v[3].to(fx.BFloat16),
                                    ],
                                    fx.BFloat16,
                                ),
                                wave_epi + (lane_row * 64 + epi_col),
                            )
                        for rh in range_constexpr(2):
                            k_local = rh * 8 + epi_r_in_8
                            epi_c_swz = epi_c_in_64 ^ ((k_local & 7) * 8)
                            v8 = fx.ptr_load(wave_epi + (k_local * 64 + epi_c_swz), result_type=v8bf_ty)
                            k_slot = k_base + kb * 16 + k_local
                            if k_slot < K_len:
                                fx.generic_store(
                                    inope_tok + fx.Int64(k_slot * D_V + wave * 64 + epi_c_in_64),
                                    v8,
                                    nontemporal=True,
                                )
                    for d_blk in range_constexpr(2):
                        v = dkv_rope_acc[d_blk]
                        epi_col_r = (d_blk * 16 + 4 * lane_grp) ^ ((lane_row & 3) * 8)
                        fx.ptr_store(
                            Vec.from_elements(
                                [
                                    v[0].to(fx.BFloat16),
                                    v[1].to(fx.BFloat16),
                                    v[2].to(fx.BFloat16),
                                    v[3].to(fx.BFloat16),
                                ],
                                fx.BFloat16,
                            ),
                            wave_epi + (lane_row * 32 + epi_col_r),
                        )
                    c_swz_r = epi_c_in_32 ^ ((epi_r_in_16 & 3) * 8)
                    v8_r = fx.ptr_load(wave_epi + (epi_r_in_16 * 32 + c_swz_r), result_type=v8bf_ty)
                    k_slot_r = k_base + kb_r * 16 + epi_r_in_16
                    if k_slot_r < K_len:
                        fx.generic_store(
                            irope_tok + fx.Int64(k_slot_r * D_ROPE + dh_r * 32 + epi_c_in_32),
                            v8_r,
                            nontemporal=True,
                        )

                gpu.barrier()
            else:
                if next_kt < kt_hi:
                    nvm = fx.Int64(-1)
                    if need_topk:
                        nk_val = fx.Int32(-1)
                        if next_base + lane < K_len:
                            nk_val = fx.ptr_load(topk_tok + fx.Int64(next_base + lane))
                        nvm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(nk_val >= 0).ir_value()))
                    if nvm != fx.Int64(0):
                        noff = fx.Int64(next_kt) * 4096 + tid8
                        ndsv = fx.generic_load(ds_tok + noff, dtype=fx.BFloat16, count=8, nontemporal=True)
                        npv = fx.generic_load(p_tok + noff, dtype=fx.BFloat16, count=8, nontemporal=True)

            _dkv_end = yield [nvm, ndsv, npv]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _prep_i16_key_kernel(
        TopK: fx.Tensor,
        Key16: fx.Tensor,
        N_total: fx.Int32,
        bias: fx.Int32,
        clamp_zero: fx.Int32,
    ):
        idx = (fx.Int32(gpu.block_idx.x) * 256 + fx.Int32(gpu.thread_idx.x)) * 8
        if idx + 8 <= N_total:
            # 8 keys per thread as two 16 B loads and one 16 B store (was two 8 B stores): the kernel
            # ran at 2.96 TB/s of the card's 6.4, and the narrow store was half of its bytes.
            elems = []
            for h in range_constexpr(2):
                v = fx.generic_load(
                    fx.get_iter(TopK) + fx.Int64(idx + 4 * h), dtype=fx.Int32, count=4, nontemporal=True
                )
                for i in range_constexpr(4):
                    x = v[i]
                    if clamp_zero != 0:
                        x = (x < 0).select(fx.Int32(0), x)
                    elems.append((x - bias).to(fx.Int16))
            fx.ptr_store(Vec.from_elements(elems, fx.Int16), fx.get_iter(Key16) + fx.Int64(idx))
        else:
            for i in range_constexpr(8):
                j = idx + i
                if j < N_total:
                    x = fx.ptr_load(fx.get_iter(TopK) + fx.Int64(j))
                    if clamp_zero != 0:
                        x = (x < 0).select(fx.Int32(0), x)
                    fx.ptr_store((x - bias).to(fx.Int16), fx.get_iter(Key16) + fx.Int64(j))

    def _make_gather_kernel(use_i16_sv: bool, clamp_zero: bool, rev_bid: bool = True):
        @flyc.kernel(known_block_size=[64, 1, 1])
        def _dkv_segmented_gather_kernel(
            Interm_nope: fx.Tensor,
            Interm_rope: fx.Tensor,
            SortedKV: fx.Tensor,
            InvData: fx.Tensor,
            TopK_flat: fx.Tensor,
            dKV_f32: fx.Tensor,
            N_total: fx.Int32,
            g_tile: fx.Int32,
            n_blocks: fx.Int32,
            is_first_chunk: fx.Int32,
            kv_bias: fx.Int32,
        ):
            """Sum the interm rows of each kv row, in the order of the sorted indices, into the fp32 dKV."""
            v4f_ty = Vec.make_type(4, fx.Float32)

            bid = (
                (n_blocks - 1 - fx.Int32(gpu.block_idx.x))
                if const_expr(rev_bid)
                else fx.Int32(gpu.block_idx.x)
            )
            lane = fx.Int32(gpu.thread_idx.x)

            start = bid * g_tile
            end = start + g_tile
            if end > N_total:
                end = N_total

            if start < end:
                sv_base = fx.get_iter(SortedKV)
                id_base = fx.get_iter(InvData)
                tk_base = fx.get_iter(TopK_flat)
                inope_base = fx.get_iter(Interm_nope)
                irope_base = fx.get_iter(Interm_rope)
                dkv_base = fx.get_iter(dKV_f32)

                def load_kv(idx_i32):
                    v = fx.ptr_load(sv_base + fx.Int64(idx_i32))
                    if const_expr(use_i16_sv):
                        return v.to(fx.Int32) + kv_bias
                    else:
                        return v

                def rope_add(rr_in, idx_pair):
                    # The 64 rope dims on the 64 lanes: one coalesced 2 B load per lane per pair, one
                    # accumulator instead of eight on 8 lanes (frees 7 VGPRs per thread).
                    rv = fx.generic_load(
                        irope_base + fx.Int64(idx_pair) * D_ROPE + fx.Int64(lane),
                        dtype=fx.BFloat16,
                        count=1,
                        nontemporal=True,
                    )
                    return rr_in + rv.to(fx.Float32)

                last_kv = load_kv(end - 1)
                if last_kv >= 0:
                    prev_kv = fx.Int32(-1)
                    if start > 0:
                        prev_kv = load_kv(start - 1)
                    next_kv = fx.Int32(-1)
                    if end < N_total:
                        next_kv = load_kv(end)

                    zero_f = fx.Float32(0.0)
                    d_off = fx.Int64(lane * 8)
                    dkv_off_r = fx.Int64(D_V + lane)

                    pos = start
                    cur_kv = fx.Int32(-1)
                    a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                    a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f
                    rr = zero_f

                    while pos < end:
                        kv0 = load_kv(pos)
                        if kv0 < 0:
                            pos = pos + 1
                        else:
                            if kv0 != cur_kv:
                                if cur_kv >= 0:
                                    row_base = dkv_base + fx.Int64(cur_kv) * D_QK
                                    row_ptr = row_base + d_off
                                    is_boundary = (cur_kv == prev_kv) | (cur_kv == next_kv)
                                    if is_boundary:
                                        fx.llvm.atomic_add(row_ptr + 0, a0, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 1, a1, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 2, a2, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 3, a3, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 4, a4, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 5, a5, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 6, a6, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 7, a7, syncscope="agent")
                                        fx.llvm.atomic_add(row_base + dkv_off_r, rr, syncscope="agent")
                                    else:
                                        if is_first_chunk != 0:
                                            fx.ptr_store(
                                                Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr
                                            )
                                            fx.ptr_store(
                                                Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4
                                            )
                                            fx.ptr_store(rr, row_base + dkv_off_r)
                                        else:
                                            old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                                            old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                                            fx.ptr_store(
                                                Vec.from_elements(
                                                    [old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3],
                                                    fx.Float32,
                                                ),
                                                row_ptr,
                                            )
                                            fx.ptr_store(
                                                Vec.from_elements(
                                                    [old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7],
                                                    fx.Float32,
                                                ),
                                                row_ptr + 4,
                                            )
                                            fx.ptr_store(
                                                fx.ptr_load(row_base + dkv_off_r) + rr, row_base + dkv_off_r
                                            )
                                cur_kv = kv0
                                a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                                a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f
                                rr = zero_f

                            do_cz = fx.Int32(0)
                            if const_expr(clamp_zero):
                                if cur_kv == 0:
                                    do_cz = fx.Int32(1)
                            if do_cz != 0:
                                can64_skip = fx.Int32(0)
                                if pos + 64 <= end:
                                    if load_kv(pos + 63) == 0:
                                        s_p = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                        is_v = fx.ptr_load(tk_base + fx.Int64(s_p)) >= 0
                                        vm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(is_v).ir_value()))
                                        if vm == fx.Int64(0):
                                            can64_skip = fx.Int32(1)
                                if can64_skip != 0:
                                    pos = pos + 64
                                else:
                                    s0 = fx.ptr_load(id_base + fx.Int64(pos))
                                    if fx.ptr_load(tk_base + fx.Int64(s0)) >= 0:
                                        v0 = fx.generic_load(
                                            inope_base + fx.Int64(s0) * D_V + d_off,
                                            dtype=fx.BFloat16,
                                            count=8,
                                            nontemporal=True,
                                        )
                                        a0 = a0 + v0[0].to(fx.Float32)
                                        a1 = a1 + v0[1].to(fx.Float32)
                                        a2 = a2 + v0[2].to(fx.Float32)
                                        a3 = a3 + v0[3].to(fx.Float32)
                                        a4 = a4 + v0[4].to(fx.Float32)
                                        a5 = a5 + v0[5].to(fx.Float32)
                                        a6 = a6 + v0[6].to(fx.Float32)
                                        a7 = a7 + v0[7].to(fx.Float32)
                                        rr = rope_add(rr, s0)
                                    pos = pos + 1
                            else:
                                can8 = fx.Int32(0)
                                if pos + 16 <= end:
                                    if load_kv(pos + 15) == cur_kv:
                                        can8 = fx.Int32(1)
                                if can8 != 0:
                                    s_lane = fx.Int32(0)
                                    if lane < 16:
                                        s_lane = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                    ss = [
                                        fx.Int32(rocdl.readlane(T.i32, s_lane, u))
                                        for u in range_constexpr(16)
                                    ]
                                    rs = [
                                        fx.generic_load(
                                            inope_base + fx.Int64(ss[u]) * D_V + d_off,
                                            dtype=fx.BFloat16,
                                            count=8,
                                            nontemporal=True,
                                        )
                                        for u in range_constexpr(16)
                                    ]
                                    rocdl.sched_barrier(0)
                                    for u in range_constexpr(16):
                                        rr = rope_add(rr, ss[u])
                                    for u in range_constexpr(16):
                                        a0 = a0 + rs[u][0].to(fx.Float32)
                                        a1 = a1 + rs[u][1].to(fx.Float32)
                                        a2 = a2 + rs[u][2].to(fx.Float32)
                                        a3 = a3 + rs[u][3].to(fx.Float32)
                                        a4 = a4 + rs[u][4].to(fx.Float32)
                                        a5 = a5 + rs[u][5].to(fx.Float32)
                                        a6 = a6 + rs[u][6].to(fx.Float32)
                                        a7 = a7 + rs[u][7].to(fx.Float32)
                                    pos = pos + 16
                                else:
                                    can4 = fx.Int32(0)
                                    if pos + 4 <= end:
                                        if load_kv(pos + 3) == cur_kv:
                                            can4 = fx.Int32(1)
                                    if can4 != 0:
                                        s_lane = fx.Int32(0)
                                        if lane < 4:
                                            s_lane = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                        ss = [
                                            fx.Int32(rocdl.readlane(T.i32, s_lane, u))
                                            for u in range_constexpr(4)
                                        ]
                                        rs = [
                                            fx.generic_load(
                                                inope_base + fx.Int64(ss[u]) * D_V + d_off,
                                                dtype=fx.BFloat16,
                                                count=8,
                                                nontemporal=True,
                                            )
                                            for u in range_constexpr(4)
                                        ]
                                        for u in range_constexpr(4):
                                            rr = rope_add(rr, ss[u])
                                        for u in range_constexpr(4):
                                            a0 = a0 + rs[u][0].to(fx.Float32)
                                            a1 = a1 + rs[u][1].to(fx.Float32)
                                            a2 = a2 + rs[u][2].to(fx.Float32)
                                            a3 = a3 + rs[u][3].to(fx.Float32)
                                            a4 = a4 + rs[u][4].to(fx.Float32)
                                            a5 = a5 + rs[u][5].to(fx.Float32)
                                            a6 = a6 + rs[u][6].to(fx.Float32)
                                            a7 = a7 + rs[u][7].to(fx.Float32)
                                        pos = pos + 4
                                    else:
                                        s0 = fx.ptr_load(id_base + fx.Int64(pos))
                                        v0 = fx.generic_load(
                                            inope_base + fx.Int64(s0) * D_V + d_off,
                                            dtype=fx.BFloat16,
                                            count=8,
                                            nontemporal=True,
                                        )
                                        a0 = a0 + v0[0].to(fx.Float32)
                                        a1 = a1 + v0[1].to(fx.Float32)
                                        a2 = a2 + v0[2].to(fx.Float32)
                                        a3 = a3 + v0[3].to(fx.Float32)
                                        a4 = a4 + v0[4].to(fx.Float32)
                                        a5 = a5 + v0[5].to(fx.Float32)
                                        a6 = a6 + v0[6].to(fx.Float32)
                                        a7 = a7 + v0[7].to(fx.Float32)
                                        rr = rope_add(rr, s0)
                                        pos = pos + 1

                    if cur_kv >= 0:
                        row_base = dkv_base + fx.Int64(cur_kv) * D_QK
                        row_ptr = row_base + d_off
                        is_boundary = (cur_kv == prev_kv) | (cur_kv == next_kv)
                        if is_boundary:
                            fx.llvm.atomic_add(row_ptr + 0, a0, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 1, a1, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 2, a2, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 3, a3, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 4, a4, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 5, a5, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 6, a6, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 7, a7, syncscope="agent")
                            fx.llvm.atomic_add(row_base + dkv_off_r, rr, syncscope="agent")
                        else:
                            if is_first_chunk != 0:
                                fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr)
                                fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4)
                                fx.ptr_store(rr, row_base + dkv_off_r)
                            else:
                                old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                                old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                                fx.ptr_store(
                                    Vec.from_elements(
                                        [old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3], fx.Float32
                                    ),
                                    row_ptr,
                                )
                                fx.ptr_store(
                                    Vec.from_elements(
                                        [old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7], fx.Float32
                                    ),
                                    row_ptr + 4,
                                )
                                fx.ptr_store(fx.ptr_load(row_base + dkv_off_r) + rr, row_base + dkv_off_r)

        @flyc.jit
        def _launch_g(
            Interm_nope: fx.Tensor,
            Interm_rope: fx.Tensor,
            SortedKV: fx.Tensor,
            InvData: fx.Tensor,
            TopK_flat: fx.Tensor,
            dKV_f32: fx.Tensor,
            N_total: fx.Int32,
            g_tile: fx.Int32,
            is_first_chunk: fx.Int32,
            kv_bias: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            n_blocks = (N_total + g_tile - 1) // g_tile
            _dkv_segmented_gather_kernel(
                Interm_nope,
                Interm_rope,
                SortedKV,
                InvData,
                TopK_flat,
                dKV_f32,
                N_total,
                g_tile,
                n_blocks,
                is_first_chunk,
                kv_bias,
            ).launch(grid=(n_blocks, 1, 1), block=(64, 1, 1), stream=stream)

        return _launch_g

    launch_gather_i16 = _make_gather_kernel(use_i16_sv=True, clamp_zero=False, rev_bid=True)
    launch_gather_i16_cz = _make_gather_kernel(use_i16_sv=True, clamp_zero=True, rev_bid=True)
    launch_gather_i32 = _make_gather_kernel(use_i16_sv=False, clamp_zero=False, rev_bid=True)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dkv_cast_zero_rope_kernel(
        dKV_f32: fx.Tensor,
        dKV_out: fx.Tensor,
    ):
        v2f_ty = Vec.make_type(2, fx.Float32)
        row = fx.Int64(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        src_base = fx.get_iter(dKV_f32) + row * D_QK
        dst_base = fx.get_iter(dKV_out) + row * D_QK
        vf = fx.ptr_load(src_base + fx.Int64(tid * 2), result_type=v2f_ty)
        vbf = Vec.from_elements([vf[0].to(fx.BFloat16), vf[1].to(fx.BFloat16)], fx.BFloat16)
        fx.ptr_store(vbf, dst_base + fx.Int64(tid * 2))
        if tid < (D_ROPE // 2):
            vfr = fx.ptr_load(src_base + fx.Int64(D_V + tid * 2), result_type=v2f_ty)
            vbfr = Vec.from_elements([vfr[0].to(fx.BFloat16), vfr[1].to(fx.BFloat16)], fx.BFloat16)
            fx.ptr_store(vbfr, dst_base + fx.Int64(D_V + tid * 2))

    @flyc.jit
    def launch_dkv(
        Q: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Interm_nope: fx.Tensor,
        Interm_rope: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        # 256 = the CU count; the leftover tokens after the last whole wave are split _TAIL_SPLIT ways by
        # k-tile so the tail CTAs are quarter-length and backfill the ragged wave instead of leaving CUs idle.
        # It only pays when the leftovers are a small fraction of the chunk (each split token stages Q/dO once
        # per extra CTA), so it is gated on t_chunk >= 4096.  The first chunk is left alone as well: its CTAs
        # are the tokens with the fewest valid slots and the reverse token order already schedules those
        # (cheapest) CTAs last, so it has no ragged wave to fill.
        n_main = ((t_start == 0) | (t_chunk < 4096)).select(t_chunk, (t_chunk // 256) * 256)
        n_tail = t_chunk - n_main
        _bwd_dkv_interm_kernel(
            Q, dO, TopK, dS_in, P_in, Interm_nope, Interm_rope, t_start, t_chunk, K_len, n_main
        ).launch(grid=(n_main + n_tail * _TAIL_SPLIT, 1, 1), block=(512, 1, 1), stream=stream)

    @flyc.jit
    def launch_prep_i16(
        TopK: fx.Tensor,
        Key16: fx.Tensor,
        N_total: fx.Int32,
        bias: fx.Int32,
        clamp_zero: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        n_blocks = (N_total + 2047) // 2048
        _prep_i16_key_kernel(TopK, Key16, N_total, bias, clamp_zero).launch(
            grid=(n_blocks, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_cast(
        dKV_f32: fx.Tensor,
        dKV_out: fx.Tensor,
        num_kv: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dkv_cast_zero_rope_kernel(dKV_f32, dKV_out).launch(
            grid=(num_kv, 1, 1), block=(256, 1, 1), stream=stream
        )

    return (
        launch_dkv,
        launch_prep_i16,
        launch_gather_i16,
        launch_gather_i16_cz,
        launch_gather_i32,
        launch_cast,
    )
