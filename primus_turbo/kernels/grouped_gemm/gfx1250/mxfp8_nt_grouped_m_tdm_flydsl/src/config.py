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

"""Launch configurations of the mainloop in ``kernel.py``: the static pick per shape class. Measured on MI455X
at the shapes of the models named below; no runtime autotune."""

from typing import NamedTuple


class MXGemmConfig(NamedTuple):
    """One kernel instance: a ``tile_m x tile_n`` block per workgroup of 2x2 waves, ``num_buffers`` LDS slots of
    ``kpair`` 128-wide K steps each, and a ``cluster_m x cluster_n`` workgroup cluster that multicasts the shared A
    (along N) and B (along M) tiles (1x1: none). ``persist``: persistent workgroups, which load the next tile during the
    stores; it needs 2 slots of kpair 2, ``epi_priv`` or ``SCHED_P384`` (else the call raises), and
    a call with fp32 out runs non-persistent.
    ``epi_priv`` (persistent, into bf16; 2 to 4 slots of kpair 1): each wave stages its C rows in private 16-row
    blocks past the slots and stores whole rows from there, without a workgroup barrier, while the next tile's loads
    fill the slots.
    ``refill_next`` (with ``epi_priv``): the refills past a tile's last K step load the next tile's first K steps, so
    the slot ring keeps turning across tiles. ``sched``: ``SCHED_*`` bits (scheduling only: the same results)."""

    tile_m: int = 256
    tile_n: int = 256
    num_buffers: int = 2
    kpair: int = 2
    cluster_m: int = 2
    cluster_n: int = 2
    persist: bool = False
    epi_priv: bool = False
    refill_next: bool = False
    sched: int = 0


# ``MXGemmConfig.sched``: bits that move the loads, waits, barriers and stores of ``_launch_gemm_mxfp8``, never
# what it computes: a config's results are bitwise the same with or without them.
# (tile_n 384, non-persistent) a tile of <= tile_m / 2 rows runs on the 4 waves in a row of 1 x 4, not on the 2 x 2
# grid, whose second wave row would have no valid row
SCHED_HALF_GRID = 1 << 2
# (tile_n 384) non-persistent bf16 out without beta = 1: the C tile goes out of the LDS by TDM stores (staged in three
# 128-column blocks), no read-backs and buffer stores
SCHED_EPI_TDM = 1 << 5
SCHED_STATIC_SLOTS = 1 << 7  # epi_priv without refill_next (tiles start at slot 0): static read addresses
SCHED_RING_SYNC = 1 << 8  # refill_next in clusters: meet at the drain start, multicast refills in step
SCHED_IDLE_DEAD_WAVES = 1 << 9  # a wave with no valid row runs the loads and barriers only
SCHED_SPLIT_STEP = 1 << 10  # a K step of three A groups x two B halves: fewer live fragments
SCHED_IDLE_DEAD_HALVES = 1 << 11  # (with SCHED_IDLE_DEAD_WAVES) also a wave's dead second m half
# clusters along M (persistent, or non-persistent with SCHED_GRID_SPANS): B multicast among the cluster's
# workgroups whose m tiles are one expert's (a run of them), not only when all of them are
SCHED_B_SPANS = 1 << 12
# (with SCHED_B_SPANS) the clusters take each expert's whole groups of cluster_m m tiles first, then the experts'
# remaining m tiles packed in order (a permutation of the tiles)
SCHED_EXPERT_GROUPS = 1 << 13
# (with SCHED_B_SPANS) non-persistent clusters along M: the grid's cluster rows take the m tiles as the
# persistent clusters do (B multicast within each expert's run; SCHED_EXPERT_GROUPS: the whole groups first)
SCHED_GRID_SPANS = 1 << 23
SCHED_N_FIRST = 1 << 24  # persistent: a cluster row's tiles along N are consecutive cluster tiles
SCHED_PROLOGUE_CLUSTER = 1 << 27  # clusters: the prologue meets the cluster instead of the workgroup
# non-persistent: a tile with steady revolutions runs the first one out of the loop, its first K step writing C (no
# zeroing of the accumulators between the prologue's loads and the first WMMA)
SCHED_NP_FIRST_SETS_C = 1 << 30
# (SCHED_P384) the third slot's loads early: its scales with the next tile's first slots at the write-back's start, its
# A / B past an extra barrier after the second quadrant of the tile's first K step (once every wave's write-back stores
# over them are done), not past that step's own barrier
SCHED_SLOT3_EARLY = 1 << 34
# (SCHED_P384, with SCHED_SB_GROUPS) the next K step's B fragment 0 and B scale VGPR 0 read 4 WMMAs earlier, in A0
# fragment 3's place, in a revolution's K steps but its last: the next step's first WMMA waits for no later read
SCHED_B0_EARLY = 1 << 36
# (SCHED_P384) the B-split step's slot-free signal 8 WMMAs ahead of the barrier wait instead of 4, right past the
# step's last LDS read
SCHED_B384_EARLY_SIGNAL = 1 << 39
# SCHED_MODE.DISABLE_XDL_ARB_STALL from the first tile on: a wave issues on past its WMMAs in flight instead of
# stalling until each has executed
SCHED_NO_XDL_ARB_STALL = 1 << 40
# (persist, 256 x 384, 3 slots of kpair 1, bf16 out, <= 32 experts, K steps a multiple of 3) persistent
# workgroups whose C write-back overlaps the next tile's first two K steps: the next tile's first slot and its second
# slot's A / scales load at the write-back's start, the C tile leaves the LDS by TDM stores in four rounds of 32 rows a
# wave, the second slot's B loads once the first round is read, the third slot past the next tile's first K step
# (SCHED_SB_GROUPS applies to its K steps and SCHED_NO_XDL_ARB_STALL at its entry; SCHED_HALF_GRID does not apply)
SCHED_P384 = 1 << 44
# WMMA operand-reuse hints: a WMMA whose next one in the quadrant reads the same B (A) fragment sets matrix_a_reuse
# (matrix_b_reuse: the WMMA's operands are B, A), so that one takes the operand from the matrix core, not its 16 VGPRs
SCHED_MMA_REUSE = 1 << 46
# (tile_n 384, the B-split step) the B scale VGPRs double-buffered (up to 4 live, not 2): B1's / B2's two come with that
# group's first fragment and the next step's SB0 with B0's seed group, so no B scale read stands alone between WMMAs
SCHED_SB_GROUPS = 1 << 51
# (with SCHED_SB_GROUPS) B0's second scale VGPR comes with the seeds too: the step's first reads no longer write a
# register the step before read last (at the loop's head LLVM waits for the whole pipe before such a read)
SCHED_SB1_SEED = 1 << 52
# (SCHED_P384) the steady loop's first K step passes A0's first scale VGPR through an empty asm ahead of its first read
# group, so LLVM's wait insertion (expert scheduling mode) puts the loop's whole-pipe wait there in every pass, not
# 20 WMMAs on, where its first pass (over the zero-init path only) placed it
SCHED_HEAD_TIE = 1 << 54
# (SCHED_P384, with SCHED_SLOT3_EARLY) the steady loop's first revolution out of the loop, the tile's first K step
# writing C (no zeroing of the accumulators)
SCHED_P384_FIRST_SETS_C = 1 << 57
# (SCHED_P384, with SCHED_MMA_REUSE) the B-split step's quadrants run every second B fragment's column of WMMAs
# backwards along A, so each WMMA's next one shares an operand and takes its reuse hint
SCHED_P384_SNAKE = 1 << 58
# (SCHED_P384) the write-back's four rounds pipelined: round r + 1 is staged before round r's TDM store waits for its
# staging (DScnt retires in order), so a round's LDS writes overlap the next round's conversions
SCHED_SEAM_PIPE = 1 << 60
# (with SCHED_SEAM_PIPE and SCHED_SLOT3_EARLY) the decode of the tile after next inside the write-back, past round 2's
# store (its table loads go out at the write-back's start), not after it with the matrix pipe idle
SCHED_SEAM_DECODE = 1 << 61

C = MXGemmConfig
# Muse Spark's experts with K = 4096: fc1 fwd (8192, 4096) and fc2 fwd / dgrad (4096, 4096). 2 x 2 clusters
# are 5-7 % faster than 2 x 4 at 512 rows per expert and ~2 % at 1024 under uniform routing (within -3 % .. +4 % under
# skewed routing); fc1 dgrad (K = 8192) keeps 2 x 4, where 2 x 2 is 1-12 % slower.
_C22 = frozenset({(8192, 4096), (4096, 4096)})


def _or(c, bits):
    return c._replace(sched=c.sched | bits)


# Routed experts with a measured config: (N, K) with b [G, N, K], keyed by rows = m_out // G -> [(row bound, config),
# ...], the first bound at or above the call's rows (no bound above them: the rule's pick), for any expert count G up to
# the key's ``_MAX_EXPERTS`` (the configs follow the rows per expert, not G). The row copies put m_out up to 32 rows per
# expert above the routed rows.
_ANY_ROWS = 1 << 30
# Kimi K3.1 Pro: fc1 (6144, 3584), fc2 (3584, 3072); measured at 224 local experts (896 at EP 4), 293 / 585 /
# 1170 rows per expert at micro-batch 1 / 2 / 4. The experts' m tiles are few and the mainloop is bound by its
# tile loads, so:
# - tile heights that waste fewer rows past each expert's end: two 192-row tiles for 293 rows, two 320-row tiles
#   for 585, four for 1170 (the 320-row K step reads three A groups x two B halves to stay within the registers);
# - persistent workgroups in 2 x 4 clusters (B multicast within an expert): a tile's expert decode and first
#   loads overlap the previous tile's epilogue;
# - epi_priv + refill_next: the write-back needs no workgroup barrier and the slot ring keeps loading across the
#   tile boundary, with the cluster in step at the drain (SCHED_RING_SYNC);
# - 1170 rows in clusters of 4 along M (B multicast to an expert's 4 m tiles: a tile loads 144 rows of A and B a
#   K step, not 208 as in 2 x 4) that take the experts' whole groups of 4 first (SCHED_EXPERT_GROUPS), so under
#   skewed routing too most clusters hold one expert's m tiles, and the rest share B within each expert's run
#   (SCHED_B_SPANS);
# - the 585-row fc1 dgrad runs a cluster row's tiles along N together (SCHED_N_FIRST), so its A (K = 6144) comes
#   from the HBM once, not once per pass of the clusters over the card.
# Above 1536 rows per expert, fc1 dgrad and fc2 fwd / dgrad keep the rule's pick.
_RING = dict(persist=True, epi_priv=True, refill_next=True)
_R192 = C(
    192, 256, 4, 1, 2, 4, **_RING, sched=SCHED_RING_SYNC | SCHED_IDLE_DEAD_WAVES | SCHED_IDLE_DEAD_HALVES
)
_R320 = C(320, 256, 3, 1, 2, 4, **_RING, sched=SCHED_SPLIT_STEP | SCHED_RING_SYNC)
_R320_C18 = _R320._replace(cluster_m=1, cluster_n=8)  # 293 rows: one m tile an expert, the cluster along N
_S320 = C(320, 256, 3, 1, 2, 4, persist=True, epi_priv=True, sched=SCHED_SPLIT_STEP | SCHED_STATIC_SLOTS)
_EG = SCHED_B_SPANS | SCHED_EXPERT_GROUPS  # clusters along M on the experts' whole groups of m tiles
_R320_NF = _or(_R320, SCHED_N_FIRST)
_R320_C44 = _or(_R320._replace(cluster_m=4, cluster_n=4), _EG)
# MiniMax-M3: fc1 (6144, 6144), fc2 (6144, 3072); measured at 32 local experts, 512 / 1024 / 2048 rows per expert
# at micro-batch 1 / 2 / 4 (whole 256-row tiles). Above 3072 rows, and with more than 32 local experts (not measured
# there; SCHED_P384 runs with at most 32), the calls keep the rule's pick.
# - fwd / dgrad on 256 x 384 tiles (2 x 2 waves of 128 x 192, 3 slots of kpair 1): per FLOP a sixth fewer LDS reads
#   and global -> LDS loads than on 256 x 256; the K step streams B in three groups past the two A halves, with the
#   B scale VGPRs double-buffered (SCHED_SB_GROUPS), the WMMAs issued without the arbitration stall
#   (SCHED_NO_XDL_ARB_STALL) and, except in the 512-row fc2 dgrad, with operand-reuse hints (SCHED_MMA_REUSE);
# - from 1024 rows the tiles run in clusters of 4 along M (B multicast to an expert's 4 m tiles) that take the
#   experts' whole groups of 4 first (SCHED_EXPERT_GROUPS), so under skewed routing too most clusters hold one
#   expert's m tiles, and the rest share B within each expert's run (SCHED_B_SPANS);
# - fc1, fc2 fwd from 1024 rows and fc2 dgrad above 1536: persistent workgroups whose C write-back (192 KiB a tile,
#   bound by the stores) overlaps the next tile's first K steps (SCHED_P384), in pipelined rounds with the decode of
#   the tile after next inside (SCHED_SEAM_PIPE, SCHED_SEAM_DECODE), the third slot's loads early
#   (SCHED_SLOT3_EARLY) and the steady loop's head wait in place (SCHED_HEAD_TIE); fc1 with its first revolution out
#   of the loop (SCHED_P384_FIRST_SETS_C), at 1024 rows in the snaking WMMA order (SCHED_P384_SNAKE), fc2 fwd with
#   the next step's first B operands read early (SCHED_B0_EARLY), fc1 and fc2 dgrad at 2048 rows with the slot-free
#   signal early (SCHED_B384_EARLY_SIGNAL);
# - fc2 fwd / dgrad at 512 rows and fc2 dgrad at 1024: non-persistent, the C tile out of the LDS by TDM stores
#   (SCHED_EPI_TDM), the dgrad's first K step writing C (SCHED_NP_FIRST_SETS_C); at 512 rows a tile of <= 128 rows
#   (an expert's last under skewed routing) runs on a 1 x 4 row of waves (SCHED_HALF_GRID); at 1024 rows the grid's
#   cluster rows take the m tiles as the persistent clusters do (SCHED_GRID_SPANS).
_T384 = C(256, 384, 3, 1, 2, 4)
_T384_P = C(256, 384, 3, 1, 2, 4, persist=True, sched=SCHED_P384 | SCHED_PROLOGUE_CLUSTER)
_T384_P_C44 = _or(_T384_P._replace(cluster_m=4), _EG)
_STEP384 = SCHED_SB_GROUPS | SCHED_NO_XDL_ARB_STALL | SCHED_MMA_REUSE  # the B-split step
_SEAM = _STEP384 | SCHED_SEAM_PIPE | SCHED_SEAM_DECODE | SCHED_SLOT3_EARLY | SCHED_HEAD_TIE  # SCHED_P384's
_P384_FC1 = _SEAM | SCHED_SB1_SEED | SCHED_P384_FIRST_SETS_C
_P384_FC2 = _SEAM | SCHED_B0_EARLY
_T384_TDM = _or(_T384, SCHED_EPI_TDM | SCHED_HALF_GRID)
_T384_TDM_F = _or(_T384_TDM, SCHED_NP_FIRST_SETS_C | SCHED_SB_GROUPS | SCHED_NO_XDL_ARB_STALL)
_T384_TDM_F_C44 = _or(
    _T384._replace(cluster_m=4, cluster_n=4),
    SCHED_GRID_SPANS | _EG | SCHED_EPI_TDM | SCHED_NP_FIRST_SETS_C | _STEP384 | SCHED_SB1_SEED,
)
_TABLE: dict = {
    # Kimi K3.1 Pro: fc1 fwd
    (6144, 3584): [(384, _R192), (768, _R320), (1536, _R320_C44), (_ANY_ROWS, _S320)],
    (3584, 6144): [(384, _R320_C18), (768, _R320_NF), (1536, _R320_C44)],  # fc1 dgrad
    (3584, 3072): [(384, _R320_C18), (768, _R320), (1536, _R320_C44)],  # fc2 fwd
    (3072, 3584): [(384, _R320_C18), (768, _R320), (1536, _R320_C44)],  # fc2 dgrad
    # MiniMax-M3: fc1 fwd and dgrad
    (6144, 6144): [
        (768, _or(_T384_P, _P384_FC1)),
        (1536, _or(_T384_P_C44, _P384_FC1 | SCHED_P384_SNAKE)),
        (3072, _or(_T384_P_C44, _P384_FC1 | SCHED_B384_EARLY_SIGNAL)),
    ],
    (6144, 3072): [  # fc2 fwd
        (768, _or(_T384_TDM, _STEP384)),
        (1536, _or(_T384_P_C44, _P384_FC2)),
        (3072, _or(_T384_P_C44, _P384_FC2 | SCHED_SB1_SEED)),
    ],
    (3072, 6144): [  # fc2 dgrad
        (768, _T384_TDM_F),
        (1536, _T384_TDM_F_C44),
        (3072, _or(_T384_P_C44, _SEAM | SCHED_B384_EARLY_SIGNAL)),
    ],
}
# keys whose entries serve at most so many local experts (MiniMax-M3's: measured at 32, and SCHED_P384 runs with <= 32)
_MAX_EXPERTS = dict.fromkeys([(6144, 6144), (6144, 3072), (3072, 6144)], 32)


def _entry(N: int, K: int, bf16_out: bool, M: int, G: int) -> tuple | None:
    """``(row bound, config)`` of ``_TABLE`` for the call, or None."""
    if not G or not bf16_out or G > _MAX_EXPERTS.get((N, K), G):
        return None
    return next((e for e in _TABLE.get((N, K), ()) if M // G <= e[0]), None)


def pick_config(N: int, K: int, bf16_out: bool = True, M: int = 0, G: int = 0) -> MXGemmConfig:
    """``b [G, N, K]``, ``M`` = m_out (0 = unknown). A shape in ``_TABLE`` takes its entry when the call writes bf16, as
    the entries were measured (the row bounds are host values: no sync); else, or where the rows are past the key's last
    bound or ``G`` is above its ``_MAX_EXPERTS``, the rule: from K = 2048 the deep kpair-1 pipeline in clusters of
    2 m x 4 n tiles (B multicast inside an expert), else persistent kpair 2."""
    entry = _entry(N, K, bf16_out, M, G)
    if entry:
        return entry[1]
    if (N, K) in _C22:
        return C(256, 256, 4, 1, 2, 2)
    return C(256, 256, 4, 1, 2, 4) if K >= 2048 else C(256, 256, 2, 2, 1, 4, persist=True)


def explain(shape: dict, precision: str) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the configuration a call of ``shape`` runs into a bf16 out, and where it is from.
    The entry may still shrink it for operands it cannot read past the end of."""
    g, m, n, k = (shape[f] for f in "gmnk")
    entry = _entry(n, k, True, m, g)
    source = f"_TABLE[{(n, k)}], up to {entry[0]} rows" if entry else "rule"
    return {"rows per expert": m // g, "source": source, "config": pick_config(n, k, True, m, g)._asdict()}
