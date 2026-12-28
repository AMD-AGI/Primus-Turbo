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

"""Static configs of the gfx1250 MXFP8 GEMMs (``gemm_mxfp8_kernel``): dense per (M, N, K), the routed
experts' grouped-M and variable-K modes per shape class. Measured on MI455X at the shapes of the models named
below; no runtime autotune."""

from typing import NamedTuple

DENSE, GROUPED_M, VARIABLE_K = 0, 1, 2  # the GEMM modes
_GRID_CUS = 256  # MI455X: the CU count of pick_config's grid-fill rule


class MXGemmConfig(NamedTuple):
    """One kernel instance: a ``tile_m x tile_n`` block per workgroup of 2x2 waves, ``num_buffers`` LDS slots of
    ``kpair`` 128-wide K steps each, and a ``cluster_m x cluster_n`` workgroup cluster that multicasts the shared A
    (along N) and B (along M) tiles (1x1: none). ``persist``: persistent workgroups, which load the next tile during
    the stores (beta = 1 into bf16: the old C's first rows too); it needs 2 slots of kpair 2, ``epi_priv`` or
    ``SCHED_P384`` (else the call raises), and a call with fp32 out, or beta = 1 into partial N tiles, runs
    non-persistent.
    ``epi_priv`` (persistent routed experts into bf16 without beta = 1; 2 to 4 slots of kpair 1): each wave stages
    its C rows in private 16-row blocks past the slots and stores whole rows from there, without a workgroup
    barrier, while the next tile's loads fill the slots. ``refill_next`` (with ``epi_priv``): the refills past a
    tile's last K step load the next tile's first K steps, so the slot ring keeps turning across tiles. ``sched``:
    ``SCHED_*`` bits (scheduling only: the same results)."""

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
# (with SCHED_WG_DEFER) the plain K step's 8 scale seed reads four at a time (A's, B's) after two WMMAs instead of one
# after each of eight, so LLVM pairs them into ds_load_2addr_b32; the seed fragment groups two after each next WMMA
SCHED_SEED_PAIRS = 1 << 0
# (with SCHED_WG_DEFER, which needs it) the plain K step reads A1 during its first quadrant, past B1's reads (A1
# does not alias the step's A0), so the slot-free signal ahead of the third quadrant waits for no fragment read
SCHED_A1_IN_Q0 = 1 << 1
# (tile_n 384, non-persistent) a tile of <= tile_m / 2 rows runs on the 4 waves in a row of 1 x 4, not on the 2 x 2
# grid, whose second wave row would have no valid row
SCHED_HALF_GRID = 1 << 2
# (refill_next variable-K, with SCHED_CONST_SHAPE, SCHED_CARRY_DECODE and SCHED_TDM_STORES) a tile's epilogue decodes
# the tile after next while its first C blocks' stores retire, not the next iteration's start; the drain's refills,
# all past the tile's last K step, drop that test
SCHED_EPI_DECODE = 1 << 3
# (with SCHED_VK384, which needs it) the third slot's loads at the next tile's prologue, past its barrier: the
# write-back waits for its round-0 store only
SCHED_VK384_LATE = 1 << 4
# (tile_n 384) non-persistent bf16 out without beta = 1: the C tile goes out of the LDS by TDM stores (staged in three
# 128-column blocks), no read-backs and buffer stores
SCHED_EPI_TDM = 1 << 5
SCHED_STATIC_SLOTS = 1 << 7  # epi_priv without refill_next (tiles start at slot 0): static read addresses
SCHED_RING_SYNC = 1 << 8  # refill_next in clusters: meet at the drain start, multicast refills in step
SCHED_IDLE_DEAD_WAVES = 1 << 9  # a wave with no valid row runs the loads and barriers only
SCHED_SPLIT_STEP = 1 << 10  # a K step of three A groups x two B halves: fewer live fragments
SCHED_IDLE_DEAD_HALVES = 1 << 11  # (with SCHED_IDLE_DEAD_WAVES) also a wave's dead second m half
# grouped-M clusters along M (persistent, or non-persistent with SCHED_GRID_SPANS): B multicast among the cluster's
# workgroups whose m tiles are one expert's (a run of them), not only when all of them are
SCHED_B_SPANS = 1 << 12
# (with SCHED_B_SPANS) the clusters take each expert's whole groups of cluster_m m tiles first, then the experts'
# remaining m tiles packed in order (a permutation of the tiles)
SCHED_EXPERT_GROUPS = 1 << 13
# (with SCHED_FIRST_STEP_SETS_C) refill_next: a tile with steady revolutions runs the first one out of the loop, its
# first K step writing C (no zeroing of the accumulators)
SCHED_FIRST_REV_SETS_C = 1 << 14
SCHED_ASYNC_STORES = 1 << 16  # epi_priv variable-K: a wave's last C blocks stored asynchronously from LDS
SCHED_KEEP_STORE_REGS = 1 << 17  # (with SCHED_ASYNC_STORES) the earlier stores keep their registers
SCHED_STAGE_AHEAD = 1 << 18  # (with SCHED_ASYNC_STORES) a block is staged before the previous one goes out
SCHED_RING_NO_BARRIER = 1 << 19  # refill_next: a tile whose first K steps came on the ring skips a barrier
SCHED_DRAIN_NO_FENCE = (
    1 << 20
)  # refill_next: the last drain step leaves the next tile's loads to its prologue
SCHED_FIRST_STEP_SETS_C = 1 << 21  # refill_next: a tile without a steady loop writes C in its first K step
SCHED_CARRY_DECODE = 1 << 22  # persistent: the next tile's decode is carried into its iteration
# (with SCHED_B_SPANS) non-persistent grouped-M clusters along M: the grid's cluster rows take the m tiles as the
# persistent clusters do (B multicast within each expert's run; SCHED_EXPERT_GROUPS: the whole groups first)
SCHED_GRID_SPANS = 1 << 23
SCHED_N_FIRST = 1 << 24  # persistent grouped-M: a cluster row's tiles along N are consecutive cluster tiles
# the steady loop of every wave runs the quadrants in the even waves' order (A0B0, A0B1, A1B1, A1B0) instead of the odd
# waves reading the A half first
SCHED_ONE_ORDER = 1 << 25
SCHED_PROLOGUE_CLUSTER = 1 << 27  # clusters: the prologue meets the cluster instead of the workgroup
SCHED_NT_STORES = 1 << 28  # epi_priv: C stores with the non-temporal hint
# non-persistent: a tile with steady revolutions runs the first one out of the loop, its first K step writing C (no
# zeroing of the accumulators between the prologue's loads and the first WMMA)
SCHED_NP_FIRST_SETS_C = 1 << 30
# (with SCHED_ASYNC_STORES) a wave's last C blocks go out in one TDM store from the LDS instead of 8 asynchronous stores
# each (TENSORcnt: the next tile's first waits also cover it)
SCHED_TDM_STORES = 1 << 31
# (with SCHED_TDM_STORES, refill_next) the prologue and the first NB - 1 K steps of a tile's peeled first revolution (or
# of a drain-only tile) count the previous epilogue's TDM store as outstanding: it must be done one K step later
SCHED_TDM_COUNT = 1 << 32
# (SCHED_P384) the third slot's loads early: its scales with the next tile's first slots at the write-back's start, its
# A / B past an extra barrier after the second quadrant of the tile's first K step (once every wave's write-back stores
# over them are done), not past that step's own barrier
SCHED_SLOT3_EARLY = 1 << 34
# (SCHED_P384, with SCHED_SB_GROUPS) the next K step's B fragment 0 and B scale VGPR 0 read 4 WMMAs earlier, in A0
# fragment 3's place, in a revolution's K steps but its last: the next step's first WMMA waits for no later read
SCHED_B0_EARLY = 1 << 36
SCHED_Q1_SIGNAL = 1 << 37  # (with SCHED_WG_DEFER) the slot-free signal 4 WMMAs before Q1's end
# (SCHED_P384) the B-split step's slot-free signal 8 WMMAs ahead of the barrier wait instead of 4, right past the
# step's last LDS read
SCHED_B384_EARLY_SIGNAL = 1 << 39
# SCHED_MODE.DISABLE_XDL_ARB_STALL from the first tile on: a wave issues on past its WMMAs in flight instead of
# stalling until each has executed
SCHED_NO_XDL_ARB_STALL = 1 << 40
SCHED_MC_STD_TIMEOUT = 1 << 41  # the multicast operand loads wait out GL1's standard timeout for the cluster
# (persistent variable-K, epi_priv, <= 32 experts) the tile loop's shape terms as the call's constants: M, N and ldc
# are constexprs (the decode's divisors, the cluster count, the C addressing), every operand row stride is K, and a
# wave's operand pointer and multicast mask are picked once ahead of the tile loop: fewer SGPRs live across it
SCHED_CONST_SHAPE = 1 << 42
# (refill_next, SCHED_RING_NO_BARRIER) a tile whose first K steps came on the ring keeps the seeds the last drain step
# of the tile before read from its first slot, instead of reading them again in its prologue
SCHED_RING_SEEDS = 1 << 43
# (persist, grouped-M 256 x 384, 3 slots of kpair 1, bf16 out, <= 32 experts, K steps a multiple of 3) persistent
# workgroups whose C write-back overlaps the next tile's first two K steps: the next tile's first slot and its second
# slot's A / scales load at the write-back's start, the C tile leaves the LDS by TDM stores in four rounds of 32 rows a
# wave, the second slot's B loads once the first round is read, the third slot past the next tile's first K step
# (SCHED_SB_GROUPS applies to its K steps and SCHED_NO_XDL_ARB_STALL at its entry; SCHED_HALF_GRID does not apply)
SCHED_P384 = 1 << 44
# (persistent variable-K into bf16, 256 x 384, 3 slots of kpair 1, epi_priv, SCHED_STATIC_SLOTS, SCHED_VK384_LATE)
# SCHED_P384's LDS plan for the wgrad: the C tile leaves the LDS in four rounds of TDM stores staged over the slots
# the next tile does not need yet, while that tile's first slot and its second slot's A and scales load
SCHED_VK384 = 1 << 45
# WMMA operand-reuse hints: a WMMA whose next one in the quadrant reads the same B (A) fragment sets matrix_a_reuse
# (matrix_b_reuse: the WMMA's operands are B, A), so that one takes the operand from the matrix core, not its 16 VGPRs
SCHED_MMA_REUSE = 1 << 46
# every quadrant's fragment loads stay after the WMMAs they are placed after (a scheduling barrier around each), not
# reordered among the quadrant's matrix ops: the scheduler may otherwise read a fragment group's registers early and
# load the next K step's seeds into them late (the next step's first wait then covers 8 more LDS reads)
SCHED_PIN_LOADS = 1 << 48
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
# (with SCHED_WG_B0_SETS, SCHED_A1_IN_Q0 and SCHED_ONE_ORDER) the plain 256 x 256 K step's last quadrant takes B's
# fragment groups one after the other, each group's seed read for the next step WG_DEFER WMMAs past its last read (as
# in the B-split step)
SCHED_WG_DEFER = 1 << 56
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
# (with SCHED_WG_DEFER, which needs it) B0's last fragment group in a register set of its own per K-step parity: the
# step before reads it with the other seeds, so the step's first use of it waits for no LDS read
SCHED_WG_B0_SETS = 1 << 62

C = MXGemmConfig
# (M, N, K) -> the fastest config measured where it is not ``pick_config``'s grid-fill rule. The table holds the
# benchmark shapes only, DSv3 at T = 8192 tokens: fwd (T, N, K), dgrad (T, K, N), wgrad (N, K, T); any other token
# count takes the rule's pick. The mainloop is bound by the global -> LDS traffic, most of it A's: the deep kpair-1
# pipeline and the larger multicast clusters win on the long K.
_TABLE: dict = {
    # MLA projections
    (1536, 7168, 8192): C(256, 256, 4, 1, 2, 2),  # q_down wgrad
    (8192, 24576, 1536): C(256, 256, 2, 2, 4, 1, persist=True),  # q_up fwd (many tiles, short K: persistent)
    (8192, 576, 7168): C(256, 128, 3, 2, 1, 1),  # kv_down fwd
    (576, 7168, 8192): C(128, 256, 3, 2, 1, 4),  # kv_down wgrad
    (8192, 32768, 512): C(256, 256, 2, 2, 4, 1, persist=True),  # kv_up fwd (many tiles, short K: persistent)
    (8192, 512, 32768): C(128, 128, 4, 2, 2, 2),  # kv_up dgrad
    (32768, 512, 8192): C(256, 256, 2, 2, 2, 2),  # kv_up wgrad
    (8192, 7168, 16384): C(256, 256, 4, 1, 2, 4),  # o_proj fwd
    (8192, 16384, 7168): C(256, 256, 4, 1, 4, 4),  # o_proj dgrad
    (7168, 16384, 8192): C(256, 256, 2, 2, 4, 1),  # o_proj wgrad
    # shared expert
    (8192, 4096, 7168): C(256, 256, 4, 1, 4, 4),  # fc1 fwd
    (4096, 7168, 8192): C(256, 256, 2, 2, 2, 2),  # fc1 wgrad
    (8192, 2048, 7168): C(256, 256, 4, 1, 4, 4),  # fc2 dgrad
    (7168, 2048, 8192): C(256, 256, 4, 1, 1, 4),  # fc2 wgrad
    # shared expert at T = 2048 tokens
    (2048, 7168, 4096): C(256, 256, 2, 2, 2, 2),  # fc1 dgrad
    (2048, 2048, 7168): C(128, 128, 4, 2, 2, 2),  # fc2 dgrad
    (7168, 2048, 2048): C(256, 256, 2, 2, 4, 1),  # fc2 wgrad
}

# Muse Spark linears (N_out, K_in) at T = 4096 / 8192 tokens (micro-batch 1 / 2 at seq 4096): QKV (18432, 8192),
# attention output (8192, 8192), fc1 / fc2 latent projections (4096, 8192) / (8192, 4096). Their fwd, dgrad and
# wgrad all run fastest with the kpair-1 pipeline in 4 x 4 multicast clusters (the grid-fill rule's 2 x 2 is
# 3-10 % slower), except QKV's dgrad and wgrad at 8192 tokens, where 2 x 4 clusters are 2-5 % faster still.
_C44, _C24 = C(256, 256, 4, 1, 4, 4), C(256, 256, 4, 1, 2, 4)
for _t in (4096, 8192):
    for _n, _k in ((18432, 8192), (8192, 8192), (4096, 8192), (8192, 4096)):
        for _mnk in ((_t, _n, _k), (_t, _k, _n), (_n, _k, _t)):
            _TABLE.setdefault(_mnk, _C44)
_TABLE[(8192, 8192, 18432)] = _C24  # QKV dgrad, 8192 tokens
_TABLE[(18432, 8192, 8192)] = _C24  # QKV wgrad, 8192 tokens
_TABLE[(4096, 18432, 8192)] = _C24  # QKV fwd, 4096 tokens: 2 x 4 is 3-4 % faster (rotated A/B timing)

# beta = 1 into a bf16 out (a wgrad into main_grad), where the measured best is not ``pick_config``'s rule
_TABLE_ACC: dict = {
    (24576, 1536, 8192): C(256, 256, 2, 2, 1, 4, persist=True),  # q_up wgrad
    (7168, 16384, 8192): C(256, 256, 2, 2, 2, 2, persist=True),  # o_proj wgrad
}


def pick_config(M: int, N: int, K: int, beta1: bool = False) -> MXGemmConfig:
    """The dense config of (M, N, K): the measured one, else by grid fill: 256x256 while it gives at least ~3/4 of
    a wave (the deep kpair-1 pipeline on a long K), then 128x256, then 128x128 (two workgroups per CU). The entry
    point shrinks the cluster to what the grid divides. ``beta1`` (accumulating into a bf16 out): the old C fetched
    early wants kpair 2, so a kpair-1 pick becomes the persistent c2x2."""
    tiles = lambda tm, tn: -(-M // tm) * -(-N // tn)  # noqa: E731
    cfg = (beta1 and _TABLE_ACC.get((M, N, K))) or _TABLE.get((M, N, K))
    if cfg is None and tiles(256, 256) >= 3 * _GRID_CUS // 4:
        cfg = C(256, 256, 4, 1, 2, 2) if K >= 4096 else C()
    elif cfg is None:
        cfg = C(128, 256, 3, 2, 1, 4) if tiles(128, 256) >= 3 * _GRID_CUS // 4 else C(128, 128, 2, 2, 1, 1)
    return C(256, 256, 2, 2, 2, 2, persist=True) if beta1 and cfg.kpair == 1 else cfg


# Muse Spark's grouped-M experts with K = 4096: fc1 fwd (8192, 4096) and fc2 fwd / dgrad (4096, 4096). 2 x 2 clusters
# are 5-7 % faster than 2 x 4 at 512 rows per expert and ~2 % at 1024 under uniform routing (within -3 % .. +4 % under
# skewed routing); fc1 dgrad (K = 8192) keeps 2 x 4, where 2 x 2 is 1-12 % slower.
_GROUPED_M_C22 = frozenset({(8192, 4096), (4096, 4096)})


# Bits of the final MiniMax-M3 / Kimi K3.1 Pro configs below that the rest of this table does not use, under
# their development names (the kernel defines and documents each where it reads it). Several are specialized to
# the measured shapes (SCHED_MM31_RING4, SCHED_K24_CONST, the SCHED_KQ* bits): the kernel clears them elsewhere.
SCHED_EPI_HOLD = 1 << 29
SCHED_NP_NT_STORES = 1 << 6
SCHED_OPERAND_REUSE = 1 << 15
SCHED_XDL_LOCK = SCHED_NO_XDL_ARB_STALL
SCHED_WA_TINY = 1 << 26
SCHED_WC_LIGHT = 1 << 33
SCHED_PB_NEAR = 1 << 35
SCHED_WA_QUAD = 1 << 47
SCHED_WR_SEED = 1 << 49
SCHED_PB_DIMS__PTR = 1 << 50
SCHED_WC_ROW = 1 << 53
SCHED_PB_SYNC1 = 1 << 55
SCHED_R21F_68 = 1 << 68
SCHED_R21W_PIN = 1 << 75
SCHED_RV_SPLIT = 1 << 83
SCHED_R22C_M121 = 1 << 121
SCHED_R22C_124 = 1 << 124
SCHED_R22B_132 = 1 << 132
SCHED_R23_137 = 1 << 137
SCHED_R23_170 = 1 << 170
SCHED_K24_CONST = 1 << 196
SCHED_KQ25_MAP = 1 << 203
SCHED_KQ27_PINW = 1 << 207
SCHED_KQ31_FULL = 1 << 226
SCHED_MM31_RING4 = 1 << 242
SCHED_KQ31_WRAP5 = 1 << 273
SCHED_KQ31_ROW3 = 1 << 323
SCHED_KQ31_C0_376_28 = 1 << 376
SCHED_XA = 1 << 720
SCHED_XA_NF = 1 << 721
SCHED_XQ = 1 << 722
SCHED_XG = 1 << 723
SCHED_PL2 = 1 << 727
SCHED_PL4 = 1 << 729
SCHED_KTS = 1 << 731
SCHED_RN = 1 << 735
# (host side) compile the call with LLVM's XNACK codegen off, as Kimi K3.1 Pro's configs were measured; the
# kernel takes this bit out of the sched word before the kernel key
SCHED_XNACK_OFF_CODEGEN = 1 << 1000


def _bits(*positions):
    return sum(1 << p for p in positions)


def _or(c, bits):
    return c._replace(sched=c.sched | bits)


# Routed experts with a measured config: (GROUPED_M, N, K) with b [G, N, K], keyed by rows = m_out // G, or
# (VARIABLE_K, M, N) with out [G, M, N], keyed by rows = T // G (T: the column copies' 128-padded tokens) ->
# [(row bound, config), ...], the first bound at or above the call's rows (no bound above them: the rule's pick),
# for any expert count G up to the key's ``_MAX_EXPERTS`` (the configs follow the rows per expert, not G). The row
# copies put m_out up to 32 rows per expert above the routed rows, and T up to 127 tokens per expert.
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
#   from the HBM once, not once per pass of the clusters over the card;
# - the wgrad (3 / 5 / 10 K steps a tile at 293 / 585 / 1170 rows) overlaps most of its C write-back with the
#   next tile (SCHED_ASYNC_STORES); at 293 rows the tile's fixed costs are cut further (first K step writes C,
#   decode carried, no drain fence, non-temporal C stores); 4 x 2 / 2 x 4 clusters cut the operand traffic; at
#   585 rows and in the 1170-row fc2 wgrad the first revolution runs out of the loop, its first K step writing C (no
#   zeroing of the accumulators), and the C stores are non-temporal (written once, never read back).
# Above 1536 rows per expert, fc1 dgrad and fc2 fwd / dgrad keep the rule's pick.
_RING = dict(persist=True, epi_priv=True, refill_next=True)
_R192 = C(
    192, 256, 4, 1, 2, 4, **_RING, sched=SCHED_RING_SYNC | SCHED_IDLE_DEAD_WAVES | SCHED_IDLE_DEAD_HALVES
)
_R320 = C(320, 256, 3, 1, 2, 4, **_RING, sched=SCHED_SPLIT_STEP | SCHED_RING_SYNC)
_R320_C18 = _R320._replace(cluster_m=1, cluster_n=8)  # 293 rows: one m tile an expert, the cluster along N
_S320 = C(320, 256, 3, 1, 2, 4, persist=True, epi_priv=True, sched=SCHED_SPLIT_STEP | SCHED_STATIC_SLOTS)
_ASYNC = SCHED_ASYNC_STORES | SCHED_KEEP_STORE_REGS | SCHED_STAGE_AHEAD
_SHORT = SCHED_FIRST_STEP_SETS_C | SCHED_NT_STORES  # tiles of 3 K steps: their fixed cost
_W293_FC1 = C(
    256, 256, 3, 1, 2, 2, **_RING, sched=_ASYNC | _SHORT | SCHED_DRAIN_NO_FENCE | SCHED_PROLOGUE_CLUSTER
)
_W293_FC2 = C(
    256, 256, 3, 1, 2, 4, **_RING, sched=_ASYNC | _SHORT | SCHED_RING_NO_BARRIER | SCHED_CARRY_DECODE
)
_W3 = C(256, 256, 3, 1, 2, 2, **_RING, sched=SCHED_RING_SYNC | _ASYNC)
_W4_C42 = C(256, 256, 4, 1, 4, 2, **_RING, sched=SCHED_RING_SYNC)
_EG = SCHED_B_SPANS | SCHED_EXPERT_GROUPS  # clusters along M on the experts' whole groups of m tiles
_PEEL = SCHED_FIRST_STEP_SETS_C | SCHED_FIRST_REV_SETS_C  # the first revolution out of the loop, writing C
_R320_NF = _or(_R320, SCHED_N_FIRST)
_R320_C44 = _or(_R320._replace(cluster_m=4, cluster_n=4), _EG)
_W3_C24 = _W3._replace(cluster_n=4)
_W3_NT_P = _or(_W3, SCHED_NT_STORES | _PEEL)
_W3_C24_NT_P = _or(_W3_C24, SCHED_NT_STORES | _PEEL)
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
#   cluster rows take the m tiles as the persistent clusters do (SCHED_GRID_SPANS);
# - the wgrad (4 / 8 / 16 K steps a tile): persistent in 4 x 4 clusters, the C write-back overlapped with the next
#   tile, the fragment loads pinned between the WMMAs (SCHED_PIN_LOADS), the shape's terms as constants
#   (SCHED_CONST_SHAPE); fc1, and fc2 at 2048 rows, on the slot ring in 4 slots, a wave's last C blocks in one TDM
#   store (SCHED_TDM_STORES), every wave in one quadrant order with B's next seeds deferred and double-buffered
#   (SCHED_ONE_ORDER, SCHED_WG_DEFER, SCHED_WG_B0_SETS, SCHED_A1_IN_Q0, SCHED_SEED_PAIRS); fc2 at 512 rows in 3 slots
#   with the 293-row Kimi wgrad's cuts of the fixed costs and the first revolution out of the loop, at 1024 rows on
#   256 x 384 tiles (SCHED_VK384).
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
_W4_C44 = C(256, 256, 4, 1, 4, 4, **_RING, sched=SCHED_ASYNC_STORES | SCHED_STAGE_AHEAD | SCHED_PIN_LOADS)
_TDM_MC = SCHED_TDM_STORES | SCHED_TDM_COUNT | SCHED_MC_STD_TIMEOUT
_WG_ALL = SCHED_CONST_SHAPE | SCHED_MMA_REUSE | SCHED_MC_STD_TIMEOUT  # every MiniMax-M3 wgrad
# every wave in one quadrant order, B's next seeds deferred and double-buffered
_WG_DEF = SCHED_ONE_ORDER | SCHED_WG_DEFER | SCHED_WG_B0_SETS | SCHED_A1_IN_Q0 | SCHED_SEED_PAIRS
_W4_SHORT = _or(_W4_C44, SCHED_KEEP_STORE_REGS | _SHORT | SCHED_RING_NO_BARRIER | SCHED_CARRY_DECODE)
_W4_SHORT_FC1 = _or(_W4_SHORT, _TDM_MC | _WG_ALL | _WG_DEF | SCHED_EPI_DECODE)
_W3_SHORT_FC2 = _or(_W4_SHORT._replace(num_buffers=3), _WG_ALL | SCHED_FIRST_REV_SETS_C | SCHED_RING_SEEDS)
_LONG = SCHED_RING_SYNC | SCHED_KEEP_STORE_REGS | SCHED_NT_STORES | _PEEL | _TDM_MC | SCHED_NO_XDL_ARB_STALL
_W4_LONG = _or(_W4_C44, _LONG | _WG_ALL | _WG_DEF | SCHED_Q1_SIGNAL)
_W4_LONG_FC1 = _or(_W4_LONG, SCHED_CARRY_DECODE | SCHED_EPI_DECODE)
_VK = SCHED_VK384 | SCHED_VK384_LATE | SCHED_STATIC_SLOTS | SCHED_NT_STORES | SCHED_PIN_LOADS
_W384 = C(256, 384, 3, 1, 4, 4, persist=True, epi_priv=True, sched=_VK | _WG_ALL | SCHED_NO_XDL_ARB_STALL)
# The final tuned entries (this table and _GROUPED_EXACT): MiniMax-M3's as measured on the arm MF13, Kimi K3.1
# Pro's on the arm KT46F (the named configs above are the entries they replaced, kept for reference).
_GROUPED_TABLE: dict = {
    # Kimi K3.1 Pro: fc1 fwd
    (GROUPED_M, 6144, 3584): [
        (
            384,
            C(
                192,
                256,
                4,
                1,
                2,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 9, 11, 12, 13, 46, 1000),
            ),
        ),
        (
            768,
            C(
                320,
                256,
                3,
                1,
                2,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 46, 1000),
            ),
        ),
        (
            1536,
            C(
                320,
                256,
                3,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 12, 13, 46, 1000),
            ),
        ),
        (_ANY_ROWS, C(320, 256, 3, 1, 2, 4, persist=True, epi_priv=True, sched=_bits(7, 10, 46, 1000))),
    ],
    # fc1 dgrad
    (GROUPED_M, 3584, 6144): [
        (
            384,
            C(
                320,
                256,
                3,
                1,
                1,
                8,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 46, 1000),
            ),
        ),
        (
            768,
            C(
                320,
                256,
                3,
                1,
                2,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 24, 46, 1000),
            ),
        ),
        (
            1536,
            C(
                320,
                256,
                3,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 12, 13, 46, 1000),
            ),
        ),
    ],
    # fc2 fwd
    (GROUPED_M, 3584, 3072): [
        (
            384,
            C(
                320,
                256,
                3,
                1,
                1,
                8,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 46, 1000),
            ),
        ),
        (
            768,
            C(
                320,
                256,
                3,
                1,
                2,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 46, 1000),
            ),
        ),
        (
            1536,
            C(
                320,
                256,
                3,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 12, 13, 46, 1000),
            ),
        ),
    ],
    # fc2 dgrad
    (GROUPED_M, 3072, 3584): [
        (
            384,
            C(
                320,
                256,
                3,
                1,
                1,
                8,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 46, 1000),
            ),
        ),
        (
            768,
            C(
                320,
                256,
                3,
                1,
                2,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 46, 1000),
            ),
        ),
        (
            1536,
            C(
                320,
                256,
                3,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 10, 12, 13, 46, 1000),
            ),
        ),
    ],
    # fc1 wgrad
    (VARIABLE_K, 6144, 3584): [
        (
            512,
            C(
                256,
                256,
                3,
                1,
                2,
                2,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(16, 17, 18, 20, 21, 27, 28, 46, 720, 721, 1000),
            ),
        ),
        (
            768,
            C(
                256,
                256,
                3,
                1,
                2,
                2,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 14, 16, 17, 18, 21, 28, 46, 1000),
            ),
        ),
        (
            1536,
            C(
                256,
                256,
                4,
                1,
                4,
                2,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 14, 21, 46, 1000),
            ),
        ),
        (
            _ANY_ROWS,
            C(256, 256, 4, 1, 4, 2, persist=True, epi_priv=True, refill_next=True, sched=_bits(8, 46, 1000)),
        ),
    ],
    # fc2 wgrad
    (VARIABLE_K, 3584, 3072): [
        (
            512,
            C(
                256,
                256,
                3,
                1,
                2,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(16, 17, 18, 19, 21, 22, 28, 46, 720, 721, 1000),
            ),
        ),
        (
            1536,
            C(
                256,
                256,
                3,
                1,
                2,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 14, 16, 17, 18, 21, 28, 46, 1000),
            ),
        ),
        (
            _ANY_ROWS,
            C(
                256,
                256,
                3,
                1,
                2,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(8, 16, 17, 18, 46, 1000),
            ),
        ),
    ],
    # MiniMax-M3: fc1 fwd and dgrad
    (GROUPED_M, 6144, 6144): [
        (
            768,
            C(
                256,
                384,
                3,
                1,
                2,
                4,
                persist=True,
                sched=_bits(27, 34, 36, 39, 40, 44, 46, 51, 52, 54, 57, 60, 61, 727),
            ),
        ),
        (
            1536,
            C(
                256,
                384,
                3,
                1,
                4,
                4,
                persist=True,
                sched=_bits(12, 13, 27, 34, 36, 40, 44, 46, 51, 52, 54, 57, 58, 60, 61, 68, 121, 727),
            ),
        ),
        (
            3072,
            C(
                256,
                384,
                3,
                1,
                4,
                4,
                persist=True,
                sched=_bits(12, 13, 27, 34, 39, 40, 44, 46, 51, 52, 54, 55, 57, 60, 61, 723, 727),
            ),
        ),
    ],
    # fc2 fwd
    (GROUPED_M, 6144, 3072): [
        (
            768,
            C(
                256,
                384,
                3,
                1,
                2,
                4,
                persist=True,
                sched=_bits(27, 34, 39, 40, 44, 46, 51, 52, 54, 57, 60, 61, 727, 729, 735),
            ),
        ),
        (
            1536,
            C(
                256,
                384,
                3,
                1,
                4,
                4,
                persist=True,
                sched=_bits(12, 13, 27, 34, 35, 36, 40, 44, 46, 51, 54, 57, 60, 61, 137, 727, 735),
            ),
        ),
        (
            3072,
            C(
                256,
                384,
                3,
                1,
                4,
                4,
                persist=True,
                sched=_bits(12, 13, 27, 34, 36, 39, 40, 44, 46, 50, 51, 52, 54, 57, 60, 61, 121, 727, 735),
            ),
        ),
    ],
    # fc2 dgrad
    (GROUPED_M, 3072, 6144): [
        (
            768,
            C(
                256,
                384,
                3,
                1,
                2,
                4,
                persist=True,
                sched=_bits(27, 34, 36, 39, 40, 44, 46, 51, 52, 54, 57, 60, 61, 727),
            ),
        ),
        (
            1536,
            C(
                256,
                384,
                3,
                1,
                4,
                4,
                persist=True,
                sched=_bits(12, 13, 27, 34, 40, 44, 46, 51, 52, 54, 57, 58, 60, 61, 68, 729),
            ),
        ),
        (
            3072,
            C(
                256,
                384,
                3,
                1,
                4,
                4,
                persist=True,
                sched=_bits(12, 13, 27, 34, 35, 39, 40, 44, 46, 51, 52, 54, 57, 60, 61, 727, 735),
            ),
        ),
    ],
    # fc1 wgrad
    (VARIABLE_K, 6144, 6144): [
        (
            768,
            C(
                256,
                256,
                4,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(0, 1, 3, 16, 17, 18, 19, 21, 22, 25, 26, 28, 31, 32, 41, 42, 46, 48, 49, 56, 62),
            ),
        ),
        (
            1536,
            C(
                256,
                256,
                4,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(
                    0,
                    1,
                    3,
                    8,
                    14,
                    16,
                    17,
                    18,
                    21,
                    22,
                    25,
                    28,
                    31,
                    32,
                    33,
                    37,
                    40,
                    41,
                    42,
                    46,
                    48,
                    49,
                    53,
                    56,
                    62,
                    83,
                    124,
                    132,
                    242,
                    720,
                ),
            ),
        ),
        (
            3072,
            C(
                256,
                256,
                4,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(
                    0,
                    1,
                    8,
                    14,
                    16,
                    17,
                    18,
                    21,
                    25,
                    28,
                    31,
                    32,
                    33,
                    37,
                    40,
                    41,
                    42,
                    46,
                    48,
                    49,
                    55,
                    56,
                    62,
                    83,
                    124,
                    720,
                ),
            ),
        ),
    ],
    # fc2 wgrad
    (VARIABLE_K, 6144, 3072): [
        (
            768,
            C(
                256,
                256,
                3,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(14, 16, 17, 18, 19, 21, 22, 28, 40, 41, 42, 43, 46, 47, 48, 75, 170, 722),
            ),
        ),
        (
            1536,
            C(
                256,
                256,
                4,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(
                    0,
                    1,
                    8,
                    14,
                    16,
                    17,
                    18,
                    21,
                    25,
                    28,
                    31,
                    32,
                    33,
                    37,
                    40,
                    41,
                    42,
                    46,
                    48,
                    49,
                    55,
                    56,
                    62,
                    83,
                    124,
                    720,
                ),
            ),
        ),
        (
            3072,
            C(
                256,
                256,
                4,
                1,
                4,
                4,
                persist=True,
                epi_priv=True,
                refill_next=True,
                sched=_bits(
                    0,
                    1,
                    8,
                    14,
                    16,
                    17,
                    18,
                    21,
                    25,
                    28,
                    31,
                    32,
                    33,
                    37,
                    40,
                    41,
                    42,
                    46,
                    48,
                    49,
                    55,
                    56,
                    62,
                    83,
                    124,
                    720,
                ),
            ),
        ),
    ],
}
# Kimi K3.1 Pro at 224 local experts: entries for one exact call each, (mode, N, K, M) as pick_grouped_config's
# key and M, ahead of the rows-per-expert table (KT46F's measured cells: 585 / 1170 rows per expert)
_GROUPED_EXACT: dict = {
    (VARIABLE_K, 3072, 290816, 3584): C(
        256,
        256,
        3,
        1,
        2,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 14, 16, 17, 18, 21, 28, 40, 46, 196, 720, 721, 1000),
    ),
    (VARIABLE_K, 3584, 159744, 6144): C(
        256,
        256,
        3,
        1,
        4,
        2,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 14, 16, 17, 18, 21, 28, 41, 46, 196, 720, 721, 1000),
    ),
    (VARIABLE_K, 3072, 159744, 3584): C(
        256,
        256,
        3,
        1,
        2,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 14, 16, 17, 18, 21, 28, 46, 196, 720, 721, 1000),
    ),
    (GROUPED_M, 6144, 3584, 262080): C(
        320,
        256,
        3,
        1,
        4,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 10, 12, 13, 40, 46, 203, 207, 273, 376, 731, 1000),
    ),
    (GROUPED_M, 3584, 6144, 262080): C(
        320,
        256,
        3,
        1,
        4,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 10, 12, 13, 40, 46, 203, 207, 226, 731, 1000),
    ),
    (VARIABLE_K, 3584, 290816, 6144): C(
        256,
        256,
        3,
        1,
        4,
        2,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 14, 16, 17, 18, 21, 28, 40, 46, 196, 323, 720, 721, 1000),
    ),
    (GROUPED_M, 3584, 3072, 262080): C(
        320,
        256,
        3,
        1,
        4,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 10, 12, 13, 40, 46, 203, 207, 226, 731, 1000),
    ),
    (GROUPED_M, 3072, 3584, 262080): C(
        320,
        256,
        3,
        1,
        4,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 10, 12, 13, 40, 46, 203, 207, 273, 376, 731, 1000),
    ),
    (GROUPED_M, 6144, 3584, 131040): C(
        320,
        256,
        3,
        1,
        2,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 10, 40, 46, 203, 207, 273, 731, 1000),
    ),
    (GROUPED_M, 3584, 6144, 131040): C(
        320,
        256,
        3,
        1,
        2,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 10, 24, 40, 46, 203, 207, 226, 731, 1000),
    ),
    (GROUPED_M, 3584, 3072, 131040): C(
        320,
        256,
        3,
        1,
        2,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 10, 40, 46, 203, 207, 731, 1000),
    ),
    (GROUPED_M, 3072, 3584, 131040): C(
        320,
        256,
        3,
        1,
        2,
        4,
        persist=True,
        epi_priv=True,
        refill_next=True,
        sched=_bits(8, 10, 40, 46, 203, 207, 273, 731, 1000),
    ),
}
_EXACT_EXPERTS = 224
# keys whose entries serve at most so many local experts (MiniMax-M3's: measured at 32, and SCHED_P384 runs with <= 32)
_MAX_EXPERTS = dict.fromkeys(
    [
        (GROUPED_M, 6144, 6144),
        (GROUPED_M, 6144, 3072),
        (GROUPED_M, 3072, 6144),
        (VARIABLE_K, 6144, 6144),
        (VARIABLE_K, 6144, 3072),
    ],
    32,
)


def pick_grouped_config(
    mode: int, N: int, K: int, bf16_out: bool = True, M: int = 0, G: int = 0, beta1: bool = False
) -> MXGemmConfig:
    """Routed experts, ``N`` x ``K`` the entry point's (grouped-M: ``M`` = m_out; variable-K: ``K`` = the token
    bound T, ``M`` = the out rows, 0 = unknown), ``G`` experts. A shape in ``_GROUPED_TABLE`` takes its entry when
    the call writes bf16 without accumulating, as the entries were measured (the row bounds are host values: no
    sync); else, or where the rows are past the key's last bound or ``G`` is above its ``_MAX_EXPERTS``, the rule.
    ``GROUPED_M`` (fwd / dgrad, ``N`` x ``K`` per expert): from K = 2048 the deep kpair-1 pipeline in clusters of
    2 m x 4 n tiles (B multicast inside an expert), else persistent kpair 2. ``VARIABLE_K`` (wgrad into
    ``[G, M, N]``): persistent, in 2x2 clusters except a narrow N into bf16 (N <= 2048: 1x1)."""
    if G == _EXACT_EXPERTS and bf16_out and not beta1:
        cfg = _GROUPED_EXACT.get((mode, N, K, M))
        if cfg is not None:
            return cfg
    if G and bf16_out and not beta1:
        key, rows = ((mode, N, K), M // G) if mode == GROUPED_M else ((mode, M, N), K // G)
        cfg = next((c for bound, c in _GROUPED_TABLE.get(key, ()) if rows <= bound), None)
        if cfg is not None and G <= _MAX_EXPERTS.get(key, G):
            return cfg
    if mode == GROUPED_M:
        if (N, K) in _GROUPED_M_C22:
            return C(256, 256, 4, 1, 2, 2)
        return C(256, 256, 4, 1, 2, 4) if K >= 2048 else C(256, 256, 2, 2, 1, 4, persist=True)
    if mode != VARIABLE_K:
        raise ValueError(f"pick_grouped_config: mode {mode} is not GROUPED_M or VARIABLE_K")
    if (M, N) == (8192, 4096) and not bf16_out:
        # Muse Spark's fc1 wgrad accumulating into its fp32 main_grad ([G, 8192, 4096]): the kpair-1 pipeline without a
        # cluster is 4-14 % faster than the 2 x 2 pick (fc2's [G, 4096, 4096] keeps it: 0 to -6 %).
        return C(256, 256, 4, 1, 1, 1)
    if N == 4096 and bf16_out:
        # Muse Spark's expert wgrads ([G, 8192, 4096] and [G, 4096, 4096]): the non-persistent kpair-1
        # pipeline in 2 x 4 clusters is 1-3 % faster than the persistent 2 x 2 under every routing measured.
        return C(256, 256, 4, 1, 2, 4)
    c = 1 if N <= 2048 and bf16_out else 2
    return C(256, 256, 2, 2, c, c, persist=True)
