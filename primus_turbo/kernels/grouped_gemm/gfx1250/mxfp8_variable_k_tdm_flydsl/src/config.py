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
    stores (beta = 1 into bf16: the old C's first rows too); it needs 2 slots of kpair 2, or ``epi_priv`` (else
    the call raises), and a call with fp32 out, or beta = 1 into partial N tiles, runs non-persistent. ``epi_priv``
    (persistent, into bf16 without beta = 1; 2 to 4 slots of kpair 1): each wave stages its C rows in private 16-row blocks
    past the slots and stores whole rows from there, without a workgroup barrier, while the next tile's loads fill
    the slots.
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
# (with SCHED_WG_DEFER) the plain K step's 8 scale seed reads four at a time (A's, B's) after two WMMAs instead of one
# after each of eight, so LLVM pairs them into ds_load_2addr_b32; the seed fragment groups two after each next WMMA
SCHED_SEED_PAIRS = 1 << 0
# (with SCHED_WG_DEFER, which needs it) the plain K step reads A1 during its first quadrant, past B1's reads (A1
# does not alias the step's A0), so the slot-free signal ahead of the third quadrant waits for no fragment read
SCHED_A1_IN_Q0 = 1 << 1
# (refill_next, with SCHED_CONST_SHAPE, SCHED_CARRY_DECODE and SCHED_TDM_STORES) a tile's epilogue decodes
# the tile after next while its first C blocks' stores retire, not the next iteration's start; the drain's refills,
# all past the tile's last K step, drop that test
SCHED_EPI_DECODE = 1 << 3
# (with SCHED_VK384, which needs it) the third slot's loads at the next tile's prologue, past its barrier: the
# write-back waits for its round-0 store only
SCHED_VK384_LATE = 1 << 4
SCHED_STATIC_SLOTS = 1 << 7  # epi_priv without refill_next (tiles start at slot 0): static read addresses
SCHED_RING_SYNC = 1 << 8  # refill_next in clusters: meet at the drain start, multicast refills in step
# (with SCHED_FIRST_STEP_SETS_C) refill_next: a tile with steady revolutions runs the first one out of the loop, its
# first K step writing C (no zeroing of the accumulators)
SCHED_FIRST_REV_SETS_C = 1 << 14
SCHED_ASYNC_STORES = 1 << 16  # epi_priv: a wave's last C blocks stored asynchronously from LDS
SCHED_KEEP_STORE_REGS = 1 << 17  # (with SCHED_ASYNC_STORES) the earlier stores keep their registers
SCHED_STAGE_AHEAD = 1 << 18  # (with SCHED_ASYNC_STORES) a block is staged before the previous one goes out
SCHED_RING_NO_BARRIER = 1 << 19  # refill_next: a tile whose first K steps came on the ring skips a barrier
SCHED_DRAIN_NO_FENCE = (
    1 << 20
)  # refill_next: the last drain step leaves the next tile's loads to its prologue
SCHED_FIRST_STEP_SETS_C = 1 << 21  # refill_next: a tile without a steady loop writes C in its first K step
SCHED_CARRY_DECODE = 1 << 22  # persistent: the next tile's decode is carried into its iteration
# the steady loop of every wave runs the quadrants in the even waves' order (A0B0, A0B1, A1B1, A1B0) instead of the odd
# waves reading the A half first
SCHED_ONE_ORDER = 1 << 25
SCHED_PROLOGUE_CLUSTER = 1 << 27  # clusters: the prologue meets the cluster instead of the workgroup
SCHED_NT_STORES = 1 << 28  # epi_priv: C stores with the non-temporal hint
# (with SCHED_ASYNC_STORES) a wave's last C blocks go out in one TDM store from the LDS instead of 8 asynchronous stores
# each (TENSORcnt: the next tile's first waits also cover it)
SCHED_TDM_STORES = 1 << 31
# (with SCHED_TDM_STORES, refill_next) the prologue and the first NB - 1 K steps of a tile's peeled first revolution (or
# of a drain-only tile) count the previous epilogue's TDM store as outstanding: it must be done one K step later
SCHED_TDM_COUNT = 1 << 32
SCHED_Q1_SIGNAL = 1 << 37  # (with SCHED_WG_DEFER) the slot-free signal 4 WMMAs before Q1's end
# SCHED_MODE.DISABLE_XDL_ARB_STALL from the first tile on: a wave issues on past its WMMAs in flight instead of
# stalling until each has executed
SCHED_NO_XDL_ARB_STALL = 1 << 40
SCHED_MC_STD_TIMEOUT = 1 << 41  # the multicast operand loads wait out GL1's standard timeout for the cluster
# (persistent, epi_priv, <= 32 experts) the tile loop's shape terms as the call's constants: M, N and ldc
# are constexprs (the decode's divisors, the cluster count, the C addressing), every operand row stride is K, and a
# wave's operand pointer and multicast mask are picked once ahead of the tile loop: fewer SGPRs live across it
SCHED_CONST_SHAPE = 1 << 42
# (refill_next, SCHED_RING_NO_BARRIER) a tile whose first K steps came on the ring keeps the seeds the last drain step
# of the tile before read from its first slot, instead of reading them again in its prologue
SCHED_RING_SEEDS = 1 << 43
# (persistent, into bf16, 256 x 384, 3 slots of kpair 1, epi_priv, SCHED_STATIC_SLOTS, SCHED_VK384_LATE)
# persistent workgroups whose C write-back overlaps the next tile's first K steps: the C tile leaves the LDS in four
# rounds of TDM stores staged over the slots the next tile does not need yet, while that tile's first slot and its
# second slot's A and scales load
SCHED_VK384 = 1 << 45
# WMMA operand-reuse hints: a WMMA whose next one in the quadrant reads the same B (A) fragment sets matrix_a_reuse
# (matrix_b_reuse: the WMMA's operands are B, A), so that one takes the operand from the matrix core, not its 16 VGPRs
SCHED_MMA_REUSE = 1 << 46
# every quadrant's fragment loads stay after the WMMAs they are placed after (a scheduling barrier around each), not
# reordered among the quadrant's matrix ops: the scheduler may otherwise read a fragment group's registers early and
# load the next K step's seeds into them late (the next step's first wait then covers 8 more LDS reads)
SCHED_PIN_LOADS = 1 << 48
# (with SCHED_WG_B0_SETS, SCHED_A1_IN_Q0 and SCHED_ONE_ORDER) the plain 256 x 256 K step's last quadrant takes B's
# fragment groups one after the other, each group's seed read for the next step WG_DEFER WMMAs past its last read (as
# in the B-split step)
SCHED_WG_DEFER = 1 << 56
# (with SCHED_WG_DEFER, which needs it) B0's last fragment group in a register set of its own per K-step parity: the
# step before reads it with the other seeds, so the step's first use of it waits for no LDS read
SCHED_WG_B0_SETS = 1 << 62

C = MXGemmConfig


def _or(c, bits):
    return c._replace(sched=c.sched | bits)


# Routed experts with a measured config: (M, N) with out [G, M, N], keyed by rows = T // G (T: the column copies'
# 128-padded tokens) -> [(row bound, config), ...], the first bound at or above the call's rows (no bound above them: the
# rule's pick), for any expert count G up to the key's ``_MAX_EXPERTS`` (the configs follow the rows per expert, not G).
# The column copies put T up to 127 tokens per expert above the routed rows.
_ANY_ROWS = 1 << 30
# Kimi K3.1 Pro: fc1 (6144, 3584), fc2 (3584, 3072); measured at 224 local experts (896 at EP 4), 293 / 585 /
# 1170 rows per expert at micro-batch 1 / 2 / 4 (3 / 5 / 10 K steps a tile), persistent with epi_priv + refill_next: the
# write-back needs no workgroup barrier and the slot ring keeps loading across the tile boundary, with the cluster in
# step at the drain (SCHED_RING_SYNC). Most of the C write-back overlaps the next tile (SCHED_ASYNC_STORES); at 293 rows
# the tile's fixed costs are cut further (first K step writes C, decode carried, no drain fence, non-temporal C stores);
# 4 x 2 / 2 x 4 clusters cut the operand traffic; at 585 rows and in the 1170-row fc2 wgrad the first revolution runs out
# of the loop, its first K step writing C (no zeroing of the accumulators), and the C stores are non-temporal (written
# once, never read back).
_RING = dict(persist=True, epi_priv=True, refill_next=True)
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
_PEEL = SCHED_FIRST_STEP_SETS_C | SCHED_FIRST_REV_SETS_C  # the first revolution out of the loop, writing C
_W3_C24 = _W3._replace(cluster_n=4)
_W3_NT_P = _or(_W3, SCHED_NT_STORES | _PEEL)
_W3_C24_NT_P = _or(_W3_C24, SCHED_NT_STORES | _PEEL)
# MiniMax-M3: fc1 (6144, 6144), fc2 (6144, 3072); measured at 32 local experts, 512 / 1024 / 2048 rows per expert
# at micro-batch 1 / 2 / 4 (4 / 8 / 16 K steps a tile). Above 3072 rows, and with more than 32 local experts (not measured
# there), the calls keep the rule's pick. Persistent in 4 x 4 clusters, the C write-back overlapped with the next
# tile, the fragment loads pinned between the WMMAs (SCHED_PIN_LOADS), the shape's terms as constants
# (SCHED_CONST_SHAPE); fc1, and fc2 at 2048 rows, on the slot ring in 4 slots, a wave's last C blocks in one TDM
# store (SCHED_TDM_STORES), every wave in one quadrant order with B's next seeds deferred and double-buffered
# (SCHED_ONE_ORDER, SCHED_WG_DEFER, SCHED_WG_B0_SETS, SCHED_A1_IN_Q0, SCHED_SEED_PAIRS); fc2 at 512 rows in 3 slots
# with the 293-row Kimi wgrad's cuts of the fixed costs and the first revolution out of the loop, at 1024 rows on
# 256 x 384 tiles (SCHED_VK384).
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
_TABLE: dict = {
    # Kimi K3.1 Pro: fc1 fwd
    (6144, 3584): [(512, _W293_FC1), (768, _W3_NT_P), (_ANY_ROWS, _W4_C42)],  # fc1 wgrad
    (3584, 3072): [(512, _W293_FC2), (1536, _W3_C24_NT_P), (_ANY_ROWS, _W3_C24)],  # fc2 wgrad
    # MiniMax-M3: fc1 fwd and dgrad
    (6144, 6144): [(768, _W4_SHORT_FC1), (1536, _W4_LONG_FC1), (3072, _W4_LONG)],  # fc1 wgrad
    (6144, 3072): [(768, _W3_SHORT_FC2), (1536, _W384), (3072, _W4_LONG)],  # fc2 wgrad
}
# keys whose entries serve at most so many local experts (MiniMax-M3's: measured at 32)
_MAX_EXPERTS = dict.fromkeys([(6144, 6144), (6144, 3072)], 32)


def _entry(M: int, N: int, T: int, bf16_out: bool, G: int, beta1: bool) -> tuple | None:
    """``(row bound, config)`` of ``_TABLE`` for the call, or None."""
    if not G or not bf16_out or beta1 or G > _MAX_EXPERTS.get((M, N), G):
        return None
    return next((e for e in _TABLE.get((M, N), ()) if T // G <= e[0]), None)


def pick_config(
    M: int, N: int, T: int, bf16_out: bool = True, G: int = 0, beta1: bool = False
) -> MXGemmConfig:
    """``out [G, M, N]`` (``M`` = 0: unknown), ``T`` the token bound. A shape in ``_TABLE`` takes its entry when the call
    writes bf16 without accumulating, as the entries were measured (the row bounds are host values: no sync); else, or
    where the rows are past the key's last bound or ``G`` is above its ``_MAX_EXPERTS``, the rule: persistent, in 2x2
    clusters except a narrow N into bf16 (N <= 2048: 1x1)."""
    entry = _entry(M, N, T, bf16_out, G, beta1)
    if entry:
        return entry[1]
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


def explain(shape: dict, precision: str, accumulate: bool = False) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the configuration a call of ``shape`` runs into a bf16 out, and where it is from.
    The entry may still shrink it for operands it cannot read past the end of."""
    g, m, n, k = (shape[f] for f in "gmnk")
    entry = _entry(m, n, k, True, g, accumulate)
    source = f"_TABLE[{(m, n)}], up to {entry[0]} rows" if entry else "rule"
    config = pick_config(m, n, k, True, g, accumulate)
    return {"rows per expert": k // g, "source": source, "config": config._asdict()}
