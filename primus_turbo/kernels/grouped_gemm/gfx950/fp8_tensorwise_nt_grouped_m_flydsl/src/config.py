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

"""The configurations a call runs: on the whole GPU, one workgroup per tile in the configuration a race picks among at
most four (where auto-tune is on; else the first, ``candidates(...)[0]``); with ``cap_cu``, one fixed persistent
configuration. A configuration is ``(block_m, num_xcd, group_m, group_n)``: the rows of a tile, the XCDs the tiles
are gathered on (``xcd_remap_pid_u``) and the band of the L2-reuse tile order (``_grouped_block_mn``)."""

import torch

from primus_turbo.common.flydsl.autotune import Compile, Op, Race, Reference, Refine, staged
from primus_turbo.common.flydsl.autotune.engine import Entry
from primus_turbo.common.flydsl.autotune.policies import NoArgs, Point, Synthetic

from .kernel import SCHED_HINTS, compile_grouped_nt

EIGHT_WAVE = ((256, 8, 4, 0), (256, 8, 8, 0))
# (num_xcd=4, group_m=8) is the measured static optimum on the deployed MoE shapes. The race cannot find it: on
# balanced probes it ties xcd8_gm4; only real skewed distributions separate them.
STATIC = (256, 4, 8, 0)
DRAM_WIDE = (256, 4, 4, 0)
DRAM_NARROW = (256, 8, 4, 0)
B_LLC = 256 << 20  # bytes of all of b beyond which it streams from DRAM
# xcd1 (group-major, b[g] L2-resident) only pays off for a large b[g]; K >= 4096 is the observed crossover.
LARGE_K = 4096
PER_GROUP_M = (1024, 8192)  # the rows per group the race times at
RACE_MARGIN = 0.985

# A challenger replaces the base only if its time relative to the base is under the margin at every probed m, all
# candidates timed inside one shared set of palindrome windows, and its output matches the base's.
RACE = Race.interleaved(3, 50, warmup=125, margin=RACE_MARGIN, compare="worst", check="match")
COMPILE = Compile(hints=SCHED_HINTS)
TUNER = Op("grouped_gemm_fp8_tensorwise_nt", compile=COMPILE)
# The persistent capped-CU configuration, which no race picks.
FIXED = Op("grouped_gemm_fp8_tensorwise_nt.persistent", compile=COMPILE)
PERSISTENT = "persistent"


def candidates(N, K, G):
    """At most four measured-competitive configurations (losing arms would only give the race a chance to mis-pick);
    the first is the static optimum, deep K adds xcd1 (group-major)."""
    cands = list(EIGHT_WAVE)
    if N <= K and K >= LARGE_K:
        cands.append((256, 1, 4, 0))
    elif G * N * K > B_LLC:
        lead = DRAM_WIDE if N > K else DRAM_NARROW
        cands = [lead] + [c for c in cands if c != lead] + [STATIC]
    else:
        cands.insert(0, STATIC)
    return cands


def launch_of(config, N, K, G, out_fp16, cbsz, blgp, cap_cu=-1):
    """The launcher of a configuration: one tile per workgroup, or ``PERSISTENT`` on at most ``cap_cu`` CUs."""
    if config == PERSISTENT:
        return compile_grouped_nt(
            K=K,
            G=G,
            BLOCK_M=256,
            BLOCK_N=256,
            nt_vmcnt=3,
            num_xcd=8,
            agpr_inplace=True,
            out_fp16=out_fp16,
            cbsz=cbsz,
            blgp=blgp,
            group_m=0,
            group_n=0,
            store_cshuffle=True,
            sched_schedbar=True,
            persistent=True,
            cap_cu=cap_cu,
            N=0,
        )
    bm, xcd, gm, gn = config
    return compile_grouped_nt(
        K=K,
        G=G,
        BLOCK_M=bm,
        BLOCK_N=256,
        out_fp16=out_fp16,
        cbsz=cbsz,
        blgp=blgp,
        num_xcd=xcd,
        group_m=gm,
        group_n=gn,
        persistent=False,
        agpr_inplace=False,
        store_cshuffle=False,
        sched_schedbar=False,
        # Keep the loop-tail vmcnt: dropping it measured net-negative.
        nt_vmcnt=3,
        N=N,
    )


def balanced_offsets(m_total, G, device):
    """``group_offs`` [G + 1] int64 of ``m_total`` rows in ``G`` near-equal groups, as its int32 view: the race times
    on these, so the pick depends on the static shape only, not on the first call's split."""
    base = m_total // G
    sizes = torch.full((G,), base, dtype=torch.int64, device=device)
    rem = m_total - base * G
    if rem:
        sizes[:rem] += 1
    offs = torch.zeros(G + 1, dtype=torch.int64, device=device)
    offs[1:] = sizes.cumsum(0)
    return offs.view(torch.int32)


def probe(args, G, N):
    """Balanced synthetic operands at the probed rows per group, with the call's b and scales."""

    def points():
        a_live, b_i8, out_live = args[0], args[1], args[2]
        found = []
        # Production-magnitude a: FP8 GEMM time is data and clock sensitive; zeros would misrank the arms.
        rng = torch.Generator(device=a_live.device).manual_seed(0)
        for pm in PER_GROUP_M:
            rows = G * pm
            a = torch.empty((rows, a_live.shape[1]), device=a_live.device, dtype=a_live.dtype)
            a.view(torch.uint8).random_(0, 64, generator=rng)
            out = torch.empty((rows, N), device=out_live.device, dtype=out_live.dtype)
            offs = balanced_offsets(rows, G, a_live.device)
            found.append(
                Point((a.view(torch.int8), b_i8, out, args[3], args[4], offs, rows, N, args[8]), out)
            )
        return found

    return Synthetic(points)


def pick(key, args, N, K, G, out_fp16, cbsz, blgp):
    """The entry of the configuration the race picks on balanced synthetic operands (the first, untuned, where
    auto-tune is off)."""
    cfgs = candidates(N, K, G)
    space = staged(Refine(lambda _prev: cfgs, RACE), base=cfgs[0])
    build = TUNER.build(lambda cfg: Entry(cfg, launch_of(cfg, N, K, G, out_fp16, cbsz, blgp)))
    return build.winner(TUNER.pick(key, space, probe=probe(args, G, N), build=build))


def persistent(key, N, K, G, out_fp16, cbsz, blgp, cap_cu):
    """The entry of the persistent configuration on at most ``cap_cu`` CUs: nothing is raced."""
    space = staged(Reference(lambda _prev: [PERSISTENT], check=None), base=PERSISTENT)
    build = FIXED.build(lambda cfg: Entry(cfg, launch_of(cfg, N, K, G, out_fp16, cbsz, blgp, cap_cu)))
    return build.winner(FIXED.pick(key, space, probe=NoArgs(), build=build))


def explain(shape: dict, precision: str) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the configurations a shape races, the first being the one it
    runs where auto-tune is off, and the one it runs with ``cap_cu``."""
    cands = candidates(shape["n"], shape["k"], shape["g"])
    return {"source": "rule", "config": {"untuned": cands[0], "raced": cands, "cap_cu": PERSISTENT}}
