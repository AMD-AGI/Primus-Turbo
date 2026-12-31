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

"""The configurations a call runs: on the whole GPU, one workgroup per tile, in the configuration a race picks among
two (where auto-tune is on; else the first, ``candidates(...)[0]``), or, when the tiles of 256 rows would not fill
the GPU, in tiles of 128 rows; with ``cap_cu``, one fixed persistent configuration. A configuration is ``(block_m,
num_xcd, group_m, group_n)``: the rows of a tile, the XCDs the tiles are gathered on (``xcd_remap_pid_u``) and the
band of the L2-reuse tile order (``_grouped_block_mn``)."""

import functools

import torch

from primus_turbo.common.flydsl.autotune import Compile, Op, Race, Reference, Refine, staged
from primus_turbo.common.flydsl.autotune.engine import Entry
from primus_turbo.common.flydsl.autotune.policies import NoArgs, Point, Synthetic

from .kernel import SCHED_HINTS, compile_grouped_nn

# (num_xcd=4, group_m=8) is the measured static optimum on the deployed MoE shapes. The race cannot find it: on
# balanced probes it ties xcd8_gm4; only real skewed distributions separate them.
STATIC = (256, 4, 8, 0)
DRAM_NARROW = (256, 8, 4, 0)
SMALL_M = (128, 1, 0, 0)  # where the tiles of 256 rows would not fill the GPU: twice the tiles
LARGE_K = 4096
NARROW_N = 3072
PER_GROUP_M = (1024, 8192)  # the rows per group the race times at
RACE_MARGIN = 0.985

# A challenger replaces the base only if its time relative to the base is under the margin at every probed m, all
# candidates timed inside one shared set of palindrome windows, and its output matches the base's.
RACE = Race.interleaved(3, 50, warmup=125, margin=RACE_MARGIN, compare="worst", check="match")
COMPILE = Compile(hints=SCHED_HINTS)
TUNER = Op("grouped_gemm_fp8_tensorwise_nn", compile=COMPILE)
# The configurations no race picks: the small-m tiles of 128 rows, and the persistent capped-CU launch.
FIXED = Op("grouped_gemm_fp8_tensorwise_nn.fixed", compile=COMPILE)
PERSISTENT = "persistent"


@functools.lru_cache(maxsize=None)
def _cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def small_m(N, G, m_total, device_index):
    """Whether the tiles of 128 rows of balanced groups of ``m_total`` rows fill no more than the CUs: then those
    tiles, which double the count, run instead of a race (a rule on the static shape, not a choice per m)."""
    per_group = m_total // G
    return G * ((per_group + 127) // 128) * ((N + 255) // 256) <= _cus(device_index)


def candidates(N, K, G):
    """The two measured-competitive configurations: N bands do not help the deep-K transpose-load core, so they differ
    in (num_xcd, group_m) only. Shallow-K near-square shapes want the other order, which a balanced race cannot tell."""
    cands = [STATIC, DRAM_NARROW]
    if K < LARGE_K and N <= K and N <= NARROW_N:
        cands = cands[::-1]
    return cands


def launch_of(config, N, K, G, out_fp16, cbsz, blgp, cap_cu=-1):
    """The launcher of a configuration: one tile per workgroup, or ``PERSISTENT`` on at most ``cap_cu`` CUs."""
    # b [k, n] of one group is walked with 64-bit re-based descriptors once k * n reaches 2^32 bytes.
    i64_traverse = K * N >= 2**32
    if config == PERSISTENT:
        return compile_grouped_nn(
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
            i64_traverse=i64_traverse,
            N=0,
        )
    bm, xcd, gm, gn = config
    return compile_grouped_nn(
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
        agpr_inplace=True,
        store_cshuffle=False,
        sched_schedbar=False,
        # BLOCK_M 256 reads a0 rows the other wave group loaded, so it needs the derived drain; at 128 each group
        # reads only its own rows.
        nt_vmcnt=-2 if bm == 256 else -1,
        i64_traverse=i64_traverse,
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


def fixed(key, config, N, K, G, out_fp16, cbsz, blgp, cap_cu=-1):
    """The entry of a configuration no race picks (``SMALL_M``, or ``PERSISTENT`` on at most ``cap_cu`` CUs)."""
    space = staged(Reference(lambda _prev: [config], check=None), base=config)
    build = FIXED.build(lambda cfg: Entry(cfg, launch_of(cfg, N, K, G, out_fp16, cbsz, blgp, cap_cu)))
    return build.winner(FIXED.pick(key, space, probe=NoArgs(), build=build))


def explain(shape: dict, precision: str, cus: int = 256) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the configuration a shape runs on a GPU of ``cus`` CUs (256 on
    MI355X) where auto-tune is off, what it races where it is on, and what it runs with ``cap_cu``."""
    n, k, g, m = shape["n"], shape["k"], shape["g"], shape["m"]
    if g * ((m // g + 127) // 128) * ((n + 255) // 256) <= cus:
        return {"source": "rule", "config": {"untuned": SMALL_M, "raced": [SMALL_M], "cap_cu": PERSISTENT}}
    cands = candidates(n, k, g)
    return {"source": "rule", "config": {"untuned": cands[0], "raced": cands, "cap_cu": PERSISTENT}}
