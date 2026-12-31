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

"""The configuration a call runs, picked once per static shape: the 4-wave kernel in one of its tile orders, or the
masked kernel where the first 4-wave candidate does not build or gives non-finite values.

A 4-wave candidate is ``(group_m, group_n, num_xcd, xcd_aff, half_bnd, split_k)``: the band of the tile order or the
XCD-affine rectangle, whether tiles are remapped to XCDs, the boundary bodies, and the deep-K split. Where auto-tune
is on, every 4-wave candidate that matches the reference is raced on balanced synthetic operands at the call's
``write`` (an accumulating epilogue reads ``out`` back, which reorders them); where it is off, the reference stage
alone runs: the first candidate that builds and stays finite."""

import torch

from primus_turbo.common.flydsl.autotune import Op, Race, Reference, Refine, staged
from primus_turbo.common.flydsl.autotune.engine import Entry
from primus_turbo.common.flydsl.autotune.policies import INF, Bench, Point, Synthetic

from .kernel import (
    _WGRAD_XCD_HW,
    _wgrad_band_is_xcd_aff,
    _wgrad_xcd_aff_geom,
    _wgrad_xcd_aff_widths,
    compile_grouped_tn_wgrad_4wave,
    compile_grouped_tn_wgrad_masked,
)

# 4-wave (group_m, group_n, num_xcd, xcd_aff) candidates; xcd=1 keeps group-major LPT order (a skewed load needs
# it, unknowable at dispatch).
FOUR_WAVE = ((4, 2, 1, 0), (4, 4, 1, 0), (8, 4, 1, 0))
# Dispatch rounds (G*tiles_per_group / ncu) from which the steady state, rather than the per-tile work, sets the
# wall: the XCD-affine run leads the candidate list from here.
AFF_ROUNDS = 8
RACE_MARGIN = 0.998
MASKED = "masked"  # the masked chunked kernel: the fallback for shapes the 4-wave kernel cannot serve


def four_wave_candidates(OUT_M, OUT_N, G, ncu, block=256):
    """The candidates, ordered so the first -- the incumbent the race only displaces on a real margin -- is the one
    the tile geometry argues for: the XCD-affine run leads once the launch is deep, and the band behind it is the
    narrow one (the larger rectangle side sets the operand it streams)."""
    n_blocks_m = (OUT_M + block - 1) // block
    n_blocks_n = (OUT_N + block - 1) // block
    tiles_per_group = n_blocks_m * n_blocks_n
    head = (4, 2)
    band = tuple(sorted(FOUR_WAVE, key=lambda c: c[:2] != head))
    deep = G * tiles_per_group >= AFF_ROUNDS * ncu
    xcd_k = _WGRAD_XCD_HW  # one group per super-block, so every XCD takes a share of every group
    aff = (
        None
        if not deep and _wgrad_band_is_xcd_aff(n_blocks_m, n_blocks_n, *head)
        else _wgrad_xcd_aff_geom(n_blocks_m, n_blocks_n, tiles_per_group, xcd_k)
    )
    # The affine run leads once the launch is deep. Balancing can pick a band wider than a class keeps
    # co-resident, so the preferred width leads.
    narrow = None if aff is None else _wgrad_xcd_aff_geom(n_blocks_m, n_blocks_n, tiles_per_group, xcd_k)
    lead_aff = deep and aff is not None and aff != (1, 1)
    if aff is None:
        geom = band
    else:
        cells = tuple(a + (1, 1) for a in dict.fromkeys((narrow, aff)))
        geom = cells + band[:3] if lead_aff else band + cells
    cands = tuple(c + (-1, True) for c in geom)
    if not deep:
        return cands
    # Boundary-body arms (gated off by default when deep) keep the deep-K rule; without it the balanced race could
    # trade the rule for the boundary tiles' much smaller MFMA saving.
    cands += tuple(c[:4] + (3, True) for c in cands[:2])
    if lead_aff:
        # Challenger rectangles go last, so they must beat the incumbent by the margin.
        cap = tiles_per_group // xcd_k
        alt = [
            (h, aff[1])
            for h in range(aff[0] + 1, n_blocks_m + 1)
            if n_blocks_m % h == 0 and h * aff[1] <= cap
        ]
        alt += [(1, w) for w, _ in _wgrad_xcd_aff_widths(n_blocks_m, n_blocks_n, tiles_per_group, xcd_k)[1:3]]
        led = {c[:2] for c in cells}  # a rectangle already racing must not enter twice
        cands += tuple(
            (h, w, 1, 1, 3, True)
            for h, w in dict.fromkeys(alt)
            if n_blocks_n % w == 0 and h * w <= cap and (h, w) not in led
        )
    return cands


_MASKED_LAUNCHES: dict = {}


def masked_launch(OUT_M, OUT_N, G, out_fp16, cbsz, blgp, i64_traverse=False, beta_is_one=False):
    """The masked chunked kernel, chunk 8, group_m 4, without an XCD remap."""
    key = (OUT_M, OUT_N, G, out_fp16, cbsz, blgp, i64_traverse, beta_is_one)
    launch = _MASKED_LAUNCHES.get(key)
    if launch is None:
        launch = _MASKED_LAUNCHES[key] = compile_grouped_tn_wgrad_masked(
            OUT_M=OUT_M,
            OUT_N=OUT_N,
            G=G,
            num_xcd=1,
            acc_mode="agpr",
            s2r_inline=True,
            out_fp16=out_fp16,
            cbsz=cbsz,
            blgp=blgp,
            group_m=4,
            store_cshuffle=True,
            chunk=8,
            i64_traverse=i64_traverse,
            beta_is_one=beta_is_one,
        )
    return launch


class _TimeAtBeta1(Bench):
    """Time the beta=1 builds of the (beta=0-checked) candidates: the read-back is a second operand stream over C,
    which reorders them. A candidate whose beta=1 build fails is scored inf; the masked fallback has no such build, so
    with it in the race every arm runs at beta=0."""

    def __init__(self, inner, beta1_of):
        self.inner, self.beta1_of = inner, beta1_of

    def times(self, launches, points):
        swapped = [self.beta1_of(l) for l in launches]
        if any(b is MASKED for b in swapped):
            return self.inner.times(launches, points)
        alive = [i for i, b in enumerate(swapped) if b is not None]
        if not alive:
            return self.inner.times(launches, points)
        t = self.inner.times([swapped[i] for i in alive], points)
        out = [[INF] * len(points) for _ in launches]
        for k, i in enumerate(alive):
            out[i] = t[k]
        return out


# Untuned, the reference stage still runs: a 4-wave base that does not build or stay finite for the shape falls back
# to masked.
TUNER = Op("grouped_gemm_fp8_tensorwise_variable_k", off="first_valid")
# The candidates sit closer together than one window-to-window drift: time them inside one interleaved window set,
# palindrome order, each kept at its fastest window.
RACE = Race.interleaved(5, 80, warmup=250, margin=RACE_MARGIN, compare="worst", check="match")


def splits(out_fp16, out_fp32, n):
    """Whether the 4-wave kernel may cut deep groups into pieces: for an fp32 out, and for an fp16 one whose rows the
    fold can read 16 bytes at once (n a multiple of 8; else that kernel does not build and the masked one, which
    stores such rows wrong, would run); never for a bfloat16 out, which the split computes wrong."""
    return out_fp32 or (out_fp16 and n % 8 == 0)


def balanced_groups(m_total, G, device):
    """``(group_offs, group_lens)`` int64 of ``m_total`` rows in ``G`` near-equal groups, as their int32 views."""
    base = m_total // G
    sizes = torch.full((G,), base, dtype=torch.int64, device=device)
    rem = m_total - base * G
    if rem:
        sizes[:rem] += 1
    offs = torch.zeros(G + 1, dtype=torch.int64, device=device)
    offs[1:] = sizes.cumsum(0)
    return offs.view(torch.int32), sizes.view(torch.int32)


def pick(
    key, OUT_M, OUT_N, G, out_fp16, cbsz, blgp, args, i64_traverse=False, out_fp32=False, beta_is_one=False
):
    """The entry of the pick at ``beta_is_one``, per static shape and formats, never per number of rows. Ranking runs
    at the caller's beta (the read-back reorders the candidates), and beta keys the artifact.

    Two stages: the reference is the first candidate that builds and stays finite (the first 4-wave one, then
    masked), then every 4-wave candidate that matches it is timed against it. i64 shapes take masked as reference.

    Deep groups are cut only where ``splits`` says so; main also cuts them for a bfloat16 out, where the result misses
    the contract's bound by up to 0.075 of the group's rms, and for an fp16 out with n % 8 != 0, where the 4-wave
    kernel does not build and the masked one stores rows wrong."""
    ncu = torch.cuda.get_device_properties(args[0].device).multi_processor_count
    wave4 = four_wave_candidates(OUT_M, OUT_N, G, ncu)
    split_ok = splits(out_fp16, out_fp32, OUT_N)

    def four_wave(gm, gn, xcd, aff, half, split, beta=False):
        return compile_grouped_tn_wgrad_4wave(
            OUT_M=OUT_M,
            OUT_N=OUT_N,
            G=G,
            out_fp16=out_fp16,
            cbsz=cbsz,
            blgp=blgp,
            num_xcd=xcd,
            group_m=gm,
            group_n=gn,
            xcd_aff=bool(aff),
            half_bnd=half,
            split_k=split and split_ok,
            beta_is_one=beta,
            out_fp32=out_fp32,
        )

    def masked(beta):
        launch = masked_launch(OUT_M, OUT_N, G, out_fp16, cbsz, blgp, i64_traverse, beta)

        def run(*a):  # the masked kernel takes neither the split-K scratch nor m_total
            return launch(*a[:7], a[-1])

        return run

    def finalize_of(cfg):
        if cfg == MASKED:
            return masked
        return lambda beta: four_wave(*cfg, beta=beta)

    ref_cands = [MASKED] if i64_traverse else [wave4[0], MASKED]
    cfg_of = {}

    def build(cfg):
        launch = finalize_of(cfg)(False)
        cfg_of[id(launch)] = cfg
        return launch

    def beta1_of(launch):
        cfg = cfg_of[id(launch)]
        if cfg == MASKED:
            return MASKED
        try:
            return four_wave(*cfg, beta=True)
        except Exception:  # noqa: BLE001 - this arm just is not timed
            return None

    def probe():
        lhs_live, rhs_live = args[0], args[1]
        m_total = lhs_live.shape[0]
        rows = G * max(1, m_total // G)
        # Production-magnitude operands: FP8 GEMM time is data and clock sensitive; zeros would misrank the arms.
        rng = torch.Generator(device=lhs_live.device).manual_seed(0)
        lhs = torch.empty((rows, OUT_M), device=lhs_live.device, dtype=lhs_live.dtype)
        rhs = torch.empty((rows, OUT_N), device=rhs_live.device, dtype=rhs_live.dtype)
        lhs.view(torch.uint8).random_(0, 64, generator=rng)
        rhs.view(torch.uint8).random_(0, 64, generator=rng)
        # Balanced load only: one strategy serves every runtime distribution, so none is tuned for.
        out = torch.empty_like(args[2])
        offs, lens = balanced_groups(rows, G, lhs_live.device)
        point = (
            lhs.view(torch.int8),
            rhs.view(torch.int8),
            out,
            *args[3:5],
            offs,
            lens,
            args[7],
            rows,
            args[-1],
        )
        return [Point(point, out)]

    race = RACE.timed_by(_TimeAtBeta1(RACE.bench, beta1_of)) if beta_is_one else RACE
    space = staged(
        Reference(lambda _prev: ref_cands, fallback=MASKED),
        # Gate every candidate numerically first, then time the survivors together.
        Refine(lambda ref: [ref] + [c for c in wave4 if c != ref], race),
        base=ref_cands[0],
    )
    res = TUNER.pick(key, space, probe=Synthetic(probe), build=build)
    return Entry(res.config, finalize_of(res.config)(beta_is_one), tuned=res.tuned)


def explain(shape: dict, precision: str, cus: int = 256) -> dict:
    """For ``python -m primus_turbo.kernels explain``: on a GPU of ``cus`` CUs (256 on MI355X), the configuration a shape
    runs where auto-tune is off (the first 4-wave candidate, unless it does not build), and the ones it races; for a
    bfloat16 out every candidate runs without the deep-K split (its last field)."""
    m, n, g, k = shape["m"], shape["n"], shape["g"], shape["k"]
    if m * k >= 1 << 32 or n * k >= 1 << 32:
        return {"source": "rule", "config": {"untuned": MASKED, "raced": [MASKED]}}
    cands = four_wave_candidates(m, n, g, cus)
    return {"source": "rule", "config": {"untuned": cands[0], "raced": list(cands), "fallback": MASKED}}
