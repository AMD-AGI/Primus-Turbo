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

"""The FlyDSL A6W6 GEMM on tilescale operands: ``out[M, N] = A @ B^T (+ bias)``, one entry, two kernels.

Tilescale FP6 operands (``primus_turbo.pytorch.core.tilescale``) are read by two FlyDSL kernels, byte for byte:

* the tilescale kernels (``ts_gemm_hybrid_kernel.ts_gemm_a6_generic``), one per K class, for the shapes their table serves
  (M, N multiples of 256, K a multiple of 512 from a class minimum; every buffer below 4 GiB);
* the MXFP6 GEMM's ``layout="kblk"`` kernel (``gemm_mxfp6_hybrid_kernel.gemm_mxfp6_kblk_hybrid_flydsl_kernel``) for any M, N, K
  multiple of 256: a tilescale FP6 buffer is its C0 plane ``[R/16, K/128, 16, 64]`` followed by its C1 plane
  ``[R/32, K/128, 32, 32]`` (``kblk_planes``), and the tilescale scale slab (roles A and B at interleave 0) is the
  MXFP4 kernel's packed scale layout at the 256 tile with the B interleave off (``preshuffle_mxfp6_scales``), so
  the kernel reads both where they are: it is launched on their addresses (``gemm_mxfp6_kblk_launch``). Outputs of
  2 GiB or more run in row chunks (a 256-row tile is one contiguous range of C0, of C1 and of the scale slab).

Both round each output once (fp32 sum, ``+ bias`` in fp32, one RNE to bf16) and give the same bits.

Which one runs is FlyDSL kernel-level autotune (``primus_turbo.flydsl.autotune``, op ``gemm_mxfp6_tilescale``):

* candidates: the tilescale kernel where the caller says one serves the shape (``ts_kcls``), and ``kblk`` with one
  tile per workgroup (the only kind it has) where it takes the shape;
* base: the first candidate (the tilescale kernel where it serves, ``kblk`` elsewhere). With
  ``PRIMUS_TURBO_AUTO_TUNE`` off, and under CUDA-graph capture or ``torch.compile`` tracing, the base runs and
  nothing is timed;
* race: the other candidate must match the base's output bit for bit (``_SameBits``) and beat it by
  ``_KBLK_MARGIN``; the pick is per (device, M, N, K, bias) for the process.

``_KBLK_MARGIN`` is the only win margin: the MXFP6 backend race (FLYDSL against AITER, on AITER's layout) uses
Turbo's dispatcher as it is.
"""

import contextlib
import functools
from typing import Optional

import torch

from primus_turbo.flydsl.autotune import Op, Race, Refine, staged
from primus_turbo.flydsl.autotune.engine import Entry
from primus_turbo.flydsl.autotune.policies import Point, Probe, ReferenceCheck
from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_kernel import (
    gemm_mxfp6_check_shape,
    gemm_mxfp6_kblk_launch,
)
from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_kernel import ts_gemm_a6_generic

__all__ = [
    "TS_KERNEL",
    "KBLK",
    "gemm_mxfp6_tilescale_candidates",
    "gemm_mxfp6_tilescale_flydsl_kernel",
    "kblk_takes",
]

TS_KERNEL = "tilescale"
KBLK = "kblk"

# One kblk launch writes less than 2 GiB of output (32-bit buffer offsets), so larger outputs run in row chunks.
_MAX_OUT_BYTES = 1 << 31
_TILE = 256
# A challenger to the base has to be this much faster (the MXFP4 GEMM's whole-loop margin, `_MXFP4_WL_MARGIN`).
_KBLK_MARGIN = 1.02


def _chunk_rows(n: int) -> int:
    return (_MAX_OUT_BYTES - 1) // (n * 2) // _TILE * _TILE


def kblk_takes(m: int, n: int, k: int) -> bool:
    """Whether the ``kblk`` entry runs ``[m, n] = A[m, k] @ B[n, k]^T`` on tilescale operands (row-chunked past
    2 GiB of output). Plain arithmetic."""
    if m <= 0 or n <= 0 or m % _TILE or n % _TILE or k % _TILE:
        return False
    rows = min(m, _chunk_rows(n))
    return rows > 0 and gemm_mxfp6_check_shape(rows, n, k, layout="kblk") is None


@functools.lru_cache(maxsize=4096)
def gemm_mxfp6_tilescale_candidates(m: int, n: int, k: int, ts_kcls: Optional[int]) -> tuple:
    """The kernels that may run this GEMM, base first: ``TS_KERNEL`` when ``ts_kcls`` names the tilescale kernel's
    K class, then ``KBLK`` where it takes the shape."""
    cands = (TS_KERNEL,) if ts_kcls is not None else ()
    return cands + ((KBLK,) if kblk_takes(m, n, k) else ())


def _run_ts(a, a_scale, b, b_scale, out, k, bias, ts_kcls, b_c1=None) -> None:
    ts_gemm_a6_generic(a, a_scale, b, b_scale, out, k, kcls=ts_kcls, bias=bias, b_c1=b_c1)


def _run_kblk(a, a_scale, b, b_scale, out, k, bias, ts_kcls, b_c1=None) -> None:
    m, n = out.shape
    # A tilescale FP6 buffer is its C0 plane [R/16, K/128, 16, 64] followed by its C1 plane [R/32, K/128, 32, 32];
    # rows m0..m1 (256-row tiles) are one byte range of each, and of the int32 scale slab and of C.
    pa, pb, psa, psb, po = a.data_ptr(), b.data_ptr(), a_scale.data_ptr(), b_scale.data_ptr(), out.data_ptr()
    pbias = None if bias is None else bias.data_ptr()
    pb1 = pb + n * k // 2 if b_c1 is None else b_c1.data_ptr()
    dev = out.device
    rows = min(m, _chunk_rows(n))
    for m0 in range(0, m, rows):
        m1 = min(m, m0 + rows)
        gemm_mxfp6_kblk_launch(
            pa + m0 * k // 2,
            pa + m * k // 2 + m0 * k // 4,
            psa + m0 * k // 128 * 4,
            pb,
            pb1,
            psb,
            po + m0 * n * 2,
            m1 - m0,
            n,
            k,
            pbias,
            dev,
        )


_RUN = {TS_KERNEL: _run_ts, KBLK: _run_kblk}


class _SameBits(ReferenceCheck):
    """A candidate stays in the race only if its output equals the base's bit for bit: the kernel choice never
    changes the result."""

    def reference(self, launch, points):
        refs = []
        for p in points:
            p.out.zero_()
            launch(*p.args)
            torch.cuda.synchronize()
            refs.append(p.out.clone())
        return refs

    def check(self, launch, points, ref=None) -> bool:
        for p, r in zip(points, ref):
            p.out.zero_()
            launch(*p.args)
            torch.cuda.synchronize()
            if not torch.equal(p.out, r):
                return False
        return True


class _OnScratch(Probe):
    """The caller's operands with a scratch output, made only when a race runs."""

    def __init__(self, args):
        self._args = args

    @contextlib.contextmanager
    def points(self):
        out = torch.empty_like(self._args[4])
        yield [Point(self._args[:4] + (out,) + self._args[5:], out)]


_RACE = Race.interleaved(8, 20, warmup=5, palindrome=False, margin=1 / _KBLK_MARGIN, check=_SameBits())
_GEMM_MXFP6_TILESCALE = Op("gemm_mxfp6_tilescale")


def _make(ekey, cands, args) -> Entry:
    space = staged(Refine(lambda _prev: list(cands), _RACE), base=cands[0])
    res = _GEMM_MXFP6_TILESCALE.pick(ekey, space, probe=_OnScratch(args), build=lambda cfg: _RUN[cfg])
    return Entry(res.config, _RUN[res.config], tuned=res.tuned)


def gemm_mxfp6_tilescale_flydsl_kernel(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    k: int,
    *,
    ts_kcls: Optional[int],
    bias: Optional[torch.Tensor] = None,
    b_c1: Optional[torch.Tensor] = None,
) -> None:
    """``out[M, N] = A @ B^T (+ bias)`` on tilescale FP6 operands (``a`` packed as role A, ``b`` as role B, scales
    at interleave 0), M and N from ``out`` (bf16, contiguous), stored with beta = 0. ``b_c1``: B's C1 plane as its own
    buffer, ``b`` then being its C0 plane only (a weight whose planes were all-gathered apart, ``gemm_fp6_planes_impl``).

    ``ts_kcls``: the K class of the tilescale kernel that serves this GEMM (``gemm_tilescale_utils``), or None
    where none does; ``kblk`` then runs it. The caller has checked the operands (sizes, alignment, device)."""
    m, n = out.shape
    cands = gemm_mxfp6_tilescale_candidates(m, n, k, ts_kcls)
    if not cands:
        raise ValueError(f"no FlyDSL MXFP6 kernel reads tilescale operands for M={m} N={n} K={k}")
    args = (a, a_scale, b, b_scale, out, k, bias, ts_kcls, b_c1)
    if len(cands) == 1:
        _RUN[cands[0]](*args)
        return
    ekey = (out.device.index, m, n, k, bias is not None, ts_kcls)
    entry = _GEMM_MXFP6_TILESCALE.entry(ekey, lambda: _make(ekey, cands, args))
    entry.raw(*args)
