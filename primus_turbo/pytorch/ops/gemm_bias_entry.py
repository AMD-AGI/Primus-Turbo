###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################
"""Entry point for GEMM-level accuracy tests (vs an FP64 reference) of the MXFP8 (E4M3) dense Linear training path.

``mxfp8_linear_fwd_bwd(x, w, g)`` runs one forward and one backward pass of Y = X . W^T the way the training framework
calls the Linear layer:

    y = primus_turbo.pytorch.ops.gemm_fp8(x, w, trans_a=False, trans_b=True, out_dtype=None,
                                          config=MX_BLOCKWISE, E4M3, block 32, E8M0 scales)
    y.backward(g)

For dims the dsv4up GEMM cannot take unpadded (e.g. hidden size 2880), ``gemm_fp8`` dispatches to the zero-padded
dsv4up path ``PaddedFP8GemmFunction``: one forward, one input-gradient (dgrad) and one weight-gradient (wgrad) GEMM.
With ``NUMBUG_SCHEME=s3`` each of the three GEMMs runs with the Scheme-3 sign randomization (random row / column
signs, alternating K-block signs with accumulator negation, output sign removed exactly).

Required environment (read at import time):
    PRIMUS_TURBO_FP8_BLOCK_KERNEL=dsv4up PRIMUS_TURBO_FP8_PAD=1 PRIMUS_TURBO_MXFP8_WGRAD_FUSE=0 NUMBUG_COUNT=1
    no sign scheme: NUMBUG_SCHEME unset
    Scheme 3:       NUMBUG_SCHEME=s3 NUMBUG_S3_FUSED=1   (NUMBUG_S3_FUSED unset: reference S3 path, same bits)
    Scheme 4:       NUMBUG_SCHEME=s4                     (in the GEMM main loop only; tile signs, device seed)

The caller must call ``scheme2.set_iteration(i)`` with a new ``i`` before every call, as a training loop does once per
step: the sign keys are derived from it, so every call gets fresh signs.

Checks on every call (``RuntimeError`` on failure):
    - exactly three FP8 GEMMs ran, in the order fwd, dgrad, wgrad, all on the padded dsv4up path
      (``dense_pad/dsv4up``) with the padded dims of this Linear;
    - each GEMM ran with the configured scheme (the coverage guards of ``scheme2`` also raise if an FP8 GEMM is
      reached outside the instrumented wrappers or with other scheme pieces);
    - with random signs: every sign vector of this call is new (not used by any earlier call) and about half of its
      entries are negative.
A one-line summary (calls, GEMMs checked, producer-signed operand hits / misses / fallbacks) is printed at exit.
"""
import atexit
import os

import torch

from primus_turbo.pytorch.core.low_precision import Float8QuantConfig, Format, ScaleDtype, ScalingGranularity
from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as _gimpl
from primus_turbo.pytorch.ops import gemm_fp8_pad as _pad
from primus_turbo.pytorch.ops import scheme2 as _s2
from primus_turbo.pytorch.ops.gemm_fp8 import gemm_fp8

__all__ = ["CONFIG", "mxfp8_linear_fwd_bwd", "STATS"]

CONFIG = Float8QuantConfig(granularity=ScalingGranularity.MX_BLOCKWISE, format=Format.E4M3, block_size=32,
                           scale_dtype=ScaleDtype.E8M0)
SCHEME = _s2.SCHEME or "plain"
STATS = dict(calls=0, gemms=0, sign_vectors=0, producer_hit=0, producer_miss=0, producer_fallback=0)
_SEEN = set()  # sign-vector hashes of all earlier calls
_ENV_OK = [False]
_LABEL = {(False, False): "plain", (True, False): "s2", (False, True): "s1", (True, True): "s3"}


def _check_env():
    if _ENV_OK[0]:
        return
    errs = []
    if not _pad._ON:
        errs.append("PRIMUS_TURBO_FP8_PAD=1 is required")
    if os.environ.get("PRIMUS_TURBO_MXFP8_WGRAD_FUSE") != "0":
        errs.append("PRIMUS_TURBO_MXFP8_WGRAD_FUSE=0 is required")
    if not _s2.COUNT:
        errs.append("NUMBUG_COUNT=1 is required (GEMM coverage checks)")
    if not _gimpl.enabled():
        errs.append("the dsv4up block-FP8 GEMM is not enabled (PRIMUS_TURBO_FP8_BLOCK_KERNEL=dsv4up)")
    if errs:
        raise RuntimeError("gemm_bias_entry: " + "; ".join(errs))
    _ENV_OK[0] = True


def _rup(v):
    return _pad._rup(v)


def _check_calls(calls, M, N, K):
    Np, Kp = _rup(N), _rup(K)
    want = [("fwd", (M, Np, Kp)), ("dgrad", (M, Kp, Np)), ("wgrad", (Np, Kp, M))]
    got = [(c["kind"], c["type"], c["backend"], (c["M"], c["N"], c["K"])) for c in calls]
    if got != [("dense", t, "dense_pad/dsv4up", d) for t, d in want]:
        raise RuntimeError(f"gemm_bias_entry: expected padded dsv4up fwd/dgrad/wgrad GEMMs {want}, ran {got}")
    for c in calls:
        lab = "s4" if c.get("tile") else _LABEL[(bool(c["rows"]), bool(c["alt"]))]
        if lab != SCHEME:
            raise RuntimeError(f"gemm_bias_entry: {c['type']} GEMM ran scheme {lab}, configured {SCHEME}")
    if _s2.DENSE_ROWS:
        hs = []
        for c in calls:
            for side in ("A", "B"):
                v = c[side]
                if not 0.45 <= v["frac_plus"] <= 0.55:
                    raise RuntimeError(f"gemm_bias_entry: {c['type']} {side} sign vector has {v['frac_plus']:.3f} "
                                       f"positive entries")
                hs.append(v["hash"])
        old = set(hs) & _SEEN
        if old:
            raise RuntimeError(f"gemm_bias_entry: {len(old)} sign vectors reused from an earlier call "
                               f"(call scheme2.set_iteration with a new value before every call)")
        a_side = [c["A"]["hash"] for c in calls]
        if len(set(a_side)) != len(a_side):
            raise RuntimeError("gemm_bias_entry: two GEMMs of one call share the activation-side sign vector")
        _SEEN.update(hs)
        STATS["sign_vectors"] += len(set(hs))


def mxfp8_linear_fwd_bwd(x: torch.Tensor, w: torch.Tensor, g: torch.Tensor):
    """x [M, K], w [N, K], g [M, N] (bf16) -> (y [M, N], dgrad [M, K], wgrad [N, K]), all bf16, through the training
    path (see module docstring)."""
    _check_env()
    M, K = x.shape
    N = w.shape[0]
    if not (w.shape[1] == K and tuple(g.shape) == (M, N)):
        raise ValueError(f"gemm_bias_entry: shapes x {tuple(x.shape)}, w {tuple(w.shape)}, g {tuple(g.shape)} "
                         "do not fit")
    n0 = len(_s2.LOG["calls"])
    _s2.LOG["on"] = True
    try:
        xx = x.detach().clone().requires_grad_(True)
        ww = torch.nn.Parameter(w.detach().clone())
        y = gemm_fp8(xx, ww, trans_a=False, trans_b=True, out_dtype=None, config=CONFIG)
        y.backward(g)
    finally:
        _s2.LOG["on"] = False
    _check_calls(_s2.LOG["calls"][n0:], M, N, K)
    STATS["calls"] += 1
    STATS["gemms"] += 3
    for k in ("hit", "miss", "fallback"):
        STATS["producer_" + k] += int(_s2.PRE_STATS.get(k, 0))
    return y.detach(), xx.grad.detach(), ww.grad.detach()


@atexit.register
def _summary():
    if STATS["calls"]:
        print(f"[gemm_bias_entry] scheme {SCHEME} (fused {bool(_s2.FUSED)}): {STATS['calls']} calls, {STATS['gemms']} "
              f"GEMMs checked on the padded dsv4up path; {STATS['sign_vectors']} sign vectors, all fresh; "
              f"producer-signed operands hit/miss/fallback {STATS['producer_hit']}/{STATS['producer_miss']}/"
              f"{STATS['producer_fallback']}", flush=True)
