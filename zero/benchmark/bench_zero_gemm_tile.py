###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* GEMM tile (``zero/csrc/gemm``) alone on one GPU: the baseline metric of its optimization,
on the GEMMs the Zero* collective GEMMs run in training.

For every layer of benchmark/ops/training/bench_ag_gemm_gfx1250.py (``all_gather(a) @ w.T``: ``seq``
gathered rows, this rank's ``N / tp`` weight rows) and of bench_gemm_rs_gfx1250.py (``a @ w.T`` before
the reduce-scatter: ``seq`` rows, ``K / tp`` input features) and every ``--seq``, columns (us, the
launch queued behind a GPU sleep so host time is hidden, median of iterations; TFLOPS from the median):

    hip       ``zero_gemm`` on the default tile (or ``--tile``)
    hip_tf    its TFLOPS
    blaslt    ``torch.matmul`` (hipBLASLt)
    flydsl    FlyDSL's grouped NT GEMM on one group (``grouped_gemm_bf16_nt_flydsl_kernel``), the GEMM
              family of the FlyDSL Zero* backend; skipped with ``--no-flydsl``
    err       max abs difference of ``hip`` from ``blaslt``

A column whose op fails on a shape shows nan. ``--json`` prints one JSON line per shape, the record a
kernel-optimize campaign compares rounds by; ``geomean`` closes the table (hip us and TFLOPS).

    python zero/benchmark/bench_zero_gemm_tile.py [--tp 4] [--seq 16384 32768] [--json]
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark" / "ops" / "training"))
from bench_ag_gemm_gfx1250 import LAYERS as AG_LAYERS
from bench_gemm_rs_gfx1250 import LAYERS as RS_LAYERS

from primus_turbo.zero.collective_gemm import gemm_tiles, zero_gemm


def timeit(fn, warmup=5, iters=30):
    times = []
    for it in range(warmup + iters):
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            times.append(start.elapsed_time(end) * 1e3)
    return statistics.median(times)


def _try(fn):
    try:
        return fn()
    except Exception as e:  # a column an op cannot serve stays nan
        print(f"  ({type(e).__name__}: {str(e).splitlines()[0][:120]})")
        return float("nan")


def shapes(tp, seqs):
    """(layer, seq, M, N, K) of every GEMM the collective benches run at this TP size."""
    for layer, (K, n_total) in AG_LAYERS.items():
        for seq in seqs:
            yield f"ag {layer}", seq, seq, n_total // tp, K
    for layer, (N, k_total) in RS_LAYERS.items():
        for seq in seqs:
            yield f"rs {layer}", seq, seq, N, k_total // tp


def bench_shape(M, N, K, tile, flydsl):
    # real data: a GEMM over zeros draws less power and runs faster on MI455X
    a = (torch.randn(M, K, device="cuda") * 0.02).bfloat16()
    w = (torch.randn(N, K, device="cuda") * 0.02).bfloat16()
    out = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    t = {}
    t["hip"] = _try(lambda: timeit(lambda: zero_gemm(a, w, out=out, tile=tile)))
    t["hip_tf"] = 2 * M * N * K / (t["hip"] * 1e-6) / 1e12
    ref = torch.empty_like(out)
    t["blaslt"] = _try(lambda: timeit(lambda: torch.matmul(a, w.t(), out=ref)))
    t["err"] = _try(lambda: (zero_gemm(a, w, tile=tile).float() - (a @ w.t()).float()).abs().max().item())
    t["flydsl"] = float("nan")
    if flydsl:
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
            grouped_gemm_bf16_nt_flydsl_kernel,
        )

        w3 = w.unsqueeze(0)
        offs = torch.tensor([0, M], dtype=torch.int64, device="cuda")
        t["flydsl"] = _try(lambda: timeit(lambda: grouped_gemm_bf16_nt_flydsl_kernel(a, w3, offs)))
    return t


COLS = ("hip", "hip_tf", "blaslt", "flydsl", "err")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tp", type=int, default=4, help="tensor-parallel size the shapes are split for")
    parser.add_argument(
        "--seq", nargs="+", type=int, default=[16384, 32768], help="tokens of the whole sequence"
    )
    parser.add_argument(
        "--tile",
        nargs=5,
        type=int,
        default=None,
        help="tile_m tile_n tile_k warps_m warps_n (default: the first)",
    )
    parser.add_argument(
        "--layers", nargs="+", default=None, help="only these rows (substring match on the name)"
    )
    parser.add_argument("--no-flydsl", action="store_true", help="skip the FlyDSL column")
    parser.add_argument("--json", action="store_true", help="also print one JSON line per shape")
    args = parser.parse_args()
    tile = tuple(args.tile) if args.tile else gemm_tiles()[0]
    print(f"tile {tile}, tp {args.tp}")
    print(f"{'layer':<26}{'seq':>7}{'M':>7}{'N':>7}{'K':>6}" + "".join(f"{c:>9}" for c in COLS))
    hip_us, hip_tf = [], []
    for layer, seq, M, N, K in shapes(args.tp, args.seq):
        if args.layers and not any(s in layer for s in args.layers):
            continue
        t = bench_shape(M, N, K, tile, not args.no_flydsl)
        row = "".join(f"{t[c]:>9.3g}" if c == "err" else f"{t[c]:>9.1f}" for c in COLS)
        print(f"{layer:<26}{seq:>7}{M:>7}{N:>7}{K:>6}" + row)
        if args.json:
            print("JSON " + json.dumps(dict(layer=layer, seq=seq, tp=args.tp, M=M, N=N, K=K, tile=tile, **t)))
        if math.isfinite(t["hip"]):
            hip_us.append(t["hip"])
            hip_tf.append(t["hip_tf"])
        torch.cuda.empty_cache()
    if hip_us:
        print(
            f"geomean hip {statistics.geometric_mean(hip_us):.1f} us, {statistics.geometric_mean(hip_tf):.1f} TFLOPS"
        )


if __name__ == "__main__":
    main()
