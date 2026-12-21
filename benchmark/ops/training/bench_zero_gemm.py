###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero GEMM tile (``csrc/kernels/zero/gemm``) alone on one GPU, on the GEMMs the Zero collective
GEMMs run in training.

For every tensor-parallel layer in AG_LAYERS (``all_gather(a) @ w.T``: ``seq`` gathered rows, this
rank's ``N / tp`` weight rows) and RS_LAYERS (``a @ w.T`` before the reduce-scatter: ``seq`` rows,
``K / tp`` input features), and every ``--seq``, columns (us, the launch queued behind a GPU sleep so host time is hidden, median of
iterations; TFLOPS from the median):

    zero      ``zero_gemm`` on the default tile (or ``--tile``)
    flydsl    FlyDSL's grouped NT GEMM on one group (``grouped_gemm_bf16_nt_flydsl_kernel``)
    blaslt    ``torch.matmul`` (hipBLASLt)
    z/blaslt  zero / blaslt: below 1, the Zero GEMM is faster
    zero_tf   TFLOPS of ``zero``
    err       max abs difference of ``zero`` from ``blaslt``

``--no-flydsl`` skips the FlyDSL column. A column whose op fails on a shape shows nan. ``--json``
prints one JSON line per shape; ``geomean`` closes the table.

    python benchmark/ops/training/bench_zero_gemm.py [--tp 4] [--seq 16384 32768] [--json]
"""

import argparse
import json
import math
import statistics

import torch

from primus_turbo.pytorch.ops.zero_gemm import gemm_tiles, zero_gemm

# (name, hidden, column-parallel output features before the TP split)
AG_LAYERS = {
    "llama3-70b qkv": (8192, (64 + 2 * 8) * 128),
    "llama3-70b gate_up": (8192, 2 * 28672),
    "llama3-8b qkv": (4096, (32 + 2 * 8) * 128),
    "llama3-8b gate_up": (4096, 2 * 14336),
    "qwen2.5-32b gate_up": (5120, 2 * 27648),
}
# (name, hidden = output features, row-parallel input features before the TP split)
RS_LAYERS = {
    "llama3-70b o_proj": (8192, 8192),
    "llama3-70b down": (8192, 28672),
    "llama3-8b o_proj": (4096, 4096),
    "llama3-8b down": (4096, 14336),
    "qwen2.5-32b down": (5120, 27648),
}

COLS = ("zero", "flydsl", "blaslt", "z/blaslt", "zero_tf", "err")
FORMATS = {"z/blaslt": ".3f", "err": ".3g"}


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
    ref = torch.empty_like(out)
    t = dict.fromkeys(COLS, float("nan"))
    t["blaslt"] = _try(lambda: timeit(lambda: torch.matmul(a, w.t(), out=ref)))
    t["zero"] = _try(lambda: timeit(lambda: zero_gemm(a, w, out=out, tile=tile)))
    t["zero_tf"] = 2 * M * N * K / (t["zero"] * 1e-6) / 1e12
    t["z/blaslt"] = t["zero"] / t["blaslt"]
    t["err"] = _try(lambda: (zero_gemm(a, w, tile=tile).float() - ref.float()).abs().max().item())
    if flydsl:
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
            grouped_gemm_bf16_nt_flydsl_kernel,
        )

        offs = torch.tensor([0, M], dtype=torch.int64, device="cuda")
        t["flydsl"] = _try(
            lambda: timeit(lambda: grouped_gemm_bf16_nt_flydsl_kernel(a, w.unsqueeze(0), offs))
        )
    return t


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
    print(f"{'layer':<26}{'seq':>7}{'M':>7}{'N':>7}{'K':>6}" + "".join(f"{c:>10}" for c in COLS))
    seen = {c: [] for c in ("zero", "zero_tf", "flydsl", "blaslt", "z/blaslt")}
    for layer, seq, M, N, K in shapes(args.tp, args.seq):
        if args.layers and not any(s in layer for s in args.layers):
            continue
        t = bench_shape(M, N, K, tile, not args.no_flydsl)
        row = "".join(f"{t[c]:>10{FORMATS.get(c, '.1f')}}" for c in COLS)
        print(f"{layer:<26}{seq:>7}{M:>7}{N:>7}{K:>6}" + row, flush=True)
        if args.json:
            print("JSON " + json.dumps(dict(layer=layer, seq=seq, tp=args.tp, M=M, N=N, K=K, tile=tile, **t)))
        for c, values in seen.items():
            if math.isfinite(t[c]):
                values.append(t[c])
        torch.cuda.empty_cache()
    g = {c: statistics.geometric_mean(v) if v else float("nan") for c, v in seen.items()}
    print(
        f"geomean zero {g['zero']:.1f} us, {g['zero_tf']:.1f} TFLOPS; flydsl {g['flydsl']:.1f} us; "
        f"hipBLASLt {g['blaslt']:.1f} us, zero/hipBLASLt {g['z/blaslt']:.3f}"
    )


if __name__ == "__main__":
    main()
