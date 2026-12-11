###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark the gfx1250 FlyDSL bf16 dense GEMM (``gemm``'s ``BackendType.FLYDSL``) against hipBLASLt and
Triton on MI455X: the forward NT GEMM ``out = a @ b.T`` through ``turbo.ops.gemm``, the backend pinned.

Shapes (``--shapes``):

  tp4     one GPU's GEMMs of Llama 3 8B / 70B and Qwen2.5 32B under TP4 at seq 16384 and 32768: the
          column-parallel qkv / gate_up (N / 4) and the row-parallel o_proj / down (K / 4)
  models  ``bench_gemm_turbo.py``'s dense-model shapes (``config.DenseModelConfigs``)

Timing (``--protocol``), per launch, after a host sync and a 2 ms GPU sleep that hides the host's dispatch:

  sleep   an event pair around the launch (the inputs warm in L2 from the previous launch)
  flush   the same, with a write of max(4 x L2, 512 MB) ahead of the sleep: a cold L2 and MALL

5 warmup launches, the median of 30. Each backend's output is checked against an fp32 reference first.

Usage, one shard per GPU::

    python benchmark/ops/training/bench_gemm_flydsl_gfx1250.py
    for i in 0 1 2 3; do HIP_VISIBLE_DEVICES=$i python benchmark/ops/training/bench_gemm_flydsl_gfx1250.py \\
        --shapes all --num-shards 4 --shard-id $i -o flydsl_gemm.part-$i.csv & done; wait
"""

import argparse
import math
import statistics

import pandas as pd
import torch
from config import DenseModelConfigs, gen_gemm_test_cases
from tabulate import tabulate

import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.pytorch.core.utils import is_gfx1250

TP, TP4_SEQS = 4, (16384, 32768)
# hidden, output features of the column-parallel projections
COLUMN_PARALLEL = {
    "llama3-70b qkv": (8192, (64 + 2 * 8) * 128),
    "llama3-70b gate_up": (8192, 2 * 28672),
    "llama3-8b qkv": (4096, (32 + 2 * 8) * 128),
    "llama3-8b gate_up": (4096, 2 * 14336),
    "qwen2.5-32b gate_up": (5120, 2 * 27648),
}
# hidden, input features of the row-parallel projections
ROW_PARALLEL = {
    "llama3-70b o_proj": (8192, 8192),
    "llama3-70b down": (8192, 28672),
    "llama3-8b o_proj": (4096, 4096),
    "llama3-8b down": (4096, 14336),
    "qwen2.5-32b down": (5120, 27648),
}
BACKENDS = {"flydsl": BackendType.FLYDSL, "hipblaslt": BackendType.HIPBLASLT, "triton": BackendType.TRITON}


def tp4_shapes():
    shapes = [(f"{l} {s}", s, n // TP, k) for l, (k, n) in COLUMN_PARALLEL.items() for s in TP4_SEQS]
    return shapes + [(f"{l} {s}", s, n, k // TP) for l, (n, k) in ROW_PARALLEL.items() for s in TP4_SEQS]


def model_shapes():
    shapes = []
    for model, cfg in DenseModelConfigs.items():
        for M, N, K in gen_gemm_test_cases(cfg):
            shapes.append((f"{model} {M}x{N}x{K}", M, N, K))
    return shapes


class Flusher:
    def __init__(self):
        l2 = torch.cuda.get_device_properties(0).L2_cache_size
        free, _ = torch.cuda.mem_get_info()
        size = min(max(4 * l2, 512 << 20), free // 4) // 16 * 16
        self.buf = torch.empty(size // 4, dtype=torch.int32, device="cuda")

    def __call__(self):
        self.buf.fill_(-1515870811)  # 0xA5A5A5A5


def time_ms(fn, flush=None, warmup=5, iters=30):
    times = []
    for it in range(warmup + iters):
        torch.cuda.synchronize()
        if flush is not None:
            flush()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            times.append(start.elapsed_time(end))
    return statistics.median(times)


def bench_shape(name, M, N, K, backends, protocols, flusher):
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(M, K, device="cuda", generator=g).to(torch.bfloat16)
    b = (torch.randn(N, K, device="cuda", generator=g) * K**-0.5).to(torch.bfloat16)
    ref = a.float() @ b.float().T
    tflop = 2 * M * N * K / 1e12
    rows = []
    for label in backends:
        GlobalBackendManager.set_gemm_backend(BACKENDS[label], PrecisionType.BF16_FP16_FP32)
        row = {"shape": name, "M": M, "N": N, "K": K, "backend": label}
        try:
            out = turbo.ops.gemm(a, b, trans_b=True)
            row["correct"] = bool(torch.allclose(out.float(), ref, rtol=1e-2, atol=1e-2))
            fn = lambda: turbo.ops.gemm(a, b, trans_b=True)  # noqa: E731
            for proto in protocols:
                ms = time_ms(fn, flusher if proto == "flush" else None)
                row[f"{proto}_us"] = ms * 1e3
                row[f"{proto}_tflops"] = tflop / (ms * 1e-3)
        except Exception as e:  # noqa: BLE001 -- a backend that cannot take the shape is reported, not fatal
            row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
        finally:
            GlobalBackendManager.reset()
        rows.append(row)
        print(row, flush=True)
    del ref
    return rows


def geomean(values):
    values = [v for v in values if v == v and v > 0]
    return math.exp(sum(map(math.log, values)) / len(values)) if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shapes", choices=["tp4", "models", "all"], default="tp4")
    parser.add_argument(
        "--backends", default="flydsl,hipblaslt,triton", help="comma-separated: " + ",".join(BACKENDS)
    )
    parser.add_argument("--protocol", choices=["sleep", "flush", "both"], default="both")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--output", "-o", default=None, help="CSV file")
    args = parser.parse_args()
    assert is_gfx1250(), "the FlyDSL backend is gfx1250 (MI455X) only"
    assert 0 <= args.shard_id < args.num_shards

    shapes = {"tp4": tp4_shapes, "models": model_shapes}
    names = ("tp4", "models") if args.shapes == "all" else (args.shapes,)
    cases = [c for n in names for c in shapes[n]()][args.shard_id :: args.num_shards]
    backends = args.backends.split(",")
    protocols = ("sleep", "flush") if args.protocol == "both" else (args.protocol,)
    flusher = Flusher() if "flush" in protocols else None

    rows = []
    for case in cases:
        rows += bench_shape(*case, backends, protocols, flusher)
    df = pd.DataFrame(rows)
    cols = ["shape", "backend", "correct"] + [f"{p}_tflops" for p in protocols]
    print(tabulate(df[[c for c in cols if c in df]], headers="keys", tablefmt="github", floatfmt=".0f"))
    for proto in protocols:
        key = f"{proto}_tflops"
        if key not in df:
            continue
        means = {be: geomean(df[df.backend == be][key].tolist()) for be in backends}
        print(f"geomean {proto} TFLOPS: " + ", ".join(f"{be} {v:.0f}" for be, v in means.items()))
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
