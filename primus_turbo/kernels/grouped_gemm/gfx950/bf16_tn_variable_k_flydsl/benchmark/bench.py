###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx950/bf16_tn_variable_k_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels.grouped_gemm.gfx950.bf16_tn_variable_k_flydsl.benchmark.bench [--record]

One GPU (gfx950). For each shape and precision the Cell is checked against the reference on every split, then
timed on ragged groups in one interleaved run with the baselines:

  triton_persistent   the Triton backend, the default of the variable-K GEMM; it takes no padding rows, which are
                      therefore not in what is checked and timed for it

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import argparse
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  before the Triton kernels: an import cycle
from primus_turbo.kernels import _records as records
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm_variable_k as harness
from primus_turbo.kernels.grouped_gemm.gfx950.bf16_tn_variable_k_flydsl.src.entry import grouped_gemm_tn
from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import (
    grouped_gemm_variable_k_triton_kernel,
)

KERNEL = "grouped_gemm/gfx950/bf16_tn_variable_k_flydsl"
CELL_DIR = Path(__file__).resolve().parents[1]
LAYOUT = "TN"
PRECISIONS = ("bf16", "fp16")
SHAPES = [  # (g, m, n, k)
    (8, 2048, 7168, 32768),  # DeepSeek-V3, the weights of 8 experts, 4096 tokens each: first layer
    (8, 7168, 2048, 32768),  # and second layer
    (32, 2048, 7168, 131072),  # 32 experts
    (32, 7168, 2048, 131072),
    (32, 2048, 7168, 8192),  # 256 tokens per expert
    (16, 4096, 4096, 65536),
    (4, 256, 256, 1024),  # small: launch overhead dominates
    (5, 1000, 3000, 6400),  # m and n not multiples of a tile
]


def triton_persistent(a, b, offs, lens, out):
    grouped_gemm_variable_k_triton_kernel(a, b, offs, out=out)


BASELINES = {"triton_persistent": triton_persistent}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    parser.add_argument("--precision", choices=PRECISIONS, action="append")
    args = parser.parse_args()
    if tuple(torch.cuda.get_device_capability()) != (9, 5):
        sys.exit("this Cell is written and validated for gfx950")
    environment = records.environment(libraries=("flydsl", "triton"))
    command = " ".join(
        [f"python -m primus_turbo.kernels.{KERNEL.replace('/', '.')}.benchmark.bench", *sys.argv[1:]]
    )
    print(f"{KERNEL} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False
    for precision in args.precision or PRECISIONS:
        for g, m, n, k in SHAPES:
            shape = {"g": g, "m": m, "n": n, "k": k}
            verdict = harness.check(grouped_gemm_tn, shape, LAYOUT, precision)
            common = dict(command=command, layout=LAYOUT, precision=precision)
            if args.record:
                records.append(CELL_DIR, "validate", KERNEL, shape, verdict, environment, **common)
            if verdict["status"] != "pass":
                failed = True
                print(f"{precision} {g}x{m}x{n}x{k}: FAILED the correctness check, not timed: {verdict}")
                continue
            for name, fn in BASELINES.items():  # a baseline that is wrong is not a baseline
                if set(harness.check(fn, shape, LAYOUT, precision)["failed"]) - {"padded"}:
                    sys.exit(f"baseline {name} failed the correctness check on {precision} {shape}")
            stats = harness.bench({"cell": grouped_gemm_tn, **BASELINES}, shape, LAYOUT, precision)
            if args.record:
                common["protocol"] = harness.PROTOCOL["name"]
                records.append(CELL_DIR, "bench", KERNEL, shape, stats, environment, **common)
            cells = "  ".join(
                f"{name} {s['median_ns']:>10d} ns {harness.flops(shape) / s['median_ns'] / 1e3:7.1f}"
                for name, s in stats.items()
            )
            print(f"{precision} {g}x{m}x{n}x{k}  snr {float(verdict['metrics']['snr_db']):5.1f} dB  {cells}")
            torch.cuda.empty_cache()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
