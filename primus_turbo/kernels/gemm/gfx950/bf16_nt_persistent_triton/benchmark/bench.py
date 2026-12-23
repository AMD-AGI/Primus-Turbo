###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/bf16_nt_persistent_triton with the GEMM harness (protocol gemm-latency-v1).

    python -m primus_turbo.kernels.gemm.gfx950.bf16_nt_persistent_triton.benchmark.bench [--record]

One GPU (gfx950). For each shape and precision the Cell is checked against the reference, then
timed in one interleaved run with the baselines:

  production_triton   primus_turbo.triton.gemm.gemm_kernel.gemm_triton_kernel, which this Cell copies
  hipblaslt           the production hipBLASLt GEMM (the default backend of turbo.ops.gemm)
  torch_matmul        torch.matmul(a, b.T, out=out)

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import argparse
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides hipblaslt_gemm
from primus_turbo.kernels.gemm.gfx950.bf16_nt_persistent_triton.src.entry import gemm_nt
from primus_turbo.ops import gemm as harness
from primus_turbo.ops import records
from primus_turbo.triton.gemm.gemm_kernel import gemm_triton_kernel

KERNEL = "gemm/gfx950/bf16_nt_persistent_triton"
CELL_DIR = Path(__file__).resolve().parents[1]
LAYOUT = "NT"
PRECISIONS = ("bf16", "fp16")  # the Cell's, not every precision of the harness
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),  # the top of the claimed range
    (256, 256, 256),  # small: launch overhead dominates
    (1000, 3000, 500),  # no dimension a multiple of a tile
]


def production_triton(a, b, out):
    gemm_triton_kernel(a, b, False, True, out.dtype, False, out=out)


def hipblaslt(a, b, out):
    torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(a, b, out.dtype, False, True, False, 0.0, out)


def torch_matmul(a, b, out):
    torch.matmul(a, b.t(), out=out)


BASELINES = {"production_triton": production_triton, "hipblaslt": hipblaslt, "torch_matmul": torch_matmul}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    parser.add_argument("--precision", choices=PRECISIONS, action="append")
    args = parser.parse_args()
    if tuple(torch.cuda.get_device_capability()) != (9, 5):
        sys.exit("this Cell is written and validated for gfx950")
    environment = records.environment(libraries=("triton", "origami"))
    command = " ".join(
        [
            "python -m primus_turbo.kernels.gemm.gfx950.bf16_nt_persistent_triton.benchmark.bench",
            *sys.argv[1:],
        ]
    )
    print(f"{KERNEL} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False
    for precision in args.precision or PRECISIONS:
        for m, n, k in SHAPES:
            shape = {"m": m, "n": n, "k": k}
            verdict = harness.check(gemm_nt, shape, LAYOUT, precision)
            if args.record:
                records.append(
                    CELL_DIR,
                    "validate",
                    KERNEL,
                    shape,
                    verdict,
                    environment,
                    command=command,
                    layout=LAYOUT,
                    precision=precision,
                )
            if verdict["status"] != "pass":
                failed = True
                print(f"{precision} {m}x{n}x{k}: FAILED the correctness check, not timed: {verdict}")
                continue
            for name, fn in BASELINES.items():  # a baseline that is wrong is not a baseline
                if harness.check(fn, shape, LAYOUT, precision)["status"] != "pass":
                    sys.exit(f"baseline {name} failed the correctness check on {precision} {shape}")
            stats = harness.bench({"cell": gemm_nt, **BASELINES}, shape, LAYOUT, precision)
            if args.record:
                records.append(
                    CELL_DIR,
                    "bench",
                    KERNEL,
                    shape,
                    stats,
                    environment,
                    command=command,
                    layout=LAYOUT,
                    precision=precision,
                    protocol=harness.PROTOCOL["name"],
                )
            cells = "  ".join(
                f"{name} {s['median_ns']:>10d} ns {harness.flops(shape) / s['median_ns'] / 1e3:7.1f}"
                for name, s in stats.items()
            )
            print(
                f"{precision} {m:>5d}x{n:>5d}x{k:>5d}  snr {float(verdict['metrics']['snr_db']):5.1f} dB  {cells}"
            )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
