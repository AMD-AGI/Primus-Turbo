###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/bf16_nt_hipkittens with the GEMM harness (protocol gemm-latency-v1).

    python -m primus_turbo.kernels.gemm.gfx950.bf16_nt_hipkittens.benchmark.bench [--record]

One GPU (gfx950). For each shape the Cell is checked against the reference, then timed in one
interleaved run with the baselines:

  production_zero        primus_turbo.pytorch.ops.zero_gemm.zero_gemm, the tile this Cell copies
  production_hipblaslt   the production hipBLASLt GEMM (the default backend of turbo.ops.gemm)
  torch_matmul           torch.matmul on the same operands

``--record`` appends a validate and a bench record per case to the Cell's results.jsonl.
"""

import argparse
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides hipblaslt_gemm
from primus_turbo import kernels
from primus_turbo.kernels import _records as records
from primus_turbo.kernels.gemm._harness import gemm as harness
from primus_turbo.pytorch.ops.zero_gemm import zero_gemm

KERNEL = "gemm/gfx950/bf16_nt_hipkittens"
CELL_DIR = Path(__file__).resolve().parents[1]
LAYOUTS = ("NT",)
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),  # the top of the claimed range
    (256, 256, 256),  # small: launch overhead dominates
    (1024, 3000, 504),  # n and k not multiples of a tile
]
TRANSPOSE = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}


def baselines(layout):
    trans_a, trans_b = TRANSPOSE[layout]

    def production_hipblaslt(a, b, out):
        torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(
            a, b, out.dtype, trans_a, trans_b, False, 0.0, out
        )

    def torch_matmul(a, b, out):
        torch.matmul(a.t() if trans_a else a, b.t() if trans_b else b, out=out)

    def production_zero(a, b, out):
        zero_gemm(a, b, out=out)

    return {
        "production_zero": production_zero,
        "production_hipblaslt": production_hipblaslt,
        "torch_matmul": torch_matmul,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    args = parser.parse_args()
    if tuple(torch.cuda.get_device_capability()) != (9, 5):
        sys.exit("this Cell is written and validated for gfx950")
    environment = records.environment()
    command = " ".join(
        ["python -m primus_turbo.kernels.gemm.gfx950.bf16_nt_hipkittens.benchmark.bench", *sys.argv[1:]]
    )
    print(f"{KERNEL} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False
    for layout in LAYOUTS:
        cell_fn, others = kernels.entry(KERNEL), baselines(layout)
        for precision in ("bf16",):
            for m, n, k in SHAPES:
                shape = {"m": m, "n": n, "k": k}
                verdict = harness.check(cell_fn, shape, layout, precision)
                if args.record:
                    records.append(
                        CELL_DIR, "validate", KERNEL, shape, verdict, environment,
                        command=command, layout=layout, precision=precision,
                    )  # fmt: skip
                if verdict["status"] != "pass":
                    failed = True
                    print(
                        f"{layout} {precision} {m}x{n}x{k}: FAILED the correctness check, not timed: {verdict}"
                    )
                    continue
                for name, fn in others.items():  # a baseline that is wrong is not a baseline
                    if harness.check(fn, shape, layout, precision)["status"] != "pass":
                        sys.exit(
                            f"baseline {name} failed the correctness check on {layout} {precision} {shape}"
                        )
                stats = harness.bench({"cell": cell_fn, **others}, shape, layout, precision)
                if args.record:
                    records.append(
                        CELL_DIR, "bench", KERNEL, shape, stats, environment,
                        command=command, layout=layout, precision=precision, protocol=harness.PROTOCOL["name"],
                    )  # fmt: skip
                cells = "  ".join(
                    f"{name} {s['median_ns']:>10d} ns {harness.flops(shape) / s['median_ns'] / 1e3:7.1f}"
                    for name, s in stats.items()
                )
                print(
                    f"{layout} {precision} {m:>5d}x{n:>5d}x{k:>5d}  snr {float(verdict['metrics']['snr_db']):5.1f} dB  {cells}"
                )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
