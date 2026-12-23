###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/fp8_nt_tensorwise_persistent_triton against its baselines, in one run.

    python -m primus_turbo.kernels.gemm.gfx950.fp8_nt_tensorwise_persistent_triton.benchmark.bench [--record]

Baselines, on the same FP8 operands and the same GPU: the production Triton FP8 GEMM this Cell was
copied from, and the production hipBLASLt FP8 GEMM. Every kernel is checked against the harness
reference first and only timed when it passes. Needs one gfx950 GPU that nothing else uses.
``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import argparse
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides hipblaslt_gemm_fp8
from primus_turbo.kernels import _records as records
from primus_turbo.kernels.gemm._harness import gemm_fp8_tensorwise as harness
from primus_turbo.kernels.gemm.gfx950.fp8_nt_tensorwise_persistent_triton.src.entry import (
    gemm_fp8_nt,
)
from primus_turbo.triton.gemm.gemm_fp8_kernel import gemm_fp8_tensorwise_triton_kernel

KERNEL = "gemm/gfx950/fp8_nt_tensorwise_persistent_triton"
MODULE = "primus_turbo.kernels.gemm.gfx950.fp8_nt_tensorwise_persistent_triton.benchmark.bench"
CELL_DIR = Path(__file__).resolve().parents[1]
LAYOUT = "NT"
PRECISION = "fp8_e4m3"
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


def production_triton(a, a_scale_inv, b, b_scale_inv, out):
    gemm_fp8_tensorwise_triton_kernel(
        a, a_scale_inv, b, b_scale_inv, trans_a=False, trans_b=True, out_dtype=out.dtype, out=out
    )


def hipblaslt(a, a_scale_inv, b, b_scale_inv, out):
    # With beta = 0 the binding allocates its result; the copy into ``out`` is part of what is
    # timed, which the report says.
    result = torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm_fp8(
        a, a_scale_inv, b, b_scale_inv, out.dtype, False, True, False, "TENSORWISE", 0.0, None
    )
    out.copy_(result)


BASELINES = {"production_triton": production_triton, "hipblaslt_plus_copy": hipblaslt}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    args = parser.parse_args()
    if tuple(torch.cuda.get_device_capability()) != (9, 5):
        sys.exit("this Cell is written and validated for gfx950")
    environment = records.environment(libraries=("triton", "origami"))
    command = " ".join([f"python -m {MODULE}", *sys.argv[1:]])
    print(f"{KERNEL} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False
    for m, n, k in SHAPES:
        shape = {"m": m, "n": n, "k": k}
        verdict = harness.check(gemm_fp8_nt, shape, LAYOUT, PRECISION)
        extra = {"command": command, "layout": LAYOUT, "precision": PRECISION}
        if args.record:
            records.append(CELL_DIR, "validate", KERNEL, shape, verdict, environment, **extra)
        if verdict["status"] != "pass":
            failed = True
            print(f"{m}x{n}x{k}: FAILED the correctness check, not timed: {verdict}")
            continue
        for name, fn in BASELINES.items():  # a baseline that is wrong is not a baseline
            if harness.check(fn, shape, LAYOUT, PRECISION)["status"] != "pass":
                sys.exit(f"baseline {name} failed the correctness check on {shape}")
        stats = harness.bench({"cell": gemm_fp8_nt, **BASELINES}, shape, LAYOUT, PRECISION)
        if args.record:
            records.append(
                CELL_DIR,
                "bench",
                KERNEL,
                shape,
                stats,
                environment,
                protocol=harness.PROTOCOL["name"],
                **extra,
            )
        cells = "  ".join(
            f"{name} {s['median_ns']:>10d} ns {harness.flops(shape) / s['median_ns'] / 1e3:7.1f}"
            for name, s in stats.items()
        )
        print(f"{m:>5d}x{n:>5d}x{k:>5d}  snr {float(verdict['metrics']['snr_db']):5.1f} dB  {cells}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
