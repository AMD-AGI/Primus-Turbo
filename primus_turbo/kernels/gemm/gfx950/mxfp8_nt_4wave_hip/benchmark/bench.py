###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/mxfp8_nt_4wave_hip against its baselines, in one run.

    python -m primus_turbo.kernels.gemm.gfx950.mxfp8_nt_4wave_hip.benchmark.bench [--record]

Baselines, on the same MXFP8 operands and the same GPU: the production Turbo MXFP8 GEMM this
Cell was copied from, whose binding allocates its result and its workspace per call (the copy
into the output is timed with it), and the production hipBLASLt MXFP8 GEMM writing into the same
preallocated output.
Every kernel is checked against the harness reference first and only timed when it passes. Needs
one gfx950 GPU that nothing else uses. ``--record`` appends a validate and a bench record per
shape to the Cell's results.jsonl.
"""

import argparse
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides the baselines
from primus_turbo import kernels
from primus_turbo.kernels import _records as records
from primus_turbo.kernels.gemm._harness import gemm_mxfp8 as harness

KERNEL = "gemm/gfx950/mxfp8_nt_4wave_hip"
MODULE = "primus_turbo.kernels.gemm.gfx950.mxfp8_nt_4wave_hip.benchmark.bench"
CELL_DIR = Path(__file__).resolve().parents[1]
LAYOUT, PRECISION = "NT", "mxfp8_e4m3"
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),  # the top of the claimed range
    (256, 256, 512),  # small: launch overhead dominates
    (1008, 3024, 512),  # m and n no multiple of a tile
]

FORMATS = ("mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
FORMAT_SHAPES = [(256, 256, 512), (2048, 4096, 4096), (4096, 4096, 4096)]


def baselines():
    ops = torch.ops.primus_turbo_cpp_extension

    def hipblaslt(a, a_scale, b, b_scale, out):
        ops.hipblaslt_gemm_fp8(
            a, a_scale, b, b_scale, out.dtype, False, True, False, "MX_BLOCKWISE", 0.0, out
        )

    def turbo(a, a_scale, b, b_scale, out):
        out.copy_(ops.turbo_gemm_fp8(a, a_scale, b, b_scale, out.dtype, False, True, False, "MX_BLOCKWISE"))

    return {"production_turbo_plus_copy": turbo, "production_hipblaslt": hipblaslt}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    args = parser.parse_args()
    if tuple(torch.cuda.get_device_capability()) != (9, 5):
        sys.exit("this Cell is written and validated for gfx950")
    entry, others = kernels.entry(KERNEL), baselines()
    environment = records.environment()
    command = " ".join([f"python -m {MODULE}", *sys.argv[1:]])
    print(f"{KERNEL} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False
    for m, n, k in SHAPES:
        shape = {"m": m, "n": n, "k": k}
        verdict = harness.check(entry, shape, LAYOUT, PRECISION)
        extra = {"command": command, "layout": LAYOUT, "precision": PRECISION}
        if args.record:
            records.append(CELL_DIR, "validate", KERNEL, shape, verdict, environment, **extra)
        for precision in FORMATS if (m, n, k) in FORMAT_SHAPES else ():  # correctness only
            other = harness.check(entry, shape, LAYOUT, precision)
            if args.record:
                tags = {**extra, "precision": precision}
                records.append(CELL_DIR, "validate", KERNEL, shape, other, environment, **tags)
            if other["status"] != "pass":
                failed = True
                print(f"{m}x{n}x{k} {precision}: FAILED the correctness check: {other}")
        if verdict["status"] != "pass":
            failed = True
            print(f"{m}x{n}x{k}: FAILED the correctness check, not timed: {verdict}")
            continue
        for name, fn in others.items():  # a baseline that is wrong is not a baseline
            if harness.check(fn, shape, LAYOUT, PRECISION)["status"] != "pass":
                sys.exit(f"baseline {name} failed the correctness check on {shape}")
        stats = harness.bench({"cell": entry, **others}, shape, LAYOUT, PRECISION)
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
