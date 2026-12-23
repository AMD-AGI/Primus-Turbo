###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/fp8_tensorwise_ck against its baselines, in one run.

    python -m primus_turbo.kernels.gemm.gfx950.fp8_tensorwise_ck.benchmark.bench [--record] [--layout NT]

Baselines, on the same FP8 operands and the same GPU: the production CK FP8 GEMM this Cell was
copied from, and the production hipBLASLt FP8 GEMM. Both bindings allocate their result; the copy
into the output is part of what is timed for them and not for the Cell, which the report says.
Every kernel is checked against the harness reference first and only timed when it passes. Needs
one gfx950 GPU that nothing else uses. ``--record`` appends a validate and a bench record per
shape and layout to the Cell's results.jsonl.
"""

import argparse
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides the baselines
from primus_turbo import kernels
from primus_turbo.kernels import _records as records
from primus_turbo.kernels.gemm._harness import gemm_fp8_tensorwise as harness

KERNEL = "gemm/gfx950/fp8_tensorwise_ck"
MODULE = "primus_turbo.kernels.gemm.gfx950.fp8_tensorwise_ck.benchmark.bench"
CELL_DIR = Path(__file__).resolve().parents[1]
LAYOUTS = ("NT", "NN", "TN")
PRECISION = "fp8_e4m3"
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),  # the top of the claimed range
    (256, 256, 256),  # small: launch overhead dominates
    (1000, 3000, 512),  # m and n no multiple of a tile
]
_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}


def baselines(layout):
    trans_a, trans_b = _TRANS[layout]
    ops = torch.ops.primus_turbo_cpp_extension

    def production_ck(a, a_scale_inv, b, b_scale_inv, out):
        out.copy_(ops.ck_gemm_fp8(a, b, a_scale_inv, b_scale_inv, trans_a, trans_b, out.dtype, "TENSORWISE"))

    def hipblaslt(a, a_scale_inv, b, b_scale_inv, out):
        result = ops.hipblaslt_gemm_fp8(
            a, a_scale_inv, b, b_scale_inv, out.dtype, trans_a, trans_b, False, "TENSORWISE", 0.0, None
        )
        out.copy_(result)

    return {"production_ck_plus_copy": production_ck, "hipblaslt_plus_copy": hipblaslt}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    parser.add_argument("--layout", choices=LAYOUTS, action="append")
    args = parser.parse_args()
    if tuple(torch.cuda.get_device_capability()) != (9, 5):
        sys.exit("this Cell is written and validated for gfx950")
    cell = kernels.by_id(KERNEL)
    environment = records.environment()
    command = " ".join([f"python -m {MODULE}", *sys.argv[1:]])
    print(f"{KERNEL} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False
    for layout in args.layout or LAYOUTS:
        entry, others = kernels.entry(KERNEL, layout.lower()), baselines(layout)
        for m, n, k in SHAPES:
            shape = {"m": m, "n": n, "k": k}
            if not harness.supported(cell, harness.request(shape, layout)):
                continue
            verdict = harness.check(entry, shape, layout, PRECISION)
            extra = {"command": command, "layout": layout, "precision": PRECISION}
            if args.record:
                records.append(CELL_DIR, "validate", KERNEL, shape, verdict, environment, **extra)
            if verdict["status"] != "pass":
                failed = True
                print(f"{layout} {m}x{n}x{k}: FAILED the correctness check, not timed: {verdict}")
                continue
            for name, fn in others.items():  # a baseline that is wrong is not a baseline
                if harness.check(fn, shape, layout, PRECISION)["status"] != "pass":
                    sys.exit(f"baseline {name} failed the correctness check on {layout} {shape}")
            stats = harness.bench({"cell": entry, **others}, shape, layout, PRECISION)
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
            print(
                f"{layout} {m:>5d}x{n:>5d}x{k:>5d}  snr {float(verdict['metrics']['snr_db']):5.1f} dB  {cells}"
            )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
