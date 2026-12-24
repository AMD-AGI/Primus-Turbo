###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx1250/bf16_persistent_triton against its baselines, in one run (protocol gemm-latency-v1).

    python -m primus_turbo.kernels.gemm.gfx1250.bf16_persistent_triton.benchmark.bench [--record] [--layout NT]

Baselines: the production hipBLASLt GEMM (the default backend of turbo.ops.gemm) and torch.matmul.
Every kernel is checked against the harness reference first and only timed when it passes. Needs one
gfx1250 GPU that nothing else uses. ``--record`` appends a validate and a bench record per shape, layout
and precision to the Cell's results.jsonl. The comparison with the launcher this Cell replaced is in
docs/design/kernel_cells.md.
"""

import argparse
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides the baselines
from primus_turbo.kernels import _records as records
from primus_turbo.kernels.gemm._harness import gemm as harness
from primus_turbo.kernels.gemm.gfx1250.bf16_persistent_triton.src.entry import gemm_nn, gemm_nt, gemm_tn

KERNEL = "gemm/gfx1250/bf16_persistent_triton"
MODULE = "primus_turbo.kernels.gemm.gfx1250.bf16_persistent_triton.benchmark.bench"
CELL_DIR = Path(__file__).resolve().parents[1]
ENTRY = {"NT": gemm_nt, "NN": gemm_nn, "TN": gemm_tn}
PRECISIONS = ("bf16", "fp16")
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
    (256, 256, 256),  # small: launch overhead dominates
    (2048, 128256, 4096),  # a vocabulary projection
    (1000, 3000, 500),  # no dimension a multiple of a tile
]
_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}


def baselines(layout):
    trans_a, trans_b = _TRANS[layout]
    ops = torch.ops.primus_turbo_cpp_extension

    def hipblaslt(a, b, out):
        ops.hipblaslt_gemm(a, b, out.dtype, trans_a, trans_b, False, 0.0, out)

    def torch_matmul(a, b, out):
        torch.matmul(a.t() if trans_a else a, b.t() if trans_b else b, out=out)

    return {"hipblaslt": hipblaslt, "torch_matmul": torch_matmul}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    parser.add_argument("--layout", choices=list(ENTRY), action="append")
    args = parser.parse_args()
    if tuple(torch.cuda.get_device_capability()) != (12, 5):
        sys.exit("this Cell is written for gfx1250")
    environment = records.environment(libraries=("triton", "origami"))
    command = " ".join([f"python -m {MODULE}", *sys.argv[1:]])
    print(f"{KERNEL} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False
    cases = [(p, layout, s) for layout in args.layout or ENTRY for p in PRECISIONS for s in SHAPES]
    for precision, layout, (m, n, k) in cases:
        shape, entry = {"m": m, "n": n, "k": k}, ENTRY[layout]
        extra = {"command": command, "layout": layout, "precision": precision}
        verdict = harness.check(entry, shape, layout, precision)
        if args.record:
            records.append(CELL_DIR, "validate", KERNEL, shape, verdict, environment, **extra)
        if verdict["status"] != "pass":
            failed = True
            print(f"{precision} {layout} {m}x{n}x{k}: FAILED the correctness check, not timed: {verdict}")
            continue
        others = baselines(layout)
        for name, fn in others.items():  # a baseline that is wrong is not a baseline
            if harness.check(fn, shape, layout, precision)["status"] != "pass":
                sys.exit(f"baseline {name} failed the correctness check on {precision} {layout} {shape}")
        stats = harness.bench({"cell": entry, **others}, shape, layout, precision)
        if args.record:
            extra["protocol"] = harness.PROTOCOL["name"]
            records.append(CELL_DIR, "bench", KERNEL, shape, stats, environment, **extra)
        times = "  ".join(
            f"{name} {s['median_ns']:>10d} ns {harness.flops(shape) / s['median_ns'] / 1e3:7.1f}"
            for name, s in stats.items()
        )
        snr = float(verdict["metrics"]["snr_db"])
        print(f"{precision} {layout} {m:>5d}x{n:>5d}x{k:>5d}  snr {snr:5.1f} dB  {times}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
