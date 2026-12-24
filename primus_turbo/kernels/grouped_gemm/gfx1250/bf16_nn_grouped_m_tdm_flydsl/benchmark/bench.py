###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx1250/bf16_nn_grouped_m_tdm_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nn_grouped_m_tdm_flydsl.benchmark.bench [--record]

One GPU (gfx1250), groups of random lengths. For each precision and shape the Cell is checked against the
reference, then timed in one interleaved run with the baseline:

  triton_persistent   the Triton backend of turbo.ops.grouped_gemm, the default there; it allocates its output

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import argparse
import itertools
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  before the Triton kernels: an import cycle
from primus_turbo.kernels import _records as records
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm as harness
from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nn_grouped_m_tdm_flydsl.src.entry import grouped_gemm_nn
from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import grouped_gemm_triton_kernel

KERNEL = "grouped_gemm/gfx1250/bf16_nn_grouped_m_tdm_flydsl"
CELL_DIR = Path(__file__).resolve().parents[1]
LAYOUT, PRECISIONS = "NN", ("bf16", "fp16")
SHAPES = [  # (g, m, n, k)
    (32, 32 * 512, 6144, 6144),  # 32 experts at 16384 routed tokens: fc1 of a 6144-wide MLP
    (32, 32 * 2048, 3072, 6144),  # fc2
    (32, 32 * 2048, 7168, 4096),  # DeepSeek-V3 class
    (32, 32 * 2048, 2048, 7168),
    (224, 224 * 585, 3584, 6144),  # 224 experts
    (224, 224 * 585, 3072, 3584),
    (64, 64 * 1024, 4096, 8192),
    (16, 16 * 300, 3000, 1056),  # no measured set; n and k end inside a tile
    (8, 1000, 512, 512),  # small: launch overhead dominates
    (1, 256, 256, 256),
]


def triton_persistent(a, b, group_offs, out):
    grouped_gemm_triton_kernel(a, b, group_offs, trans_b=False)


BASELINES = {"triton_persistent": triton_persistent}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    args = parser.parse_args()
    if tuple(torch.cuda.get_device_capability()) != (12, 5):
        sys.exit("this Cell is written and validated for gfx1250")
    environment = records.environment(libraries=("flydsl", "triton"))
    module = "primus_turbo.kernels.grouped_gemm.gfx1250.bf16_nn_grouped_m_tdm_flydsl.benchmark.bench"
    command = " ".join([f"python -m {module}", *sys.argv[1:]])
    print(f"{KERNEL} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False
    for precision, dims in itertools.product(PRECISIONS, SHAPES):
        shape = dict(zip(harness.FIELDS, dims))
        common = dict(command=command, layout=LAYOUT, precision=precision)
        verdict = harness.check(grouped_gemm_nn, shape, LAYOUT, precision)
        if args.record:
            records.append(CELL_DIR, "validate", KERNEL, shape, verdict, environment, **common)
        if verdict["status"] != "pass":
            failed = True
            print(f"{shape}: FAILED the correctness check, not timed: {verdict}")
            continue
        stats = harness.bench({"cell": grouped_gemm_nn, **BASELINES}, shape, LAYOUT, precision)
        if args.record:
            protocol = harness.PROTOCOL["name"]
            records.append(CELL_DIR, "bench", KERNEL, shape, stats, environment, protocol=protocol, **common)
        cells = "  ".join(
            f"{name} {s['median_ns']:>10d} ns {harness.flops(shape) / s['median_ns'] / 1e3:7.1f}"
            for name, s in stats.items()
        )
        print(
            f"{precision} {'x'.join(map(str, dims)):>22s}  snr {float(verdict['metrics']['snr_db']):5.1f} dB  {cells}",
            flush=True,
        )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
