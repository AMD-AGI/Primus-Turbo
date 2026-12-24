###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels.grouped_gemm.gfx950.mxfp8_nt_grouped_m_flydsl.benchmark.bench [--record]

One GPU (gfx950). For each shape and precision the Cell is checked against the reference on every split, then
timed on ragged groups in one interleaved run with the baselines:

  triton_persistent   the Triton backend of the MXFP8 grouped GEMM, with the copy into ``out`` it needs

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import argparse
import sys
from pathlib import Path

import torch

import primus_turbo.pytorch  # noqa: F401  before the Triton kernels: an import cycle
from primus_turbo.kernels import _records as records
from primus_turbo.kernels.grouped_gemm._harness import grouped_gemm_mxfp8 as harness
from primus_turbo.kernels.grouped_gemm.gfx950.mxfp8_nt_grouped_m_flydsl.src.entry import grouped_gemm_nt
from primus_turbo.triton.grouped_gemm.grouped_gemm_fp8_kernel import grouped_gemm_mxfp8_triton_kernel

KERNEL = "grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl"
CELL_DIR = Path(__file__).resolve().parents[1]
LAYOUT = "NT"
PRECISIONS = ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
SHAPES = [  # (g, m, n, k)
    (8, 32768, 2048, 7168),  # DeepSeek-V3, 8 experts of a rank, 4096 tokens each: first layer
    (8, 32768, 7168, 2048),  # and second layer; the other way round, their dgrads
    (32, 131072, 2048, 7168),  # 32 experts
    (32, 131072, 7168, 2048),
    (32, 8192, 2048, 7168),  # 256 tokens per expert
    (16, 65536, 4096, 4096),
    (4, 1024, 256, 256),  # small: launch overhead dominates
    (5, 3000, 1000, 512),  # m and n not multiples of a tile
]


def triton_persistent(a, a_scale, b, b_scale, offs, offs_out, out):
    n, k = b.shape[1:]
    c = grouped_gemm_mxfp8_triton_kernel(a, a_scale, b, b_scale, offs, n, k, offs_out, out_dtype=out.dtype)
    out.copy_(c[: out.shape[0]])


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
            verdict = harness.check(grouped_gemm_nt, shape, LAYOUT, precision)
            common = dict(command=command, layout=LAYOUT, precision=precision)
            if args.record:
                records.append(CELL_DIR, "validate", KERNEL, shape, verdict, environment, **common)
            if verdict["status"] != "pass":
                failed = True
                print(f"{precision} {g}x{m}x{n}x{k}: FAILED the correctness check, not timed: {verdict}")
                continue
            for name, fn in BASELINES.items():  # a baseline that is wrong is not a baseline
                if harness.check(fn, shape, LAYOUT, precision)["status"] != "pass":
                    sys.exit(f"baseline {name} failed the correctness check on {precision} {shape}")
            stats = harness.bench({"cell": grouped_gemm_nt, **BASELINES}, shape, LAYOUT, precision)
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
