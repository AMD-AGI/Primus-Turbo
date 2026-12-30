###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx950/fp8_tensorwise_tn_variable_k_flydsl with its harness (protocol
grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx950/fp8_tensorwise_tn_variable_k_flydsl [--record]

One GPU (gfx950). The required shapes are checked in every precision and form; then, for each shape, the Cell is
checked against the reference on every split and timed on ragged groups in one interleaved run with the baselines:

  ck                  the Cell grouped_gemm/generic/fp8_tensorwise_variable_k_ck (Composable Kernel), where it takes
                      the shape (on gfx950: n a multiple of 128)
  hipblaslt           the Cell grouped_gemm/generic/fp8_tensorwise_variable_k_hipblaslt, one GEMM per group; it reads
                      the group lengths on the host, which its time includes

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import primus_turbo.pytorch  # noqa: F401  registers the launchers of the baselines
from primus_turbo.kernels import _bench
from primus_turbo.kernels.grouped_gemm.generic.fp8_tensorwise_variable_k_ck.src.entry import run as ck
from primus_turbo.kernels.grouped_gemm.generic.fp8_tensorwise_variable_k_hipblaslt.src.entry import (
    run as hipblaslt,
)

PRECISIONS = ("fp8_e4m3",)
CHECK_ONLY_PRECISIONS = ("fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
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
CHECK_ONLY_SHAPES = SHAPES[-2:]
BASELINE_MAY_FAIL = ("padded",)


def baselines(layout, shape):
    found = {"hipblaslt": hipblaslt}
    if shape["n"] % 128 == 0:
        found["ck"] = ck
    return found


if __name__ == "__main__":
    _bench.main(__file__)
