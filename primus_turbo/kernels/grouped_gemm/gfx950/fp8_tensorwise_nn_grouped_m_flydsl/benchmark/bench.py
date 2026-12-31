###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx950/fp8_tensorwise_nn_grouped_m_flydsl with its harness (protocol
grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx950/fp8_tensorwise_nn_grouped_m_flydsl [--record]

One GPU (gfx950). The required shapes are checked in every precision and form; then, for each shape, the Cell is
checked against the reference on every split and timed on ragged groups in one interleaved run with the baselines:

  ck                  the Cell grouped_gemm/generic/fp8_tensorwise_grouped_m_ck (Composable Kernel), where it takes
                      the shape (on gfx950: n and k multiples of 128)
  hipblaslt           the Cell grouped_gemm/generic/fp8_tensorwise_grouped_m_hipblaslt, one GEMM per group; it reads
                      the group lengths on the host, which its time includes

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import functools

import primus_turbo.pytorch  # noqa: F401  registers the launchers of the baselines
from primus_turbo.kernels import _bench
from primus_turbo.kernels.grouped_gemm.generic.fp8_tensorwise_grouped_m_ck.src.entry import run as ck
from primus_turbo.kernels.grouped_gemm.generic.fp8_tensorwise_grouped_m_hipblaslt.src.entry import (
    run as hipblaslt,
)

PRECISIONS = ("fp8_e4m3",)
CHECK_ONLY_PRECISIONS = ("fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
SHAPES = [  # (g, m, n, k)
    (8, 32768, 2048, 7168),  # DeepSeek-V3, 8 experts of a rank, 4096 tokens each: first layer
    (8, 32768, 7168, 2048),  # and second layer
    (32, 131072, 2048, 7168),  # 32 experts
    (32, 131072, 7168, 2048),
    (32, 8192, 2048, 7168),  # 256 tokens per expert
    (16, 65536, 4096, 4096),
    (4, 1024, 256, 256),  # small: launch overhead dominates
    (5, 3000, 1000, 512),  # m and n not multiples of a tile
]
CHECK_ONLY_SHAPES = SHAPES[-2:]


def baselines(layout, shape):
    found = {"hipblaslt": functools.partial(hipblaslt, layout=layout)}
    if shape["n"] % 128 == 0 and shape["k"] % 128 == 0:
        found["ck"] = functools.partial(ck, layout=layout)
    return found


if __name__ == "__main__":
    _bench.main(__file__)
