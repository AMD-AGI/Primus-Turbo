###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx942/fp8_tensorwise_variable_k_persistent_triton with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx942/fp8_tensorwise_variable_k_persistent_triton [--record]

One gfx942 GPU. For each shape and precision the Cell is checked against the reference on every split, then timed
on ragged groups in one interleaved run with the baselines:

  ck                  the Cell grouped_gemm/generic/fp8_tensorwise_variable_k_ck (Composable Kernel), on the shapes its
                      supports takes on this architecture

The other precisions it claims are checked on the shapes the harness requires, not timed. ``--record`` appends a
validate and a bench record per shape to the Cell's results.jsonl.
"""

import primus_turbo.pytorch  # noqa: F401  registers the ops of the baselines
from primus_turbo import kernels
from primus_turbo.kernels import _bench
from primus_turbo.kernels.grouped_gemm.generic.fp8_tensorwise_variable_k_ck.src.entry import run as ck

CK = kernels.by_id("grouped_gemm/generic/fp8_tensorwise_variable_k_ck")

PRECISIONS = ("fp8_e4m3",)
CHECK_ONLY_PRECISIONS = ("fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
SHAPES = [  # (g, m, n, k)
    (8, 2048, 7168, 32768),  # DeepSeek-V3 wgrad, 8 experts of 4096 tokens: first layer
    (8, 7168, 2048, 32768),  # second layer
    (32, 2048, 7168, 131072),  # 32 experts
    (32, 2048, 7168, 8192),  # 256 tokens per expert
    (16, 4096, 4096, 65536),
    (32, 4096, 2048, 512),  # many short groups
    (4, 256, 256, 1024),  # small: launch overhead dominates
    (5, 1000, 776, 3000),  # m and n not multiples of a tile
]


def baselines(layout, shape):
    if not kernels.accepts(CK, kernels.request(CK, shape, layout, arch="gfx942")):
        return {}
    return {"ck": ck}


if __name__ == "__main__":
    _bench.main(__file__)
