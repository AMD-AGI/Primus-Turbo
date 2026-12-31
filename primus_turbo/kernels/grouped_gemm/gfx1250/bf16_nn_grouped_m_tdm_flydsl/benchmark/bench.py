###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx1250/bf16_nn_grouped_m_tdm_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx1250/bf16_nn_grouped_m_tdm_flydsl [--record]

One GPU (gfx1250), groups of random lengths. For each precision and shape the Cell is checked against the
reference, then timed in one interleaved run with the baseline:

  hipblaslt           hipBLASLt, one call per group, with the copy into ``out`` it needs

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import primus_turbo.pytorch  # noqa: F401  registers the ops of the baselines
from primus_turbo.kernels import _bench
from primus_turbo.pytorch.ops.grouped_gemm.contracts import _baselines

PRECISIONS = ("bf16", "fp16")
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

BASELINES = {"hipblaslt": _baselines.hipblaslt(trans_b=False)}

CHECK_BASELINES = False

if __name__ == "__main__":
    _bench.main(__file__)
