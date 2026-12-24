###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl [--record]

One GPU (gfx1250), groups of random lengths. For each precision and shape the Cell is checked against the
reference, then timed in one interleaved run with the baseline:

  triton_persistent   the Triton backend of turbo.ops.grouped_gemm, the default there

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import primus_turbo.pytorch  # noqa: F401  before the Triton kernels: an import cycle
from primus_turbo.kernels import _bench
from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import grouped_gemm_variable_k_triton_kernel

PRECISIONS = ("bf16", "fp16")
SHAPES = [  # (g, m, n, k)
    (32, 6144, 6144, 32 * 512),  # 32 experts at 16384 routed tokens: fc1 of a 6144-wide MLP
    (32, 6144, 3072, 32 * 2048),  # fc2
    (32, 4096, 7168, 32 * 2048),  # DeepSeek-V3 class
    (32, 7168, 2048, 32 * 2048),
    (224, 6144, 3584, 224 * 293),  # 224 experts
    (224, 3584, 3072, 224 * 585),
    (64, 8192, 4096, 64 * 1024),
    (16, 1000, 3000, 16 * 300),  # no measured set; m and n end inside a tile
    (8, 256, 512, 2000),  # small: launch overhead dominates
    (1, 256, 256, 256),
]


def triton_persistent(a, b, group_offs, group_lens, out):
    grouped_gemm_variable_k_triton_kernel(a, b, group_offs, out=out)


BASELINES = {"triton_persistent": triton_persistent}

CHECK_BASELINES = False

if __name__ == "__main__":
    _bench.main(__file__)
