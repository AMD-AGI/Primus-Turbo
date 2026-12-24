###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx950/bf16_nn_grouped_m_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx950/bf16_nn_grouped_m_flydsl [--record]

One GPU (gfx950). For each shape and precision the Cell is checked against the reference on every split, then
timed on ragged groups in one interleaved run with the baselines:

  triton_persistent   the Triton backend, the default of the grouped GEMM, with the copy into ``out`` it needs

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import primus_turbo.pytorch  # noqa: F401  before the Triton kernels: an import cycle
from primus_turbo.kernels import _bench
from primus_turbo.triton.grouped_gemm.grouped_gemm_kernel import grouped_gemm_triton_kernel

PRECISIONS = ("bf16", "fp16")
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


def triton_persistent(a, b, offs, out):
    out.copy_(grouped_gemm_triton_kernel(a, b, offs, trans_b=False))


BASELINES = {"triton_persistent": triton_persistent}

if __name__ == "__main__":
    _bench.main(__file__)
