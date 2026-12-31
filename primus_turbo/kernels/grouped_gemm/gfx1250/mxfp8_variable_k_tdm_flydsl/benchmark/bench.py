###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl [--record]

One GPU (gfx1250), groups of random lengths. For each shape the Cell is checked against the reference, then timed in
one interleaved run with the same product in another precision and form, as no other MXFP8 grouped GEMM runs on
gfx1250:

  torch_bf16      one torch.matmul per group on the dequantized operands, which bfloat16 holds exactly;
                  it is given their conversion to row-major bfloat16 and the lengths on the host, for free

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

from primus_turbo.kernels import _bench
from primus_turbo.pytorch.ops.grouped_gemm.contracts import _baselines

PRECISIONS = ("mxfp8_e4m3",)
SHAPES = [  # (g, m, n, k)
    (32, 6144, 6144, 32 * 512),  # 32 experts at 16384 routed tokens: fc1 of a 6144-wide MLP
    (32, 6144, 3072, 32 * 1024),  # fc2
    (32, 6144, 6144, 32 * 2048),
    (224, 3584, 6144, 224 * 384),  # 224 experts, DeepSeek-V3 class
    (224, 3072, 3584, 224 * 640),
    (64, 2048, 4096, 8192),
    (32, 1024, 2048, 32 * 128),
    (8, 300, 528, 2560),  # small: launch overhead dominates; rows and columns not multiples of a tile
    (1, 256, 256, 256),
]

BASELINES = {"torch_bf16": _baselines.torch_bf16_mxfp8_variable_k}
reset = _baselines.reset

CHECK_BASELINES = False

if __name__ == "__main__":
    _bench.main(__file__)
