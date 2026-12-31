###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl [--record]

One GPU (gfx950). For each shape and precision the Cell is checked against the reference on every split, then
timed on ragged groups in one interleaved run with the baselines:

  torch_bf16          one torch.matmul per group on the dequantized operands, as no other MXFP8 grouped GEMM runs
                      here; it is given the bf16 operands and the lengths on the host, for free

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

from primus_turbo.kernels import _bench
from primus_turbo.pytorch.ops.grouped_gemm.contracts import _baselines

PRECISIONS = ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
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

BASELINES = {"torch_bf16": _baselines.torch_bf16_mxfp8_variable_k}
reset = _baselines.reset

if __name__ == "__main__":
    _bench.main(__file__)
