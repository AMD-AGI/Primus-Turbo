###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx950/mxfp8_nt_grouped_m_triton with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx950/mxfp8_nt_grouped_m_triton [--record]

One GPU (gfx950). For each shape and precision the Cell is checked against the reference on every split, then
timed on ragged groups in one interleaved run with the baselines:

  flydsl              the Cell grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl, which the MXFP8 grouped GEMM runs by
                      default on gfx950
  torch_bf16          one torch.matmul per group on the dequantized operands; it is given the bf16 operands and the
                      lengths on the host, for free

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl. The shapes are those of the
FlyDSL Cell's benchmark.
"""

from primus_turbo.dispatch.grouped_gemm.contracts import _baselines
from primus_turbo.kernels import _bench
from primus_turbo.kernels.grouped_gemm.gfx950.mxfp8_nt_grouped_m_flydsl.src.entry import run as flydsl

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

BASELINES = {"flydsl": flydsl, "torch_bf16": _baselines.torch_bf16_mxfp8}
reset = _baselines.reset

if __name__ == "__main__":
    _bench.main(__file__)
