###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl [--record]

One GPU (gfx950). For each shape and precision the Cell is checked against the reference on every split, then
timed on ragged groups in one interleaved run with the baselines:

  triton_persistent   the Triton backend of the MXFP8 variable-K GEMM

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import primus_turbo.pytorch  # noqa: F401  before the Triton kernels: an import cycle
from primus_turbo.kernels import _bench
from primus_turbo.triton.grouped_gemm.grouped_gemm_fp8_kernel import (
    grouped_gemm_mxfp8_variable_k_triton_kernel,
)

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


def triton_persistent(a, a_scale, b, b_scale, offs, out):
    g, m, n = out.shape
    grouped_gemm_mxfp8_variable_k_triton_kernel(
        a, a_scale, b, b_scale, offs, m, n, g, out_dtype=out.dtype, out=out
    )


BASELINES = {"triton_persistent": triton_persistent}

if __name__ == "__main__":
    _bench.main(__file__)
