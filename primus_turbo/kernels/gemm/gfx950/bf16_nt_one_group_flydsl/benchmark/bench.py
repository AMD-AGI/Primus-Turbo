###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/bf16_nt_one_group_flydsl with the GEMM harness (protocol gemm-latency-v1).

    python -m primus_turbo.kernels bench gemm/gfx950/bf16_nt_one_group_flydsl [--record]

One GPU (gfx950). For each shape and precision the Cell is checked against the reference, then
timed in one interleaved run with the baselines:

  triton_persistent   the Cell gemm/gfx950/bf16_persistent_triton (the production Triton GEMM)
  hipblaslt           the production hipBLASLt GEMM (the default backend of turbo.ops.gemm)
  torch_matmul        torch.matmul(a, b.T, out=out)

``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import functools

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides hipblaslt_gemm
from primus_turbo.kernels import _bench
from primus_turbo.kernels.gemm.gfx950.bf16_persistent_triton.src.entry import run as triton_persistent

PRECISIONS = ("bf16", "fp16")  # the Cell's, not every precision of the harness
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),  # the top of the claimed range
    (256, 256, 256),  # small: launch overhead dominates
    (1000, 3000, 512),  # m and n not multiples of a tile
]


def hipblaslt(a, b, out):
    torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(a, b, out.dtype, False, True, False, 0.0, out)


def torch_matmul(a, b, out):
    torch.matmul(a, b.t(), out=out)


BASELINES = {
    "triton_persistent": functools.partial(triton_persistent, layout="NT"),
    "hipblaslt": hipblaslt,
    "torch_matmul": torch_matmul,
}

if __name__ == "__main__":
    _bench.main(__file__)
