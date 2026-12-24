###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/general_hipblaslt with the GEMM harness (protocol gemm-latency-v1).

    python -m primus_turbo.kernels bench gemm/gfx950/general_hipblaslt [--record]

One GPU (gfx950). For each layout, shape and precision the Cell is checked against the reference,
then timed in one interleaved run with the baselines:

  production_hipblaslt   the production hipBLASLt GEMM (the default backend of turbo.ops.gemm)
  torch_matmul           torch.matmul on the same operands

``--record`` appends a validate and a bench record per case to the Cell's results.jsonl.
"""

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides hipblaslt_gemm
from primus_turbo.kernels import _bench

LAYOUTS = ("NT", "NN", "TN")
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),  # the top of the claimed range
    (256, 256, 256),  # small: launch overhead dominates
    (1000, 3000, 500),  # no dimension a multiple of a tile
]
TRANSPOSE = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}


def baselines(layout):
    trans_a, trans_b = TRANSPOSE[layout]

    def production_hipblaslt(a, b, out):
        torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(
            a, b, out.dtype, trans_a, trans_b, False, 0.0, out
        )

    def torch_matmul(a, b, out):
        torch.matmul(a.t() if trans_a else a, b.t() if trans_b else b, out=out)

    return {"production_hipblaslt": production_hipblaslt, "torch_matmul": torch_matmul}


if __name__ == "__main__":
    _bench.main(__file__)
