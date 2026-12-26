###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx1250/bf16_persistent_triton against its baselines, in one run (protocol gemm-latency-v1).

    python -m primus_turbo.kernels bench gemm/gfx1250/bf16_persistent_triton [--record] [--layout NT]

Baselines: the production hipBLASLt GEMM (the default backend of turbo.ops.gemm) and torch.matmul.
Every kernel is checked against the harness reference first and only timed when it passes. Needs one
gfx1250 GPU that nothing else uses. ``--record`` appends a validate and a bench record per shape, layout
and precision to the Cell's results.jsonl.
"""

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides the baselines
from primus_turbo.kernels import _bench

PRECISIONS = ("bf16", "fp16")
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
    (256, 256, 256),  # small: launch overhead dominates
    (2048, 128256, 4096),  # a vocabulary projection
    (1000, 3000, 500),  # no dimension a multiple of a tile
]
_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False), "TT": (True, True)}


def baselines(layout):
    trans_a, trans_b = _TRANS[layout]
    ops = torch.ops.primus_turbo_cpp_extension

    def hipblaslt(a, b, out):
        ops.hipblaslt_gemm(a, b, out.dtype, trans_a, trans_b, False, 0.0, out)

    def torch_matmul(a, b, out):
        torch.matmul(a.t() if trans_a else a, b.t() if trans_b else b, out=out)

    if layout == "TT":  # the production hipBLASLt GEMM takes no TT
        return {"torch_matmul": torch_matmul}
    return {"hipblaslt": hipblaslt, "torch_matmul": torch_matmul}


if __name__ == "__main__":
    _bench.main(__file__)
