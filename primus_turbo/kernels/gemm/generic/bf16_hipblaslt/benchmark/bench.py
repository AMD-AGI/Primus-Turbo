###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/generic/bf16_hipblaslt against torch.matmul, in one run (protocol gemm-latency-v1).

    python -m primus_turbo.kernels bench gemm/generic/bf16_hipblaslt [--record] [--layout NT]

The Cell is hipBLASLt itself; the baseline is torch.matmul. Every kernel is checked against the harness reference
first and only timed when it passes. Needs one GPU that nothing else uses. ``--record`` appends a validate and a
bench record per shape, layout and precision to the Cell's results.jsonl.
"""

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that holds the hipBLASLt launcher
from primus_turbo.kernels import _bench

PRECISIONS = ("bf16", "fp16")
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (256, 256, 256),  # small: launch overhead dominates
    (1000, 3000, 500),  # no dimension a multiple of a tile
]
_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}


def baselines(layout):
    trans_a, trans_b = _TRANS[layout]

    def torch_matmul(a, b, out):
        torch.matmul(a.t() if trans_a else a, b.t() if trans_b else b, out=out)

    return {"torch_matmul": torch_matmul}


if __name__ == "__main__":
    _bench.main(__file__)
