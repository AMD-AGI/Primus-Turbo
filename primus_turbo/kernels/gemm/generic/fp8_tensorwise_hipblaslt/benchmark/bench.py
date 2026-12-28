###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/generic/fp8_tensorwise_hipblaslt (protocol of its harness), with no baseline: the Cell is the library itself.

    python -m primus_turbo.kernels bench gemm/generic/fp8_tensorwise_hipblaslt [--record]

Every kernel is checked against the harness reference first and only timed when it passes. Needs one GPU that
nothing else uses. ``--record`` appends a validate and a bench record per shape, layout and precision to the Cell's
results.jsonl.
"""

import primus_turbo.pytorch  # noqa: F401  loads the extension that holds the launcher
from primus_turbo.kernels import _bench

PRECISIONS = ("fp8_e4m3",)
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
]


def baselines(layout):
    return {}


if __name__ == "__main__":
    _bench.main(__file__)
