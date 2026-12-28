###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx1250/fp8_rowwise_persistent_triton against its baselines, in one run (protocol gemm-latency-v1).

    python -m primus_turbo.kernels bench gemm/gfx1250/fp8_rowwise_persistent_triton [--record] [--layout NT]

No baseline: CK does not run on gfx1250, so no other kernel there takes this GEMM. The Cell is timed alone.
Every kernel is checked against the harness reference first and only timed when it passes. Needs one
gfx1250 GPU that nothing else uses. ``--record`` appends a validate and a bench record per shape, layout
and precision to the Cell's results.jsonl.
"""

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides the baselines
from primus_turbo.kernels import _bench

PRECISIONS = ("fp8_e4m3",)  # timed; the others are checked on the shapes the harness requires
CHECK_ONLY_PRECISIONS = ("fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
    (256, 256, 256),  # small: launch overhead dominates
    (1000, 3000, 500),  # no dimension a multiple of a tile
]


def baselines(layout):
    return {}


if __name__ == "__main__":
    _bench.main(__file__)
