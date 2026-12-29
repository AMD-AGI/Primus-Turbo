###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/fp8_rowwise_persistent_triton against its baselines, in one run (protocol gemm-latency-v1).

    python -m primus_turbo.kernels bench gemm/gfx950/fp8_rowwise_persistent_triton [--record] [--layout NT]

Baseline: the production CK FP8 GEMM, the Cell gemm/generic/fp8_rowwise_ck. It copies the result its binding
allocates into the output; the copy is part of what is timed for it and not for this Cell. CK takes no k off a
multiple of 32: there the Cell is timed alone.
Every kernel is checked against the harness reference first and only timed when it passes. Needs one
gfx950 GPU that nothing else uses. ``--record`` appends a validate and a bench record per shape, layout
and precision to the Cell's results.jsonl.
"""

import functools

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides the baselines
from primus_turbo.kernels import _bench
from primus_turbo.kernels.gemm.generic.fp8_rowwise_ck.src.entry import run as ck_rowwise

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


def baselines(layout, shape):
    if shape["k"] % 32:  # the baseline takes no such k
        return {}
    if layout == "TT":  # no production FP8 GEMM takes it: the Cell is timed alone
        return {}
    return {"production_ck_plus_copy": functools.partial(ck_rowwise, layout=layout)}


if __name__ == "__main__":
    _bench.main(__file__)
