###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/generic/fp8_tensorwise_variable_k_ck with its harness (protocol grouped-gemm-latency-v1), with no baseline:
the Cell is the library.

    python -m primus_turbo.kernels bench grouped_gemm/generic/fp8_tensorwise_variable_k_ck [--record]

For each shape and precision the Cell is checked against the reference on every split, then timed on ragged groups.
``--record`` appends a validate and a bench record per shape to the Cell's results.jsonl.
"""

import primus_turbo.pytorch  # noqa: F401  registers the launcher
from primus_turbo.kernels import _bench

PRECISIONS = ("fp8_e4m3",)
SHAPES = [  # (g, m, n, k)
    (8, 2048, 1024, 4096),
    (8, 7168, 2048, 8192),
    (5, 1000, 776, 3000),
]
FORM_SHAPES = SHAPES[-1:]
BASELINES = {}
SKIP_UNSUPPORTED = True  # the last shape is refused on gfx950 (src/supports.py)

if __name__ == "__main__":
    _bench.main(__file__)
