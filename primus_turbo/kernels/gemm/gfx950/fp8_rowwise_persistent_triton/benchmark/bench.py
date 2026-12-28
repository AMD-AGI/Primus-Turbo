###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/fp8_rowwise_persistent_triton against its baselines, in one run (protocol gemm-latency-v1).

    python -m primus_turbo.kernels bench gemm/gfx950/fp8_rowwise_persistent_triton [--record] [--layout NT]

Baseline: the production CK FP8 GEMM. Its binding allocates its result; the copy into the output is part
of what is timed for it and not for the Cell. CK takes no k off a multiple of 32: there the Cell is timed alone.
Every kernel is checked against the harness reference first and only timed when it passes. Needs one
gfx950 GPU that nothing else uses. ``--record`` appends a validate and a bench record per shape, layout
and precision to the Cell's results.jsonl.
"""

import torch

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
_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False), "TT": (True, True)}


def baselines(layout, shape):
    if shape["k"] % 32:  # the baseline takes no such k
        return {}
    if layout == "TT":  # no production FP8 GEMM takes it: the Cell is timed alone
        return {}
    trans_a, trans_b = _TRANS[layout]
    ops = torch.ops.primus_turbo_cpp_extension

    def production_ck(a, a_scale_inv, b, b_scale_inv, out):
        out.copy_(ops.ck_gemm_fp8(a, b, a_scale_inv, b_scale_inv, trans_a, trans_b, out.dtype, "ROWWISE"))

    return {"production_ck_plus_copy": production_ck}


if __name__ == "__main__":
    _bench.main(__file__)
