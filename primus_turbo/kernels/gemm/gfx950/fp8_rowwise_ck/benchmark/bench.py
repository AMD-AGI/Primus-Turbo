###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/fp8_rowwise_ck against its baselines, in one run.

    python -m primus_turbo.kernels bench gemm/gfx950/fp8_rowwise_ck [--record] [--layout NT]

Baseline, on the same FP8 operands and the same GPU: the production CK FP8 GEMM this Cell was
copied from. Its binding allocates its result; the copy into the output is part of what is timed
for it and not for the Cell.
Every kernel is checked against the harness reference first and only timed when it passes. Needs
one gfx950 GPU that nothing else uses. ``--record`` appends a validate and a bench record per
shape and layout to the Cell's results.jsonl.
"""

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides the baselines
from primus_turbo.kernels import _bench

LAYOUTS = ("NT", "NN", "TN")
PRECISIONS = ("fp8_e4m3",)
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),  # the top of the claimed range
    (256, 256, 256),  # small: launch overhead dominates
    (1000, 3000, 512),  # m and n no multiple of a tile
]
_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}


def baselines(layout):
    trans_a, trans_b = _TRANS[layout]
    ops = torch.ops.primus_turbo_cpp_extension

    def production_ck(a, a_scale_inv, b, b_scale_inv, out):
        out.copy_(ops.ck_gemm_fp8(a, b, a_scale_inv, b_scale_inv, trans_a, trans_b, out.dtype, "ROWWISE"))

    return {"production_ck_plus_copy": production_ck}


SKIP_UNSUPPORTED = True  # a layout or shape outside the Cell's supports

if __name__ == "__main__":
    _bench.main(__file__)
