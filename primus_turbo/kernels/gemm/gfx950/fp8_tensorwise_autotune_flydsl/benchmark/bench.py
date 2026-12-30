###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/fp8_tensorwise_autotune_flydsl against its baselines, in one run (protocol
gemm-latency-v1).

    python -m primus_turbo.kernels bench gemm/gfx950/fp8_tensorwise_autotune_flydsl [--record] [--layout NT]

Baselines, on the same operands and the same GPU:

  hipblaslt_plus_copy   the production hipBLASLt FP8 GEMM, the default backend of gemm_fp8 for these scales; its
                        binding allocates its result, and the copy into the output is part of what is timed for it
  triton_persistent     the Cell gemm/gfx950/fp8_tensorwise_persistent_triton

Every kernel is checked against the harness reference first and only timed when it passes. Needs one gfx950 GPU
that nothing else uses. The untuned path (PRIMUS_TURBO_AUTO_TUNE off) is what is timed. ``--record`` appends a
validate and a bench record per shape, layout and precision to the Cell's results.jsonl.
"""

import functools

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides the baselines
from primus_turbo.kernels import _bench
from primus_turbo.kernels.gemm.gfx950.fp8_tensorwise_persistent_triton.src.entry import (
    run as triton_persistent,
)

PRECISIONS = ("fp8_e4m3",)  # timed; the others are checked on the shapes the harness requires
CHECK_ONLY_PRECISIONS = ("fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
CHECK_ONLY_SHAPES = [(256, 256, 256), (2048, 4096, 4096)]
SHAPES = [  # (m, n, k): every row length a multiple of 4, so that each layout takes them
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
    (256, 256, 256),  # small: launch overhead dominates
    (1000, 3000, 500),  # no dimension a multiple of a tile
]
_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}


def baselines(layout):
    trans_a, trans_b = _TRANS[layout]
    ops = torch.ops.primus_turbo_cpp_extension

    def hipblaslt(a, a_scale_inv, b, b_scale_inv, out):
        out.copy_(
            ops.hipblaslt_gemm_fp8(
                a, a_scale_inv, b, b_scale_inv, out.dtype, trans_a, trans_b, False, "TENSORWISE", 0.0, None
            )
        )

    return {
        "hipblaslt_plus_copy": hipblaslt,
        "triton_persistent": functools.partial(triton_persistent, layout=layout),
    }


if __name__ == "__main__":
    _bench.main(__file__)
