###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of gemm/gfx950/mxfp8_nt_8wave_flydsl against its baselines, in one run (protocol gemm-latency-v1).

    python -m primus_turbo.kernels bench gemm/gfx950/mxfp8_nt_8wave_flydsl [--record]

Baselines, on the same MXFP8 operands and the same GPU, where they take the shape (m and n multiples of 16):

  production_hipblaslt  the production hipBLASLt MXFP8 GEMM, writing into the same preallocated output
  turbo_hip             the Cell gemm/gfx950/mxfp8_nt_4wave_hip, which the default backend (TURBO) runs

Every kernel is checked against the harness reference first and only timed when it passes. Needs one gfx950 GPU
that nothing else uses. The untuned path (PRIMUS_TURBO_AUTO_TUNE off) is what is timed. ``--record`` appends a
validate and a bench record per shape to the Cell's results.jsonl.
"""

import torch

import primus_turbo.pytorch  # noqa: F401  loads the extension that provides the baselines
from primus_turbo import kernels
from primus_turbo.kernels import _bench

PRECISIONS = ("mxfp8_e4m3",)
SHAPES = [  # (m, n, k)
    (2048, 4096, 4096),  # Llama-3 8B at 2048 tokens: attention projections
    (2048, 14336, 4096),  # MLP up
    (2048, 4096, 14336),  # MLP down
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (16384, 16384, 16384),
    (256, 256, 512),  # small: launch overhead dominates
    (1008, 3024, 512),  # m and n no multiple of a tile
    (1000, 3000, 512),  # m and n no multiple of 16: no baseline takes it
]
CHECK_ONLY_PRECISIONS = ("mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
CHECK_ONLY_SHAPES = [(256, 256, 512), (2048, 4096, 4096), (1000, 3000, 512)]


def baselines(layout, shape):
    if shape["m"] % 16 or shape["n"] % 16:
        return {}
    ops = torch.ops.primus_turbo_cpp_extension

    def hipblaslt(a, a_scale, b, b_scale, out):
        ops.hipblaslt_gemm_fp8(
            a, a_scale, b, b_scale, out.dtype, False, True, False, "MX_BLOCKWISE", 0.0, out
        )

    return {"production_hipblaslt": hipblaslt, "turbo_hip": kernels.entry("gemm/gfx950/mxfp8_nt_4wave_hip")}


if __name__ == "__main__":
    _bench.main(__file__)
