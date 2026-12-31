###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm/gfx950/fp8_tensorwise_grouped_m_persistent_triton with its harness (protocol grouped-gemm-latency-v1).

    python -m primus_turbo.kernels bench grouped_gemm/gfx950/fp8_tensorwise_grouped_m_persistent_triton [--record]

One gfx950 GPU. For each layout, shape and precision the Cell is checked against the reference on every split, then
timed on ragged groups in one interleaved run with the baselines:

  ck                  the Cell grouped_gemm/generic/fp8_tensorwise_grouped_m_ck (Composable Kernel), on the shapes its
                      supports takes on this architecture

The other precisions it claims are checked on the shapes the harness requires, not timed. ``--record`` appends a
validate and a bench record per shape to the Cell's results.jsonl.
"""

import functools

import primus_turbo.pytorch  # noqa: F401  registers the ops of the baselines
from primus_turbo import kernels
from primus_turbo.kernels import _bench
from primus_turbo.kernels.grouped_gemm.generic.fp8_tensorwise_grouped_m_ck.src.entry import run as ck

CK = kernels.by_id("grouped_gemm/generic/fp8_tensorwise_grouped_m_ck")

PRECISIONS = ("fp8_e4m3",)
CHECK_ONLY_PRECISIONS = ("fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
SKIP_UNSUPPORTED = True  # NN with n not a multiple of 16 is refused here (src/supports.py)
SHAPES = [  # (g, m, n, k)
    (8, 32768, 2048, 7168),  # DeepSeek-V3, 8 experts of a rank, 4096 tokens each: first layer
    (8, 32768, 7168, 2048),  # and second layer; the other way round, their dgrads
    (32, 131072, 2048, 7168),  # 32 experts
    (32, 8192, 2048, 7168),  # 256 tokens per expert
    (16, 65536, 4096, 4096),
    (64, 4096, 768, 256),  # many short groups
    (4, 1024, 256, 256),  # small: launch overhead dominates
    (5, 3000, 1000, 512),  # m and n not multiples of a tile
]


def baselines(layout, shape):
    if not kernels.accepts(CK, kernels.request(CK, shape, layout, arch="gfx950")):
        return {}
    return {"ck": functools.partial(ck, layout=layout)}


if __name__ == "__main__":
    _bench.main(__file__)
