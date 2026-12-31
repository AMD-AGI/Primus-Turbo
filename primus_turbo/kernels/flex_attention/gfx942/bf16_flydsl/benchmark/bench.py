###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of flex_attention/gfx942/bf16_flydsl: the shapes and baselines that the flex attention harness checks and times.

    python -m primus_turbo.kernels bench flex_attention/gfx942/bf16_flydsl [--record]

Timed against the Triton Cell of the same contract. Run it on a GPU nothing else uses.
"""

SHAPES = [  # (b, sq, sk, hq, hk, dqk, dv)
    (4, 4096, 4096, 32, 8, 128, 128),
    (2, 8192, 8192, 32, 8, 128, 128),
    (4, 4096, 4096, 64, 8, 64, 64),
    (1, 4096, 4096, 128, 128, 192, 128),
]
SKIP_UNSUPPORTED = True


def baselines(layout):
    """The baselines: other Cells of the same contract, each as its entries."""
    from primus_turbo import kernels

    named = {
        "triton": "flex_attention/generic/bf16_triton",
    }
    return {name: kernels.entry(kid) for name, kid in named.items()}


if __name__ == "__main__":
    from primus_turbo.kernels import _bench

    _bench.main(__file__)
