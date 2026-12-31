###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/gfx950/bf16_sbhd_causal_hipkittens: the shapes and baselines that the attention harness checks and times.

    python -m primus_turbo.kernels bench attention/gfx950/bf16_sbhd_causal_hipkittens [--record]

Timed against the AITER Cell of the same contract, production's default on gfx950. Run it on a GPU nothing else uses.
"""

SHAPES = [  # (b, sq, sk, hq, hk, dqk, dv)
    (4, 4096, 4096, 32, 8, 128, 128),  # Llama 3 8B
    (2, 8192, 8192, 32, 8, 128, 128),
    (8, 2048, 2048, 64, 8, 128, 128),  # Llama 3 70B
    (4, 4096, 4096, 64, 8, 64, 64),  # GPT-OSS head dim
    (1, 4096, 4096, 128, 128, 192, 128),  # DeepSeek MLA heads
]
SKIP_UNSUPPORTED = True


def baselines(layout):
    """The baselines: other Cells of the same contract, each as its entries."""
    from primus_turbo import kernels

    named = {
        "aiter": "attention/generic/bf16_aiter",
    }
    return {name: kernels.entry(kid) for name, kid in named.items()}


if __name__ == "__main__":
    from primus_turbo.kernels import _bench

    _bench.main(__file__)
