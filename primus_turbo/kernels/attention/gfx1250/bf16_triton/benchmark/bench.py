###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/gfx1250/bf16_triton: the shapes and baselines that the attention harness checks and times.

    python -m primus_turbo.kernels bench attention/gfx1250/bf16_triton [--record]

No other Cell of the contract is validated on gfx1250 yet: timed alone. Run it on a GPU nothing else uses.
"""

SHAPES = [  # (b, sq, sk, hq, hk, dqk, dv)
    (4, 4096, 4096, 32, 8, 128, 128),  # Llama 3 8B
    (2, 8192, 8192, 32, 8, 128, 128),
    (8, 2048, 2048, 64, 8, 128, 128),  # Llama 3 70B
    (4, 4096, 4096, 64, 8, 64, 64),  # GPT-OSS head dim
    (1, 4096, 4096, 128, 128, 192, 128),  # DeepSeek MLA heads
]
SKIP_UNSUPPORTED = True
BASELINES = {}


if __name__ == "__main__":
    from primus_turbo.kernels import _bench

    _bench.main(__file__)
