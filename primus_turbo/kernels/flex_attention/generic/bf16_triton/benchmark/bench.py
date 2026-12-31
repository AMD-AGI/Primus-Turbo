###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of flex_attention/generic/bf16_triton: the shapes and baselines that the flex attention harness checks and times.

    python -m primus_turbo.kernels bench flex_attention/generic/bf16_triton [--record]

Timed against the FlyDSL Cell of the same contract for this GPU. Run it on a GPU nothing else uses.
"""

SHAPES = [  # (b, sq, sk, hq, hk, dqk, dv)
    (4, 4096, 4096, 32, 8, 128, 128),
    (2, 8192, 8192, 32, 8, 128, 128),
    (4, 4096, 4096, 64, 8, 64, 64),
    (1, 4096, 4096, 128, 128, 192, 128),
]
SKIP_UNSUPPORTED = True


def baselines(layout):
    """The FlyDSL Cell of this GPU's architecture, where there is one."""
    import torch

    from primus_turbo import kernels

    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    flydsl = {"gfx942": "flex_attention/gfx942/bf16_flydsl", "gfx950": "flex_attention/gfx950/bf16_flydsl"}
    return {"flydsl": kernels.entry(flydsl[arch])} if arch in flydsl else {}


if __name__ == "__main__":
    from primus_turbo.kernels import _bench

    _bench.main(__file__)
