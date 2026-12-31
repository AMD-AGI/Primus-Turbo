###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tile configuration of the component grouped_gemm/_common/ck a shape runs, by name
(ck_grouped_gemm_kernel_instance_factory.cu): by rule, on the layout and the divisibility of n. Plain data and
arithmetic."""


def tile(arch: str, layout: str, n: int) -> str:
    """The tile of a grouped-M GEMM in ``layout`` with ``n`` output columns on ``arch``."""
    if arch == "gfx942":
        if layout == "NN" and n % 256 == 0:
            return "128x256x32_32x32x16_2x2x1"
        return "128x128x64_16x16x16_2x2x1" if n % 128 == 0 else "128x128x64_16x16x16_2x2x1_padding"
    if n % 256 == 0:
        return "256x256x64_32x32x16_2x2x1"
    return "256x128x64_32x32x16_2x2x1" if n % 128 == 0 else "256x128x64_32x32x16_2x2x1_padding"


def explain(shape: dict, precision: str) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the tile a call of ``shape`` runs on each architecture (and
    layout, where that matters)."""
    n = shape["n"]
    config = {
        "gfx942 NT": tile("gfx942", "NT", n),
        "gfx942 NN": tile("gfx942", "NN", n),
        "gfx950": tile("gfx950", "NT", n),
    }
    return {"source": "rule", "config": config}
