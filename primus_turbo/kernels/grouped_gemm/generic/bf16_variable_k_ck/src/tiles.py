###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tile configuration of the component grouped_gemm/_common/ck a shape runs, by name
(ck_grouped_gemm_kernel_instance_factory.cu): by rule, on the divisibility of n. Plain data and arithmetic."""

# Per architecture: the tiles for an n that is a multiple of 256, of 128, and for any other n.
_TILES = {
    "gfx942": ("128x128x64_16x16x16_2x2x1", "128x128x64_16x16x16_2x2x1", "128x128x64_16x16x16_2x2x1_padding"),
    "gfx950": ("256x256x64_32x32x16_2x2x1", "256x128x64_32x32x16_2x2x1", "256x128x64_32x32x16_2x2x1_padding"),
}


def tile(arch: str, n: int) -> str:
    """The tile of a variable-K GEMM with ``n`` output columns on ``arch``."""
    n256, n128, other = _TILES[arch]
    return n256 if n % 256 == 0 else n128 if n % 128 == 0 else other


def explain(shape: dict, precision: str) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the tile a call of ``shape`` runs on each architecture."""
    return {"source": "rule", "config": {arch: tile(arch, shape["n"]) for arch in _TILES}}
