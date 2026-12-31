###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tile configuration of the component gemm/_common/ck a shape runs, by name (ck_gemm_kernel_instance_factory.cu):
by rule, on the divisibility of n and k. Plain data and arithmetic."""

# Per architecture: the tile for a k that is not a multiple of 128, then those for an n that is a multiple of 256,
# of 128, and for any other n.
_TILES = {
    "gfx942": (
        "256x128x128_32x32x32_2x2x1_padK",
        "256x256x128_32x32x32_2x2x1",
        "256x128x128_32x32x32_2x2x1",
        "256x128x128_32x32x32_2x2x1_padding",
    ),
    "gfx950": (
        "256x128x128_16x16x128_2x2x1_padK",
        "256x256x128_16x16x128_2x2x1",
        "256x128x128_16x16x128_2x2x1",
        "128x128x128_32x32x64_2x2x1_padding",
    ),
}


def tile(arch: str, n: int, k: int) -> str:
    """The tile of a GEMM with ``n`` output columns and a reduction of ``k`` on ``arch``."""
    pad_k, n256, n128, other = _TILES[arch]
    if k % 128:
        return pad_k
    return n256 if n % 256 == 0 else n128 if n % 128 == 0 else other


def explain(shape: dict, precision: str) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the tile a call of ``shape`` runs on each architecture."""
    return {"source": "rule", "config": {arch: tile(arch, shape["n"], shape["k"]) for arch in _TILES}}
