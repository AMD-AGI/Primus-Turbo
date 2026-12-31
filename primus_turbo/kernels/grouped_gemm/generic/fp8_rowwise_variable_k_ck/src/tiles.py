###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tile configuration of the component grouped_gemm/_common/ck a shape runs, by name
(ck_grouped_gemm_kernel_instance_factory.cu): by rule, on the operand formats and the divisibility of the output
columns. Plain data and arithmetic."""

# Per architecture: the tiles for an n that is a multiple of 256, of 128, and for any other n.
_TILES = {
    "gfx942": (
        "256x256x128_32x32x32_2x2x1",
        "256x128x128_32x32x32_2x2x1",
        "256x128x128_32x32x32_2x2x1_padding",
    ),
    "gfx950": (
        "256x256x128_16x16x128_2x2x1",
        "256x256x128_16x16x128_2x2x1_padding",
        "128x128x128_32x32x64_2x2x1",
    ),
}
# The one tile gfx942 has for operands of two FP8 formats.
_MIXED = "256x256x128_32x32x16_2x2x1_padding"


def tile(arch: str, mixed: bool, n: int) -> str:
    """The tile of a GEMM with ``n`` output columns on ``arch``; ``mixed``: the operands are of two FP8 formats."""
    if mixed and arch == "gfx942":
        return _MIXED
    n256, n128, other = _TILES[arch]
    return n256 if n % 256 == 0 else n128 if n % 128 == 0 else other


def explain(shape: dict, precision: str) -> dict:
    """For ``python -m primus_turbo.kernels explain``: the tile a call of ``shape`` runs on each architecture,
    without ``trans_c`` and with it (an output of ``m`` columns)."""
    mixed = precision in ("fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
    config = {arch: tile(arch, mixed, shape["n"]) for arch in _TILES}
    config.update({f"{arch} trans_c": tile(arch, mixed, shape["m"]) for arch in _TILES})
    return {"source": "rule", "config": config}
