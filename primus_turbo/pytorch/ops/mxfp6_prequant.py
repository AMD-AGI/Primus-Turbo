###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Pre-quantized MXFP6 weights for a sharded all-gather (FSDP2): pack the shard, gather the packs, use them as the weight.

An FSDP2 training step all-gathers each bf16 weight and ``gemm_fp6`` / ``mlp_fp6`` / ``mlp_proj_fp6`` then pack the whole
``[N, K]`` weight on every rank, twice (the forward MXFP6 pack and the MXFP4 dgrad pack). Here each rank packs only its
shard and the packs are gathered instead (about two thirds of the bytes of the bf16 weight), so the step does ``1 / world``
of the packing, off the compute stream, and no bf16 copy of the gathered weight exists:

1. ``mxfp6_prequant_payloads(shard, n, world)``: the five byte payloads a rank contributes to the all-gather;
2. ``MXFP6PrequantizedWeight.gather(*gathered_payloads, n, k, world)``: the gathered payloads as one tensor of the weight's
   shape and dtype. ``gemm_fp6`` / ``mlp_fp6`` / ``mlp_proj_fp6`` take it where they take the bf16 weight and read the
   packs (``kernels/gemm/gemm_fp6_prequant_impl.py`` says what is served and what raises). The result holds the gathered
   packs bit for bit as ``quantize_mxfp6_dual(weight, "ts_b", "fp4_b")`` of the whole weight would write them.

Needs the ``mxfp6_backend: flydsl_hybrid`` GEMMs (the tilescale layout) and the MXFP4 backward
(``Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)``): the weight carries those two packs and no
other. ``mxfp6_prequant_unsupported(n, k, world)`` says whether a weight shape can be gathered this way.

A flat (ZeRO-1) bucket gathers range-closed planes instead (``kernels/quantization/quantization_fp6_range.py``): every plane
byte of a weight depends on one 256-row range of it, so each owner rank packs its range straight into its slice of the
planes (``quantize_mxfp6_dual_out``), the planes are all-gathered, and ``MXFP6PrequantizedWeight.from_planes`` reads the
gathered bytes as they are (the dgrad codes through ``mxfp6_dgrad_relayout`` where a weight spans several ranges).
"""

from primus_turbo.pytorch.kernels.gemm.gemm_fp6_prequant_impl import (
    MXFP6PrequantizedWeight,
    gemm_fp6_planes_impl,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_prequant import (
    MXFP6PrequantGeometry,
    MXFP6ShardPacker,
    MXFP6UnitShardPacker,
    mxfp6_prequant_fixup,
    mxfp6_prequant_geometry,
    mxfp6_prequant_payloads,
    mxfp6_prequant_unsupported,
    quantize_mxfp6_weight_shard,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_range import (
    PLANE_FORMATS,
    RANGE_ROWS,
    MXFP6PlaneFormat,
    MXFP6RangePacker,
    mxfp6_dgrad_relayout,
    mxfp6_range_plane_bytes,
    mxfp6_range_plane_views,
    mxfp6_range_unsupported,
    quantize_mxfp6_dual_out,
)

__all__ = [
    "MXFP6PlaneFormat",
    "MXFP6PrequantGeometry",
    "MXFP6PrequantizedWeight",
    "MXFP6RangePacker",
    "MXFP6ShardPacker",
    "MXFP6UnitShardPacker",
    "PLANE_FORMATS",
    "RANGE_ROWS",
    "gemm_fp6_planes_impl",
    "mxfp6_dgrad_relayout",
    "mxfp6_prequant_fixup",
    "mxfp6_prequant_geometry",
    "mxfp6_prequant_payloads",
    "mxfp6_prequant_unsupported",
    "mxfp6_range_plane_bytes",
    "mxfp6_range_plane_views",
    "mxfp6_range_unsupported",
    "quantize_mxfp6_dual_out",
    "quantize_mxfp6_weight_shard",
]
