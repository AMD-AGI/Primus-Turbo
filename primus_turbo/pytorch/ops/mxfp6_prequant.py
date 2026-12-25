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
``MXFP6PrequantizedWeight.from_format_planes(fmt, planes, n, k)`` builds the weight of either plane format: ``a6w6`` the
tilescale weight above, ``a6w4h16`` (``MXFP6A6W4PrequantizedWeight``, ``gemm_fp6_a6w4_prequant_impl``) the weight of the A6W4
recipe, whose planes are the packs ``gemm_fp6_a6w4_*_impl`` read, held as views, with the plane-reading ops
``gemm_fp6_a6w4_planes_fwd_impl`` / ``gemm_fp6_a6w4_planes_bwd_impl`` behind it. The fused MLP ops of the A6W4 recipe, ``mlp_fp6`` and
``mlp_proj_fp6``, take it as every one of their weights (``mlp_fp6_a6w4_planes_*_impl``, ``mlp_proj_fp6_a6w4_planes_*_impl``: no weight pack
launches, the bytes of the same op on the bf16 weights).

An FSDP2 weight of the A6W4 recipe gathers shard packs the same way the A6W6 one does (``kernels/quantization/quantization_fp6_a6w4_prequant.py``):
``A6W4ShardPacker(n, k, world, dtype, device)(shard)`` returns the four payloads a rank contributes (the forward planes 1-D, the dgrad slabs ``[K, ns/4]``
and ``[K, ns/64]`` as bf16 views, so the all-gather can concatenate them along dim 1), and ``MXFP6A6W4PrequantizedWeight.gather(*gathered_payloads, n, k, world,
col_layout=...)`` is the weight over the gathered bytes: the same ``a6w4h16`` planes as above, whatever the gather. ``mxfp6_a6w4_shard_unsupported(n, k,
world, one_pass_copy_out=...)`` says whether a weight shape can be gathered this way.

With ``A6W4ShardPacker(..., one_pass_copy_out=True)`` the payloads are uint8 (scale rows of ``ns / 32`` bytes) and a shard needs only 32 rows, which
is every Flux A6W4 weight at 32 ranks (the bf16 payloads need 64); FSDP2's group must then copy out with ``A6W4CopyOut``, a one-pass function
(``kernels/quantization/quantization_fp6_a6w4_copy_out.py``): ``install_a6w4_copy_out(model, is_a6w4_shard)`` installs it after ``fully_shard`` on the
param groups that hold such weights and returns the route it used, and ``a6w4_copy_out_route()`` says before any model exists whether this torch has one
(``"none"``: build the payloads with ``one_pass_copy_out=False``). On the first gather of each layout the function also runs torch's default function into
scratch buffers and compares the bytes: a torch that changes the contract is warned about once and that layout keeps torch's function.
"""

from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_prequant_impl import (
    MXFP6A6W4PrequantizedWeight,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_prequant_impl import (
    MXFP6PrequantizedWeight,
    gemm_fp6_planes_impl,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_copy_out import (
    A6W4CopyOut,
    A6W4CopyOutInstall,
    a6w4_copy_out_route,
    install_a6w4_copy_out,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_prequant import (
    A6W4ShardPacker,
    mxfp6_a6w4_gather_regroup,
    mxfp6_a6w4_shard_unsupported,
    quantize_a6w4_weight_shard,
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
    "A6W4CopyOut",
    "A6W4CopyOutInstall",
    "A6W4ShardPacker",
    "MXFP6A6W4PrequantizedWeight",
    "MXFP6PlaneFormat",
    "MXFP6PrequantGeometry",
    "MXFP6PrequantizedWeight",
    "MXFP6RangePacker",
    "MXFP6ShardPacker",
    "MXFP6UnitShardPacker",
    "PLANE_FORMATS",
    "RANGE_ROWS",
    "a6w4_copy_out_route",
    "gemm_fp6_planes_impl",
    "install_a6w4_copy_out",
    "mxfp6_a6w4_gather_regroup",
    "mxfp6_a6w4_shard_unsupported",
    "mxfp6_dgrad_relayout",
    "mxfp6_prequant_fixup",
    "mxfp6_prequant_geometry",
    "mxfp6_prequant_payloads",
    "mxfp6_prequant_unsupported",
    "mxfp6_range_plane_bytes",
    "mxfp6_range_plane_views",
    "mxfp6_range_unsupported",
    "quantize_a6w4_weight_shard",
    "quantize_mxfp6_dual_out",
    "quantize_mxfp6_weight_shard",
]
