###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Pre-quantized FP8 weights for a sharded all-gather (FSDP2): pack the shard, gather the packs, use them as the weight.

``gemm_fp8`` with ``Float8QuantConfig(granularity=TENSORWISE, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)`` (a tensorwise FP8
forward and an MXFP4 backward on the 16-point Hadamard) packs its weight ``[N, K]`` twice per step: the FP8 row pack the forward GEMM reads and
the MXFP4 column pack the data gradient reads. After an FSDP2 all-gather of the bf16 weight every rank packs the whole weight. Here each rank
packs only its shard and the packs are gathered instead (about 1.53 bytes per element against 2 for bf16), so the step does ``1 / world`` of the
packing, off the compute stream, and no bf16 copy of the gathered weight exists:

1. ``fp8_weight_amax(shards, group)``: the global abs-max of every weight (one fused norm, one all-reduce), once per optimizer step, after the
   step and before the next forward: the weight's scale is the *current* amax of the weight, not a delayed one;
2. ``FP8H16ShardPacker(n, k, world, dtype, device)(shard, amax[i:i + 1])``: the four values a rank contributes: the FP8 rows (flat), the two
   column payloads ``[K, ns/2]`` and ``[K, ns/32]`` (uint8, for an all-gather that concatenates them along dim 1, ``AllGatherInput(dim=1)``) and
   the 0-d ``scale_inv``. On a torch without ``AllGatherInput``, ``col_layout="rank_major"`` returns the three payloads as flat bf16 views instead;
3. ``FP8H16PrequantizedWeight.gather(*gathered_payloads, scale_inv, n, k, world)`` (``col_layout="rank_major"`` for the flat payloads: the column
   slabs arrive stacked by rank and the weight regroups them, ``fp8_h16_col_regroup``, into the same K-major planes where the data gradient reads
   them): the gathered payloads as one tensor of the weight's shape
   and dtype, which ``gemm_fp8`` takes where it takes the bf16 weight (``kernels/gemm/gemm_fp8_h16_prequant_impl.py`` says what is served and what
   raises). Every gather after the first re-fills the same buffers: ``weight.refill(scale_inv)`` writes the step's scale in place. The
   gathered bytes are the full weight's packs bit for bit.

``fp8_h16_shard_unsupported(n, k, world)`` says whether a weight shape can be gathered this way (N and K multiples of 256, shards of whole 32-row
MX blocks: a weight with N a multiple of 1024 splits over 32 ranks). The payloads are uint8 (the FP8 rows as a plain payload, the column
payloads as ``AllGatherInput(dim=1)`` records) or, without the records, flat bf16 views (``col_layout="rank_major"``), and FSDP2's own all-gather
copy-out takes them: nothing is installed on the group (the 2-GPU FSDP2 and 2 x 2 HSDP tests gather with torch's default). Both layouts gather the
same bytes, and the weight they build serves the same GEMMs bit for bit. A weight
whose payloads change during training (a bf16 shard, then these three payloads) needs ``primus_turbo.pytorch.dist.reset_fsdp2_gather_layout``
at the step the format changes.

gfx950 only (the FlyDSL packers and GEMMs). Dense ``gemm_fp8`` only: there is no grouped op.
"""

from primus_turbo.pytorch.kernels.gemm.gemm_fp8_h16_prequant_impl import (
    FP8H16PrequantizedWeight,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_prequant import (
    FP8H16ShardPacker,
    fp8_h16_col_regroup,
    fp8_h16_shard_unsupported,
    fp8_weight_amax,
    quantize_fp8_h16_weight_shard,
)

__all__ = [
    "FP8H16PrequantizedWeight",
    "FP8H16ShardPacker",
    "fp8_h16_col_regroup",
    "fp8_h16_shard_unsupported",
    "fp8_weight_amax",
    "quantize_fp8_h16_weight_shard",
]
