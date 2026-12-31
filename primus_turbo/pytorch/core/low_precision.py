###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from dataclasses import dataclass
from typing import Optional, Tuple

from torch._library.opaque_object import register_opaque_type

from primus_turbo.common.backend import BackendType
from primus_turbo.common.low_precision import (  # noqa: F401 -- the public names stay importable from here
    DEFAULT_BLOCK_SIZE,
    MXFP4_BLOCK_SIZE,
    MXFP4_PADDING_ALIGN_SIZE,
    MXFP6_BLOCK_SIZE,
    MXFP6_GUARD_K_TILES,
    MXFP6_K_TILE_SIZE,
    MXFP6_PACKED_TILE_BYTES,
    MXFP6_SCALE_TILE_BYTES,
    MXFP6_TILE_SIZE,
    MXFP8_BLOCK_SIZE,
    MXFP8_PADDING_ALIGN_SIZE,
    Format,
    OpaqueBaseMeta,
    ScaleDtype,
    ScalingGranularity,
    ScalingRecipe,
    ScalingStrategy,
    check_fp8_ocp_support,
    check_fp8_support,
    check_mxfp4_support,
    check_mxfp8_support,
    float4_e2m1fn_x2,
    float8_e4m3,
    float8_e5m2,
    is_fp4_dtype,
    is_fp8_dtype,
    quant_config_fx_repr,
)
from primus_turbo.common.mxfp6 import check_mxfp6_support  # noqa: F401 -- public here

__all__ = ["float8_e4m3", "float8_e5m2"]


@dataclass(unsafe_hash=True)  # hashable so it can be an opaque custom-op argument
class Float8QuantConfig(metaclass=OpaqueBaseMeta):
    """FP8 quantization settings.

    ``default_backend`` (opt-in, ``None`` keeps each GEMM's default, that of
    ``pytorch/ops/gemm/dispatch/policies/<arch>.py``): the backend ``gemm_fp8`` tries first for every
    GEMM it runs, forward and backward, in place of that default. It is a default, not a pin: a backend set with
    ``set_gemm_backend()`` / ``PRIMUS_TURBO_GEMM_BACKEND`` or chosen by auto-tune still
    takes precedence, and a shape the backend cannot run falls back to another one as any
    default does (an error under ``PRIMUS_TURBO_STRICT_DISPATCH=1``). Only the dense FP8
    GEMMs read it; ``grouped_gemm_fp8`` rejects a config that sets it.
    """

    format: Format = Format.E4M3
    granularity: ScalingGranularity = ScalingGranularity.TENSORWISE
    strategy: ScalingStrategy = ScalingStrategy.DYNAMIC
    scale_dtype: ScaleDtype = ScaleDtype.FP32
    block_size: Optional[int] = None  # Default: not used for tensorwise/rowwise
    default_backend: Optional[BackendType] = None

    def __fx_repr__(self) -> Tuple[str, dict]:
        return quant_config_fx_repr(self)

    def __post_init__(self):
        assert self.default_backend is None or isinstance(self.default_backend, BackendType), (
            f"default_backend must be a BackendType or None, got {self.default_backend!r}"
        )

        if self.granularity == ScalingGranularity.BLOCKWISE:
            assert self.block_size is not None, "block_size must be set when granularity is BLOCKWISE"

        if self.granularity == ScalingGranularity.MX_BLOCKWISE:
            mx_support_block_size = [MXFP8_BLOCK_SIZE]
            assert self.block_size in mx_support_block_size, (
                f"block_size should be {mx_support_block_size} when granularity is MX_BLOCKWISE"
            )

            mx_support_scale_dtype = ScaleDtype.E8M0
            assert self.scale_dtype == mx_support_scale_dtype, (
                f"scale_dtype should be {mx_support_scale_dtype} when granularity is MX_BLOCKWISE"
            )

    def tensorwise_scaling(self) -> bool:
        return (
            self.granularity == ScalingGranularity.TENSORWISE
            and self.strategy == ScalingStrategy.DYNAMIC
            and self.scale_dtype == ScaleDtype.FP32
        )

    def rowwise_scaling(self) -> bool:
        return self.granularity == ScalingGranularity.ROWWISE and self.scale_dtype == ScaleDtype.FP32

    def blockwise_scaling(self) -> bool:
        return self.granularity == ScalingGranularity.BLOCKWISE and self.scale_dtype == ScaleDtype.FP32

    def mxfp8_scaling(self) -> bool:
        return self.granularity == ScalingGranularity.MX_BLOCKWISE and self.scale_dtype == ScaleDtype.E8M0


@dataclass(unsafe_hash=True)  # hashable so it can be an opaque custom-op argument
class Float4QuantConfig(metaclass=OpaqueBaseMeta):
    """MXFP4 quantization settings. ``use_preshuffle``: the quantizer shuffles the scales and the data
    (``ScalingRecipe.shuffle_scale`` and ``shuffle_out``)."""

    format: Format = Format.E2M1_X2
    granularity: ScalingGranularity = ScalingGranularity.MX_BLOCKWISE
    strategy: ScalingStrategy = ScalingStrategy.DYNAMIC
    scale_dtype: ScaleDtype = ScaleDtype.E8M0
    block_size: int = 32
    use_preshuffle: bool = False
    # E8M0 scale exponent bias: 0=half ULP, 1=one ULP, 2=three-eighths ULP.
    # Reference: Jianlin Yu et al., "MXAttention", arXiv:2607.24377.
    # https://arxiv.org/abs/2607.24377
    scale_rounding_mode: int = 0

    def __fx_repr__(self) -> Tuple[str, dict]:
        return quant_config_fx_repr(self)

    def __post_init__(self):
        assert self.granularity == ScalingGranularity.MX_BLOCKWISE, (
            "Float4QuantConfig currently only supports MX_BLOCKWISE granularity"
        )

        mx_support_block_size = [MXFP4_BLOCK_SIZE]
        assert self.block_size in mx_support_block_size, (
            f"block_size should be {mx_support_block_size} when granularity is MX_BLOCKWISE"
        )
        assert self.format == Format.E2M1_X2, "Format must be E2M1_X2 for Float4QuantConfig"
        assert self.scale_rounding_mode in (0, 1, 2), "scale_rounding_mode must be 0, 1, or 2"

        mx_support_scale_dtype = ScaleDtype.E8M0
        assert self.scale_dtype == mx_support_scale_dtype, (
            f"scale_dtype should be {mx_support_scale_dtype} when granularity is MX_BLOCKWISE"
        )

    def mxfp4_scaling(self) -> bool:
        return self.granularity == ScalingGranularity.MX_BLOCKWISE and self.scale_dtype == ScaleDtype.E8M0


# Lets a config travel through a torch.library custom op as a single argument rather
# than being flattened into scalars. A "value" type is specialized into the compiled
# graph and guarded on equality, which is what a static recipe wants. Note the schema
# admits these only as required parameters: neither a default nor an Optional of an
# opaque type is inferrable.
for _opaque_cls in (Float8QuantConfig, Float4QuantConfig):
    register_opaque_type(_opaque_cls, typ="value")
