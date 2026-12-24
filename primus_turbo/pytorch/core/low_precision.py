###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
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

__all__ = ["float8_e4m3", "float8_e5m2"]


def check_mxfp6_support(device: Optional[torch.device] = None) -> Tuple[bool, str]:
    """Return whether ``gemm_fp6`` can run on ``device`` (default: the current device), and why not.

    The same check ``gemm_fp6`` runs before each call, so it needs more than the gfx950 check of
    ``check_mxfp4_support`` / ``check_mxfp8_support`` and takes the device an operand lives on.
    Never raises.
    """
    # Imported when called: the MXFP6 module imports this one.
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
        check_mxfp6_support as _check_mxfp6_support,
    )

    return _check_mxfp6_support(device)


@dataclass(unsafe_hash=True)  # hashable so it can be an opaque custom-op argument
class Float8QuantConfig(metaclass=OpaqueBaseMeta):
    """FP8 quantization settings.

    ``default_backend`` (opt-in, ``None`` keeps each GEMM's built-in default): the backend
    ``gemm_fp8`` tries first for every GEMM it runs, forward and backward, in place of the
    one hard-coded per stage. It is a default, not a pin: a backend set with
    ``set_gemm_backend()`` / ``PRIMUS_TURBO_GEMM_BACKEND`` or chosen by auto-tune still
    takes precedence, and a shape the backend cannot run falls back to another one as any
    default does (an error under ``PRIMUS_TURBO_STRICT_DISPATCH=1``). Only the dense FP8
    GEMMs read it; ``grouped_gemm_fp8`` rejects a config that sets it.
    With an MXFP4 backward (below) it covers the forward GEMM only; the backward GEMMs read
    ``fp4_backward.default_backend``.

    ``dgrad_format`` / ``wgrad_format`` (``None`` keeps the backward in the forward's format; the
    mirror of :class:`Float6QuantConfig`'s fields): ``Format.E2M1_X2`` runs ``gemm_fp8``'s backward
    GEMMs in MXFP4 while the forward keeps its own format. Only on gfx950, and both fields must be
    equal for now. The MXFP4 recipe follows the forward granularity: with ``MX_BLOCKWISE`` (an
    MXFP8 forward) it is ``gemm_fp4``'s own backward (same recipes, same kernels); other
    granularities have no MXFP4 recipe yet and raise ``ValueError``. ``fp4_backward`` configures
    it: the :class:`Float4QuantConfig` a user passes to ``gemm_fp4`` (gradient stochastic rounding,
    scale rounding, preshuffle, ``default_backend``). ``None`` means ``Float4QuantConfig()``; it is accepted only together
    with an ``E2M1_X2`` backward format. ``format=Format.HYBRID`` (E5M2 gradients) is refused with
    an MXFP4 backward: the gradients are MXFP4, so the E5M2 part would be silently ignored.
    The MXFP4 backward is read by the dense ``gemm_fp8`` only: ``grouped_gemm_fp8``
    raises ``ValueError`` for a config that sets any of the three fields, so a
    config shared between dense and grouped layers cannot give MXFP4 gradients on one and MXFP8 on
    the other. The operands of the MXFP4 path are bfloat16 or float16 (as for ``gemm_fp4``), where
    the all-MXFP8 path also takes float32.
    """

    format: Format = Format.E4M3
    granularity: ScalingGranularity = ScalingGranularity.TENSORWISE
    strategy: ScalingStrategy = ScalingStrategy.DYNAMIC
    scale_dtype: ScaleDtype = ScaleDtype.FP32
    block_size: Optional[int] = None  # Default: not used for tensorwise/rowwise
    default_backend: Optional[BackendType] = None
    dgrad_format: Optional[Format] = None
    wgrad_format: Optional[Format] = None
    fp4_backward: Optional["Float4QuantConfig"] = None

    def __fx_repr__(self) -> Tuple[str, dict]:
        return quant_config_fx_repr(self)

    def __post_init__(self):
        assert self.default_backend is None or isinstance(self.default_backend, BackendType), (
            f"default_backend must be a BackendType or None, got {self.default_backend!r}"
        )

        for name in ("dgrad_format", "wgrad_format"):
            value = getattr(self, name)
            if value is not None and value != Format.E2M1_X2:
                raise ValueError(f"Float8QuantConfig {name} must be None or E2M1_X2, got {value!r}")
        if self.dgrad_format != self.wgrad_format:
            raise ValueError(
                "Float8QuantConfig needs dgrad_format == wgrad_format for now, got "
                f"dgrad_format={self.dgrad_format!r}, wgrad_format={self.wgrad_format!r}"
            )
        if self.fp4_backward is not None and not isinstance(self.fp4_backward, Float4QuantConfig):
            raise ValueError(f"fp4_backward must be a Float4QuantConfig or None, got {self.fp4_backward!r}")
        if self.mxfp4_backward():
            if self.granularity != ScalingGranularity.MX_BLOCKWISE:
                raise ValueError(
                    "an E2M1_X2 dgrad_format / wgrad_format takes its MXFP4 recipe from the forward "
                    "granularity, and only MX_BLOCKWISE (gemm_fp4's recipe) has one for now, got "
                    f"{self.granularity!r}"
                )
            if self.format == Format.HYBRID:
                raise ValueError(
                    "an E2M1_X2 dgrad_format / wgrad_format cannot be combined with format=HYBRID: the "
                    "backward is MXFP4, so HYBRID's E5M2 gradients would be ignored. Use E4M3 or E5M2."
                )
        elif self.fp4_backward is not None:
            raise ValueError("fp4_backward is only read when dgrad_format and wgrad_format are E2M1_X2")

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

    def mxfp4_backward(self) -> bool:
        """True when the backward GEMMs run in MXFP4 (``dgrad_format`` / ``wgrad_format`` are ``E2M1_X2``)."""
        return self.dgrad_format == Format.E2M1_X2 and self.wgrad_format == Format.E2M1_X2


# The backends ``gemm_fp4`` registers: ``Float4QuantConfig.default_backend`` is one of them.
MXFP4_DEFAULT_BACKENDS = (BackendType.AITER, BackendType.HIPBLASLT)


@dataclass(unsafe_hash=True)  # hashable so it can be an opaque custom-op argument
class Float4QuantConfig(metaclass=OpaqueBaseMeta):
    """MXFP4 quantization settings.

    ``default_backend`` (opt-in, ``None`` keeps ``gemm_fp4``'s built-in default: AITER when
    ``use_preshuffle`` is set, otherwise HIPBLASLT): the backend ``gemm_fp4`` tries first for
    every GEMM it runs, forward and backward. It is a default, not a pin: a backend set with
    ``set_gemm_backend()`` / ``PRIMUS_TURBO_GEMM_BACKEND`` or chosen by auto-tune still takes
    precedence, and a shape the backend cannot run falls back to another one as any default
    does.
    ``use_preshuffle=True`` accepts ``AITER`` (or ``None``) only: the preshuffled scales are
    AITER's layout, which hipBLASLt always refuses.
    """

    format: Format = Format.E2M1_X2
    granularity: ScalingGranularity = ScalingGranularity.MX_BLOCKWISE
    strategy: ScalingStrategy = ScalingStrategy.DYNAMIC
    scale_dtype: ScaleDtype = ScaleDtype.E8M0
    block_size: int = 32
    use_gradient_sr: bool = False
    use_preshuffle: bool = False
    # E8M0 scale exponent bias: 0=half ULP, 1=one ULP, 2=three-eighths ULP.
    # Reference: Jianlin Yu et al., "MXAttention", arXiv:2607.24377.
    # https://arxiv.org/abs/2607.24377
    scale_rounding_mode: int = 0
    default_backend: Optional[BackendType] = None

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
        if self.default_backend is not None and not isinstance(self.default_backend, BackendType):
            raise ValueError(f"default_backend must be a BackendType or None, got {self.default_backend!r}")
        if self.default_backend is not None and self.default_backend not in MXFP4_DEFAULT_BACKENDS:
            raise ValueError(
                f"Float4QuantConfig default_backend must be None or one of "
                f"{[b.name for b in MXFP4_DEFAULT_BACKENDS]}, got {self.default_backend!r}"
            )
        if self.use_preshuffle and self.default_backend == BackendType.HIPBLASLT:
            raise ValueError(
                f"Float4QuantConfig default_backend={self.default_backend.name} cannot be combined with "
                "use_preshuffle=True: the preshuffled operands are in AITER's layout, which "
                "hipBLASLt always refuses"
            )

        mx_support_scale_dtype = ScaleDtype.E8M0
        assert self.scale_dtype == mx_support_scale_dtype, (
            f"scale_dtype should be {mx_support_scale_dtype} when granularity is MX_BLOCKWISE"
        )

    def mxfp4_scaling(self) -> bool:
        return self.granularity == ScalingGranularity.MX_BLOCKWISE and self.scale_dtype == ScaleDtype.E8M0


@dataclass(unsafe_hash=True)  # hashable so it can be an opaque custom-op argument
class Float6QuantConfig(metaclass=OpaqueBaseMeta):
    """MXFP6 (OCP MX E2M3) quantization config.

    Narrower than :class:`Float4QuantConfig` on purpose: the 32-point Hadamard rotation is
    part of the A6W6 operand contract (both operands must carry it for it to cancel) and is
    always applied by the packer, scaling is per 1x32 block along the contraction axis with
    E8M0 scales, and the packed layout is the one the GEMM that reads it takes. So there is no
    rotation, shuffle or stochastic-rounding switch to select between. The A6W6 GEMM is AITER's.

    ``dgrad_format`` / ``wgrad_format``: the precision of the two backward GEMMs, MXFP6 (``E2M3``, the
    default) or MXFP4 (``E2M1_X2``). An MXFP4 backward GEMM reads MXFP4 directions that the same dual packers
    write next to the MXFP6 forward ones (the 32-point Hadamard along its contraction axis, AITER's MXFP4
    quantization, raw E8M0 scales) and runs A4W4 on Turbo's MXFP4 GEMM (``gemm_fp4_impl``; HIPBLASLT by
    default, the MXFP4 backend setting applies); the forward stays MXFP6.
    """

    format: Format = Format.E2M3
    granularity: ScalingGranularity = ScalingGranularity.MX_BLOCKWISE
    strategy: ScalingStrategy = ScalingStrategy.DYNAMIC
    scale_dtype: ScaleDtype = ScaleDtype.E8M0
    block_size: int = MXFP6_BLOCK_SIZE
    dgrad_format: Format = Format.E2M3
    wgrad_format: Format = Format.E2M3

    def __fx_repr__(self) -> Tuple[str, dict]:
        return quant_config_fx_repr(self)

    def __post_init__(self):
        # Typed exceptions rather than asserts: a bad config must not survive ``python -O``.
        if self.format != Format.E2M3:
            raise ValueError(f"Float6QuantConfig format must be E2M3, got {self.format}")
        if self.granularity != ScalingGranularity.MX_BLOCKWISE:
            raise ValueError(
                f"Float6QuantConfig only supports MX_BLOCKWISE granularity, got {self.granularity}"
            )
        if self.strategy != ScalingStrategy.DYNAMIC:
            raise ValueError(f"Float6QuantConfig only supports DYNAMIC scaling, got {self.strategy}")
        if self.scale_dtype != ScaleDtype.E8M0:
            raise ValueError(f"Float6QuantConfig scale_dtype must be E8M0, got {self.scale_dtype}")
        if self.block_size != MXFP6_BLOCK_SIZE:
            raise ValueError(
                f"Float6QuantConfig block_size must be {MXFP6_BLOCK_SIZE}, got {self.block_size}"
            )
        for name in ("dgrad_format", "wgrad_format"):
            if getattr(self, name) not in (Format.E2M3, Format.E2M1_X2):
                raise ValueError(
                    f"Float6QuantConfig {name} must be E2M3 or E2M1_X2, got {getattr(self, name)}"
                )

    def mxfp6_scaling(self) -> bool:
        return self.granularity == ScalingGranularity.MX_BLOCKWISE and self.scale_dtype == ScaleDtype.E8M0


# Lets a config travel through a torch.library custom op as a single argument rather
# than being flattened into scalars. A "value" type is specialized into the compiled
# graph and guarded on equality, which is what a static recipe wants. Note the schema
# admits these only as required parameters: neither a default nor an Optional of an
# opaque type is inferrable.
for _opaque_cls in (Float8QuantConfig, Float4QuantConfig, Float6QuantConfig):
    register_opaque_type(_opaque_cls, typ="value")
