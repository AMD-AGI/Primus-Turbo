###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from enum import Enum, auto
from typing import NamedTuple, Optional, Tuple

import torch
from torch._library.opaque_object import register_opaque_type

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.utils import get_device_compute_capability

try:
    # torch >= 2.11 requires an opaque type to carry this metaclass; older torch has
    # neither the module nor the requirement, where `type` changes nothing.
    from torch._opaque_base import OpaqueBaseMeta as _OpaqueMeta
except ImportError:  # pragma: no cover - depends on the installed torch
    _OpaqueMeta = type

__all__ = ["float8_e4m3", "float8_e5m2"]


def is_fp8_dtype(dtype):
    TORCH_FP8_DTYPE = [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    ]
    return dtype in TORCH_FP8_DTYPE


def is_fp4_dtype(dtype):
    TORCH_FP4_DTYPE = [
        torch.float4_e2m1fn_x2,
    ]
    return dtype in TORCH_FP4_DTYPE


def check_fp8_support() -> Tuple[bool, str]:
    """Return if fp8 support is available"""
    if get_device_compute_capability() >= (9, 4):
        return True, ""
    return (
        False,
        "Device compute capability gfx942 or higher required for FP8 execution.",
    )


def check_mxfp4_support() -> Tuple[bool, str]:
    """Return if fp4 support is available"""
    if get_device_compute_capability() >= (9, 5):
        return True, ""
    return (
        False,
        "Device compute capability gfx950 or higher required for FP4 execution.",
    )


def check_fp8_ocp_support() -> Tuple[bool, str]:
    """Return if fp8 ocp support is available"""
    if get_device_compute_capability() >= (9, 5):
        return True, ""
    return (
        False,
        "Device compute capability gfx950 or higher required for FP8 OCP format.",
    )


def check_mxfp8_support() -> Tuple[bool, str]:
    """Return if mxfp8 support is available"""
    if get_device_compute_capability() >= (9, 5):
        return True, ""
    return (
        False,
        "Device compute capability gfx950 or higher required for MXFP8 execution.",
    )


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


###################################################

try:
    if check_fp8_ocp_support()[0]:
        float8_e4m3 = torch.float8_e4m3fn
        float8_e5m2 = torch.float8_e5m2
    else:
        float8_e4m3 = torch.float8_e4m3fnuz
        float8_e5m2 = torch.float8_e5m2fnuz
    if check_mxfp4_support()[0]:
        float4_e2m1fn_x2 = torch.float4_e2m1fn_x2
    else:
        float4_e2m1fn_x2 = None
except AttributeError:
    raise RuntimeError("Your PyTorch build does not support FP8 types.") from None

###################################################

# Block size for MXFP4
MXFP4_BLOCK_SIZE = 32
# Padding align size for MXFP4
MXFP4_PADDING_ALIGN_SIZE = 128
# Block size for MXFP8
MXFP8_BLOCK_SIZE = 32
# Padding align size for MXFP8
MXFP8_PADDING_ALIGN_SIZE = 128
# Block size for MXFP6
MXFP6_BLOCK_SIZE = 32
# Block size for BLOCKWISE scaling
DEFAULT_BLOCK_SIZE = 128

# Geometry of AITER's "mxfp6_c0c1_256_padk2" packed operand, which its A6W6 GEMM consumes
# and the MXFP6 packer produces. Fixed by the GEMM, not tunable: 256-row by 128-K tiles of
# 6-bit codes (24 bytes per 32-value group, split over two planes), one E8M0 scale tile per
# operand tile, and two trailing guard K tiles per row of tiles whose contents are never read
# but whose space sets the row-tile stride.
MXFP6_TILE_SIZE = 256
MXFP6_K_TILE_SIZE = 128
MXFP6_GUARD_K_TILES = 2
MXFP6_PACKED_TILE_BYTES = 24576
MXFP6_SCALE_TILE_BYTES = 1024


class Format(Enum):
    """
    Supported FP8/FP6/FP4 formats.
    """

    E4M3 = auto()
    E5M2 = auto()
    E2M1_X2 = auto()
    HYBRID = auto()
    E2M3 = auto()


class ScaleDtype(Enum):
    """
    Supported FP8/FP4 Scale data type.
    """

    FP32 = auto()
    E8M0 = auto()


class ScalingGranularity(Enum):
    """
    Supported FP8/FP4 scaling granularity.
    """

    TENSORWISE = auto()
    ROWWISE = auto()
    BLOCKWISE = auto()
    MX_BLOCKWISE = auto()


class ScalingStrategy(Enum):
    """
    Supported FP8/FP4 scaling strategy.
    """

    DYNAMIC = auto()
    # Scales kept from earlier steps; see primus_turbo.pytorch.core.delayed_scale_inv.
    DELAYED = auto()


class _ScalingRecipeFields(NamedTuple):
    """
    Supported MXFP8/MXFP4 scaling recipe.

    - use_2d_block: Whether to use 2D block in quantization. Available in blockwise, MXFP8 and MXFP4.
    - use_sr: Whether to use stochastic rounding in quantization. Available in MXFP4.
    - use_rht: The tensor will be apply by random Hadamard transform. Available in MXFP4.
    - shuffle_scale: Whether to shuffle the scale tensor. Available in MXFP4.
    - shuffle_output: Whether to shuffle the output tensor. Available in MXFP4.
    """

    use_2d_block: bool = False
    use_sr: bool = False
    use_rht: bool = False

    # Memory Layout Shuffle
    shuffle_scale: bool = False
    shuffle_out: bool = False


class ScalingRecipe(_ScalingRecipeFields, metaclass=_OpaqueMeta):
    """See :class:`_ScalingRecipeFields` for the fields.

    Split so the metaclass can be attached: ``class X(NamedTuple, metaclass=...)``
    is a metaclass conflict at class creation.
    """

    def __fx_repr__(self) -> Tuple[str, dict]:
        return _quant_config_fx_repr(self)


def _quant_config_fx_repr(config) -> Tuple[str, dict]:
    """An evaluable repr plus its globals, for FX codegen of an opaque argument.

    Required by ``register_opaque_type(typ="value")``: torch.compile bakes the config
    into the graph as a constant, guarded on ``__eq__``, and regenerates it from this
    string. Enum fields have no evaluable ``repr``, so they are spelled out by name, and a
    field that is itself a config (it has ``__fx_repr__``) is nested the same way.

    Takes dataclasses and NamedTuples alike; the latter carry their fields in
    ``_asdict`` rather than ``__dict__``.
    """
    values = config._asdict() if hasattr(config, "_asdict") else config.__dict__
    globals_ = {type(config).__name__: type(config)}
    parts = []
    for name, value in values.items():
        if isinstance(value, Enum):
            parts.append(f"{name}={type(value).__name__}.{value.name}")
            globals_[type(value).__name__] = type(value)
        elif hasattr(value, "__fx_repr__"):
            nested_source, nested_globals = value.__fx_repr__()
            parts.append(f"{name}={nested_source}")
            globals_.update(nested_globals)
        else:
            parts.append(f"{name}={value!r}")
    return f"{type(config).__name__}({', '.join(parts)})", globals_


@dataclass(unsafe_hash=True)  # hashable so it can be an opaque custom-op argument
class Float8QuantConfig(metaclass=_OpaqueMeta):
    """FP8 quantization settings.

    ``default_backend`` (opt-in, ``None`` keeps each GEMM's built-in default): the backend
    ``gemm_fp8`` tries first for every GEMM it runs, forward and backward, in place of the
    one hard-coded per stage. It is a default, not a pin: a backend set with
    ``set_gemm_backend()`` / ``PRIMUS_TURBO_GEMM_BACKEND`` or chosen by auto-tune still
    takes precedence, and a shape the backend cannot run falls back to another one as any
    default does (an error under ``PRIMUS_TURBO_STRICT_DISPATCH=1``). Only the dense FP8
    GEMMs read it; ``grouped_gemm_fp8`` and ``grouped_mlp_fp8`` reject a config that sets it.
    With an MXFP4 backward (below) it covers the forward GEMM only; the backward GEMMs read
    ``fp4_backward.default_backend`` (``MX_BLOCKWISE``) or are FlyDSL kernels (``TENSORWISE``).

    ``dgrad_format`` / ``wgrad_format`` (``None`` keeps the backward in the forward's format; the
    mirror of :class:`Float6QuantConfig`'s fields): ``Format.E2M1_X2`` runs ``gemm_fp8``'s backward
    GEMMs in MXFP4 while the forward keeps its own format. Only on gfx950, and both fields must be
    equal for now. The MXFP4 recipe follows the forward granularity and is not a field (see
    :func:`mxfp4_backward_recipe`): with ``MX_BLOCKWISE`` (an MXFP8 forward) it is ``gemm_fp4``'s
    own backward (same recipes, same kernels); with ``TENSORWISE`` it is ``"h16_all"``, the backward
    of the A6W4 recipe of :class:`Float6QuantConfig` (all four backward operands rotated with the
    16-point Hadamard along their contraction axis, 1x32 blocks, E8M0 scales, round to nearest);
    other granularities have no MXFP4 recipe yet and raise ``ValueError``. ``fp4_backward``
    configures the ``MX_BLOCKWISE`` one: the :class:`Float4QuantConfig` a user passes to ``gemm_fp4``
    (gradient stochastic rounding, scale rounding, preshuffle, ``default_backend``). ``None`` means
    ``Float4QuantConfig()``; it is accepted only together with an ``E2M1_X2`` backward format. The
    ``TENSORWISE`` recipe has no knobs: it needs ``format=E4M3``, FP32 scales, ``DYNAMIC`` or
    ``DELAYED`` and a ``fp4_backward`` of ``None`` or ``Float4QuantConfig()``.
    ``format=Format.HYBRID`` (E5M2 gradients) is refused with an MXFP4 backward: the gradients are
    MXFP4, so the E5M2 part would be silently ignored.
    The MXFP4 backward is read by the dense ``gemm_fp8`` only: ``grouped_gemm_fp8`` and
    ``grouped_mlp_fp8`` raise ``ValueError`` for a config that sets any of the three fields, so a
    config shared between dense and grouped layers cannot give MXFP4 gradients on one and FP8 on
    the other. The operands of the MXFP4 path are bfloat16 or float16 (as for ``gemm_fp4``) with
    ``MX_BLOCKWISE``, where the all-MXFP8 path also takes float32, and bfloat16 with ``TENSORWISE``.

    ``strategy=ScalingStrategy.DELAYED`` (TENSORWISE with FP32 scales only): casts with scales
    kept from earlier steps instead of measuring each operand first. With an MXFP4 backward there
    is no FP8 gradient cast, so it means "update on use": every call casts the activation and the
    weight with the scale the previous call measured and writes the next one, in a
    ``DelayedScalingStateOnUse`` passed as ``gemm_fp8(..., scaling_state=state)`` (``scale_inv =
    amax / 448``; ``primus_turbo.pytorch.core.delayed_scale_inv``). DELAYED with an FP8 backward
    has no recipe in this build and ``gemm_fp8`` raises. Dense GEMMs only.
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
        return _quant_config_fx_repr(self)

    def __post_init__(self):
        assert self.default_backend is None or isinstance(self.default_backend, BackendType), (
            f"default_backend must be a BackendType or None, got {self.default_backend!r}"
        )

        if self.strategy == ScalingStrategy.DELAYED:
            assert (
                self.granularity == ScalingGranularity.TENSORWISE and self.scale_dtype == ScaleDtype.FP32
            ), "ScalingStrategy.DELAYED needs TENSORWISE granularity with FP32 scales"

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
            mxfp4_backward_recipe(self)  # the per-granularity checks, naming the field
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
MXFP4_DEFAULT_BACKENDS = (BackendType.AITER, BackendType.HIPBLASLT, BackendType.FLYDSL)


@dataclass(unsafe_hash=True)  # hashable so it can be an opaque custom-op argument
class Float4QuantConfig(metaclass=_OpaqueMeta):
    """MXFP4 quantization settings.

    ``default_backend`` (opt-in, ``None`` keeps ``gemm_fp4``'s built-in default: AITER when
    ``use_preshuffle`` is set, otherwise HIPBLASLT): the backend ``gemm_fp4`` tries first for
    every GEMM it runs, forward and backward. It is a default, not a pin: a backend set with
    ``set_gemm_backend()`` / ``PRIMUS_TURBO_GEMM_BACKEND`` or chosen by auto-tune still takes
    precedence, and a shape the backend cannot run falls back to another one as any default
    does. Only ``gemm_fp4`` reads it: ``grouped_gemm_fp4``, ``mlp_fp4`` and ``grouped_mlp_fp4``
    choose their own backends and raise ``ValueError`` when it is set (as the grouped FP8 ops do
    for ``Float8QuantConfig.default_backend``), so a shared config cannot silently ignore it.
    ``use_preshuffle=True`` accepts ``AITER`` (or ``None``) only: the preshuffled scales are
    AITER's layout, which hipBLASLt and FlyDSL always refuse.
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
    # Launch the FlyDSL MXFP4 dense GEMMs for running alongside a collective (an FSDP / ZeRO
    # all-gather, a gradient reduce-scatter) rather than for an idle GPU: the 256-wide N tile on
    # every shape, never the 192-wide one that fills the last dispatch round of an idle GPU.
    # Same bits either way; the other backends ignore it. The Flux P3 variant has no narrow N
    # tile; both options are ignored there.
    use_contention_aware_launch: bool = False
    default_backend: Optional[BackendType] = None

    def __fx_repr__(self) -> Tuple[str, dict]:
        return _quant_config_fx_repr(self)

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
        if self.use_preshuffle and self.default_backend in (BackendType.HIPBLASLT, BackendType.FLYDSL):
            raise ValueError(
                f"Float4QuantConfig default_backend={self.default_backend.name} cannot be combined with "
                "use_preshuffle=True: the preshuffled operands are in AITER's layout, which "
                "hipBLASLt and FlyDSL always refuse"
            )

        mx_support_scale_dtype = ScaleDtype.E8M0
        assert self.scale_dtype == mx_support_scale_dtype, (
            f"scale_dtype should be {mx_support_scale_dtype} when granularity is MX_BLOCKWISE"
        )

    def mxfp4_scaling(self) -> bool:
        return self.granularity == ScalingGranularity.MX_BLOCKWISE and self.scale_dtype == ScaleDtype.E8M0


# Float6QuantConfig.operand_layout values.
MXFP6_OPERAND_LAYOUTS = ("auto", "aiter", "tilescale")
# The backends ``gemm_fp6`` registers: ``Float6QuantConfig.default_backend`` is one of them (another backend would plan
# a layout and then always take the warned fallback).
MXFP6_DEFAULT_BACKENDS = (BackendType.FLYDSL, BackendType.AITER, BackendType.FLYDSL_HYBRID)
# Float6QuantConfig.fprop_weight_format values: the format of the weight in the forward GEMM. E2M3 (MXFP6, the default:
# the A6W6 forward) or E2M1_X2 (MXFP4: the A6W4 forward, an E2M3 activation by an E2M1 weight).
MXFP6_FPROP_WEIGHT_FORMATS = (Format.E2M3, Format.E2M1_X2)


def mxfp6_fprop_is_a6w4(config: "Float6QuantConfig") -> bool:
    """Whether ``config`` names the A6W4 forward (``fprop_weight_format=E2M1_X2``), after checking the fields that
    recipe constrains: ``ValueError`` naming the field for a combination Turbo has no kernel for. Called by
    ``Float6QuantConfig.__post_init__`` and again where a plan or an op is made (``mxfp6_linear_plan``,
    ``mxfp6_a6w4_plan``): a config is a plain dataclass, and a field set after its construction is refused where it is
    used. A function of the config's fields, so ``torch.compile`` traces it as it traces the plan.

    A6W4 needs an MXFP4 backward (``dgrad_format == wgrad_format == E2M1_X2``: the recipe's backward is MXFP4 on the same
    16-point Hadamard), the one operand layout its kernels write (``operand_layout="auto"``) and the FlyDSL kernels
    (``default_backend`` ``None`` or ``FLYDSL``). The default, ``E2M3``, constrains nothing."""
    weight_format = config.fprop_weight_format
    if weight_format not in MXFP6_FPROP_WEIGHT_FORMATS:
        raise ValueError(
            f"Float6QuantConfig fprop_weight_format must be E2M3 or E2M1_X2, got {weight_format}"
        )
    if weight_format == Format.E2M3:
        return False
    for name in ("dgrad_format", "wgrad_format"):
        if getattr(config, name) != Format.E2M1_X2:
            raise ValueError(
                f"Float6QuantConfig {name} must be E2M1_X2 for the A6W4 forward (fprop_weight_format=E2M1_X2), "
                f"whose backward is MXFP4, got {getattr(config, name)}"
            )
    if config.operand_layout != "auto":
        raise ValueError(
            "Float6QuantConfig operand_layout must be 'auto' for the A6W4 forward (fprop_weight_format=E2M1_X2): its "
            f"kernels read the one layout their packers write, got {config.operand_layout!r}"
        )
    if config.default_backend not in (None, BackendType.FLYDSL):
        raise ValueError(
            "Float6QuantConfig default_backend must be None or FLYDSL for the A6W4 forward "
            f"(fprop_weight_format=E2M1_X2): its GEMMs are FlyDSL kernels, got {config.default_backend!r}"
        )
    return True


@dataclass(unsafe_hash=True)  # hashable so it can be an opaque custom-op argument
class Float6QuantConfig(metaclass=_OpaqueMeta):
    """MXFP6 (OCP MX E2M3) quantization config.

    Narrower than :class:`Float4QuantConfig` on purpose: the 32-point Hadamard rotation is
    part of the A6W6 operand contract (both operands must carry it for it to cancel) and is
    always applied by the packer, scaling is per 1x32 block along the contraction axis with
    E8M0 scales, and the packed layout follows from the GEMM that reads it (``operand_layout``
    below). So there is no rotation, shuffle or stochastic-rounding switch to select between.

    ``dgrad_format`` / ``wgrad_format``: the precision of the two backward GEMMs, MXFP6 (``E2M3``, the default) or
    MXFP4 (``E2M1_X2``). An MXFP4 backward GEMM reads MXFP4 directions that the same dual packers write next to the
    MXFP6 forward ones (the 32-point Hadamard along its contraction axis, AITER's MXFP4 quantization) and runs A4W4;
    the forward stays MXFP6. A backward GEMM whose shape the FlyDSL MXFP4 GEMM tiles other than 256 x 256 raises
    ``ValueError`` in forward (the packers' MXFP4 operands use the 256 x 256 tilescale layout); it is never run in MXFP6
    instead, because that would change its precision: use ``E2M3`` for that backward GEMM, or a shape that tiles
    256 x 256. Only the FLYDSL MXFP4 GEMM reads those directions: with the MXFP4 GEMM backend set explicitly to another
    backend (e.g. ``PRIMUS_TURBO_GEMM_BACKEND=fp4:hipblaslt``), ``E2M1_X2`` raises.

    ``fprop_weight_format``: the format of the weight in the forward GEMM (``MXFP6_FPROP_WEIGHT_FORMATS``). ``E2M3``
    (the default) is the A6W6 forward. ``E2M1_X2`` is the A6W4 forward: an E2M3 activation (``format``) by an E2M1 weight,
    both rotated with the 16-point Hadamard along K (the rotation cancels in the product) and scaled per 1x32 block, and
    an MXFP4 backward on the same rotation. The Hadamard size is part of the recipe, not a field. A6W4 requires
    ``dgrad_format == wgrad_format == E2M1_X2``, ``operand_layout="auto"`` and ``default_backend`` ``None`` or
    ``FLYDSL``; any other combination raises ``ValueError`` naming the field, when the config is made and again when
    ``gemm_fp6`` plans it (there is no fallback to A6W6: it would change the numerics). ``gemm_fp6`` runs it on its own
    custom ops (``primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl``), for ``a [M, K]`` by a ``[N, K]`` weight
    (``trans_a=False``, ``trans_b=True``) in bf16 on gfx950 with N a multiple of 256, K of 1024 and any M. The default
    changes nothing: the A6W6 path, its ops, plans and dispatch report are the ones of a config without the field.
    ``mlp_fp6`` and ``mlp_proj_fp6`` run it too (their own ops: fc1's GEMM writing the activation's packs from its epilogue,
    and the out-projection as one GEMM over its whole input width); ``mxfp6_linear_plan`` has no A6W4 forward and raises
    naming the field, which the ops that run the recipe never reach (they plan with ``mxfp6_a6w4_plan``). The backward GEMMs of
    A6W4 are FlyDSL kernels, as its forward is: they pin FLYDSL, so the process-wide autotune does not apply to them and
    an explicit MXFP4 GEMM backend setting for another backend raises in the plan. ``fprop_weight_format`` is
    experimental: the A6W4 forward serves one training recipe so far (Flux, selected from Primus YAML), and the field
    and the ops behind it may change.

    ``operand_layout``: the byte layout the packers write for each MXFP6 GEMM, and so which kernels can read it
    (``MXFP6_OPERAND_LAYOUTS``). ``"aiter"``: AITER's A6W6 blob, read by every backend. ``"tilescale"``: the
    tilescale layout, read by the FLYDSL_HYBRID backend only; it raises where that backend is not the one the
    dispatcher resolves for the GEMM, or does not take the shape. ``"auto"`` (default): Turbo resolves the dispatcher's
    backend for each GEMM first (``resolve``: a pinned backend, autotune, ``default_backend``, the built-in default,
    the warned fallback) and plans the layout from it (``mxfp6_gemm_layout`` in ``gemm_fp6_impl``): tilescale where
    FLYDSL_HYBRID is the resolved backend and takes the shape, AITER's blob elsewhere, so by default (the native
    FLYDSL backend) AITER's, planned without resolving anything. The layout changes no bits: every kernel on either
    layout computes the same fp32 sums from the same codes and scales.

    ``default_backend`` (opt-in, ``None`` keeps the built-in default, the native FLYDSL backend): the backend
    ``gemm_fp6`` tries first for every GEMM it runs, forward and backward, as ``Float8QuantConfig.default_backend``
    does; ``BackendType.FLYDSL_HYBRID`` opts into the hybrid kernels (and, through the layout plan, the tilescale
    layout). It is the soft way to choose a backend: a default, not a pin. A backend set with ``set_gemm_backend()`` /
    ``PRIMUS_TURBO_GEMM_BACKEND`` or chosen by auto-tune still takes precedence, and a shape the backend cannot run
    falls back to another one through the dispatcher (a warning, a FALLBACK row in ``dispatch_report()``, an error
    under ``PRIMUS_TURBO_STRICT_DISPATCH=1``), where a pin raises. FLYDSL_HYBRID is raced in an autotune only where the
    MXFP6 setting names it (a pin, this field, or ``fp6:autotune``): ``PRIMUS_TURBO_AUTO_TUNE=1`` alone tunes the native
    FLYDSL kernel.
    """

    format: Format = Format.E2M3
    granularity: ScalingGranularity = ScalingGranularity.MX_BLOCKWISE
    strategy: ScalingStrategy = ScalingStrategy.DYNAMIC
    scale_dtype: ScaleDtype = ScaleDtype.E8M0
    block_size: int = MXFP6_BLOCK_SIZE
    dgrad_format: Format = Format.E2M3
    wgrad_format: Format = Format.E2M3
    operand_layout: str = "auto"
    default_backend: Optional[BackendType] = None
    fprop_weight_format: Format = Format.E2M3

    def __fx_repr__(self) -> Tuple[str, dict]:
        return _quant_config_fx_repr(self)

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
        if self.operand_layout not in MXFP6_OPERAND_LAYOUTS:
            raise ValueError(
                f"Float6QuantConfig operand_layout must be one of {MXFP6_OPERAND_LAYOUTS}, got {self.operand_layout!r}"
            )
        if self.default_backend is not None and not isinstance(self.default_backend, BackendType):
            raise ValueError(f"default_backend must be a BackendType or None, got {self.default_backend!r}")
        if self.default_backend is not None and self.default_backend not in MXFP6_DEFAULT_BACKENDS:
            raise ValueError(
                f"Float6QuantConfig default_backend must be None or one of "
                f"{[b.name for b in MXFP6_DEFAULT_BACKENDS]}, got {self.default_backend!r}"
            )
        mxfp6_fprop_is_a6w4(self)

    def mxfp6_scaling(self) -> bool:
        return self.granularity == ScalingGranularity.MX_BLOCKWISE and self.scale_dtype == ScaleDtype.E8M0


# The MXFP4 backward recipes (``mxfp4_backward_recipe``): which backward operands are rotated, and with what.
#   "h32_all": the four backward operands (g row, w col for dgrad; g col, x col for wgrad) on the 32-point Hadamard,
#              1x32 blocks, E8M0, round to nearest (``Float6QuantConfig`` with the A6W6 forward).
#   "h16_all": the same four operands on the 16-point Hadamard (the A6W4 forward of ``Float6QuantConfig``, and
#              ``Float8QuantConfig`` TENSORWISE).
#   "fp4_gemm": ``gemm_fp4``'s own recipe (Hadamard on the wgrad operands only, 2D weight blocks), the one
#               ``Float8QuantConfig`` MX_BLOCKWISE runs in ``gemm_fp8``.
MXFP4_BACKWARD_RECIPES = ("h32_all", "h16_all", "fp4_gemm")


def mxfp4_backward_recipe(config) -> Optional[str]:
    """The MXFP4 backward recipe a ``Float6QuantConfig`` or ``Float8QuantConfig`` runs (``MXFP4_BACKWARD_RECIPES``), or
    ``None`` when its backward is not MXFP4 (no ``dgrad_format`` / ``wgrad_format`` is ``E2M1_X2``).

    The recipe follows the forward recipe and is never a config field: the forward's packer writes the backward's column
    packs, so the two cannot be chosen apart. ``ValueError`` naming the field for a combination Turbo has no kernel for:
    ``Float8QuantConfig`` with an MXFP4 backward needs MX_BLOCKWISE granularity (``"fp4_gemm"``, not ``HYBRID``) or
    TENSORWISE granularity (``"h16_all"``) with ``E4M3``, FP32 scales, ``DYNAMIC`` or ``DELAYED`` and a ``fp4_backward``
    of ``None`` or ``Float4QuantConfig()`` (that recipe has no knobs; a ``default_backend`` of FlyDSL, which it runs
    anyway, is allowed where ``Float4QuantConfig`` has that field). Called by
    ``Float8QuantConfig.__post_init__`` and again where an op is made (a field set after construction is refused where it
    is used)."""
    if isinstance(config, Float6QuantConfig):
        if Format.E2M1_X2 not in (config.dgrad_format, config.wgrad_format):
            return None
        return "h16_all" if mxfp6_fprop_is_a6w4(config) else "h32_all"
    if not isinstance(config, Float8QuantConfig):
        raise TypeError(
            f"mxfp4_backward_recipe takes a Float6QuantConfig or Float8QuantConfig, got {config!r}"
        )
    if not config.mxfp4_backward():
        return None
    if config.granularity == ScalingGranularity.MX_BLOCKWISE:
        if config.format == Format.HYBRID:
            raise ValueError(
                "an E2M1_X2 dgrad_format / wgrad_format cannot be combined with format=HYBRID: the "
                "backward is MXFP4, so HYBRID's E5M2 gradients would be ignored. Use E4M3 or E5M2."
            )
        return "fp4_gemm"
    if config.granularity != ScalingGranularity.TENSORWISE:
        raise ValueError(
            "an E2M1_X2 dgrad_format / wgrad_format takes its MXFP4 recipe from the forward "
            "granularity, and only MX_BLOCKWISE (gemm_fp4's recipe) and TENSORWISE have one for now, got "
            f"{config.granularity!r}"
        )
    if config.format != Format.E4M3:
        raise ValueError(
            "Float8QuantConfig format must be E4M3 with an E2M1_X2 dgrad_format / wgrad_format (TENSORWISE), "
            f"got {config.format!r}"
        )
    if config.scale_dtype != ScaleDtype.FP32:
        raise ValueError(
            "Float8QuantConfig scale_dtype must be FP32 with an E2M1_X2 dgrad_format / wgrad_format (TENSORWISE), "
            f"got {config.scale_dtype!r}"
        )
    if config.strategy not in (ScalingStrategy.DYNAMIC, ScalingStrategy.DELAYED):
        raise ValueError(
            f"Float8QuantConfig strategy must be DYNAMIC or DELAYED with an E2M1_X2 backward, got {config.strategy!r}"
        )
    if config.fp4_backward is not None and not _is_default_fp4_backward(config.fp4_backward):
        raise ValueError(
            "Float8QuantConfig fp4_backward must be None or Float4QuantConfig() with granularity TENSORWISE: its "
            "MXFP4 backward (all four operands on the 16-point Hadamard, round to nearest) has no knobs, "
            f"got {config.fp4_backward!r}"
        )
    return "h16_all"


def _is_default_fp4_backward(fp4: "Float4QuantConfig") -> bool:
    """``fp4`` is ``Float4QuantConfig()``, except that a ``default_backend`` of ``None`` or ``BackendType.FLYDSL`` is
    allowed: the backward GEMMs of the "h16_all" recipe are FlyDSL kernels, so naming FlyDSL asks for what it already runs."""
    default = Float4QuantConfig()
    for f in dataclass_fields(fp4):
        if f.name == "default_backend":
            if getattr(fp4, f.name) not in (None, BackendType.FLYDSL):
                return False
        elif getattr(fp4, f.name) != getattr(default, f.name, None):
            return False
    return True


# Lets a config travel through a torch.library custom op as a single argument rather
# than being flattened into scalars. A "value" type is specialized into the compiled
# graph and guarded on equality, which is what a static recipe wants. Note the schema
# admits these only as required parameters: neither a default nor an Optional of an
# opaque type is inferrable.
for _opaque_cls in (Float8QuantConfig, Float4QuantConfig, Float6QuantConfig, ScalingRecipe):
    register_opaque_type(_opaque_cls, typ="value")
