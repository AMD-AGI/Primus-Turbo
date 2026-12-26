###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The vocabulary of the low-precision operators, shared by the kernels and the front end: the FP8 / FP4 dtypes of
the device, the formats, scaling granularities and scale types, the block sizes, and the recipe of a quantized
operand. Which of them a training step uses is a config of the front end (``pytorch/core/low_precision.py``)."""

from enum import Enum, auto
from typing import NamedTuple, Tuple

import torch
from torch._library.opaque_object import register_opaque_type

from primus_turbo.common.device import get_device_compute_capability

try:
    # torch >= 2.11 requires an opaque type to carry this metaclass; older torch has
    # neither the module nor the requirement, where `type` changes nothing.
    from torch._opaque_base import OpaqueBaseMeta
except ImportError:  # pragma: no cover - depends on the installed torch
    OpaqueBaseMeta = type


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
    # DELAYED_SCALING = auto() # TODO: undetermined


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


class ScalingRecipe(_ScalingRecipeFields, metaclass=OpaqueBaseMeta):
    """See :class:`_ScalingRecipeFields` for the fields.

    Split so the metaclass can be attached: ``class X(NamedTuple, metaclass=...)``
    is a metaclass conflict at class creation.
    """

    def __fx_repr__(self) -> Tuple[str, dict]:
        return quant_config_fx_repr(self)


def quant_config_fx_repr(config) -> Tuple[str, dict]:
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


# Lets a recipe travel through a torch.library custom op as a single argument. A "value" type is specialized into
# the compiled graph and guarded on equality.
register_opaque_type(ScalingRecipe, typ="value")
