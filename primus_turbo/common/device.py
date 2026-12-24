###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which GPU a process runs on, by the gfx ID that the directories of Kernel Cells use, and what this
installation was built with. Importing this imports no framework; the questions about a device import
torch when they are asked."""

import functools
from typing import Optional, Tuple

# CUDA-style compute capability that ROCm's PyTorch reports for each architecture.
_ARCH_OF_CAPABILITY = {(9, 4): "gfx942", (9, 5): "gfx950", (12, 5): "gfx1250"}


def normalize_arch(name: Optional[str]) -> str:
    """``"gfx1250:sramecc+:xnack-"`` -> ``"gfx1250"``; ``None`` or empty -> ``""``."""
    return str(name or "").split(":", 1)[0].strip().lower()


def device_arch(device=None) -> str:
    """Architecture of a torch device (default: the current one), ``""`` without a ROCm device.

    Read from the device's ``gcnArchName``; a PyTorch build that does not report it is
    identified by its compute capability instead. Imports torch and initializes its device runtime.
    """
    try:
        import torch

        props = torch.cuda.get_device_properties(torch.cuda.current_device() if device is None else device)
    except Exception:
        return ""
    arch = normalize_arch(getattr(props, "gcnArchName", ""))
    if arch:
        return arch
    return _ARCH_OF_CAPABILITY.get((getattr(props, "major", None), getattr(props, "minor", None)), "")


@functools.lru_cache(maxsize=None)
def arch_of(device_index: int) -> str:
    """:func:`device_arch` of a GPU by its index, asked once: for a dispatch, which asks at every call."""
    return device_arch(device_index)


@functools.lru_cache(maxsize=None)
def _compute_capability(device) -> Tuple[int, int]:
    import torch

    props = torch.cuda.get_device_properties(device)
    return (props.major, props.minor)


def get_device_compute_capability() -> Tuple[int, int]:
    """CUDA compute capability of current GPU"""
    import torch

    return _compute_capability(torch.cuda.current_device())


def is_gfx942() -> bool:
    return get_device_compute_capability() == (9, 4)


def is_gfx950() -> bool:
    return get_device_compute_capability() == (9, 5)


def is_gfx950_device(device) -> bool:
    """``is_gfx950`` for the device an operand lives on rather than the current device; False, not an error, for a
    device that is not a GPU (a ``can_handle`` asks it about any operand)."""
    import torch

    device = torch.device(device)
    return device.type == "cuda" and _compute_capability(device) == (9, 5)


def is_gfx1250() -> bool:
    return get_device_compute_capability() == (12, 5)


@functools.lru_cache(maxsize=None)
def get_num_cus() -> int:
    import torch

    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


@functools.lru_cache(maxsize=None)
def build_ck() -> bool:
    """Whether the CK GEMM backend was compiled into this build."""
    try:
        from primus_turbo._build_info import BUILD_CK_BACKEND

        return BUILD_CK_BACKEND
    except ImportError:
        return False
