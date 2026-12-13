###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What every Zero module shares on the Python side: the extension, symmetric memory over HIP IPC,
the HIP runtime calls, the environment variables and the device architecture."""

from . import envs
from .device import device_arch, is_gfx950, is_gfx1250
from .extension import arch, available, max_copy_bytes, module, require
from .hip import get_hip_runtime_lib
from .symm_mem import SymmetricMemory

__all__ = [
    "SymmetricMemory",
    "arch",
    "available",
    "device_arch",
    "envs",
    "get_hip_runtime_lib",
    "is_gfx950",
    "is_gfx1250",
    "max_copy_bytes",
    "module",
    "require",
]
