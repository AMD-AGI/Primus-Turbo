###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import functools
from typing import Optional, Tuple

import torch


@functools.lru_cache
def _get_device_compute_capability(device: torch.device) -> Tuple[int, int]:
    props = torch.cuda.get_device_properties(device)
    return (props.major, props.minor)


@functools.lru_cache(maxsize=1)
def _uniform_compute_capability() -> Optional[Tuple[int, int]]:
    """The compute capability all visible GPUs share, or None (no GPU, or GPUs of several archs)."""
    caps = {_get_device_compute_capability(i) for i in range(torch.cuda.device_count())}
    return caps.pop() if len(caps) == 1 else None


def get_device_compute_capability() -> Tuple[int, int]:
    """CUDA compute capability of current GPU"""
    # called several times per op: without asking for the current device when every GPU has the same arch; traced
    # code keeps the current-device query (Dynamo cannot trace torch.cuda.device_count)
    if not torch.compiler.is_compiling():
        uniform = _uniform_compute_capability()
        if uniform is not None:
            return uniform
    return _get_device_compute_capability(torch.cuda.current_device())


def is_gfx950() -> bool:
    return get_device_compute_capability() == (9, 5)


def is_gfx950_device(device: torch.device) -> bool:
    """``is_gfx950`` for the device an operand lives on rather than the current device; False, not an error, for a
    device that is not a GPU (a ``can_handle`` asks it about any operand)."""
    device = torch.device(device)
    return device.type == "cuda" and _get_device_compute_capability(device) == (9, 5)


def is_gfx942() -> bool:
    return get_device_compute_capability() == (9, 4)


def is_gfx1250() -> bool:
    return get_device_compute_capability() == (12, 5)


@functools.lru_cache
def get_num_cus() -> int:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())

    return props.multi_processor_count


@functools.lru_cache
def build_ck() -> bool:
    """Whether the CK GEMM backend was compiled into this build."""
    try:
        from primus_turbo._build_info import BUILD_CK_BACKEND

        return BUILD_CK_BACKEND
    except ImportError:
        return False
