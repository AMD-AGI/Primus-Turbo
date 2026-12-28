###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The architecture of the current GPU, for the helpers of this component that ask for it."""

import functools

import torch


@functools.lru_cache(maxsize=None)
def _capability(device: int):
    return tuple(torch.cuda.get_device_capability(device))


def is_gfx950() -> bool:
    return _capability(torch.cuda.current_device()) == (9, 5)
