###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional

import torch

__all__ = ["device_arch", "is_gfx950", "is_gfx1250"]


def device_arch() -> Optional[str]:
    """The current device's architecture ("gfx1250", "gfx950", ...), None without a GPU."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]


def is_gfx950() -> bool:
    return device_arch() == "gfx950"


def is_gfx1250() -> bool:
    return device_arch() == "gfx1250"
