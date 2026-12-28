###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Questions about the GPU and the build, under their public path."""

from primus_turbo.common.device import (
    build_ck,
    get_device_compute_capability,
    get_num_cus,
    is_gfx942,
    is_gfx950,
    is_gfx950_device,
    is_gfx1250,
)

__all__ = [
    "build_ck",
    "get_device_compute_capability",
    "get_num_cus",
    "is_gfx942",
    "is_gfx950",
    "is_gfx950_device",
    "is_gfx1250",
]
