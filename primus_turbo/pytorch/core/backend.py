###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The backend settings and the report of what ran, under their public path."""

from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.pytorch.core.dispatch._select import (
    DispatchSource,
    dispatch_report,
    dump_dispatch_report,
    reset_dispatch_report,
)

__all__ = [
    "BackendChoice",
    "BackendType",
    "DispatchSource",
    "GlobalBackendManager",
    "PrecisionType",
    "dispatch_report",
    "dump_dispatch_report",
    "reset_dispatch_report",
]
