###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* collective layer: a group's workspace and SDMA pusher (shared with the collective GEMMs)
and the standalone collectives (all-gather, reduce-scatter, all-reduce, all-to-all; gfx1250)."""

from .collectives import *
from .collectives import __all__ as _collectives_all
from .pusher import ZeroPusher, default_num_queues, get_zero_pusher
from .workspace import ZeroWorkspace, get_zero_workspace

__all__ = [
    *_collectives_all,
    "ZeroPusher",
    "ZeroWorkspace",
    "default_num_queues",
    "get_zero_pusher",
    "get_zero_workspace",
]
