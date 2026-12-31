###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)``: the entries of this Cell, for ``zero_symbol`` of ``c_api.cu`` (``const void
*zero_symbol(const char *name)``, the address of the library's C function of that name). The first bind makes the
library the one of the Cell's host code (``runtime.install``); entry ``context`` is ``entry.context``, entry
``run`` is ``entry.run`` (see ``src/entry.py`` for what they take)."""

from . import entry
from . import zero_runtime as runtime
from .zero_native import Native

ENTRIES = {"context": entry.context, "run": entry.run}


def bind(function, name):
    if name not in ENTRIES:
        raise ValueError(f"{entry.KERNEL} has the entries {sorted(ENTRIES)}, not {name!r}")
    if not runtime.available():
        runtime.install(Native(function))
    return ENTRIES[name]
