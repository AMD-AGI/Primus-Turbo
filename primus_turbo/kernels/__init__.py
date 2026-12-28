###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells: independent kernels at ``primus_turbo/kernels/<operator>/<arch>/<cell>/``.

Importing this package imports no Cell, no kernel backend and no torch. It offers the metadata
functions below, which read ``manifest.yaml`` files, ``build``, which compiles a Cell's native code
(the package build and ``python -m primus_turbo.kernels build`` call it), and ``entry``, which returns a
Cell's entry as a callable. The contract is in ``primus_turbo/kernels/README.md``;
``python -m primus_turbo.kernels check`` verifies it.
"""

from ._build import BuildError, accepts, available, build, entry, missing, request, supports
from ._cell import Cell, CellError, by_id, check, discover, load, validate

__all__ = [
    "BuildError",
    "Cell",
    "CellError",
    "accepts",
    "available",
    "build",
    "by_id",
    "check",
    "discover",
    "entry",
    "load",
    "request",
    "validate",
    "missing",
]
