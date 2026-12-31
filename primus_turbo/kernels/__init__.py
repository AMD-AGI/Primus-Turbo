###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells: independent kernels at ``primus_turbo/kernels/<operator>/<arch>/<cell>/``.

Importing this package imports no Cell, no kernel backend and no torch: it only offers the
metadata functions below, which read ``manifest.yaml`` files. No public operator dispatches
through it yet. The contract is in ``primus_turbo/kernels/README.md``;
``python -m primus_turbo.kernels check`` verifies it.
"""

from ._cell import Cell, CellError, by_id, check, discover, load, validate

__all__ = ["Cell", "CellError", "by_id", "check", "discover", "load", "validate"]
