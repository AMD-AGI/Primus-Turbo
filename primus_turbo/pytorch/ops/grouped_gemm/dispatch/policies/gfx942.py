###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The defaults of the grouped GEMM on gfx942: no default backend of its own (the library's, CK where it is built),
and the Cells of the libraries."""

from primus_turbo.pytorch.ops.grouped_gemm.dispatch.policies import Defaults, library_cells

DEFAULTS = Defaults(cells=library_cells(ck=True))
