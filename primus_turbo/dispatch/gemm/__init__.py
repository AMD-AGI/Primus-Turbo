###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dispatch of the dense GEMM: ``api.py`` has the entries the front ends call, one module per signature family
(``_bf16.py``, ``_fp8.py``, ``_fp4.py``, ``_fp6.py``) its dispatcher, ``_cells.py`` what the families share of the
Cells, and ``policies/<arch>.py`` the defaults of each architecture, as data."""
