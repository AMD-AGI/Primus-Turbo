###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dispatch of the grouped GEMM: ``api.py`` has the entries the front ends call, the bf16 / fp16 ones with
their dispatchers, ``_fp8.py`` the FP8 and MXFP8 ones and their dispatchers, ``_cells.py`` what they share of the
Cells, ``_shared.py`` the base of the dispatchers, the pins and the library defaults, and ``policies/<arch>.py`` the
defaults of each architecture, as data."""
