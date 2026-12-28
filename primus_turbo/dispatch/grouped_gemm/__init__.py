###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dispatch of the grouped GEMM: ``api.py`` has the bf16 / fp16 entries the front ends call and their
dispatchers, ``_fp8.py`` the FP8 and MXFP8 ones, ``_cells.py`` what they share of the Cells, and
``policies/<arch>.py`` the defaults of each architecture, as data."""
