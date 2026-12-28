###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The contracts of the grouped GEMM as the dispatch reads them: the request metadata of a call and its words in the
harnesses' vocabulary, one module per signature family (``_grouped.py``: bf16 / fp16; ``_fp8.py``: FP8 per tensor, per
row and MXFP8). They import nothing of the dispatch (``python -m primus_turbo.kernels check``)."""
