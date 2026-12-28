###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The contracts of the dense GEMM as the dispatch reads a call, one module per signature family: ``_dense`` (bf16,
fp16, fp32 operands) and ``_fp8`` (FP8 and MXFP8 operands with their scales). Each works out the request metadata of a
call (``primus_turbo.kernels._request``) and the words of a call in its harness's terms from that metadata alone. The
vocabulary (layouts, precisions, forms) is still the harnesses' (``kernels/gemm/_harness``)."""
