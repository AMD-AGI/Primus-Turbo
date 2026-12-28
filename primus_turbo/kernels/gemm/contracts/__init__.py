###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The contracts of the dense GEMM as the dispatch reads a call. The words of each contract are a module of literals
named after it (``gemm``, ``gemm_fp8_tensorwise``, ``gemm_fp8_rowwise``, ``gemm_fp8_blockwise``, ``gemm_mxfp8``): its
shape fields, operands, layouts, precisions and forms. The code that reads a call in them is one module per signature
family: ``_dense`` (bf16, fp16, fp32 operands) and ``_fp8`` (FP8 and MXFP8 operands with their scales). Each works out
the request metadata of a call (``primus_turbo.kernels._request``) and the words of a call from that metadata
alone."""
