###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The harnesses of the grouped GEMM: what every grouped GEMM Kernel Cell of one signature has in common.

Two families of calls, which never share a signature: *grouped-M* (forward and dgrad), where every
expert multiplies its own rows by its own weight, and *variable-K* (wgrad), where every expert contracts
over its own rows into its own output. One module per signature:

``grouped_gemm``                              grouped-M, bf16 / fp16, NT and NN
``grouped_gemm_variable_k``                   variable-K, bf16 / fp16, TN
``grouped_gemm_fp8_tensorwise``               grouped-M, FP8 scaled per tensor, NT and NN
``grouped_gemm_fp8_tensorwise_variable_k``    variable-K, FP8 scaled per tensor, TN
``grouped_gemm_fp8_rowwise``                  grouped-M, FP8 scaled per row, NT and NN
``grouped_gemm_fp8_rowwise_variable_k``       variable-K, FP8 scaled per row, TN
``grouped_gemm_mxfp8``                        grouped-M, MXFP8, NT
``grouped_gemm_mxfp8_variable_k``             variable-K, MXFP8, NT

The FP8 harnesses are split by the granularity of the scales, as those of the dense GEMM are. Each imports the words of
its contract (``FIELDS``, ``OPERANDS``, ``LAYOUTS``, ``PRECISIONS``, ``TAKES``) from
``kernels/grouped_gemm/contracts/<name>.py``. How the MXFP8 operands
are stored is a form of the call (``operand_format``), not another signature. ``_groups.py`` holds what the modules
share: how rows are split into groups, the guarded output, the verdict and the timing; ``_fp8.py`` what the FP8
ones scaled per tensor or per row share. Each module's docstring is the contract. A harness holds no kernel algorithm and does not decide which Cell runs; the rules for
changing one are in ``primus_turbo/kernels/README.md``.
"""
