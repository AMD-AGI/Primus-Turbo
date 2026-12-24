###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The harnesses of the grouped GEMM: what every grouped GEMM Kernel Cell of one signature has in common.

Two families of calls, which never share a signature: *grouped-M* (forward and dgrad), where every
expert multiplies its own rows by its own weight, and *variable-K* (wgrad), where every expert contracts
over its own rows into its own output. One module per signature:

``grouped_gemm``                    grouped-M, bf16 / fp16, NT and NN
``grouped_gemm_variable_k``         variable-K, bf16 / fp16, TN
``grouped_gemm_mxfp8``              grouped-M, MXFP8 with plain operands and scales, NT
``grouped_gemm_mxfp8_variable_k``   variable-K, MXFP8 with plain operands and scales, NT

Operands stored in another physical layout (the 16x16 blocks and packed scales of gfx1250) are another
contract, hence a module of their own beside these. ``_groups.py`` holds what the modules share: how rows
are split into groups, the guarded output, the verdict and the timing. Each module's docstring is the
contract. A harness holds no kernel algorithm and does not decide which Cell runs; the rules for
changing one are in ``primus_turbo/kernels/README.md``.
"""
