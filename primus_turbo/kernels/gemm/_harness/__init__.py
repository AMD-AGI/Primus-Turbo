###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The harnesses of the dense GEMM: what every GEMM Kernel Cell of one signature has in common.

One module per signature: ``gemm`` (operands and output in one precision), ``gemm_fp8_tensorwise``,
``gemm_fp8_rowwise``, ``gemm_fp8_blockwise``, ``gemm_mxfp8`` and ``gemm_mxfp8_blocked``. Each defines the shape fields (``FIELDS``), the operand
layouts (``LAYOUTS``), the precisions with their bounds (``PRECISIONS``, ``TOLERANCE``), the
reference, the verdict (``check``), the timing protocol (``PROTOCOL``, ``bench``) and the C signature
of a native entry (``NATIVE_SIGNATURE``, ``bind_native``). Its docstring is the contract. A Cell's
tests and benchmark call it, so that Cells are judged the same way and their times can be compared.

A harness is given a Cell's entry as a callable. It may read any Cell's manifest and ask its ``supports``
through ``primus_turbo.kernels``, but it depends on no particular Cell, holds no kernel algorithm, and
does not decide which Cell runs. Importing one imports no framework and touches no GPU. The rules for changing one are in
``primus_turbo/kernels/README.md``. This is internal; to call a GEMM, use ``primus_turbo.pytorch.ops``.
"""
