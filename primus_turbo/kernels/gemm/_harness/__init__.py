###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The harnesses of the dense GEMM: what every GEMM Kernel Cell of one signature has in common.

One module per signature: ``gemm`` (bf16, fp16, fp32 operands), ``gemm_fp8_tensorwise``,
``gemm_fp8_rowwise``, ``gemm_fp8_blockwise`` and ``gemm_mxfp8``. Each imports the words of its contract from
``kernels/gemm/contracts/<name>.py``: the shape fields (``FIELDS``), the arguments of an entry (``OPERANDS``), the
operand layouts (``LAYOUTS``), the precisions (``PRECISIONS``) and the forms of a call (``TAKES``). It defines the
bounds of an output (``TOLERANCE``), the shapes that every Cell's evidence includes (``REQUIRED``,
``REQUIRED_FORMS``), the reference, the verdict (``check``) and the timing protocol (``PROTOCOL``, ``bench``). Its docstring is the contract. A Cell's tests and benchmark call it, so that Cells are judged the same way
and their times can be compared. What they share is in ``_dense.py`` and ``_fp8.py``.

A harness is given a Cell's entry as a callable; a native Cell binds its C functions to that entry itself, in its
``src/bind.py``. A harness may read any Cell's manifest and ask whether it takes a call (``kernels.accepts``), but it
depends on no particular Cell, holds no kernel algorithm, does not decide which Cell runs, and nothing outside the
tests, the benchmarks and the Cell tools uses it. Importing one imports no framework and touches no GPU. The rules for changing one are in
``primus_turbo/kernels/README.md``. This is internal; to call a GEMM, use ``primus_turbo.pytorch.ops``.
"""
