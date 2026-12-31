###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The contracts of the dense GEMM: what a Kernel Cell of one signature implements, and how it is judged.

One module per contract: ``gemm`` (bf16, fp16, fp32 operands), ``gemm_fp8_tensorwise``, ``gemm_fp8_rowwise``,
``gemm_fp8_blockwise`` and ``gemm_mxfp8``; the field ``harness`` of a Cell's manifest names one. Its docstring says what
a call means and what the entry of a Cell is. Its words are literals: the shape fields (``FIELDS``), the arguments of an
entry (``OPERANDS``), the operand layouts (``LAYOUTS``), the precisions (``PRECISIONS``) and the forms of a call
(``TAKES``). ``python -m primus_turbo.kernels check`` holds the manifests and the entries of the Cells to them, and the
dispatch (``_bf16.py``, ``_fp8.py``) words a call in them. The rest is the harness that judges a Cell: the bounds of an
output (``TOLERANCE``), the shapes that every Cell's evidence includes (``REQUIRED``, ``REQUIRED_FORMS``), the
reference, the verdict (``check``) and the timing protocol (``PROTOCOL``, ``bench``). A Cell's tests and benchmark call
it, so that Cells are judged the same way and their times can be compared. What the modules share is in ``_dense.py``
and ``_quantized.py``.

A harness is given a Cell's entry as a callable; a native Cell binds its C functions to that entry itself, in its
``src/bind.py``. A contract may read any Cell's manifest and ask whether it takes a call (``kernels.accepts``), but it
depends on no particular Cell, holds no kernel algorithm and does not decide which Cell runs: it imports the modules
beside it, components and what ``primus_turbo.kernels`` offers, nothing of the dispatch or of the operators beside it
(``python -m primus_turbo.kernels check`` refuses it). Its own code imports no framework when it is imported and
touches no GPU; it is a module of ``primus_turbo.pytorch``, which is imported before it. The rules for changing one are
in ``primus_turbo/kernels/README.md``. This is internal; to call a GEMM, use ``primus_turbo.pytorch.ops``.
"""
