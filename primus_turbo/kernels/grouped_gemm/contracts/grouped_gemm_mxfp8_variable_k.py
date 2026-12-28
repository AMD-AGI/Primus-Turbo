###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The words of the contract ``grouped_gemm_mxfp8_variable_k`` of the grouped GEMM, which the field ``harness`` of a
Cell's manifest names: the shape fields, the operands of an entry in order, the layouts, the precisions and the
forms of a call, the default of each first. Literals only: ``python -m primus_turbo.kernels check`` reads them
without importing this module and holds the manifests and the entries of the Cells to them, and the dispatch reads
them to word a call. What each word means, and how bench checks and times a Cell, is said in
``_harness/grouped_gemm_mxfp8_variable_k.py``, which imports them.
"""

FIELDS = ("g", "m", "n", "k")  # groups, rows and columns of one group's out, columns of a and b
OPERANDS = ("a", "a_scale", "b", "b_scale", "group_offs", "out")
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},
}
PRECISIONS = ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp8_e5m2xe4m3", "mxfp8_e4m3xe5m2")
TAKES = {
    "operand_format": ("row_major", "block16"),
    "write": ("overwrite", "add"),
    "out": ("bf16", "fp16", "fp32"),
}
