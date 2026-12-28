###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The words of the contract ``grouped_gemm`` of the grouped GEMM, which the field ``harness`` of a Cell's manifest
names: the shape fields, the operands of an entry in order, the layouts, the precisions and the forms of a call, the
default of each first. Literals only: ``python -m primus_turbo.kernels check`` reads them without importing this
module and holds the manifests and the entries of the Cells to them, and the dispatch reads them to word a call.
What each word means, and how bench checks and times a Cell, is said in ``_harness/grouped_gemm.py``, which imports
them.
"""

FIELDS = ("g", "m", "n", "k")  # groups, rows of all groups together, columns of out, contraction
OPERANDS = ("a", "b", "group_offs", "out")
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("g", "n", "k")},  # the forward
    "NN": {"a": ("m", "k"), "b": ("g", "k", "n")},  # the gradient of a
}
PRECISIONS = ("bf16", "fp16")
TAKES = {
    "cap_cu": (False, True),
}
