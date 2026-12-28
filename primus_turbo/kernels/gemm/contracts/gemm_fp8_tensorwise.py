###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The words of the contract ``gemm_fp8_tensorwise`` of the dense GEMM, which the field ``harness`` of a Cell's
manifest names: the shape fields, the operands of an entry in order, the layouts, the precisions and the forms of a
call, the default of each first. Literals only: ``python -m primus_turbo.kernels check`` reads them without
importing this module and holds the manifests and the entries of the Cells to them, and the dispatch reads them to
word a call. What each word means, and how bench checks and times a Cell, is said in
``_harness/gemm_fp8_tensorwise.py``, which imports them.
"""

FIELDS = ("m", "n", "k")
OPERANDS = ("a", "a_scale_inv", "b", "b_scale_inv", "out")
# The shapes of a and b for an [m, n] output.
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("n", "k")},  # out = a @ b.T, the forward of a linear layer
    "NN": {"a": ("m", "k"), "b": ("k", "n")},  # out = a @ b
    "TN": {"a": ("k", "m"), "b": ("k", "n")},  # out = a.T @ b
    "TT": {"a": ("k", "m"), "b": ("n", "k")},  # out = a.T @ b.T
}
PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
TAKES = {
    "write": ("overwrite", "add"),
    "out": ("bf16", "fp16", "fp32"),
}
