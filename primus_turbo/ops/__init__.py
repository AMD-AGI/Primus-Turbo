###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Operator harnesses for Kernel Cells: one module per operator, ``primus_turbo/ops/<operator>.py``.

A harness defines what every Cell of an operator has in common: the shape fields, the operand
layouts, the precisions with their tolerances, the reference, and the timing protocol. A Cell's
tests and benchmark call it, so that Cells of one operator are judged the same way and their
numbers can be compared. See ``primus_turbo/ops/README.md``.

Importing this package or a harness imports no framework and touches no GPU; the functions do,
when called. It is unrelated to ``primus_turbo.pytorch.ops``, the public PyTorch operators.
"""
