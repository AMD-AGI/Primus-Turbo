###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The contracts of dense softmax attention: what an attention Kernel Cell of one signature implements, and how it is
judged.

A call is a forward and the backward that reads what that forward saved, so a Cell has two entries, ``fwd`` and ``bwd``,
named in ``ENTRIES``, and is judged on the pair: the harness runs the Cell's own ``fwd``, hands its ``out`` and ``lse``
to the Cell's own ``bwd`` and compares ``out`` and the gradients with a reference. What ``lse`` holds is the Cell's.
One module per contract:

``attention``        bf16 / fp16 operands, stored bshd, sbhd or bhsd
``attention_fp8``    FP8 operands with one scale per block of 64 rows, stored bshd

``_attention.py`` holds what they share: the operands in a storage order, the mask, the reference, the verdict and the
timing. A contract holds no kernel algorithm and does not decide which Cell runs; the rules for changing one are in
``primus_turbo/kernels/README.md``.
"""
