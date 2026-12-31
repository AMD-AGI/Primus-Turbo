###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The contract of flex attention: what a flex attention Kernel Cell implements, and how it is judged.

``flex_attention``    dense calls, bf16 / fp16, a mask and a score mod from a fixed menu

A call is a mask context, a forward and the backward that reads what it wrote, so a Cell has three entries, ``prepare``,
``forward`` and ``backward``, named in ``ENTRIES``, and is judged on them together. Variable-length calls (``cu_seqlens``)
are not in this contract. A contract holds no kernel algorithm and does not decide which Cell runs; the rules for
changing one are in ``primus_turbo/kernels/README.md``.
"""
