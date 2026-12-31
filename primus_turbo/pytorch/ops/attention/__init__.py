###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The attention operator. Only its contracts are here so far (``contracts/``): what an attention Kernel Cell
implements and how it is judged. No dispatch chooses an attention Cell yet; the front ends call their own kernels."""
