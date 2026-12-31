###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The flex attention operator. Only its contract is here so far (``contracts/``): what a flex attention Kernel Cell
implements and how it is judged. No dispatch chooses a flex attention Cell yet; the front ends call their own kernels."""
