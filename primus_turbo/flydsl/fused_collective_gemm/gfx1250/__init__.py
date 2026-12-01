###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused collective + GEMM kernels for gfx1250 (MI455X): tensor-parallel all-gather + GEMM and
GEMM + reduce-scatter, with the collective on the copy engines (SDMA) or on compute units.
"""
