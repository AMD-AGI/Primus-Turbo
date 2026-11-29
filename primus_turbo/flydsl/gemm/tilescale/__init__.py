###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Tilescale GEMMs (gfx950): FlyDSL kernels whose main loop is one Python-generated inline-asm block.

``ts_gemm_hybrid_asm`` writes the block (plain Python); ``ts_gemm_hybrid_kernel`` wraps it in FlyDSL kernels and runs
them; ``ts_gemm_hybrid_op`` is the MXFP6 GEMM's entry over them (``gemm_fp6`` with ``operand_layout="tilescale"``). The
two-segment GEMM runs only as the FLYDSL_HYBRID entry of ``gemm_fp6_cat_out_impl``
(``primus_turbo.pytorch.kernels.gemm.gemm_fp6_cat_impl``).
"""
