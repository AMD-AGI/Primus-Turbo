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

"""gfx1250 bf16 grouped-GEMM package: the modules the single-file kernel was split into (W3 Phase 2,
``notes/REFACTOR_PLAN.md``). The public surface stays on ``grouped_gemm_bf16_kernel_gfx1250`` (a re-export
shim), so every import path and ``__all__`` name is unchanged."""
