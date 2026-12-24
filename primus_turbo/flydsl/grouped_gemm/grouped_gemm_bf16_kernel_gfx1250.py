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

"""Kept for Primus releases older than ``primus_turbo.capabilities``: they import the function below from this path to
learn whether the bf16 weight gradient can accumulate (``tests/pytorch/core/test_arch.py``). It has no kernel and
nothing in Primus-Turbo uses it; the grouped GEMMs are ``primus_turbo/kernels/grouped_gemm/gfx1250/bf16_*``.
"""

from __future__ import annotations

import flydsl.expr  # noqa: F401  (without flydsl the import must fail, which those releases read as "no")
import torch


def grouped_gemm_bf16_variable_k_accum_supported(
    OUT_M: int, OUT_N: int, avg_m: int = 0, out_dtype: torch.dtype = torch.float32
) -> bool:
    """Whether the variable-K GEMM can add this shape into an ``out`` of ``out_dtype``. Asked by older Primus
    releases, of the Cell that runs it."""
    from primus_turbo.kernels.grouped_gemm.gfx1250.bf16_variable_k_tdm_flydsl.src.config import refusal

    return out_dtype in (torch.float32, torch.bfloat16, torch.float16) and refusal(OUT_M, OUT_N, True) is None
