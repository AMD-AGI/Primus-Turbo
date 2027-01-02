###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Select a packaged implementation once, without modifying installed sources."""

from primus_turbo.common import envs
from primus_turbo.common.flux import p3_enabled

# PRIMUS_TURBO_MXFP4_GEMM_IMPL=mlperf: the MLPerf Llama2-70B LoRA builds (row-only glu / dglu
# epilogues and their schedules, the LoRA rank folds) live in their own fork of the stock module,
# so stock callers never compile them.
if envs.PRIMUS_TURBO_MXFP4_GEMM_IMPL == "mlperf":
    # The FLUX P3 GEMM path (gemm_fp4_impl_p3) passes bias / packed scales this fork does not take.
    if p3_enabled():
        raise ValueError(
            "PRIMUS_TURBO_MXFP4_GEMM_IMPL=mlperf cannot run with the FLUX P3 GEMM; "
            "set FLUX_MXFP4_P3_GEMM=0 (or leave FLUX_FP4_PASSES off)"
        )
    from . import gemm_mxfp4_kernel_mlperf as _implementation
elif p3_enabled():
    from . import gemm_mxfp4_kernel_p3 as _implementation
else:
    from . import gemm_mxfp4_kernel_stock as _implementation

from . import gemm_mxfp4_kernel_stock as _stock

# The flux variant is a fork of an older stock snapshot. Names it lacks (APIs added to
# stock since) resolve to the current stock module, so public imports keep working.
__all__ = sorted(
    {n for n in dir(_implementation) if not n.startswith("_")}
    | {n for n in dir(_stock) if not n.startswith("_")}
)


def __getattr__(name):
    try:
        return getattr(_implementation, name)
    except AttributeError:
        return getattr(_stock, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_implementation)) | set(dir(_stock)))
