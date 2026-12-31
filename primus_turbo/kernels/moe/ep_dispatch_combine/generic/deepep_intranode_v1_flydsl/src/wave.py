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

"""``_wave_any`` of ``primus_turbo/flydsl/utils/attn_helper_stock.py`` (upstream revision cacd0a7a), the one helper
the V1 kernels take from the attention helpers."""

import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.utils.arith import ArithValue
from flydsl.expr.utils.arith import _to_raw as as_mlir_value


def _wave_any(cond):
    """Wave-uniform "some lane satisfies cond", as one ballot and one compare."""
    mask = rocdl.ballot(fx.Int64.ir_type, as_mlir_value(cond))
    return ArithValue(fx.Int64(mask) != fx.Int64(0))
