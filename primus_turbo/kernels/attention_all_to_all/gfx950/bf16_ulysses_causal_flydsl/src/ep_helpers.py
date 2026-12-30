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

"""The device helpers of main's ``primus_turbo/flydsl/deep_ep/common.py`` that the kernels of this Cell
call, copied unchanged (``_asm``, ``ld_lds``, ``st_lds``, ``_uniform_i64``), and ``xcd_remap_pid`` of
``primus_turbo/flydsl/utils/gemm_helper_stock.py``. The rest of ``deep_ep/common.py`` is not copied: it
reads the GPU's architecture when imported."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith

from primus_turbo.common.flydsl.prims.prims import _i64, _readfirstlane_i32, cast, ld, st


def _asm(text):
    llvm.inline_asm(res=None, operands_=[], asm_string=text, constraints="~{memory}", has_side_effects=True)


def ld_lds(base, idx):
    return ld(base, fx.Int32(idx) if isinstance(idx, int) else idx, scope="workgroup", space=3)


def st_lds(base, idx, value):
    st(base, fx.Int32(idx) if isinstance(idx, int) else idx, value, scope="workgroup", space=3)


def _uniform_i64(value):
    """``_readfirstlane_i32`` for an i64 (an address), one half at a time. A warp-uniform value the
    compiler cannot prove uniform (a vector load, an LDS read) stays in VGPRs, and every buffer
    descriptor or branch built from it then pays a readfirstlane waterfall."""
    value = fx.arith.ArithValue(fx.as_ir_value(value), signed=True)
    low = _readfirstlane_i32(cast(value, fx.T.i32))
    high = _readfirstlane_i32(cast(value >> fx.Int64(32), fx.T.i32))
    return (_i64(high) << fx.Int64(32)) | (_i64(low) & fx.Int64(0xFFFFFFFF))


def xcd_remap_pid(pid, total_pids, num_xcd):
    """Remap the tile id so same-XCD workgroups gather into one contiguous
    block, keeping each XCD's L2 reuse within that XCD. Bijection over
    [0, total_pids); identity when num_xcd <= 1."""
    if num_xcd <= 1:
        return pid
    per_xcd = total_pids // num_xcd  # floor
    rem = total_pids - per_xcd * num_xcd
    xcd = pid % num_xcd
    local = pid // num_xcd
    offset = xcd * per_xcd + arith.select(xcd < rem, xcd, rem)
    return offset + local
