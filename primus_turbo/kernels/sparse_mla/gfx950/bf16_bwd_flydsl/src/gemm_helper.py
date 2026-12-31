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

# make_bf16_rebased_rsrc, copied unchanged from primus_turbo/flydsl/utils/gemm_helper_stock.py (identical in
# gemm_helper_flux.py; see provenance in the manifest): the only name the sparse-MLA kernels take from the
# environment-selected gemm_helper.

import flydsl.expr as fx
from flydsl.expr import arith
from flydsl.expr.typing import T

from primus_turbo.common.flydsl.buffer_ops import buffer_ops as _buffer_ops


def make_bf16_rebased_rsrc(arg, base_elems, num_records_bytes):
    """Return a raw !llvm.ptr<8> buffer SRD whose base = arg's base advanced by
    ``base_elems`` bf16 elements (2 bytes), in 64-bit, bounded by ``num_records_bytes``.
    For buffers > 4GB (e.g. pro-cr4 interm 4.8GB) where a flat entry*D_V element offset
    overflows the 32-bit voffset. Pass directly to buffer_load/buffer_store as `rsrc`
    (with dtype=bf16)."""
    base = arith.index_cast(T.i64, _buffer_ops.extract_base_index(arg))
    base = base + arith.index_cast(T.i64, base_elems) * fx.Int64(2)
    nr = arith.minui(arith.index_cast(T.index, num_records_bytes), arith.index(0xFFFFFFFF))
    return _buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=arith.index_cast(T.i64, nr))
