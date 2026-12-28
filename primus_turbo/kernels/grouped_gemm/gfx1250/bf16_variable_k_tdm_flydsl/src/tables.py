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

"""The expert table of grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl: the first row and the row count of each expert, as int32 pairs."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr
from flydsl.expr.typing import Constexpr

from .kernel import _i32_table

_TBL_BLOCK = 256


@flyc.jit
def _launch_expert_table(
    arg_out: fx.Pointer,
    arg_offs: fx.Pointer,
    arg_len: fx.Pointer,
    stream: fx.Stream,
    i32_grid: fx.Int32,
    n_groups: Constexpr[int],
    has_len: Constexpr[int],
    device: Constexpr[int],  # the GPU's index: a compiled launcher runs on the GPU of its first launch only
):
    """One thread per expert. It reads the low words of int64."""
    G = n_groups
    BLK = _TBL_BLOCK

    @flyc.kernel(name="kernel_grouped_bf16_expert_table_gfx1250", known_block_size=[BLK, 1, 1])
    def kernel_expert_table(arg_out: fx.Pointer, arg_offs: fx.Pointer, arg_len: fx.Pointer):
        e = fx.Int32(fx.block_idx.x) * fx.Int32(BLK) + fx.Int32(fx.thread_idx.x)
        live = e < fx.Int32(G)
        e = live.select(e, fx.Int32(G - 1))
        out = _i32_table(arg_out)
        offs = _i32_table(arg_offs)
        start = offs[e * fx.Int32(2)]
        if const_expr(has_len):
            length = _i32_table(arg_len)[e * fx.Int32(2)]
        else:
            length = offs[(e + fx.Int32(1)) * fx.Int32(2)] - start
        if live:
            out[e * fx.Int32(2)] = start
            out[e * fx.Int32(2) + fx.Int32(1)] = length

    kernel_expert_table(arg_out, arg_offs, arg_len).launch(
        grid=(i32_grid, 1, 1), block=(BLK, 1, 1), stream=stream
    )


_COMPILED: dict = {}  # constexprs -> compiled launcher


def expert_table(group_offs: torch.Tensor, group_lens: torch.Tensor | None, device: int) -> torch.Tensor:
    """The expert table of a call, from one launch on the current stream; without ``group_lens`` the rows of an expert
    end where the next one's begin."""
    g = group_offs.numel() - 1
    out = torch.empty(2 * g, dtype=torch.int32, device=group_offs.device)
    lens = group_offs if group_lens is None else group_lens
    const = (g, 0 if group_lens is None else 1, device)
    args = (
        flyc.from_c_void_p(fx.Int8, out.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Int8, group_offs.data_ptr(), assumed_align=8),
        flyc.from_c_void_p(fx.Int8, lens.data_ptr(), assumed_align=8),
        torch.cuda.current_stream(),
        -(-g // _TBL_BLOCK),
        *const,
    )
    fn = _COMPILED.get(const)
    if fn is not None:
        fn(*args)
    else:  # compiles and runs this call (None: compile only)
        fn = flyc.compile(_launch_expert_table, *args)
        if fn is not None:
            _COMPILED[const] = fn
    return out
