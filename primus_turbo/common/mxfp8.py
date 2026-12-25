###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250's MX GEMM layout: what the operands and the output of its MXFP8 GEMMs, dense and grouped, look like."""

import torch

from primus_turbo.common.backend import BackendChoice, BackendType

__all__ = ["mx1250_only_flydsl", "mx1250_operands_ok", "mx1250_out_ok"]


def mx1250_operands_ok(a, a_scale_inv, b, b_scale_inv, batch: tuple = ()) -> bool:
    """Operands in gfx1250's MX GEMM layout, the one its FlyDSL MX GEMMs are given: E4M3 ``a [M, K]`` and
    ``b [*batch, N, K]`` in dense 16x16 blocks (K % 128 == 0 as the quantizers pad it, N % 16 == 0; ``a``'s storage
    holding its last 16-row block, as the quantizers allocate it), both 16-byte aligned, with packed E8M0 scales
    ``[.., ceil(rows / 32), K / 128, 32, 4]``."""
    k = a.shape[-1]
    ok = b.shape[-1] == k and k % 128 == 0 and b.shape[-2] % 16 == 0 and b.is_contiguous()
    ok = ok and a.is_contiguous()
    for t, scale, lead in ((a, a_scale_inv, ()), (b, b_scale_inv, batch)):
        ok = ok and t.dtype == torch.float8_e4m3fn and t.data_ptr() % 16 == 0 and scale.is_contiguous()
        ok = ok and scale.shape == (*lead, -(-t.shape[-2] // 32), k // 128, 32, 4)
    return ok


def mx1250_out_ok(shape: tuple, out_dtype, inplace_add_to_out: bool, out) -> bool:
    """What gfx1250's MX GEMMs write: a bf16 result, or beta=1 into a contiguous bf16 / fp32 ``out`` of ``shape``."""
    if not inplace_add_to_out:
        return out_dtype == torch.bfloat16
    ok = out is not None and out.dtype in (torch.bfloat16, torch.float32) and out.shape == shape
    return ok and out.is_contiguous() and out.data_ptr() % 16 == 0


def mx1250_only_flydsl(choice: BackendChoice | None) -> bool:
    """Whether a user's choice leaves gfx1250's MXFP8 GEMMs to their one backend, FlyDSL."""
    if choice is None:
        return True
    return choice.backend in (None, BackendType.FLYDSL) and choice.kernel is None and not choice.auto_tune
