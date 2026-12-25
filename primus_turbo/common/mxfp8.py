###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the MXFP8 GEMMs of gfx1250, dense and grouped, take: operands stored in ``block16``
(``common/operand_format/mx.py``) and an output they can write."""

import torch

from primus_turbo.common.backend import BackendChoice, BackendType

# Whether the operands of a call are stored as gfx1250's MXFP8 GEMMs read them.
from primus_turbo.common.operand_format.mx import is_block16 as mx1250_operands_ok

__all__ = ["mx1250_only_flydsl", "mx1250_operands_ok", "mx1250_out_ok"]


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
