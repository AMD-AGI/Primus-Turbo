###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Checks of a call that the copied host code makes only after the first post, or not at all, made before any work
is enqueued: a refused call then leaves nothing behind on this rank. Pure functions of tensors and integers."""

import torch
import torch.distributed as dist

from .zero_context import ZeroContext

MAX_RANKS = 8  # zero_collective.h kMaxPeers + 1


def gfx_arch(device=None) -> str:
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]


def check_group(group, arch):
    if not isinstance(group, dist.ProcessGroup):
        raise ValueError(f"group is a torch.distributed ProcessGroup, not {type(group).__name__}")
    if not 1 <= group.size() <= MAX_RANKS:
        raise ValueError(f"a group of 1 to {MAX_RANKS} ranks, not {group.size()}")
    if gfx_arch() != arch:
        raise RuntimeError(f"this Cell runs on {arch}, not on {gfx_arch()}")


def check_context(ctx):
    if not isinstance(ctx, ZeroContext):
        raise ValueError(f"ctx is the context of this Cell (entry context), not {type(ctx).__name__}")
    if ctx.released:
        raise ValueError("this context has been released")


def check_tensor(t, name, rows, cols, operand=True):
    """A bf16 [rows, cols] tensor on the current GPU starting 16-byte aligned; ``out`` (operand False) contiguous
    too (an operand that is not is copied, as production does)."""
    if not isinstance(t, torch.Tensor) or t.dim() != 2:
        raise ValueError(f"{name} is a 2-D torch tensor")
    if not t.is_cuda or t.get_device() != torch.cuda.current_device():
        raise ValueError(f"{name} is on the current GPU (cuda:{torch.cuda.current_device()}), not {t.device}")
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{name} is bf16, not {t.dtype}")
    if tuple(t.shape) != (rows, cols):
        raise ValueError(f"{name} is [{rows}, {cols}], not {list(t.shape)}")
    if not operand and not t.is_contiguous():
        raise ValueError(f"{name} is contiguous")
    if t.is_contiguous() and t.data_ptr() % 16:
        raise ValueError(f"{name} starts 16-byte aligned")
    if max(rows, cols) >= 1 << 31:
        raise ValueError(f"{name}: dimensions below 2^31")


def check_overlap(out, *operands):
    lo, hi = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
    for t in operands:
        a = t.data_ptr()
        if a < hi and lo < a + t.numel() * t.element_size():
            raise ValueError("out overlaps an operand")
