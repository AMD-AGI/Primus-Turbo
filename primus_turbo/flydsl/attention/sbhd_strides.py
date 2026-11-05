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

"""Strided SBHD operands of the gfx950 attention kernels.

The non-causal forward and backward address a strided [S, B, H, D] view through a buffer resource based at the
operand's batch start, with its own (seq, batch, head) strides as compile-time constants, so a view whose head dim
is unit-stride -- e.g. q / k / v split from one fused QKV projection -- is read in place. The strides are keyed like
B, S and H already are; contiguous operands build exactly the kernels the contiguous path always built.
"""

from typing import Optional, Sequence, Tuple

import torch

Strides = Tuple[int, int, int]


def contiguous_strides(B: int, H: int, D: int) -> Strides:
    """(seq, batch, head) element strides of a contiguous [S, B, H, D] tensor."""
    return (B * H * D, H * D, D)


def sbhd_strides(shape: Sequence[int], stride: Sequence[int]) -> Optional[Strides]:
    """(seq, batch, head) element strides of an [S, B, H, D] view, or None when the head dim is not unit-stride.

    The stride of a size-1 dim never enters an address; it is reported as the contiguous one, so such a view keys
    the same build as the contiguous tensor."""
    S, B, H, D = shape
    if D > 1 and stride[3] != 1:
        return None
    cont = contiguous_strides(B, H, D)
    seq, bs, hs = (cont[i] if n == 1 else stride[i] for i, n in enumerate((S, B, H)))
    return (seq, bs, hs)


def strided_unsupported(shape, stride, storage_offset: Optional[int], elem_bytes: int = 2) -> Optional[str]:
    """Why the kernels cannot read this [S, B, H, D] view in place (None: they can).

    Contiguous views always can. Otherwise: unit-stride head dim, non-negative strides, 16-byte aligned base and
    strides (the 16-byte global loads), non-overlapping sequence rows, a sequence stride below 8 MiB and every
    addressed byte below 2 GiB of the base (32-bit buffer offsets). The base's alignment is judged from
    ``storage_offset`` (elements from the storage's start, which torch's allocators align far beyond 16 bytes);
    ``None`` skips that one check -- the dispatch gate runs while torch.compile traces the op, where neither a data
    pointer nor storage_offset() can be read, and the kernels' wrappers (eager, inside their custom ops) check the
    base again and copy a misaligned view."""
    S, B, H, D = shape
    st = sbhd_strides(shape, stride)
    if st is None:
        return "head dim not unit-stride"
    if st == contiguous_strides(B, H, D):
        return None
    seq, bs, hs = (x * elem_bytes for x in st)
    if min(seq, bs, hs) < 0:
        return "negative stride"
    if (storage_offset is not None and (storage_offset * elem_bytes) % 16) or seq % 16 or bs % 16 or hs % 16:
        return "base and strides 16-byte aligned"
    if seq < D * elem_bytes:
        return "sequence rows must not overlap"
    if seq >= 1 << 23:
        return "sequence stride < 8 MiB"
    if (S - 1) * seq + (B - 1) * bs + (H - 1) * hs + D * elem_bytes >= 1 << 31:
        return "addressed bytes < 2 GiB (32-bit buffer offsets)"
    return None


def strides_of(t: torch.Tensor) -> Optional[Strides]:
    """(seq, batch, head) element strides of an [S, B, H, D] operand for a build key, None if it is contiguous."""
    S, B, H, D = t.shape
    st = sbhd_strides(tuple(t.shape), t.stride())
    assert st is not None, "strided SBHD: head dim must be unit-stride"
    return None if st == contiguous_strides(B, H, D) else st


def in_place(t: torch.Tensor) -> torch.Tensor:
    """``t`` if the kernels read it in place (contiguous, or a view ``strided_unsupported`` accepts with its actual
    base), else a contiguous copy."""
    if t.is_contiguous():
        return t
    return (
        t if strided_unsupported(tuple(t.shape), t.stride(), t.storage_offset()) is None else t.contiguous()
    )


def flat(t: torch.Tensor) -> torch.Tensor:
    """A 1-D view from ``t``'s first element over every element it addresses (no copy for a strided view; the
    contiguous tensor's ``view(-1)``)."""
    if t.is_contiguous():
        return t.view(-1)
    n = 1 + sum((d - 1) * x for d, x in zip(t.shape, t.stride()))
    return t.as_strided((n,), (1,))
