###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``rowsum(dO * O)`` of packed ``[tokens, heads, head_dim]`` tensors in one launch: what the FlyDSL flash
attention backward subtracts from every score gradient."""

import torch
import triton
import triton.language as tl

__all__ = ["rowsum_product"]


@triton.jit
def _rowsum_product_kernel(
    A, B, OUT, tokens, H: tl.constexpr, D: tl.constexpr, HB: tl.constexpr, DB: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64)
    h, i = tl.arange(0, HB), tl.arange(0, DB)
    live = h < H
    read = live[:, None] & (i < D)[None, :]
    off = (t * H + h[:, None]) * D + i[None, :]
    a = tl.load(A + off, mask=read, other=0.0).to(tl.float32)
    b = tl.load(B + off, mask=read, other=0.0).to(tl.float32)
    tl.store(OUT + h * tokens + t, tl.sum(a * b, axis=1), mask=live)


def rowsum_product(a, b):
    """fp32 ``[heads, tokens]``: the sum over the head dim of ``a * b``, both contiguous
    ``[tokens, heads, head_dim]``."""
    if a.shape != b.shape or a.dim() != 3 or not a.is_contiguous() or not b.is_contiguous():
        raise ValueError(f"need contiguous [tokens, heads, head_dim] of one shape, got {a.shape} / {b.shape}")
    tokens, heads, dim = a.shape
    out = torch.empty((heads, tokens), dtype=torch.float32, device=a.device)
    if tokens:
        _rowsum_product_kernel[(tokens,)](
            a,
            b,
            out,
            tokens,
            H=heads,
            D=dim,
            HB=triton.next_power_of_2(heads),
            DB=triton.next_power_of_2(dim),
            num_warps=4,
        )
    return out
