###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Small fused helpers of the padded GPT-OSS MegaMoE (fused_mega_moe_fp8blk_pad, PRIMUS_OSS_MOE_FUSE_TW=1).

* tw_exp(amax): the tensorwise exponent (smallest e with amax <= 448 * 2^e, 0 for amax == 0) of an fp32 vector in one
  launch, from the float bits (exact; the torch version is ~7 elementwise launches);
* tw_amax_exp(x): current-scaling exponent of a bf16 tensor in two launches (persistent partial max + one program that
  reduces and converts), instead of abs (a full bf16 copy) + amax + the exponent ops.
"""

import torch
import triton
import triton.language as tl

__all__ = ["tw_exp", "tw_amax_exp"]


@triton.jit
def _e_bits(amax):
    """smallest e with amax <= 1.75 * 2^(8 + e) (448 = 1.75 * 2^8), 0 for amax <= 0; amax fp32."""
    bits = amax.to(tl.int32, bitcast=True)
    fld = (bits >> 23) & 0xFF
    e = fld - (127 + 8) + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    return tl.where(amax > 0, e, 0)


@triton.jit
def _tw_exp_kernel(A, E, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    a = tl.load(A + i, mask=m, other=0.0).to(tl.float32)
    tl.store(E + i, _e_bits(a), mask=m)


def tw_exp(amax: torch.Tensor) -> torch.Tensor:
    """int32 exponents of the fp32 amax vector (same values as fused_mega_moe_fp8blk_pad._tw_exp)."""
    a = amax.reshape(-1).contiguous()
    out = torch.empty(a.shape, dtype=torch.int32, device=a.device)
    n = a.numel()
    _tw_exp_kernel[(triton.cdiv(n, 1024),)](a, out, n, BLOCK=1024, num_warps=4)
    return out.view(amax.shape)


@triton.jit
def _amax_part_kernel(X, PART, N, NPROG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    nblk = tl.cdiv(N, BLOCK)
    for b in range(pid, nblk, NPROG):
        off = b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(X + off, mask=off < N, other=0.0).to(tl.float32)
        acc = tl.maximum(acc, tl.abs(v))
    tl.store(PART + pid, tl.max(acc, axis=0))


@triton.jit
def _amax_fin_kernel(PART, EG, AMAX, NPROG: tl.constexpr):
    a = tl.max(tl.load(PART + tl.arange(0, NPROG)), axis=0)
    tl.store(AMAX, a)
    tl.store(EG, _e_bits(a))


_NPROG = 1024


def tw_amax_exp(x: torch.Tensor):
    """(exponent int32 [1], amax fp32 [1]) of a contiguous tensor (NaN-free input assumed, like abs().amax())."""
    assert x.is_contiguous()
    dev = x.device
    part = torch.empty(_NPROG, dtype=torch.float32, device=dev)
    eg = torch.empty(1, dtype=torch.int32, device=dev)
    amax = torch.empty(1, dtype=torch.float32, device=dev)
    _amax_part_kernel[(_NPROG,)](x, part, x.numel(), NPROG=_NPROG, BLOCK=4096, num_warps=8)
    _amax_fin_kernel[(1,)](part, eg, amax, NPROG=_NPROG, num_warps=4)
    return eg, amax
