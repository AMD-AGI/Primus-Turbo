###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""flake_mm.py <iters> (under torchrun): no Zero. Per GPU, the fp32 product of a [8192, 2048] bf16 matrix (as fp32)
and a [2048, 2048] one, whole and in four row slices, compared every iteration (new operands each time)."""

import os
import sys

import torch

torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
iters = int(sys.argv[1])
rank = int(os.environ.get("RANK", 0))
bad = []
for i in range(iters):
    gen = torch.Generator(device="cuda").manual_seed(1000 * rank + i)
    A = torch.randn(8192, 2048, device="cuda", generator=gen).bfloat16()
    b = (torch.randn(2048, 2048, device="cuda", generator=gen) * 2048**-0.5).bfloat16()
    whole = A.float() @ b.float().t()
    parts = torch.cat([A[j * 2048 : (j + 1) * 2048].float() @ b.float().t() for j in range(4)])
    d = (whole - parts).abs()
    n = (d > 1e-3 + 1e-3 * parts.abs()).sum().item()
    if n:
        rows = (d > 1e-3 + 1e-3 * parts.abs()).any(1).nonzero().flatten()
        bad.append((i, n, round(d.max().item(), 3), rows.min().item(), rows.max().item()))
torch.cuda.synchronize()
print(f"rank {rank} gpu {torch.cuda.current_device()}: {iters} iters, {len(bad)} bad {bad[:8]}", flush=True)
