###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""flake_copy.py <gpu> <iters>: no GEMM. A 256 MiB random tensor cloned and compared, new data every iteration."""

import sys

import torch

g, iters = int(sys.argv[1]), int(sys.argv[2])
torch.cuda.set_device(g)
bad = []
for i in range(iters):
    gen = torch.Generator(device="cuda").manual_seed(i)
    x = torch.randint(0, 255, (256 << 20,), dtype=torch.uint8, device="cuda", generator=gen)
    y = x.clone()
    n = (x != y).sum().item()
    if n:
        bad.append((i, n))
print(f"gpu {g}: {iters} iters of 256 MiB, {len(bad)} with byte errors {bad[:8]}", flush=True)
