###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os
import sys

import torch
import torch.distributed as dist
from primus_zero.collective_gemm import zero_ag_gemm, zero_gemm_rs

rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
g = dist.group.WORLD
M, N, K = 8192, 512, 2048
iters = int(sys.argv[1]) if len(sys.argv) > 1 else 300
torch.manual_seed(1 + rank)
a = torch.randn(R * M, K, device="cuda", dtype=torch.bfloat16)
b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / K**0.5
parts = [torch.empty_like(a) for _ in range(R)]
bs = [torch.empty_like(b) for _ in range(R)]
dist.all_gather(parts, a)
dist.all_gather(bs, b)
ref = sum(p[rank * M : (rank + 1) * M].float() @ q.float().T for p, q in zip(parts, bs))
x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
w = torch.randn(768, 512, device="cuda", dtype=torch.bfloat16)
bad = []
for i in range(iters):
    y = zero_gemm_rs(a, b, g)
    if i % 3 == 0:
        zero_ag_gemm(x, w, g)  # another op in between: other counters, the other bank
    e = ((y.float() - ref).abs().max() / ref.abs().max()).item()
    if not e < 3e-2:
        bad.append((i, round(e, 3)))
torch.cuda.synchronize()
print(
    f"rank {rank} gpu {os.environ.get('HIP_VISIBLE_DEVICES')}: {iters} calls, bad {bad[:10]} ({len(bad)})",
    flush=True,
)
dist.barrier()
os._exit(0)
