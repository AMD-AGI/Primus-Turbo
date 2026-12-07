###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""probe_hybrid.py M K: does SDMA egress add to CU-push egress? Per rank, pushes an [M, K] bf16 block to the
3 peers with the CU path alone (ag_gemm_cu parts="comm", num_push in NPS), the SDMA broadcast alone, and both
at once on separate buffers (each the full block, so "both" moves twice the bytes). Median of 10 calls."""

import os
import sys

import torch
import torch.distributed as dist

from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import ag_gemm_kernel as ag
from primus_turbo.flydsl.fused_collective_gemm.gfx1250.sdma import get_sdma_pusher

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
g = dist.group.WORLD
rank, R = g.rank(), g.size()
M, K = int(sys.argv[1]), int(sys.argv[2])
NPS = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [16, 32, 48]
a = (torch.randn(M, K, device="cuda") * 0.02).bfloat16()
a2 = (torch.randn(M, K, device="cuda") * 0.02).bfloat16()
b = (torch.randn(256, K, device="cuda") * 0.02).bfloat16()
nbytes = M * K * 2
egress = 3 * nbytes
pusher = get_sdma_pusher(g, ag.ag_gemm_sdma_bank_bytes(M, K, R))


def run(mode, np_):
    ts = []
    for it in range(12):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda._sleep(1_000_000)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        if mode in ("sdma", "both"):
            ep = pusher.begin()
            pusher.push(
                [pusher.bank_addr(p, ep) + rank * nbytes for p in pusher.peers],
                a2.data_ptr(),
                nbytes,
                [pusher.flag_addr(p, ag.AG_FLAG_REGION) + rank * 8 for p in pusher.peers],
            )
        if mode in ("cu", "both"):
            ag.ag_gemm_cu(a, b, g, parts="comm", num_push=np_)
        if mode in ("sdma", "both"):
            pusher.join()
        e.record()
        torch.cuda.synchronize()
        if it >= 2:
            ts.append(s.elapsed_time(e) * 1e3)
    t = sorted(ts)[len(ts) // 2]
    tt = torch.tensor([t], device="cuda")
    dist.all_reduce(tt, op=dist.ReduceOp.MAX)
    t = tt.item()
    moved = egress * (2 if mode == "both" else 1)
    if rank == 0:
        print(
            f"RESULT M {M} K {K} mode {mode:4s} num_push {np_:3d}: {t:7.1f} us, egress {moved / t / 1e6:.2f} TB/s",
            flush=True,
        )


run("sdma", 0)
for np_ in NPS:
    run("cu", np_)
    run("both", np_)
run("sdma", 0)
dist.barrier()
torch.cuda.synchronize()
sys.stdout.flush()
os._exit(0)
