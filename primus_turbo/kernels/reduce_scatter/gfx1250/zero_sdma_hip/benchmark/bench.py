###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of reduce_scatter/gfx1250/zero_sdma_hip against RCCL's reduce_scatter_tensor on every rank of the group. The operator has no contract, so
``python -m primus_turbo.kernels bench`` does not time it; run this file under torchrun (one JSON line per shape on
rank 0):

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 primus_turbo/kernels/reduce_scatter/gfx1250/zero_sdma_hip/benchmark/bench.py

Timing: the call queued behind a GPU sleep, median of 30 iterations after 5, the maximum over the ranks (production's
benchmark/ops/training/bench_zero_collectives.py protocol). Shapes: bf16 blocks of 1, 16, 64 and 256 MiB per rank.
"""

import json
import os
import statistics

import torch
import torch.distributed as dist

from primus_turbo import kernels

KERNEL = "reduce_scatter/gfx1250/zero_sdma_hip"
SHAPES = [(256, 2048), (4096, 2048), (16384, 2048), (65536, 2048)]  # (m, n) bf16


def timeit(fn, group, warmup=5, iters=30):
    times = []
    for it in range(warmup + iters):
        torch.cuda.synchronize()
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            times.append(start.elapsed_time(end) * 1e3)
    t = torch.tensor([statistics.median(times)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return t.item()


def main():
    local = int(os.environ.get("LOCAL_RANK", 0))  # envs: allow
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    group = dist.group.WORLD
    R = group.size()
    ctx = kernels.entry(KERNEL, "context")(group)
    run = kernels.entry(KERNEL, "run")
    for m, n in SHAPES:
        x = torch.randn(R * m, n, device="cuda").bfloat16()
        out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        ref = torch.empty_like(out)
        cell = timeit(lambda x=x, out=out: run(ctx, x, out), group)
        base = timeit(lambda x=x, ref=ref: dist.reduce_scatter_tensor(ref, x, group=group), group)
        if group.rank() == 0:
            print(json.dumps(dict(kernel=KERNEL, ranks=R, m=m, n=n, cell_us=cell, rccl_us=base)), flush=True)
    ctx.release()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
