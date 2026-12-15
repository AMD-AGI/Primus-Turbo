###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Why a GEMM slows down next to a Zero* collective: phases of about ``SECS`` s each (GEMM 8192^3 bf16 alone,
GEMM with a second load, the load alone, idle) with their host wall-clock spans, to line up with the clock and
power samples ``gpu_metrics.py sample`` takes on the host. In the GEMM phase with the load, the load's loop is
1.6 times as long, so the GEMM runs overlapped from its start to its end.

The load, ``COMM``:
  zero  Zero* all-gather into a symmetric buffer, ``SHARD`` MiB per rank (default)
  nap   one resident wave that mostly sleeps (s_sleep 8 per step), as a join kernel, and no traffic
  spin  one busy wave (torch.cuda._sleep), and no traffic
  dma   copy_ of ``SHARD`` MiB to every peer on ROCr's SDMA engines (needs HSA_ENABLE_SDMA=1): traffic and no
        CU kernel; the GEMMs are enqueued first, as enqueueing these copies blocks the host

    [COMM=zero] [SHARD=1024] [SECS=3] HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 overlap_phases.py
Prints ``PHASE <name> <t0> <t1> <rates>`` lines (rank 0; loop times are the max over the ranks).
"""

import os
import time

import torch
import torch.distributed as dist
from primus_zero.collective import zero_all_gather, zero_symmetric_empty

COMM = os.environ.get("COMM", "zero")
SECS = float(os.environ.get("SECS", "3"))
OVERLAP = 1.6


def make_load(rank, R, dev, g, x):
    if COMM == "spin":
        return lambda: torch.cuda._sleep(1_000_000)
    if COMM == "nap":
        import triton
        import triton.language as tl

        @triton.jit
        def nap_kernel(p, steps):
            v = tl.load(p)
            for _ in range(steps):
                v = tl.inline_asm_elementwise(
                    "s_sleep 8\n v_mov_b32 $0, $1", "=v,v", [v], dtype=tl.int32, is_pure=False, pack=1
                )
            tl.store(p, v)

        buf = torch.zeros(1, dtype=torch.int32, device=dev)
        return lambda: nap_kernel[(1,)](buf, 4000, num_warps=1)
    if COMM == "dma":
        assert os.environ.get("HSA_ENABLE_SDMA") == "1", "COMM=dma needs HSA_ENABLE_SDMA=1"
        peers = [(rank + k) % R for k in range(1, R)]
        xb = x.view(torch.uint8)
        dst = {p: torch.empty_like(xb, device=p) for p in peers}
        side = {p: torch.cuda.Stream() for p in peers}

        def dma():
            cur = torch.cuda.current_stream()
            for p in peers:
                side[p].wait_stream(cur)
                with torch.cuda.stream(side[p]):
                    dst[p].copy_(xb, non_blocking=True)
            for p in peers:
                cur.wait_stream(side[p])

        return dma
    assert COMM == "zero", COMM
    sym = zero_symmetric_empty((R * x.numel() * x.element_size(),), torch.uint8, g).view(x.dtype)
    return lambda: zero_all_gather(x, g, out=sym)


def main():
    dist.init_process_group("nccl")
    rank, R = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dev = torch.cuda.current_device()
    g = dist.group.WORLD
    bf16 = torch.bfloat16
    shard = int(os.environ.get("SHARD", "1024")) << 20
    x = (torch.randn(shard // 2, device=dev) * 0.02).to(bf16)
    A = torch.randn(8192, 8192, device=dev).to(bf16)
    B = torch.randn(8192, 8192, device=dev).to(bf16)
    D = torch.empty(8192, 8192, dtype=bf16, device=dev)
    s_load, s_gemm = torch.cuda.Stream(), torch.cuda.Stream()
    gemm = lambda: torch.matmul(A, B.t(), out=D)  # noqa: E731
    load = make_load(rank, R, dev, g, x)

    def sync():
        torch.cuda.synchronize()
        dist.barrier(group=g, device_ids=[dev])

    def timed(fn, st, k):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(st):
            e0.record(st)
            for _ in range(k):
                fn()
            e1.record(st)
        return e0, e1

    for fn, st in ((gemm, s_gemm), (load, s_load)):
        with torch.cuda.stream(st):
            for _ in range(5):
                fn()
    sync()
    per = []
    for fn, st in ((gemm, s_gemm), (load, s_load)):
        e0, e1 = timed(fn, st, 20)
        torch.cuda.synchronize()
        per.append(e0.elapsed_time(e1) / 20)
    t = torch.tensor(per, device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    kg, kl = int(SECS * 1e3 / t[0].item()), int(SECS * 1e3 / t[1].item())
    flop = 2.0 * 8192**3
    bus = (R - 1) * shard

    for name, use_g, use_l in (("gemm", 1, 0), ("gemm+load", 1, 1), ("load", 0, 1), ("idle", 0, 0)):
        sync()
        t0 = time.time()
        evs = {}
        k_load = int(kl * OVERLAP) if use_g else kl
        if use_g and COMM == "dma":
            evs["gemm"] = timed(gemm, s_gemm, kg)
        if use_l:
            evs["load"] = timed(load, s_load, k_load)
        if use_g and COMM != "dma":
            evs["gemm"] = timed(gemm, s_gemm, kg)
        if not evs:
            time.sleep(SECS)
        torch.cuda.synchronize()
        t1 = time.time()
        ms = {k: e0.elapsed_time(e1) for k, (e0, e1) in evs.items()}
        v = torch.tensor([ms.get("gemm", 0.0), ms.get("load", 0.0)], device=dev)
        dist.all_reduce(v, op=dist.ReduceOp.MAX)
        if rank == 0:
            rates = []
            if use_g:
                rates.append(
                    f"gemm {flop * kg / (v[0].item() * 1e-3) / 1e12:.1f} TFLOP/s ({v[0].item():.0f} ms)"
                )
            if use_l:
                unit = "GB/s" if COMM in ("zero", "dma") else "GB/s (no meaning)"
                rates.append(
                    f"{COMM} {bus * k_load / (v[1].item() * 1e-3) / 1e9:.1f} {unit} ({v[1].item():.0f} ms)"
                )
            print(f"PHASE {name} {t0:.3f} {t1:.3f} " + "  ".join(rates), flush=True)
    dist.barrier(group=g, device_ids=[dev])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
