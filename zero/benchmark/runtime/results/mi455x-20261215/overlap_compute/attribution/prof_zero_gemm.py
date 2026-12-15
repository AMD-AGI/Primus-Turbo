###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""prof_zero_gemm.py: N calls of a collective alone, then the same N with a GEMM loop on another stream that
covers them, under torch.profiler; one chrome trace per rank in $PROF_OUT. Env: COMM (zero_ag_sym,
zero_ag_push, rccl_ag), N (calls), PRIO (high: the comm stream at high priority), GEMM (MxNxK)."""

import os

import torch
import torch.distributed as dist
from primus_zero.collective import zero_all_gather, zero_symmetric_empty
from torch.profiler import ProfilerActivity, profile

dist.init_process_group("nccl")
rank, R = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
dev = torch.cuda.current_device()
g = dist.group.WORLD
bf16 = torch.bfloat16
COMM = os.environ.get("COMM", "zero_ag_sym")
N = int(os.environ.get("N", "100"))
OUT = os.environ.get("PROF_OUT", "/tmp/prof")
M_, N_, K_ = map(int, os.environ.get("GEMM", "8192x8192x8192").split("x"))

shard = 64 << 20
n = shard // 2
x = (torch.randn(n, device=dev) * 0.02).to(bf16)
sym = zero_symmetric_empty((R * shard,), torch.uint8, g).view(bf16)
out = torch.empty(R * n, dtype=bf16, device=dev)
comm = {
    "zero_ag_sym": lambda: zero_all_gather(x, g, out=sym),
    "zero_ag_push": lambda: zero_all_gather(x, g, out=out, mode="push"),
    "rccl_ag": lambda: dist.all_gather_into_tensor(out, x, group=g),
}[COMM]
A = torch.randn(M_, K_, device=dev).to(bf16)
B = torch.randn(N_, K_, device=dev).to(bf16)
D = torch.empty(M_, N_, dtype=bf16, device=dev)
if os.environ.get("COMP") == "add":  # the HBM-bound add instead (256 MiB operands)
    A = torch.randn(128 << 20, device=dev).to(bf16)
    B = torch.randn(128 << 20, device=dev).to(bf16)
    D = torch.empty(128 << 20, dtype=bf16, device=dev)
    torch.matmul = lambda a, b, out: torch.add(a, b.t(), out=out)
s_comm = torch.cuda.Stream(priority=-1) if os.environ.get("PRIO") == "high" else torch.cuda.Stream()


def masked_stream(reserve, spread):
    """A stream whose kernels avoid `reserve` CUs: the top bits of the CU mask, or (spread) every
    (256 / reserve)-th bit."""
    import ctypes

    lib = ctypes.CDLL("/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7")
    ncu = torch.cuda.get_device_properties(dev).multi_processor_count
    bits = [1] * ncu
    off = range(0, ncu, ncu // reserve) if spread else range(ncu - reserve, ncu)
    for i in off:
        bits[i] = 0
    words = (ctypes.c_uint32 * (ncu // 32))(
        *[sum(bits[w * 32 + b] << b for b in range(32)) for w in range(ncu // 32)]
    )
    st = ctypes.c_void_p()
    assert lib.hipExtStreamCreateWithCUMask(ctypes.byref(st), ncu // 32, words) == 0
    return torch.cuda.ExternalStream(st.value)


RES = int(os.environ.get("CU_RESERVE", "0"))
s_comp = masked_stream(RES, os.environ.get("SPREAD") == "1") if RES else torch.cuda.Stream()


def sync():
    torch.cuda.synchronize()
    dist.barrier(group=g, device_ids=[dev])


def run(gemms):
    sync()
    start = torch.cuda.Event()
    torch.cuda._sleep(50_000_000)
    start.record()
    s_comm.wait_event(start)
    with torch.cuda.stream(s_comm):
        for _ in range(N):
            comm()
    if gemms:
        s_comp.wait_event(start)
        with torch.cuda.stream(s_comp):
            for _ in range(gemms):
                torch.matmul(A, B.t(), out=D)
    torch.cuda.synchronize()


# GEMMs to cover the N calls slowed down twofold
e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
run(0)
with torch.cuda.stream(s_comp):
    for _ in range(5):
        torch.matmul(A, B.t(), out=D)
torch.cuda.synchronize()
e0.record(s_comm)
with torch.cuda.stream(s_comm):
    for _ in range(N):
        comm()
e1.record(s_comm)
torch.cuda.synchronize()
t_comm = e0.elapsed_time(e1)
e0.record(s_comp)
with torch.cuda.stream(s_comp):
    for _ in range(10):
        torch.matmul(A, B.t(), out=D)
e1.record(s_comp)
torch.cuda.synchronize()
t = torch.tensor([t_comm, e0.elapsed_time(e1) / 10], device=dev)
dist.all_reduce(t, op=dist.ReduceOp.MAX)
gemms = int(2.5 * t[0].item() / t[1].item()) + 1
run(gemms)
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    run(0)
    run(gemms)
os.makedirs(OUT, exist_ok=True)
prof.export_chrome_trace(f"{OUT}/rank{rank}.json")
if rank == 0:
    print(
        f"COMM {COMM} N {N} prio {os.environ.get('PRIO', 'normal')} reserve {RES} spread {os.environ.get('SPREAD', '0')} t_comm {t[0].item():.2f} ms, gemm {t[1].item():.3f} ms, {gemms} gemms",
        flush=True,
    )
dist.barrier(group=g, device_ids=[dev])
dist.destroy_process_group()
