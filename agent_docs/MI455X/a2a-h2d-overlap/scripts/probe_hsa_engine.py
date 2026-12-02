###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""probe_hsa_engine.py: the host <-> device copy on an SDMA engine picked by hand, next to the default-group
all-to-all (RCCL's CE-Scratch path, SDMA engines 0-2).

Every rank copies --copy-mb with hsa_amd_memory_async_copy_on_engine on each of --engines, alone and while
--loops all-to-alls of --comm-mb run on the default process group. The copy is issued from the host once
the event that releases the all-to-all has fired; its time runs from the issue to the DMA's end (ROCr's
async-copy profiling), and the part before the DMA starts is the time queued behind the engine. Also reports the engines ROCr calls free while the all-to-all runs.
"""

import argparse
import ctypes
import os
import statistics
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyhsa import HSARuntimeLibrary, hsa_signal_t  # noqa: E402

MB = 1 << 20


class CopyTime(ctypes.Structure):
    _fields_ = [("start", ctypes.c_uint64), ("end", ctypes.c_uint64)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engines", default="0,8")
    p.add_argument("--copy-mb", type=int, default=32)
    p.add_argument("--comm-mb", type=int, default=256)
    p.add_argument("--loops", type=int, default=8)
    p.add_argument("--dirs", default="h2d,d2h")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=10)
    args = p.parse_args()

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    rank = dist.get_rank()
    dev = torch.cuda.current_device()

    hsa = HSARuntimeLibrary()
    lib = hsa.lib
    lib.hsa_amd_profiling_async_copy_enable.argtypes = [ctypes.c_bool]
    lib.hsa_amd_profiling_get_async_copy_time.argtypes = [hsa_signal_t, ctypes.POINTER(CopyTime)]
    lib.hsa_system_get_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
    hsa.HSA_CHECK(lib.hsa_amd_profiling_async_copy_enable(True))
    freq = ctypes.c_uint64()
    hsa.HSA_CHECK(lib.hsa_system_get_info(3, ctypes.byref(freq)))  # HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY
    gpu, cpu = hsa.gpu_agent(dev), hsa.cpu_agent()

    n = args.copy_mb * MB
    host_src = torch.ones(n, dtype=torch.uint8).pin_memory()
    host_dst = torch.empty(n, dtype=torch.uint8).pin_memory()
    dev_dst = torch.empty(n, dtype=torch.uint8, device="cuda")
    dev_src = torch.ones(n, dtype=torch.uint8, device="cuda")
    send = torch.zeros(args.comm_mb * MB, dtype=torch.uint8, device="cuda")
    recv = torch.empty(args.comm_mb * MB, dtype=torch.uint8, device="cuda")
    comm_stream = torch.cuda.Stream()

    def now():
        ts = ctypes.c_uint64()
        hsa.HSA_CHECK(lib.hsa_system_get_info(2, ctypes.byref(ts)))  # HSA_SYSTEM_INFO_TIMESTAMP
        return ts.value

    def issue_copy(d, engine):
        sig = hsa.signal_create(1, gpu_only=False)
        issued = now()
        if d == "h2d":
            hsa.copy_on_engine(dev_dst.data_ptr(), gpu, host_src.data_ptr(), cpu, n, [], sig, engine)
        else:
            hsa.copy_on_engine(host_dst.data_ptr(), cpu, dev_src.data_ptr(), gpu, n, [], sig, engine)
        return sig, issued

    def finish_copy(handle):
        """(issue to end, issue to DMA start) in us."""
        sig, issued = handle
        while hsa.signal_load(sig) != 0:
            pass
        t = CopyTime()
        hsa.HSA_CHECK(lib.hsa_amd_profiling_get_async_copy_time(sig, ctypes.byref(t)))
        hsa.signal_destroy(sig)
        us = 1e6 / freq.value
        return (t.end - issued) * us, (t.start - issued) * us

    start_e, end_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start_e.record()
    torch.cuda._sleep(10_000_000)
    end_e.record()
    torch.cuda.synchronize()
    cycles = int(300 * 10_000_000 / (start_e.elapsed_time(end_e) * 1e3))

    def run(d=None, engine=None, comm=True):
        """Medians of (copy us, all-to-all loop us, free engine mask seen while it runs) on this rank."""
        samples = []
        for it in range(args.warmup + args.iters):
            torch.cuda.synchronize()
            dist.barrier(device_ids=[dev])
            start = torch.cuda.Event(enable_timing=True)
            torch.cuda._sleep(cycles)
            start.record()
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            if comm:
                comm_stream.wait_event(start)
                with torch.cuda.stream(comm_stream):
                    t0.record(comm_stream)
                    for _ in range(args.loops):
                        dist.all_to_all_single(recv, send)
                    t1.record(comm_stream)
                torch.cuda.current_stream().wait_stream(comm_stream)
            while not start.query():
                pass
            free = hsa.copy_engine_mask(gpu, gpu) if comm else 0
            handle = issue_copy(d, engine) if d else None
            torch.cuda.synchronize()
            copy_us, wait_us = finish_copy(handle) if handle else (float("nan"), float("nan"))
            if it >= args.warmup:
                samples.append((copy_us, t0.elapsed_time(t1) * 1e3 if comm else float("nan"), wait_us, free))
        meds = [statistics.median(s[i] for s in samples) for i in range(3)]
        free = statistics.mode(s[3] for s in samples)
        vals = torch.tensor(meds, device="cuda")
        dist.all_reduce(vals, op=dist.ReduceOp.MAX)
        return vals.tolist() + [free]

    comm_alone = run(comm=True)[1]
    if rank == 0:
        print(f"all-to-all {args.loops} x {args.comm_mb} MB alone: {comm_alone:.0f} us", flush=True)
    for d in args.dirs.split(","):
        for e in (int(x) for x in args.engines.split(",")):
            alone = run(d, e, comm=False)[0]
            copy_us, comm_us, wait_us, free = run(d, e, comm=True)
            if rank == 0:
                print(
                    f"{d} {args.copy_mb} MB on SDMA engine {e:2d}: alone {alone:6.0f} us ({n / alone / 1e3:5.1f} GB/s), "
                    f"with all-to-all {copy_us:6.0f} us ({100 * alone / copy_us:3.0f}% rate, queued {wait_us:5.0f} us) | all-to-all {comm_us:6.0f} us "
                    f"({comm_us / comm_alone:.2f}x) | free engines while it runs 0x{free:04x}",
                    flush=True,
                )
    dist.barrier(device_ids=[dev])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
