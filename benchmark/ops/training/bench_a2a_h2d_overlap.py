###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MoE all-to-all overlapped with host <-> device copies (activation / optimizer offload next to EP).

python -m torch.distributed.run --nproc_per_node 4 benchmark/ops/training/bench_a2a_h2d_overlap.py --host-numa local --out res.jsonl

Per case: the all-to-all alone, the copy alone, then both released by one event on their own streams.
Times are each side's own start-to-end and the span over all sides, median over iterations, max over
ranks.
  speedup  (a2a alone + copy alone) / span        1.00 = no better than one after the other
  ideal    (a2a alone + copy alone) / max(alone)  the shorter side fully hidden
Copies are pinned host memory (torch pin_memory) <-> device with copy_(non_blocking=True); 'both'
runs an H2D and a D2H of the size on two streams at once (prefetch the next layer while offloading the
last). --host-numa local binds the process to the CPUs of its GPU's NUMA node before pinning, remote to
another node, none leaves the affinity alone. Comm 'default' is RCCL as is; 'ce' is a
NCCL_CTA_POLICY_ZERO communicator whose buffers are registered as a symmetric window, which puts the
all-to-all on the copy engines that H2D / D2H use too. Two partners that are not communication take
the all-to-all's place as controls: 'd2d' copies the size within the device (HBM traffic only) and
'gemm' runs a bf16 GEMM (compute).
"""

import argparse
import ctypes
import glob
import json
import os
import re
import statistics
from types import SimpleNamespace

import torch
import torch.distributed as dist

NCCL_CTA_POLICY_ZERO = 2
NCCL_WIN_COLL_SYMMETRIC = 1
MB = 1 << 20


def loaded_lib(stem):
    """The library ``stem`` that torch already loaded (its file name differs between packagings)."""
    with open("/proc/self/maps") as maps:
        for line in maps:
            if stem in line:
                return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL(f"{stem}.so")


def cpus_of_node(node):
    with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
        text = f.read().strip()
    cpus = set()
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def bind(mode):
    """Pin the process to the CPUs of a NUMA node; returns (GPU PCI bus, GPU node, bound node)."""
    hip = loaded_lib("libamdhip64")
    buf = ctypes.create_string_buffer(64)
    if hip.hipDeviceGetPCIBusId(buf, 64, torch.cuda.current_device()):
        raise RuntimeError("hipDeviceGetPCIBusId failed")
    bus = buf.value.decode().lower()
    with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
        local = int(f.read())
    if mode == "none":
        return bus, local, None
    nodes = sorted(int(re.search(r"(\d+)$", p).group(1)) for p in glob.glob("/sys/devices/system/node/node*"))
    nodes = [n for n in nodes if cpus_of_node(n)]
    target = local if mode == "local" else next(n for n in nodes if n != local)
    os.sched_setaffinity(0, cpus_of_node(target))
    return bus, local, target


class Window:
    """``nbytes`` of ncclMemAlloc memory registered as a symmetric window of ``group``'s communicator,
    as the byte tensor ``raw`` (RCCL takes the copy-engine all-to-all only for registered buffers).
    Never freed: on RCCL 2.32 ncclMemFree after ncclCommWindowDeregister corrupts the heap."""

    def __init__(self, group, nbytes):
        lib = loaded_lib("librccl")
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        lib.ncclMemAlloc.argtypes = [ctypes.POINTER(vp), sz]
        lib.ncclCommWindowRegister.argtypes = [vp, vp, sz, ctypes.POINTER(vp), ctypes.c_int]
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])  # creates the communicator
        comm = vp(group._get_backend(torch.device("cuda"))._comm_ptr())
        ptr, win = vp(), vp()
        if lib.ncclMemAlloc(ctypes.byref(ptr), nbytes):
            raise RuntimeError("ncclMemAlloc failed")
        if lib.ncclCommWindowRegister(comm, ptr, nbytes, ctypes.byref(win), NCCL_WIN_COLL_SYMMETRIC):
            raise RuntimeError("ncclCommWindowRegister failed")
        cai = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr.value, False), "version": 3}
        self.raw = torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device="cuda")


def sleep_cycles_per_us(cycles=10_000_000):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(2):
        start.record()
        torch.cuda._sleep(cycles)
        end.record()
    torch.cuda.synchronize()
    return cycles / (start.elapsed_time(end) * 1e3)


def measure(env, sides):
    """``sides``: (key, fn, stream) released together by one event after a GPU sleep that covers the
    host's issue time. Returns each side's start-to-end and ``span``, in us."""
    main = torch.cuda.current_stream()
    samples = []
    for it in range(env.args.warmup + env.args.iters):
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        start = torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(env.launch_sleep)
        start.record(main)
        marks = []
        for _, fn, stream in sides:
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            stream.wait_event(start)
            with torch.cuda.stream(stream):
                t0.record(stream)
                fn()
                t1.record(stream)
            main.wait_stream(stream)
            marks.append((t0, t1))
        torch.cuda.synchronize()
        spans = [(start.elapsed_time(a) * 1e3, start.elapsed_time(b) * 1e3) for a, b in marks]
        if it >= env.args.warmup:
            samples.append([b - a for a, b in spans] + [max(b for _, b in spans) - min(a for a, _ in spans)])
    med = torch.tensor([statistics.median(col) for col in zip(*samples)], device="cuda")
    dist.all_reduce(med, op=dist.ReduceOp.MAX)
    return dict(zip([key for key, *_ in sides] + ["span"], med.tolist()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a2a-mb", default="32,128,256", help="per-rank all-to-all send buffer, MB")
    p.add_argument("--copy-mb", default="16,64,256", help="per-direction copy, MB")
    p.add_argument("--dirs", default="h2d,d2h,both")
    p.add_argument("--comm", default="default,ce")
    p.add_argument("--host-numa", default="local", choices=("local", "remote", "none"))
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--launch-sleep-us", type=float, default=300.0)
    p.add_argument("--out", default="")
    args = p.parse_args()

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    bus, gpu_node, bound = bind(args.host_numa)
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    rank, world = dist.get_rank(), dist.get_world_size()
    a2a_mbs = [int(x) for x in args.a2a_mb.split(",")]
    copy_mbs = [int(x) for x in args.copy_mb.split(",")]
    dirs, comms = args.dirs.split(","), args.comm.split(",")

    env = SimpleNamespace(args=args)
    env.launch_sleep = int(args.launch_sleep_us * sleep_cycles_per_us())
    comm_stream = torch.cuda.Stream()
    copy_streams = {"h2d": torch.cuda.Stream(), "d2h": torch.cuda.Stream()}

    groups, bufs = {}, {}
    top = max(a2a_mbs) * MB
    # partners that are not communication: a device-local copy of the size (HBM only) and a bf16 GEMM
    # (compute) whose cube edge grows with the size
    d2d_src = d2d_dst = None
    gemm_ops = {}
    if "d2d" in comms:
        d2d_src = torch.ones(top, dtype=torch.uint8, device="cuda")
        d2d_dst = torch.empty(top, dtype=torch.uint8, device="cuda")
    if "gemm" in comms:
        for mb in a2a_mbs:
            n = 4096 if mb <= 32 else 6144 if mb <= 128 else 8192
            gemm_ops[mb] = (
                torch.randn(n, n, device="cuda").bfloat16(),
                torch.randn(n, n, device="cuda").bfloat16(),
            )
    for c in comms:  # collective: every rank builds the communicators and windows in the same order
        if c in ("d2d", "gemm"):
            continue
        if c == "default":
            groups[c] = dist.group.WORLD
            bufs[c] = (
                torch.zeros(top, dtype=torch.uint8, device="cuda"),
                torch.empty(top, dtype=torch.uint8, device="cuda"),
            )
        else:
            opts = dist.ProcessGroupNCCL.Options()
            opts.config.cta_policy = NCCL_CTA_POLICY_ZERO
            groups[c] = dist.new_group(backend="nccl", pg_options=opts)
            send, recv = Window(groups[c], top).raw, Window(groups[c], top).raw
            send.zero_()
            bufs[c] = (send, recv)

    ctop = max(copy_mbs) * MB
    host_src = torch.ones(ctop, dtype=torch.uint8).pin_memory()
    host_dst = torch.empty(ctop, dtype=torch.uint8).pin_memory()
    dev_dst = torch.empty(ctop, dtype=torch.uint8, device="cuda")
    dev_src = torch.ones(ctop, dtype=torch.uint8, device="cuda")

    def a2a_side(c, mb):
        if c == "d2d":
            n = mb * MB
            return ("a2a", lambda: d2d_dst[:n].copy_(d2d_src[:n]), comm_stream)
        if c == "gemm":
            a, b = gemm_ops[mb]
            return ("a2a", lambda: torch.mm(a, b), comm_stream)
        send, recv = bufs[c]
        inp, out = send[: mb * MB].view(torch.bfloat16), recv[: mb * MB].view(torch.bfloat16)
        g = groups[c]
        return ("a2a", lambda: dist.all_to_all_single(out, inp, group=g), comm_stream)

    def copy_sides(d, mb):
        n = mb * MB
        h2d = ("h2d", lambda: dev_dst[:n].copy_(host_src[:n], non_blocking=True), copy_streams["h2d"])
        d2h = ("d2h", lambda: host_dst[:n].copy_(dev_src[:n], non_blocking=True), copy_streams["d2h"])
        return {"h2d": [h2d], "d2h": [d2h], "both": [h2d, d2h]}[d]

    meta = {
        "world": world,
        "numa": args.host_numa,
        "gpu_numa_node": gpu_node,
        "bound_node": bound,
        "pci_bus": bus,
        "GPU_MAX_HW_QUEUES": os.environ.get("GPU_MAX_HW_QUEUES", ""),
        "HSA_ENABLE_SDMA": os.environ.get("HSA_ENABLE_SDMA", ""),
    }
    metas = [None] * world
    dist.all_gather_object(metas, {"rank": rank, "pci_bus": bus, "gpu_node": gpu_node, "bound": bound})
    if rank == 0:
        print("ranks:", metas, flush=True)

    rows = []
    copy_alone = {}
    for d in dirs:
        for cmb in copy_mbs:
            copy_alone[d, cmb] = measure(env, copy_sides(d, cmb))
    for c in comms:
        for amb in a2a_mbs:
            ta = measure(env, [a2a_side(c, amb)])["a2a"]
            for d in dirs:
                for cmb in copy_mbs:
                    tx = copy_alone[d, cmb]["span"]
                    ov = measure(env, [a2a_side(c, amb)] + copy_sides(d, cmb))
                    tx_ov = max(ov[k] for k in ("h2d", "d2h") if k in ov)
                    nbytes = cmb * MB * (2 if d == "both" else 1)
                    row = {
                        **meta,
                        "comm": c,
                        "a2a_mb": amb,
                        "dir": d,
                        "copy_mb": cmb,
                        "a2a_us": ta,
                        "copy_us": tx,
                        "span_us": ov["span"],
                        "a2a_ov_us": ov["a2a"],
                        "copy_ov_us": tx_ov,
                        "copy_gbps": nbytes / tx / 1e3,
                        "copy_ov_gbps": nbytes / tx_ov / 1e3,
                        "a2a_slow": ov["a2a"] / ta,
                        "copy_slow": tx_ov / tx,
                        "speedup": (ta + tx) / ov["span"],
                        "ideal": (ta + tx) / max(ta, tx),
                        **{f"alone_{k}_us": v for k, v in copy_alone[d, cmb].items()},
                        **{f"ov_{k}_us": v for k, v in ov.items()},
                    }
                    rows.append(row)
                    if rank == 0:
                        print(
                            f"{c:7s} a2a {amb:4d}MB {ta:8.1f}us | {d:4s} {cmb:4d}MB {tx:8.1f}us "
                            f"({row['copy_gbps']:5.1f} GB/s) | together {ov['span']:8.1f}us: a2a x{row['a2a_slow']:.2f} "
                            f"copy x{row['copy_slow']:.2f} ({row['copy_ov_gbps']:5.1f} GB/s) "
                            f"speedup {row['speedup']:.2f} / ideal {row['ideal']:.2f}",
                            flush=True,
                        )
    if rank == 0 and args.out:
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    dist.barrier(device_ids=[torch.cuda.current_device()])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
