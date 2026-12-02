###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MoE all-to-all overlapped with host <-> device copies (activation offload next to EP).

    python -m torch.distributed.run --nproc_per_node 4 benchmark/ops/training/bench_a2a_h2d_overlap.py --cases train --out res.jsonl

Per point: the all-to-all alone, the copies alone, then both, each on its own stream (copies on one
H2D and one D2H stream, as Megatron's offload manager does), released by one event behind a GPU sleep
that covers the host's issue time. Times are each side's own start-to-end and the span over all
sides, median over iterations, max over ranks.
    a2a x     the all-to-all's time with the copies over its time alone; a2a +us is the difference,
              what the critical path pays per all-to-all
    copy %    the copies' rate with the all-to-all, as a share of their rate alone
    hidden    (a2a alone + copies alone - span) / min(both alone): the share of the shorter side hidden
Copies are pinned host memory (torch pin_memory) <-> device with copy_(non_blocking=True).
--host-numa local binds the process to the CPUs of its GPU's NUMA node before pinning, remote to
another node, none leaves the affinity alone.

Cases:
    micro   --a2a-mb x --copy-mb x --dirs (h2d, d2h, both: an H2D and a D2H of the size at once)
    train   one MoE layer of each --models per rank and micro-batch of --tokens tokens, EP over all
            ranks, under Megatron's fine-grained activation offloading of --offload-modules (each
            module's bf16 input goes to the host in forward and comes back ahead of its backward):
              fwd dispatch       dispatch A2A || D2H of the modules committed before it (attn_norm,
                                 qkv_linear, core_attn, attn_proj, mlp_norm)
              fwd dispatch fp8   the same with an FP8 dispatch (half the A2A bytes)
              fwd combine        combine A2A || D2H of the expert modules (expert_fc1, moe_act)
              bwd combine        combine's backward A2A || H2D reload of the expert modules
              bwd dispatch       dispatch's backward A2A || H2D reload of the modules before it
              1f1b               A2A || one micro-batch's expert D2H and another's expert H2D (EP A2A
                                 overlap of a forward and a backward micro-batch)
            A2A bytes are tokens x topk x hidden x 2 (balanced routing; the alltoall dispatcher sends
            one row per routed expert)

Communicators (--comm):
    world   the default process group's communicator
    group   dist.new_group over all ranks, as Megatron builds the EP group
    ce      a NCCL_CTA_POLICY_ZERO communicator whose buffers are registered as a symmetric window,
            which puts the all-to-all on the copy engines
    d2d     (micro) a device-local copy of the size in the all-to-all's place: HBM traffic only
    gemm    (micro) a bf16 GEMM in the all-to-all's place: compute only
--pg-init bound passes device_id to init_process_group (new_group then splits WORLD's communicator);
unbound leaves it out, as Megatron does (each group initializes its own communicator).

Orders (--orders) set which side the host enqueues first, which is what orders them on an SDMA engine
they share: ROCr puts a copy's wait for its stream dependencies into the engine's ring, so a copy
enqueued earlier holds the engine for everything enqueued behind it, however late its own inputs are
ready. copy enqueues the copies first and holds the all-to-all back --lead-us on the GPU (Megatron's
order: a module's offload is committed when the module ends and a reload ahead of its backward,
before the next A2A is enqueued); a2a is the reverse; together enqueues the all-to-all first and
releases both at once.

--path-check runs one all-to-all per communicator and size behind a "== path" line on rank 0 and
exits. With NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL RCCL then prints the algorithm it took:
"AlltoAll impl selected: algo CE-Scratch" (or a CE-registered path) puts the all-to-all on the SDMA
engines that hipMemcpyAsync uses too, "Direct" on CU kernels. AMD_LOG_LEVEL=3 shows the engine HIP
assigns to its copies ("Assigned SDMA engine ... mask=0x1").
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
COMMS = ("world", "group", "ce")
CONTROLS = ("d2d", "gemm")
ATTN_MODULES = ("attn_norm", "qkv_linear", "core_attn", "attn_proj", "mlp_norm")
EXPERT_MODULES = ("expert_fc1", "moe_act")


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


def offload_bytes(cfg, tokens, modules):
    """Bytes of each offloaded module's bf16 input per rank and micro-batch (balanced routing)."""
    h, rows = cfg["hidden_size"], tokens * cfg["num_topk"]
    heads = cfg["num_attention_heads"]
    elems = {
        "attn_norm": tokens * h,
        "qkv_linear": tokens * h,
        "core_attn": tokens * heads * (2 * cfg["head_dim_qk"] + cfg["head_dim_v"]),
        "attn_proj": tokens * heads * cfg["head_dim_v"],
        "mlp_norm": tokens * h,
        "expert_fc1": rows * h,
        "moe_act": rows * 2 * cfg["moe_intermediate_size"],
    }
    return {m: 2 * elems[m] for m in modules}


def train_points(models, tokens_list, modules):
    """(model, tokens, scenario, a2a bytes, h2d bytes, d2h bytes, default orders) per train scenario."""
    from config import MoEModelConfigs

    points = []
    for model in models:
        cfg = MoEModelConfigs[model]
        for tokens in tokens_list:
            a2a = tokens * cfg["num_topk"] * cfg["hidden_size"] * 2
            off = offload_bytes(cfg, tokens, modules)
            attn = sum(v for m, v in off.items() if m in ATTN_MODULES)
            expert = sum(v for m, v in off.items() if m in EXPERT_MODULES)
            for name, a, h2d, d2h in (
                ("fwd dispatch", a2a, 0, attn),
                ("fwd dispatch fp8", a2a // 2, 0, attn),
                ("fwd combine", a2a, 0, expert),
                ("bwd combine", a2a, expert, 0),
                ("bwd dispatch", a2a, attn, 0),
                ("1f1b", a2a, expert, expert),
            ):
                if h2d or d2h:
                    points.append((model, tokens, name, a, h2d, d2h))
    return points


def measure(env, sides):
    """``sides``: (key, fn, stream, delay_us), enqueued in this order and released together by one
    event after a GPU sleep that covers the host's issue time, each held back by its delay on its
    stream. Returns each side's start-to-end and ``span``, in us."""
    main = torch.cuda.current_stream()
    samples = []
    for it in range(env.args.warmup + env.args.iters):
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        start = torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(env.launch_sleep)
        start.record(main)
        marks = []
        for _, fn, stream, delay_us in sides:
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            stream.wait_event(start)
            with torch.cuda.stream(stream):
                if delay_us:
                    torch.cuda._sleep(int(delay_us * env.cycles_per_us))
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
    p.add_argument("--cases", nargs="+", default=["train"], choices=("micro", "train"))
    p.add_argument("--comm", default="world,group,ce", help=f"of {COMMS + CONTROLS}")
    p.add_argument("--pg-init", default="bound", choices=("bound", "unbound"))
    p.add_argument("--orders", default="copy,a2a,together")
    p.add_argument("--lead-us", type=float, default=20.0)
    p.add_argument("--a2a-mb", default="32,128,256", help="micro: per-rank all-to-all send buffer, MiB")
    p.add_argument("--copy-mb", default="16,64,256", help="micro: per-direction copy, MiB")
    p.add_argument("--dirs", default="h2d,d2h,both", help="micro")
    p.add_argument("--models", default="DeepSeek-V3,Kimi-K2", help="train: MoEModelConfigs keys")
    p.add_argument("--tokens", default="2048,4096", help="train: tokens per rank and micro-batch")
    p.add_argument(
        "--offload-modules",
        default="core_attn,attn_proj,expert_fc1",
        help=f"train: of {ATTN_MODULES + EXPERT_MODULES}",
    )
    p.add_argument("--host-numa", default="local", choices=("local", "remote", "none"))
    p.add_argument("--path-check", action="store_true")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--launch-sleep-us", type=float, default=300.0)
    p.add_argument("--out", default="")
    args = p.parse_args()

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    bus, gpu_node, bound = bind(args.host_numa)
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl", device_id=device if args.pg_init == "bound" else None)
    rank, world = dist.get_rank(), dist.get_world_size()
    comms, orders = args.comm.split(","), args.orders.split(",")
    modules = args.offload_modules.split(",")

    # every point: (case, label, a2a bytes, h2d bytes, d2h bytes, extra row fields)
    points = []
    if "micro" in args.cases:
        for amb in map(int, args.a2a_mb.split(",")):
            for d in args.dirs.split(","):
                for cmb in map(int, args.copy_mb.split(",")):
                    h2d = cmb * MB if d in ("h2d", "both") else 0
                    d2h = cmb * MB if d in ("d2h", "both") else 0
                    points.append(("micro", f"{d} {cmb}MiB", amb * MB, h2d, d2h, {"dir": d, "copy_mb": cmb}))
    if "train" in args.cases:
        for model, tokens, name, a, h2d, d2h in train_points(
            args.models.split(","), [int(t) for t in args.tokens.split(",")], modules
        ):
            label = f"{model} T={tokens} {name}"
            points.append(("train", label, a, h2d, d2h, {"model": model, "tokens": tokens, "scenario": name}))

    env = SimpleNamespace(args=args, cycles_per_us=sleep_cycles_per_us())
    env.launch_sleep = int(args.launch_sleep_us * env.cycles_per_us)
    comm_stream = torch.cuda.Stream()
    h2d_stream, d2h_stream = torch.cuda.Stream(), torch.cuda.Stream()

    top = max(a for _, _, a, *_ in points)
    groups, bufs = {}, {}
    for c in comms:  # collective: every rank builds the communicators and windows in the same order
        if c in CONTROLS:
            continue
        if c == "world":
            groups[c] = dist.group.WORLD
        elif c == "group":
            groups[c] = dist.new_group(backend="nccl")
        else:
            opts = dist.ProcessGroupNCCL.Options()
            opts.config.cta_policy = NCCL_CTA_POLICY_ZERO
            groups[c] = dist.new_group(backend="nccl", pg_options=opts)
            send, recv = Window(groups[c], top).raw, Window(groups[c], top).raw
            send.zero_()
            bufs[c] = (send, recv)
            continue
        bufs[c] = (
            torch.zeros(top, dtype=torch.uint8, device="cuda"),
            torch.empty(top, dtype=torch.uint8, device="cuda"),
        )
    d2d_src = d2d_dst = None
    gemm_ops = {}
    if "d2d" in comms:
        d2d_src = torch.ones(top, dtype=torch.uint8, device="cuda")
        d2d_dst = torch.empty(top, dtype=torch.uint8, device="cuda")

    def a2a_fn(c, nbytes):
        if c == "d2d":
            return lambda: d2d_dst[:nbytes].copy_(d2d_src[:nbytes])
        if c == "gemm":
            if nbytes not in gemm_ops:  # cube edge grows with the size it stands in for
                n = 4096 if nbytes <= 32 * MB else 6144 if nbytes <= 128 * MB else 8192
                gemm_ops[nbytes] = [torch.randn(n, n, device="cuda").bfloat16() for _ in range(2)]
            a, b = gemm_ops[nbytes]
            return lambda: torch.mm(a, b)
        send, recv = bufs[c]
        inp, out, g = send[:nbytes].view(torch.bfloat16), recv[:nbytes].view(torch.bfloat16), groups[c]
        return lambda: dist.all_to_all_single(out, inp, group=g)

    if args.path_check:
        for c in comms:
            if c in CONTROLS:
                continue
            for nbytes in sorted({a for _, _, a, *_ in points}):
                if rank == 0:
                    print(f"== path: comm={c} pg_init={args.pg_init} a2a={nbytes / MB:.0f}MiB", flush=True)
                dist.barrier(device_ids=[device.index])
                a2a_fn(c, nbytes)()
                torch.cuda.synchronize()
                dist.barrier(device_ids=[device.index])
        dist.destroy_process_group()
        return

    ctop = max(max(h, d) for _, _, _, h, d, _ in points)
    host_src = torch.ones(ctop, dtype=torch.uint8).pin_memory()
    host_dst = torch.empty(ctop, dtype=torch.uint8).pin_memory()
    dev_dst = torch.empty(ctop, dtype=torch.uint8, device="cuda")
    dev_src = torch.ones(ctop, dtype=torch.uint8, device="cuda")

    def copy_sides(h2d, d2h, delay_us=0.0):
        sides = []
        if h2d:
            sides.append(
                ("h2d", lambda: dev_dst[:h2d].copy_(host_src[:h2d], non_blocking=True), h2d_stream, delay_us)
            )
        if d2h:
            sides.append(
                ("d2h", lambda: host_dst[:d2h].copy_(dev_src[:d2h], non_blocking=True), d2h_stream, delay_us)
            )
        return sides

    meta = {
        "world": world,
        "pg_init": args.pg_init,
        "numa": args.host_numa,
        "gpu_numa_node": gpu_node,
        "bound_node": bound,
        "pci_bus": bus,
        "offload_modules": args.offload_modules,
        **{k: v for k, v in os.environ.items() if k.startswith(("GPU_", "HSA_", "NCCL_", "RCCL_"))},
    }
    if rank == 0:
        print(
            f"world {world}, pg-init {args.pg_init}, host NUMA {args.host_numa}, offload {modules}",
            flush=True,
        )
        print(
            f"{'point':38s} {'comm':5s} {'order':8s} {'a2a':>8s} {'alone':>8s} {'copy':>11s} {'alone':>8s} "
            f"{'a2a x':>6s} {'a2a +us':>8s} {'copy %':>6s} {'hidden':>6s}",
            flush=True,
        )

    rows, a2a_alone, copy_alone = [], {}, {}
    for case, label, a, h2d, d2h, extra in points:
        if (h2d, d2h) not in copy_alone:
            copy_alone[h2d, d2h] = measure(env, copy_sides(h2d, d2h))
        tc = copy_alone[h2d, d2h]["span"]
        for c in comms:
            if (c, a) not in a2a_alone:
                a2a_alone[c, a] = measure(env, [("a2a", a2a_fn(c, a), comm_stream, 0.0)])["a2a"]
            ta = a2a_alone[c, a]
            for order in orders:
                if order == "copy":
                    sides = copy_sides(h2d, d2h) + [("a2a", a2a_fn(c, a), comm_stream, args.lead_us)]
                else:
                    lead = args.lead_us if order == "a2a" else 0.0
                    sides = [("a2a", a2a_fn(c, a), comm_stream, 0.0)] + copy_sides(h2d, d2h, lead)
                ov = measure(env, sides)
                tc_ov = max(ov[k] for k in ("h2d", "d2h") if k in ov)
                row = {
                    **meta,
                    **extra,
                    "case": case,
                    "point": label,
                    "comm": c,
                    "order": order,
                    "a2a_bytes": a,
                    "h2d_bytes": h2d,
                    "d2h_bytes": d2h,
                    "a2a_us": ta,
                    "copy_us": tc,
                    "a2a_ov_us": ov["a2a"],
                    "copy_ov_us": tc_ov,
                    "span_us": ov["span"],
                    "a2a_slow": ov["a2a"] / ta,
                    "a2a_delay_us": ov["a2a"] - ta,
                    "copy_rate": tc / tc_ov,
                    "hidden": (ta + tc - ov["span"]) / min(ta, tc),
                    "copy_gbps": (h2d + d2h) / tc / 1e3,
                    **{f"alone_{k}_us": v for k, v in copy_alone[h2d, d2h].items()},
                    **{f"ov_{k}_us": v for k, v in ov.items()},
                }
                rows.append(row)
                if rank == 0:
                    copy = f"{(h2d + d2h) / MB:.0f}MiB {'H2D' * bool(h2d)}{'+' * bool(h2d and d2h)}{'D2H' * bool(d2h)}"
                    print(
                        f"{label:38s} {c:5s} {order:8s} {a / MB:5.0f}MiB {ta:8.0f} {copy:>11s} {tc:8.0f} "
                        f"{row['a2a_slow']:6.2f} {row['a2a_delay_us']:8.0f} {100 * row['copy_rate']:5.0f}% "
                        f"{100 * row['hidden']:5.0f}%",
                        flush=True,
                    )
    if rank == 0 and args.out:
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    dist.barrier(device_ids=[device.index])
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
