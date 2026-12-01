"""mori smoke test on MI455X (gfx1250), using the released wheel as shipped (no source changes).

torchrun --nproc_per_node 4 mori_smoke.py STAGE [--mb MB] [--jsonl FILE]
  env      versions, detected arch, and whether mori.ccl / mori.cco import
  ag       mori.ccl.AllgatherSdma (shmem + SDMA): correctness vs RCCL all_gather, then sync / async latency
  gemm_ag  MORI-FUSED GemmAgOp (cco SDMA, FlyDSL bf16 GEMM): self_test(), one call vs torch matmul + all_gather

Needs MORI_ENABLE_SDMA=1. Each stage prints one JSON line per result on rank 0; errors are reported, not raised.
"""

import argparse
import faulthandler
import json
import os
import statistics
import traceback

import torch
import torch.distributed as dist

faulthandler.enable()

p = argparse.ArgumentParser()
p.add_argument("stage", choices=("env", "ag", "gemm_ag"))
p.add_argument("--mb", type=int, nargs="+", default=[64, 256], help="AllGather output size")
p.add_argument("--iters", type=int, default=20)
p.add_argument("--bootstrap", choices=("gloo", "nccl"), default="gloo", help="process group mori's bootstrap rides on")
p.add_argument("--jsonl")
args = p.parse_args()

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dev = torch.device("cuda", torch.cuda.current_device())
dist.init_process_group("nccl", device_id=dev)
boot = dist.new_group(backend="gloo") if args.bootstrap == "gloo" else dist.group.WORLD


def log(**kw):
    kw = {"stage": args.stage, **kw}
    if rank == 0:
        print(json.dumps(kw), flush=True)
        if args.jsonl:
            with open(args.jsonl, "a") as f:
                f.write(json.dumps(kw) + "\n")


def all_ok(ok):
    t = torch.tensor([int(bool(ok))], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def timed(fn):
    """Median over iters of the slowest rank's event time, µs."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(args.iters):
        dist.barrier()
        torch.cuda.synchronize()
        s.record()
        fn()
        e.record()
        e.synchronize()
        t = torch.tensor([s.elapsed_time(e) * 1e3], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        ts.append(t.item())
    return statistics.median(ts)


def guarded(what, fn):
    try:
        return fn()
    except Exception as exc:  # report and keep going: the point is to learn what works
        log(what=what, error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-1500:])
        return None


def stage_env():
    import subprocess

    import mori
    from mori.jit.config import detect_gpu_arch

    agents = subprocess.run(["rocm_agent_enumerator"], capture_output=True, text=True).stdout.split()
    log(
        mori=mori.__version__,
        torch=torch.__version__,
        hip=torch.version.hip,
        arch=detect_gpu_arch(os.environ.get("ROCM_PATH", "/opt/rocm")),
        agents=sorted(set(agents)),
        cus=torch.cuda.get_device_properties(dev).multi_processor_count,
    )
    for mod in ("mori.ccl", "mori.cco", "mori.shmem"):
        guarded(f"import {mod}", lambda mod=mod: (__import__(mod), log(what=f"import {mod}", ok=True)))
    import mori.ccl
    from mori import cpp

    log(what="mori.ccl exports", names=sorted(getattr(mori.ccl, "__all__", [])))
    log(what="mori.cpp collective bindings", names=sorted(n for n in dir(cpp) if "Sdma" in n or "AllGather" in n))
    guarded("import mori.ccl.collective", lambda: (__import__("mori.ccl.collective"), log(what="import mori.ccl.collective", ok=True)))


def stage_ag():
    from mori import shmem

    torch._C._distributed_c10d._register_process_group("mori", boot)
    shmem.shmem_torch_process_group_init("mori")
    log(what="shmem init", ok=True, bootstrap=args.bootstrap)
    # mori.ccl's __init__ also re-exports AllGatherIntoTensor, which this wheel lacks, and then hides everything
    from mori.ccl.collective import AllgatherSdma

    stream = torch.cuda.current_stream()
    for mb in args.mb:
        per = mb * 2**20 // world
        n = per // 2
        inp = torch.randn(n, dtype=torch.bfloat16, device=dev)
        out = torch.zeros(n * world, dtype=torch.bfloat16, device=dev)
        ref = torch.empty_like(out)
        op = AllgatherSdma(rank, world, input_buffer_size=per, output_buffer_size=per * world)
        op(inp, out, n, stream=stream)
        torch.cuda.synchronize()
        dist.all_gather_into_tensor(ref, inp)
        torch.cuda.synchronize()
        ok = all_ok(torch.equal(out, ref))
        row = {"what": "AllgatherSdma", "size_mb": mb, "correct": ok}
        row["mori_sync_us"] = timed(lambda: op(inp, out, n, stream=stream))
        row["mori_async_us"] = timed(lambda: (op.start_async(inp, out, n, stream=stream), op.wait_async(stream=stream)))
        row["rccl_us"] = timed(lambda: dist.all_gather_into_tensor(ref, inp))
        out.zero_()
        op.start_async(inp, out, n, stream=stream)
        op.wait_async(stream=stream)
        torch.cuda.synchronize()
        row["async_correct"] = all_ok(torch.equal(out, ref))
        log(**row)
        del op


def stage_gemm_ag():
    from mori.cco import Communicator, UniqueId

    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0, group=boot)
    comm = Communicator.init(world, rank, UniqueId.from_bytes(uid[0]))
    log(what="cco communicator", ok=True, bootstrap=args.bootstrap)
    from mori.ops.gemm_ag import GemmAgOp

    n = k = 4096
    m = 2048
    op = GemmAgOp(comm, n=n, k=k, m_max=m, in_dtype="bf16", out_dtype="bf16")
    log(what="GemmAgOp init", ok=True, sdma_queues=op.dev_comm.sdma_num_queue)
    op.self_test()
    log(what="GemmAgOp self_test", ok=True)
    torch.manual_seed(0)
    b = torch.randn(n, k, dtype=torch.bfloat16, device=dev) / k**0.5
    torch.manual_seed(1 + rank)
    a = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
    c = op(a, b)
    torch.cuda.synchronize()
    local = a @ b.T
    ref = torch.empty(world * m, n, dtype=torch.bfloat16, device=dev)
    dist.all_gather_into_tensor(ref, local)
    err = ((c.float() - ref.float()).norm() / ref.float().norm()).item()
    row = {"what": "GemmAgOp call", "M": m, "N": n, "K": k, "rel_err": err, "correct": all_ok(err < 1e-2)}
    row["fused_us"] = timed(lambda: op(a, b))
    row["serial_us"] = timed(lambda: dist.all_gather_into_tensor(ref, a @ b.T))
    log(**row)


guarded(args.stage, {"env": stage_env, "ag": stage_ag, "gemm_ag": stage_gemm_ag}[args.stage])
dist.barrier()
dist.destroy_process_group()
