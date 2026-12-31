###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One rank of the correctness test of all_gather_gemm/generic/bf16_pipeline_torch (started by torchrun from
test_correctness.py, one process per GPU):

    torchrun --standalone --nproc_per_node 2 tests/_worker.py [--quick] [--stress]

Every call is compared with a reference built from torch.distributed.all_gather_into_tensor and an fp32 torch.matmul
of the same bf16 / fp16 inputs; ``a_out`` must equal the gathered ``a`` bit for bit. Also: the calls the entry must
refuse (ValueError, nothing enqueued), back-to-back calls with fresh data on one context, two contexts used in turn,
and the release. ``--stress``: many back-to-back calls while the last rank's GPU also runs a long matmul on another
stream, which makes the ranks drift apart."""

import argparse
import os
import sys

import torch
import torch.distributed as dist

from primus_turbo.kernels.fused_collective_gemm.all_gather_gemm.generic.bf16_pipeline_torch.src import entry

FAILED = []


def say(*args):
    if dist.get_rank() == 0:
        print(*args, flush=True)


def check(name, ok, detail=""):
    flags = [None] * dist.get_world_size()
    dist.all_gather_object(flags, (bool(ok), detail))
    bad = [(r, d) for r, (o, d) in enumerate(flags) if not o]
    if bad:
        FAILED.append(name)
    say(f"{'PASS' if not bad else 'FAIL'} {name}" + (f" {bad}" if bad else ""))


def inputs(m, n, k, layout, dtype, seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed * 1000 + dist.get_rank())
    a = torch.randn(m, k, generator=g, device="cuda").to(dtype)
    g.manual_seed(seed * 1000 + 999)  # b is the same on every rank
    b = torch.randn((n, k) if layout == "NT" else (k, n), generator=g, device="cuda").to(dtype)
    return a, b


def reference(a, b, layout):
    R = dist.get_world_size()
    full = torch.empty(R * a.shape[0], a.shape[1], dtype=a.dtype, device="cuda")
    dist.all_gather_into_tensor(full, a.contiguous())
    ref = full.float() @ (b.float().T if layout == "NT" else b.float())
    return full, ref


def close(out, ref):
    """Elementwise against the fp32 product: the rounding of out (half an ulp) and some slack for the order of the
    sum, relative to the magnitude of the row."""
    eps = 2.0**-8 if out.dtype == torch.bfloat16 else 2.0**-11
    err = (out.float() - ref).abs()
    bound = eps * ref.abs() + 4 * eps * ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-30) / 64
    return bool((err <= bound).all()), f"max err {err.max().item():.3g}, max |ref| {ref.abs().max().item():.3g}"


def one(ctx, m, n, k, layout="NT", dtype=torch.bfloat16, num_splits=2, sdma=False, with_a_out=False, seed=0, b=None):
    R = dist.get_world_size()
    a, b0 = inputs(m, n, k, layout, dtype, seed)
    b = b0 if b is None else b
    out = torch.full((R * m, n), float("nan"), dtype=dtype, device="cuda")
    a_out = torch.full((R * m, k), float("nan"), dtype=dtype, device="cuda") if with_a_out else None
    entry.run(ctx, a, b, out, layout=layout, num_splits=num_splits, sdma=sdma, a_out=a_out)
    full, ref = reference(a, b, layout)
    ok, detail = close(out, ref)
    if with_a_out:
        same = torch.equal(a_out, full)
        ok, detail = ok and same, detail + ("" if same else ", a_out differs from the gathered a")
    return ok, detail


def refusals(ctx):
    R = dist.get_world_size()
    bf = torch.bfloat16
    a = torch.randn(8, 64, device="cuda", dtype=bf)
    b = torch.randn(32, 64, device="cuda", dtype=bf)
    out = torch.empty(R * 8, 32, device="cuda", dtype=bf)
    wide = torch.randn(8, 128, device="cuda", dtype=bf)
    cases = {
        "layout TN": dict(layout="TN"),
        "num_splits 0": dict(num_splits=0),
        "num_splits 9": dict(num_splits=9),
        "m not a multiple of num_splits": dict(num_splits=3),
        "sdma not a bool": dict(sdma=1),
        "fp32": dict(a=a.float(), b=b.float(), out=out.float()),
        "mixed dtypes": dict(b=b.half()),
        "a not contiguous": dict(a=wide[:, ::2]),
        "out not contiguous": dict(out=torch.empty(32, R * 8, device="cuda", dtype=bf).T),
        "out of another shape": dict(out=torch.empty(R * 8, 31, device="cuda", dtype=bf)),
        "b of another k": dict(b=torch.randn(32, 63, device="cuda", dtype=bf)),
        "b stride 0": dict(b=torch.randn(1, 64, device="cuda", dtype=bf).expand(32, 64)),
        "a 3-D": dict(a=a.view(2, 4, 64)),
        "a on the CPU": dict(a=a.cpu()),
        "a_out of another shape": dict(a_out=torch.empty(R * 8, 63, device="cuda", dtype=bf)),
        "not a context": dict(ctx=object()),
    }
    for name, change in cases.items():
        args = dict(ctx=ctx, a=a, b=b, out=out)
        args.update(change)
        call = {key: args.pop(key) for key in ("ctx", "a", "b", "out")}
        try:
            entry.run(call["ctx"], call["a"], call["b"], call["out"], **args)
            check(f"refuses {name}", False, "taken")
        except ValueError:
            check(f"refuses {name}", True)
    torch.cuda.synchronize()


def stress(ctx, calls):
    """Back-to-back calls, fresh data each, while the last rank's GPU is also busy on another stream."""
    R, rank = dist.get_world_size(), dist.get_rank()
    side = torch.cuda.Stream(priority=-1)
    x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    bad = []
    outs = []
    for i in range(calls):
        if rank == R - 1:
            with torch.cuda.stream(side):
                for _ in range(2):
                    x = (x @ x).clamp_(-1, 1)
        a, b = inputs(512, 1024, 4096, "NT", torch.bfloat16, seed=1000 + i)
        out = torch.empty(R * 512, 1024, dtype=torch.bfloat16, device="cuda")
        entry.run(ctx, a, b, out, num_splits=4, sdma=i % 2 == 1)
        outs.append((a, b, out))
    for i, (a, b, out) in enumerate(outs):
        _, ref = reference(a, b, "NT")
        ok, detail = close(out, ref)
        if not ok:
            bad.append((i, detail))
    torch.cuda.synchronize()
    return not bad, str(bad[:4])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--stress", type=int, default=0)
    args = parser.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    group = dist.group.WORLD
    R = dist.get_world_size()
    say(f"all_gather_gemm/generic/bf16_pipeline_torch on {R} x {torch.cuda.get_device_properties(local).gcnArchName}")

    ctx = entry.context(group)
    cases = [
        dict(m=256, n=512, k=1024),
        dict(m=2, n=1, k=1),  # the low ends
        dict(m=6, n=777, k=129),  # nothing a multiple of anything
        dict(m=6, n=777, k=129, layout="NN", num_splits=3),
        dict(m=8, n=64, k=32, num_splits=1),
        dict(m=8, n=64, k=32, num_splits=4),
        dict(m=8, n=64, k=32, num_splits=8),
        dict(m=256, n=512, k=1024, dtype=torch.float16),
        dict(m=256, n=512, k=1024, layout="NN", dtype=torch.float16),
        dict(m=256, n=512, k=1024, with_a_out=True),
        dict(m=6, n=777, k=129, layout="NN", with_a_out=True),
        dict(m=1024, n=2048, k=1024, sdma=True),
        dict(m=1024, n=2048, k=1024, sdma=True, with_a_out=True),
    ]
    if not args.quick:
        cases += [
            dict(m=8192, n=1, k=1),  # the high ends
            dict(m=2, n=57344, k=1),
            dict(m=2, n=1, k=16384),
            dict(m=8192, n=57344, k=16384, num_splits=4),
        ]
        cases += [dict(m=8192 // R, n=n, k=8192, num_splits=4) for n in (10240, 57344, 8192, 28672)]  # main's Llama-3 70B
    for i, case in enumerate(cases):
        ok, detail = one(ctx, seed=i, **case)
        check(f"{case}", ok, detail)

    # b with positive strides that is not contiguous (a slice of a wider weight)
    wide = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16)
    dist.broadcast(wide, 0)
    ok, detail = one(ctx, 256, 512, 1024, b=wide[:, :1024])
    check("b a slice of a wider tensor", ok, detail)

    refusals(ctx)

    # many calls on one context, shapes alternating, fresh data each
    results = []
    for i in range(12):
        m, n, k = ((128, 256, 512), (64, 384, 256), (6, 777, 129))[i % 3]
        results.append(one(ctx, m, n, k, seed=100 + i, num_splits=2))
    check("12 calls in a row on one context", all(ok for ok, _ in results), str([d for ok, d in results if not ok][:2]))

    # two contexts in turn, then each released
    ctx2 = entry.context(group, comm_streams=1, gemm_streams=2)
    r1 = one(ctx2, 1024, 1024, 1024, seed=200)
    r2 = one(ctx, 1024, 1024, 1024, seed=201)
    r3 = one(ctx2, 6, 777, 129, seed=202, with_a_out=True)
    check("two contexts in turn (the second with 1 comm and 2 gemm streams)", r1[0] and r2[0] and r3[0], f"{r1} {r2} {r3}")
    ctx2.release()
    try:
        entry.run(ctx2, *inputs(8, 8, 8, "NT", torch.bfloat16, 0), torch.empty(R * 8, 8, dtype=torch.bfloat16, device="cuda"))
        check("refuses a released context", False, "taken")
    except ValueError:
        check("refuses a released context", True)
    if args.stress:
        ok, detail = stress(ctx, args.stress)
        check(f"stress: {args.stress} calls in a row, the last rank's GPU busy beside them", ok, detail)
    ctx.release()
    ctx.release()  # a second release does nothing
    dist.barrier()
    say("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
    dist.destroy_process_group()
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
