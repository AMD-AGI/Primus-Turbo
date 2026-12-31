###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One rank of the correctness test of gemm_reduce_scatter/generic/bf16_scatter_triton (started by torchrun from
test_correctness.py, one process per GPU):

    torchrun --standalone --nproc_per_node 2 tests/_worker.py [--quick]

Every call is compared with a reference built from an fp32 torch.matmul of the same bf16 / fp16 inputs and
torch.distributed.reduce_scatter_tensor. The partial products are rounded to the dtype before they are summed (as the
kernel's are), so the bound is the dtype's epsilon relative to the sum and to the partials of the row. Also: the calls
the entry must refuse (ValueError, nothing enqueued), back-to-back calls with fresh data on one context, two contexts
used in turn, and the release."""

import argparse
import os
import sys

import torch
import torch.distributed as dist

from primus_turbo.kernels.fused_collective_gemm.gemm_reduce_scatter.generic.bf16_scatter_triton.src import (
    entry,
)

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
    R = dist.get_world_size()
    g = torch.Generator(device="cuda")
    g.manual_seed(seed * 1000 + dist.get_rank())
    a = torch.randn(R * m, k, generator=g, device="cuda").to(dtype)
    b = torch.randn((n, k) if layout == "NT" else (k, n), generator=g, device="cuda").to(dtype)  # differs per rank
    return a, b


def reference(a, b, layout, reduce_op):
    R = dist.get_world_size()
    partial = a.float() @ (b.float().T if layout == "NT" else b.float())
    ref = torch.empty(a.shape[0] // R, partial.shape[1], device="cuda")
    dist.reduce_scatter_tensor(ref, partial)
    scale = torch.empty_like(ref)  # the largest partial of each row, over the ranks
    dist.reduce_scatter_tensor(scale, partial.abs().amax(dim=1, keepdim=True).expand_as(partial).contiguous(),
                               op=dist.ReduceOp.MAX)
    if reduce_op == "avg":
        ref, scale = ref / R, scale / R
    return ref, scale


def close(out, ref, scale):
    R = dist.get_world_size()
    eps = 2.0**-8 if out.dtype == torch.bfloat16 else 2.0**-11
    err = (out.float() - ref).abs()
    bound = eps * ref.abs() + R * eps * scale + 1e-30
    return bool((err <= bound).all()), f"max err {err.max().item():.3g}, max |ref| {ref.abs().max().item():.3g}"


def one(ctx, m, n, k, layout="NT", dtype=torch.bfloat16, reduce_op="sum", seed=0, a=None, b=None, **options):
    R = dist.get_world_size()
    a0, b0 = inputs(m, n, k, layout, dtype, seed)
    a = a0 if a is None else a
    b = b0 if b is None else b
    out = torch.full((m, n), float("nan"), dtype=dtype, device="cuda")
    entry.run(ctx, a, b, out, layout=layout, reduce_op=reduce_op, **options)
    ref, scale = reference(a, b, layout, reduce_op)
    return close(out, ref, scale)


def refusals(ctx, options):
    R = dist.get_world_size()
    bf = torch.bfloat16
    m = options["m"]
    a = torch.randn(R * m, 256, device="cuda", dtype=bf)
    b = torch.randn(256, 256, device="cuda", dtype=bf)
    out = torch.empty(m, 256, device="cuda", dtype=bf)
    cases = {
        "layout TN": dict(layout="TN"),
        "reduce_op max": dict(reduce_op="max"),
        "fp32": dict(a=a.float(), b=b.float(), out=out.float()),
        "mixed dtypes": dict(b=b.half()),
        "out not contiguous": dict(out=torch.empty(256, m, device="cuda", dtype=bf).T),
        "out of another shape": dict(out=torch.empty(m, 255, device="cuda", dtype=bf)),
        "rows not a multiple of the ranks": dict(a=a[: R * m - 1]),
        "b of another k": dict(b=torch.randn(256, 255, device="cuda", dtype=bf)),
        "b stride 0": dict(b=torch.randn(1, 256, device="cuda", dtype=bf).expand(256, 256)),
        "a 3-D": dict(a=a.view(R, m, 256)),
        "a on the CPU": dict(a=a.cpu()),
        "not a context": dict(ctx=object()),
    }
    cases.update(options.get("extra", {}))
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    group = dist.group.WORLD
    R = dist.get_world_size()
    say(f"gemm_reduce_scatter/generic/bf16_scatter_triton on {R} x {torch.cuda.get_device_properties(local).gcnArchName}")

    ctx = entry.context(group)
    cases = [
        dict(m=1024, n=256, k=256),  # the low ends
        dict(m=1024, n=512, k=768, layout="NN"),
        dict(m=1024, n=256, k=256, reduce_op="avg"),
        dict(m=2048, n=768, k=512, dtype=torch.float16),
        dict(m=2048, n=768, k=512, layout="NN", dtype=torch.float16, reduce_op="avg"),
        dict(m=3072, n=1280, k=1792),
    ]
    if not args.quick:
        cases += [
            dict(m=16384, n=256, k=256),  # the high ends
            dict(m=1024, n=32768, k=256),
            dict(m=1024, n=256, k=32768),
            dict(m=16384, n=8192, k=8192),
        ]
        # main's Llama-3 70B: [batch * 8192, K / R] @ [K / R, 8192], scattered over the rows
        cases += [dict(m=bs * 8192 // R, n=8192, k=K // R, layout="NN") for K in (8192, 28672) for bs in (1, 4)]
    for i, case in enumerate(cases):
        ok, detail = one(ctx, seed=i, **case)
        check(f"{case}", ok, detail)

    # b with positive strides that is not contiguous (a slice of a wider weight)
    wb = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16)
    ok, detail = one(ctx, 1024, 512, 1024, b=wb[:, :1024])
    check("b a slice of a wider tensor", ok, detail)

    wa = torch.randn(R * 1024, 512, device="cuda", dtype=torch.bfloat16)
    refusals(ctx, dict(m=1024, extra={
        "m not a multiple of 1024 (256)": dict(a=wa[: R * 256, :256], out=torch.empty(256, 256, device="cuda", dtype=torch.bfloat16)),
        "m not a multiple of 1024 (768)": dict(a=wa[: R * 768, :256], out=torch.empty(768, 256, device="cuda", dtype=torch.bfloat16)),
        "n not a multiple of 256": dict(b=torch.randn(255, 256, device="cuda", dtype=torch.bfloat16), out=torch.empty(1024, 255, device="cuda", dtype=torch.bfloat16)),
        "k not a multiple of 256": dict(a=torch.randn(R * 1024, 384, device="cuda", dtype=torch.bfloat16), b=torch.randn(256, 384, device="cuda", dtype=torch.bfloat16)),
        "a not contiguous": dict(a=wa[:, :256]),
    }))

    results = []
    for i in range(12):
        m, n, k = ((1024, 256, 512), (2048, 512, 256), (1024, 768, 1024))[i % 3]
        results.append(one(ctx, m, n, k, seed=100 + i))
    check("12 calls in a row on one context", all(ok for ok, _ in results), str([d for ok, d in results if not ok][:2]))

    ctx2 = entry.context(group)
    r1 = one(ctx2, 1024, 1024, 1024, seed=200)
    r2 = one(ctx, 1024, 1024, 1024, seed=201)
    r3 = one(ctx2, 2048, 256, 512, seed=202)
    check("two contexts in turn", r1[0] and r2[0] and r3[0], f"{r1} {r2} {r3}")
    ctx2.release()
    try:
        entry.run(ctx2, *inputs(1024, 256, 256, "NT", torch.bfloat16, 0), torch.empty(1024, 256, dtype=torch.bfloat16, device="cuda"))
        check("refuses a released context", False, "taken")
    except ValueError:
        check("refuses a released context", True)
    ctx.release()
    ctx.release()
    dist.barrier()
    say("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
    dist.destroy_process_group()
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
