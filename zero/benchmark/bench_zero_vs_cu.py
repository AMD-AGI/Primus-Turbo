###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* collective GEMMs (SDMA copies the GPU posts itself, HIP GEMM) on every op of the gfx950 CU
fused collective GEMMs (benchmark/ops/training/bench_{ag_gemm,gemm_rs,a2a_gemm,gemm_a2a}.py, the copies on
compute units), Ulysses over the group, one JSON line per (op, model) to compare with theirs.

    ag_gemm  fwd latent up-proj   MLA: zero_ag_gemm_group of q (K = cq) and kv (K = ckv): both gathers
                                  first (kv, the smaller, first), then the two GEMMs
    gemm_rs  bwd dgrad            MLA: zero_gemm_rs_group of d_q_latent and d_kv_latent
             bwd dgrad + wgrad    the same with d_w_q and d_w_kv in the op (wgrads=)
    a2a_gemm fwd o_proj (+res)    zero_a2a_gemm (no residual)
             bwd QKV (+dW)        zero_a2a_gemm with dW_qkv = A^T @ x in the op
    gemm_a2a fwd QKV              zero_gemm_a2a
             bwd o_proj (+dW)     zero_gemm_a2a with dW_o = dY^T @ O in the op

The wgrads run on the Zero* wgrad kernel (token-major operands as in training): zero_gemm_wgrad (split over
K) alone and in gemm_rs / gemm_a2a, in the same launch as the GEMM in zero_a2a_gemm.

Fields (us, the launch queued behind a GPU sleep, median of iterations, max over ranks): ``zero`` the op
(its wgrad in it), ``zgemm`` the GEMM part of the op's own kernels (``parts="gemm"``: no waiting, no copies,
the wgrad included), ``zcomm`` the copies alone (``parts="comm"``), ``wgrad`` the wgrads alone, ``hgemm``
the op's GEMMs as plain HIP GEMMs (``zero_gemm``) on unsplit operands plus the wgrads.

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 zero/benchmark/bench_zero_vs_cu.py [--seq 32768]
"""

import argparse
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist

from primus_turbo.zero.collective_gemm import (
    zero_a2a_gemm,
    zero_ag_gemm,
    zero_ag_gemm_group,
    zero_gemm,
    zero_gemm_a2a,
    zero_gemm_rs,
    zero_gemm_rs_group,
    zero_gemm_wgrad,
)

DSV3 = dict(heads=128, cq=1536, ckv=512, dn=128, dr=64, dv=128)
MLA = {"deepseek-v3": DSV3, "kimi-k2": dict(DSV3, heads=64)}
ULYSSES = {
    "llama3.1-8b": dict(hidden=4096, hq=32, hkv=8, d=128),
    "llama3.1-70b": dict(hidden=8192, hq=64, hkv=8, d=128),
    "qwen3-30b-a3b": dict(hidden=2048, hq=32, hkv=4, d=128),
    "qwen3-235b-a22b": dict(hidden=4096, hq=64, hkv=4, d=128),
    "glm-4.7": dict(hidden=5120, hq=96, hkv=8, d=128),
    "minimax-m2.5": dict(hidden=3072, hq=48, hkv=8, d=128),
    "deepseek-v3": dict(hidden=7168, hq=128, hkv=0, d=128),
}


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


def rnd(*shape):
    return (torch.randn(*shape, device="cuda") * 0.02).bfloat16()


def bf16(*shape):
    return torch.empty(*shape, dtype=torch.bfloat16, device="cuda")


def gemm_fn(M, N, K):
    """A plain HIP GEMM c [M, N] = a [M, K] @ b [N, K]^T."""
    a, b, c = rnd(M, K), rnd(N, K), bf16(M, N)
    return lambda: zero_gemm(a, b, out=c)


def wgrad_fn(wa, wb, dw):
    """The wgrad dw = wa^T @ wb alone on the HIP GEMM (zero_gemm_wgrad, token-major operands)."""
    return lambda: zero_gemm_wgrad(wa, wb, out=dw)


def measure(group, ops, wgrads, hgemms):
    """ops: parts -> None callables (their wgrad in the op) run back to back; wgrads: the same wgrads
    alone; hgemms: the ops' GEMMs as plain HIP GEMMs."""
    seq = lambda fns: (lambda: [f() for f in fns])
    wgrad = timeit(seq(wgrads), group) if wgrads else 0.0
    return dict(
        zero=timeit(lambda: [o("all") for o in ops], group),
        zgemm=sum(timeit(lambda o=o: o("gemm"), group) for o in ops),
        zcomm=sum(timeit(lambda o=o: o("comm"), group) for o in ops),
        wgrad=wgrad,
        hgemm=timeit(seq(hgemms), group) + wgrad,
    )


def mla_rows(name, c, seq, group):
    n = group.size()
    hl, M = c["heads"] // n, seq // n
    nq, nkv = hl * (c["dn"] + c["dr"]), hl * (c["dn"] + c["dv"])
    rows = []
    # ag_gemm: the q and kv up-projections of the gathered latents, one grouped op (both gathers out
    # first, the smaller first)
    pairs = []
    for N, K in ((nq, c["cq"]), (nkv, c["ckv"])):
        pairs.append((rnd(M, K), rnd(N, K), bf16(n * M, N)))
    ops = [lambda parts: zero_ag_gemm_group(pairs, group, parts=parts)]
    hg = [gemm_fn(seq, nq, c["cq"]), gemm_fn(seq, nkv, c["ckv"])]
    rows.append(("ag_gemm", "fwd latent up-proj", dict(M=M), measure(group, ops, [], hg)))
    # gemm_rs: d_q_latent and d_kv_latent of the whole sequence, reduce-scattered, one grouped op (both
    # pushes posted first, the peer tiles of both, then the own tiles); with wgrad also d_w = g^T @ latent
    # (g the op's input [seq, K], the latent [seq, N]) between the peer and the own tiles
    hg = [gemm_fn(seq, c["cq"], nq), gemm_fn(seq, c["ckv"], nkv)]
    for op_name, with_wgrad in (("bwd dgrad", False), ("bwd dgrad + wgrad", True)):
        trip, wgs = [], []
        for N, K in ((c["cq"], nq), (c["ckv"], nkv)):
            a = rnd(seq, K)
            trip.append((a, rnd(N, K), bf16(M, N)))
            wgs.append((a, rnd(seq, N), bf16(K, N)) if with_wgrad else None)
        ops = [
            lambda parts, trip=trip, wgs=wgs: zero_gemm_rs_group(
                trip, group, parts=parts, wgrads=wgs if with_wgrad else None
            )
        ]
        alone = [wgrad_fn(*w) for w in wgs if w is not None]
        rows.append(("gemm_rs", op_name, dict(S=seq), measure(group, ops, alone, hg)))
    return rows


def ulysses_rows(name, c, seq, group):
    n = group.size()
    T, hidden, hq, hkv, d = seq // n, c["hidden"], c["hq"], c["hkv"], c["d"]
    rows = []
    kqkv, ko = (hq + 2 * hkv) * d, hq * d

    # a2a_gemm: a [n * T, K_total / n] (the full sequence, own heads) -> the sequence owners, @ b^T;
    # bwd QKV also dW_qkv = A^T @ x in the op (A the exchanged [T, K_total])
    def a2a_gemm_row(op_name, K_total, with_wgrad):
        a, b, out = rnd(n * T, K_total // n), rnd(hidden, K_total), bf16(T, hidden)
        wg = (rnd(T, hidden), bf16(K_total, hidden)) if with_wgrad else None
        op = lambda parts: zero_a2a_gemm(a, b, group, out=out, parts=parts, wgrad=wg)
        alone = [wgrad_fn(rnd(T, K_total), wg[0], wg[1])] if wg else []
        return ("a2a_gemm", op_name, dict(T=T), measure(group, [op], alone, [gemm_fn(T, hidden, K_total)]))

    # gemm_a2a: a [T, hidden] @ b [N_total, hidden]^T, column block d bound for rank d; bwd o_proj also
    # dW_o = dY^T @ O in the op (dY the op's input a, O [T, N_total])
    def gemm_a2a_row(op_name, N_total, with_wgrad):
        a, b, out = rnd(T, hidden), rnd(N_total, hidden), bf16(n * T, N_total // n)
        wg = (a, rnd(T, N_total), bf16(hidden, N_total)) if with_wgrad else None
        op = lambda parts: zero_gemm_a2a(a, b, group, out=out, parts=parts, wgrad=wg)
        alone = [wgrad_fn(*wg)] if wg else []
        return ("gemm_a2a", op_name, dict(T=T), measure(group, [op], alone, [gemm_fn(T, N_total, hidden)]))

    rows.append(a2a_gemm_row("fwd o_proj (+res)", ko, False))
    if hkv:
        rows.append(a2a_gemm_row("bwd QKV (+dW)", kqkv, True))
        rows.append(gemm_a2a_row("fwd QKV", kqkv, False))
    rows.append(gemm_a2a_row("bwd o_proj (+dW)", ko, True))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seq", type=int, default=32768)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    n = group.size()
    work = [(m, c, mla_rows) for m, c in MLA.items()] + [(m, c, ulysses_rows) for m, c in ULYSSES.items()]
    for model, cfg, build in work:
        for kind, op, shape, t in build(model, cfg, args.seq, group):
            if group.rank() == 0:
                rec = dict(kind=kind, op=op, model=model, seq=args.seq, n=n, **shape, **t)
                print("JSON " + json.dumps(rec), flush=True)
        torch.cuda.empty_cache()
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # destroy_process_group can segfault in this image's RCCL; skip the teardown
    os._exit(0)


if __name__ == "__main__":
    main()
