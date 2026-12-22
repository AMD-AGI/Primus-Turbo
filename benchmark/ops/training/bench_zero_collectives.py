###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250 Zero* standalone collectives (SDMA only) against RCCL, same session.

Sizes are the send buffer per rank (``m``): all-gather in ``m`` (out ``R m``), reduce-scatter in ``m``
(out ``m / R``), all-reduce and all-to-all ``m``. algbw / busbw as nccl-tests: AG ``R m / t`` and
``(R - 1) m / t``, RS and A2A ``m / t`` and ``(R - 1) / R m / t``, AR ``m / t`` and ``2 (R - 1) / R m / t``.
Times in us, median of the iterations, max over the ranks (a barrier and a GPU sleep before every
iteration so the ranks enter together and the launches are queued).

Paths: ``push`` / ``pull`` the general path (any ``out``, two hops through the Zero* bank), ``sym`` an
``out`` in a ``zero_symmetric_empty`` buffer (one hop), ``inplace`` AG with ``x`` its own block of a
symmetric ``out`` (no own copy), AR with ``x`` a symmetric ``out``. AR's reduced pieces go on as the path
says (``push``: through the peers' banks; no ``pull``); its reduce-scatter half is the same for all.

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 benchmark/ops/training/bench_zero_collectives.py \
        [--suite sweep shapes concurrent reduce] [--sizes-mib 1 4 16 ...] [--json out.json]
"""

import argparse
import json
import statistics

import torch
import torch.distributed as dist

from primus_turbo.pytorch.ops.zero_collective import (
    zero_all_gather,
    zero_all_reduce,
    zero_all_to_all,
    zero_reduce_scatter,
    zero_symmetric_empty,
)

# TP4 sequence-parallel activations (hidden), FSDP buckets (MiB), Ulysses-4 attention (heads)
SP_MODELS = {"llama3.1-70b": 8192, "qwen3-235b-a22b": 4096}
FSDP_BUCKETS_MIB = (25, 100, 250, 500)
# DDP gradient buckets (torch DDP's default 25 MiB, larger Megatron-style buckets)
DDP_BUCKETS_MIB = (25, 80, 160, 500)
ULYSSES_MODELS = {
    "llama3.1-70b": dict(hq=64, hkv=8, d=128),
    "qwen3-235b-a22b": dict(hq=64, hkv=4, d=128),
    "glm-4.7": dict(hq=96, hkv=8, d=128),
    "deepseek-v3": dict(hq=128, hkv=0, d=128),
}
SEQS = (16384, 32768)


def timeit(fn, group, warmup=5, iters=20):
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


def bw(op, m, R, t_us):
    """(algbw, busbw) in GB/s for send bytes per rank ``m``."""
    alg = (R * m if op == "ag" else m) / (t_us * 1e3)
    bus = alg * (R - 1) / R * (2 if op == "ar" else 1)
    return alg, bus


class Bench:
    def __init__(self, group, max_send, rs_cus=None):
        self.g = group
        self.rs_cus = rs_cus
        self.R, self.rank = group.size(), group.rank()
        # one symmetric buffer for every sym / inplace out (the largest is the AG out, R * max_send)
        self.sym = zero_symmetric_empty((self.R * max_send,), torch.uint8, group)
        self.rows = []

    def tensors(self, op, m):
        R = self.R
        n = m // 2
        n -= n % R
        x = torch.randn(n, device="cuda").to(torch.bfloat16)
        out_n = R * n if op == "ag" else (n // R if op == "rs" else n)
        return x, out_n

    def fns(self, op, m, paths):
        """{name: fn} for RCCL and the Zero* paths at send bytes ``m`` (bf16)."""
        rank, g = self.rank, self.g
        x, out_n = self.tensors(op, m)
        out = torch.empty(out_n, dtype=torch.bfloat16, device="cuda")
        sym_out = self.sym[: out_n * 2].view(torch.bfloat16)
        fns = {}
        if op == "ag":
            fns["rccl"] = lambda: dist.all_gather_into_tensor(out, x, group=g)
            for p in paths:
                if p in ("push", "pull"):
                    fns[p] = lambda p=p: zero_all_gather(x, g, out=out, mode=p)
                elif p == "sym":
                    fns[p] = lambda: zero_all_gather(x, g, out=sym_out)
                elif p == "inplace":
                    own = sym_out[rank * x.numel() : (rank + 1) * x.numel()]
                    own.copy_(x)
                    fns[p] = lambda own=own: zero_all_gather(own, g, out=sym_out)
        elif op == "a2a":
            fns["rccl"] = lambda: dist.all_to_all_single(out, x, group=g)
            for p in paths:
                if p in ("push", "pull"):
                    fns[p] = lambda p=p: zero_all_to_all(x, g, out=out, mode=p)
                elif p == "sym":
                    fns[p] = lambda: zero_all_to_all(x, g, out=sym_out)
        elif op == "ar":
            # in place, as DDP reduces its buckets (the values grow over the iterations; timing only)
            rx = x.clone()
            fns["rccl"] = lambda: dist.all_reduce(rx, group=g)
            for p in paths:
                if p == "push":
                    fns[p] = lambda: zero_all_reduce(x, g, out=out, num_cus=self.rs_cus)
                elif p == "sym":
                    fns[p] = lambda: zero_all_reduce(x, g, out=sym_out, num_cus=self.rs_cus)
                elif p == "inplace":
                    sym_out.copy_(x)
                    fns[p] = lambda: zero_all_reduce(sym_out, g, out=sym_out, num_cus=self.rs_cus)
        else:
            fns["rccl"] = lambda: dist.reduce_scatter_tensor(out, x, group=g)
            fns["zero"] = lambda: zero_reduce_scatter(x, g, out=out, num_cus=self.rs_cus)
        return fns

    def point(self, label, op, m, paths):
        fns = self.fns(op, m, paths)
        t = {k: timeit(f, self.g) for k, f in fns.items()}
        row = dict(label=label, op=op, send_mib=m / 2**20, us=t)
        self.rows.append(row)
        if self.rank == 0:
            best = min(v for k, v in t.items() if k != "rccl")
            cells = "".join(f"{k}={v:8.1f} " for k, v in t.items())
            _, bus_r = bw(op, m, self.R, t["rccl"])
            _, bus_z = bw(op, m, self.R, best)
            print(
                f"{label:<34} {op:<4} {m / 2**20:9.2f} MiB  {cells} best/rccl={t['rccl'] / best:5.3f}  "
                f"busbw rccl={bus_r:7.1f} zero={bus_z:7.1f} GB/s",
                flush=True,
            )


def concurrent(b, op, m, gemm_mnk, zero_fn_name):
    """A hipBLASLt GEMM on a side stream while the collective runs on the current one: the GEMM's own
    time, the total, for RCCL and Zero*."""
    g = b.g
    M, N, K = gemm_mnk
    A = torch.randn(M, K, device="cuda").to(torch.bfloat16)
    B = torch.randn(N, K, device="cuda").to(torch.bfloat16)
    C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    side = torch.cuda.Stream()
    fns = b.fns(op, m, [zero_fn_name] if op != "rs" else [])
    gemm = lambda: torch.matmul(A, B.t(), out=C)  # noqa: E731
    res = {"gemm": timeit(gemm, g)}
    for name in ("rccl", zero_fn_name if op != "rs" else "zero"):
        res[name] = timeit(fns[name], g)
        g_times, tot = [], []
        for it in range(25):
            torch.cuda.synchronize()
            dist.barrier(group=g, device_ids=[torch.cuda.current_device()])
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            torch.cuda._sleep(2_000_000)
            ev[0].record()
            side.wait_event(ev[0])
            with torch.cuda.stream(side):
                ev[1].record()
                gemm()
                ev[2].record()
            fns[name]()
            torch.cuda.current_stream().wait_stream(side)
            ev[3].record()
            torch.cuda.synchronize()
            if it >= 5:
                g_times.append(ev[1].elapsed_time(ev[2]) * 1e3)
                tot.append(ev[0].elapsed_time(ev[3]) * 1e3)
        t = torch.tensor([statistics.median(g_times), statistics.median(tot)], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=g)
        res[name + "_gemm"], res[name + "_total"] = t.tolist()
    if b.rank == 0:
        z = zero_fn_name if op != "rs" else "zero"
        print(
            f"concurrent {op:<4} {m / 2**20:7.1f} MiB + gemm {M}x{N}x{K}: gemm alone {res['gemm']:8.1f}  "
            f"| rccl {res['rccl']:7.1f}: gemm {res['rccl_gemm']:8.1f} (+{res['rccl_gemm'] / res['gemm'] - 1:6.1%}) "
            f"total {res['rccl_total']:8.1f}  | zero-{z} {res[z]:7.1f}: gemm {res[z + '_gemm']:8.1f} "
            f"(+{res[z + '_gemm'] / res['gemm'] - 1:6.1%}) total {res[z + '_total']:8.1f}",
            flush=True,
        )
    b.rows.append(dict(label="concurrent", op=op, send_mib=m / 2**20, gemm=gemm_mnk, us=res))


def reduce_alone(b, m, num_cus):
    """The reduce kernel of zero_reduce_scatter alone (no waiting): its time on ``num_cus`` workgroups."""
    from primus_turbo.pytorch.kernels.zero.runtime import require as _require_module

    R, rank = b.R, b.rank
    B = m // R
    x = torch.randn(m // 2, device="cuda").to(torch.bfloat16)
    bank = torch.randn((R - 1) * B // 2, device="cuda").to(torch.bfloat16)
    out = torch.empty(B // 2, dtype=torch.bfloat16, device="cuda")
    flags = torch.zeros(1024, dtype=torch.int64, device="cuda")
    mod = _require_module()
    fn = lambda: mod.reduce(  # noqa: E731
        x.data_ptr() + rank * B, bank.data_ptr(), out, flags.data_ptr(), 0, B, R, rank, 1, num_cus
    )
    t = timeit(fn, b.g)
    if b.rank == 0:
        print(
            f"reduce alone {m / 2**20:7.1f} MiB in, {num_cus:3d} CUs: {t:8.1f} us, "
            f"{(R * B + B) / (t * 1e3):7.1f} GB/s local",
            flush=True,
        )
    b.rows.append(dict(label="reduce", op="rs", send_mib=m / 2**20, cus=num_cus, us={"reduce": t}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", nargs="+", default=["sweep", "shapes", "concurrent", "reduce"])
    p.add_argument(
        "--sizes-mib", nargs="+", type=float, default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    )
    p.add_argument("--ops", nargs="+", default=["ag", "rs", "ar", "a2a"])
    p.add_argument("--paths", nargs="+", default=["push", "pull", "sym", "inplace"])
    p.add_argument("--rs-cus", type=int, help="zero_reduce_scatter num_cus (default: the op's)")
    p.add_argument("--json")
    args = p.parse_args()
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(int(__import__("os").environ.get("LOCAL_RANK", rank)))
    g = dist.group.WORLD
    R = g.size()
    max_send = int(max(args.sizes_mib + [512]) * 2**20)
    b = Bench(g, max_send, args.rs_cus)
    if rank == 0:
        print(f"R={R}, bf16, us (median, max over ranks); paths {args.paths}", flush=True)
    if "sweep" in args.suite:
        for op in args.ops:
            for mib in args.sizes_mib:
                m = int(mib * 2**20)
                b.point("sweep", op, m, [q for q in args.paths if op in ("ag", "ar") or q != "inplace"])
    if "shapes" in args.suite:
        for name, H in SP_MODELS.items():
            for s in SEQS:
                if "ag" in args.ops:
                    b.point(f"tp4-sp ag {name} s={s}", "ag", s // R * H * 2, args.paths)
                if "rs" in args.ops:
                    b.point(f"tp4-sp rs {name} s={s}", "rs", s * H * 2, [])
        for mib in FSDP_BUCKETS_MIB:
            B = mib << 20
            if "ag" in args.ops:
                b.point(f"fsdp ag bucket {mib} MiB", "ag", B // R, args.paths)
            if "rs" in args.ops:
                b.point(f"fsdp rs bucket {mib} MiB", "rs", B, [])
        if "ar" in args.ops:
            for mib in DDP_BUCKETS_MIB:
                b.point(f"ddp ar bucket {mib} MiB", "ar", mib << 20, args.paths)
        if "a2a" in args.ops:
            for name, c in ULYSSES_MODELS.items():
                for s in SEQS:
                    b.point(
                        f"ulysses o {name} s={s}",
                        "a2a",
                        s * c["hq"] // R * c["d"] * 2,
                        [q for q in args.paths if q != "inplace"],
                    )
                    if c["hkv"]:
                        b.point(
                            f"ulysses qkv {name} s={s}",
                            "a2a",
                            s // R * (c["hq"] + 2 * c["hkv"]) * c["d"] * 2,
                            [q for q in args.paths if q != "inplace"],
                        )
    if "concurrent" in args.suite:
        # llama3.1-70b TP4 MLP up projection, 16K tokens
        mnk = (16384, 7168, 8192)
        for op, m, path in (
            ("ag", 64 << 20, "push"),
            ("ag", 64 << 20, "sym"),
            ("rs", 256 << 20, None),
            ("ar", 256 << 20, "sym"),
            ("a2a", 64 << 20, "push"),
            ("a2a", 64 << 20, "sym"),
        ):
            if op in args.ops:
                concurrent(b, op, m, mnk, path)
    if "reduce" in args.suite and R > 1:
        for cus in (16, 32, 64, 128):
            reduce_alone(b, 256 << 20, cus)
    if args.json and rank == 0:
        with open(args.json, "w") as f:
            json.dump(dict(R=R, rows=b.rows), f, indent=1)
    dist.barrier()
    torch.cuda.synchronize()
    __import__("os")._exit(0)


if __name__ == "__main__":
    main()
