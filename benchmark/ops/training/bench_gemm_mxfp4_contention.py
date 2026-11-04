###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL MXFP4 dense GEMM: launch shape alone and under a concurrent all-gather.

Training overlaps GEMMs with collectives (FSDP / ZeRO parameter all-gathers, gradient
reduce-scatters), and a collective holds CUs while it runs. This times
``gemm_mxfp4_flydsl_kernel`` per call for three launch shapes:

* ``default``: what the GEMM picks by default (one tile per workgroup);
* ``contention``: ``allow_narrow_n_tile=False``, the contention-aware launch
  (``Float4QuantConfig.use_contention_aware_launch``): also no 192-wide N tile;
* ``legacy``: ``max_tiles_per_wg=4``, the launch before the one-tile default (multi-tile
  persistent workgroups, chosen on an idle GPU),

each alone and with an all-gather looping on a side stream of every rank for the whole timed
region, over the dense GEMMs of ``DenseModelConfigs`` and the expert GEMMs of
``MoEModelConfigs`` (run as dense GEMMs), each in its forward, dgrad and wgrad orientation.
It also checks the launch shapes give the same bits: the per-tile math is the same, only
the tile-to-workgroup mapping differs.

Run on one node; the all-gather's CTA count is RCCL's channel count::

    NCCL_MIN_NCHANNELS=64 NCCL_MAX_NCHANNELS=64 \\
    torchrun --nproc-per-node 8 benchmark/ops/training/bench_gemm_mxfp4_contention.py -o out.csv

With one process it times the "alone" arms only. Only rank 0 reports; every rank runs the
same GEMMs so the collectives match.

``--contend`` replaces the all-gather with another contention (default: the ``--ag-mib``
all-gather above). A spec is ``none`` or collectives joined by ``+``, each on its own side
stream: ``KIND[:SIZE][:DTYPE][@PERIOD_US[xBURST]]`` with KIND ``ag``, ``rs``, ``ar``, ``a2a``,
``ag_small`` (``ag`` of 8M elements: FSDP-style prefetch) or ``a2a_burst`` (``a2a``, every
1000 us by default: MoE dispatch / combine); SIZE the per-rank input in elements (``64M``) or
bytes (``64MiB``), DTYPE ``bf16`` (default), ``fp16``, ``fp32``, ``fp8`` or ``u8``. A
``@PERIOD_US`` collective runs a burst of BURST (default 1) back to back every PERIOD_US and
leaves the side stream idle in between. Collective times, burst gaps and counts are agreed
across ranks (slowest rank), so every rank enqueues the same schedule. E.g.
``--contend rs:64MiB``, ``--contend ag:64MiB+rs:64MiB``, ``--contend a2a_burst:32MiB@500``. The
CTA count is RCCL's (``NCCL_MIN_CTAS`` / ``NCCL_MAX_CTAS`` or the channel variables above).
"""

import argparse
import csv
import math
import os
import re
import statistics

import torch
import torch.distributed as dist
from config import (
    GROUPED_GEMM_M_SIZE_LIST,
    DenseModelConfigs,
    MoEModelConfigs,
    gen_gemm_test_cases,
)

from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel as G
from primus_turbo.pytorch.core.low_precision import ScalingGranularity, ScalingRecipe
from primus_turbo.pytorch.ops.quantization import quantize_fp4

ARMS = {
    "default": {},
    "contention": {"allow_narrow_n_tile": False},
    "legacy": {"max_tiles_per_wg": G._MXFP4_TPW_MAX},
}


def gen_shapes(models, mbs_list, moe_m_list, passes):
    """[(set, case, pass, M, N, K)] for the training GEMMs of a linear [M, K] x [N, K]^T."""
    out = []

    def add(set_name, case, M, N, K):
        trip = {"fwd": (M, N, K), "dgrad": (M, K, N), "wgrad": (N, K, M)}
        for p in passes:
            m, n, k = trip[p]
            if m % 64 or n % 64 or k % 64:  # the kernel's alignment
                continue
            out.append((set_name, case, p, m, n, k))

    for name, cfg in DenseModelConfigs.items():
        if models and name not in models:
            continue
        for mbs in mbs_list:
            for i, (m, n, k) in enumerate(gen_gemm_test_cases(cfg)):
                case = ("qkv", "attn_out", "gate_up", "down", "lm_head")[i]
                add("dense", f"{name}/{case}/mbs{mbs}", m * mbs, n, k)
    for name, cfg in MoEModelConfigs.items():
        if models and name not in models:
            continue
        inter, hidden = cfg["moe_intermediate_size"], cfg["hidden_size"]
        for m in moe_m_list:
            add("moe_expert", f"{name}/gate_up/m{m}", m, 2 * inter, hidden)
            add("moe_expert", f"{name}/down/m{m}", m, hidden, inter)
    return out


def _quant(x, two_d):
    recipe = ScalingRecipe(
        use_2d_block=two_d, use_sr=False, use_rht=False, shuffle_scale=False, shuffle_out=False
    )
    return quantize_fp4(
        x,
        torch.float4_e2m1fn_x2,
        ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        axis=1,
        scaling_recipe=recipe,
    )


class SideAllGather:
    """An all-gather that loops on its own stream while the GEMM stream is timed."""

    def __init__(self, mib_per_rank, world):
        n = mib_per_rank * (1 << 20) // 2
        self.src = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        self.dst = torch.empty(n * world, dtype=torch.bfloat16, device="cuda")
        self.stream = torch.cuda.Stream()
        self.us = self._time_one()
        self.rate = f"{(world - 1) * n * 2 / self.us / 1e3:.0f} GB/s received per rank"

    def _run(self, count):
        for _ in range(count):
            dist.all_gather_into_tensor(self.dst, self.src)

    def _time_one(self):
        self._run(3)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        self._run(10)
        e1.record()
        torch.cuda.synchronize()
        return _max_over_ranks(e0.elapsed_time(e1) * 100.0)  # us per all-gather

    def count(self, span_us):
        return max(1, math.ceil(span_us / self.us))

    def launch(self, start_event, count):
        """Queue ``count`` all-gathers behind ``start_event`` on the side stream."""
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(start_event)
            self._run(count)


_KINDS = {  # kind -> (collective, default size, default burst period in us)
    "ag": ("all_gather", "64M", None),
    "ag_small": ("all_gather", "8M", None),
    "rs": ("reduce_scatter", "64M", None),
    "ar": ("all_reduce", "64M", None),
    "a2a": ("all_to_all", "32M", None),
    "a2a_burst": ("all_to_all", "32M", 1000.0),
}
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32, "u8": torch.uint8}
_DTYPES["fp8"] = getattr(torch, "float8_e4m3fn", torch.uint8)
_UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
_BYTES = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
_COLL = re.compile(
    r"(?P<kind>[a-z0-9_]+)(?::(?P<n>\d+)(?P<unit>KiB|MiB|GiB|B|K|M|G)?)?(?::(?P<dtype>[a-z0-9]+))?"
    r"(?:@(?P<period>\d+(?:\.\d+)?)(?:x(?P<burst>\d+))?)?"
)


def parse_contend(spec):
    """``none`` -> []; else [(op, numel, dtype, period_us, burst)], one per ``+`` part."""
    if spec.strip() == "none":
        return []
    out = []
    for part in spec.split("+"):
        m = _COLL.fullmatch(part.strip())
        if not m or m["kind"] not in _KINDS or (m["dtype"] or "bf16") not in _DTYPES:
            raise ValueError(f"bad contention {part!r}: KIND[:SIZE][:DTYPE][@PERIOD_US[xBURST]]")
        op, size, period = _KINDS[m["kind"]]
        dtype = _DTYPES[m["dtype"] or "bf16"]
        n, unit = (int(m["n"]), m["unit"] or "") if m["n"] else (int(size[:-1]), size[-1])
        elem = torch.tensor([], dtype=dtype).element_size()
        numel = n * _BYTES[unit] // elem if unit in _BYTES else n * _UNITS[unit]
        if op in ("reduce_scatter", "all_reduce") and dtype in (torch.uint8, _DTYPES["fp8"]):
            raise ValueError(f"{part!r}: {op} needs a reducible dtype")
        period = float(m["period"]) if m["period"] else period
        burst = int(m["burst"] or 1)
        if numel <= 0 or (period is not None and (period <= 0 or burst < 1)):
            raise ValueError(f"bad contention {part!r}")
        out.append((op, numel, dtype, period, burst))
    return out


class SideComm:
    """``--contend``: each collective of the spec loops on its own side stream (bursty ones with
    an idle gap after every burst) while the GEMM stream is timed."""

    def __init__(self, spec, world):
        self.colls = parse_contend(spec)
        self.bufs = [self._alloc(op, n, dt, world) for op, n, dt, _, _ in self.colls]
        self.streams = [torch.cuda.Stream() for _ in self.colls]
        self.coll_us = [self._time_one(i) for i in range(len(self.colls))]
        self.us = max(self.coll_us, default=0.0)  # header only
        rates = []
        for (op, n, dt, _, _), us in zip(self.colls, self.coll_us):
            nbytes = n * torch.tensor([], dtype=dt).element_size()
            rates.append(f"{op} {us:.0f} us {_recv_bytes(op, nbytes, world) / us / 1e3:.0f} GB/s")
        self.rate = ", ".join(rates) + " received per rank"
        cyc = self._cycles_per_us() if any(c[3] for c in self.colls) else 0.0
        self.unit_us, self.gap_cycles = [], []
        for (_, _, _, period, burst), us in zip(self.colls, self.coll_us):
            busy = burst * us
            self.unit_us.append(us if period is None else max(period, busy))
            self.gap_cycles.append(0 if period is None else int(max(0.0, period - busy) * cyc))

    @staticmethod
    def _alloc(op, n, dt, world):
        if op == "all_gather":
            return torch.zeros(n, dtype=dt, device="cuda"), torch.empty(n * world, dtype=dt, device="cuda")
        if op == "all_reduce":  # in place on zeros, so the sums stay finite
            buf = torch.zeros(n, dtype=dt, device="cuda")
            return buf, buf
        n = max(world, n // world * world)
        out = n // world if op == "reduce_scatter" else n
        return torch.zeros(n, dtype=dt, device="cuda"), torch.empty(out, dtype=dt, device="cuda")

    def _issue(self, i):
        op, (src, dst) = self.colls[i][0], self.bufs[i]
        if op == "all_gather":
            dist.all_gather_into_tensor(dst, src)
        elif op == "reduce_scatter":
            dist.reduce_scatter_tensor(dst, src)
        elif op == "all_reduce":
            dist.all_reduce(src)
        else:
            dist.all_to_all_single(dst, src)

    def _time_one(self, i):
        for _ in range(3):
            self._issue(i)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(10):
            self._issue(i)
        e1.record()
        torch.cuda.synchronize()
        return _max_over_ranks(e0.elapsed_time(e1) * 100.0)  # us per collective, slowest rank

    @staticmethod
    def _cycles_per_us():
        torch.cuda._sleep(1 << 20)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        torch.cuda._sleep(10_000_000)
        e1.record()
        torch.cuda.synchronize()
        return _max_over_ranks(10_000_000 / (e0.elapsed_time(e1) * 1000.0))

    def count(self, span_us):
        """Schedule units per side stream to cover ``span_us`` (agreed inputs: the same on every rank)."""
        return [max(1, math.ceil(span_us / u)) for u in self.unit_us]

    def launch(self, start_event, counts):
        """Queue ``counts[i]`` units of collective i behind ``start_event`` on side stream i."""
        for i, (stream, n) in enumerate(zip(self.streams, counts)):
            burst, gap = self.colls[i][4], self.gap_cycles[i]
            with torch.cuda.stream(stream):
                stream.wait_event(start_event)
                for _ in range(n):
                    for _ in range(burst):
                        self._issue(i)
                    if gap:
                        torch.cuda._sleep(gap)


def _recv_bytes(op, nbytes, world):
    """Bytes one rank receives per collective (the per-rank receive rate's numerator)."""
    if op == "all_gather":
        return (world - 1) * nbytes
    if op == "all_reduce":
        return 2 * (world - 1) * nbytes // world
    return (world - 1) * nbytes // world


def _max_over_ranks(x):
    if not dist.is_initialized():
        return x
    t = torch.tensor([x], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def time_gemm(fn, iters, side=None, gemm_us_hint=None):
    """Mean us per call of ``fn`` over ``iters`` calls, optionally with ``side`` busy throughout.

    The collective count is sized from the slowest rank's GEMM time and agreed across ranks
    (every rank must enqueue the same collectives), with headroom so the GEMM span never
    outlasts the communication.
    """
    count = 0
    if side is not None:
        count = side.count(1.5 * iters * _max_over_ranks(gemm_us_hint))
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()
    start = torch.cuda.Event()
    start.record()
    if side is not None:
        side.launch(start, count)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


def bench_shape(M, N, K, args, side):
    torch.manual_seed(1234)
    a, a_s = _quant(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"), False)
    b, b_s = _quant(torch.randn((N, K), dtype=torch.bfloat16, device="cuda"), True)
    fns, outs = {}, {}
    for arm, kw in ARMS.items():
        if args.scales == "prepacked":
            narrow = kw.get("allow_narrow_n_tile", True)
            a_sp, b_sp = G.preshuffle_mxfp4_scales(a_s, b_s, M, N, K, allow_narrow_n_tile=narrow)
            fns[arm] = lambda kw=kw, a_sp=a_sp, b_sp=b_sp: G.gemm_mxfp4_flydsl_kernel(
                a, a_sp, b, b_sp, scales_prepacked=True, k=K, **kw
            )
        else:
            fns[arm] = lambda kw=kw: G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, **kw)
        outs[arm] = fns[arm]().clone()  # first call tunes and compiles
    identical = all(torch.equal(outs["default"], o) for o in outs.values())
    for fn in fns.values():
        for _ in range(args.warmup):
            fn()

    res = {arm: {"alone": [], "contended": []} for arm in ARMS}
    order = list(ARMS)
    for rep in range(args.reps):
        for arm in order if rep % 2 == 0 else order[::-1]:  # ABBA against drift
            t = time_gemm(fns[arm], args.iters)
            res[arm]["alone"].append(t)
            if side is not None:
                res[arm]["contended"].append(time_gemm(fns[arm], args.iters, side, t))
    med = {
        (arm, mode): statistics.median(v) if v else float("nan")
        for arm, modes in res.items()
        for mode, v in modes.items()
    }
    return med, identical


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=[], help="model names from config.py (default: all)")
    ap.add_argument("--mbs", type=int, nargs="+", default=[1], help="micro-batch sizes for the dense set")
    ap.add_argument(
        "--moe-m",
        type=int,
        nargs="+",
        default=[m for m in GROUPED_GEMM_M_SIZE_LIST if m >= 2048],
        help="tokens per expert for the MoE expert set",
    )
    ap.add_argument(
        "--passes", nargs="+", default=["fwd", "dgrad", "wgrad"], choices=["fwd", "dgrad", "wgrad"]
    )
    ap.add_argument("--scales", choices=["canonical", "prepacked"], default="canonical")
    ap.add_argument("--ag-mib", type=int, default=64, help="all-gather input per rank, MiB")
    ap.add_argument(
        "--contend",
        default=None,
        help="contention spec instead of the --ag-mib all-gather (see above), e.g. rs:64MiB, "
        "a2a_burst:32MiB@500, ag:64MiB+rs:64MiB, none",
    )
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("-o", "--output", default=None, help="CSV path (rank 0)")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if world > 1:
        dist.init_process_group("nccl")
    if args.contend is not None:
        parse_contend(args.contend)  # fail before any GPU work
    if world == 1:
        side, contend = None, "alone"
    elif args.contend is None:
        side, contend = SideAllGather(args.ag_mib, world), f"ag:{args.ag_mib}MiB"
    else:
        side, contend = SideComm(args.contend, world), args.contend
        side = side if side.colls else None  # "none": no collective, no contended column
    if rank == 0:
        ctas = " ".join(f"{k}={os.environ.get(k, 'unset')}" for k in ("NCCL_MIN_CTAS", "NCCL_MAX_CTAS"))
        print(
            f"world={world} scales={args.scales} "
            + (f"ag={args.ag_mib} MiB/rank" if args.contend is None else f"contend={contend}")
            + (f" ({side.us:.0f} us; alone, slowest rank: {side.rate})" if side else "")
            + f" {ctas}"
        )

    shapes = gen_shapes(set(args.models), args.mbs, args.moe_m, args.passes)
    shapes = shapes[args.shard_id :: args.num_shards]
    rows = []
    for set_name, case, p, M, N, K in shapes:
        med, identical = bench_shape(M, N, K, args, side)
        row = {"set": set_name, "case": case, "pass": p, "M": M, "N": N, "K": K, "bit_identical": identical}
        for (arm, mode), us in med.items():
            row[f"{arm}_{mode}_us"] = round(us, 2)
        for arm in ("default", "contention"):
            for mode in ("alone", "contended"):
                d, lg = med[(arm, mode)], med[("legacy", mode)]
                row[f"{arm}_vs_legacy_{mode}_pct"] = round(100.0 * (d / lg - 1.0), 2) if lg == lg else ""
        row["contend"] = contend
        rows.append(row)
        if rank == 0:
            print(
                f"{set_name:10s} {case:40s} {p:5s} {M:6d}x{N:6d}x{K:6d} vs legacy: "
                + " ".join(
                    f"{arm} alone {row[f'{arm}_vs_legacy_alone_pct']:+.2f}%"
                    + (f" contended {row[f'{arm}_vs_legacy_contended_pct']:+.2f}%" if side else "")
                    for arm in ("default", "contention")
                )
                + (" bit-identical" if identical else " DIFFERS"),
                flush=True,
            )

    if rank == 0:
        for set_name in ("dense", "moe_expert"):
            sel = [r for r in rows if r["set"] == set_name]
            if not sel:
                continue
            for arm in ("default", "contention"):
                for mode in ("alone", "contended") if side else ("alone",):
                    d = sum(r[f"{arm}_{mode}_us"] for r in sel)
                    lg = sum(r[f"legacy_{mode}_us"] for r in sel)
                    worst = max(r[f"{arm}_vs_legacy_{mode}_pct"] for r in sel)
                    print(
                        f"[{set_name} {mode}] sum {arm} {d / 1e3:.2f} ms vs legacy {lg / 1e3:.2f} ms "
                        f"({100.0 * (d / lg - 1.0):+.2f}%), worst shape {worst:+.2f}%"
                    )
            print(f"[{set_name}] {sum(not r['bit_identical'] for r in sel)} differ in bits")
        if args.output and rows:
            with open(args.output, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(f"wrote {args.output}")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
