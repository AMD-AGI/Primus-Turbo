###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ulysses all-to-all of context-parallel pairs: the pair's exchange against the relay over all GPUs.

The world is split into pairs of consecutive ranks (2i, 2i + 1), the Ulysses groups of CP 2; the relay group
is the whole world (``usp.relay_a2a``). For each size (MiB per rank) it times, with the ranks aligned by a
barrier first, the pair's ``all_to_all_single`` and the relayed exchange in both forms (functional, as in a
forward under selective activation checkpointing, and in place, as in other forwards and the backward). It
reports the max over ranks of each rank's median, the speedup, the host time to issue each call, and whether
``relay_applies`` takes the relay at that size (``MIN_RELAY_BYTES``). Each relayed result is checked bitwise
against the pair's once.

Example (single node, 8 GPUs):

    torchrun --nproc_per_node 8 benchmark/ops/training/bench_ulysses_relay_a2a.py \
        --mib 1 4 16 64 96 192 288 576 --report-csv-path ulysses_relay_a2a.csv
"""

import argparse
import csv
import os
import statistics
import time
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from primus_turbo.pytorch.ops.attention.usp.relay_a2a import (
    relay_applies,
    relayed_all_to_all,
)


def _barrier():
    torch.cuda.synchronize()
    dist.barrier(device_ids=[torch.cuda.current_device()])
    torch.cuda.synchronize()


def _time_us(fn, warmup, iters):
    """Median GPU time between events around ``fn`` and median host time to issue it."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    gpu, host = [], []
    for it in range(warmup + iters):
        _barrier()
        start.record()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            gpu.append(start.elapsed_time(end) * 1e3)
            host.append((t1 - t0) * 1e6)
    return statistics.median(gpu), statistics.median(host)


def _max_over_ranks(values):
    t = torch.tensor(values, device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.tolist()


def run_size(mib, pair, relay_group, warmup, iters):
    x = torch.randn(2, mib * (1 << 20) // 4, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x, group=pair)
    equal = all(torch.equal(relayed_all_to_all(x, relay_group, f), out) for f in (True, False))

    plain = _time_us(lambda: dist.all_to_all_single(out, x, group=pair), warmup, iters)
    functional = _time_us(lambda: relayed_all_to_all(x, relay_group, True), warmup, iters)
    in_place = _time_us(lambda: relayed_all_to_all(x, relay_group, False), warmup, iters)
    values = _max_over_ranks([*plain, *functional, *in_place, float(not equal)])
    plain, plain_host, functional, functional_host, in_place, in_place_host, not_equal = values
    return dict(
        mib_per_rank=mib,
        relay_used=relay_applies(x, pair, relay_group),
        plain_us=round(plain, 1),
        relay_functional_us=round(functional, 1),
        relay_in_place_us=round(in_place, 1),
        speedup_functional=round(plain / functional, 3),
        speedup_in_place=round(plain / in_place, 3),
        plain_host_us=round(plain_host, 1),
        relay_functional_host_us=round(functional_host, 1),
        relay_in_place_host_us=round(in_place_host, 1),
        bitwise_equal=not_equal == 0,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--mib", nargs="+", type=int, default=[1, 4, 16, 64, 96, 192, 288, 576], help="input MiB per rank"
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--report-csv-path", type=str, default=None)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=10))
    rank, n = dist.get_rank(), dist.get_world_size()
    assert n >= 4 and n % 2 == 0, "needs an even world of at least 4 ranks"
    torch.manual_seed(42 + rank)
    pair = init_device_mesh("cuda", (n // 2, 2), mesh_dim_names=("dp", "ulysses"))["ulysses"].get_group()
    relay_group = dist.new_group(ranks=list(range(n)))

    results = []
    for mib in args.mib:
        row = run_size(mib, pair, relay_group, args.warmup, args.iters)
        if rank == 0:
            print(
                f"{mib:5d} MiB/rank  pair {row['plain_us']:9.1f} us  relay functional "
                f"{row['relay_functional_us']:9.1f} us ({row['speedup_functional']:.2f}x)  in place "
                f"{row['relay_in_place_us']:9.1f} us ({row['speedup_in_place']:.2f}x)  host issue "
                f"{row['plain_host_us']:.0f} / {row['relay_functional_host_us']:.0f} / "
                f"{row['relay_in_place_host_us']:.0f} us  used {row['relay_used']}  "
                f"bitwise equal {row['bitwise_equal']}",
                flush=True,
            )
        results.append(row)

    if rank == 0 and args.report_csv_path:
        with open(args.report_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)

    _barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
