###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Shapes on which sparse_mla/gfx1250/bf16_bwd_flydsl is timed, and a timer for them.

    python primus_turbo/kernels/sparse_mla/gfx1250/bf16_bwd_flydsl/benchmark/bench.py

No contract for sparse_mla exists yet, so ``python -m primus_turbo.kernels bench`` cannot time this Cell and it has
no records. Run alone this file times the Cell's backward per shape on the current GPU (median of rounds, the
first call, which compiles and autotunes, outside the timed region). The baseline, main's implementation of the same
kernels, is not importable from this tree: the comparison with it is run from outside (see the PR).
"""

import importlib
import math
import pathlib
import statistics
import sys

import torch

# (layer, cr, seqlen): DeepSeek-V4 flash (64 heads, index top-k 512) and pro (128 heads, top-k 1024) at training
# lengths, on the three kinds of layer: sliding window only (cr 0), with the indexer's pool (cr 4) and with the
# causal compressed pool (cr 128).
SHAPES = [(layer, cr, s) for layer in ("flash", "pro") for cr in (0, 4, 128) for s in (4096, 8192)]
BASELINES = {}  # main's implementation is timed from outside this tree (see the docstring)


def time_ms(fn, rounds=10, calls=3):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(rounds):
        start.record()
        for _ in range(calls):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / calls)
    return statistics.median(times)


def main():
    cell = pathlib.Path(__file__).resolve().parents[1]
    module = ".".join(cell.parts[cell.parts.index("primus_turbo") :])
    entry = importlib.import_module(module + ".src.entry")
    ref = importlib.import_module(module + ".tests.reference")
    scale = 1.0 / math.sqrt(512)
    for layer, cr, s in SHAPES:
        heads, pool, topk_pool = ref.variant(layer, cr, s)
        q, kv, idx, sink, do = ref.build(cr, heads, s, pool, topk_pool)
        o, lse = ref.reference(q, kv, idx, sink, scale)
        o = o.to(torch.bfloat16)
        fn = lambda: entry.bwd(q, kv, o, do, idx, lse, attn_sink=sink, scale=scale)  # noqa: B023
        fn()
        torch.cuda.synchronize()
        print(f"{layer:5} cr{cr:<3} s{s:<6} topk {idx.shape[1]:5}: {time_ms(fn):8.3f} ms", file=sys.stdout)


if __name__ == "__main__":
    main()
