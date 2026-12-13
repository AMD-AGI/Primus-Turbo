###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* GEMM tile (``zero/csrc/gemm``) alone on one GPU: the baseline metric of its optimization,
on the GEMMs the Zero* collective GEMMs run in training.

For every layer of Primus-Turbo's benchmark/ops/training/bench_ag_gemm_gfx1250.py (``all_gather(a) @
w.T``: ``seq`` gathered rows, this rank's ``N / tp`` weight rows) and bench_gemm_rs_gfx1250.py (``a @ w.T``
before the reduce-scatter: ``seq`` rows, ``K / tp`` input features), AG_LAYERS and RS_LAYERS here, and every ``--seq``, columns (us, the
launch queued behind a GPU sleep so host time is hidden, median of iterations; TFLOPS from the median):

    hip       ``zero_gemm`` on the default tile (or ``--tile``)
    hip_op    the HIP Zero* op of the row (``zero_ag_gemm`` / ``zero_gemm_rs``) on a group of this process
              alone, where it is its GEMM launch: no peer pieces to push or wait for
    fly_op    the same op of the FlyDSL Zero* backend, on its default tile
    flydsl    FlyDSL's grouped NT GEMM on one group (``grouped_gemm_bf16_nt_flydsl_kernel``)
    blaslt    ``torch.matmul`` (hipBLASLt)
    fly/hip   fly_op / hip_op: above 1, the HIP launch is faster
    hip_tf    TFLOPS of ``hip``
    err       max abs difference of ``hip`` and ``hip_op`` from ``blaslt``
    ferr      the same of ``fly_op``

The FlyDSL columns (Primus-Turbo's backend) are skipped with ``--no-flydsl`` or without Primus-Turbo. A column whose op fails on a shape shows nan.
``--json`` prints one JSON line per shape, the record a kernel-optimize campaign compares rounds by;
``geomean`` closes the table (hip us and TFLOPS, hip_op, fly_op and fly/hip).

    python zero/benchmark/gemm/bench_zero_gemm_tile.py [--tp 4] [--seq 16384 32768] [--json]
"""

import argparse
import importlib.util
import json
import math
import statistics

import torch
import torch.distributed as dist
from primus_zero.collective_gemm import zero_ag_gemm, zero_gemm_rs
from primus_zero.gemm import gemm_tiles, zero_gemm

# the layers of Primus-Turbo's gfx1250 AG / RS benches; keep them the same
# (name, hidden, column-parallel output features before the TP split)
AG_LAYERS = {
    "llama3-70b qkv": (8192, (64 + 2 * 8) * 128),
    "llama3-70b gate_up": (8192, 2 * 28672),
    "llama3-8b qkv": (4096, (32 + 2 * 8) * 128),
    "llama3-8b gate_up": (4096, 2 * 14336),
    "qwen2.5-32b gate_up": (5120, 2 * 27648),
}
# (name, hidden = output features, row-parallel input features before the TP split)
RS_LAYERS = {
    "llama3-70b o_proj": (8192, 8192),
    "llama3-70b down": (8192, 28672),
    "llama3-8b o_proj": (4096, 4096),
    "llama3-8b down": (4096, 14336),
    "qwen2.5-32b down": (5120, 27648),
}


def timeit(fn, warmup=5, iters=30):
    times = []
    for it in range(warmup + iters):
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(2_000_000)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        if it >= warmup:
            times.append(start.elapsed_time(end) * 1e3)
    return statistics.median(times)


def _try(fn):
    try:
        return fn()
    except Exception as e:  # a column an op cannot serve stays nan
        print(f"  ({type(e).__name__}: {str(e).splitlines()[0][:120]})")
        return float("nan")


def shapes(tp, seqs):
    """(layer, seq, M, N, K) of every GEMM the collective benches run at this TP size."""
    for layer, (K, n_total) in AG_LAYERS.items():
        for seq in seqs:
            yield f"ag {layer}", seq, seq, n_total // tp, K
    for layer, (N, k_total) in RS_LAYERS.items():
        for seq in seqs:
            yield f"rs {layer}", seq, seq, N, k_total // tp


def one_rank_group():
    if not dist.is_initialized():
        dist.init_process_group(
            "nccl",
            store=dist.HashStore(),
            rank=0,
            world_size=1,
            device_id=torch.device("cuda", torch.cuda.current_device()),
        )
    return dist.group.WORLD


def _err(x, ref):
    return (x.float() - ref.float()).abs().max().item()


def bench_shape(op, M, N, K, tile, group, flydsl):
    # real data: a GEMM over zeros draws less power and runs faster on MI455X
    a = (torch.randn(M, K, device="cuda") * 0.02).bfloat16()
    w = (torch.randn(N, K, device="cuda") * 0.02).bfloat16()
    out = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    ref = torch.empty_like(out)
    nan = float("nan")
    t = dict.fromkeys(COLS, nan)
    t["blaslt"] = _try(lambda: timeit(lambda: torch.matmul(a, w.t(), out=ref)))
    t["hip"] = _try(lambda: timeit(lambda: zero_gemm(a, w, out=out, tile=tile)))
    t["hip_tf"] = 2 * M * N * K / (t["hip"] * 1e-6) / 1e12
    hip_op = zero_ag_gemm if op == "ag" else zero_gemm_rs
    t["hip_op"] = _try(lambda: timeit(lambda: hip_op(a, w, group, out=out, tile=tile)))
    t["err"] = _try(
        lambda: max(_err(zero_gemm(a, w, tile=tile), ref), _err(hip_op(a, w, group, tile=tile), ref))
    )
    if flydsl:
        from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import zero_collective_gemm as fly
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
            grouped_gemm_bf16_nt_flydsl_kernel,
        )

        fly_op = fly.zero_ag_gemm if op == "ag" else fly.zero_gemm_rs
        t["fly_op"] = _try(lambda: timeit(lambda: fly_op(a, w, group, out=out)))
        t["ferr"] = _try(lambda: _err(fly_op(a, w, group), ref))
        t["fly/hip"] = t["fly_op"] / t["hip_op"]
        w3 = w.unsqueeze(0)
        offs = torch.tensor([0, M], dtype=torch.int64, device="cuda")
        t["flydsl"] = _try(lambda: timeit(lambda: grouped_gemm_bf16_nt_flydsl_kernel(a, w3, offs)))
    return t


COLS = ("hip", "hip_op", "fly_op", "flydsl", "blaslt", "fly/hip", "hip_tf", "err", "ferr")
FORMATS = {"fly/hip": ".2f", "err": ".3g", "ferr": ".3g"}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tp", type=int, default=4, help="tensor-parallel size the shapes are split for")
    parser.add_argument(
        "--seq", nargs="+", type=int, default=[16384, 32768], help="tokens of the whole sequence"
    )
    parser.add_argument(
        "--tile",
        nargs=5,
        type=int,
        default=None,
        help="tile_m tile_n tile_k warps_m warps_n (default: the first)",
    )
    parser.add_argument(
        "--layers", nargs="+", default=None, help="only these rows (substring match on the name)"
    )
    parser.add_argument("--no-flydsl", action="store_true", help="skip the FlyDSL column")
    parser.add_argument("--json", action="store_true", help="also print one JSON line per shape")
    args = parser.parse_args()
    flydsl = not args.no_flydsl and importlib.util.find_spec("primus_turbo") is not None
    tile = tuple(args.tile) if args.tile else gemm_tiles()[0]
    group = one_rank_group()
    print(f"tile {tile}, tp {args.tp}")
    print(f"{'layer':<26}{'seq':>7}{'M':>7}{'N':>7}{'K':>6}" + "".join(f"{c:>9}" for c in COLS))
    seen = {c: [] for c in ("hip", "hip_tf", "hip_op", "fly_op", "fly/hip", "blaslt", "hip/blaslt")}
    for layer, seq, M, N, K in shapes(args.tp, args.seq):
        if args.layers and not any(s in layer for s in args.layers):
            continue
        t = bench_shape(layer[:2], M, N, K, tile, group, flydsl)
        t["hip/blaslt"] = t["hip"] / t["blaslt"]
        row = "".join(f"{t[c]:>9{FORMATS.get(c, '.1f')}}" for c in COLS)
        print(f"{layer:<26}{seq:>7}{M:>7}{N:>7}{K:>6}" + row, flush=True)
        if args.json:
            print("JSON " + json.dumps(dict(layer=layer, seq=seq, tp=args.tp, M=M, N=N, K=K, tile=tile, **t)))
        for c, values in seen.items():
            if math.isfinite(t[c]):
                values.append(t[c])
        torch.cuda.empty_cache()
    g = {c: statistics.geometric_mean(v) if v else float("nan") for c, v in seen.items()}
    print(
        f"geomean hip {g['hip']:.1f} us, {g['hip_tf']:.1f} TFLOPS; hip_op {g['hip_op']:.1f} us, "
        f"fly_op {g['fly_op']:.1f} us, fly/hip {g['fly/hip']:.2f}; hipBLASLt {g['blaslt']:.1f} us, "
        f"hip/hipBLASLt {g['hip/blaslt']:.3f}"
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
