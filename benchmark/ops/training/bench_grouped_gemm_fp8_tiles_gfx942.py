###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One-GPU check of the gfx942 forward tiles of the Triton FP8 tensorwise grouped GEMM
(``grouped_gemm_fp8_heuristic_gfx942``) at the GPT-OSS-20B expert shapes.

For fc1 (N 5760) and fc2 (N 2880), K 2944, four local experts: times the forward kernel with the
default tile (the table emptied), with the table's tile and with a few other tiles, in interleaved
rounds; checks that the outputs are bitwise equal; and checks that forward and backward through
``grouped_gemm_fp8`` are bitwise equal with and without the table. The candidate tiles run with the grid the
kernel sizes for them. Needs gfx942 and --rows of at least MIN_ROWS_PER_GROUP. Writes a JSON to --out.
"""

import argparse
import functools
import json
import os

import torch

import primus_turbo
import primus_turbo.pytorch as turbo
from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
    float8_e4m3,
)
from primus_turbo.pytorch.core.utils import is_gfx942
from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_heuristic_gfx942 as heuristic
from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_kernel as kernel

SHAPES = {"fc1": (5760, 2944), "fc2": (2880, 2944)}
HIDDEN = 2880  # GPT-OSS-20B's hidden size; K 2944 once padded to 128
CANDIDATES = [
    (256, 256, 128),
    (256, 256, 64),
    (256, 128, 128),
    (256, 128, 64),
    (128, 256, 128),
    (128, 128, 128),
]
TABLE = dict(heuristic.GFX942_GG_FP8_TW_FWD_TILES)


def use_tiles(tiles):
    heuristic.GFX942_GG_FP8_TW_FWD_TILES = tiles
    kernel._get_gg_fp8_tw_fwd_config.cache_clear()


def median(xs):
    return sorted(xs)[len(xs) // 2]


def ragged_lens(groups, rows):
    """Uneven group sizes around ``rows``, none below zero."""
    offsets = [1000, -3000, 1500, 500]
    return [max(0, rows + offsets[g % len(offsets)]) for g in range(groups)]


def time_ms(fn, iters, warmup=5):
    for _ in range(warmup):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return median(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=32768, help="rows per expert")
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--out", default="grouped_gemm_fp8_tiles_gfx942.json")
    args = p.parse_args()

    dev = torch.cuda.get_device_properties(0)
    res = {
        "device": dev.gcnArchName,
        "cus": dev.multi_processor_count,
        "turbo": getattr(primus_turbo, "__version__", "?"),
        "is_gfx942": is_gfx942(),
        "rows": args.rows,
        "groups": args.groups,
        "shapes": {},
    }
    if not is_gfx942():
        raise SystemExit("not gfx942: the table does not apply here")
    if args.rows < heuristic.MIN_ROWS_PER_GROUP:
        raise SystemExit(f"--rows below {heuristic.MIN_ROWS_PER_GROUP}: the table does not apply")
    try:
        run(args, res)
    finally:
        use_tiles(TABLE)
        GlobalBackendManager.reset()
    parent = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(parent, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {args.out}")


def run(args, res):
    G, R = args.groups, args.rows
    fp8 = float8_e4m3
    gen = torch.Generator(device="cuda").manual_seed(0)
    for name, (N, K) in SHAPES.items():
        a = (torch.randn(G * R, K, device="cuda", generator=gen) * 2).to(fp8)
        b = (torch.randn(G, N, K, device="cuda", generator=gen) * 2).to(fp8)
        sa = torch.tensor(0.01, device="cuda")
        sb = torch.tensor(0.02, device="cuda")
        offs = torch.arange(G + 1, device="cuda", dtype=torch.int64) * R

        call = functools.partial(
            kernel.grouped_gemm_fp8_tensorwise_triton_kernel, a, b, sa, sb, offs, trans_b=True
        )

        # Interleaved rounds, so clock ramp or a neighbour on the GPU hits every tile alike.
        arms = {"default": {}, "table": TABLE}
        arms.update({"x".join(map(str, t)): {(N, K): t} for t in CANDIDATES})
        outs, times, errors = {}, {k: [] for k in arms}, {}
        for k, tiles in arms.items():
            use_tiles(tiles)
            try:
                outs[k] = call()
                time_ms(call, 3, warmup=20)
            except Exception as e:  # a candidate tile that does not compile or fit is reported, not fatal
                if k in ("default", "table"):
                    raise
                errors[k] = repr(e)[:300]
        for _ in range(args.rounds):
            for k, tiles in arms.items():
                if k in errors:
                    continue
                use_tiles(tiles)
                times[k].append(time_ms(call, args.iters, warmup=3))
        use_tiles(TABLE)

        cand = {
            k: (
                {"error": errors[k]}
                if k in errors
                else {
                    "ms": median(times[k]),
                    "rounds": times[k],
                    "bitwise": bool(torch.equal(outs[k], outs["default"])),
                }
            )
            for k in arms
        }
        res["shapes"][name] = {
            "N": N,
            "K": K,
            "table_tile": TABLE.get((N, K)),
            "default_ms": cand["default"].get("ms"),
            "table_ms": cand["table"].get("ms"),
            "ratio": (
                cand["table"]["ms"] / cand["default"]["ms"]
                if "ms" in cand["table"] and "ms" in cand["default"]
                else None
            ),
            "bitwise": cand["table"].get("bitwise"),
            "candidates": cand,
        }
        print(
            name, json.dumps({k: v for k, v in res["shapes"][name].items() if k != "candidates"}), flush=True
        )
        del a, b, outs, call

    # Through the public op on Triton, forward and backward, with uneven groups, HYBRID and E4M3.
    lens = torch.tensor(ragged_lens(G, R), device="cuda", dtype=torch.int64)
    e2e = {}
    GlobalBackendManager.set_grouped_gemm_backend(BackendType.TRITON)
    for fmt in (Format.E4M3, Format.HYBRID):
        cfg = Float8QuantConfig(format=fmt, granularity=ScalingGranularity.TENSORWISE)
        for name, (N, _) in SHAPES.items():
            x = torch.randn(int(lens.sum()), HIDDEN, device="cuda", dtype=torch.bfloat16, generator=gen)
            w = torch.randn(G, N, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=gen) / HIDDEN**0.5
            dy = torch.randn(int(lens.sum()), N, device="cuda", dtype=torch.bfloat16, generator=gen)
            outs = []
            for tiles in ({}, TABLE):
                use_tiles(tiles)
                xg, wg = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
                y = turbo.ops.grouped_gemm_fp8(xg, wg, lens, trans_b=True, config=cfg)
                y.backward(dy)
                torch.cuda.synchronize()
                outs.append((y.detach(), xg.grad, wg.grad))
            e2e[f"{fmt.name}/{name}"] = {
                "fwd_bitwise": bool(torch.equal(outs[0][0], outs[1][0])),
                "dgrad_bitwise": bool(torch.equal(outs[0][1], outs[1][1])),
                "wgrad_bitwise": bool(torch.equal(outs[0][2], outs[1][2])),
            }
            print(f"{fmt.name}/{name}", e2e[f"{fmt.name}/{name}"], flush=True)
    res["public_op"] = e2e


if __name__ == "__main__":
    main()
