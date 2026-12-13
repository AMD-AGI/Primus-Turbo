###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""E05: GEMM slowdown under concurrent copy traffic on the same GPU (zero/docs/runtime/03).

Times torch GEMMs (hipBLASLt) alone and while a copy load runs: SDMA loads come from a separate
sdma_probe process (`sdma_probe load`), CU loads from blit-kernel copies on a second stream of
this process (HSA_ENABLE_SDMA=0 makes torch copies kernels). One RESULT line per (shape, dtype,
load) with the median GEMM time and the slowdown against no load.

  HSA_ENABLE_SDMA=0 python3 gemm_interference.py --probe /path/sdma_probe [--gpu 0]
"""

import argparse
import json
import subprocess
import time

import torch

LOADS = {
    # name: (kind, sdma_probe load args after <gpu>: dsts engines MiB)
    "none": ("none", None),
    "sdma_local_1eng": ("sdma", ["-1", "0", "256"]),
    "sdma_peer_1eng": ("sdma", ["1", "0", "256"]),
    "sdma_peer3_3eng": ("sdma", ["1,2,3", "0,2,4", "256"]),
    "sdma_peer3_12eng": ("sdma", ["1,2,3", ",".join(str(i) for i in range(12)), "128"]),
    "cu_peer": ("cu", "peer"),
    "cu_peer3": ("cu", "peer3"),
    "cu_local": ("cu", "local"),
}


def gemm_fn(dtype, m, n, k, dev):
    if dtype == "bf16":
        a = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=dev, dtype=torch.bfloat16)
        return lambda: torch.matmul(a, b)
    a = torch.randn(m, k, device=dev).to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device=dev).to(torch.float8_e4m3fn).t()
    one = torch.ones((), device=dev)
    return lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)


def time_gemm(fn, iters, stream):
    with torch.cuda.stream(stream):
        for _ in range(5):
            fn()
        ev = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)
        ]
        for s, e in ev:
            s.record(stream)
            fn()
            e.record(stream)
    stream.synchronize()
    t = sorted(s.elapsed_time(e) for s, e in ev)
    return t[len(t) // 2]


def cu_load_start(mode, gpu, stream, mib=256, reps=400):
    """Enqueues `reps` blit-kernel copies on `stream`; returns the tensors (keep them alive)."""
    n = mib * (1 << 20) // 2
    dsts = {"local": [gpu], "peer": [1], "peer3": [1, 2, 3]}[mode]
    src = torch.empty(n, dtype=torch.bfloat16, device=f"cuda:{gpu}")
    outs = [torch.empty(n, dtype=torch.bfloat16, device=f"cuda:{d}") for d in dsts]
    with torch.cuda.stream(stream):
        for r in range(reps):
            outs[r % len(outs)].copy_(src, non_blocking=True)
    return src, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--loads", default=",".join(LOADS))
    ap.add_argument("--shapes", default="8192x8192x8192,4096x7168x2048,16384x2048x7168")
    ap.add_argument("--dtypes", default="bf16,fp8")
    args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    torch.cuda.set_device(dev)
    gs = torch.cuda.Stream(dev)
    ls = torch.cuda.Stream(dev)
    for d in range(torch.cuda.device_count()):
        torch.empty(1, device=f"cuda:{d}")
    shapes = [tuple(int(x) for x in s.split("x")) for s in args.shapes.split(",")]
    for dtype in args.dtypes.split(","):
        for m, n, k in shapes:
            try:
                fn = gemm_fn(dtype, m, n, k, dev)
                fn()
            except Exception as e:  # e.g. fp8 GEMM unsupported by this torch build
                print(
                    "RESULT "
                    + json.dumps(
                        {
                            "exp": "gemm_interference",
                            "dtype": dtype,
                            "shape": [m, n, k],
                            "error": str(e)[:200],
                        }
                    ),
                    flush=True,
                )
                continue
            base = None
            for name in args.loads.split(","):
                kind, spec = LOADS[name]
                proc, keep, load_bw = None, None, None
                if kind == "sdma":
                    proc = subprocess.Popen(
                        [args.probe, "load", str(args.gpu), *spec, "4"], stdout=subprocess.PIPE, text=True
                    )
                    assert proc.stdout.readline().strip() == "LOAD_READY"
                    time.sleep(0.3)
                elif kind == "cu":
                    keep = cu_load_start(spec, args.gpu, ls)
                    time.sleep(0.05)
                t = time_gemm(fn, args.iters, gs)
                if proc:
                    out = proc.communicate(timeout=60)[0]
                    for line in out.splitlines():
                        if line.startswith("RESULT"):
                            load_bw = json.loads(line[7:])["gbps"]
                if keep:
                    ls.synchronize()
                if name == "none":
                    base = t
                tflops = 2 * m * n * k / (t * 1e-3) / 1e12
                print(
                    "RESULT "
                    + json.dumps(
                        {
                            "exp": "gemm_interference",
                            "dtype": dtype,
                            "shape": [m, n, k],
                            "load": name,
                            "gemm_ms": round(t, 4),
                            "tflops": round(tflops, 1),
                            "slowdown_pct": round(100 * (t / base - 1), 2) if base else None,
                            "sdma_load_gbps_whole_run": load_bw,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
