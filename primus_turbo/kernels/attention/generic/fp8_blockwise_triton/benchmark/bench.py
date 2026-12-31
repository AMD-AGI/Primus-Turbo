###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention/generic/fp8_blockwise_triton against torch's bf16 scaled_dot_product_attention, in one run.

    python primus_turbo/kernels/attention/generic/fp8_blockwise_triton/benchmark/bench.py

No contract (dispatch/attention/contracts/) exists yet, so ``python -m primus_turbo.kernels bench`` cannot time
this Cell and it has no records; this script is the Cell's own. Each shape is checked against the baseline first
(relative error of out below 0.1: the Cell quantizes), then the forward and the backward of the Cell and of the baseline are timed
interleaved (median of CUDA-event timings after a warm-up that includes Triton's compilation). Needs one GPU of the
Cell's archs that nothing else uses.
"""

import statistics

import torch
import torch.nn.functional as F

from primus_turbo.kernels.attention.generic.fp8_blockwise_triton.src.entry import bwd, fwd
from primus_turbo.kernels.attention.generic.fp8_blockwise_triton.src.quantize import quantize_blockwise

SHAPES = [  # (b, sq, sk, hq, hk, dqk, dv, causal)
    *[(16384 // s, s, s, 32, 8, 128, 128, c) for s in (1024, 2048, 4096, 8192) for c in (False, True)],  # Llama-3 8B
    *[(16384 // s, s, s, 64, 8, 128, 128, c) for s in (1024, 4096) for c in (False, True)],  # Llama-3 70B
]
WARMUP, REPEAT = 3, 20


def _time(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(REPEAT):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _sdpa(q, k, v, causal):
    # SDPA's causal mask is top-left aligned; the shapes here are square, where both agree.
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal, enable_gqa=True
    ).transpose(1, 2)


def main():
    torch.manual_seed(0)
    print(f"{'shape':>44} {'cell fwd':>9} {'sdpa fwd':>9} {'cell bwd':>9} {'sdpa bwd':>9}  (ms)")
    for b, sq, sk, hq, hk, dqk, dv, causal in SHAPES:
        q = torch.randn(b, sq, hq, dqk, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(b, sk, hk, dqk, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(b, sk, hk, dv, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ops = [x for t in (q, k, v) for x in quantize_blockwise(t.detach())]
        out, lse = fwd(*ops, causal=causal)
        ref = _sdpa(q, k, v, causal)
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        do = torch.randn_like(out)
        label = f"b{b} sq{sq} sk{sk} hq{hq} hk{hk} d{dqk}/{dv} {'causal' if causal else 'full'}"
        if err > 0.1:
            print(f"{label:>44} FAILED the check against the baseline: {err:.3g}")
            continue
        t_fwd = _time(lambda: fwd(*ops, causal=causal))
        t_bwd = _time(lambda: bwd(do, *ops, out, lse, causal=causal))
        s_fwd = _time(lambda: _sdpa(q, k, v, causal))
        y = _sdpa(q, k, v, causal)
        s_bwd = _time(lambda: torch.autograd.grad(y, (q, k, v), do, retain_graph=True))
        print(f"{label:>44} {t_fwd:9.3f} {s_fwd:9.3f} {t_bwd:9.3f} {s_bwd:9.3f}")


if __name__ == "__main__":
    main()
