###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm_glu/gfx950/fp8_tensorwise_flydsl. No contract defines this operator yet, so
``python -m primus_turbo.kernels bench`` does not run it and it records nothing; run it as a script on one gfx950 GPU:

    python primus_turbo/kernels/grouped_gemm_glu/gfx950/fp8_tensorwise_flydsl/benchmark/bench.py

For each shape it times both entries (CUDA events, after warm-up, median of rounds), on ragged groups, beside the
unfused baseline:

  torch_bf16   one torch.matmul per group on the dequantized bfloat16 operands, then the GLU (or its gradient) in
               torch; the lengths are given on the host, for free
"""

import statistics

import torch

from primus_turbo.kernels.grouped_gemm_glu.gfx950.fp8_tensorwise_flydsl.src import entry

SHAPES = [  # (g, m, i, k)
    (8, 32768, 2048, 7168),  # DeepSeek-V3, 8 experts of a rank, 4096 tokens each
    (32, 131072, 2048, 7168),  # 32 experts
    (32, 65536, 2880, 2880),  # gpt-oss-120B, 32 experts of a rank
    (16, 65536, 1536, 4096),  # Qwen3-235B-like
    (4, 1024, 256, 256),  # small: launch overhead dominates
    (5, 3000, 1000, 1000),  # not multiples of a tile
]
DEV = "cuda"


def _operands(g, m, i, k):
    gen = torch.Generator(device=DEV).manual_seed(7)
    w = torch.rand(g, generator=gen, device=DEV).double() + 0.05
    lens = (w / w.sum() * m).floor().long()
    lens[0] += m - int(lens.sum())
    offs = torch.zeros(g + 1, device=DEV, dtype=torch.int64)
    offs[1:] = torch.cumsum(lens, 0)

    def q(x):
        s = 448.0 / x.abs().amax().float()
        return (x * s).to(torch.float8_e4m3fn), (1.0 / s).reshape(1).float()

    a, sa = q(torch.randn(m, k, generator=gen, device=DEV) * 0.1)
    b1, sb1 = q(torch.randn(g, 2 * i, k, generator=gen, device=DEV) * 0.3)
    b2, sb2 = q(torch.randn(g, k, i, generator=gen, device=DEV) * 0.02)
    probs = torch.rand(m, generator=gen, device=DEV) + 0.25
    l1 = (torch.randn(m, 2 * i, generator=gen, device=DEV) * 1.5).bfloat16()
    return a, sa, b1, sb1, b2, sb2, probs, offs, l1, offs.tolist()


def _time(fn, rounds=9):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    fn()
    en.record()
    torch.cuda.synchronize()
    n = max(3, min(200, int(2.0 / max(st.elapsed_time(en), 1e-3))))
    times = []
    for _ in range(rounds):
        st.record()
        for _ in range(n):
            fn()
        en.record()
        torch.cuda.synchronize()
        times.append(st.elapsed_time(en) / n * 1000.0)
    return statistics.median(times)


def main():
    print(f"{'shape (g, m, i, k)':28} {'entry':6} {'cell us':>10} {'torch_bf16 us':>14}")
    for g, m, i, k in SHAPES:
        a, sa, b1, sb1, b2, sb2, probs, offs, l1, host = _operands(g, m, i, k)
        inter, act = torch.empty(m, 2 * i, device=DEV, dtype=torch.bfloat16), torch.empty(m, i, device=DEV, dtype=torch.bfloat16)
        out, gp = torch.empty_like(l1), torch.empty(m, device=DEV)
        a16, w1, w2 = (a.float() * sa).bfloat16(), (b1.float() * sb1).bfloat16(), (b2.float() * sb2).bfloat16()

        def torch_glu():
            for j in range(g):
                lo, hi = host[j], host[j + 1]
                y = a16[lo:hi] @ w1[j].T
                inter[lo:hi] = y
                act[lo:hi] = torch.nn.functional.silu(y[:, :i]) * y[:, i:] * probs[lo:hi, None]

        def torch_dglu():
            for j in range(g):
                lo, hi = host[j], host[j + 1]
                d = (a16[lo:hi] @ w2[j]).float()
                gt, up = l1[lo:hi, :i].float(), l1[lo:hi, i:].float()
                s = torch.sigmoid(gt)
                f = gt * s
                gp[lo:hi] = (d * f * up).sum(1)
                d = d * probs[lo:hi, None]
                out[lo:hi, :i] = d * up * (s + gt * s * (1 - s))
                out[lo:hi, i:] = d * f

        rows = {
            "glu": (lambda: entry.glu(a, sa, b1, sb1, probs, offs, inter, act), torch_glu),
            "dglu": (lambda: entry.dglu(a, sa, b2, sb2, probs, offs, l1, out, gp), torch_dglu),
        }
        for name, (cell, base) in rows.items():
            print(f"{str((g, m, i, k)):28} {name:6} {_time(cell):10.1f} {_time(base):14.1f}", flush=True)


if __name__ == "__main__":
    main()
