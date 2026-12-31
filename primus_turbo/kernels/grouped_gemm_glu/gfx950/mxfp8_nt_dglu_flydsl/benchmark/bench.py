###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm_glu/gfx950/mxfp8_nt_dglu_flydsl. No contract defines this operator yet, so
``python -m primus_turbo.kernels bench`` does not run it and it records nothing; run it as a script on one gfx950 GPU:

    python primus_turbo/kernels/grouped_gemm_glu/gfx950/mxfp8_nt_dglu_flydsl/benchmark/bench.py

For each shape it times the entry (CUDA events, after warm-up, median of rounds), on ragged groups, beside the
unfused baseline:

  torch_bf16   one torch.matmul per group on the dequantized bfloat16 operands, then the GLU (or its gradient) in
               torch, without the quantization of the result; the lengths are given on the host, for free
"""

import statistics

import torch

from primus_turbo.kernels.grouped_gemm_glu.gfx950.mxfp8_nt_dglu_flydsl.src import entry

SHAPES = [  # (g, m, i, k)
    (8, 32768, 2048, 7168),  # DeepSeek-V3, 8 experts of a rank, 4096 tokens each
    (32, 131072, 2048, 7168),  # 32 experts
    (32, 65536, 2880, 2944),  # gpt-oss-120B, 32 experts of a rank (k padded to 128)
    (16, 65536, 1536, 4096),  # Qwen3-235B-like
    (4, 1024, 256, 256),  # small: launch overhead dominates
    (5, 3000, 960, 1152),  # not multiples of a tile
]
DEV = "cuda"


def _operands(g, m, i, k):
    gen = torch.Generator(device=DEV).manual_seed(7)
    w = torch.rand(g, generator=gen, device=DEV).double() + 0.05
    lens = (w / w.sum() * m).floor().long().tolist()
    lens[0] += m - sum(lens)
    rows, tight = [0], [0]
    for n in lens:
        rows.append(rows[-1] + -(-n // 64) * 64)
        tight.append(tight[-1] + n)
    m_pad, m_col = -(-(m + 64 * g) // 64) * 64, -(-(m + 128 * g) // 128) * 128

    def codes(*shape):
        return (torch.randn(shape, generator=gen, device=DEV) * 8).to(torch.float8_e4m3fn)

    def scales(*shape, center=124):
        return torch.randint(center - 2, center + 3, shape, generator=gen, device=DEV, dtype=torch.uint8)

    e8, f8 = torch.float8_e8m0fnu, torch.float8_e4m3fn
    x = dict(a=codes(m_pad, k), a_s=scales(m_pad, k // 32).view(e8), b1=codes(g, 2 * i, k), b2=codes(g, i, k),
             b1_s=scales(g, 2 * i, k // 32, center=118).view(e8), b2_s=scales(g, i, k // 32, center=118).view(e8),
             probs=torch.rand(m, generator=gen, device=DEV) + 0.25, offs=torch.tensor(rows, device=DEV),
             offs_out=torch.tensor(tight, device=DEV), l1=(torch.randn(m, 2 * i, generator=gen, device=DEV)).bfloat16())
    ip, i2p = -(-i // 128) * 128, -(-2 * i // 128) * 128
    x["act"] = (torch.empty(m_pad, ip, device=DEV, dtype=f8), torch.empty(m_pad, ip // 32, device=DEV, dtype=e8),
                torch.empty(i, m_col, device=DEV, dtype=f8), torch.empty(i, m_col // 32, device=DEV, dtype=e8))
    x["grad"] = (torch.empty(m_pad, i2p, device=DEV, dtype=f8), torch.empty(m_pad, i2p // 32, device=DEV, dtype=e8),
                 torch.empty(2 * i, m_col, device=DEV, dtype=f8), torch.empty(2 * i, m_col // 32, device=DEV, dtype=e8))
    x["host"] = (rows, tight)
    return x


def _deq(codes, scales):
    return (codes.float() * torch.exp2(scales.view(torch.uint8).float() - 127).repeat_interleave(32, -1)).bfloat16()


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
        x = _operands(g, m, i, k)
        inter = torch.empty(m, 2 * i, device=DEV, dtype=torch.bfloat16)
        gp = torch.empty(m, device=DEV)
        common = (x["a"], x["a_s"])
        a16 = _deq(x["a"], x["a_s"])
        w1, w2 = _deq(x["b1"], x["b1_s"]), _deq(x["b2"], x["b2_s"])
        rows, tight = x["host"]
        rows_of = [(rows[j], tight[j], tight[j + 1] - tight[j]) for j in range(g)]

        def cell_glu():
            entry.run(*common, x["b1"], x["b1_s"], x["probs"], x["offs"], x["offs_out"], inter, *x["act"])

        def cell_dglu():
            entry.run(*common, x["b2"], x["b2_s"], x["probs"], x["offs"], x["offs_out"], x["l1"], *x["grad"], gp)

        def torch_glu():
            for j, (r, t, n) in enumerate(rows_of):
                y = a16[r : r + n] @ w1[j].T
                inter[t : t + n] = y
                torch.nn.functional.silu(y[:, :i]) * y[:, i:] * x["probs"][t : t + n, None]

        def torch_dglu():
            for j, (r, t, n) in enumerate(rows_of):
                d = (a16[r : r + n] @ w2[j].T).float()
                gt, up = x["l1"][t : t + n, :i].float(), x["l1"][t : t + n, i:].float()
                s = torch.sigmoid(gt)
                f = gt * s
                gp[t : t + n] = (d * f * up).sum(1)
                d = d * x["probs"][t : t + n, None]
                torch.cat([d * up * (s + gt * s * (1 - s)), d * f], dim=1)

        for name, cell, base in (("dglu", cell_dglu, torch_dglu),):
            print(f"{str((g, m, i, k)):28} {name:6} {_time(cell):10.1f} {_time(base):14.1f}", flush=True)


if __name__ == "__main__":
    main()
