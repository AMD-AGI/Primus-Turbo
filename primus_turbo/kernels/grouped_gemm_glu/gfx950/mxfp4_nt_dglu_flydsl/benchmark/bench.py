###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of grouped_gemm_glu/gfx950/mxfp4_nt_dglu_flydsl. No contract defines this operator yet, so
``python -m primus_turbo.kernels bench`` does not run it and it records nothing; run it as a script on one gfx950 GPU:

    python primus_turbo/kernels/grouped_gemm_glu/gfx950/mxfp4_nt_dglu_flydsl/benchmark/bench.py

For each shape it times the entry (CUDA events, after warm-up, median of rounds), on ragged groups, beside the
unfused baseline:

  torch_bf16   one torch.matmul per group on the dequantized bfloat16 operands, then the GLU (or its gradient) in
               torch, without the quantization of the result; the lengths are given on the host, for free
"""

import statistics

import torch

from primus_turbo.kernels.grouped_gemm_glu.gfx950.mxfp4_nt_dglu_flydsl.src import entry

SHAPES = [  # (g, m, i, k); glu takes k / 128 odd
    (32, 65536, 2880, 2944),  # gpt-oss-120B, 32 experts of a rank (k padded to 128)
    (8, 32768, 2048, 2944),
    (32, 131072, 2880, 2944),
    (16, 65536, 1536, 4224),
    (4, 1024, 256, 384 + 512),  # small: launch overhead dominates
    (5, 3000, 960, 1152),  # not multiples of a tile
]
DEV = "cuda"


def _operands(g, m, i, k):
    gen = torch.Generator(device=DEV).manual_seed(7)
    w = torch.rand(g, generator=gen, device=DEV).double() + 0.05
    lens = (w / w.sum() * m).floor().long().tolist()
    lens[0] += m - sum(lens)
    tight = [0]
    for n in lens:
        tight.append(tight[-1] + n)
    m_col = -(-(m + 256 * g) // 256) * 256

    def codes(*shape):
        return torch.randint(0, 256, shape, generator=gen, device=DEV, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)

    def scales(*shape, center=126):
        return torch.randint(center - 2, center + 3, shape, generator=gen, device=DEV, dtype=torch.uint8)

    e8, f4 = torch.float8_e8m0fnu, torch.float4_e2m1fn_x2
    x = dict(a=codes(m, k // 2), a_s=scales(m, k // 32).view(e8), b1=codes(g, 2 * i, k // 2), b2=codes(g, i, k // 2),
             b1_s=scales(g, 2 * i, k // 32, center=121).view(e8), b2_s=scales(g, i, k // 32, center=121).view(e8),
             probs=torch.rand(m, generator=gen, device=DEV) + 0.25, offs=torch.tensor(tight, device=DEV),
             l1=(torch.randn(m, 2 * i, generator=gen, device=DEV)).bfloat16())
    ip, i2p = -(-i // 128) * 128, -(-2 * i // 128) * 128
    x["act"] = (torch.empty(m, ip // 2, device=DEV, dtype=f4), torch.empty(m, ip // 32, device=DEV, dtype=e8),
                torch.empty(i, m_col // 2, device=DEV, dtype=f4), torch.empty(i, m_col // 32, device=DEV, dtype=e8))
    x["grad"] = (torch.empty(m, i2p // 2, device=DEV, dtype=f4), torch.empty(m, i2p // 32, device=DEV, dtype=e8),
                 torch.empty(2 * i, m_col // 2, device=DEV, dtype=f4), torch.empty(2 * i, m_col // 32, device=DEV, dtype=e8))
    x["host"] = (tight, tight)
    return x


_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _deq(codes, scales):
    u = codes.view(torch.uint8).long()
    t = torch.tensor(_E2M1, device=DEV)
    v = torch.stack([t[u & 15], t[u >> 4]], dim=-1).flatten(-2)
    return (v * torch.exp2(scales.view(torch.uint8).float() - 127).repeat_interleave(32, -1)).bfloat16()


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
            entry.run(*common, x["b1"], x["b1_s"], x["probs"], x["offs"], inter, *x["act"])

        def cell_dglu():
            entry.run(*common, x["b2"], x["b2_s"], x["probs"], x["offs"], x["l1"], *x["grad"], gp)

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
