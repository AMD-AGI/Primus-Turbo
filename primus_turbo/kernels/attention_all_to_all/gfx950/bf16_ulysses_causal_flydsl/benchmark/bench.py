###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention_all_to_all/gfx950/bf16_ulysses_causal_flydsl: the shapes and a driver.

    torchrun --nproc_per_node 4 primus_turbo/kernels/attention_all_to_all/gfx950/bf16_ulysses_causal_flydsl/benchmark/bench.py

The operator has no contract, so ``python -m primus_turbo.kernels bench`` cannot time this Cell and it
has no records. Every rank runs the same shapes; each iteration starts after a barrier, the time of a
pass is the median over iterations of the slowest rank (CUDA events). The baseline is what the fused
kernels replace, on the same ranks: RCCL all-to-alls of q / k / v (tokens to heads) around torch's
causal SDPA and the all-to-all of O back, forward only.
"""

import math
import os
import statistics
import sys

import torch
import torch.distributed as dist

from primus_turbo.kernels.attention_all_to_all.gfx950.bf16_ulysses_causal_flydsl.src import entry

MLA_SCALE = (0.1 * math.log(40.0) + 1.0) ** 2 * 192**-0.5
# (name, tokens per rank M, hq, hk, dqk, dv, seq_chunk, scale), the global heads for 4 ranks
SHAPES = [
    ("qwen3_30b_a3b_m4096", 4096, 32, 4, 128, 128, 512, None),
    ("gqa_8x2_m4096", 4096, 32, 8, 128, 128, 0, None),
    ("gqa_8x2_m2048_cs256", 2048, 32, 8, 128, 128, 256, None),
    ("kimi_k2_mla_m4096", 4096, 32, 32, 192, 128, 512, MLA_SCALE),
    ("dsv3_mla_m2048", 2048, 64, 64, 192, 128, 0, MLA_SCALE),
]


def _time(fn, iters=20, warmup=3):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        t = torch.tensor([start.elapsed_time(end)], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        times.append(t.item())
    return statistics.median(times)


def _a2a_sdpa(q, k, v, n, scale):
    """contiguous split: tokens -> heads all-to-all, causal SDPA on this rank's heads, heads -> tokens"""

    def to_heads(x):
        M, H, D = x.shape
        send = x.view(M, n, H // n, D).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        return recv.view(n * M, H // n, D)

    qh, kh, vh = (to_heads(x) for x in (q, k, v))
    g = qh.shape[1] // kh.shape[1]
    o = torch.nn.functional.scaled_dot_product_attention(
        qh.transpose(0, 1), kh.transpose(0, 1).repeat_interleave(g, 0), vh.transpose(0, 1).repeat_interleave(g, 0),
        is_causal=True, scale=scale,
    ).transpose(0, 1)  # fmt: skip
    S, Hr, Dv = o.shape
    send = o.contiguous().view(n, S // n, Hr, Dv)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    return recv.permute(1, 0, 2, 3).reshape(S // n, n * Hr, Dv)


def main(names):
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    n, r = dist.get_world_size(), dist.get_rank()
    shapes = [s for s in SHAPES if not names or s[0] in names]
    ctx = entry.create_context(
        dist.group.WORLD, max(entry.context_bytes(n, M, hq, hk, d, dv) for _, M, hq, hk, d, dv, _, _ in shapes)
    )
    for name, M, hq, hk, d, dv, cs, scale in shapes:
        gen = torch.Generator(device="cuda").manual_seed(r)
        mk = lambda h, dd: torch.randn(M, h, dd, device="cuda", dtype=torch.bfloat16, generator=gen)  # noqa: E731
        q, k, v, dout = mk(hq, d), mk(hk, d), mk(hk, dv), mk(hq, dv)
        out, saved = entry.forward(q, k, v, ctx=ctx, seq_chunk=cs, softmax_scale=scale)
        times = {
            "cell fwd": _time(lambda: entry.forward(q, k, v, ctx=ctx, seq_chunk=cs, softmax_scale=scale)),
            "cell bwd": _time(lambda: entry.backward(dout, *saved, ctx=ctx, seq_chunk=cs, softmax_scale=scale)),
            "a2a+sdpa fwd": _time(lambda: _a2a_sdpa(q, k, v, n, scale)),
        }
        if r == 0:
            print(f"{name} ranks={n}: " + "  ".join(f"{k} {t * 1e3:9.1f} us" for k, t in times.items()), flush=True)
    ctx.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(set(sys.argv[1:]))
