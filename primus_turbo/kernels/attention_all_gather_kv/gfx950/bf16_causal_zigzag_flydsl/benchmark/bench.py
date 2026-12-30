###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Benchmark of attention_all_gather_kv/gfx950/bf16_causal_zigzag_flydsl: the shapes and a driver.

    torchrun --nproc_per_node 4 primus_turbo/kernels/attention_all_gather_kv/gfx950/bf16_causal_zigzag_flydsl/benchmark/bench.py

The operator has no contract, so ``python -m primus_turbo.kernels bench`` cannot time this Cell and it
has no records. Every rank runs the same shapes; each iteration starts after a barrier, the time of a
pass is the median over iterations of the slowest rank (CUDA events). The baseline is what the fused
kernel replaces, on the same ranks: an RCCL all-gather of K / V (zigzag order restored) feeding
torch's SDPA over the gathered keys (one call per local chunk), forward only.
"""

import os
import statistics
import sys

import torch
import torch.distributed as dist

from primus_turbo.kernels.attention_all_gather_kv.gfx950.bf16_causal_zigzag_flydsl.src import entry

# (name, global sequence, batch, hq, hk, d)
SHAPES = [
    ("qwen3_30b_a3b_16k", 16384, 1, 32, 4, 128),
    ("qwen3_30b_a3b_32k", 32768, 1, 32, 4, 128),
    ("llama3_8b_16k", 16384, 1, 32, 8, 128),
    ("llama3_8b_32k", 32768, 1, 32, 8, 128),
    ("gpt_oss_120b_16k", 16384, 1, 64, 8, 64),
    ("llama3_8b_4k_b2", 4096, 2, 32, 8, 128),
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


def _sdpa_baseline(q, k, v, n, r, c):
    """all-gather K / V, then each local chunk attends its causal prefix of the gathered sequence"""
    kv = torch.stack((k, v))
    gathered = torch.empty((n,) + kv.shape, dtype=kv.dtype, device=kv.device)
    dist.all_gather_into_tensor(gathered, kv)
    # rank p holds chunks p and 2n-1-p: put the 2n chunks back in sequence order
    chunks = [None] * (2 * n)
    for p in range(n):
        chunks[p], chunks[2 * n - 1 - p] = gathered[p, :, :c], gathered[p, :, c:]
    full = torch.cat(chunks, dim=1)  # [2, S, B, Hk, D]
    g = q.shape[2] // k.shape[2]
    outs = []
    for j, idx in enumerate((r, 2 * n - 1 - r)):
        qj = q[j * c : (j + 1) * c].permute(1, 2, 0, 3)  # [B, Hq, c, D]
        kk = full[0, : (idx + 1) * c].permute(1, 2, 0, 3).repeat_interleave(g, dim=1)
        vv = full[1, : (idx + 1) * c].permute(1, 2, 0, 3).repeat_interleave(g, dim=1)
        mask = torch.ones(c, (idx + 1) * c, dtype=torch.bool, device=q.device).tril(idx * c)
        outs.append(torch.nn.functional.scaled_dot_product_attention(qj, kk, vv, attn_mask=mask))
    return outs


def main(names):
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    n, r = dist.get_world_size(), dist.get_rank()
    shapes = [s for s in SHAPES if not names or s[0] in names]
    ctx = entry.create_context(
        dist.group.WORLD, max(entry.context_bytes(n, s // (2 * n), b, hk, d) for _, s, b, _, hk, d in shapes)
    )
    for name, s, b, hq, hk, d in shapes:
        c = s // (2 * n)
        gen = torch.Generator(device="cuda").manual_seed(r)
        mk = lambda h: torch.randn(2 * c, b, h, d, device="cuda", dtype=torch.bfloat16, generator=gen)  # noqa: E731
        q, k, v, dout = mk(hq), mk(hk), mk(hk), mk(hq)
        saved = entry.forward(q, k, v, ctx=ctx)
        times = {
            "cell fwd": _time(lambda: entry.forward(q, k, v, ctx=ctx, save=False)),
            "cell fwd+save": _time(lambda: entry.forward(q, k, v, ctx=ctx)),
            "cell bwd": _time(lambda: entry.backward(dout, q, saved[2], saved[3], saved[0], saved[1], ctx=ctx)),
            "allgather+sdpa fwd": _time(lambda: _sdpa_baseline(q, k, v, n, r, c)),
        }
        if r == 0:
            print(f"{name} ranks={n}: " + "  ".join(f"{k} {t * 1e3:9.1f} us" for k, t in times.items()), flush=True)
    ctx.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(set(sys.argv[1:]))
