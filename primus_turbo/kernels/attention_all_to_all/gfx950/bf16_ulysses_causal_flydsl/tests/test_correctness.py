###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention_all_to_all/gfx950/bf16_ulysses_causal_flydsl against PyTorch fp32 math.

    python -m primus_turbo.kernels test attention_all_to_all/gfx950/bf16_ulysses_causal_flydsl
    torchrun --nproc_per_node 4 <this file>

Every rank draws the same global q / k / v / dO ``[S, H, D]``, computes causal attention over the whole
sequence in fp32 (by blocks of queries, with the gradients written out: no code shared with the
kernels), takes its tokens under the split (``seq_chunk``) through the Cell and compares out, dq, dk
and dv with the matching rows (relative L2 error: out 1e-2, gradients 2e-2; bf16 inputs and outputs).
Each case runs two forward / backward pairs, which reuse the workspace banks. The saved q / k / v of
the forward must be exact copies (this rank's heads over the sequence). Needs 2 and 4 gfx950 GPUs
(the pytest entry runs the script under torch.distributed.run).
"""

import argparse
import math
import os
import subprocess
import sys
from datetime import timedelta

import pytest

torch = pytest.importorskip("torch") if __name__ != "__main__" else __import__("torch")
import torch.distributed as dist  # noqa: E402

TOL = {"out": 1e-2, "dq": 2e-2, "dk": 2e-2, "dv": 2e-2}
# DeepSeek-V3 / Kimi-K2 YaRN (rotary factor 40, mscale_all_dim 1): mscale ** 2 / sqrt(192)
MLA_SCALE = (0.1 * math.log(40.0) + 1.0) ** 2 * 192**-0.5


def _rel(x, y):
    return ((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-12)).item()


def local_rows(M, n, rank, cs, device):
    """Global positions of ``rank``'s tokens: chunk c of cs tokens lives on rank c % n."""
    t = torch.arange(M, device=device)
    return (t // cs * n + rank) * cs + t % cs


def reference(q, k, v, dout, scale, block=2048):
    """Causal attention over [S, H, D] in fp32 with the gradients for ``dout``: out, dq, dk, dv."""
    S, Hq, _ = q.shape
    Hk = k.shape[1]
    g = Hq // Hk
    qf, dof = q.float().transpose(0, 1), dout.float().transpose(0, 1)  # [H, S, D]
    kf = k.float().repeat_interleave(g, dim=1).transpose(0, 1)
    vf = v.float().repeat_interleave(g, dim=1).transpose(0, 1)
    out = torch.empty(Hq, S, vf.shape[-1], device=q.device)
    dq, dk, dv = torch.empty_like(qf), torch.zeros_like(kf), torch.zeros_like(vf)
    keys = torch.arange(S, device=q.device)
    for lo in range(0, S, block):
        hi = min(lo + block, S)
        qb, kb, vb = qf[:, lo:hi], kf[:, :hi], vf[:, :hi]
        s = (qb @ kb.transpose(1, 2)) * scale
        s = s.masked_fill(keys[:hi][None, :] > torch.arange(lo, hi, device=q.device)[:, None], float("-inf"))
        p = torch.softmax(s, dim=-1)
        o = p @ vb
        out[:, lo:hi] = o
        do = dof[:, lo:hi]
        dv[:, :hi] += p.transpose(1, 2) @ do
        ds = p * (do @ vb.transpose(1, 2) - (do * o).sum(-1, keepdim=True))
        dq[:, lo:hi] = (ds @ kb) * scale
        dk[:, :hi] += (ds.transpose(1, 2) @ qb) * scale
    dk = dk.view(Hk, g, S, -1).sum(1)
    dv = dv.view(Hk, g, S, -1).sum(1)
    return [t.transpose(0, 1) for t in (out, dq, dk, dv)]


def run_case(entry, ctx, hq, hk, d, dv, M, cs, scale, iters=2):
    n, rank = dist.get_world_size(), dist.get_rank()
    dev = torch.device("cuda")
    S = M * n
    tag = f"[ranks={n} hq={hq} hk={hk} d={d}/{dv} M={M} cs={cs}]"
    gen = torch.Generator(device=dev).manual_seed(hq * 1000 + d + M + cs)
    qg = torch.randn(S, hq, d, device=dev, dtype=torch.bfloat16, generator=gen)
    kg = torch.randn(S, hk, d, device=dev, dtype=torch.bfloat16, generator=gen)
    vg = torch.randn(S, hk, dv, device=dev, dtype=torch.bfloat16, generator=gen)
    dog = torch.randn(S, hq, dv, device=dev, dtype=torch.bfloat16, generator=gen)
    rows = local_rows(M, n, rank, cs or M, dev)
    ref = [t[rows] for t in reference(qg, kg, vg, dog, d**-0.5 if scale is None else scale)]
    hq_r, hk_r = hq // n, hk // n
    heads_q, heads_k = slice(rank * hq_r, (rank + 1) * hq_r), slice(rank * hk_r, (rank + 1) * hk_r)
    failures = []
    for it in range(iters):
        q, k, v, do = (t[rows].contiguous() for t in (qg, kg, vg, dog))
        out, saved = entry.forward(q, k, v, ctx=ctx, seq_chunk=cs, softmax_scale=scale)
        grads = entry.backward(do, *saved, ctx=ctx, seq_chunk=cs, softmax_scale=scale)
        torch.cuda.synchronize()
        for name, x, y in (("q_h", saved[0], qg[:, heads_q]), ("k_h", saved[1], kg[:, heads_k]), ("v_h", saved[2], vg[:, heads_k])):
            if not torch.equal(x, y):
                failures.append(f"{tag} it={it} {name}: not this rank's heads over the sequence")
        errs = {name: _rel(x, y) for name, x, y in zip(TOL, (out, *grads), ref)}
        print(f"rank {rank} {tag} it={it}: " + ", ".join(f"{k} {e:.1e}" for k, e in errs.items()), flush=True)
        failures += [f"{tag} it={it} {k} {e:.2e}" for k, e in errs.items() if not e < TOL[k]]
    return failures


def _expect_refused(what, fn):
    try:
        fn()
    except ValueError:
        return []
    return [f"accepted {what}"]


def run_refusals(entry, ctx, n):
    dev = "cuda"

    def t(m, h, d=128, dtype=torch.bfloat16):
        return torch.zeros(m, h, d, device=dev, dtype=dtype)

    M = 1024
    q, k = t(M, 8 * n), t(M, n)
    f = []
    f += _expect_refused("fp16", lambda: entry.forward(t(M, 8 * n, dtype=torch.float16), t(M, n, dtype=torch.float16), t(M, n, dtype=torch.float16), ctx=ctx))
    f += _expect_refused("a non-contiguous q", lambda: entry.forward(t(M, 16 * n)[:, ::2], k, k, ctx=ctx))
    f += _expect_refused("heads that do not divide", lambda: entry.forward(t(M, 8 * n + 1), k, k, ctx=ctx))
    f += _expect_refused("MHA (local heads 1 / 1)", lambda: entry.forward(t(M, n), t(M, n), t(M, n), ctx=ctx))
    f += _expect_refused("head dim 64", lambda: entry.forward(t(M, 8 * n, 64), t(M, n, 64), t(M, n, 64), ctx=ctx))
    f += _expect_refused("896 tokens a rank", lambda: entry.forward(t(896, 8 * n), t(896, n), t(896, n), ctx=ctx))
    f += _expect_refused("8192 tokens a rank", lambda: entry.forward(t(8192, 8 * n), t(8192, n), t(8192, n), ctx=ctx))
    f += _expect_refused("1000 tokens a rank", lambda: entry.forward(t(1000, 8 * n), t(1000, n), t(1000, n), ctx=ctx))
    f += _expect_refused("a seq_chunk not dividing M", lambda: entry.forward(q, k, k, ctx=ctx, seq_chunk=384))
    f += _expect_refused("a seq_chunk of 64", lambda: entry.forward(q, k, k, ctx=ctx, seq_chunk=64))
    f += _expect_refused("a scale for GQA", lambda: entry.forward(q, k, k, ctx=ctx, softmax_scale=0.1))
    f += _expect_refused("an MLA seq_chunk of 128", lambda: entry.forward(t(M, 8 * n, 192), t(M, 8 * n, 192), t(M, 8 * n, 128), ctx=ctx, seq_chunk=128))
    f += _expect_refused("a released context", lambda: entry.forward(q, k, k, ctx=entry.MegaAttnContext.__new__(entry.MegaAttnContext)))
    small = entry.create_context(dist.group.WORLD, 1 << 16)
    f += _expect_refused("a call larger than the context", lambda: entry.forward(q, k, k, ctx=small))
    small.destroy()
    if n == 4:
        sub = dist.new_group([0, 1, 2])
        if dist.get_rank() < 3:
            f += _expect_refused("a group of 3", lambda: entry.create_context(sub, 1 << 20))
    return f


def run_suite():
    from primus_turbo.kernels.attention_all_to_all.gfx950.bf16_ulysses_causal_flydsl.src import entry

    n = dist.get_world_size()
    # (hq, hk, d, dv, M, seq_chunk, scale): main's head layouts (GQA at 1 and 2 kv heads a rank, MLA at 8
    # and 16 heads a rank), every split (striped 128 / 256 / 512, contiguous), the token bounds
    cases = [
        (8 * n, n, 128, 128, 1024, 128, None),
        (8 * n, n, 128, 128, 4096, 512, None),
        (8 * n, 2 * n, 128, 128, 2048, 256, None),
        (8 * n, 2 * n, 128, 128, 1024, 0, None),
        (8 * n, 8 * n, 192, 128, 1024, 256, MLA_SCALE),
        (8 * n, 8 * n, 192, 128, 2048, 512, None),
        (16 * n, 16 * n, 192, 128, 1024, 0, MLA_SCALE),
    ]
    if n == 2:
        cases.append((32, 4, 128, 128, 1024, 256, None))  # 16 / 2 heads a rank
    need = max(entry.context_bytes(n, M, hq, hk, d, dv) for hq, hk, d, dv, M, _, _ in cases)
    ctx = entry.create_context(dist.group.WORLD, need)
    failures = []
    for case in cases:
        failures += run_case(entry, ctx, *case)
    failures += run_refusals(entry, ctx, n)
    ctx.destroy()
    gathered = [None] * n
    dist.all_gather_object(gathered, failures)
    if dist.get_rank() == 0:
        flat = [f"rank {r}: {x}" for r, fs in enumerate(gathered) for x in fs]
        print("\n".join(flat) if flat else f"Ulysses all-to-all attention: all cases passed (ranks={n})", flush=True)
    return not any(gathered)


def main():
    argparse.ArgumentParser().parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    ok = run_suite()
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if ok else 1)


def _skip_reason(world_size):
    if not torch.cuda.is_available():
        return "needs a GPU"
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
        return "written and validated for gfx950"
    if torch.cuda.device_count() < world_size:
        return f"needs {world_size} GPUs"
    return None


@pytest.mark.parametrize("world_size", [2, 4])
def test_ulysses_all_to_all_attention(world_size):
    reason = _skip_reason(world_size)
    if reason:
        pytest.skip(reason)
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={world_size}", __file__]
    result = subprocess.run(cmd, timeout=3600)
    assert result.returncode == 0


if __name__ == "__main__":
    main()
