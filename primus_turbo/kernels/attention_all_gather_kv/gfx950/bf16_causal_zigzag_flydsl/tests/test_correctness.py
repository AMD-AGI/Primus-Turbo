###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention_all_gather_kv/gfx950/bf16_causal_zigzag_flydsl against PyTorch fp32 math.

    python -m primus_turbo.kernels test attention_all_gather_kv/gfx950/bf16_causal_zigzag_flydsl
    torchrun --nproc_per_node 4 <this file> [--quick]

Every rank draws the same global q / k / v / dout, computes causal attention over the whole sequence in
fp32 (by blocks of queries, with the gradients written out: no code shared with the kernels), takes its
zigzag shard (chunks r and 2n-1-r of 2n) through the Cell and compares out, dq, dk and dv with the
matching rows. Tolerances are main's for this kernel, relative L2 error: out 1e-2, gradients 2e-2 (bf16
inputs and outputs; splitting the keys over the ranks changes the accumulation order). Each case runs
three calls with different inputs, all forwards and then the backwards in reverse, as the layers of a
model do: consecutive calls reuse the exchange banks while earlier ones are saved. Needs 2 and 4
gfx950 GPUs (the pytest entry runs the script under torch.distributed.run).
"""

import argparse
import os
import subprocess
import sys
from datetime import timedelta

import pytest

torch = pytest.importorskip("torch") if __name__ != "__main__" else __import__("torch")
import torch.distributed as dist  # noqa: E402

TOL = {"out": 1e-2, "dq": 2e-2, "dk": 2e-2, "dv": 2e-2}
HEADS = {"qwen3_30b_a3b": (32, 4, 128), "llama3_8b": (32, 8, 128), "gpt_oss_120b": (64, 8, 64)}


def _rel(x, y):
    return ((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-12)).item()


def _zigzag(t, n, r):
    c = t.shape[0] // (2 * n)
    return torch.cat((t[r * c : (r + 1) * c], t[(2 * n - 1 - r) * c : (2 * n - r) * c]))


def reference(q, k, v, dout, block=2048):
    """Causal attention over sbhd [S, B, H, D] in fp32 with its gradients for ``dout``: out, dq, dk, dv."""
    S, B, Hq, D = q.shape
    g = Hq // k.shape[2]
    scale = D**-0.5
    qf, dof = q.float(), dout.float()
    kf = k.float().repeat_interleave(g, dim=2)
    vf = v.float().repeat_interleave(g, dim=2)
    out = torch.empty_like(qf)
    dq = torch.empty_like(qf)
    dk = torch.zeros_like(kf)
    dv = torch.zeros_like(vf)
    keys = torch.arange(S, device=q.device)
    for b in range(B):
        for lo in range(0, S, block):
            hi = min(lo + block, S)
            qb = qf[lo:hi, b].transpose(0, 1)  # [H, m, D]
            kb, vb = kf[:hi, b].transpose(0, 1), vf[:hi, b].transpose(0, 1)  # [H, hi, D]
            s = (qb @ kb.transpose(1, 2)) * scale
            keep = keys[:hi][None, :] <= torch.arange(lo, hi, device=q.device)[:, None]
            s = s.masked_fill(~keep, float("-inf"))
            p = torch.softmax(s, dim=-1)
            o = p @ vb
            out[lo:hi, b] = o.transpose(0, 1)
            do = dof[lo:hi, b].transpose(0, 1)
            dv[:hi, b] += (p.transpose(1, 2) @ do).transpose(0, 1)
            dp = do @ vb.transpose(1, 2)
            ds = p * (dp - (do * o).sum(-1, keepdim=True))
            dq[lo:hi, b] = ((ds @ kb) * scale).transpose(0, 1)
            dk[:hi, b] += ((ds.transpose(1, 2) @ qb) * scale).transpose(0, 1)
    Hk = k.shape[2]
    dk = dk.view(S, B, Hk, g, D).sum(3)
    dv = dv.view(S, B, Hk, g, D).sum(3)
    return out, dq, dk, dv


def run_case(entry, ctx, seq, b, heads, layers=3):
    n, r = dist.get_world_size(), dist.get_rank()
    hq, hk, d = HEADS[heads]
    gen = torch.Generator(device="cuda").manual_seed(seq * 31 + b * 7 + hq + d)
    full = lambda h: torch.randn(seq, b, h, d, device="cuda", dtype=torch.bfloat16, generator=gen)  # noqa: E731
    cases = []
    for _ in range(layers):
        q, k, v, dout = full(hq), full(hk), full(hk), full(hq)
        ref = [_zigzag(t, n, r) for t in reference(q, k, v, dout)]
        cases.append([_zigzag(t, n, r).contiguous() for t in (q, k, v, dout)] + [ref])
    fwds = [entry.forward(ql, kl, vl, ctx=ctx) for ql, kl, vl, _, _ in cases]
    grads = [None] * layers
    for i in reversed(range(layers)):
        ql, _, _, dl, _ = cases[i]
        out, lse, sk, sv = fwds[i]
        grads[i] = entry.backward(dl, ql, sk, sv, out, lse, ctx=ctx)
    torch.cuda.synchronize()
    failures = []
    for i, ((_, _, _, _, ref), (out, *_), g) in enumerate(zip(cases, fwds, grads)):
        errs = {name: _rel(x, y) for name, x, y in zip(TOL, (out, *g), ref)}
        tag = f"ranks={n} s={seq} b={b} {heads} layer {i}"
        print(f"rank {r} {tag}: " + ", ".join(f"{k} {e:.1e}" for k, e in errs.items()), flush=True)
        bad = [f"{name} {e:.2e}" for name, e in errs.items() if not e < TOL[name]]
        if bad:
            failures.append(f"{tag}: " + ", ".join(bad))
    return failures


def _expect_refused(what, fn):
    try:
        fn()
    except ValueError:
        return []
    return [f"accepted {what}"]


def run_refusals(entry, ctx, n):
    """Calls outside the claim raise ValueError on every rank before anything is launched."""
    dev = "cuda"
    c = 256

    def t(s, h, d=128, dtype=torch.bfloat16):
        return torch.zeros(s, 1, h, d, device=dev, dtype=dtype)

    q, k = t(2 * c, 32), t(2 * c, 8)
    failures = []
    failures += _expect_refused("fp16", lambda: entry.forward(t(2 * c, 32, dtype=torch.float16), t(2 * c, 8, dtype=torch.float16), t(2 * c, 8, dtype=torch.float16), ctx=ctx))
    failures += _expect_refused("a non-contiguous q", lambda: entry.forward(t(2 * c, 64)[:, :, ::2], k, k, ctx=ctx))
    failures += _expect_refused("chunks of 128", lambda: entry.forward(t(256, 32), t(256, 8), t(256, 8), ctx=ctx))
    failures += _expect_refused("chunks of 320", lambda: entry.forward(t(640, 32), t(640, 8), t(640, 8), ctx=ctx))
    failures += _expect_refused("heads outside the claim", lambda: entry.forward(t(2 * c, 16), k, k, ctx=ctx))
    failures += _expect_refused("an odd group ratio", lambda: entry.forward(q, t(2 * c, 32), t(2 * c, 32), ctx=ctx))
    failures += _expect_refused("chunks of 384 with head dim 64", lambda: entry.forward(t(768, 64, 64), t(768, 8, 64), t(768, 8, 64), ctx=ctx, save=False))
    failures += _expect_refused("head dim 96", lambda: entry.forward(t(2 * c, 32, 96), t(2 * c, 8, 96), t(2 * c, 8, 96), ctx=ctx))
    failures += _expect_refused("batch 3", lambda: entry.forward(torch.zeros(2 * c, 3, 32, 128, device=dev, dtype=torch.bfloat16), torch.zeros(2 * c, 3, 8, 128, device=dev, dtype=torch.bfloat16), torch.zeros(2 * c, 3, 8, 128, device=dev, dtype=torch.bfloat16), ctx=ctx))
    failures += _expect_refused("a sequence above 32768", lambda: entry.forward(t(32768 // n + 256, 32), t(32768 // n + 256, 8), t(32768 // n + 256, 8), ctx=ctx))
    failures += _expect_refused("an odd local sequence", lambda: entry.forward(t(513, 32), t(513, 8), t(513, 8), ctx=ctx))
    failures += _expect_refused("a released context", lambda: entry.forward(q, k, k, ctx=entry.AgkvContext.__new__(entry.AgkvContext)))
    failures += _expect_refused("a backward without saved keys", lambda: entry.backward(q, q, None, None, q, torch.zeros(2, c, 32, device=dev), ctx=ctx))
    small = entry.create_context(dist.group.WORLD, 1 << 16)
    failures += _expect_refused("a call larger than the context", lambda: entry.forward(q, k, k, ctx=small))
    small.destroy()
    if n == 4:
        sub = dist.new_group([0, 1, 2])
        if dist.get_rank() < 3:
            failures += _expect_refused("a group of 3", lambda: entry.create_context(sub, 1 << 20))
    return failures


def run_suite(quick):
    from primus_turbo.kernels.attention_all_gather_kv.gfx950.bf16_causal_zigzag_flydsl.src import entry

    n = dist.get_world_size()
    # (global sequence, batch, heads): the smallest chunk (256), one that is not a multiple of 256, main's
    # quick case for every head layout, batch 2, and the longest sequence
    cases = [(2 * n * 256, 1, "llama3_8b"), (2 * n * 384, 1, "qwen3_30b_a3b"), (2 * n * 768, 1, "gpt_oss_120b")]
    cases += [(4096, 1, h) for h in HEADS]
    if not quick:
        cases += [(4096, 2, "qwen3_30b_a3b"), (32768, 1, "llama3_8b")]
    need = max(entry.context_bytes(n, s // (2 * n), b, HEADS[h][1], HEADS[h][2]) for s, b, h in cases)
    ctx = entry.create_context(dist.group.WORLD, need)
    failures = []
    for seq, b, heads in cases:
        failures += run_case(entry, ctx, seq, b, heads)
    failures += run_refusals(entry, ctx, n)
    ctx.destroy()
    # a context released and created again runs a call from its first epoch
    ctx = entry.create_context(dist.group.WORLD, need)
    failures += run_case(entry, ctx, 4096, 1, "llama3_8b", layers=1)
    ctx.destroy()
    gathered = [None] * n
    dist.all_gather_object(gathered, failures)
    if dist.get_rank() == 0:
        flat = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print("\n".join(flat) if flat else f"all-gather-KV attention: all cases passed (ranks={n})", flush=True)
    return not any(gathered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    ok = run_suite(args.quick)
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
def test_all_gather_kv_attention(world_size):
    reason = _skip_reason(world_size)
    if reason:
        pytest.skip(reason)
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={world_size}", __file__]
    env = dict(os.environ, GPU_MAX_HW_QUEUES=os.environ.get("GPU_MAX_HW_QUEUES", "8"))
    result = subprocess.run(cmd, env=env, timeout=3600)
    assert result.returncode == 0


if __name__ == "__main__":
    main()
