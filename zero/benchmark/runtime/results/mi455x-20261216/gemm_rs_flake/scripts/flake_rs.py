###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""flake_rs.py <seqs> <snap 0|1> [M N K chunks calls] (under torchrun): the back-to-back AG/RS sequence of
test_zero_collective_gemm_gfx1250 (no sync between calls) repeated <seqs> times in one process. Every
wrong output: where the wrong elements are; the torch reference computed twice (AG) or again (RS) and the
output checked against the second; with snap, the bank copied stream-ordered right after the call's join
and the output recomputed from it. BARRIER=1: a barrier between a sequence and its checks."""

import os
import sys

import torch
import torch.distributed as dist
from primus_zero.collective.pusher import _PUSHERS
from primus_zero.collective_gemm import zero_ag_gemm, zero_gemm_rs

rank, R = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
g = dist.group.WORLD
seqs, snap = int(sys.argv[1]), int(sys.argv[2])
BARRIER = int(os.environ.get("BARRIER", "0"))
M, N, K, chunks, calls = (int(x) for x in (sys.argv[3:8] if len(sys.argv) > 3 else (2048, 2048, 2048, 2, 12)))


def randn(*shape, seed, scale=1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=gen).mul_(scale).bfloat16()


def describe(mask):
    idx = mask.nonzero()
    rows, cols = idx[:, 0], idx[:, 1]
    lin = rows * N + cols
    return (
        f"n={idx.shape[0]} rows [{rows.min().item()},{rows.max().item()}] cols [{cols.min().item()},"
        f"{cols.max().item()}] lin [{lin.min().item()},{lin.max().item()}] span {lin.max().item() - lin.min().item() + 1}"
        f" chunks {sorted(set((rows // (M // chunks)).tolist()))}"
    )


b = randn(N, K, seed=5, scale=K**-0.5)
fails = 0
for s in range(seqs):
    work = []
    for it in range(calls):
        seed = 1000 + 10 * it + 100000 * s
        if it % 2 == 0:
            rows = [randn(M, K, seed=seed + r) for r in range(R)]
            out = zero_ag_gemm(rows[rank], b, g, chunks=chunks)
            bank, e = None, None
            if snap:
                p = _PUSHERS[g.group_name]
                e = p._epoch
                bank = p.ws.bank(e, R * M, K).clone()
            work.append(("ag", rows, out, bank, e))
        else:
            a = [randn(R * M, K, seed=seed + 2 * r) for r in range(R)]
            bs = [randn(N, K, seed=seed + 2 * r + 1, scale=K**-0.5) for r in range(R)]
            out = zero_gemm_rs(a[rank], bs[rank], g, chunks=chunks)
            bank, e = None, None
            if snap:
                p = _PUSHERS[g.group_name]
                e = p._epoch
                bank = p.ws.bank(e, R * M, N).clone()
            work.append(("rs", (a, bs), out, bank, e))
    torch.cuda.synchronize()
    if BARRIER:
        dist.barrier()
    for it, (op, operands, out, bank, e) in enumerate(work):
        if op == "ag":
            A = torch.cat(operands)
            ref = A.float() @ b.float().t()
            ref2 = A.float() @ b.float().t()
            if not torch.equal(ref, ref2):
                nd = (ref != ref2).any(1).nonzero().flatten()
                print(
                    f"rank {rank} seq {s} call {it} reference differs between two runs: "
                    f"{(ref != ref2).sum().item()} elements, rows {nd.min().item()}..{nd.max().item()}",
                    flush=True,
                )
            diff = (out.float() - ref).abs()
            bad = diff > 1e-2 + 1e-2 * ref.abs() + 2**-6 * ref.abs()
            if bad.any():
                fails += 1
                msg = [
                    f"rank {rank} seq {s} call {it} AG wrong (epoch {e}): n={bad.sum().item()} max diff {diff.max().item():.3g}"
                ]
                for src in range(R):
                    blk = bad[src * M : (src + 1) * M]
                    if not blk.any():
                        continue
                    per = blk.view(M // 256, 256, -1).sum((1, 2)).tolist()
                    cols = blk.view(M, -1, 256).sum((0, 2)).tolist()
                    rows_bad = blk.any(1).nonzero().flatten()
                    msg.append(
                        f"  src {src}{' (own)' if src == rank else ''}: {blk.sum().item()} wrong, rows "
                        f"{rows_bad.min().item()}..{rows_bad.max().item()} ({rows_bad.numel()} rows), per 256 rows {per}, per 256 cols {cols}"
                    )
                    if bank is not None and src != rank:
                        brow = bank[src * M : (src + 1) * M]
                        wrong_a = (brow != operands[src]).any(1)
                        recompute = brow.float() @ b.float().t()
                        same = (
                            (out[src * M : (src + 1) * M].float() - recompute).abs()
                            <= 1e-2 + 2e-2 * recompute.abs()
                        )[blk]
                        msg.append(
                            f"    bank rows wrong after join: {wrong_a.sum().item()}; out equals bank snapshot @ b "
                            f"at {same.sum().item()} of {blk.sum().item()}"
                        )
                    # rows of A that would explain the error: per bad row, the error is (A_used - A) @ b
                print("\n".join(msg), flush=True)
            continue
        a, bs = operands
        rs = slice(rank * M, (rank + 1) * M)
        parts = [ar[rs].float() @ br.float().t() for ar, br in zip(a, bs)]
        ref = sum(parts)
        slack = sum(torch.ldexp(torch.ones_like(p), torch.frexp(p).exponent - 8) for p in parts)
        bad = (out.float() - ref).abs() > 1e-2 + 1e-2 * ref.abs() + slack
        if not bad.any():
            continue
        fails += 1
        msg = [f"rank {rank} seq {s} call {it} RS wrong (epoch {e}): {describe(bad)}"]
        parts2 = [ar[rs].float() @ br.float().t() for ar, br in zip(a, bs)]
        ref2 = sum(parts2)
        bad2 = (out.float() - ref2).abs() > 1e-2 + 1e-2 * ref2.abs() + slack
        msg.append(
            f"  recomputed reference: differs from the first at {(ref != ref2).sum().item()} elements; "
            f"out wrong against it at {bad2.sum().item()}"
        )
        if bank is not None:
            for src in range(R):
                if src == rank:
                    continue
                got = bank[src * M : (src + 1) * M].float()
                want = parts[src].bfloat16().float()
                wrong = (got - want).abs() > 1e-2 + 1e-2 * want.abs()
                msg.append(
                    f"  bank slot src {src}: wrong {wrong.sum().item()} (at the bad elements {wrong[bad].sum().item()})"
                )
            own = parts[rank].bfloat16().float()
            with_bank = own + sum(bank[src * M : (src + 1) * M].float() for src in range(R) if src != rank)
            same = ((out.float() - with_bank).abs() <= 1e-2 + 1e-2 * with_bank.abs() + slack)[bad]
            msg.append(f"  out equals own + bank snapshot at {same.sum().item()} of the bad elements")
        print("\n".join(msg), flush=True)
print(f"rank {rank}: {seqs} seqs x {calls} calls, {fails} wrong", flush=True)
dist.barrier()
os._exit(0)
