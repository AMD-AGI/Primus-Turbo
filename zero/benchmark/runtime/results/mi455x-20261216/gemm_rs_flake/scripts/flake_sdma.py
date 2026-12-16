###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""flake_sdma.py <victim> <iters> <traffic 0|1>: no Zero, one process. The victim GPU computes the fp32 product
of a [8192, 2048] and a [2048, 2048] matrix twice per iteration and compares; with traffic, every other GPU
copies 64 MiB buffers into the victim's memory (hipMemcpyPeerAsync: the SDMA engines with
HSA_ENABLE_SDMA=1) on its own stream throughout."""

import sys

import torch

victim, iters, traffic = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
n = torch.cuda.device_count()
others = [d for d in range(n) if d != victim]
dev = torch.device("cuda", victim)
dst = {d: torch.empty(32 << 20, dtype=torch.bfloat16, device=dev) for d in others}
src = {d: torch.randn(32 << 20, device=f"cuda:{d}").bfloat16() for d in others}
streams = {d: torch.cuda.Stream(device=d) for d in others}
bad, copies = [], 0
for i in range(iters):
    if traffic:
        for d in others:
            with torch.cuda.device(d), torch.cuda.stream(streams[d]):
                for _ in range(4):
                    dst[d].copy_(src[d], non_blocking=True)
                    copies += 1
    with torch.cuda.device(victim):
        gen = torch.Generator(device=dev).manual_seed(i)
        A = torch.randn(8192, 2048, device=dev, generator=gen).bfloat16()
        b = (torch.randn(2048, 2048, device=dev, generator=gen) * 2048**-0.5).bfloat16()
        r1 = A.float() @ b.float().t()
        r2 = A.float() @ b.float().t()
        if not torch.equal(r1, r2):
            rows = (r1 != r2).any(1).nonzero().flatten()
            d = (r1 - r2).abs()
            bad.append(
                (
                    i,
                    (r1 != r2).sum().item(),
                    (d > 1e-2 + 1e-2 * r1.abs()).sum().item(),
                    round(d.max().item(), 4),
                    rows.min().item(),
                    rows.max().item(),
                )
            )
    if i % 8 == 7:
        for d in others:
            streams[d].synchronize()
for d in range(n):
    torch.cuda.synchronize(d)
ok = all(torch.equal(dst[d].cpu(), src[d].cpu()) for d in others) if traffic else True
print(
    f"victim {victim}: {iters} iters, traffic {traffic} ({copies} copies, data ok {ok}), {len(bad)} differ {bad[:8]}",
    flush=True,
)
