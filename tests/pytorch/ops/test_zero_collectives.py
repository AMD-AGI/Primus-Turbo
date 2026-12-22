###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Zero* standalone collectives (``primus_turbo.pytorch.ops.zero_collective``) on gfx1250: all-gather and all-to-all
bitwise against the exact gathered data (and RCCL), reduce-scatter and all-reduce against an fp64
reference and bitwise against themselves (all-reduce: the same bits on every rank); every path (push, pull, symmetric one-hop, in-place), bf16 / fp32 / uint8,
odd sizes, chunk counts that do not divide, pieces above 64 MiB, segments past the bank cap, GiB
messages; then back-to-back calls of all three mixed with ``zero_ag_gemm`` / ``zero_gemm_rs`` without a
host sync, chunks and queue counts switching, banks poisoned.

Every rank derives every rank's input from a seed, so the references need no communication, which
also lets two ranks share one GPU (``--share-gpu``, gloo host collectives).

    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 4 tests/pytorch/ops/test_zero_collectives.py [--quick]
    HSA_ENABLE_SDMA=0 torchrun --nproc_per_node 2 tests/pytorch/ops/test_zero_collectives.py --share-gpu
"""

import argparse
import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from primus_turbo.common import envs
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.zero.runtime import available as zero_collective_available

# On gfx1250 (MI455X) only.
pytestmark = pytest.mark.gfx1250

MODES = ("push", "pull", "sym", "inplace")
AR_MODES = ("new", "out", "sym", "inplace", "inplace_sym")


def _data(shape, dtype, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)
    return torch.randn(shape, device="cuda", generator=gen).to(dtype)


def _poison(group, extra=()):
    """Both banks of the Zero* workspace and ``extra`` filled with NaN bytes and read back, so stale
    poisoned lines sit in this GPU's caches when the copies land."""
    from primus_turbo.pytorch.kernels.zero.workspace import _WORKSPACES

    torch.cuda.synchronize()
    dist.barrier(group=group)
    for t in [ws.banks() for ws in _WORKSPACES.values()] + [e.view(torch.uint8) for e in extra]:
        t.view(torch.uint8).fill_(0xFF)
        assert t.view(torch.uint8).eq(0xFF).all().item()
    torch.cuda.synchronize()
    dist.barrier(group=group)


class Suite:
    def __init__(self, group, share_gpu):
        self.group = group
        self.R, self.rank = group.size(), group.rank()
        self.share_gpu = share_gpu
        self.failures = []
        self.cases = 0
        self._sym = {}

    def fail(self, msg):
        self.failures.append(msg)

    def sym(self, shape, dtype):
        """A symmetric buffer of at least ``shape``, reused per (numel, dtype) (allocation is collective)."""
        from primus_turbo.pytorch.ops.zero_collective import zero_symmetric_empty

        numel = 1
        for s in shape:
            numel *= s
        key = (numel, dtype)
        if key not in self._sym:
            self._sym[key] = zero_symmetric_empty((numel,), dtype, self.group)
        return self._sym[key].view(shape)

    # all-gather / all-to-all: pure data movement, so bitwise equality
    def gather_like(self, op, rows, cols, dtype, mode, seed, poison=False, check_rccl=True, **kw):
        from primus_turbo.pytorch.ops.zero_collective import zero_all_gather, zero_all_to_all

        R, rank = self.R, self.rank
        a2a = op == "a2a"
        shape = (R * rows, cols) if a2a else (rows, cols)
        xs = [_data(shape, dtype, seed + r) for r in range(R)]
        if a2a:
            ref = torch.cat([xs[src][rank * rows : (rank + 1) * rows] for src in range(R)])
        else:
            ref = torch.cat(xs)
        tag = f"{op} {rows}x{cols} {dtype} {mode} {kw}{' poison' if poison else ''}"
        out = None
        x = xs[rank]
        if mode in ("sym", "inplace"):
            out = self.sym(ref.shape, dtype)
            if mode == "inplace" and not a2a:
                out[rank * rows : (rank + 1) * rows].copy_(x)
                x = out[rank * rows : (rank + 1) * rows]
        if poison:
            _poison(self.group, () if out is None or mode == "inplace" else (out,))
        fn = zero_all_to_all if a2a else zero_all_gather
        y = fn(x, self.group, out=out, mode=mode if mode in ("push", "pull") else None, **kw)
        torch.cuda.synchronize()
        self.cases += 1
        if not torch.equal(y.view(torch.uint8), ref.view(torch.uint8)):
            bad = (y.view(torch.uint8) != ref.view(torch.uint8)).nonzero()
            self.fail(f"{tag}: {bad.shape[0]} bytes differ, first at {bad[0].tolist()}")
            return
        if check_rccl and not self.share_gpu and dtype != torch.uint8:
            r = torch.empty_like(ref)
            if a2a:
                dist.all_to_all_single(r, x.contiguous() if mode != "inplace" else xs[rank], group=self.group)
            else:
                dist.all_gather_into_tensor(r, xs[rank], group=self.group)
            if not torch.equal(y, r):
                self.fail(f"{tag}: differs from RCCL")

    def rs(self, rows, cols, dtype, seed, poison=False, repeat=True, **kw):
        from primus_turbo.pytorch.ops.zero_collective import zero_reduce_scatter

        R, rank = self.R, self.rank
        xs = [_data((R * rows, cols), dtype, seed + r) for r in range(R)]
        ref = sum(x[rank * rows : (rank + 1) * rows].double() for x in xs)
        tag = f"rs {rows}x{cols} {dtype} {kw}{' poison' if poison else ''}"
        if poison:
            _poison(self.group)
        y = zero_reduce_scatter(xs[rank], self.group, **kw)
        torch.cuda.synchronize()
        self.cases += 1
        # one rounding of an fp32 sum of R terms: fp32 ulps plus the output's rounding
        eps = 2.0**-8 if dtype == torch.bfloat16 else 2.0**-23
        tol = (
            eps * ref.abs()
            + R * 2.0**-23 * sum(x[rank * rows : (rank + 1) * rows].double().abs() for x in xs)
            + 1e-30
        )
        err = (y.double() - ref).abs()
        if not torch.isfinite(y).all() or (err > tol).any():
            i = (err - tol).nan_to_num(float("inf")).argmax().item()
            self.fail(
                f"{tag}: {(~(err <= tol)).sum().item()} out of tolerance, worst got {y.flatten()[i].item()} "
                f"expected {ref.flatten()[i].item()}"
            )
            return
        if repeat:
            y2 = zero_reduce_scatter(xs[rank], self.group, **kw)
            torch.cuda.synchronize()
            if not torch.equal(y.view(torch.uint8), y2.view(torch.uint8)):
                self.fail(f"{tag}: not bitwise reproducible")

    def ar(self, numel, dtype, kind, seed, poison=False, **kw):
        """all-reduce of ``numel`` elements: against an fp64 reference, the same bits on every rank and
        again on a second call. ``kind``: ``"new"`` (out allocated), ``"out"`` (a given out), ``"sym"``
        (out in a symmetric buffer), ``"inplace"`` (x is out), ``"inplace_sym"`` (x is out, symmetric)."""
        import hashlib

        from primus_turbo.pytorch.ops.zero_collective import zero_all_reduce

        R = self.R
        xs = [_data((numel,), dtype, seed + r) for r in range(R)]
        ref = sum(x.double() for x in xs)
        tag = f"ar {numel} {dtype} {kind} {kw}{' poison' if poison else ''}"

        def run():
            x = xs[self.rank]
            out = None
            if kind == "out":
                out = torch.empty_like(x)
            elif kind in ("sym", "inplace_sym"):
                out = self.sym((numel,), dtype)
            elif kind == "inplace":
                out = x.clone()
            if kind in ("inplace", "inplace_sym"):
                out.copy_(x)
                x = out
            if poison:
                _poison(self.group, (out,) if kind in ("out", "sym") else ())
            y = zero_all_reduce(x, self.group, out=out, **kw)
            torch.cuda.synchronize()
            return y.clone()

        y = run()
        self.cases += 1
        eps = 2.0**-8 if dtype == torch.bfloat16 else 2.0**-23
        tol = eps * ref.abs() + R * 2.0**-23 * sum(x.double().abs() for x in xs) + 1e-30
        err = (y.double() - ref).abs()
        if not torch.isfinite(y).all() or (err > tol).any():
            i = (err - tol).nan_to_num(float("inf")).argmax().item()
            self.fail(
                f"{tag}: {(~(err <= tol)).sum().item()} out of tolerance, worst at {i} got "
                f"{y.flatten()[i].item()} expected {ref.flatten()[i].item()}"
            )
            return
        digest = hashlib.sha256(y.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
        digests = [None] * R
        dist.all_gather_object(digests, digest, group=self.group)
        if len(set(digests)) != 1:
            self.fail(f"{tag}: ranks got different bits")
        if not torch.equal(run().view(torch.uint8), y.view(torch.uint8)):
            self.fail(f"{tag}: not bitwise reproducible")

    def back_to_back(self, calls=16, M=512, sym=True):
        """AG, RS, A2A, zero_ag_gemm, zero_gemm_rs alternating, no host sync, chunks and queue counts
        switching, banks poisoned first."""
        from primus_turbo.pytorch.ops.zero_collective import (
            zero_all_gather,
            zero_all_to_all,
            zero_reduce_scatter,
        )
        from primus_turbo.pytorch.ops.zero_collective_gemm import zero_ag_gemm, zero_gemm_rs

        R, rank, g = self.R, self.rank, self.group
        N = K = 1024
        bw = _data((N, K), torch.bfloat16, 77) / K**0.5
        _poison(g)
        work = []
        for it in range(calls):
            seed = 5000 + 100 * it
            kind = it % 5
            chunks = (1, 3, 2, 8)[it % 4]
            nq = (8, 3, 8, 6)[(it // 3) % 4] if kind in (0, 2) else (8, 3, 5, 6)[(it // 3) % 4]
            mode = ("push", "pull", "sym")[it % 3] if sym else ("push", "pull")[it % 2]
            if kind == 0:
                xs = [_data((M, 768), torch.bfloat16, seed + r) for r in range(R)]
                out = self.sym((R * M, 768), torch.bfloat16) if mode == "sym" else None
                y = zero_all_gather(
                    xs[rank], g, out=out, chunks=chunks, num_queues=nq, mode=None if mode == "sym" else mode
                )
                work.append(("ag", torch.cat(xs), y.clone() if mode == "sym" else y, None))
            elif kind == 1:
                xs = [_data((R * M, 640), torch.float32, seed + r) for r in range(R)]
                y = zero_reduce_scatter(xs[rank], g, chunks=chunks, num_queues=nq)
                ref = sum(x[rank * M : (rank + 1) * M].double() for x in xs)
                work.append(("rs", ref, y, 1e-5))
            elif kind == 2:
                xs = [_data((R * M, 384), torch.uint8, seed + r) for r in range(R)]
                out = self.sym((R * M, 384), torch.uint8) if mode == "sym" else None
                y = zero_all_to_all(
                    xs[rank], g, out=out, chunks=chunks, num_queues=nq, mode=None if mode == "sym" else mode
                )
                ref = torch.cat([xs[s][rank * M : (rank + 1) * M] for s in range(R)])
                work.append(("a2a", ref, y.clone() if mode == "sym" else y, None))
            elif kind == 3:
                rows = [_data((M, K), torch.bfloat16, seed + r) for r in range(R)]
                y = zero_ag_gemm(rows[rank], bw, g, chunks=2 if M % 512 == 0 else 1, num_queues=nq)
                work.append(("ag_gemm", torch.cat(rows).float() @ bw.float().t(), y, 2e-2))
            else:
                a = [_data((R * M, K), torch.bfloat16, seed + 2 * r) for r in range(R)]
                bs = [_data((N, K), torch.bfloat16, seed + 2 * r + 1) / K**0.5 for r in range(R)]
                y = zero_gemm_rs(a[rank], bs[rank], g, num_queues=nq)
                ref = sum(ar[rank * M : (rank + 1) * M].float() @ br.float().t() for ar, br in zip(a, bs))
                work.append(("gemm_rs", ref, y, 3e-2))
        torch.cuda.synchronize()
        for it, (kind, ref, y, tol) in enumerate(work):
            self.cases += 1
            tag = f"back-to-back call {it} ({kind}{', sym' if sym else ''})"
            if tol is None:
                if not torch.equal(y.view(torch.uint8), ref.view(torch.uint8)):
                    self.fail(f"{tag}: data differs")
            else:
                e = (
                    (y.double() - ref.double()).abs().max() / ref.double().abs().max().clamp_min(1e-6)
                ).item()
                if not e < tol:
                    self.fail(f"{tag}: rel err {e:.3g}")

    def graph_capture(self, replays=6):
        """AG (push, one-hop), RS, A2A (pull), zero_ag_gemm, zero_gemm_rs, zero_a2a_gemm and zero_gemm_a2a
        captured into one CUDA graph after an eager warm-up of the same calls, then replayed with new inputs
        each time (the epochs move on the device): eager calls between two replays, and two replays without
        a host sync between them. Capturing a first call (no SDMA queues yet) is refused."""
        import warnings

        from primus_turbo.pytorch.kernels.zero.pusher import _PUSHERS
        from primus_turbo.pytorch.kernels.zero.workspace import (
            _WORKSPACES,
            COLLECTIVES_FLAG_REGION,
            EPOCH_FLAG,
        )
        from primus_turbo.pytorch.ops.zero_collective import (
            zero_all_gather,
            zero_all_to_all,
            zero_reduce_scatter,
        )
        from primus_turbo.pytorch.ops.zero_collective_gemm import (
            zero_a2a_gemm,
            zero_ag_gemm,
            zero_gemm_a2a,
            zero_gemm_rs,
        )

        R, rank, g = self.R, self.rank, self.group
        bf, f32, u8 = torch.bfloat16, torch.float32, torch.uint8
        M, K, N, Nr = 1024, 512, 768, 384
        shapes = {  # name: (shape, dtype, the same on every rank)
            "ag": ((256, 768), bf, False),
            "sym": ((4096, 512), bf, False),  # 4 MiB per peer: the one-hop path
            "rs": ((R * 256, 640), f32, False),
            "a2a": ((R * 256, 384), u8, False),
            "ag_a": ((M, K), bf, False),
            "ag_b": ((N, K), bf, True),
            "rs_a": ((R * M, K), bf, False),
            "rs_b": ((N, K), bf, False),
            "a2a_a": ((R * M, K), bf, False),
            "a2a_b": ((N, R * K), bf, False),
            "ga_a": ((M, K), bf, False),
            "ga_b": ((R * Nr, K), bf, True),
        }
        x = {k: torch.empty(shape, dtype=dt, device="cuda") for k, (shape, dt, _) in shapes.items()}
        out_sym = self.sym((R * 4096, 512), bf)

        def load(i):
            """Every rank's inputs of round i, this rank's copied into the static inputs."""
            d = {}
            for j, (k, (shape, dt, same)) in enumerate(shapes.items()):
                seed = 9000 + 1000 * i + 50 * j
                d[k] = [_data(shape, dt, seed + (0 if same else r)) for r in range(R)]
                if dt == bf and k not in ("ag", "sym"):
                    d[k] = [t / shape[1] ** 0.5 for t in d[k]]
                x[k].copy_(d[k][rank])
            return d

        def run():
            return [
                zero_all_gather(x["ag"], g, mode="push"),
                zero_all_gather(x["sym"], g, out=out_sym),
                zero_reduce_scatter(x["rs"], g),
                zero_all_to_all(x["a2a"], g, mode="pull"),
                zero_ag_gemm(x["ag_a"], x["ag_b"], g),
                zero_gemm_rs(x["rs_a"], x["rs_b"], g),
                zero_a2a_gemm(x["a2a_a"], x["a2a_b"], g),
                zero_gemm_a2a(x["ga_a"], x["ga_b"], g),
            ]

        def check(outs, d, tag):
            torch.cuda.synchronize()
            rows = slice(rank * 256, (rank + 1) * 256)
            mine = slice(rank * M, (rank + 1) * M)
            refs = [
                (torch.cat(d["ag"]), None),
                (torch.cat(d["sym"]), None),
                (sum(t[rows].double() for t in d["rs"]), 1e-5),
                (torch.cat([t[rows] for t in d["a2a"]]), None),
                (torch.cat(d["ag_a"]).float() @ d["ag_b"][0].float().t(), 2e-2),
                (sum(a[mine].float() @ b.float().t() for a, b in zip(d["rs_a"], d["rs_b"])), 3e-2),
                (
                    torch.cat([a[mine] for a in d["a2a_a"]], dim=1).float() @ d["a2a_b"][rank].float().t(),
                    2e-2,
                ),
                (
                    torch.cat(
                        [a.float() @ d["ga_b"][0][rank * Nr : (rank + 1) * Nr].float().t() for a in d["ga_a"]]
                    ),
                    2e-2,
                ),
            ]
            names = ("ag", "ag one-hop", "rs", "a2a", "ag_gemm", "gemm_rs", "a2a_gemm", "gemm_a2a")
            for name, y, (ref, tol) in zip(names, outs, refs):
                self.cases += 1
                if tol is None:
                    ok = torch.equal(y.view(torch.uint8), ref.view(torch.uint8))
                else:
                    e = (y.double() - ref.double()).abs().max() / ref.double().abs().max().clamp_min(1e-6)
                    ok = e.item() < tol
                if not ok:
                    self.fail(f"graph capture, {tag}: {name} wrong")

        refused = False
        graph = torch.cuda.CUDAGraph()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the graph is empty
                with torch.cuda.graph(graph):
                    zero_all_gather(x["ag"], g, num_queues=5)  # a queue count not used yet: new SDMA queues
        except RuntimeError as e:
            refused = "eager step before CUDA graph capture" in str(e)
        torch.cuda.synchronize()
        self.cases += 1
        if not refused:
            self.fail("graph capture: a first call (new SDMA queues) was not refused")
        d = load(0)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            outs = run()
        torch.cuda.current_stream().wait_stream(side)
        check(outs, d, "eager warm-up")

        def epoch():
            return int(_WORKSPACES[g.group_name].flags(rank, COLLECTIVES_FLAG_REGION)[EPOCH_FLAG].item())

        e0 = _PUSHERS[g.group_name].epoch  # the host's: the eager calls store no device epoch
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = run()
        for i in range(1, replays):
            d = load(i)
            graph.replay()
            check(outs, d, f"replay {i}")
            if i == 2:
                check(run(), d, "eager between replays")
        graph.replay()
        graph.replay()
        check(outs, d, "two replays without a host sync")
        self.cases += 1
        if epoch() != e0 + len(outs) * (replays + 2):  # every call after the eager ones moves it by one
            self.fail(f"graph capture: device epoch {epoch()}, expected {e0 + len(outs) * (replays + 2)}")
        del graph

    def too_many_queues_rejected(self):
        """Past 8 queues one launch's sends and receives exceed the lane's 16: the queue registry refuses the
        post, and the next call (default queues) still gathers correctly."""
        from primus_turbo.pytorch.ops.zero_collective import zero_all_gather

        x = torch.full((64,), float(self.rank), device="cuda")
        raised = False
        try:
            zero_all_gather(x, self.group, num_queues=9)
        except RuntimeError as e:
            raised = "18 queues in one launch exceed lane main" in str(e)
        self.cases += 1
        if not raised:
            self.fail("num_queues=9: not refused by the queue registry")
        y = zero_all_gather(x, self.group)
        want = torch.arange(self.R, device="cuda", dtype=x.dtype).repeat_interleave(64)
        self.cases += 1
        if not torch.equal(y, want):
            self.fail("all-gather after a refused num_queues=9: wrong data")


def run_suite(quick, share_gpu):
    group = dist.group.WORLD
    s = Suite(group, share_gpu)
    R = s.R
    bf, f32, u8 = torch.bfloat16, torch.float32, torch.uint8
    seed = [1]

    def nxt():
        seed[0] += 1000
        return seed[0]

    # tiny, odd bytes, chunk counts that do not divide, every path and dtype
    for op in ("ag", "a2a"):
        for mode in MODES:
            if op == "a2a" and mode == "inplace":
                continue
            s.gather_like(op, 1, 7, u8, mode, nxt())
            s.gather_like(op, 1, 1, bf, mode, nxt())
            s.gather_like(op, 3, 333, u8, mode, nxt(), chunks=4)
            s.gather_like(op, 1000, 1000, f32, mode, nxt(), chunks=7, num_queues=3)
            s.gather_like(op, 1024, 2048, bf, mode, nxt(), chunks=2, num_queues=1, poison=True)
            s.gather_like(op, 2048, 1536, bf, mode, nxt(), poison=True)
    for dt in (bf, f32):
        s.rs(1, 1, dt, nxt())
        s.rs(1, 7, dt, nxt())
        s.rs(3, 333, dt, nxt(), chunks=4)
        s.rs(1000, 1000, dt, nxt(), chunks=7, num_queues=3)
        s.rs(1024, 2048, dt, nxt(), chunks=2, num_queues=1, poison=True)
        s.rs(2048, 1536, dt, nxt(), poison=True, num_cus=4)
        s.rs(4096, 4096, dt, nxt(), chunks=16, num_cus=64)
    # all-reduce: only the padded tail, main part plus tail, every out kind, one-hop blocks (> 2 MiB)
    for dt in (bf, f32):
        for kind in AR_MODES:
            s.ar(1, dt, kind, nxt())
            s.ar(333, dt, kind, nxt(), chunks=4)
            s.ar(1000 * 1000 + 3, dt, kind, nxt(), chunks=7, num_queues=3)
            s.ar(1024 * 2048, dt, kind, nxt(), chunks=2, num_queues=1, poison=True)
            s.ar(4096 * 4096 + 129, dt, kind, nxt(), num_cus=64, poison=True)
        # pieces (24 KiB per block) smaller than a reduce tile: tiles span pieces
        s.ar(2048 * 1536, dt, "sym", nxt(), chunks=64)
        s.ar(2048 * 1536, dt, "inplace", nxt(), chunks=64, poison=True)
    s.graph_capture()
    s.too_many_queues_rejected()
    s.back_to_back(sym=True)
    s.back_to_back(sym=False, M=1024)
    if not quick and not share_gpu:
        # a piece above 64 MiB (one chunk of 96 MiB per peer), every path
        for mode in MODES:
            s.gather_like("ag", 48 << 10, 1024, bf, mode, nxt(), chunks=1)
        s.gather_like("a2a", 48 << 10, 1024, bf, "push", nxt(), chunks=1)
        s.gather_like("a2a", 48 << 10, 1024, bf, "sym", nxt(), chunks=1)
        s.rs(48 << 10, 1024, bf, nxt(), chunks=1)
        s.ar(R * (48 << 20), bf, "out", nxt(), chunks=1)
        s.ar(R * (48 << 20), bf, "inplace_sym", nxt(), chunks=1)
        # past the bank cap: 8 MiB banks, so 24 MiB per peer runs in segments
        os.environ["PRIMUS_TURBO_ZERO_BANK_MB"] = "8"
        envs.reset_cache("PRIMUS_TURBO_ZERO_BANK_MB")
        try:
            for mode in ("push", "pull"):
                s.gather_like("ag", 12 << 10, 1000, bf, mode, nxt(), poison=True)
                s.gather_like("a2a", 12 << 10, 1000, bf, mode, nxt(), poison=True)
            s.rs(12 << 10, 1000, bf, nxt(), poison=True)
            s.rs(3 << 10, 999, f32, nxt(), chunks=5)
            s.ar(R * (12 << 20) + 5, bf, "out", nxt(), poison=True)
            s.ar(R * (3 << 20) + 1, f32, "inplace", nxt(), chunks=5)
            s.back_to_back(sym=False, M=4096, calls=10)
        finally:
            del os.environ["PRIMUS_TURBO_ZERO_BANK_MB"]
            envs.reset_cache("PRIMUS_TURBO_ZERO_BANK_MB")
        # GiB messages: 1 GiB per rank in, 1 GiB per rank of each peer's rows
        s.gather_like("ag", 1 << 19, 1024, bf, "push", nxt(), check_rccl=False)
        s.gather_like("ag", 1 << 19, 1024, bf, "sym", nxt(), check_rccl=False)
        s.gather_like("a2a", (1 << 19) // R, 1024, bf, "pull", nxt(), check_rccl=False)
        s.rs((1 << 19) // R, 1024, bf, nxt(), repeat=False)
        s.ar(1 << 29, bf, "inplace_sym", nxt())
        s.back_to_back(sym=True, M=2048, calls=20)

    gathered = [None] * group.size()
    dist.all_gather_object(gathered, (s.cases, s.failures), group=group)
    if group.rank() == 0:
        fails = [f"rank {r}: {f}" for r, (_, fs) in enumerate(gathered) for f in fs]
        print(
            "\n".join(fails)
            if fails
            else f"zero collectives: all {gathered[0][0]} cases passed "
            f"(n={group.size()}{', one GPU' if share_gpu else ''}{', quick' if quick else ''})",
            flush=True,
        )
    return not any(fs for _, fs in gathered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--share-gpu", action="store_true", help="every rank on GPU 0, gloo host collectives")
    args = parser.parse_args()
    os.environ.setdefault("HSA_ENABLE_SDMA", "0")
    torch.cuda.set_device(0 if args.share_gpu else int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("gloo" if args.share_gpu else "nccl", timeout=timedelta(minutes=5))
    ok = run_suite(args.quick, args.share_gpu)
    dist.barrier()
    torch.cuda.synchronize()
    sys.stdout.flush()
    # destroy_process_group can segfault in this image's RCCL; skip the teardown so the exit code is
    # the suite's
    os._exit(0 if ok else 1)


def _torchrun(nproc, *extra):
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", __file__, *extra]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
        "HSA_ENABLE_SDMA": "0",
    }
    return subprocess.run(cmd, cwd=repo_root, env=env, timeout=1800).returncode


_needs_zero = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250() and zero_collective_available()),
    reason="the Zero* collectives need a build with Zero and a gfx1250 GPU",
)


@_needs_zero
def test_zero_collectives_one_gpu():
    assert _torchrun(2, "--share-gpu") == 0


@pytest.mark.multigpu
@_needs_zero
@pytest.mark.parametrize("world_size", [2, 3, 4, 8])
def test_zero_collectives(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    assert _torchrun(world_size) == 0


if __name__ == "__main__":
    main()
