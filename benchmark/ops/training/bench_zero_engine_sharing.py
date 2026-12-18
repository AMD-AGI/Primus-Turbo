###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What sharing an SDMA engine costs a copy, on one GPU, one process (gfx950 and gfx1250).

The Zero* modules put several user-mode queues on one SDMA engine. How to lay a call's work out over
the engines depends on what an engine does with them, which this measures with same-GPU copies of
``--mib`` bytes each, one queue per poster, the packets written by the post kernel as in the ops:

    alone        one copy on each engine in turn: the rate of one engine
    two queues   two copies on two queues of ONE engine, against the same two on two engines
    engines      one copy on each of 1, 2, 4, ... engines at once: where the GPU's memory, not the
                 engines, becomes the limit
    poll         a copy on one queue while another queue of the SAME engine only waits (it polls a
                 counter nobody moves until the copy is done), against that queue on another engine
    polls        the same with 1, 2, 4, 7 waiting queues on the copy's engine

On MI355X (gfx950, engines 0, 2, .., 14; 256 MiB per copy): every engine alone ~61 GB/s; two queues
of one engine share that rate (2.06x the time), two engines add up, and 8 engines at once still do
(478 GB/s); a waiting queue costs the copy beside it 1.24x, 2 / 4 / 7 of them 1.45x / 1.90x / 2.53x, and
one on another engine nothing. Hence the gfx950 layout of the Xfer posts in #866: nothing but a peer's
copy on that link's engine. Not yet run on gfx1250.

    HSA_ENABLE_SDMA=0 python benchmark/ops/training/bench_zero_engine_sharing.py [--mib 1024] [--engines 0 2 4]

Times are µs from the post to the end of the copy poster's join on the stream (median of ``--iters``),
so they include the post kernel (~10-20 µs).
"""

import argparse
import os
import statistics

os.environ.setdefault("HSA_ENABLE_SDMA", "0")

import torch  # noqa: E402

from primus_turbo.pytorch.kernels.zero.runtime import require  # noqa: E402

_serial = [0]


def poster(engine: int):
    """A poster of one queue on ``engine``."""
    module = require()
    _serial[0] += 1
    owner = f"bench_zero_engine_sharing/{_serial[0]}"
    if module.arch() == "gfx950":
        return module.Poster(owner, [engine])
    return module.Poster(owner, 1, engine)


class Copy:
    """``nbytes`` from one buffer of this GPU to another, as one piece on one queue of ``engine``."""

    def __init__(self, engine: int, nbytes: int, seed: int):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.src = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device="cuda", generator=gen)
        self.dst = torch.zeros_like(self.src)
        self.flag = torch.zeros(1, dtype=torch.int64, device="cuda")
        self.poster, self.nbytes, self.value = poster(engine), nbytes, 0

    def post(self):
        self.value += 1
        self.poster.post(
            1,
            self.src.data_ptr(),
            0,
            self.nbytes,
            [self.dst.data_ptr()],
            [self.flag.data_ptr()],
            0,
            0,
            self.value,
        )

    def check(self) -> bool:
        return bool(torch.equal(self.src, self.dst)) and int(self.flag.item()) == self.value


class Waiter:
    """A queue of ``engine`` that only waits: a 256-byte piece gated on a counter (the engine polls it)
    that the host moves once the copies beside it are done."""

    STEP = 5

    def __init__(self, engine: int):
        self.src = torch.zeros(256, dtype=torch.uint8, device="cuda")
        self.dst = torch.zeros_like(self.src)
        self.flag = torch.zeros(1, dtype=torch.int64, device="cuda")
        self.counter = torch.full((1,), 1000, dtype=torch.int64, device="cuda")
        self.target = 1000
        self.poster, self.value = poster(engine), 0

    def post(self):
        # the gate is the absolute value of the counter (gfx950: equal to it, gfx1250: at least it)
        self.value += 1
        self.target += self.STEP
        self.poster.post(
            1,
            self.src.data_ptr(),
            0,
            256,
            [self.dst.data_ptr()],
            [self.flag.data_ptr()],
            self.counter.data_ptr(),
            self.target,
            self.value,
        )

    def release(self):
        self.counter += self.STEP
        self.poster.join()


def measure(copies, waiters, iters: int, warmup: int = 2):
    """µs until every copy of ``copies`` is done, with ``waiters`` waiting on their engines meanwhile."""
    times = []
    for it in range(warmup + iters):
        for c in copies:
            c.dst.zero_()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for w in waiters:
            w.post()
        for c in copies:
            c.post()
        for c in copies:
            c.poster.join()
        end.record()
        torch.cuda.synchronize()
        for w in waiters:
            if int(w.flag.item()) == w.value:
                raise RuntimeError("a waiting queue ran before its counter moved: the gate did not hold")
            w.release()
        torch.cuda.synchronize()
        if it >= warmup:
            times.append(start.elapsed_time(end) * 1e3)
        for c in copies:
            if not c.check():
                raise RuntimeError(f"copy on a queue of {c.poster}: wrong data or flag")
    return statistics.median(times)


def report(name: str, t_us: float, nbytes_total: int, base_us=None):
    rel = f"  {t_us / base_us:5.2f}x the copy alone" if base_us else ""
    print(
        f"{name:<58} {t_us:10.1f} us  {nbytes_total / (t_us * 1e-6) / 1e9:7.1f} GB/s in total{rel}",
        flush=True,
    )


def destroy(*items):
    for x in items:
        x.poster.destroy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mib", type=float, default=1024, help="bytes per copy")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument(
        "--engines", type=int, nargs="+", help="the engines to use (default: all a kernel can drive)"
    )
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()
    torch.cuda.set_device(args.device)
    module = require()
    arch = module.arch()
    n = module.num_engines(module.kfd_node(args.device))
    # gfx950: a kernel's doorbell starts the queues of even engines only
    engines = args.engines or list(range(0, n, 2 if arch == "gfx950" else 1))
    B = int(args.mib * 2**20)
    print(
        f"{arch}, device {args.device}: {n} SDMA engines, using {engines}; {args.mib:g} MiB per copy",
        flush=True,
    )
    e0, e1 = engines[0], engines[1]

    alone = {}
    for e in engines:
        c = Copy(e, B, e)
        alone[e] = measure([c], [], args.iters)
        report(f"alone: one copy on engine {e}", alone[e], B)
        destroy(c)
    base = alone[e0]

    a, b = Copy(e0, B, 100), Copy(e0, B, 101)
    report(f"two queues: two copies, both on engine {e0}", measure([a, b], [], args.iters), 2 * B, base)
    destroy(b)
    b = Copy(e1, B, 101)
    report(f"two queues: two copies, on engines {e0} and {e1}", measure([a, b], [], args.iters), 2 * B, base)
    destroy(a, b)

    k = 1
    while k <= len(engines):
        cs = [Copy(e, B, 200 + e) for e in engines[:k]]
        report(f"engines: one copy on each of {k} engine(s)", measure(cs, [], args.iters), k * B, base)
        destroy(*cs)
        k *= 2

    c = Copy(e0, B, 300)
    w = Waiter(e0)
    report(
        f"poll: a copy on engine {e0}, a waiting queue on engine {e0}", measure([c], [w], args.iters), B, base
    )
    destroy(w)
    w = Waiter(e1)
    report(
        f"poll: a copy on engine {e0}, a waiting queue on engine {e1}", measure([c], [w], args.iters), B, base
    )
    destroy(w)
    for k in (2, 4, 7):
        ws = [Waiter(e0) for _ in range(k)]
        report(
            f"polls: a copy on engine {e0}, {k} waiting queues on engine {e0}",
            measure([c], ws, args.iters),
            B,
            base,
        )
        destroy(*ws)
    destroy(c)
    print("done", flush=True)


if __name__ == "__main__":
    main()
