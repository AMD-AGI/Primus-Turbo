###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Two-segment MXFP6 GEMM with a gated-residual epilogue against the same work done separately.

Per shape ``(M, N, K, K2, gate rows)``, every variant on the same tilescale operand packs and with its own
``out`` / ``h``:

* ``kernel``: ``gemm_fp6_cat_out_impl(..., layout="tilescale", default_backend=FLYDSL_HYBRID)``, the public
  op through its dispatcher (not ``ts_gemm_a6w6_cat``): its shape checks and dispatch run on the host at
  every call;
* ``separate, eager``: ``gemm_fp6_cat_impl._two_gemms``, two ``gemm_fp6_impl`` calls (``FLYDSL_HYBRID``) and
  the epilogue in eager torch (fp32), the two-GEMM path the op replaces;
* ``separate, compiled epilogue``: the same two GEMMs with the epilogue under ``torch.compile``;
* a second copy of ``separate, eager``, timed in the same rounds: the noise floor is the difference between
  the two.

Only relative times are reported: a ratio above 1 means the kernel is faster. They are GPU time. A sleep
kernel is enqueued before each timed block, so the host enqueues the whole block while the GPU waits and the
gaps between the chained events are GPU time; the host cost of a call is not in them (for the kernel variant
it is the dispatch and ``_select_cat``, which runs twice, in ``can_handle`` and again in the private op). A
block in which the GPU caught up with the host is flagged and not scored; a variant needs 3 scored blocks.
Per variant: ``--warmup`` untimed calls, then ``--iters`` timed calls per block, ``--rounds`` blocks with
the order of the variants rotated each round; the variant's time is the median of its block medians. Before
the timed calls, each shape checks that the kernel and the separate variants agree (relative L2 of ``h`` and
``out`` below 2e-2, the two copies of ``separate, eager`` bitwise).

Run on an otherwise idle gfx950 GPU (a kernel is compiled per shape, ``M`` included, on its first call)::

    python benchmark/ops/training/bench_gemm_fp6_cat.py
    python benchmark/ops/training/bench_gemm_fp6_cat.py --shapes flux1_g32 flux2_dev -o out.csv
    python benchmark/ops/training/bench_gemm_fp6_cat.py --grid    # also the envelope test's grid
"""

import argparse
import csv
import itertools
import statistics
import time

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_cat_impl as cat
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import gemm_fp6_impl
from primus_turbo.pytorch.kernels.gemm.gemm_tilescale_utils import TILESCALE_CAT_ENVELOPE
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import quantize_mxfp6_row

# name -> (M, N, K, K2, gate rows): the model shapes the envelope was chosen from (Flux.1's single block at
# 32 and 64 sequences, all rows and the image rows only, Flux.2 dev and klein 4B, HunyuanImage 2.1,
# HunyuanVideo).
SHAPES = {
    "flux1_g32": (16384, 3072, 3072, 12288, 32),
    "flux1_g32_img": (8192, 3072, 3072, 12288, 32),
    "flux1_g64": (32768, 3072, 3072, 12288, 64),
    "flux1_g64_img": (16384, 3072, 3072, 12288, 64),
    "m4096_g8": (4096, 3072, 3072, 12288, 8),
    "flux2_dev": (16384, 6144, 6144, 18432, 8),
    "flux2_klein4b": (16384, 3072, 3072, 9216, 32),
    "hunyuanimage21": (16384, 3584, 3584, 14336, 16),
    "hunyuanvideo_1seq": (32768, 3072, 3072, 12288, 1),
}
# the ring: the second copy of eager sits two slots from it
VARIANTS = ("kernel", "eager", "compiled", "eager2")
RTOL_SPOT = 2e-2  # the paths differ by two bf16 roundings
MIN_SCORED = 3  # a variant needs this many blocks in which the GPU stayed behind the host
# a block whose per-call gap is within this factor of the host's per-call enqueue time is host-bound
CPU_BOUND_RATIO = 1.2


def grid_shapes():
    """The grid of the envelope test inside ``TILESCALE_CAT_ENVELOPE``, without the shapes of ``SHAPES``."""
    grid = itertools.product((8192, 16384, 32768), (3072, 6144), (3072, 6144), (9216, 12288), (1, 64))
    return {
        f"grid_m{m}_n{n}_k{k}_k2{k2}_g{g}": (m, n, k, k2, g)
        for m, n, k, k2, g in grid
        if TILESCALE_CAT_ENVELOPE.contains(m, n, k, k2, g) and (m, n, k, k2, g) not in SHAPES.values()
    }


def _epilogue(acc, acc2, bias, x, gate, out, h):
    """The contract's epilogue (``gemm_fp6_cat_impl._two_gemms``) as one function for ``torch.compile``."""
    m, n = out.shape
    batch = gate.shape[0]
    h32 = (acc.float() + acc2.float()).to(torch.bfloat16).float() + bias.float()
    h.copy_(h32)
    res = h32.view(m // batch, batch, n) * gate.float().unsqueeze(0) + x.float().reshape(m // batch, batch, n)
    out.copy_(res.view(m, n))


class Case:
    """Operands and the variants' callables of one shape (built as in ``test_gemm_tilescale_cat.py``)."""

    def __init__(self, shape, compiled_epilogue):
        m, n, k, k2, batch = self.shape = shape
        self.k, self.k2 = k, k2
        bf = torch.bfloat16
        g = torch.Generator(device="cuda").manual_seed(0)
        xa = torch.randn(m, k, device="cuda", generator=g).to(bf)
        xm = torch.randn(m, k2, device="cuda", generator=g).to(bf)
        wa = (torch.randn(n, k, device="cuda", generator=g) * 0.02).to(bf)
        wm = (torch.randn(n, k2, device="cuda", generator=g) * 0.02).to(bf)
        self.bias = torch.randn(n, device="cuda", generator=g).to(bf)
        self.x = torch.randn(m, n, device="cuda", generator=g).to(bf)
        table = (0.1 * torch.randn(batch, 3 * n, device="cuda", generator=g)).to(bf)
        self.gate = table[:, 2 * n :]  # row stride 3N: the chunk AdaLN hands the block
        self.packs = (
            *quantize_mxfp6_row(xa, "ts_a"),
            *quantize_mxfp6_row(wa, "ts_b"),
            *quantize_mxfp6_row(xm, "ts_a"),
            *quantize_mxfp6_row(wm, "ts_b"),
        )
        self.bufs = {
            variant: (torch.empty(m, n, dtype=bf, device="cuda"), torch.empty_like(self.x))
            for variant in VARIANTS
        }
        self.epilogue = compiled_epilogue
        self.hybrid = BackendType.FLYDSL_HYBRID

    def fn(self, variant):
        out, h = self.bufs[variant]
        m, n = out.shape
        k, k2, hybrid = self.k, self.k2, self.hybrid
        if variant == "kernel":
            return lambda: cat.gemm_fp6_cat_out_impl(
                *self.packs,
                self.bias,
                self.x,
                self.gate,
                out,
                h,
                k,
                k2,
                layout="tilescale",
                default_backend=hybrid.value,
            )
        if variant in ("eager", "eager2"):
            return lambda: cat._two_gemms(
                *self.packs, self.bias, self.x, self.gate, out, h, k, k2, "tilescale", hybrid
            )

        def compiled():
            a, sa, b, sb, a2, sa2, b2, sb2 = self.packs
            g = ScalingGranularity.MX_BLOCKWISE.value
            acc = gemm_fp6_impl(a, sa, b, sb, m, n, k, torch.bfloat16, g, None, "tilescale", hybrid.value)
            acc2 = gemm_fp6_impl(
                a2, sa2, b2, sb2, m, n, k2, torch.bfloat16, g, None, "tilescale", hybrid.value
            )
            self.epilogue(acc, acc2, self.bias, self.x, self.gate, out, h)

        return compiled

    def check(self, fns):
        """Run every variant once; True when the variants agree and the two eager copies are bitwise equal."""
        for f in fns.values():
            f()
        torch.cuda.synchronize()

        def rel(a, b):
            return ((a.double() - b.double()).norm() / b.double().norm()).item()

        (ok, hk), (oe, he), (oe2, he2), (oc, hc) = (
            self.bufs[a] for a in ("kernel", "eager", "eager2", "compiled")
        )
        close = all(rel(a, b) < RTOL_SPOT for a, b in ((hk, he), (ok, oe), (hc, he), (oc, oe)))
        return close and torch.equal(oe, oe2) and torch.equal(he, he2)


def calibrate_sleep():
    """Cycles per ms of ``torch.cuda._sleep``, from two lengths (it must sleep linearly)."""
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    pts = []
    for cycles in (20_000_000, 40_000_000):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        torch.cuda._sleep(cycles)
        e1.record()
        torch.cuda.synchronize()
        pts.append(cycles / e0.elapsed_time(e1))
    if abs(pts[0] - pts[1]) / max(pts) > 0.3:
        raise RuntimeError(
            f"torch.cuda._sleep does not sleep linearly ({pts}): the measurement cannot be GPU-bound"
        )
    return statistics.mean(pts)


def time_block(fn, warmup, iters, cycles_per_ms):
    """``(median per-call GPU time in ms, whether the block is scored)`` of ``iters`` calls after a sleep."""
    t0 = time.perf_counter()
    for _ in range(warmup):
        fn()
    cpu_warm_ms = (time.perf_counter() - t0) * 1e3 / max(warmup, 1)
    torch.cuda.synchronize()
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
    torch.cuda._sleep(int(min(3000.0, max(20.0, 2.0 * cpu_warm_ms * iters)) * cycles_per_ms))
    evs[0].record()
    t1 = time.perf_counter()
    for i in range(iters):
        fn()
        evs[i + 1].record()
    cpu_per_call_ms = (time.perf_counter() - t1) * 1e3 / iters
    caught_up = bool(evs[0].query())  # the sleep kernel ended while the host was still enqueuing
    torch.cuda.synchronize()
    med = statistics.median(evs[i].elapsed_time(evs[i + 1]) for i in range(iters))
    return med, not caught_up or med > CPU_BOUND_RATIO * cpu_per_call_ms


def measure(fns, rounds, warmup, iters, cycles_per_ms):
    """``{variant: {round: block median}}`` over the scored blocks, the variants' order rotated each round."""
    res = {variant: {} for variant in fns}
    for r in range(rounds):
        for variant in VARIANTS[r % len(VARIANTS) :] + VARIANTS[: r % len(VARIANTS)]:
            med, scored = time_block(fns[variant], warmup, iters, cycles_per_ms)
            if scored:
                res[variant][r] = med
    return res


def summarize(res):
    """Ratios and the noise floor (the larger of the aggregate and the largest per-round difference of the two
    eager copies), or None when a variant has fewer than ``MIN_SCORED`` scored blocks."""
    if any(len(res[variant]) < MIN_SCORED for variant in VARIANTS):
        return None
    med = {variant: statistics.median(v.values()) for variant, v in res.items()}
    a, b = res["eager"], res["eager2"]
    floor = max(
        [abs(med["eager"] - med["eager2"]) / min(med["eager"], med["eager2"])]
        + [abs(a[r] - b[r]) / min(a[r], b[r]) for r in set(a) & set(b)]
    )
    return {
        "eager_over_kernel": med["eager"] / med["kernel"],
        "compiled_over_kernel": med["compiled"] / med["kernel"],
        "floor": floor,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shapes", nargs="*", default=[], help="names to run (default: the nine of SHAPES)")
    ap.add_argument(
        "--grid", action="store_true", help="also the envelope test's grid shapes inside the envelope"
    )
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=20, help="untimed calls before each timed block")
    ap.add_argument("--iters", type=int, default=200, help="timed calls per block")
    ap.add_argument("-o", "--output", default=None, help="CSV path")
    args = ap.parse_args()

    shapes = {**SHAPES, **(grid_shapes() if args.grid else {})}
    if args.shapes:
        shapes = {name: shapes[name] for name in args.shapes}
    torch._dynamo.config.cache_size_limit = 512  # one compiled epilogue per shape, all in one process
    torch._dynamo.config.accumulated_cache_size_limit = 4096
    compiled_epilogue = torch.compile(_epilogue, dynamic=False)
    cycles_per_ms = calibrate_sleep()
    rows = []
    for name, shape in shapes.items():
        case = Case(shape, compiled_epilogue)
        fns = {variant: case.fn(variant) for variant in VARIANTS}
        agree = case.check(fns)
        s = summarize(measure(fns, args.rounds, args.warmup, args.iters, cycles_per_ms)) if agree else None
        row = {"shape": name, "M, N, K, K2, gate rows": shape, "agree": agree, **(s or {})}
        rows.append(row)
        if not agree:
            print(f"{name} {shape}: the variants disagree, not timed")
        elif s is None:
            print(
                f"{name} {shape}: too few blocks with the GPU behind the host (is the host busy?), not scored"
            )
        else:
            print(
                f"{name:18s} {shape}: separate eager / kernel {s['eager_over_kernel']:.2f}, "
                f"separate compiled epilogue / kernel {s['compiled_over_kernel']:.2f}, "
                f"noise floor {s['floor'] * 100:.2f} %",
                flush=True,
            )
        del case, fns
        torch.cuda.empty_cache()
    if args.output and rows:
        with open(args.output, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
