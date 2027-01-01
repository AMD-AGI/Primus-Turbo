###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Time Muse Spark's soft-capped cross entropy on gfx1250: the FlyDSL statistics / gradient kernels (soft-cap
tables in LDS) against the Triton kernels they replace (``tests/pytorch/ref/muse_softcap_ce_ref.py``), after a
bitwise check. Default shape: the Muse Spark 4-GPU proxy's LM-head loss at MBS 3 (12288 rows x 202112)."""

import argparse
import os
import sys

import torch

import primus_turbo.pytorch.kernels.cross_entropy.muse_softcap_ce_impl  # noqa: F401

# repo root on the path, for the reference shared with the tests
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from tests.pytorch.ref import muse_softcap_ce_ref as ref  # noqa: E402

MULT, IGNORE = 0.17677669529663687, -100
OPS = torch.ops.primus_turbo


def _bits(t):
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _time_ms(fn, setup, warmup, reps):
    for _ in range(warmup):
        setup()
        fn()
    times = []
    for _ in range(reps):
        setup()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=12288)
    parser.add_argument("--vocab", type=int, default=202112)
    parser.add_argument("--cap", type=float, default=20.0)
    parser.add_argument("--std", type=float, default=2.0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    x0 = (torch.randn(args.rows, args.vocab, device=dev) * args.std).bfloat16()
    y = torch.randint(0, args.vocab, (args.rows,), device=dev)
    y[::97] = IGNORE
    up = torch.full((args.rows,), 1.0 / args.rows, device=dev)
    zt, tz = ref.z_table(MULT, args.cap, dev), ref.tz_table(MULT, args.cap, dev)
    half = ref.t3_half(tz)
    x = x0.clone()
    restore = lambda: x.copy_(x0)  # noqa: E731

    st_ref, loss_ref = ref.stats_ref(x, zt, y, IGNORE)
    st, loss = OPS.muse_softcap_ce_stats(x, zt, y, IGNORE)
    ref.grad_ref(x, tz, y, st_ref, up, MULT, args.cap, IGNORE, True, True, True)
    dx_ref = x.clone()
    restore()
    OPS.muse_softcap_ce_grad(x, half, y, st, up, MULT, args.cap, IGNORE, True, True, True)
    bitwise = all(torch.equal(_bits(a), _bits(b)) for a, b in ((st, st_ref), (loss, loss_ref), (x, dx_ref)))
    del dx_ref

    cases = [
        (
            "stats",
            lambda: ref.stats_ref(x, zt, y, IGNORE),
            lambda: OPS.muse_softcap_ce_stats(x, zt, y, IGNORE),
            lambda: None,
        ),
        (
            "grad",
            lambda: ref.grad_ref(x, tz, y, st_ref, up, MULT, args.cap, IGNORE, True, True, True),
            lambda: OPS.muse_softcap_ce_grad(x, half, y, st, up, MULT, args.cap, IGNORE, True, True, True),
            restore,
        ),
    ]
    print(
        f"rows={args.rows} vocab={args.vocab} cap={args.cap} std={args.std} bitwise={'PASS' if bitwise else 'FAIL'}"
    )
    for name, tri, fly, setup in cases:
        t_tri = _time_ms(tri, setup, args.warmup, args.reps)
        t_fly = _time_ms(fly, setup, args.warmup, args.reps)
        print(
            f"{name:6s} triton {t_tri:8.3f} ms  flydsl {t_fly:8.3f} ms  ({(t_fly / t_tri - 1) * 100:+.1f}%)"
        )


if __name__ == "__main__":
    main()
