###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the FP8 GEMM harnesses share: E4M3 quantization against a given scale, the check of a
kernel ``fn(*operands, out)`` with a bfloat16 output, and its timing. Not a harness itself: the
operators are ``gemm_fp8_tensorwise.py``, ``gemm_fp8_rowwise.py`` and ``gemm_fp8_blockwise.py``.

The bounds are those of a bfloat16 result (``gemm.py``): the reference is computed in fp64 from the
FP8 operands and their scales, so the quantization error is not in it. The output is handed to the
kernel filled with NaN between two guard regions. Timing follows ``gemm-latency-v1``.
"""

from primus_turbo.kernels.gemm._harness import gemm as _gemm

OUT_PRECISION = "bf16"


def seeded(shape, seed, device=None):
    """A generator on the device, seeded from the shape and ``seed``."""
    import torch

    device = torch.device("cuda" if device is None else device)
    g = torch.Generator(device=device)
    g.manual_seed(seed * 1000003 + shape["m"] * 10007 + shape["n"] * 101 + shape["k"])
    return g, device


def e4m3(device):
    """E4M3 as the matrix instructions of the GPU read it: ``fnuz`` on gfx942, OCP from gfx950 on."""
    import torch

    fnuz = torch.cuda.get_device_capability(device) == (9, 4)
    return torch.float8_e4m3fnuz if fnuz else torch.float8_e4m3fn


def to_fp8(x, scale_inv):
    """``x / scale_inv`` rounded to E4M3; ``scale_inv`` broadcasts against ``x``."""
    return (x / scale_inv).to(e4m3(x.device))


def scale_of(amax):
    """The float32 factor that maps E4M3's range onto magnitudes up to ``amax``."""
    import torch

    return (amax.clamp_min(1e-12) / torch.finfo(e4m3(amax.device)).max).to(torch.float32)


def check(fn, operands, ref, shape):
    """Run ``fn(*operands, out)`` and compare ``out`` with ``ref``; the result of a harness ``check``."""
    import torch

    m, n = shape["m"], shape["n"]
    device = operands[0].device
    buf, out = _gemm.guarded_out(m, n, OUT_PRECISION, device)
    fn(*operands, out)
    torch.cuda.synchronize(device)
    checks, metrics = _gemm.compare(out, ref, OUT_PRECISION)
    checks = {"guard_intact": _gemm.guard_intact(buf, m * n), **checks}
    _, again = _gemm.guarded_out(m, n, OUT_PRECISION, device)
    fn(*operands, again)
    torch.cuda.synchronize(device)
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "metrics": metrics,
        "observations": {
            "bitwise_repeatable": bool(torch.equal(out.view(torch.int16), again.view(torch.int16)))
        },
    }


def _time_batch(fn, operands, out, calls):
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(calls):
        fn(*operands, out)
    end.record()
    end.synchronize()
    return int(start.elapsed_time(end) * 1e6 / calls)


def bench(fns, operands, shape, protocol):
    """Time the kernels ``{name: fn}`` on ``operands`` in one interleaved run (``gemm-latency-v1``)."""
    import torch

    p = protocol
    device = operands[0].device
    outs = {name: torch.empty((shape["m"], shape["n"]), dtype=torch.bfloat16, device=device) for name in fns}
    order, batch = sorted(fns), {}
    for name in order:
        for _ in range(p["warmup_calls"]):
            fns[name](*operands, outs[name])
        torch.cuda.synchronize(device)
        estimate = max(_time_batch(fns[name], operands, outs[name], p["min_batch"]), 1)
        batch[name] = max(p["min_batch"], min(p["max_batch"], p["target_batch_ns"] // estimate))
    samples = {name: [] for name in order}
    for r in range(p["rounds"]):
        for name in order if r % 2 == 0 else order[::-1]:
            samples[name].append(_time_batch(fns[name], operands, outs[name], batch[name]))
    stats = {}
    for name in order:
        s = sorted(samples[name])
        stats[name] = {
            "median_ns": _gemm._quantile(s, 0.5),
            "p25_ns": _gemm._quantile(s, 0.25),
            "p75_ns": _gemm._quantile(s, 0.75),
            "samples_ns": samples[name],
            "batch": batch[name],
        }
    return stats
