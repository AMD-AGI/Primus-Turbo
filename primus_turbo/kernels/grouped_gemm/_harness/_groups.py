###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the grouped GEMM harnesses share. Not a harness itself: the contracts are the modules beside it.

Splits. How ``total`` rows are divided among ``g`` groups is part of every call, and a kernel that is
right for equal groups may be wrong for others. ``check`` of every harness therefore runs all of
``SPLITS``, and passes only if each one does:

``balanced``   equal groups, the remainder on the first ones
``ragged``     random lengths, almost none a multiple of a tile
``skewed``     one group has about 90% of the rows, the others few
``empty``      every other group has no rows, the first one included
``single``     one group has every row

Verdict. The reference is computed in fp64 from the operands the kernel gets. Every element must be
finite and within ``rtol * |ref| + atol_rms_fraction * rms`` of it, where ``rms`` is that of the
reference of the element's own group: groups of different length have outputs of different magnitude. The
signal-to-noise ratio of the worst group must reach ``min_snr_db``. A group without rows in a variable-K
GEMM has a reference of zeros and must be exactly zero. Outputs are handed over filled with NaN between
two guard regions that must come back untouched.

Timing, protocol ``grouped-gemm-latency-v1``: back-to-back calls from Python on one stream with reused
operands; device-side events around batches of about 2 ms (3 to 200 calls) after 5 warmup calls; 9 rounds, the
kernels interleaved and their order reversed every other round; median, p25 and p75 per call in integer
nanoseconds. The time includes the Python launch. Numbers are comparable within one call of ``bench`` only.
"""

import math

SPLITS = ("balanced", "ragged", "skewed", "empty", "single")
GUARD = 4096  # elements on each side of an output
PART_ELEMENTS = 1 << 30  # elements of a reference formed or compared at once, see _parts
_GUARD_BITS = {"bf16": 0x7FA5, "fp16": 0x7FA5, "fp32": 0x7FA5A5A5}  # NaN payloads no kernel computes
_QUIET_NAN = {"bf16": 0x7FC0, "fp16": 0x7E00, "fp32": 0x7FC00000}
# By the precision of the output, as for the dense GEMM: about 4 ulp for the rounding of the result and
# the order of the fp32 accumulation.
TOLERANCE = {
    "bf16": {"rtol": 1 / 128, "atol_rms_fraction": 1 / 128, "min_snr_db": 40.0},
    "fp16": {"rtol": 1 / 1024, "atol_rms_fraction": 1 / 1024, "min_snr_db": 58.0},
    "fp32": {"rtol": 1 / 16384, "atol_rms_fraction": 1 / 16384, "min_snr_db": 90.0},
}


def dtype(precision):
    import torch

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {list(dtypes)}, not {precision!r}")
    return dtypes[precision]


def _bits(precision):
    import torch

    return torch.int32 if precision == "fp32" else torch.int16


def check_shape(shape, fields, layout, layouts, precision, precisions):
    """Raise ValueError for a request this harness does not define."""
    if layout not in layouts:
        raise ValueError(f"layout must be one of {list(layouts)}, not {layout!r}")
    if precision not in precisions:
        raise ValueError(f"precision must be one of {list(precisions)}, not {precision!r}")
    if sorted(shape) != sorted(fields) or not all(isinstance(shape[f], int) and shape[f] > 0 for f in fields):
        raise ValueError(f"a shape gives a positive integer for each of {list(fields)}, not {shape!r}")


def split(name, total, g, seed=0):
    """``g`` group lengths (a list of ints) that sum to ``total``; the same arguments give the same ones."""
    import torch

    if name not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}, not {name!r}")
    if name == "single":
        return [total if i == g // 2 else 0 for i in range(g)]
    if name == "balanced":
        weights = [1.0] * g
    elif name == "empty":
        weights = [float(i % 2) for i in range(g)] if g > 1 else [1.0]
    elif name == "skewed":
        weights = [9.0 * max(g - 1, 1) if i == g // 3 else 1.0 for i in range(g)]
    else:
        rng = torch.Generator().manual_seed(seed * 7919 + total * 31 + g)
        weights = (0.05 + torch.rand(g, generator=rng, dtype=torch.float64)).tolist()
    whole = sum(weights)
    lens = [int(total * w / whole) for w in weights]
    live = [i for i, w in enumerate(weights) if w]
    for i in range(total - sum(lens)):
        lens[live[i % len(live)]] += 1
    return lens


def offsets(lens, device):
    """The int64 prefix sums ``[g + 1]`` of group lengths, on the device."""
    import torch

    offs = [0]
    for n in lens:
        offs.append(offs[-1] + n)
    return torch.tensor(offs, dtype=torch.int64, device=device)


def generator(shape, seed, device=None):
    """``(generator, device)``, seeded from the shape and ``seed``."""
    import torch

    device = torch.device("cuda" if device is None else device)
    g = torch.Generator(device=device)
    g.manual_seed(seed * 1000003 + shape["m"] * 10007 + shape["n"] * 101 + shape["k"] * 7 + shape["g"])
    return g, device


def guarded_out(dims, precision, device, fill=None):
    """``(buffer, out)``: an output of shape ``dims`` inside a buffer with a guard region on each side,
    filled with NaN, or with the values of ``fill``."""
    import torch

    count = math.prod(dims)
    buf = torch.full((count + 2 * GUARD,), _GUARD_BITS[precision], dtype=_bits(precision), device=device)
    buf[GUARD : GUARD + count] = _QUIET_NAN[precision]
    out = buf[GUARD : GUARD + count].view(dtype(precision)).view(dims)
    if fill is not None:
        out.copy_(fill)
    return buf, out


def guard_intact(buf, count):
    bits = _GUARD_BITS["fp32" if buf.element_size() == 4 else "bf16"]
    return bool((buf[:GUARD] == bits).all() and (buf[GUARD + count :] == bits).all())


def _sci(x):
    return "nan" if x != x else f"{x:.6e}"


def _parts(rows, cols):
    """Slices of ``rows`` rows with fewer than 2^31 elements each: past that, torch gave wrong fp64 products on gfx1250."""
    step = max(1, PART_ELEMENTS // max(cols, 1))
    return [slice(lo, min(lo + step, rows)) for lo in range(0, rows, step)]


def product(left, right):
    """``left @ right`` in fp64 for a reference, formed in parts of the rows of ``left``."""
    import torch

    rows, cols = left.shape[0], right.shape[1]
    parts = [left[part] @ right for part in _parts(rows, cols)]
    return parts[0] if len(parts) == 1 else torch.cat(parts) if parts else left @ right


def compare(pairs, tolerance):
    """``(checks, metrics)`` over the groups of one output: ``pairs`` yields ``(out, ref)`` per group. Raises
    RuntimeError for a reference that is not finite: every comparison with it is false, so a wrong output would pass."""
    import torch

    elements = nonfinite = violations = 0
    worst_snr, max_rel = math.inf, 0.0
    for got, ref in pairs:
        if not got.numel():
            continue
        parts = [(got[part], ref[part].double()) for part in _parts(got.shape[0], got[0].numel())]
        elements += got.numel()
        if not all(bool(torch.isfinite(r).all()) for _, r in parts):
            raise RuntimeError("the reference of a group is not finite: there is nothing to compare with")
        bad = sum(int((~torch.isfinite(x)).sum()) for x, _ in parts)
        nonfinite += bad
        if bad:
            violations, worst_snr, max_rel = violations + got.numel(), -math.inf, math.inf
            continue
        rms = math.sqrt(sum(float(r.pow(2).sum()) for _, r in parts) / got.numel())
        square, peak = 0.0, 0.0
        for x, r in parts:
            err = (x.double() - r).abs()
            bound = tolerance["rtol"] * r.abs() + tolerance["atol_rms_fraction"] * rms
            violations += int((err > bound).sum())
            square, peak = square + float(err.pow(2).sum()), max(peak, float(err.max()))
        rms_err = math.sqrt(square / got.numel())
        if rms_err:
            worst_snr = min(worst_snr, 20 * math.log10(rms / rms_err) if rms else -math.inf)
        if peak:
            max_rel = max(max_rel, peak / rms if rms else math.inf)
    checks = {
        "all_finite": nonfinite == 0,
        "elementwise_bound": violations == 0,
        "snr": worst_snr >= tolerance["min_snr_db"],
    }
    metrics = {
        "elements": elements,
        "nonfinite": nonfinite,
        "violations": violations,
        "worst_group_snr_db": _sci(worst_snr),
        "max_abs_err_over_group_rms": _sci(max_rel),
    }
    return checks, metrics


def run(fn, operands, refs, dims, precision, tolerance, bounds=None, fill=None):
    """One case: ``fn(*operands, out)`` twice, each into a fresh guarded output of shape ``dims``. ``refs`` has the
    reference of each group, which is ``out[bounds[i] : bounds[i + 1]]``, or ``out[i]`` without ``bounds``.
    An exception of the kernel propagates."""
    import torch

    device, runs, intact = operands[0].device, [], True
    for _ in range(2):
        buf, out = guarded_out(dims, precision, device, fill)
        fn(*operands, out)
        torch.cuda.synchronize(device)
        intact = intact and guard_intact(buf, math.prod(dims))
        runs.append(list(out) if bounds is None else [out[lo:hi] for lo, hi in zip(bounds, bounds[1:])])
    checks, metrics = compare(zip(runs[0], refs), tolerance)
    bits = _bits(precision)
    same = all(torch.equal(x.view(bits), y.view(bits)) for x, y in zip(*runs))
    return {"guard_intact": intact, **checks}, metrics, {"bitwise_repeatable": same}


def verdict(cases):
    """The result of a ``check`` from its cases ``{name: (checks, metrics, observations)}``: a check holds
    if it does in every case. ``failed`` names the cases where one did not."""
    names = next(iter(cases.values()))[0]
    checks = {name: all(case[0][name] for case in cases.values()) for name in names}
    snr = min(float(case[1]["worst_group_snr_db"]) for case in cases.values())
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "failed": [name for name, case in cases.items() if not all(case[0].values())],
        "metrics": {
            "snr_db": _sci(snr),
            **{f"{name}.{key}": value for name, case in cases.items() for key, value in case[1].items()},
        },
        "observations": {"bitwise_repeatable": all(case[2]["bitwise_repeatable"] for case in cases.values())},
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


def _quantile(ordered, fraction):
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def bench(fns, operands, dims, precision, protocol):
    """Time the kernels ``{name: fn}``, called as ``fn(*operands, out)``, in one interleaved run."""
    import torch

    p, device = protocol, operands[0].device
    outs = {name: torch.zeros(dims, dtype=dtype(precision), device=device) for name in fns}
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
            "median_ns": _quantile(s, 0.5),
            "p25_ns": _quantile(s, 0.25),
            "p75_ns": _quantile(s, 0.75),
            "samples_ns": samples[name],
            "batch": batch[name],
        }
    return stats


def supported(cell, request, fields):
    """Whether ``cell`` is a candidate for ``request``: it declares the layout and the precision, its
    ``shapes`` cover the shape, and its ``supports`` function, if it has one, agrees."""
    from primus_turbo import kernels

    if request["layout"] not in cell.layouts or request["precision"] not in cell.precisions:
        return False
    if not cell.covers({field: request[field] for field in fields}):
        return False
    supports = kernels.supports(cell)
    return supports is None or bool(supports(request))


# ---- MXFP8 operands: E4M3 or E5M2 values with one E8M0 scale per row and 32 consecutive elements ----

MX_BLOCK = 32
E8M0_BIAS = 127
_FP8_MAX = {"e4m3": 448.0, "e5m2": 57344.0}


def mx_quantize(x, fmt):
    """``(x_fp8, scale)`` of a float ``[rows, cols]``, ``cols`` a multiple of 32: per block the power of two
    that brings its largest magnitude into the top binade of the format, as ``torch.float8_e8m0fnu``
    ``[rows, cols / 32]``, and the block divided by it, rounded."""
    import torch

    rows, cols = x.shape
    top = _FP8_MAX[fmt]
    blocks = x.reshape(rows, cols // MX_BLOCK, MX_BLOCK)
    amax = blocks.abs().amax(dim=-1).clamp_min(2.0**-100)
    bits = (torch.floor(torch.log2(amax)) - math.floor(math.log2(top)) + E8M0_BIAS).clamp(0, 254)
    factor = torch.exp2(bits - E8M0_BIAS).unsqueeze(-1)
    fp8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}[fmt]
    q = (blocks / factor).clamp(-top, top).reshape(rows, cols).to(fp8)
    return q, bits.to(torch.uint8).view(torch.float8_e8m0fnu)


def mx_dequantize(q, scale):
    """The real values, in fp64, of an MXFP8 operand."""
    import torch

    factor = torch.exp2(scale.view(torch.uint8).double() - E8M0_BIAS)
    return q.double() * factor.repeat_interleave(MX_BLOCK, dim=-1)


def mx_random(rows, cols, fmt, rng, device):
    """A quantized ``[rows, cols]``: normal values whose magnitude varies from block to block."""
    import torch

    x = torch.randn((rows, cols), generator=rng, device=device, dtype=torch.float32)
    spread = torch.randint(-3, 4, (rows, cols // MX_BLOCK), generator=rng, device=device)
    return mx_quantize(x * torch.exp2(spread.float()).repeat_interleave(MX_BLOCK, dim=1), fmt)


def mx_formats(precision):
    """``(format of a, format of b)`` of ``mxfp8_<a>`` or ``mxfp8_<a>x<b>``."""
    formats = precision.removeprefix("mxfp8_").split("x")
    return formats[0], formats[-1]
