###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the attention harnesses share: the operands in a storage order, the forms of a call, the reference, the check
of a Cell's ``fwd`` and ``bwd`` together, and the timing. Not a harness itself: the contracts are the modules beside it.

A Cell is handed to the harness as ``{"fwd": fn, "bwd": fn}`` (``primus_turbo.kernels.entry`` under a contract of
several ``ENTRIES``), and so is a baseline. The logical shapes are q ``[b, sq, hq, dqk]``, k ``[b, sk, hk, dqk]``,
v ``[b, sk, hk, dv]``, out and dout ``[b, sq, hq, dv]``; the layout says in which order they are stored.

The mask is aligned to the bottom right: query ``i`` sees key ``j`` iff ``j <= i + sk - sq`` when causal, and
``j >= i + sk - sq - left`` (``left >= 0``), ``j <= i + sk - sq + right`` (``right >= 0``) for a window
``(left, right)``. A sink is one more logit per query head in the softmax denominator, with no value behind it. The
reference is computed in fp32 from the operands, one head at a time; the gradients are the analytic ones of that
softmax. The shapes the harness uses keep ``sq <= sk``, so that every query sees a key.

The check runs ``fwd`` and then ``bwd`` on the ``out`` and ``lse`` that ``fwd`` returned, twice, and compares ``out``,
``dq``, ``dk``, ``dv`` and, with a sink, ``dsink`` with the reference: every element finite and the relative Frobenius
error ``|x - ref| / |ref|`` within the bound of the precision; the operands must come back unchanged. Whether the second
run gives the same bits is recorded, not required.

Timing, protocol ``attention-fwd-bwd-latency-v1``: the forward and the backward of each kernel timed apart, each as
back-to-back calls from Python on one stream with reused inputs, device-side events around batches of about 2 ms (3 to
200 calls) after 3 warmup calls; 9 rounds, the kernels interleaved and their order reversed every round. ``median_ns``
is the sum of the forward's and the backward's medians, both also reported. The time includes the Python launch and
whatever the entries allocate. Numbers are only comparable within one call of ``bench``.
"""

import math

# The relative Frobenius error of every output (out, dq, dk, dv) against the fp32 reference: about 40 dB for bf16 and
# 54 dB for fp16, the bounds main's attention tests and the migrated Cells' own tests use. The gradient of a sink sums
# over every row of a head, so it gets twice the bound.
TOLERANCE = {"bf16": {"rel": 1e-2}, "fp16": {"rel": 2e-3}}
SINK_FACTOR = 2.0
PROTOCOL = {
    "name": "attention-fwd-bwd-latency-v1",
    "warmup_calls": 3,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round; forward and backward timed apart",
}
# The storage orders of the operands: the axes of the logical [b, s, h, d] in the order they are laid out.
ORDERS = {"bshd": (0, 1, 2, 3), "sbhd": (1, 0, 2, 3), "bhsd": (0, 2, 1, 3)}


def dtype(precision):
    import torch

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {list(dtypes)}, not {precision!r}")
    return dtypes[precision]


def stored(logical, layout):
    """``logical`` ([b, s, h, d]) copied into the storage order ``layout`` and returned as a [b, s, h, d] view."""
    order = ORDERS[layout]
    inverse = [order.index(axis) for axis in range(4)]
    return logical.permute(*order).contiguous().permute(*inverse)


def shapes_of(shape):
    """The logical shapes of q, k, v and out; ValueError for a shape the harnesses do not define."""
    fields = ("b", "sq", "sk", "hq", "hk", "dqk", "dv")
    if sorted(shape) != sorted(fields) or not all(isinstance(shape[f], int) and shape[f] > 0 for f in fields):
        raise ValueError(
            f"an attention shape gives a positive integer for each of {list(fields)}, not {shape!r}"
        )
    b, sq, sk, hq, hk, dqk, dv = (shape[f] for f in fields)
    if hq % hk:
        raise ValueError(f"hq ({hq}) is a multiple of hk ({hk})")
    return (b, sq, hq, dqk), (b, sk, hk, dqk), (b, sk, hk, dv), (b, sq, hq, dv)


# ---- the forms of a call ----


def form_of(form, takes):
    """``form`` with the default of every field of ``takes`` that it leaves out."""
    form = dict(form or {})
    for field, value in form.items():
        if field not in takes or value not in takes[field]:
            raise ValueError(f"no form {field}={value!r}; the forms are {takes}")
    return {**{field: values[0] for field, values in takes.items()}, **form}


def window_of(shape, causal):
    """The window a call of the ``window`` form uses: a quarter of the keys to the left, and to the right nothing past
    the diagonal with ``causal`` and no bound without."""
    return (max(1, shape["sk"] // 4), 0 if causal else -1)


def keywords(form, takes, shape, device, seed=0):
    """The keyword arguments of both entries for a form: ``causal``, ``softmax_scale``, ``window`` and ``sink``."""
    import torch

    form = form_of(form, takes)
    causal = bool(form.get("causal", False))
    window = window_of(shape, causal) if form.get("window", False) else (-1, -1)
    sink = None
    if form.get("sink", False):
        g = torch.Generator(device=device)
        g.manual_seed(seed * 131 + 7)
        sink = torch.randn(shape["hq"], generator=g, device=device, dtype=torch.float32)
    scale = 0.9 * shape["dqk"] ** -0.5  # not the default, so that a Cell that ignores it is caught
    return {"causal": causal, "softmax_scale": scale, "window": window, "sink": sink}


# ---- the reference ----


def visible(sq, sk, causal, window, device):
    """The [sq, sk] mask of the keys each query sees (bottom-right aligned)."""
    import torch

    i = torch.arange(sq, device=device).view(-1, 1)
    j = torch.arange(sk, device=device).view(1, -1)
    diagonal = i + (sk - sq)
    seen = torch.ones(sq, sk, dtype=torch.bool, device=device)
    left, right = window
    if causal:
        seen &= j <= diagonal
    if left >= 0:
        seen &= j >= diagonal - left
    if right >= 0:
        seen &= j <= diagonal + right
    return seen


def reference(q, k, v, dout, causal, softmax_scale, window, sink):
    """``(out, dq, dk, dv, dsink)`` in fp32 from fp32 [b, s, h, d] operands, one head at a time."""
    import torch

    b, sq, hq, _ = q.shape
    sk, hk, dv = k.shape[1], k.shape[2], v.shape[3]
    group = hq // hk
    seen = visible(sq, sk, causal, window, q.device)
    out = torch.zeros(b, sq, hq, dv, dtype=torch.float32, device=q.device)
    dq, dk, dv_ = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    dsink = None if sink is None else torch.zeros_like(sink, dtype=torch.float32)
    for n in range(b):
        for h in range(hq):
            g = h // group
            qh, kh, vh, doh = q[n, :, h], k[n, :, g], v[n, :, g], dout[n, :, h]
            s = (qh @ kh.T) * softmax_scale
            s = s.masked_fill(~seen, float("-inf"))
            m = s.amax(dim=1, keepdim=True)
            if sink is not None:
                m = torch.maximum(m, sink[h].view(1, 1))
            m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            p = torch.exp(s - m)
            denominator = p.sum(dim=1, keepdim=True)
            if sink is not None:
                denominator = denominator + torch.exp(sink[h] - m)
            safe = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
            p = p / safe
            oh = p @ vh
            out[n, :, h] = oh
            dp = doh @ vh.T
            delta = (doh * oh).sum(dim=1, keepdim=True)
            ds = p * (dp - delta)
            dq[n, :, h] = (ds @ kh) * softmax_scale
            dk[n, :, g] += (ds.T @ qh) * softmax_scale
            dv_[n, :, g] += p.T @ doh
            if sink is not None:
                p_sink = torch.exp(sink[h] - m) / safe
                dsink[h] -= (p_sink * delta).sum()
    return out, dq, dk, dv_, dsink


# ---- check ----


def _sci(x):
    return "nan" if x != x else f"{x:.6e}"


def compare(x, ref, bound):
    """``(checks, metrics)`` of one output against its reference: finite, and the relative Frobenius error."""
    import torch

    got = x.float()
    nonfinite = int((~torch.isfinite(got)).sum())
    norm = float(ref.norm())
    if nonfinite:
        rel = math.inf
    else:
        rel = float((got - ref).norm()) / norm if norm else (0.0 if float(got.norm()) == 0 else math.inf)
    snr = math.inf if rel == 0 else -20 * math.log10(rel) if rel != math.inf else -math.inf
    checks = {"all_finite": nonfinite == 0, "relative_error": rel <= bound}
    return checks, {
        "elements": x.numel(),
        "nonfinite": nonfinite,
        "relative_error": _sci(rel),
        "snr_db": _sci(snr),
    }


def check(fns, make, shape, takes, tolerance, form=None, seed=0):
    """Run ``fns["fwd"]`` and then ``fns["bwd"]`` on what it returned, twice, and compare with the reference; the result
    of a harness ``check``. ``make(seed)`` returns ``(fwd operands, bwd operands but out and lse, dout, reference
    operands)``: the operands each entry takes before ``out`` and ``lse``, and the fp32 [b, s, h, d] q, k, v and dout the
    reference is computed from. An exception of the kernel propagates."""
    import torch

    fwd_ops, bwd_ops, dout, ref_ops = make(seed)
    device = dout.device
    kw = keywords(form, takes, shape, device, seed)
    before = [t.clone() for t in (*fwd_ops, *bwd_ops, dout) if torch.is_tensor(t)]
    ref_out, ref_dq, ref_dk, ref_dv, ref_dsink = reference(
        *ref_ops, kw["causal"], kw["softmax_scale"], kw["window"], kw["sink"]
    )
    b, sq, hq, _ = ref_ops[0].shape
    runs = []
    for _ in range(2):
        out, lse = fns["fwd"](*fwd_ops, **kw)
        grads = fns["bwd"](dout, *bwd_ops, out, lse, **kw)
        torch.cuda.synchronize(device)
        runs.append((out, *grads[:3], grads[3] if len(grads) > 3 else None))
    out, dq, dk, dv, dsink = runs[0]
    bound = tolerance["rel"]
    checks = {
        "shapes": tuple(out.shape) == tuple(ref_out.shape)
        and (tuple(dq.shape), tuple(dk.shape), tuple(dv.shape))
        == (tuple(ref_dq.shape), tuple(ref_dk.shape), tuple(ref_dv.shape)),
        "operands_intact": all(
            torch.equal(t, c)
            for t, c in zip([t for t in (*fwd_ops, *bwd_ops, dout) if torch.is_tensor(t)], before)
        ),
    }
    metrics = {}
    if checks["shapes"]:
        named = [("out", out, ref_out, bound), ("dq", dq, ref_dq, bound), ("dk", dk, ref_dk, bound)]
        named.append(("dv", dv, ref_dv, bound))
        if ref_dsink is not None:
            checks["dsink_given"] = dsink is not None
            if dsink is not None:
                named.append(("dsink", dsink, ref_dsink, SINK_FACTOR * bound))
        for name, x, ref, limit in named:
            got, measured = compare(x, ref, limit)
            checks.update({f"{name}_{c}": ok for c, ok in got.items()})
            metrics[name] = measured
        snrs = [float(m["snr_db"]) for m in metrics.values()]
        metrics["snr_db"] = _sci(min(snrs))
    same = all(
        (x is None and y is None) or (x is not None and y is not None and torch.equal(x, y))
        for x, y in zip(runs[0], runs[1])
    )
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "metrics": metrics,
        "observations": {"bitwise_repeatable": bool(same)},
    }


# ---- bench ----


def _time_batch(call, calls):
    import torch

    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(calls):
        call()
    end.record()
    end.synchronize()
    return int(start.elapsed_time(end) * 1e6 / calls)


def _quantile(ordered, fraction):
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def bench(fns, make, shape, takes, protocol, form=None, seed=0):
    """Time the kernels ``{name: {"fwd": fn, "bwd": fn}}``, the forward and the backward apart, in one interleaved run.

    Returns ``{name: {"median_ns", "fwd_median_ns", "bwd_median_ns", "fwd_p25_ns", ..., "batch"}}``. Check the
    kernels first: this function does not look at what they compute."""
    import torch

    p = protocol
    fwd_ops, bwd_ops, dout, _ = make(seed)
    device = dout.device
    kw = keywords(form, takes, shape, device, seed)
    calls = {}
    for name, pair in fns.items():
        out, lse = pair["fwd"](*fwd_ops, **kw)
        calls[(name, "fwd")] = lambda f=pair["fwd"]: f(*fwd_ops, **kw)
        calls[(name, "bwd")] = lambda f=pair["bwd"], o=out, s=lse: f(dout, *bwd_ops, o, s, **kw)
    order, batch = sorted(calls), {}
    for key in order:
        for _ in range(p["warmup_calls"]):
            calls[key]()
        torch.cuda.synchronize(device)
        estimate = max(_time_batch(calls[key], p["min_batch"]), 1)
        batch[key] = max(p["min_batch"], min(p["max_batch"], p["target_batch_ns"] // estimate))
    samples = {key: [] for key in order}
    for r in range(p["rounds"]):
        for key in order if r % 2 == 0 else order[::-1]:
            samples[key].append(_time_batch(calls[key], batch[key]))
    stats = {}
    for name in sorted(fns):
        entry = {}
        for part in ("fwd", "bwd"):
            s = sorted(samples[(name, part)])
            entry.update(
                {
                    f"{part}_median_ns": _quantile(s, 0.5),
                    f"{part}_p25_ns": _quantile(s, 0.25),
                    f"{part}_p75_ns": _quantile(s, 0.75),
                    f"{part}_samples_ns": samples[(name, part)],
                    f"{part}_batch": batch[(name, part)],
                }
            )
        entry["median_ns"] = entry["fwd_median_ns"] + entry["bwd_median_ns"]
        stats[name] = entry
    return stats


def flops(shape):
    """The nominal floating-point operations of a forward and its backward, without the mask: 2 products forward,
    5 backward (the forward's recomputed scores included)."""
    b, sq, sk, hq = shape["b"], shape["sq"], shape["sk"], shape["hq"]
    forward = 2 * b * hq * sq * sk * (shape["dqk"] + shape["dv"])
    return forward * 7 // 2
