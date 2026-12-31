###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Flex attention contract for Kernel Cells: softmax attention with a mask and a score mod from a fixed menu, forward
and backward, dense calls, bf16 / fp16 operands.

A Cell has three entries used together (``frameworks: [pytorch]``)::

    prepare(mask, *, batch, heads, seqlen_q, seqlen_k, device) -> context
    forward(q, k, v, out, lse, *, scale, mask, score_mod, num_splits) -> None
    backward(dout, q, k, v, out, lse, dq, dk, dv, *, scale, mask, score_mod) -> None

``prepare`` makes the explicit mask context of a mask spec for calls of that geometry, which the caller keeps for as long
as it runs calls with it and releases by dropping it; ``forward`` and ``backward`` take it as ``mask`` (None: no mask).
q ``[b, sq, hq, dqk]``, k ``[b, sk, hk, dqk]``, v ``[b, sk, hk, dv]`` and dout ``[b, sq, hq, dv]`` are torch tensors on
one GPU, all of the dtype of the precision, stored in the order of the layout (``bshd`` contiguous, ``bhsd`` a view of a
contiguous [b, h, s, d]); hq is a multiple of hk. The caller owns every output: ``out`` [b, sq, hq, dv] and dq, dk, dv
(of the shapes, dtype and storage order of q, k and v) are preallocated and every element written; ``lse`` is a
contiguous float32 [b, hq, sq], the natural-log logsumexp of the modified, masked scores. ``scale`` multiplies ``q . k``
before the score mod. Both enqueue on torch's current stream.

The forms of a call (``TAKES``): ``mask`` ``none``, ``causal`` (``("causal",)``: key j seen by query i iff j <= i, aligned
to the top left), ``sliding_window`` (``("sliding_window", left, right)``: i - left <= j <= i + right; the harness uses
left sk // 4, right sk // 8) or ``document`` (``("document", doc_ids)``, doc_ids a contiguous int32 [b, s]: causal inside
a document, sq == sk); ``score_mod`` ``none`` or ``softcap`` (``("softcap", cap)``: ``cap * tanh(score / cap)``, the
harness uses cap 2). A Cell lists in ``takes`` of its manifest what it runs and refuses the rest with ``ValueError``.
Variable-length calls (``cu_seqlens``) and ``rel_bias`` are not in this contract.

The reference is the same attention in fp32, one head at a time; every output (out, lse, dq, dk, dv) is finite and
within a relative Frobenius error of 1e-2 (bf16) or 2e-3 (fp16) of it, the bounds of the attention contracts. The
evidence of every Cell includes the shapes of ``REQUIRED`` in the first form it takes, and those of ``REQUIRED_FORMS``
in the others, as far as the Cell takes them. Timing as the attention contracts: protocol ``flex-fwd-bwd-latency-v1``,
the forward and the backward timed apart, ``median_ns`` their sum.

Its words, ``FIELDS``, ``ENTRIES``, ``OPERANDS``, ``KEYWORDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``, are the
literals below, as are the shapes the evidence requires: ``python -m primus_turbo.kernels check`` reads them without
importing this module and holds the manifests and the entries of the Cells to them.
"""

import math

FIELDS = ("b", "sq", "sk", "hq", "hk", "dqk", "dv")
ENTRIES = ("prepare", "forward", "backward")
OPERANDS = {
    "prepare": ("mask",),
    "forward": ("q", "k", "v", "out", "lse"),
    "backward": ("dout", "q", "k", "v", "out", "lse", "dq", "dk", "dv"),
}
KEYWORDS = {
    "prepare": ("batch", "heads", "seqlen_q", "seqlen_k", "device"),
    "forward": ("scale", "mask", "score_mod", "num_splits"),
    "backward": ("scale", "mask", "score_mod"),
}
LAYOUTS = ("bshd", "bhsd")
PRECISIONS = ("bf16", "fp16")
TAKES = {
    "mask": ("none", "causal", "sliding_window", "document"),
    "score_mod": ("none", "softcap"),
}

# GQA 4:1 at head dim 128; MHA at head dim 64 with sq < sk and a length that is no tile's multiple; MLA-shaped heads.
# The other forms run on equal lengths, which the document mask needs.
REQUIRED = ((2, 1024, 1024, 16, 4, 128, 128), (1, 777, 1024, 8, 8, 64, 64), (1, 512, 512, 16, 16, 192, 128))
REQUIRED_FORMS = ((2, 1024, 1024, 16, 4, 128, 128), (1, 777, 777, 8, 8, 64, 64))
TOLERANCE = {"bf16": {"rel": 1e-2}, "fp16": {"rel": 2e-3}}
SOFTCAP = 2.0
PROTOCOL = {
    "name": "flex-fwd-bwd-latency-v1",
    "warmup_calls": 3,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round; forward and backward timed apart",
}
_ORDERS = {"bshd": (0, 1, 2, 3), "bhsd": (0, 2, 1, 3)}


def _dtype(precision):
    import torch

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
    if precision not in dtypes:
        raise ValueError(f"precision must be one of {list(dtypes)}, not {precision!r}")
    return dtypes[precision]


def _stored(logical, layout):
    order = _ORDERS[layout]
    inverse = [order.index(axis) for axis in range(4)]
    return logical.permute(*order).contiguous().permute(*inverse)


def _empty(dims, dtype, layout, device):
    import torch

    order = _ORDERS[layout]
    inverse = [order.index(axis) for axis in range(4)]
    return torch.empty([dims[a] for a in order], dtype=dtype, device=device).permute(*inverse)


def _form(form):
    form = dict(form or {})
    for field, value in form.items():
        if field not in TAKES or value not in TAKES[field]:
            raise ValueError(f"no form {field}={value!r}; the forms are {TAKES}")
    return {**{field: values[0] for field, values in TAKES.items()}, **form}


def _doc_ids(b, s, device):
    """Three documents per sequence (a third, a quarter, the rest), shifted by one row from one sequence to the next."""
    import torch

    ids = torch.empty(b, s, dtype=torch.int32, device=device)
    for n in range(b):
        cut1, cut2 = max(1, s // 3 + n), max(2, s // 3 + s // 4 + n)
        ids[n, :cut1], ids[n, cut1:cut2], ids[n, cut2:] = 0, 1, 2
    return ids.contiguous()


def _mask_spec(kind, shape, device):
    sq, sk = shape["sq"], shape["sk"]
    if kind == "causal":
        return ("causal",)
    if kind == "sliding_window":
        return ("sliding_window", max(1, sk // 4), max(1, sk // 8))
    if kind == "document":
        if sq != sk:
            raise ValueError(f"a document mask is for sq == sk, not {sq} and {sk}")
        return ("document", _doc_ids(shape["b"], sq, device))
    return None


def _visible(spec, n, sq, sk, device):
    import torch

    i = torch.arange(sq, device=device).view(-1, 1)
    j = torch.arange(sk, device=device).view(1, -1)
    if spec is None:
        return torch.ones(sq, sk, dtype=torch.bool, device=device)
    if spec[0] == "causal":
        return j <= i
    if spec[0] == "sliding_window":
        return (j >= i - spec[1]) & (j <= i + spec[2])
    doc = spec[1][n].long()
    return (j <= i) & (doc.view(-1, 1) == doc.view(1, -1))


def reference(q, k, v, dout, spec, softcap, scale):
    """``(out, lse, dq, dk, dv)`` in fp32 from fp32 [b, s, h, d] operands, one head at a time."""
    import torch

    b, sq, hq, _ = q.shape
    sk, hk, dv = k.shape[1], k.shape[2], v.shape[3]
    group = hq // hk
    out = torch.zeros(b, sq, hq, dv, dtype=torch.float32, device=q.device)
    lse = torch.empty(b, hq, sq, dtype=torch.float32, device=q.device)
    dq, dk, dv_ = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    for n in range(b):
        seen = _visible(spec, n, sq, sk, q.device)
        for h in range(hq):
            g = h // group
            qh, kh, vh, doh = q[n, :, h], k[n, :, g], v[n, :, g], dout[n, :, h]
            raw = (qh @ kh.T) * scale
            t = torch.tanh(raw / softcap) if softcap else None
            s = softcap * t if softcap else raw
            s = s.masked_fill(~seen, float("-inf"))
            lse[n, h] = torch.logsumexp(s, dim=1)
            p = torch.exp(s - lse[n, h].view(-1, 1))
            oh = p @ vh
            out[n, :, h] = oh
            ds = p * (doh @ vh.T - (doh * oh).sum(dim=1, keepdim=True))
            if softcap:
                ds = ds * (1 - t * t)
            dq[n, :, h] = (ds @ kh) * scale
            dk[n, :, g] += (ds.T @ qh) * scale
            dv_[n, :, g] += p.T @ doh
    return out, lse, dq, dk, dv_


def _sci(x):
    return "nan" if x != x else f"{x:.6e}"


def _compare(x, ref, bound):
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


def _call(shape, layout, precision, form, seed):
    """The operands, outputs and keyword arguments of a call."""
    import torch

    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {list(LAYOUTS)}, not {layout!r}")
    b, sq, sk, hq, hk, dqk, dv = (shape[f] for f in FIELDS)
    if hq % hk:
        raise ValueError(f"hq ({hq}) is a multiple of hk ({hk})")
    dt, device, form = _dtype(precision), torch.device("cuda"), _form(form)
    g = torch.Generator(device=device)
    g.manual_seed(seed * 7919 + sq * 31 + sk)
    dims = {"q": (b, sq, hq, dqk), "k": (b, sk, hk, dqk), "v": (b, sk, hk, dv), "dout": (b, sq, hq, dv)}
    t = {name: _stored(torch.randn(d, generator=g, device=device).to(dt), layout) for name, d in dims.items()}
    spec = _mask_spec(form["mask"], shape, device)
    softcap = SOFTCAP if form["score_mod"] == "softcap" else 0.0
    return t, spec, softcap, 0.9 * dqk**-0.5, dims, dt, device


def check(fns, shape, layout, precision, form=None, seed=0):
    """Check a Cell, ``{"prepare": fn, "forward": fn, "backward": fn}``, on one shape, layout, precision and form."""
    import torch

    t, spec, softcap, scale, dims, dt, device = _call(shape, layout, precision, form, seed)
    b, sq, hq = shape["b"], shape["sq"], shape["hq"]
    before = {name: x.clone() for name, x in t.items()}
    ref = reference(*(t[n].float() for n in ("q", "k", "v", "dout")), spec, softcap, scale)
    score_mod = ("softcap", softcap) if softcap else None
    runs = []
    for _ in range(2):
        ctx = (
            None
            if spec is None
            else fns["prepare"](spec, batch=b, heads=hq, seqlen_q=sq, seqlen_k=shape["sk"], device=device)
        )
        out = _empty(dims["dout"], dt, layout, device).fill_(float("nan"))
        lse = torch.full((b, hq, sq), float("nan"), dtype=torch.float32, device=device)
        grads = [_empty(dims[n], dt, layout, device).fill_(float("nan")) for n in ("q", "k", "v")]
        fns["forward"](
            t["q"], t["k"], t["v"], out, lse, scale=scale, mask=ctx, score_mod=score_mod, num_splits=1
        )
        fns["backward"](
            t["dout"], t["q"], t["k"], t["v"], out, lse, *grads, scale=scale, mask=ctx, score_mod=score_mod
        )
        torch.cuda.synchronize(device)
        runs.append((out, lse, *grads))
    bound = TOLERANCE[precision]["rel"]
    checks = {"operands_intact": all(torch.equal(t[n], before[n]) for n in t)}
    metrics = {}
    for name, x, r in zip(("out", "lse", "dq", "dk", "dv"), runs[0], ref):
        got, measured = _compare(x, r, bound)
        checks.update({f"{name}_{c}": ok for c, ok in got.items()})
        metrics[name] = measured
    metrics["snr_db"] = _sci(min(float(m["snr_db"]) for m in metrics.values()))
    same = all(torch.equal(x, y) for x, y in zip(runs[0], runs[1]))
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "metrics": metrics,
        "observations": {"bitwise_repeatable": bool(same)},
    }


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


def bench(fns, shape, layout, precision, form=None, seed=0):
    """Time the kernels ``{name: {"prepare", "forward", "backward"}}``, the forward and the backward apart, in one
    interleaved run; ``prepare`` is called once per kernel, outside the timing."""
    import torch

    p = PROTOCOL
    t, spec, softcap, scale, dims, dt, device = _call(shape, layout, precision, form, seed)
    b, sq, hq = shape["b"], shape["sq"], shape["hq"]
    score_mod = ("softcap", softcap) if softcap else None
    calls = {}
    for name, entries in fns.items():
        ctx = (
            None
            if spec is None
            else entries["prepare"](spec, batch=b, heads=hq, seqlen_q=sq, seqlen_k=shape["sk"], device=device)
        )
        out = _empty(dims["dout"], dt, layout, device)
        lse = torch.empty((b, hq, sq), dtype=torch.float32, device=device)
        grads = [_empty(dims[n], dt, layout, device) for n in ("q", "k", "v")]
        kw = {"scale": scale, "mask": ctx, "score_mod": score_mod}
        entries["forward"](t["q"], t["k"], t["v"], out, lse, num_splits=1, **kw)
        calls[(name, "fwd")] = lambda f=entries["forward"], o=out, s=lse, k=kw: f(
            t["q"], t["k"], t["v"], o, s, num_splits=1, **k
        )
        calls[(name, "bwd")] = lambda f=entries["backward"], o=out, s=lse, gr=grads, k=kw: f(
            t["dout"], t["q"], t["k"], t["v"], o, s, *gr, **k
        )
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
    """The nominal floating-point operations of a forward and its backward, without the mask (7 products)."""
    b, sq, sk, hq = shape["b"], shape["sq"], shape["sk"], shape["hq"]
    return 2 * b * hq * sq * sk * (shape["dqk"] + shape["dv"]) * 7 // 2
