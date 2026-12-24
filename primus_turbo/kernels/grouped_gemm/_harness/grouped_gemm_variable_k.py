###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Variable-K GEMM harness, bf16 / fp16: ``out[i] = a[rows of i].T @ b[rows of i]`` for ``g`` groups.

The gradient of the weights of a mixture of experts. Kernel signature (``frameworks: [pytorch]``,
``abi: python``)::

    fn(a, b, group_offs, group_lens, out) -> None

``a`` ``[k, m]`` and ``b`` ``[k, n]`` have the dtype of the precision. ``group_offs`` int64 ``[g + 1]``
and ``group_lens`` int64 ``[g]`` are on the same GPU: group ``i`` is the ``group_lens[i]`` rows from
``group_offs[i]``. ``group_offs`` starts at 0 and leaves at least the length of each group, but may
leave more: such padding rows must not change the result. The contraction length therefore differs per
group and is known on the GPU only. ``out`` ``[g, m, n]`` is preallocated; a group without rows gives
zeros. Enqueued on torch's current stream, not synchronized.

Two forms, and a Cell says in its manifest which entries implement which:

- *overwrite*: ``out`` has the dtype of the operands (``check``);
- *accumulate*: the same call adds to ``out``, which is of the operands' dtype or fp32
  (``check_accumulate``): ``out = round(out + fp32 product)``, rounded once. A group without rows leaves
  its slice as it is.

Every check runs all splits of ``_groups.py``, and ``ragged`` once more with padding rows that hold NaN.
The constants below are literals: ``python -m primus_turbo.kernels check`` reads them.
"""

from primus_turbo.kernels.grouped_gemm._harness import _groups

FIELDS = ("g", "m", "n", "k")  # groups, rows and columns of one group's out, rows of a and b
LAYOUTS = {
    "TN": {"a": ("k", "m"), "b": ("k", "n")},
}
PRECISIONS = ("bf16", "fp16")
PROTOCOL = {
    "name": "grouped-gemm-latency-v1",
    "warmup_calls": 5,
    "target_batch_ns": 2000000,
    "min_batch": 3,
    "max_batch": 200,
    "rounds": 9,
    "order": "interleaved, reversed every other round",
}


def _check(shape, layout, precision):
    _groups.check_shape(shape, FIELDS, layout, LAYOUTS, precision, PRECISIONS)


def flops(shape):
    return 2 * shape["m"] * shape["n"] * shape["k"]


def inputs(shape, layout="TN", precision="bf16", split="ragged", padded=False, seed=0, device=None):
    """``(a, b, group_offs, group_lens)``. ``padded``: about a tenth of the rows are padding, spread over
    the ends of the groups, and hold NaN."""
    import torch

    _check(shape, layout, precision)
    rng, device = _groups.generator(shape, seed, device)
    dtype, g, k = _groups.dtype(precision), shape["g"], shape["k"]
    a, b = (torch.randn((k, shape[f]), generator=rng, device=device).to(dtype) for f in ("m", "n"))
    pads = _groups.split("ragged", k // 10, g, seed + 1) if padded else [0] * g
    lens = _groups.split(split, k - sum(pads), g, seed)
    offs = _groups.offsets([n + p for n, p in zip(lens, pads)], device)
    for end, pad in zip(offs[1:].tolist(), pads):
        a[end - pad : end] = float("nan")
        b[end - pad : end] = float("nan")
    return a, b, offs, torch.tensor(lens, dtype=torch.int64, device=device)


def reference(a, b, group_offs, group_lens):
    """The product of each group in fp64, a list."""
    rows = [(lo, lo + n) for lo, n in zip(group_offs.tolist(), group_lens.tolist())]
    return [_groups.product(a[lo:hi].double().T, b[lo:hi].double()) for lo, hi in rows]


def _run(fn, shape, layout, precision, out_precision, accumulate, seed, device):
    import torch

    cases = {}
    dims = (shape["g"], shape["m"], shape["n"])
    runs = [(name, name, False) for name in _groups.SPLITS]
    if shape["k"] >= 10:
        runs.append(("padded", "ragged", True))
    for name, split, padded in runs:
        operands = inputs(shape, layout, precision, split, padded, seed, device)
        refs, old = reference(*operands), None
        if accumulate:
            rng, dev = _groups.generator(shape, seed + 1, device)
            scale = (shape["k"] / shape["g"]) ** 0.5
            old = (torch.randn(dims, generator=rng, device=dev) * scale).to(_groups.dtype(out_precision))
            refs = [r + o.double() for r, o in zip(refs, old)]
        cases[name] = _groups.run(
            fn, operands, refs, dims, out_precision, _groups.TOLERANCE[out_precision], fill=old
        )
    return _groups.verdict(cases)


def check(fn, shape, layout="TN", precision="bf16", seed=20261224, device=None):
    """Run ``fn``, a kernel that overwrites ``out``, on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    return _run(fn, shape, layout, precision, precision, False, seed, device)


def check_accumulate(
    fn, shape, layout="TN", precision="bf16", out_precision=None, seed=20261224, device=None
):
    """``check`` of a kernel that adds to ``out``, whose dtype is ``out_precision`` (that of the operands, or fp32)."""
    out_precision = out_precision or precision
    if out_precision not in (precision, "fp32"):
        raise ValueError(f"out is {precision} or fp32, not {out_precision!r}")
    return _run(fn, shape, layout, precision, out_precision, True, seed, device)


def bench(fns, shape, layout="TN", precision="bf16", split="ragged", out_precision=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands in one interleaved run."""
    operands = inputs(shape, layout, precision, split, False, seed, device)
    dims = (shape["g"], shape["m"], shape["n"])
    return _groups.bench(fns, operands, dims, out_precision or precision, PROTOCOL)


def request(shape, layout="TN", precision="bf16", contiguous=True):
    """One call without its data, as a Cell's ``supports`` function receives it."""
    _check(shape, layout, precision)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}


def supported(cell, request):
    return _groups.supported(cell, request, FIELDS)
