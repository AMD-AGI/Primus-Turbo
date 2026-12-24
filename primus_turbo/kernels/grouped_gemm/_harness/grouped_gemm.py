###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Grouped-M GEMM harness, bf16 / fp16: ``out[rows of i] = a[rows of i] @ op(b[i])`` for ``g`` groups.

The forward and the dgrad of a mixture of experts. Kernel signature (``frameworks: [pytorch]``,
``abi: python``)::

    fn(a, b, group_offs, out) -> None

``a`` is ``[m, k]``; ``b`` holds one weight per group, ``[g, n, k]`` for NT and ``[g, k, n]`` for NN;
``out`` ``[m, n]`` is preallocated. All three have the dtype of the precision. ``group_offs`` is
int64 ``[g + 1]`` on the same GPU, starts at 0 and does not decrease: group ``i`` is the rows
``group_offs[i]`` to ``group_offs[i + 1]`` of ``a`` and of ``out``, without gaps. A group may be empty.
``group_offs[g]`` may be less than ``m``: what a kernel leaves in the rows of ``out`` past it is
unspecified, and the public operator clears them. The lengths are known on the GPU only; a kernel
does not synchronize to read them. It is enqueued on torch's current stream.

``check`` runs every split of ``_groups.py``, and ``ragged`` once more with rows past the last group,
which hold NaN. The constants below are literals: ``python -m primus_turbo.kernels check`` reads them without
importing this module.
"""

from primus_turbo.kernels.grouped_gemm._harness import _groups

FIELDS = ("g", "m", "n", "k")  # groups, rows of all groups together, columns of out, contraction
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("g", "n", "k")},  # the forward
    "NN": {"a": ("m", "k"), "b": ("g", "k", "n")},  # the gradient of a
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


def inputs(shape, layout="NT", precision="bf16", split="ragged", unfilled=0, seed=0, device=None):
    """``(a, b, group_offs)``: normally distributed operands, the rows divided by ``split``; the last
    ``unfilled`` rows belong to no group and hold NaN."""
    import torch

    _check(shape, layout, precision)
    rng, device = _groups.generator(shape, seed, device)
    dtype = _groups.dtype(precision)
    a, b = (
        torch.randn([shape[f] for f in LAYOUTS[layout][x]], generator=rng, device=device).to(dtype)
        for x in ("a", "b")
    )
    filled = shape["m"] - unfilled
    a[filled:] = float("nan")
    return a, b, _groups.offsets(_groups.split(split, filled, shape["g"], seed), device)


def reference(a, b, group_offs, layout="NT"):
    """The product of each group in fp64, a list."""
    offs = group_offs.tolist()
    return [
        _groups.product(a[lo:hi].double(), b[i].double().T if layout == "NT" else b[i].double())
        for i, (lo, hi) in enumerate(zip(offs, offs[1:]))
    ]


def check(fn, shape, layout="NT", precision="bf16", seed=20261224, device=None):
    """Run ``fn`` on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    cases = {}
    runs = [(name, name, 0) for name in _groups.SPLITS]
    if shape["m"] > 1:
        runs.append(("unfilled", "ragged", min(37, shape["m"] // 2)))
    for name, split, unfilled in runs:
        operands = inputs(shape, layout, precision, split, unfilled, seed, device)
        refs = reference(*operands, layout)
        cases[name] = _groups.run(
            fn,
            operands,
            refs,
            (shape["m"], shape["n"]),
            precision,
            _groups.TOLERANCE[precision],
            operands[2].tolist(),
        )
    return _groups.verdict(cases)


def bench(fns, shape, layout="NT", precision="bf16", split="ragged", seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands in one interleaved run."""
    operands = inputs(shape, layout, precision, split, 0, seed, device)
    return _groups.bench(fns, operands, (shape["m"], shape["n"]), precision, PROTOCOL)


def request(shape, layout="NT", precision="bf16", contiguous=True):
    """One call without its data, as a Cell's ``supports`` function receives it."""
    _check(shape, layout, precision)
    return {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}


def supported(cell, request):
    return _groups.supported(cell, request, FIELDS)
