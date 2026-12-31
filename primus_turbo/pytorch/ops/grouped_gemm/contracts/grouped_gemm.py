###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Grouped-M GEMM contract, bf16 / fp16: ``out[rows of i] = a[rows of i] @ op(b[i])`` for ``g`` groups.

The forward and the dgrad of a mixture of experts. A Cell has one entry (``frameworks: [pytorch]``,
``abi: python``)::

    run(a, b, group_offs, out, *, cap_cu=0) -> None

``a`` is ``[m, k]``; ``b`` holds one weight per group, ``[g, n, k]`` for NT and ``[g, k, n]`` for NN;
``out`` ``[m, n]`` is preallocated. All three have the dtype of the precision. ``group_offs`` is
int64 ``[g + 1]`` on the same GPU, starts at 0 and does not decrease: group ``i`` is the rows
``group_offs[i]`` to ``group_offs[i + 1]`` of ``a`` and of ``out``, without gaps. A group may be empty.
``group_offs[g]`` may be less than ``m``: what a kernel leaves in the rows of ``out`` past it is
unspecified, and the public operator clears them. The lengths are known on the GPU only; a kernel
does not synchronize to read them, except a library's that says so in its contract (it waits for the stream and reads
them on the host, and cannot be captured in a graph). It is enqueued on torch's current stream.

The forms of a call are ``TAKES``, the default of each field first. A Cell lists in ``takes`` of its manifest
what it runs, refuses the rest with ``ValueError``, has the arguments for what it lists and no others, and is
checked and recorded form by form:

``cap_cu``   the entry honours ``cap_cu`` > 0: it occupies at most that many CUs (0: no limit)

``check`` runs every split of ``_groups.py``, and ``ragged`` once more with rows past the last group, which hold NaN.
The evidence of every Cell includes the shapes of ``REQUIRED`` in the first form it takes, and those of
``REQUIRED_FORMS`` in the others, as far as the Cell takes them. Its words, ``FIELDS``, ``OPERANDS``, ``LAYOUTS``,
``PRECISIONS`` and ``TAKES``, are the literals below, as are the shapes the evidence requires: ``python -m
primus_turbo.kernels check`` reads them without importing this module and holds the manifests and the entries of the
Cells to them, and the dispatch words a call in them.
"""

import functools

from primus_turbo.pytorch.ops.grouped_gemm.contracts import _groups

FIELDS = ("g", "m", "n", "k")  # groups, rows of all groups together, columns of out, contraction
OPERANDS = ("a", "b", "group_offs", "out")
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("g", "n", "k")},  # the forward
    "NN": {"a": ("m", "k"), "b": ("g", "k", "n")},  # the gradient of a
}
PRECISIONS = ("bf16", "fp16")
TAKES = {
    "cap_cu": (False, True),
}

CAP_CU = 32  # the limit a check gives a kernel that honours one
# (g, m, n, k): whole tiles; m and n that end inside a tile; k much longer than out is wide; many short groups
REQUIRED = ((8, 4096, 2048, 1024), (5, 3000, 1000, 512), (2, 512, 256, 8192), (64, 4096, 768, 256))
REQUIRED_FORMS = ((8, 4096, 2048, 1024), (5, 3000, 1000, 512))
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


def form_of(form=None):
    """``form`` with the default of every field it leaves out."""
    form = dict(form or {})
    for field, value in form.items():
        if field not in TAKES or value not in TAKES[field]:
            raise ValueError(f"no form {field}={value!r}; the forms are {TAKES}")
    return {**{field: values[0] for field, values in TAKES.items()}, **form}


def arguments(form=None):
    """The keyword arguments of the entry for a form. None for the default one, which a baseline takes too."""
    return {"cap_cu": CAP_CU} if form_of(form)["cap_cu"] else {}


def check(fn, shape, layout="NT", precision="bf16", form=None, seed=20261224, device=None):
    """Run ``fn`` in one form on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    fn, cases = functools.partial(fn, **arguments(form)), {}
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


def bench(fns, shape, layout="NT", precision="bf16", split="ragged", form=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands, in one form, in one interleaved run."""
    operands = inputs(shape, layout, precision, split, 0, seed, device)
    calls = {name: functools.partial(fn, **arguments(form)) for name, fn in fns.items()}
    return _groups.bench(calls, operands, (shape["m"], shape["n"]), precision, PROTOCOL)
