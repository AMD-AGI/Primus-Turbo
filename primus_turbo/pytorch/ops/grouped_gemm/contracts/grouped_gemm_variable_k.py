###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Variable-K GEMM contract, bf16 / fp16: ``out[i] = a[rows of i].T @ b[rows of i]`` for ``g`` groups.

The gradient of the weights of a mixture of experts. A Cell has one entry (``frameworks: [pytorch]``,
``abi: python``)::

    run(a, b, group_offs, group_lens, out, *, write="overwrite", trans_c=False, cap_cu=0) -> None

``a`` ``[k, m]`` and ``b`` ``[k, n]`` have the dtype of the precision. ``group_offs`` int64 ``[g + 1]``
and ``group_lens`` int64 ``[g]`` are on the same GPU: group ``i`` is the ``group_lens[i]`` rows from
``group_offs[i]``. ``group_offs`` starts at 0 and leaves at least the length of each group, but may
leave more: such padding rows must not change the result. The contraction length therefore differs per
group and is known on the GPU only. ``out`` is preallocated, contiguous and starts at a multiple of 16
bytes. Enqueued on torch's current stream, not synchronized, except by a library's Cell that says so in its contract
(it waits for the stream and reads the lengths on the host, and cannot be captured in a graph).

The forms of a call are ``TAKES``, the default of each field first. A Cell lists in ``takes`` of its manifest
what it runs, refuses the rest with ``ValueError``, has the arguments for what it lists and no others, and is
checked and recorded form by form:

``write``    ``overwrite``: every element of ``out`` is replaced, a group without rows gives zeros;
             ``add``: ``out = round(out + fp32 product)``, rounded once, a group without rows adds nothing
``out``      its dtype: ``same`` as the operands, or ``fp32``. Not an argument: the entry sees the tensor
``trans_c``  ``out`` is ``[g, n, m]``, each product transposed, instead of ``[g, m, n]``. A Cell without it is
             called with ``a`` and ``b`` exchanged, which is the same product
``cap_cu``   the entry honours ``cap_cu`` > 0: it occupies at most that many CUs (0: no limit)

What a form allows for some shapes only is the Cell's ``supports``, whose request names the form.

Every check runs all splits of ``_groups.py``, and ``ragged`` once more with padding rows that hold NaN. The evidence of
every Cell includes the shapes of ``REQUIRED`` in the first form it takes, and those of ``REQUIRED_FORMS`` in the
others, as far as the Cell takes them. Its words, ``FIELDS``, ``OPERANDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``,
are the literals below, as are the shapes the evidence requires: ``python -m primus_turbo.kernels check`` reads them
without importing this module and holds the manifests and the entries of the Cells to them, and the dispatch words a
call in them.
"""

import functools

from primus_turbo.pytorch.ops.grouped_gemm.contracts import _groups

FIELDS = ("g", "m", "n", "k")  # groups, rows and columns of one group's out, rows of a and b
OPERANDS = ("a", "b", "group_offs", "group_lens", "out")
LAYOUTS = {
    "TN": {"a": ("k", "m"), "b": ("k", "n")},
}
PRECISIONS = ("bf16", "fp16")
TAKES = {
    "write": ("overwrite", "add"),
    "out": ("same", "fp32"),
    "trans_c": (False, True),
    "cap_cu": (False, True),
}

CAP_CU = 32  # the limit a check gives a kernel that honours one
# (g, m, n, k): whole tiles; m and n inside a tile; a long contraction into a small out; many short groups
REQUIRED = ((8, 2048, 1024, 4096), (5, 1000, 776, 3000), (4, 256, 256, 65536), (32, 4096, 2048, 512))
REQUIRED_FORMS = ((8, 2048, 1024, 4096), (5, 1000, 776, 3000))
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


def form_of(form=None):
    """``form`` with the default of every field it leaves out."""
    form = dict(form or {})
    for field, value in form.items():
        if field not in TAKES or value not in TAKES[field]:
            raise ValueError(f"no form {field}={value!r}; the forms are {TAKES}")
    return {**{field: values[0] for field, values in TAKES.items()}, **form}


def arguments(form=None):
    """The keyword arguments of the entry for a form. None for the default one, which a baseline takes too."""
    form, more = form_of(form), {}
    if form["write"] != "overwrite":
        more["write"] = form["write"]
    if form["trans_c"]:
        more["trans_c"] = True
    if form["cap_cu"]:
        more["cap_cu"] = CAP_CU
    return more


def _out(shape, precision, form):
    """``(dims, precision)`` of the output of a form."""
    rows, cols = ("n", "m") if form["trans_c"] else ("m", "n")
    return (shape["g"], shape[rows], shape[cols]), "fp32" if form["out"] == "fp32" else precision


def check(fn, shape, layout="TN", precision="bf16", form=None, seed=20261224, device=None):
    """Run ``fn`` in one form on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    import torch

    form, cases = form_of(form), {}
    dims, out_precision = _out(shape, precision, form)
    call = functools.partial(fn, **arguments(form))
    runs = [(name, name, False) for name in _groups.SPLITS]
    if shape["k"] >= 10:
        runs.append(("padded", "ragged", True))
    for name, split, padded in runs:
        operands = inputs(shape, layout, precision, split, padded, seed, device)
        refs, old = reference(*operands), None
        if form["trans_c"]:
            refs = [r.T for r in refs]
        if form["write"] == "add":
            rng, dev = _groups.generator(shape, seed + 1, device)
            scale = (shape["k"] / shape["g"]) ** 0.5
            old = (torch.randn(dims, generator=rng, device=dev) * scale).to(_groups.dtype(out_precision))
            refs = [r + o.double() for r, o in zip(refs, old)]
        cases[name] = _groups.run(
            call, operands, refs, dims, out_precision, _groups.TOLERANCE[out_precision], fill=old
        )
    return _groups.verdict(cases)


def bench(fns, shape, layout="TN", precision="bf16", split="ragged", form=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands, in one form, in one interleaved run."""
    operands = inputs(shape, layout, precision, split, False, seed, device)
    form = form_of(form)
    calls = {name: functools.partial(fn, **arguments(form)) for name, fn in fns.items()}
    return _groups.bench(calls, operands, *_out(shape, precision, form), PROTOCOL)
