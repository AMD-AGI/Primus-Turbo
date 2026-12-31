###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Grouped-M FP8 GEMM contract with one scale per output row and per output column of each group, for ``g``
groups: ``out[r, j] = a_scale_inv[r] * b_scale_inv[i, j] * (a[rows of i] @ op(b[i]))[r, j]``.

The forward and the dgrad of an FP8 mixture of experts. A Cell has one entry (``frameworks: [pytorch]``,
``abi: python``)::

    run(a, a_scale_inv, b, b_scale_inv, group_offs, out, *, cap_cu=0) -> None

``a`` ``[m, k]`` and ``b``, one weight per group, ``[g, n, k]`` for NT and ``[g, k, n]`` for NN, are FP8 tensors in
the formats that the precision names (``_quantized.py``); ``a_scale_inv`` is float32 ``(m,)``, one factor for each row of
``a``, and ``b_scale_inv`` float32 ``(g, n)``, one for each vector of ``b[i]`` along ``k``. ``out`` ``[m, n]`` is
preallocated. ``group_offs`` is int64 ``[g + 1]``, starts at 0 and does not decrease: group ``i`` is the rows
``group_offs[i]`` to ``group_offs[i + 1]`` of ``a`` and of ``out``, without gaps. A group may be empty.
``group_offs[g]`` may be less than ``m``: what a kernel leaves in the rows of ``out`` past it is unspecified, and
the public operator clears them. All tensors are on one GPU. The lengths are known on the GPU only; a kernel does
not synchronize to read them, except a library's that says so in its contract (it waits for the stream and reads
them on the host, and cannot be captured in a graph). It is enqueued on torch's current stream. Quantizing is not
part of the operator.

The forms of a call are ``TAKES``, the default of each field first; how a Cell declares and is held to them is said
in ``grouped_gemm.py``:

``out``      its dtype. Not an argument: the entry sees the tensor
``cap_cu``   the entry honours ``cap_cu`` > 0: it occupies at most that many CUs (0: no limit)

``check`` runs every split of ``_groups.py``, and ``ragged`` once more with rows past the last group, which hold NaN;
the reference and its bounds are said in ``_quantized.py``. The evidence of every Cell includes the shapes of
``REQUIRED`` in the first form it takes, and those of ``REQUIRED_FORMS`` in the others, as far as the Cell takes them.
Its words, ``FIELDS``, ``OPERANDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``, are the literals below, as are the
shapes the evidence requires: ``python -m primus_turbo.kernels check`` reads them without importing this module and
holds the manifests and the entries of the Cells to them, and the dispatch words a call in them.
"""

import functools

from primus_turbo.pytorch.ops.grouped_gemm.contracts import _groups, _quantized

FIELDS = ("g", "m", "n", "k")  # groups, rows of all groups together, columns of out, contraction
OPERANDS = ("a", "a_scale_inv", "b", "b_scale_inv", "group_offs", "out")
LAYOUTS = {
    "NT": {"a": ("m", "k"), "b": ("g", "n", "k")},  # the forward
    "NN": {"a": ("m", "k"), "b": ("g", "k", "n")},  # the gradient of a
}
PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
TAKES = {
    "out": ("bf16", "fp16"),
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
_ROWWISE = True


def _check(shape, layout, precision):
    _groups.check_shape(shape, FIELDS, layout, LAYOUTS, precision, PRECISIONS)


def flops(shape):
    return 2 * shape["m"] * shape["n"] * shape["k"]


def inputs(shape, layout="NT", precision="fp8_e4m3", split="ragged", unfilled=0, seed=0, device=None):
    """``(a, a_scale_inv, b, b_scale_inv, group_offs)`` (``_quantized.grouped_m_inputs``)."""
    _check(shape, layout, precision)
    return _quantized.grouped_m_inputs(shape, layout, precision, _ROWWISE, split, unfilled, seed, device)


def reference(a, a_scale_inv, b, b_scale_inv, group_offs, layout="NT"):
    """The product of each group in fp64, a list."""
    return _quantized.grouped_m_reference(a, a_scale_inv, b, b_scale_inv, group_offs, layout)


def form_of(form=None):
    """``form`` with the default of every field it leaves out."""
    return _quantized.form_of(form, TAKES)


def arguments(form=None):
    """The keyword arguments of the entry for a form, the dtype of ``out`` being the tensor's to say. None for the
    default one, which a baseline takes too."""
    return {"cap_cu": CAP_CU} if form_of(form)["cap_cu"] else {}


def check(fn, shape, layout="NT", precision="fp8_e4m3", form=None, seed=20261228, device=None):
    """Run ``fn`` in one form on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    _check(shape, layout, precision)
    call = functools.partial(fn, **arguments(form))
    return _quantized.grouped_m_check(
        call, shape, layout, precision, _ROWWISE, form_of(form)["out"], seed, device
    )


def bench(fns, shape, layout="NT", precision="fp8_e4m3", split="ragged", form=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands, in one form, in one interleaved run."""
    operands = inputs(shape, layout, precision, split, 0, seed, device)
    calls = {name: functools.partial(fn, **arguments(form)) for name, fn in fns.items()}
    return _groups.bench(calls, operands, (shape["m"], shape["n"]), form_of(form)["out"], PROTOCOL)
