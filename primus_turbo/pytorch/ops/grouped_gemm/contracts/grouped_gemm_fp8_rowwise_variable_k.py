###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Variable-K FP8 GEMM contract with one scale per output row and per output column, shared by the groups, for
``g`` groups: ``out[i][r, j] = a_scale_inv[r] * b_scale_inv[j] * (a[rows of i].T @ b[rows of i])[r, j]``.

The gradient of the weights of an FP8 mixture of experts. A Cell has one entry (``frameworks: [pytorch]``,
``abi: python``)::

    run(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, *, write="overwrite", trans_c=False, cap_cu=0)
        -> None

``a`` ``[k, m]`` and ``b`` ``[k, n]`` are FP8 tensors in the formats that the precision names (``_quantized.py``), the
rows of all groups one after the other; ``a_scale_inv`` is float32 ``(m,)``, one factor for each column of ``a``
over the rows of all groups, and ``b_scale_inv`` float32 ``(n,)``, one for each column of ``b``. ``group_offs``
int64 ``[g + 1]`` and ``group_lens`` int64 ``[g]``: group ``i`` is the ``group_lens[i]`` rows from
``group_offs[i]``. ``group_offs`` starts at 0 and leaves at least the length of each group, but may leave more: such
padding rows must not change the result. ``out`` is preallocated, contiguous and starts at a multiple of 16 bytes.
All tensors are on one GPU. Enqueued on torch's current stream, not synchronized, except by a library's Cell that
says so in its contract (it waits for the stream and reads the lengths on the host, and cannot be captured in a
graph). Quantizing is not part of the operator.

The forms of a call are ``TAKES``, the default of each field first; how a Cell declares and is held to them is said
in ``grouped_gemm_variable_k.py``:

``write``    ``overwrite``: every element of ``out`` is replaced, a group without rows gives zeros;
             ``add``: ``out = round(out + fp32 product)``, rounded once, a group without rows adds nothing
``out``      its dtype. Not an argument: the entry sees the tensor
``trans_c``  ``out`` is ``[g, n, m]``, each product transposed, instead of ``[g, m, n]``. A Cell without it is
             called with ``a`` and ``b`` exchanged, and their scales, which is the same product
``cap_cu``   the entry honours ``cap_cu`` > 0: it occupies at most that many CUs (0: no limit)

Every check runs all splits of ``_groups.py``, and ``ragged`` once more with padding rows that hold NaN; the reference
and its bounds are said in ``_quantized.py``. The evidence of every Cell includes the shapes of ``REQUIRED`` in the
first form it takes, and those of ``REQUIRED_FORMS`` in the others, as far as the Cell takes them. Its words,
``FIELDS``, ``OPERANDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``, are the literals below, as are the shapes the
evidence requires: ``python -m primus_turbo.kernels check`` reads them without importing this module and holds the
manifests and the entries of the Cells to them, and the dispatch words a call in them.
"""

import functools

from primus_turbo.pytorch.ops.grouped_gemm.contracts import _groups, _quantized

FIELDS = ("g", "m", "n", "k")  # groups, rows and columns of one group's out, rows of a and b
OPERANDS = ("a", "a_scale_inv", "b", "b_scale_inv", "group_offs", "group_lens", "out")
LAYOUTS = {
    "TN": {"a": ("k", "m"), "b": ("k", "n")},
}
PRECISIONS = ("fp8_e4m3", "fp8_e5m2", "fp8_e5m2xe4m3", "fp8_e4m3xe5m2")
TAKES = {
    "write": ("overwrite", "add"),
    "out": ("bf16", "fp16", "fp32"),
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
_ROWWISE = True


def _check(shape, layout, precision):
    _groups.check_shape(shape, FIELDS, layout, LAYOUTS, precision, PRECISIONS)


def flops(shape):
    return 2 * shape["m"] * shape["n"] * shape["k"]


def inputs(shape, layout="TN", precision="fp8_e4m3", split="ragged", padded=False, seed=0, device=None):
    """``(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens)`` (``_quantized.variable_k_inputs``)."""
    _check(shape, layout, precision)
    return _quantized.variable_k_inputs(shape, precision, _ROWWISE, split, padded, seed, device)


def reference(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens):
    """The product of each group in fp64, a list."""
    return _quantized.variable_k_reference(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens)


def form_of(form=None):
    """``form`` with the default of every field it leaves out."""
    return _quantized.form_of(form, TAKES)


def arguments(form=None):
    """The keyword arguments of the entry for a form, the dtype of ``out`` being the tensor's to say. None for the
    default one, which a baseline takes too."""
    form, more = form_of(form), {}
    if form["write"] != "overwrite":
        more["write"] = form["write"]
    if form["trans_c"]:
        more["trans_c"] = True
    if form["cap_cu"]:
        more["cap_cu"] = CAP_CU
    return more


def check(fn, shape, layout="TN", precision="fp8_e4m3", form=None, seed=20261228, device=None):
    """Run ``fn`` in one form on every split and compare it with the reference.

    Returns ``{"status": "pass" | "fail", "checks", "failed", "metrics", "observations"}``."""
    _check(shape, layout, precision)
    call = functools.partial(fn, **arguments(form))
    return _quantized.variable_k_check(call, shape, precision, _ROWWISE, form_of(form), seed, device)


def bench(fns, shape, layout="TN", precision="fp8_e4m3", split="ragged", form=None, seed=7, device=None):
    """Time the kernels ``{name: fn}`` on the same operands, in one form, in one interleaved run."""
    operands = inputs(shape, layout, precision, split, False, seed, device)
    calls = {name: functools.partial(fn, **arguments(form)) for name, fn in fns.items()}
    return _groups.bench(calls, operands, *_quantized.variable_k_dims(shape, form_of(form)), PROTOCOL)
