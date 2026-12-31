###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Attention contract for Kernel Cells: dense softmax attention, forward and backward, bf16 / fp16 operands.

A Cell has two entries used together (``frameworks: [pytorch]``)::

    fwd(q, k, v, *, causal, softmax_scale, window, sink) -> (out, lse)
    bwd(dout, q, k, v, out, lse, *, causal, softmax_scale, window, sink) -> (dq, dk, dv[, dsink])

q ``[b, sq, hq, dqk]``, k ``[b, sk, hk, dqk]``, v ``[b, sk, hk, dv]`` and dout ``[b, sq, hq, dv]`` are torch tensors on
one GPU, all of the dtype of the precision, of these logical shapes and stored in the order of the layout (``LAYOUTS``:
``bshd`` is contiguous [b, s, h, d], ``sbhd`` and ``bhsd`` are views of contiguous [s, b, h, d] and [b, h, s, d]); hq is a
multiple of hk, query head ``h`` reading key head ``h // (hq / hk)``. ``out`` is a new [b, sq, hq, dv] tensor of that
dtype; ``lse`` is the Cell's own saved state, whatever it holds, which ``bwd`` takes back with the ``out`` of the same
``fwd`` call and the same keywords. ``bwd`` returns new dq, dk and dv of the logical shapes of q, k and v, of that dtype
or float32, and with a sink a fourth result, dsink, of the sink's shape. Both enqueue on torch's current stream.

The keywords: ``softmax_scale`` multiplies the scores; ``causal`` and ``window = (left, right)`` (-1: no bound) mask
them, aligned to the bottom right (``_attention.py``); ``sink`` is None or a float32 tensor [hq], one more logit per query
head in the softmax denominator. Which of them a Cell runs other than in the default way is a form (``TAKES``):
``causal`` True, a ``window`` other than (-1, -1), a ``sink``. A Cell lists in ``takes`` of its manifest what it runs,
refuses the rest with ``ValueError`` and is checked and recorded form by form; it may have more keywords of its own,
with defaults. The harness uses the window ``(sk // 4, 0)`` with causal and ``(sk // 4, -1)`` without.

The reference is the same attention in fp32 (``_attention.py``), and the bounds are those of the precision there. The
evidence of every Cell includes the shapes of ``REQUIRED`` in the first form it takes, and those of ``REQUIRED_FORMS`` in
the others, as far as the Cell takes them.

Its words, ``FIELDS``, ``ENTRIES``, ``OPERANDS``, ``KEYWORDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``, are the
literals below, as are the shapes the evidence requires: ``python -m primus_turbo.kernels check`` reads them without
importing this module and holds the manifests and the entries of the Cells to them.
"""

from primus_turbo.pytorch.ops.attention.contracts import _attention

FIELDS = ("b", "sq", "sk", "hq", "hk", "dqk", "dv")
ENTRIES = ("fwd", "bwd")
OPERANDS = {"fwd": ("q", "k", "v"), "bwd": ("dout", "q", "k", "v", "out", "lse")}
KEYWORDS = {
    "fwd": ("causal", "softmax_scale", "window", "sink"),
    "bwd": ("causal", "softmax_scale", "window", "sink"),
}
LAYOUTS = ("bshd", "sbhd", "bhsd")
PRECISIONS = ("bf16", "fp16")
TAKES = {
    "causal": (False, True),
    "window": (False, True),
    "sink": (False, True),
}

# GQA 4:1 at head dim 128; MHA with sq < sk at head dim 64 and a length that is no tile's multiple; many heads, short;
# MLA-shaped heads (dqk 192, dv 128).
REQUIRED = (
    (2, 1024, 1024, 16, 4, 128, 128),
    (1, 777, 1024, 8, 8, 64, 64),
    (4, 256, 256, 32, 32, 128, 128),
    (1, 512, 512, 16, 16, 192, 128),
)
REQUIRED_FORMS = ((2, 1024, 1024, 16, 4, 128, 128), (1, 777, 1024, 8, 8, 64, 64))
TOLERANCE = _attention.TOLERANCE
PROTOCOL = _attention.PROTOCOL


def _make(shape, layout, precision):
    """The operands of a call in the storage order of ``layout``, for ``_attention.check`` and ``_attention.bench``."""
    import torch

    q_dims, k_dims, v_dims, o_dims = _attention.shapes_of(shape)
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {list(LAYOUTS)}, not {layout!r}")
    dt = _attention.dtype(precision)

    def make(seed):
        g = torch.Generator(device="cuda")
        g.manual_seed(seed * 7919 + shape["sq"] * 31 + shape["sk"])
        q, k, v, do = (
            torch.randn(d, generator=g, device="cuda").to(dt) for d in (q_dims, k_dims, v_dims, o_dims)
        )
        q, k, v, do = (_attention.stored(t, layout) for t in (q, k, v, do))
        return (q, k, v), (q, k, v), do, tuple(t.float() for t in (q, k, v, do))

    return make


def check(fns, shape, layout, precision, form=None, seed=0):
    """Check a Cell, ``{"fwd": fn, "bwd": fn}``, on one shape, layout, precision and form."""
    make = _make(shape, layout, precision)
    return _attention.check(fns, make, shape, TAKES, TOLERANCE[precision], form, seed)


def bench(fns, shape, layout, precision, form=None, seed=0):
    """Time the kernels ``{name: {"fwd": fn, "bwd": fn}}`` on one shape, in one interleaved run."""
    return _attention.bench(fns, _make(shape, layout, precision), shape, TAKES, PROTOCOL, form, seed)


def flops(shape):
    return _attention.flops(shape)
