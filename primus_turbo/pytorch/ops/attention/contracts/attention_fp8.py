###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Attention contract for Kernel Cells: dense softmax attention, forward and backward, of FP8 operands with one scale
per block of 64 rows.

A Cell has two entries used together (``frameworks: [pytorch]``)::

    fwd(q, q_descale, k, k_descale, v, v_descale, *, causal, softmax_scale, window, sink) -> (out, lse)
    bwd(dout, q, q_descale, k, k_descale, v, v_descale, out, lse, *, causal, softmax_scale, window, sink)
        -> (dq, dk, dv[, dsink])

q ``[b, sq, hq, dqk]``, k ``[b, sk, hk, dqk]`` and v ``[b, sk, hk, dv]`` are contiguous (bshd) torch tensors on one GPU in
the FP8 E4M3 format of the GPU (``float8_e4m3fnuz`` on gfx942, ``float8_e4m3fn`` elsewhere), each with a contiguous
float32 descale ``[b, h, s / 64]``: the value of row ``r`` of head ``h`` is ``t[:, r, h] * descale[:, h, r // 64]``,
with the scale of each block of 64 rows (all of a head's columns) chosen so that its largest magnitude is the largest
finite value of the format, as main's ``flash_attn_fp8_func`` quantizes (``quantize`` below). sq and sk are multiples of
64. ``out`` is a new bfloat16 [b, sq, hq, dv]; ``lse`` is the Cell's own saved state. dout is bfloat16 [b, sq, hq, dv],
contiguous; ``bwd`` returns new dq, dk and dv of the logical shapes of q, k and v, bfloat16 or float32: the gradients
with respect to the dequantized operands. The keywords, the forms (``TAKES``) and the mask are those of the
``attention`` contract.

The reference is the attention of the dequantized operands in fp32 (``_attention.py``). The bound of every output is a
relative Frobenius error of 0.1, the one main's FP8 attention tests use: the kernels round the probabilities and the
backward's operands to FP8 on top of the quantized inputs.

Its words, ``FIELDS``, ``ENTRIES``, ``OPERANDS``, ``KEYWORDS``, ``LAYOUTS``, ``PRECISIONS`` and ``TAKES``, are the
literals below, as are the shapes the evidence requires: ``python -m primus_turbo.kernels check`` reads them without
importing this module and holds the manifests and the entries of the Cells to them.
"""

from primus_turbo.pytorch.ops.attention.contracts import _attention

FIELDS = ("b", "sq", "sk", "hq", "hk", "dqk", "dv")
ENTRIES = ("fwd", "bwd")
OPERANDS = {
    "fwd": ("q", "q_descale", "k", "k_descale", "v", "v_descale"),
    "bwd": ("dout", "q", "q_descale", "k", "k_descale", "v", "v_descale", "out", "lse"),
}
KEYWORDS = {
    "fwd": ("causal", "softmax_scale", "window", "sink"),
    "bwd": ("causal", "softmax_scale", "window", "sink"),
}
LAYOUTS = ("bshd",)
PRECISIONS = ("fp8_e4m3",)
TAKES = {
    "causal": (False, True),
    "window": (False, True),
    "sink": (False, True),
}

BLOCK = 64  # rows per scale
REQUIRED = (
    (2, 1024, 1024, 16, 4, 128, 128),
    (1, 512, 1024, 8, 8, 64, 64),
    (4, 256, 256, 32, 32, 128, 128),
)
REQUIRED_FORMS = ((2, 1024, 1024, 16, 4, 128, 128), (1, 512, 1024, 8, 8, 64, 64))
TOLERANCE = {"fp8_e4m3": {"rel": 0.1}}
PROTOCOL = _attention.PROTOCOL


def fp8_dtype(device):
    """The FP8 E4M3 dtype of the GPU of ``device``."""
    import torch

    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    return torch.float8_e4m3fnuz if arch == "gfx942" else torch.float8_e4m3fn


def quantize(x, dtype):
    """``(t, descale)`` of a [b, s, h, d] tensor, s a multiple of 64: t contiguous [b, s, h, d] in ``dtype``, descale a
    contiguous float32 [b, h, s / 64]; a block of zeros gets the descale 1 / max."""
    import torch

    b, s, h, d = x.shape
    if s % BLOCK:
        raise ValueError(f"the rows ({s}) are a multiple of {BLOCK}")
    blocks = x.float().permute(0, 2, 1, 3).reshape(b, h, s // BLOCK, BLOCK * d)
    top = torch.finfo(dtype).max
    amax = blocks.abs().amax(dim=-1)
    scale = top / torch.where(amax == 0, torch.full_like(amax, top), amax)
    t = (blocks * scale.unsqueeze(-1)).clamp(-top, top).to(dtype)
    t = t.reshape(b, h, s, d).permute(0, 2, 1, 3).contiguous()
    return t, (1.0 / scale).contiguous()


def dequantize(t, descale):
    """The float32 [b, s, h, d] values of ``(t, descale)``."""
    b, s, h, d = t.shape
    scale = descale.repeat_interleave(BLOCK, dim=2)  # [b, h, s]
    return t.float() * scale.permute(0, 2, 1).unsqueeze(-1)


def _make(shape, layout, precision):
    import torch

    q_dims, k_dims, v_dims, o_dims = _attention.shapes_of(shape)
    if layout not in LAYOUTS or precision not in PRECISIONS:
        raise ValueError(f"layout {layout!r} / precision {precision!r} not of {LAYOUTS} / {PRECISIONS}")

    def make(seed):
        g = torch.Generator(device="cuda")
        g.manual_seed(seed * 7919 + shape["sq"] * 31 + shape["sk"])
        dt = fp8_dtype(torch.device("cuda"))
        q, k, v = (quantize(torch.randn(d, generator=g, device="cuda"), dt) for d in (q_dims, k_dims, v_dims))
        do = torch.randn(o_dims, generator=g, device="cuda").to(torch.bfloat16)
        operands = (*q, *k, *v)
        ref = (dequantize(*q), dequantize(*k), dequantize(*v), do.float())
        return operands, operands, do, ref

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
