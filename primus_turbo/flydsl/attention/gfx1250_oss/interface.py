###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GPT-OSS attention on gfx1250 with the generated-schedule FlyDSL kernels: head dim 64, GQA, learned per-head sink,
full causal (sliding-window layers stay on the Triton kernels of primus_turbo.triton.attention.gptoss_sink_attn).

q [B, S, H, 64], k / v [B, S, Hk, 64]: bshd storage, or sbhd storage seen as [B, S, ...] (the permuted view of a
contiguous [S, B, H, 64]), which the kernels take as one batch of B H heads (fwd.fold). Outputs and gradients keep the
input's layout."""

from typing import Optional

import torch

from .bwd import flash_attn_oss_bwd
from .fwd import flash_attn_oss_fwd


def _fold(t):
    """(the kernels' contiguous [B', S, H', 64] tensor, sbhd?)."""
    if t.is_contiguous():
        return t, False
    b, s, h, d = t.shape
    if t.permute(1, 0, 2, 3).is_contiguous():
        return t.permute(1, 0, 2, 3).reshape(1, s, b * h, d), True
    return t.contiguous(), False


def _fold_like(t, sbhd):
    """t ([B, S, H, 64], any layout) in the layout _fold gave its forward counterpart."""
    b, s, h, d = t.shape
    if sbhd:
        return t.permute(1, 0, 2, 3).contiguous().view(1, s, b * h, d)
    return t.contiguous()


def _unfold(t, sbhd, b):
    """[B', S, H', 64] back to the caller's [B, S, H, 64] view."""
    if not sbhd:
        return t
    _, s, bh, d = t.shape
    return t.view(s, b, bh // b, d).permute(1, 0, 2, 3)


def supported(q, k, v, causal, window_size, sink=None) -> Optional[str]:
    """None if these kernels take the call, else the reason."""
    if not causal:
        return "not causal"
    if int(window_size[0]) >= 0 or int(window_size[1]) not in (0, -1):
        return f"window {tuple(window_size)} (sliding-window layers: Triton)"
    if q.dim() != 4 or q.shape[-1] != 64 or k.shape[-1] != 64 or v.shape[-1] != 64:
        return "head dim != 64"
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        return "dtype"
    b, s, h, _ = q.shape
    if k.shape[:2] != (b, s) or v.shape[:3] != k.shape[:3] or h % k.shape[2] or h % 8:
        return "shape (needs sq == skv, Hk | H, H % 8 == 0)"
    if s % 384 and s % 256:
        return "seqlen"
    if s % 128:
        return "seqlen % 128"
    if q.device.type != "cuda":
        return "device"
    return None


class GptOssFlyAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sink, sm_scale, out_sbhd):
        b, _, h, _ = q.shape
        q4, sb = _fold(q)
        k4, _ = _fold(k) if not sb else (_fold_like(k, True), True)
        v4, _ = _fold(v) if not sb else (_fold_like(v, True), True)
        if not sb:
            k4, v4 = k4.contiguous(), v4.contiguous()
        # bshd q / k / v with an sbhd caller: o straight into sbhd storage (no transposing copy after the kernel)
        o4, lse = flash_attn_oss_fwd(q4, k4, v4, sink, sm_scale, h, out_sbhd=out_sbhd and not sb and b > 1)
        ctx.save_for_backward(q4, k4, v4, o4, lse, sink)
        ctx.sm_scale, ctx.sbhd, ctx.b, ctx.h = sm_scale, sb, b, h
        return _unfold(o4, sb, b)

    @staticmethod
    def backward(ctx, do):
        q4, k4, v4, o4, lse, sink = ctx.saved_tensors
        # bshd kernels: dO as given (the delta kernel reads it strided and writes the contiguous copy the kernels
        # read when it is not contiguous); the sbhd fold: dO as [1, S, B H, 64] (sbhd storage: no copy)
        do4 = _fold_like(do, True) if ctx.sbhd else do
        dq, dk, dv, dsink = flash_attn_oss_bwd(do4, q4, k4, v4, o4, lse, sink, ctx.sm_scale, ctx.h)
        b = ctx.b
        if dsink is not None and sink is not None:
            dsink = dsink.to(sink.dtype)
        return _unfold(dq, ctx.sbhd, b), _unfold(dk, ctx.sbhd, b), _unfold(dv, ctx.sbhd, b), dsink, None, None


def gptoss_fly_attn(q, k, v, sink=None, softmax_scale=None, out_sbhd=False):
    """out_sbhd: o in sbhd storage (returned as its [B, S, H, 64] view) for a caller that reshapes it to
    [S, B, H 64]."""
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** -0.5
    return GptOssFlyAttnFunc.apply(q, k, v, sink, float(softmax_scale), bool(out_sbhd))
