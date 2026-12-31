###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The gfx950 FlyDSL attention at a softmax scale other than 1/sqrt(D), as Muse Spark trains with: 128 query and
16 key/value heads of dim 64, causal, RMS-normalised q and k, scale 5.4730064863875 / sqrt(64), and a 2048-key
window (2047 keys back) on three of its four layers."""

import pytest
import torch

from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.attention.attention_impl import (
    resolve_flash_attn_backend,
)
from primus_turbo.pytorch.ops.attention.flash_attn_interface import flash_attn_func

pytest.importorskip("flydsl", reason="the FlyDSL attention lives behind flydsl")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="needs a gfx950 (MI355X) GPU"
)

MUSE_SCALE = 5.4730064863875 / 8
HQ, HKV, D = 128, 16, 64


def _inputs(seqlen, batch, alignment):
    """sbhd q, k, v, dO. q and k rows have norm sqrt(D); ``alignment`` pulls them towards one direction per
    head, so the logits spread over most of +-scale * D."""
    g = torch.Generator(device="cuda").manual_seed(seqlen + batch)

    def rnd(*shape):
        return torch.randn(*shape, device="cuda", generator=g)

    axis = rnd(1, batch, HKV, D)
    sign = rnd(seqlen, batch, HKV, 1).sign()
    k = rnd(seqlen, batch, HKV, D) + alignment * axis * sign
    q = rnd(seqlen, batch, HQ, D) + alignment * axis.repeat_interleave(HQ // HKV, 2)
    q, k = (t / t.pow(2).mean(-1, keepdim=True).sqrt() for t in (q, k))
    v, do = rnd(seqlen, batch, HKV, D), rnd(seqlen, batch, HQ, D)
    return [t.bfloat16() for t in (q, k, v, do)]


def _reference(q, k, v, do, scale, window_left):
    """fp32 output and gradients, one kv head at a time."""
    seqlen, group = q.shape[0], HQ // HKV
    i = torch.arange(seqlen, device="cuda")
    dist = i[:, None] - i[None, :]
    dead = (dist < 0) | ((dist > window_left) if window_left >= 0 else False)
    res = [torch.empty_like(t, dtype=torch.float32) for t in (q, q, k, v)]
    for h in range(HKV):
        hq = slice(h * group, (h + 1) * group)
        qh = q[:, :, hq].float().permute(1, 2, 0, 3).requires_grad_()
        kh, vh = (t[:, :, h : h + 1].float().permute(1, 2, 0, 3).requires_grad_() for t in (k, v))
        o = (qh @ kh.transpose(-1, -2) * scale).masked_fill(dead, float("-inf")).softmax(-1) @ vh
        grads = torch.autograd.grad(o, (qh, kh, vh), do[:, :, hq].float().permute(1, 2, 0, 3))
        for r, t, head in zip(res, (o.detach(), *grads), (hq, hq, slice(h, h + 1), slice(h, h + 1))):
            r[:, :, head] = t.permute(2, 0, 1, 3)
    return res


def _snr(ref, got):
    return (10 * torch.log10(ref.pow(2).sum() / (ref - got.float()).pow(2).sum())).item()


def _run(backend, q, k, v, do, scale, window_left):
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    GlobalBackendManager.set_attn_backend(backend, PrecisionType.BF16_FP16_FP32)
    try:
        o = flash_attn_func(
            *(t.permute(1, 0, 2, 3) for t in (q, k, v)),
            softmax_scale=scale,
            causal=True,
            window_size=(window_left, 0 if window_left >= 0 else -1),
        ).permute(1, 0, 2, 3)
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
    return [o.detach(), *torch.autograd.grad(o, (q, k, v), do)]


@pytest.mark.parametrize("alignment", [0.0, 2.0])
@pytest.mark.parametrize("scale", [None, MUSE_SCALE])
@pytest.mark.parametrize(
    "seqlen, batch, window_left", [(2048, 1, -1), (2048, 1, 2047), (1024, 2, 2047), (4096, 1, 2047)]
)
def test_against_fp32(seqlen, batch, window_left, scale, alignment):
    """At least as close to an fp32 attention as aiter's kernels, give or take 3 dB, and finite."""
    case = _inputs(seqlen, batch, alignment)
    ref = _reference(*case, D**-0.5 if scale is None else scale, window_left)
    got = _run(BackendType.FLYDSL, *case, scale, window_left)
    base = _run(BackendType.AITER, *case, scale, window_left)
    snr, snr_base = ([_snr(r, t) for r, t in zip(ref, x)] for x in (got, base))
    print("o dq dk dv: flydsl", [f"{s:.1f}" for s in snr], "aiter", [f"{s:.1f}" for s in snr_base])
    for name, r, t, s, b in zip(("o", "dq", "dk", "dv"), ref, got, snr, snr_base):
        assert torch.isfinite(t).all(), name
        assert s > min(b - 3, 40), f"{name}: {s:.1f} dB, aiter {b:.1f} dB"


def test_covering_window_is_no_window():
    case = _inputs(2048, 1, 0.0)
    for a, b in zip(*(_run(BackendType.FLYDSL, *case, MUSE_SCALE, w)[:1] for w in (-1, 2047)), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("scale", [None, MUSE_SCALE, 1.0])
def test_flydsl_is_the_default(scale):
    q, k, v, _ = (t.permute(1, 0, 2, 3) for t in _inputs(256, 1, 0.0))

    def resolve(s):
        return resolve_flash_attn_backend(
            varlen=False,
            user_backend=None,
            q=q,
            k=k,
            v=v,
            causal=True,
            softmax_scale=s,
            window_size=(2047, 0),
        )

    assert resolve(scale) == BackendType.FLYDSL
    for bad in (float("nan"), float("inf"), 0.0, -1.0):
        assert resolve(bad) == BackendType.AITER
