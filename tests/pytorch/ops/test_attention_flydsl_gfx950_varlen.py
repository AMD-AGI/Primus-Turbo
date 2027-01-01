###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Full FlyDSL attention within the segments of a packed sequence on gfx950, as Muse Spark's vision tower runs it:
16 heads of dim 96, windows of up to 1024 patches or whole frames, other lengths for every image."""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.attention import (
    attention_flydsl_gfx950_varlen_impl as varlen,
)

pytest.importorskip("flydsl", reason="the FlyDSL attention lives behind flydsl")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="needs a gfx950 (MI355X) GPU"
)

SEGMENTS = {
    "one_token": [0, 1],
    "windows": [0, 1024, 2048, 2720, 3392, 3888],
    "frame": [0, 4015],
    "ragged_with_empty": [0, 1, 32, 32, 97, 1121, 1184, 1184, 2785],
}


def _inputs(total, hq, hkv, d, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(h):
        return torch.randn(total, h, d, device="cuda", generator=g)

    # a shared direction spreads the logits, so that rows range from flat to peaked
    axis = rnd(1)[:1]
    q, k = rnd(hq) + 0.7 * axis * rnd(hq)[..., :1], rnd(hkv) + 0.7 * axis * rnd(hkv)[..., :1]
    return [t.bfloat16() for t in (q, k, rnd(hkv), rnd(hq))]


def _reference(q, k, v, dout, segments, scale):
    group = q.shape[1] // k.shape[1]
    q, k, v = (t.double().requires_grad_() for t in (q, k, v))
    outs, lses = [], []
    for a, e in zip(segments, segments[1:]):
        if e > a:
            s = torch.einsum("qhd,khd->hqk", q[a:e], k[a:e].repeat_interleave(group, 1)) * scale
            outs.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), v[a:e].repeat_interleave(group, 1)))
            lses.append(s.logsumexp(-1))
    out = torch.cat(outs)
    grads = torch.autograd.grad(out, (q, k, v), dout.double())
    return out.detach(), torch.cat(lses, 1).detach(), grads


def _error(got, want):
    return float((got.double() - want).norm() / want.norm().clamp_min(1e-30))


@pytest.mark.parametrize("name", SEGMENTS)
@pytest.mark.parametrize("hq,hkv,d", [(16, 16, 96), (16, 16, 64), (8, 8, 128), (8, 2, 96)])
def test_matches_the_reference(name, hq, hkv, d):
    segments = SEGMENTS[name]
    scale = 0.8 * d**-0.5
    q, k, v, dout = _inputs(segments[-1], hq, hkv, d)
    assert varlen.flydsl_gfx950_varlen_unsupported_reason(q, k, v, segments) is None
    out, lse = varlen.flash_attn_flydsl_gfx950_varlen_forward_impl(q, k, v, segments, scale)
    grads = varlen.flash_attn_flydsl_gfx950_varlen_backward_impl(dout, q, k, v, out, lse, segments, scale)
    want_out, want_lse, want_grads = _reference(q, k, v, dout, segments, scale)
    assert out.shape == q.shape and lse.shape == (hq, segments[-1])
    assert _error(out, want_out) < 6e-3
    assert float((lse.double() - want_lse).abs().max()) < 2e-3
    size = max(float(g.norm()) for g in want_grads)
    for what, got, want in zip(("dq", "dk", "dv"), grads, want_grads):
        assert got.dtype == torch.bfloat16 and got.shape == want.shape
        # one key: softmax is constant, dq and dk are zero up to the inputs' rounding
        err = float((got.double() - want).norm()) / max(float(want.norm()), 1e-2 * size)
        assert err < 1.5e-2, (what, err)


def test_deterministic_and_nothing_compiles_for_new_segments():
    d, heads = 96, 16
    fwd, bwd = varlen._kernels(d, 1, torch.cuda.current_device())
    counts = []
    for seed, segments in enumerate((SEGMENTS["windows"], SEGMENTS["frame"], SEGMENTS["ragged_with_empty"])):
        q, k, v, dout = _inputs(segments[-1], heads, heads, d, seed)
        runs = []
        for _ in range(3):
            out, lse = varlen.flash_attn_flydsl_gfx950_varlen_forward_impl(q, k, v, segments)
            grads = varlen.flash_attn_flydsl_gfx950_varlen_backward_impl(dout, q, k, v, out, lse, segments)
            runs.append((out, lse, *grads))
        assert all(torch.equal(a, b) for run in runs[1:] for a, b in zip(runs[0], run))
        counts.append((len(fwd._compiled), len(bwd._compiled)))
    assert counts[0] == counts[1] == counts[2]


def test_declines_what_the_kernels_do_not_take():
    q = torch.empty(8, 4, 96, dtype=torch.bfloat16, device="meta")
    reason = varlen.flydsl_gfx950_varlen_unsupported_reason
    assert reason(q, q, q, [0, 3, 8]) is None
    assert "bf16" in reason(q.float(), q, q, [0, 8])
    assert "segments" in reason(q, q, q, [0, 7]) and "segments" in reason(q, q, q, [0, 5, 3, 8])
    assert "head_dim" in reason(q[..., :80], q[..., :80], q[..., :80], [0, 8])
    assert "multiple" in reason(q, q[:, :3], q[:, :3], [0, 8])
    with pytest.raises(ValueError, match="segments"):
        varlen.flash_attn_flydsl_gfx950_varlen_forward_impl(q, q, q, [0, 7])
