###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/gfx1250/bf16_mla_causal_bwd_hipkittens against an fp32 reference written here, and
against the FlyDSL backward it replaces.

    python -m primus_turbo.kernels build attention/gfx1250/bf16_mla_causal_bwd_hipkittens
    python -m primus_turbo.kernels test attention/gfx1250/bf16_mla_causal_bwd_hipkittens

Needs one gfx1250 GPU, torch, flydsl and the Cell's build; skipped with the reason otherwise. The backward is fed
the out and lse of attention/gfx1250/bf16_mla_causal_flydsl's forward (the saved state it consumes; a test may
call another Cell to compare with). Bounds: 48 dB of SNR for dq, dk, dv against the fp32 reference (main's bound
for these shapes), and the bits of that Cell's FlyDSL backward, which main says these kernels reproduce (the same
operations in the same order). Shapes are main's (tests/pytorch/ops/gfx1250/test_attention_hipkittens_mla.py):
seqlen_q % 384 of 0 and 256, sq < sk, the head-group remap past 32 heads, sbhd storage folded.
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (12, 5):
    pytest.skip("this Cell is written for gfx1250", allow_module_level=True)

from primus_turbo.kernels import entry as cell_entry  # noqa: E402
from primus_turbo.kernels.attention.gfx1250.bf16_mla_causal_bwd_hipkittens.src.supports import (  # noqa: E402
    supports,
)
from primus_turbo.kernels.attention.gfx1250.bf16_mla_causal_flydsl.src import (  # noqa: E402
    entry as flydsl,
)

KERNEL = "attention/gfx1250/bf16_mla_causal_bwd_hipkittens"
D_QK, D_V = 192, 128
MLA_SCALE = (0.1 * math.log(40.0) + 1.0) ** 2 / math.sqrt(D_QK)


@pytest.fixture(scope="module")
def bwd():
    return cell_entry(KERNEL, None)


def snr(ref, out):
    ref, out = ref.double(), out.double()
    return (10 * torch.log10(ref.pow(2).sum() / ((ref - out).pow(2).sum() + 1e-30))).item()


def reference(q, k, v, dout, scale, rows=512):
    """fp32 gradients (dq, dk, dv) of bottom-right causal attention on [b, s, h, d] tensors."""
    torch.backends.cuda.matmul.allow_tf32 = False
    sq, sk = q.shape[1], k.shape[1]
    shift = sk - sq
    qf, kf, vf, dof = (t.float().transpose(1, 2) for t in (q, k, v, dout))
    dq, dk, dv = torch.zeros_like(qf), torch.zeros_like(kf), torch.zeros_like(vf)
    for r0 in range(0, sq, rows):
        r1 = min(sq, r0 + rows)
        kv_end = r1 + shift
        sc = torch.matmul(qf[:, :, r0:r1], kf[:, :, :kv_end].transpose(-1, -2)) * scale
        mask = (
            torch.arange(kv_end, device=q.device)[None, :]
            > (torch.arange(r0, r1, device=q.device) + shift)[:, None]
        )
        p = torch.softmax(sc.masked_fill(mask, float("-inf")), dim=-1)
        o = torch.matmul(p, vf[:, :, :kv_end])
        do = dof[:, :, r0:r1]
        ds = p * (torch.matmul(do, vf[:, :, :kv_end].transpose(-1, -2)) - (do * o).sum(-1, keepdim=True))
        dq[:, :, r0:r1] = torch.matmul(ds, kf[:, :, :kv_end]) * scale
        dk[:, :, :kv_end] += torch.matmul(ds.transpose(-1, -2), qf[:, :, r0:r1]) * scale
        dv[:, :, :kv_end] += torch.matmul(p.transpose(-1, -2), do)
    return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)


def inputs(b, sq, sk, h, order):
    g = torch.Generator(device="cuda").manual_seed(0)

    def make(s, d):
        if order == "bshd":
            return torch.randn(b, s, h, d, device="cuda", generator=g).to(torch.bfloat16)
        return torch.randn(s, b, h, d, device="cuda", generator=g).to(torch.bfloat16).transpose(0, 1)

    return make(sq, D_QK), make(sk, D_QK), make(sk, D_V), make(sq, D_V)


@pytest.mark.parametrize(
    ("dims", "order", "scale"),
    [
        pytest.param((1, 384, 384, 2), "bshd", MLA_SCALE, id="one_dq_tile"),
        pytest.param((1, 256, 256, 2), "bshd", None, id="head_tile_only_default_scale"),
        pytest.param((2, 640, 640, 3), "sbhd", MLA_SCALE, id="b2_sbhd_folded_head_and_main_tiles"),
        pytest.param((1, 256, 1024, 2), "bshd", MLA_SCALE, id="sq_lt_skv"),
        pytest.param((1, 768, 832, 40), "bshd", MLA_SCALE, id="head_groups_skv_tail"),
        pytest.param((1, 4096, 4096, 16), "bshd", MLA_SCALE, id="dsv3_rank_shape"),
    ],
)
def test_matches_the_reference_and_the_flydsl_backward(bwd, dims, order, scale):
    b, sq, sk, h = dims
    q, k, v, dout = inputs(b, sq, sk, h, order)
    out, lse = flydsl.fwd(q, k, v, softmax_scale=scale)
    got = bwd(dout, q, k, v, out, lse, softmax_scale=scale)
    ref = reference(q, k, v, dout, D_QK**-0.5 if scale is None else scale)
    for name, x, r in zip(("dq", "dk", "dv"), got, ref):
        assert x.shape == r.shape and torch.isfinite(x).all(), name
        assert snr(r, x) >= 48.0, f"{name}: {snr(r, x):.1f} dB"
    for name, x, y in zip(("dq", "dk", "dv"), got, flydsl.bwd(dout, q, k, v, out, lse, softmax_scale=scale)):
        assert torch.equal(x, y), f"{name} is not the FlyDSL backward's"
    again = bwd(dout, q, k, v, out, lse, softmax_scale=scale)
    assert all(torch.equal(x, y) for x, y in zip(got, again))


@pytest.mark.parametrize(
    "dims",
    [(1, 128, 128, 2), (1, 512, 512, 2), (1, 4096, 4096, 513), (1, 384, 256, 2)],
    ids=["sq128", "sq_mod_384_is_128", "bhs_past_the_verified", "sq_gt_sk"],
)
def test_refuses_what_the_kernels_lack(bwd, dims):
    b, sq, sk, h = dims
    q, k, v, dout = inputs(b, sq, sk, h, "bshd")
    out = torch.zeros_like(dout)
    lse = torch.zeros(b, h, sq, device="cuda")
    with pytest.raises(ValueError):
        bwd(dout, q, k, v, out, lse)
    assert not supports({"b": b, "sq": sq, "sk": sk, "hq": h, "hk": h, "dqk": D_QK, "dv": D_V})
