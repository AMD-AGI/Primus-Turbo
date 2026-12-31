###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/gfx1250/bf16_mla_causal_flydsl against an fp32 reference written here.

    python -m primus_turbo.kernels test attention/gfx1250/bf16_mla_causal_flydsl

Needs one gfx1250 GPU, torch and flydsl; skipped with the reason otherwise (tests/test_codegen.py, host-only, runs
anywhere). The reference is plain torch in fp32 (scores under the bottom-right causal mask, softmax, and the
gradients from their definitions), computed in chunks of query rows; it shares no code with the kernels. The bound
is main's for these kernels (tests/pytorch/ops/gfx1250/test_attention_flydsl_mla.py): 48 dB of SNR for out, dq, dk
and dv, 100 dB for lse. Shapes are main's test shapes: dQ head tiles that start below query 0 (sq % 384 of 64, 128,
192, 320), sq < sk, a kv block two thirds past the sequence (sk 64), the DeepSeek-V3 dispatch (16 heads at 4096).
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (12, 5):
    pytest.skip("this Cell is written for gfx1250", allow_module_level=True)

from primus_turbo.kernels.attention.gfx1250.bf16_mla_causal_flydsl.src import (  # noqa: E402
    entry,
)
from primus_turbo.kernels.attention.gfx1250.bf16_mla_causal_flydsl.src.supports import (  # noqa: E402
    supports,
)

D_QK, D_V = 192, 128
MLA_SCALE = (0.1 * math.log(40.0) + 1.0) ** 2 / math.sqrt(D_QK)  # DeepSeek-V3's YaRN scale


def snr(ref, out):
    ref, out = ref.double(), out.double()
    return (10 * torch.log10(ref.pow(2).sum() / ((ref - out).pow(2).sum() + 1e-30))).item()


def reference(q, k, v, dout, scale, rows=512):
    """fp32 bottom-right causal attention on [b, s, h, d] tensors: (out, lse [b, h, sq], dq, dk, dv)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    b, sq, h, _ = q.shape
    sk = k.shape[1]
    shift = sk - sq
    qf, kf, vf, dof = (t.float().transpose(1, 2) for t in (q, k, v, dout))  # [b, h, s, d]
    out = torch.empty(b, h, sq, D_V, device=q.device)
    lse = torch.empty(b, h, sq, device=q.device)
    dq, dk, dv = torch.zeros_like(qf), torch.zeros_like(kf), torch.zeros_like(vf)
    for r0 in range(0, sq, rows):
        r1 = min(sq, r0 + rows)
        kv_end = r1 + shift
        sc = torch.matmul(qf[:, :, r0:r1], kf[:, :, :kv_end].transpose(-1, -2)) * scale
        mask = (
            torch.arange(kv_end, device=q.device)[None, :]
            > (torch.arange(r0, r1, device=q.device) + shift)[:, None]
        )
        sc.masked_fill_(mask, float("-inf"))
        lse_c = torch.logsumexp(sc, dim=-1)
        p = torch.exp(sc - lse_c[..., None])
        o = torch.matmul(p, vf[:, :, :kv_end])
        out[:, :, r0:r1], lse[:, :, r0:r1] = o, lse_c
        do = dof[:, :, r0:r1]
        ds = p * (torch.matmul(do, vf[:, :, :kv_end].transpose(-1, -2)) - (do * o).sum(-1, keepdim=True))
        dq[:, :, r0:r1] = torch.matmul(ds, kf[:, :, :kv_end]) * scale
        dk[:, :, :kv_end] += torch.matmul(ds.transpose(-1, -2), qf[:, :, r0:r1]) * scale
        dv[:, :, :kv_end] += torch.matmul(p.transpose(-1, -2), do)
    return out.transpose(1, 2), lse, dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)


def make(order, b, s, h, d, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if order == "bshd":
        return torch.randn(b, s, h, d, device="cuda", generator=g).to(torch.bfloat16)
    return torch.randn(s, b, h, d, device="cuda", generator=g).to(torch.bfloat16).transpose(0, 1)


def inputs(b, sq, sk, h, order):
    return (
        make(order, b, sq, h, D_QK, 1),
        make(order, b, sk, h, D_QK, 2),
        make(order, b, sk, h, D_V, 3),
        make(order, b, sq, h, D_V, 4),
    )


def run(q, k, v, dout, scale=MLA_SCALE):
    out, lse = entry.fwd(q, k, v, softmax_scale=scale)
    return (out, lse, *entry.bwd(dout, q, k, v, out, lse, softmax_scale=scale))


def check(got, ref):
    for name, x, r in zip(("out", "lse", "dq", "dk", "dv"), got, ref):
        assert x.shape == r.shape and torch.isfinite(x).all(), name
        value, floor = snr(r, x), (100.0 if name == "lse" else 48.0)
        assert value >= floor, f"{name}: {value:.1f} dB < {floor} dB"


@pytest.mark.parametrize(
    ("dims", "order", "scale"),
    [
        pytest.param((2, 128, 128, 128), "bshd", MLA_SCALE, id="head_groups"),
        pytest.param((2, 256, 256, 4), "sbhd", MLA_SCALE, id="b2_sbhd_folded"),
        pytest.param((2, 192, 448, 2), "sbhd", MLA_SCALE, id="b2_sbhd_folded_sq_lt_skv"),
        pytest.param((2, 128, 384, 2), "bshd", MLA_SCALE, id="b2_bshd_sq_lt_skv"),
        pytest.param((1, 64, 128, 2), "sbhd", MLA_SCALE, id="sq64_skv128"),
        pytest.param((2, 64, 64, 3), "sbhd", MLA_SCALE, id="b2_s64_one_third_of_a_kv_block"),
        pytest.param((1, 320, 576, 2), "bshd", MLA_SCALE, id="sq320_skv576_partial_dq_head_tile"),
        pytest.param((2, 576, 576, 2), "sbhd", MLA_SCALE, id="b2_s576_main_and_head_tiles"),
        pytest.param((1, 256, 256, 2), "bshd", None, id="default_scale"),
        pytest.param((1, 4096, 4096, 16), "bshd", MLA_SCALE, id="dsv3_dispatch"),
    ],
)
def test_matches_the_reference(dims, order, scale):
    b, sq, sk, h = dims
    q, k, v, dout = inputs(b, sq, sk, h, order)
    got = run(q, k, v, dout, scale)
    assert (got[0] if order == "bshd" else got[0].transpose(0, 1)).is_contiguous()  # the byte order of q
    check(got, reference(q, k, v, dout, D_QK**-0.5 if scale is None else scale))


def test_folded_equals_unfolded_and_is_deterministic():
    q, k, v, dout = inputs(2, 256, 256, 4, "sbhd")
    folded, again = run(q, k, v, dout), run(q, k, v, dout)
    unfolded = run(*(t.contiguous() for t in (q, k, v, dout)))
    for a, b, c in zip(folded, again, unfolded):
        assert torch.equal(a, b) and torch.equal(a, c)


def test_chunked_backward_gives_the_same_bits(monkeypatch):
    """Over PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB the heads run in chunks on two streams: the same gradients."""
    from primus_turbo.kernels.attention.gfx1250.bf16_mla_causal_flydsl.src import bwd

    q, k, v, dout = inputs(1, 4096, 4096, 16, "bshd")
    whole = run(q, k, v, dout)
    per_head = bwd.ds_scratch_bytes(1, 4096, 4096, 1)
    monkeypatch.setenv("PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB", str(-(-per_head * 4 * 2 // (1 << 20))))
    assert bwd.ds_chunkings(1, 4096, 4096, 16, per_head * 8)[0][:2] == (4, 2)
    assert all(torch.equal(a, b) for a, b in zip(whole, run(q, k, v, dout)))
    monkeypatch.setenv("PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB", "0")  # one head at a time
    assert all(torch.equal(a, b) for a, b in zip(whole, run(q, k, v, dout)))


def test_dout_in_another_byte_order():
    q, k, v, dout = inputs(2, 256, 256, 4, "sbhd")
    a = run(q, k, v, dout)
    b = run(q, k, v, dout.contiguous())  # bshd while q is sbhd: copied
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize(
    ("dims", "heads"),
    [
        pytest.param((1, 4096, 4096, 1360), 170, id="q_and_k_just_under_2gib"),
        pytest.param((1, 512, 32768, 170), 34, id="k_just_under_2gib_sq_lt_skv"),
    ],
)
def test_largest_sizes_equal_head_slices(dims, heads):
    """At the 2 GiB the kernels' 32-bit byte offsets allow, the result is the bits of the same problem run ``heads``
    heads at a time, each slice far below that (main's test of the bound)."""
    b, sq, sk, h = dims
    assert entry.unsupported_reason(b, sq, sk, h, h, D_QK, D_V) is None
    q, k, v, dout = inputs(b, sq, sk, h, "bshd")
    whole = run(q, k, v, dout)
    for h0 in range(0, h, heads):
        part = run(*(t[:, :, h0 : h0 + heads].contiguous() for t in (q, k, v, dout)))
        for name, x, r in zip(("out", "lse", "dq", "dk", "dv"), whole, part):
            x = x[:, h0 : h0 + heads] if name == "lse" else x[:, :, h0 : h0 + heads]
            assert torch.isfinite(r).all() and torch.equal(x, r), (name, h0)


def _qkv(b=1, sq=256, sk=None, h=2, hk=None, dqk=D_QK, dv=D_V, dtype=torch.bfloat16):
    q = torch.randn(b, sq, h, dqk, device="cuda", dtype=dtype)
    k = torch.randn(b, sk or sq, hk or h, dqk, device="cuda", dtype=dtype)
    v = torch.randn(b, sk or sq, hk or h, dv, device="cuda", dtype=dtype)
    return q, k, v


@pytest.mark.parametrize(
    "case",
    [
        {"sq": 100},  # not a multiple of 64
        {"sq": 512, "sk": 256},  # sq > sk
        {"hk": 1},  # GQA / MQA
        {"dtype": torch.float16},
        {"dqk": 128, "dv": 128},
        {"b": 2, "h": 32768, "sq": 64},  # batch * heads past the 16-bit grid
    ],
    ids=str,
)
def test_refuses_what_the_kernels_lack(case):
    q, k, v = _qkv(**case)
    with pytest.raises(ValueError):
        entry.fwd(q, k, v)
    b, sq, h, _ = q.shape
    request = {
        "b": b,
        "sq": sq,
        "sk": k.shape[1],
        "hq": h,
        "hk": k.shape[2],
        "dqk": q.shape[-1],
        "dv": v.shape[-1],
    }
    if "dtype" not in case:
        assert not supports(request)


def test_refuses_mixed_or_other_byte_orders_and_foreign_state():
    q, k, v = _qkv(b=2)
    with pytest.raises(ValueError):
        entry.fwd(q.transpose(0, 1).contiguous().transpose(0, 1), k, v)  # q sbhd, k / v bshd
    with pytest.raises(ValueError):
        entry.fwd(*(t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v)))  # bhsd
    out, lse = entry.fwd(q, k, v)
    with pytest.raises(ValueError):
        entry.bwd(torch.randn_like(out), q, k, v, out, lse.transpose(1, 2).contiguous().transpose(1, 2))
    with pytest.raises(ValueError):
        entry.bwd(torch.randn_like(out).float(), q, k, v, out, lse)
