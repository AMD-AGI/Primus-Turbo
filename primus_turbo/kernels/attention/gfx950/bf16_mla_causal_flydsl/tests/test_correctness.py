###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of attention/gfx950/bf16_mla_causal_flydsl against an fp32 reference written here.

    python -m primus_turbo.kernels test attention/gfx950/bf16_mla_causal_flydsl

Needs one gfx950 GPU, torch and flydsl; skipped with the reason otherwise. The reference is plain torch in fp32
(scores, softmax, and the gradients from their definitions), computed in chunks of query rows; it shares no code
with the kernels. The bound is 40 dB of SNR for out, lse, dq, dk and dv (bf16 inputs and outputs: rounding the
reference to bf16 alone costs about 52 dB; the dQ of the kernels sums bf16 atomics, about 45 dB at 16K).
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("this Cell is written and validated for gfx950", allow_module_level=True)

from primus_turbo.kernels.attention.gfx950.bf16_mla_causal_flydsl.src import (  # noqa: E402
    entry,
)
from primus_turbo.kernels.attention.gfx950.bf16_mla_causal_flydsl.src.supports import (  # noqa: E402
    supports,
)

D_QK, D_V = 192, 128
SNR_DB = 40.0
YARN_SCALE = (0.1 * math.log(40.0) + 1.0) ** 2 / math.sqrt(D_QK)  # DeepSeek-V3's (rotary factor 40)


def snr(ref, out):
    ref, out = ref.double(), out.double()
    return (10 * torch.log10(ref.pow(2).sum() / ((ref - out).pow(2).sum() + 1e-30))).item()


def reference(q, k, v, dout, scale, heads=None, rows=1024):
    """fp32 causal attention on [b, s, h, d] tensors: (out, lse [b, h, s], dq, dk, dv), for ``heads`` (all by
    default); dout None skips the gradients."""
    torch.backends.cuda.matmul.allow_tf32 = False
    b, s, h, _ = q.shape
    heads = list(range(h)) if heads is None else list(heads)
    qf, kf, vf = (t[:, :, heads].float().transpose(1, 2) for t in (q, k, v))  # [b, h, s, d]
    out = torch.empty(b, len(heads), s, D_V, device=q.device)
    lse = torch.empty(b, len(heads), s, device=q.device)
    grads = dout is not None
    if grads:
        dof = dout[:, :, heads].float().transpose(1, 2)
        dq, dk, dv = torch.zeros_like(qf), torch.zeros_like(kf), torch.zeros_like(vf)
    for r0 in range(0, s, rows):
        r1 = min(s, r0 + rows)
        kv_end = r1  # causal: rows < r1 see keys < r1
        sc = torch.matmul(qf[:, :, r0:r1], kf[:, :, :kv_end].transpose(-1, -2)) * scale
        mask = torch.arange(kv_end, device=q.device)[None, :] > torch.arange(r0, r1, device=q.device)[:, None]
        sc.masked_fill_(mask, float("-inf"))
        lse_c = torch.logsumexp(sc, dim=-1)
        p = torch.exp(sc - lse_c[..., None])
        o = torch.matmul(p, vf[:, :, :kv_end])
        out[:, :, r0:r1], lse[:, :, r0:r1] = o, lse_c
        if grads:
            do = dof[:, :, r0:r1]
            delta = (do * o).sum(-1, keepdim=True)
            dp = torch.matmul(do, vf[:, :, :kv_end].transpose(-1, -2))
            ds = p * (dp - delta)
            dq[:, :, r0:r1] = torch.matmul(ds, kf[:, :, :kv_end]) * scale
            dk[:, :, :kv_end] += torch.matmul(ds.transpose(-1, -2), qf[:, :, r0:r1]) * scale
            dv[:, :, :kv_end] += torch.matmul(p.transpose(-1, -2), do)
    out = out.transpose(1, 2)
    if not grads:
        return out, lse, None, None, None
    return out, lse, dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)


def make(order, b, s, h, d, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if order == "bshd":
        return torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16, generator=g)
    return torch.randn(s, b, h, d, device="cuda", dtype=torch.bfloat16, generator=g).permute(1, 0, 2, 3)


def check(b, s, h, order="bshd", scale=None, heads=None, grads=True):
    q, k = make(order, b, s, h, D_QK, 1), make(order, b, s, h, D_QK, 2)
    v, dout = make(order, b, s, h, D_V, 3), make(order, b, s, h, D_V, 4)
    out, lse = entry.fwd(q, k, v, softmax_scale=scale)
    assert out.shape == (b, s, h, D_V) and lse.shape == (b, h, s) and lse.dtype == torch.float32
    assert (out if order == "bshd" else out.permute(1, 0, 2, 3)).is_contiguous()  # the byte order of q
    ref_scale = 1.0 / math.sqrt(D_QK) if scale is None else scale
    ref = reference(q, k, v, dout if grads else None, ref_scale, heads)
    sel = slice(None) if heads is None else list(heads)
    got = {"out": out[:, :, sel], "lse": lse[:, sel]}
    if grads:
        dq, dk, dv = entry.bwd(dout, q, k, v, out, lse, softmax_scale=scale)
        assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
        got.update(dq=dq[:, :, sel], dk=dk[:, :, sel], dv=dv[:, :, sel])
    for name, r in zip(("out", "lse", "dq", "dk", "dv"), ref):
        if name in got:
            assert torch.isfinite(got[name]).all(), f"{name} has non-finite values"
            value = snr(r, got[name])
            assert value > SNR_DB, f"{name}: SNR {value:.1f} dB <= {SNR_DB}"


# (b, s, h): the corners of the claimed range, the DeepSeek-V3 shapes (128 heads, or 16 / 32 per rank) and lengths
# that run several q blocks per head; s is always a multiple of 256, the only lengths the Cell takes.
SHAPES = [
    (1, 256, 1),  # smallest
    (128, 256, 1),  # most batches
    (1, 256, 512),  # most heads
    (3, 768, 5),  # odd batch and heads
    (2, 2048, 8),
    (1, 4096, 16),
    (1, 8192, 4),
    (2, 4096, 32),
    (1, 4096, 128),
]


@pytest.mark.parametrize("order", ["bshd", "sbhd"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "b{}_s{}_h{}".format(*s))
def test_matches_the_reference(shape, order):
    check(*shape, order=order)


@pytest.mark.parametrize("order", ["bshd", "sbhd"])
def test_softmax_scale(order):
    check(1, 4096, 16, order=order, scale=YARN_SCALE)
    check(2, 1024, 4, order=order, scale=0.05)


def test_longest_sequence():
    """The top of the claimed sequence range, checked on two heads of four."""
    check(1, 32768, 4, heads=(0, 3))


def test_dout_in_another_byte_order():
    b, s, h = 2, 1024, 4
    q, k = make("sbhd", b, s, h, D_QK, 1), make("sbhd", b, s, h, D_QK, 2)
    v = make("sbhd", b, s, h, D_V, 3)
    dout = make("bshd", b, s, h, D_V, 4)  # bshd while q is sbhd: copied
    out, lse = entry.fwd(q, k, v)
    grads = entry.bwd(dout, q, k, v, out, lse)
    ref = entry.bwd(dout.permute(1, 0, 2, 3).contiguous().permute(1, 0, 2, 3), q, k, v, out, lse)
    for g, r in zip(grads, ref):
        assert snr(r, g) > 50


def test_forward_is_repeatable():
    q, k = make("bshd", 2, 2048, 8, D_QK, 1), make("bshd", 2, 2048, 8, D_QK, 2)
    v = make("bshd", 2, 2048, 8, D_V, 3)
    a, b = entry.fwd(q, k, v), entry.fwd(q, k, v)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def _qkv(b=1, s=1024, h=2, dqk=D_QK, dv=D_V, dtype=torch.bfloat16, sk=None, hk=None):
    q = torch.randn(b, s, h, dqk, device="cuda", dtype=dtype)
    k = torch.randn(b, sk or s, hk or h, dqk, device="cuda", dtype=dtype)
    v = torch.randn(b, sk or s, hk or h, dv, device="cuda", dtype=dtype)
    return q, k, v


@pytest.mark.parametrize(
    "case",
    [
        {"s": 1000},  # not a multiple of 256
        {"s": 1024 + 128},
        {"sk": 2048},  # cross attention
        {"hk": 1},  # GQA / MQA
        {"dtype": torch.float16},
        {"dqk": 128, "dv": 128},
        {"b": 129, "s": 256},  # past the persistent job packing
        {"h": 513, "s": 256},
    ],
    ids=str,
)
def test_refuses_what_the_kernels_lack(case):
    q, k, v = _qkv(**case)
    with pytest.raises(ValueError):
        entry.fwd(q, k, v)
    b, s, h, _ = q.shape
    request = {
        "b": b,
        "sq": s,
        "sk": k.shape[1],
        "hq": h,
        "hk": k.shape[2],
        "dqk": q.shape[-1],
        "dv": v.shape[-1],
    }
    covered = b <= 128 and h <= 512 and k.shape[2] <= 512 and 256 <= s <= 32768  # the manifest's shapes
    if case.get("dtype") is None:  # a dtype is not a shape: only the entry refuses it
        assert not (covered and supports(request))


def test_refuses_mixed_or_other_byte_orders():
    q, k, v = _qkv(b=2)
    with pytest.raises(ValueError):
        entry.fwd(q.permute(1, 0, 2, 3).contiguous().permute(1, 0, 2, 3), k, v)  # q sbhd, k / v bshd
    with pytest.raises(ValueError):
        entry.fwd(*(t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v)))  # bhsd
    with pytest.raises(ValueError):
        entry.fwd(q, k, v, softmax_scale=-1.0)


def test_refuses_a_q_past_the_int32_offsets():
    """b * s * h * 192 above 2**31 - 1 is refused before any allocation of the kernels."""
    assert entry.unsupported_reason(1, 32768, 32768, 342, 342, D_QK, D_V) is not None
    assert entry.unsupported_reason(1, 32768, 32768, 341, 341, D_QK, D_V) is None


def test_sbhd_dk_bound():
    """At b > 1 in sbhd bytes the backward's last kv band addresses dK rows past s; past 4 GiB of them main's kernel
    wraps around (b 4, s 8192, h 340: dK 6 dB). The largest shape inside the bound runs right, the next is refused."""
    assert entry.sbhd_dk_bytes(4, 8192, 338) < 2**32 <= entry.sbhd_dk_bytes(4, 8192, 339)
    check(4, 8192, 338, order="sbhd", heads=(0, 337))
    q, k, v = (
        t.permute(1, 0, 2, 3)
        for t in (
            torch.empty(8192, 4, 339, d, device="cuda", dtype=torch.bfloat16) for d in (D_QK, D_QK, D_V)
        )
    )
    with pytest.raises(ValueError):
        entry.fwd(q, k, v)
    check(1, 32768, 340, order="bshd", heads=(0, 339))  # b 1 (and bshd): no such bound


def test_backward_refuses_state_that_is_not_the_forwards():
    q, k, v = _qkv(b=2)
    out, lse = entry.fwd(q, k, v)
    dout = torch.randn_like(out)
    with pytest.raises(ValueError):
        entry.bwd(dout, q, k, v, out, lse.contiguous())  # lse of another layout
    with pytest.raises(ValueError):
        entry.bwd(dout, q, k, v, out.permute(1, 0, 2, 3).contiguous().permute(1, 0, 2, 3), lse)
    with pytest.raises(ValueError):
        entry.bwd(dout.float(), q, k, v, out, lse)
