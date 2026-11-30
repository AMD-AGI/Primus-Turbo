###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Strided SBHD q / k / v (and dO) in the non-causal gfx950 FlyDSL attention.

The non-causal forward and backward read an [S, B, H, D] view through its own (seq, batch, head) strides, so q / k / v
split from one fused QKV projection (Flux: [S, B, 3 H, D] or [S, B, H, 3 D]; or v alone, when only v is a view of the
projection's output) reach them without a copy. Host checks: which views the kernels take. GPU checks: every
supported layout gives the contiguous path's bits (O, LSE, dK, dV; dQ within its own atomic run-to-run spread), the
public op, with FLYDSL selected (non-causal FlyDSL is opt-in), takes strided non-causal attention with the same bits, and a misaligned base is copied.
"""

import math

import pytest
import torch

from primus_turbo.flydsl.attention import sbhd_strides as SS

# ---- host ----------------------------------------------------------------------------------------------------


def _st(shape, stride, ptr=0):
    return SS.strided_unsupported(shape, stride, ptr)


def test_strided_unsupported():
    S, B, H, D = 512, 32, 24, 128
    assert _st((S, B, H, D), (B * H * D, H * D, D, 1)) is None  # contiguous
    qkv = (3 * B * H * D, 3 * H * D, 3 * D, 1)
    assert _st((S, B, H, D), qkv, 0) is None and _st((S, B, H, D), qkv, 256) is None
    assert _st((S, B, H, D), (3 * B * H * D, 3 * H * D, D, 1)) is None  # [S, B, 3 H, D] split
    assert _st((S, B, H, D), (H * D, S * H * D, D, 1)) is None  # bshd storage read as sbhd
    assert "unit-stride" in _st((S, B, H, D), (B * H * D, H * D, 1, H))
    assert "aligned" in _st((S, B, H, D), qkv, 1)
    assert "aligned" in _st((S, B, H, D), (3 * B * H * D + 1, 3 * H * D, 3 * D, 1))
    assert "overlap" in _st((S, B, H, D), (64, 3 * H * D * S, 3 * D * S, 1))
    assert "8 MiB" in _st((S, 2, 64, D), (1 << 22, 64 * D, D, 1))
    assert "2 GiB" in _st((8192, 16, 64, D), (3 * 16 * 64 * D, 3 * 64 * D, 3 * D, 1))
    # a size-1 dim's stride never enters an address: such a view keys the contiguous build
    assert SS.sbhd_strides((S, 1, H, D), (H * D, 12345, D, 1)) == SS.contiguous_strides(1, H, D)


def test_gate_noncausal_only():
    from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import flydsl_sbhd_strided_unsupported

    S, B, H, D = 512, 2, 8, 128
    q, k, v = torch.empty(S, B, H, 3 * D, dtype=torch.bfloat16, device="meta").split(D, dim=-1)
    assert flydsl_sbhd_strided_unsupported(q, k, v, False) is None
    assert flydsl_sbhd_strided_unsupported(q, k, v, True) is not None
    odd = torch.empty(S, B, H, 3 * D + 1, dtype=torch.bfloat16, device="meta")[..., : 3 * D].split(D, dim=-1)
    assert flydsl_sbhd_strided_unsupported(*odd, False) is not None


# ---- GPU -----------------------------------------------------------------------------------------------------


def _gpu():
    if not torch.cuda.is_available():
        return False
    from primus_turbo.pytorch.core.utils import is_gfx950

    return is_gfx950()


gpu = pytest.mark.skipif(not _gpu(), reason="gfx950 GPU")


def _sbhd(S, B, H, D, g, lead=1, at=0):
    """An [S, B, H, D] bf16 view: contiguous (lead 1) or column block ``at`` of an [S, B, H, lead * D] tensor."""
    t = torch.randn(S, B, H, lead * D, device="cuda", dtype=torch.bfloat16, generator=g)
    return t[..., at * D : (at + 1) * D]


def _layout(name, S, B, Hq, Hkv, D, seed):
    """(q, k, v, dO) [S, B, H, D] in one of the tested layouts, and their contiguous copies."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    if name in ("qkv", "qkv_do"):  # one fused [S, B, H, 3 D] projection
        assert Hq == Hkv
        q, k, v = torch.randn(S, B, Hq, 3 * D, device="cuda", dtype=torch.bfloat16, generator=g).split(
            D, dim=-1
        )
    elif name == "heads":  # one fused [S, B, Hq + 2 Hkv, D] projection split on the head axis (Flux)
        qkv = torch.randn(S, B, Hq + 2 * Hkv, D, device="cuda", dtype=torch.bfloat16, generator=g)
        q, k, v = qkv.split((Hq, Hkv, Hkv), dim=2)
    elif name == "v":  # q / k written contiguous, v a view of the QKV output
        q, k = _sbhd(S, B, Hq, D, g), _sbhd(S, B, Hkv, D, g)
        v = _sbhd(S, B, Hkv, D, g, lead=3, at=2)
    elif name == "bshd":  # [B, S, H, D] storage read as [S, B, H, D] (batch stride above the sequence stride)
        q, k, v = (
            torch.randn(B, S, h, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)
            for h in (Hq, Hkv, Hkv)
        )
    else:
        raise ValueError(name)
    do = _sbhd(S, B, Hq, D, g, lead=2, at=1) if name == "qkv_do" else _sbhd(S, B, Hq, D, g)
    return (q, k, v, do), tuple(t.contiguous() for t in (q, k, v, do))


def _run(q, k, v, do):
    from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import (
        flash_attn_sbhd_flydsl_backward_impl,
        flash_attn_sbhd_flydsl_forward_impl,
    )

    S, B, H, _ = q.shape
    out, lse = flash_attn_sbhd_flydsl_forward_impl(q, k, v, causal=False, return_lse=True)
    lse_b = lse.view(B, S, H).permute(0, 2, 1)
    g = flash_attn_sbhd_flydsl_backward_impl(do, q, k, v, out, lse_b, causal=False)
    torch.cuda.synchronize()
    return (out, lse, *g)


def _dq_ok(a, b, c):
    """dQ ``a`` against ``b``, where ``c`` is a second run of ``b``'s inputs: bitwise, or its largest difference within
    twice the largest run-to-run difference of bf16 atomics (plus one bf16 step of the tensor's scale) -- the order
    of the atomic adds varies between runs, so element positions of the two spreads need not coincide."""
    if torch.equal(a, b):
        return True
    d = (a.float() - b.float()).abs().max().item()
    spread = (b.float() - c.float()).abs().max().item()
    return d <= 2 * spread + 2**-8 * b.float().abs().max().item()


# (B, S, Hq, Hkv, D)
SHAPES = [(32, 512, 24, 24, 128), (2, 1024, 8, 8, 128), (1, 4096, 8, 8, 128), (3, 256, 16, 16, 128)]


@gpu
@pytest.mark.parametrize(
    "shape,layout",
    [(s, lay) for s in SHAPES for lay in ("qkv", "heads", "v", "qkv_do", "bshd")]
    + [((2, 1024, 16, 2, 128), "heads"), ((2, 1024, 16, 2, 128), "bshd"), ((4, 1024, 16, 16, 64), "heads")],
)
def test_strided_bitwise_contiguous(shape, layout):
    B, S, Hq, Hkv, D = shape
    strided, contig = _layout(layout, S, B, Hq, Hkv, D, seed=B + S + Hq)
    from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import flydsl_sbhd_strided_unsupported

    assert flydsl_sbhd_strided_unsupported(*strided[:3], False) is None
    a = _run(*strided)
    b = _run(*contig)
    c = _run(*contig)
    for name, x, y in zip(("o", "lse", "dk", "dv"), a[:2] + a[3:], b[:2] + b[3:]):
        assert torch.equal(x, y), f"{layout} {shape}: {name} differs from the contiguous path"
    assert _dq_ok(a[2], b[2], c[2]), f"{layout} {shape}: dQ outside the contiguous path's run-to-run spread"
    # nothing was written through the strided views
    assert all(torch.equal(x, y) for x, y in zip(strided, contig))


@gpu
def test_strided_causal_falls_back():
    """Causal strided views are refused by the gate (to aiter) and copied by a direct forward call."""
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.kernels.attention import attention_impl
    from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import (
        flash_attn_sbhd_flydsl_forward_impl,
        flydsl_sbhd_strided_unsupported,
    )

    (q, k, v, _), _ = _layout("qkv", 512, 2, 8, 8, 128, seed=5)
    assert flydsl_sbhd_strided_unsupported(q, k, v, True) is not None
    with pytest.raises(AssertionError, match="contiguous"):
        flash_attn_sbhd_flydsl_forward_impl(q, k, v, causal=True)
    kw = dict(varlen=False, qkv_format="sbhd", needs_backward=True)
    qb, kb, vb = (t.transpose(0, 1) for t in (q, k, v))
    # non-causal FlyDSL is opt-in: the unpinned call stays on aiter, a pinned FLYDSL takes the strided views
    assert (
        attention_impl.resolve_flash_attn_backend(user_backend=None, q=qb, k=kb, v=vb, causal=False, **kw)
        == BackendType.AITER
    )
    assert (
        attention_impl.resolve_flash_attn_backend(
            user_backend=BackendType.FLYDSL, q=qb, k=kb, v=vb, causal=False, **kw
        )
        == BackendType.FLYDSL
    )
    assert (
        attention_impl.resolve_flash_attn_backend(user_backend=None, q=qb, k=kb, v=vb, causal=True, **kw)
        != BackendType.FLYDSL
    )


def _op(q, k, v, do, backend=None):
    """The public op on [B, S, H, D] views; returns out (grads land on the leaves q / k / v came from)."""
    from primus_turbo.pytorch.core.backend import GlobalBackendManager, PrecisionType
    from primus_turbo.pytorch.ops import flash_attn_func

    if backend is not None:
        GlobalBackendManager.set_attn_backend(backend, PrecisionType.BF16_FP16_FP32)
    try:
        out = flash_attn_func(q, k, v, causal=False)
        out.backward(do)
    finally:
        if backend is not None:
            GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
    return out.detach()


@gpu
@pytest.mark.parametrize("shape", [(32, 512, 24, 128), (2, 1024, 8, 128)])
def test_public_op_fused_qkv(shape):
    """Through flash_attn_func: q / k / v split from a fused [S, B, 3 H, D] leaf resolve to FlyDSL when it is selected, O and d(qkv) equal
    the contiguous inputs' (dQ within its spread), and aiter on the same strided views is no closer to fp32."""
    from primus_turbo.pytorch.core.backend import BackendType
    from primus_turbo.pytorch.kernels.attention import attention_impl

    B, S, H, D = shape
    g = torch.Generator(device="cuda").manual_seed(7)
    base = torch.randn(S, B, 3 * H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    do = torch.randn(S, B, H, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)

    def fused():
        leaf = base.clone().requires_grad_()
        return leaf, [t.transpose(0, 1) for t in leaf.split(H, dim=2)]

    def contiguous():
        leaves = [t.contiguous().requires_grad_() for t in base.split(H, dim=2)]
        return leaves, [t.transpose(0, 1) for t in leaves]

    leaf, qkv = fused()
    kw = dict(varlen=False, qkv_format="sbhd", needs_backward=True, causal=False)
    assert (
        attention_impl.resolve_flash_attn_backend(user_backend=None, q=qkv[0], k=qkv[1], v=qkv[2], **kw)
        == BackendType.AITER
    )
    assert (
        attention_impl.resolve_flash_attn_backend(
            user_backend=BackendType.FLYDSL, q=qkv[0], k=qkv[1], v=qkv[2], **kw
        )
        == BackendType.FLYDSL
    )
    out_s = _op(*qkv, do, backend=BackendType.FLYDSL)
    leaves, qkv_c = contiguous()
    out_c = _op(*qkv_c, do, backend=BackendType.FLYDSL)
    leaves2, qkv_c2 = contiguous()
    _op(*qkv_c2, do, backend=BackendType.FLYDSL)
    assert torch.equal(out_s, out_c)
    gs = leaf.grad.split(H, dim=2)
    assert torch.equal(gs[1], leaves[1].grad) and torch.equal(gs[2], leaves[2].grad)
    assert _dq_ok(gs[0], leaves[0].grad, leaves2[0].grad)
    # aiter on the very same strided views, both against fp32
    leaf_a, qkv_a = fused()
    out_a = _op(*qkv_a, do, backend=BackendType.AITER)
    ref = [t.detach().float().requires_grad_() for t in qkv]
    o = torch.nn.functional.scaled_dot_product_attention(
        *(t.transpose(1, 2) for t in ref), scale=1 / math.sqrt(D)
    ).transpose(1, 2)
    o.backward(do.float())
    ga = leaf_a.grad.split(H, dim=2)
    pairs = [("out", out_s, out_a, o.detach())] + [
        (n, f, a, r.grad) for n, f, a, r in zip(("dq", "dk", "dv"), gs, ga, ref)
    ]
    for name, f, a, r in pairs:
        rf = r.transpose(0, 1) if name != "out" else r
        ef = ((f.float() - rf).norm() / rf.norm()).item()
        ea = ((a.float() - rf).norm() / rf.norm()).item()
        assert ef <= 1.5 * ea + 1e-3, f"{name}: flydsl {ef:.3e} aiter {ea:.3e}"


@gpu
def test_public_op_fused_qkv_compiled():
    """Under torch.compile the gate runs on fake tensors (no data pointer); the compiled op on fused-QKV views equals
    the eager one bit for bit (dQ within its spread)."""
    from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager, PrecisionType
    from primus_turbo.pytorch.ops import flash_attn_func

    B, S, H, D = 2, 512, 8, 128
    g = torch.Generator(device="cuda").manual_seed(15)
    base = torch.randn(S, B, H, 3 * D, device="cuda", dtype=torch.bfloat16, generator=g)
    do = torch.randn(S, B, H, D, device="cuda", dtype=torch.bfloat16, generator=g).transpose(0, 1)

    def f(qkv):
        q, k, v = (t.transpose(0, 1) for t in qkv.split(D, dim=-1))
        return flash_attn_func(q, k, v, causal=False)

    runs = []
    # non-causal FlyDSL is opt-in: pin it for the eager and the compiled runs
    GlobalBackendManager.set_attn_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    try:
        for fn in (f, f, torch.compile(f, fullgraph=True)):
            leaf = base.clone().requires_grad_()
            out = fn(leaf)
            out.backward(do)
            runs.append((out.detach(), leaf.grad.split(D, dim=-1)))
    finally:
        GlobalBackendManager.set_attn_backend(None, PrecisionType.BF16_FP16_FP32)
    (o0, g0), (_, g1), (oc, gc) = runs
    assert torch.equal(oc, o0)
    assert torch.equal(gc[1], g0[1]) and torch.equal(gc[2], g0[2])
    assert _dq_ok(gc[0], g0[0], g1[0])


@gpu
def test_misaligned_base_is_copied():
    """A view with aligned strides but a base 2 bytes off 16 passes the dispatch gate (which cannot read the base
    under torch.compile); the kernel wrappers see it and copy, so the result is the contiguous path's."""
    B, S, H, D = 2, 512, 8, 128
    g = torch.Generator(device="cuda").manual_seed(16)
    qkv = torch.randn(S, B, H, 3 * D + 8, device="cuda", dtype=torch.bfloat16, generator=g)
    q, k, v = (qkv[..., 1 + i * D : 1 + (i + 1) * D] for i in range(3))
    do = torch.randn(S, B, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import flydsl_sbhd_strided_unsupported

    assert flydsl_sbhd_strided_unsupported(q, k, v, False) is None
    assert SS.strided_unsupported(tuple(q.shape), q.stride(), q.storage_offset()) is not None
    a = _run(q, k, v, do)
    b = _run(*(t.contiguous() for t in (q, k, v)), do)
    c = _run(*(t.contiguous() for t in (q, k, v)), do)
    for name, x, y in zip(("o", "lse", "dk", "dv"), a[:2] + a[3:], b[:2] + b[3:]):
        assert torch.equal(x, y), name
    assert _dq_ok(a[2], b[2], c[2])
