###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Correctness of flex_attention/gfx950/bf16_flydsl against a PyTorch fp32 reference.

    python -m primus_turbo.kernels test flex_attention/gfx950/bf16_flydsl

The reference materializes the scores in fp32 and differentiates them with autograd; it shares
no code with the kernels. Every mask, score mod, path (the kernels' causal / local flags, block
lists of 128, every block under varlen), layout, head dims and range bound the manifest claims is a
case; every output starts as NaN, so an element the kernels do not write fails the comparison.
Tolerances are those of main's flex attention suite: out within 2e-2 (abs and rel) of the
reference, each gradient within 0.1 x max(|reference|, 1) (bf16 inputs and outputs, fp32
accumulation). Needs one gfx950 GPU, flydsl and triton (the block lists are built by a Triton kernel).
"""

import functools

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("flydsl")

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
GPU_ARCH = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
if GPU_ARCH != "gfx950":
    pytest.skip(f"written and validated for gfx950, not {GPU_ARCH}", allow_module_level=True)

from primus_turbo.kernels.flex_attention.gfx950.bf16_flydsl.src.entry import (  # noqa: E402
    backward,
    forward,
    prepare,
)

KERNEL_ID = "flex_attention/gfx950/bf16_flydsl"
TOL = 2e-2
GRAD_TOL = 5 * TOL


# ---------------------------------------------------------------- reference


def _dense_reference(q, k, v, scale, keep_fn=None, score_fn=None):
    """q [B, Sq, Hq, D], k / v [B, Sk, Hk, D(v)] fp32 -> (out [B, Sq, Hq, Dv], lse [B, Hq, Sq])."""
    B, Sq, Hq, _ = q.shape
    Sk, Hk = k.shape[1], k.shape[2]
    g = Hq // Hk
    qq = q.transpose(1, 2)
    kk = k.transpose(1, 2).repeat_interleave(g, dim=1)
    vv = v.transpose(1, 2).repeat_interleave(g, dim=1)
    s = (qq @ kk.transpose(-1, -2)) * scale
    dev = q.device
    b = torch.arange(B, device=dev).view(B, 1, 1, 1)
    h = torch.arange(Hq, device=dev).view(1, Hq, 1, 1)
    qi = torch.arange(Sq, device=dev).view(1, 1, Sq, 1)
    ki = torch.arange(Sk, device=dev).view(1, 1, 1, Sk)
    if score_fn is not None:
        s = score_fn(s, b, h, qi, ki)
    if keep_fn is not None:
        s = s.masked_fill(~keep_fn(b, h, qi, ki), float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    p = torch.softmax(s, dim=-1).nan_to_num(0.0)  # a row without keys attends nothing
    return (p @ vv).transpose(1, 2), lse


def reference(q, k, v, scale, keep_fn=None, score_fn=None, cu_q=None, cu_k=None):
    """Dense or, with ``cu_q`` / ``cu_k``, packed [T, H, D] (one dense reference per sequence,
    sequence-local indices, b = the sequence index). Returns (out, lse) like the kernels'."""
    if cu_q is None:
        return _dense_reference(q, k, v, scale, keep_fn, score_fn)
    outs, lses = [], []
    bounds = zip(cu_q.tolist(), cu_q[1:].tolist(), cu_k.tolist(), cu_k[1:].tolist())
    for seq, (q0, q1, k0, k1) in enumerate(bounds):
        keep = (
            None
            if keep_fn is None
            else functools.partial(lambda b, *a, f, s: f(torch.full_like(b, s), *a), f=keep_fn, s=seq)
        )
        score = None
        if score_fn is not None:
            score = functools.partial(
                lambda x, b, *a, f, s: f(x, torch.full_like(b, s), *a), f=score_fn, s=seq
            )
        out, lse = _dense_reference(q[None, q0:q1], k[None, k0:k1], v[None, k0:k1], scale, keep, score)
        outs.append(out[0])
        lses.append(lse[0])
    return torch.cat(outs, dim=0), torch.cat(lses, dim=1)


# ---------------------------------------------------------------- one case


def _randn(*shape, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen).to("cuda", dtype)


def _nan_like(t):
    return torch.full_like(t, float("nan"))


def _compare_grads(got, want, names):
    for name, g, r in zip(names, got, want):
        scale = max(r.abs().max().item(), 1.0)
        err = (g.float() - r.float()).abs().max().item()
        assert err <= GRAD_TOL * scale, f"{name}: max error {err:.3e} vs max |reference| {scale:.3e}"


def run_case(
    q,
    k,
    v,
    *,
    scale,
    mask=None,
    keep_fn=None,
    score_mod=None,
    score_fn=None,
    cu_q=None,
    cu_k=None,
    max_q=0,
    max_k=0,
    num_splits=1,
    dlse=False,
    rel=None,
    views=None,
):
    """Forward and backward of the Cell against the reference; ``mask`` is the context."""
    varlen = cu_q is not None
    kw = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max_q, max_seqlen_k=max_k) if varlen else {}
    out = _nan_like(q[..., :1].expand(*q.shape[:-1], v.shape[-1]).contiguous())
    lse_shape = (q.shape[1], q.shape[0]) if varlen else (q.shape[0], q.shape[2], q.shape[1])
    lse = torch.full(lse_shape, float("nan"), device="cuda")
    if views is not None:
        out = views(out)
    forward(q, k, v, out, lse, scale=scale, mask=mask, score_mod=score_mod, num_splits=num_splits, **kw)

    leaves = [t.detach().float().requires_grad_(True) for t in (q, k, v)]
    rel_leaf = None
    if rel is not None:
        rel_leaf = rel.detach().clone().requires_grad_(True)
        score_fn = score_fn(rel_leaf)
    ref_out, ref_lse = reference(*leaves, scale, keep_fn, score_fn, cu_q, cu_k)
    torch.testing.assert_close(out.float(), ref_out, atol=TOL, rtol=TOL)
    finite = torch.isfinite(ref_lse)
    torch.testing.assert_close(lse[finite], ref_lse[finite], atol=TOL, rtol=TOL)

    dout = _randn(*out.shape, dtype=q.dtype, seed=99)
    if views is not None:
        dout = views(dout.contiguous())
    w = _randn(*lse.shape, dtype=torch.float32, seed=98) if dlse else None
    dq, dk, dv = (_nan_like(t) for t in (q, k, v))
    if views is not None:
        dq, dk, dv = (views(t.contiguous()) for t in (dq, dk, dv))
    score_grad = None if rel is None else torch.full_like(rel, float("nan"))
    backward(
        dout, q, k, v, out, lse, dq, dk, dv,
        scale=scale, mask=mask, score_mod=score_mod, dlse=w, score_grad=score_grad, **kw,
    )  # fmt: skip
    loss = (ref_out * dout.float()).sum()
    if dlse:
        loss = loss + (ref_lse.nan_to_num(0.0, neginf=0.0) * w).sum()
    targets = leaves + ([rel_leaf] if rel is not None else [])
    want = torch.autograd.grad(loss, targets)
    got = [dq, dk, dv] + ([score_grad] if rel is not None else [])
    _compare_grads(got, want, ["dq", "dk", "dv", "drel"])
    return out, lse, (dq, dk, dv)


def _dense(B, Hq, Hk, Sq, Sk, D, Dv=None, dtype=torch.bfloat16, seed=0):
    return (
        _randn(B, Sq, Hq, D, dtype=dtype, seed=seed),
        _randn(B, Sk, Hk, D, dtype=dtype, seed=seed + 1),
        _randn(B, Sk, Hk, Dv or D, dtype=dtype, seed=seed + 2),
    )


def _cu(seqlens):
    return torch.tensor([0, *seqlens], device="cuda").cumsum(0).to(torch.int32)


def keep_causal(b, h, qi, ki):
    return qi >= ki


def keep_window(left, right):
    return lambda b, h, qi, ki: (qi - ki <= left) & (qi - ki >= -right)


# ---------------------------------------------------------------- dense masks and paths

MHA = (2, 4, 4, 256, 256, 64)
GQA = (1, 8, 2, 256, 256, 128)
MQA_RAGGED = (1, 4, 1, 300, 300, 128)
UNEQUAL = (1, 4, 4, 384, 640, 64)
UNEQUAL_REV = (2, 4, 2, 640, 384, 64)

MASKS = {
    "none": (None, None),
    "causal": (("causal",), keep_causal),
    "window64": (("sliding_window", 64, 0), keep_window(64, 0)),
    "window32x32": (("sliding_window", 32, 32), keep_window(32, 32)),
    "window0x0": (("sliding_window", 0, 0), keep_window(0, 0)),
    "window0x50": (("sliding_window", 0, 50), keep_window(0, 50)),
}
# equal lengths run the kernels' causal / local path; unequal ones the mask per element over block
# lists of 128
DENSE_CASES = [
    ("none", MHA),
    ("causal", GQA),
    ("causal", MQA_RAGGED),
    ("causal", UNEQUAL),
    ("causal", UNEQUAL_REV),
    ("window64", GQA),
    ("window64", UNEQUAL),
    ("window32x32", MHA),
    ("window32x32", UNEQUAL_REV),
    ("window0x0", MHA),
    ("window0x50", MQA_RAGGED),
    ("window0x50", UNEQUAL),
]


@pytest.mark.parametrize("name,shape", DENSE_CASES, ids=str)
def test_dense_masks(name, shape):
    B, Hq, Hk, Sq, Sk, D = shape
    q, k, v = _dense(B, Hq, Hk, Sq, Sk, D)
    spec, keep = MASKS[name]
    mask = None
    if spec is not None:
        mask = prepare(spec, batch=B, heads=Hq, seqlen_q=Sq, seqlen_k=Sk)
        assert (mask.lists is None) == (Sq == Sk)
    run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep)


def _doc_ids(doc_lengths):
    rows = [torch.repeat_interleave(torch.arange(len(ls)), torch.tensor(ls)) for ls in doc_lengths]
    return torch.stack(rows).to("cuda", torch.int32).contiguous()


@pytest.mark.parametrize(
    "doc_lengths,heads,D",
    [
        ([[100, 156], [40, 90, 126]], (4, 2), 64),
        ([[200, 250, 250], [333, 367]], (4, 4), 128),
        ([[1, 299], [300]], (8, 1), 128),
    ],
    ids=str,
)
def test_document_mask(doc_lengths, heads, D):
    doc = _doc_ids(doc_lengths)
    B, S = doc.shape
    q, k, v = _dense(B, heads[0], heads[1], S, S, D, seed=7)
    mask = prepare(("document", doc), batch=B, heads=heads[0], seqlen_q=S, seqlen_k=S)
    assert mask.lists is not None
    keep = lambda b, h, qi, ki: (doc[b, qi] == doc[b, ki]) & (qi >= ki)  # noqa: E731
    run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep)


@pytest.mark.parametrize("name", ["none", "causal", "window32x32"])
def test_fp16(name):
    for B, Hq, Hk, Sq, Sk, D in (MQA_RAGGED, UNEQUAL):
        q, k, v = _dense(B, Hq, Hk, Sq, Sk, D, dtype=torch.float16, seed=3)
        spec, keep = MASKS[name]
        mask = None if spec is None else prepare(spec, batch=B, heads=Hq, seqlen_q=Sq, seqlen_k=Sk)
        run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep)


# ---------------------------------------------------------------- head dims

HEAD_DIM_PAIRS = [(64, 64), (128, 128), (192, 128)]


@pytest.mark.parametrize("dqk,dv", HEAD_DIM_PAIRS, ids=str)
@pytest.mark.parametrize("path", ["none", "causal", "causal_blocks"])
def test_head_dims(dqk, dv, path):
    B, Hq, Hk, S = 1, 4, 2, 200
    Sk = 328 if path == "causal_blocks" else S
    q, k, v = _dense(B, Hq, Hk, S, Sk, dqk, dv, seed=11)
    mask, keep = None, None
    if path != "none":
        mask = prepare(("causal",), batch=B, heads=Hq, seqlen_q=S, seqlen_k=Sk)
        keep = keep_causal
    run_case(q, k, v, scale=dqk**-0.5, mask=mask, keep_fn=keep)


# ---------------------------------------------------------------- score mods, lse, split-KV


@pytest.mark.parametrize("mask_name", ["none", "causal"])
def test_softcap(mask_name):
    B, Hq, Hk, S, D = 2, 4, 4, 300, 128
    q, k, v = _dense(B, Hq, Hk, S, S, D, seed=4)
    cap = 2.0
    spec, keep = MASKS[mask_name]
    mask = None if spec is None else prepare(spec, batch=B, heads=Hq, seqlen_q=S, seqlen_k=S)
    run_case(
        q, k, v, scale=0.5, mask=mask, keep_fn=keep,
        score_mod=("softcap", cap), score_fn=lambda s, *_: cap * torch.tanh(s / cap),
    )  # fmt: skip


def test_lse_gradient():
    B, Hq, Hk, D = 2, 4, 2, 64
    for Sq, Sk in ((256, 256), (256, 384)):
        q, k, v = _dense(B, Hq, Hk, Sq, Sk, D, seed=5)
        mask = prepare(("causal",), batch=B, heads=Hq, seqlen_q=Sq, seqlen_k=Sk)
        run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep_causal, dlse=True)


@pytest.mark.parametrize("num_splits", [2, 8, 16])
@pytest.mark.parametrize("mask_name", ["none", "causal"])
def test_num_splits(num_splits, mask_name):
    B, Hq, Hk, Sq, Sk, D = 2, 8, 2, 4, 2048, 128
    if mask_name == "causal":
        Sq = Sk = 2048
    q, k, v = _dense(B, Hq, Hk, Sq, Sk, D, seed=6)
    spec, keep = MASKS[mask_name]
    mask = None if spec is None else prepare(spec, batch=B, heads=Hq, seqlen_q=Sq, seqlen_k=Sk)
    run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep, num_splits=num_splits)
    run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep, num_splits=num_splits, views=_strided)


# ---------------------------------------------------------------- varlen


VARLEN_CASES = [
    ("none", (256, 150, 106)),
    ("causal", (256,)),
    ("causal", (300, 212, 1)),
    ("window100", (256, 150, 106)),
    ("window100", (300, 212)),
]


@pytest.mark.parametrize("name,seqlens", VARLEN_CASES, ids=str)
def test_varlen(name, seqlens):
    cu = _cu(seqlens)
    T, Hq, Hk, D = cu[-1].item(), 8, 2, 128
    q, k, v = (_randn(T, h, D, dtype=torch.bfloat16, seed=s) for h, s in ((Hq, 1), (Hk, 2), (Hk, 3)))
    keep, mask = None, None
    if name != "none":
        spec = ("causal",) if name == "causal" else ("sliding_window", 100, 0)
        keep = keep_causal if name == "causal" else keep_window(100, 0)
        m = max(seqlens)
        mask = prepare(
            spec, batch=len(seqlens), heads=Hq, seqlen_q=m, seqlen_k=m, cu_seqlens_q=cu, cu_seqlens_k=cu
        )
    m = max(seqlens)
    run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep, cu_q=cu, cu_k=cu, max_q=m, max_k=m)


@pytest.mark.parametrize("name", ["causal", "window100"])
def test_varlen_other_key_lengths(name):
    """Separate cu_seqlens tensors: no causal / local path, the mask runs per element on every block."""
    seq_q, seq_k = (128, 256, 7), (256, 256, 300)
    cu_q, cu_k = _cu(seq_q), _cu(seq_k)
    Hq, D = 4, 64
    q = _randn(cu_q[-1].item(), Hq, D, dtype=torch.bfloat16, seed=1)
    k, v = (_randn(cu_k[-1].item(), Hq, D, dtype=torch.bfloat16, seed=s) for s in (2, 3))
    spec = ("causal",) if name == "causal" else ("sliding_window", 100, 0)
    keep = keep_causal if name == "causal" else keep_window(100, 0)
    mask = prepare(
        spec,
        batch=3,
        heads=Hq,
        seqlen_q=max(seq_q),
        seqlen_k=max(seq_k),
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
    )
    assert mask.mask_fly is not None and mask.lists is None
    run_case(
        q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep,
        cu_q=cu_q, cu_k=cu_k, max_q=max(seq_q), max_k=max(seq_k),
    )  # fmt: skip


def test_varlen_softcap():
    seqlens = (300, 129)
    cu = _cu(seqlens)
    T, Hq, Hk, D = cu[-1].item(), 4, 2, 64
    q, k, v = (_randn(T, h, D, dtype=torch.bfloat16, seed=s) for h, s in ((Hq, 1), (Hk, 2), (Hk, 3)))
    mask = prepare(
        ("causal",), batch=2, heads=Hq, seqlen_q=300, seqlen_k=300, cu_seqlens_q=cu, cu_seqlens_k=cu
    )
    run_case(
        q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep_causal, score_mod=("softcap", 20.0),
        score_fn=lambda s, *_: 20.0 * torch.tanh(s / 20.0), cu_q=cu, cu_k=cu, max_q=300, max_k=300,
    )  # fmt: skip


REL_BIAS_CASES = [
    ((16, 2), (256,), 48, None),
    ((16, 4), (256, 96), 48, 47),
    ((16, 2), (300, 106), 130, None),
    ((16, 4), (300, 212), 130, 199),
    ((8, 2), (300, 129, 64), 160, 100),
    ((8, 2), (300, 129, 64), 160, None),
]


@pytest.mark.parametrize("heads,seqlens,rel_extent,window_left", REL_BIAS_CASES, ids=str)
def test_rel_bias(heads, seqlens, rel_extent, window_left):
    Hq, Hk = heads
    cu = _cu(seqlens)
    T, D, m = cu[-1].item(), 128, max(seqlens)
    if (Hq, Hk, rel_extent) == (8, 2, 160):
        D = 64
    q, k, v = (_randn(T, h, D, dtype=torch.bfloat16, seed=s) for h, s in ((Hq, 4), (Hk, 5), (Hk, 6)))
    rel = _randn(T, Hq, rel_extent, dtype=torch.float32, seed=7) * 0.5
    spec = ("causal",) if window_left is None else ("sliding_window", window_left, 0)
    keep = keep_causal if window_left is None else keep_window(window_left, 0)
    mask = prepare(
        spec, batch=len(seqlens), heads=Hq, seqlen_q=m, seqlen_k=m, cu_seqlens_q=cu, cu_seqlens_k=cu
    )
    starts = cu[:-1].long()

    def score_fn(rel_leaf):
        def fn(s, b, h, qi, ki):
            row, hh, rd = torch.broadcast_tensors(starts[b] + qi, h, qi - ki)
            bias = rel_leaf[row.clamp(max=T - 1), hh, rd.clamp(0, rel_extent - 1)]
            return torch.where((rd >= 0) & (rd < rel_extent), s + bias, s)

        return fn

    run_case(
        q, k, v, scale=1.0 / D, mask=mask, keep_fn=keep, score_mod=("rel_bias", rel),
        score_fn=score_fn, cu_q=cu, cu_k=cu, max_q=m, max_k=m, rel=rel,
    )  # fmt: skip


def test_rel_bias_without_a_mask():
    """rel_bias and its gradient over every key (no mask): FlyDSL's hook in the backward without the
    causal / local path."""
    seqlens = (300, 129, 64)
    cu = _cu(seqlens)
    T, Hq, Hk, D, RE, m = cu[-1].item(), 8, 2, 64, 160, 300
    q, k, v = (_randn(T, h, D, dtype=torch.bfloat16, seed=s) for h, s in ((Hq, 41), (Hk, 42), (Hk, 43)))
    rel = _randn(T, Hq, RE, dtype=torch.float32, seed=44) * 0.5
    starts = cu[:-1].long()

    def score_fn(rel_leaf):
        def fn(s, b, h, qi, ki):
            row, hh, rd = torch.broadcast_tensors(starts[b] + qi, h, qi - ki)
            bias = rel_leaf[row.clamp(max=T - 1), hh, rd.clamp(0, RE - 1)]
            return torch.where((rd >= 0) & (rd < RE), s + bias, s)

        return fn

    run_case(
        q, k, v, scale=D**-0.5, score_mod=("rel_bias", rel), score_fn=score_fn,
        cu_q=cu, cu_k=cu, max_q=m, max_k=m, rel=rel,
    )  # fmt: skip


def test_rel_bias_without_its_gradient():
    seqlens = (256, 96)
    cu = _cu(seqlens)
    T, Hq, Hk, D, RE = 352, 8, 2, 128, 48
    q, k, v = (_randn(T, h, D, dtype=torch.bfloat16, seed=s) for h, s in ((Hq, 4), (Hk, 5), (Hk, 6)))
    rel = _randn(T, Hq, RE, dtype=torch.float32, seed=7) * 0.5
    mask = prepare(
        ("causal",), batch=2, heads=Hq, seqlen_q=256, seqlen_k=256, cu_seqlens_q=cu, cu_seqlens_k=cu
    )
    out = torch.empty(T, Hq, D, dtype=q.dtype, device="cuda")
    lse = torch.empty(Hq, T, device="cuda")
    kw = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=256, max_seqlen_k=256)
    forward(q, k, v, out, lse, scale=1 / 128, mask=mask, score_mod=("rel_bias", rel), **kw)
    dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
    backward(
        torch.ones_like(out),
        q,
        k,
        v,
        out,
        lse,
        dq,
        dk,
        dv,
        scale=1 / 128,
        mask=mask,
        score_mod=("rel_bias", rel),
        **kw,
    )
    assert all(torch.isfinite(t).all() for t in (out, dq, dk, dv))


def test_varlen_range_bounds():
    """The most sequences (64, of 1 to 255 tokens) and the longest one (16384 tokens)."""
    gen = torch.Generator().manual_seed(17)
    lengths = [int(x) for x in torch.randint(1, 256, (64,), generator=gen)]
    for seqlens, Hq, Hk, D in ((tuple(lengths), 4, 2, 64), ((16384,), 2, 1, 64)):
        cu = _cu(seqlens)
        T, m = cu[-1].item(), max(seqlens)
        q, k, v = (_randn(T, h, D, dtype=torch.bfloat16, seed=s) for h, s in ((Hq, 1), (Hk, 2), (Hk, 3)))
        mask = prepare(
            ("causal",),
            batch=len(seqlens),
            heads=Hq,
            seqlen_q=m,
            seqlen_k=m,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
        )
        run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep_causal, cu_q=cu, cu_k=cu, max_q=m, max_k=m)


def test_window_and_extent_bounds():
    """A window of the largest claimed extent on both sides, and relative-bias extents of 1 and 512."""
    B, Hq, Hk, Sq, Sk, D = MQA_RAGGED
    q, k, v = _dense(B, Hq, Hk, Sq, Sk, D, seed=21)
    mask = prepare(("sliding_window", 16384, 16384), batch=B, heads=Hq, seqlen_q=Sq, seqlen_k=Sk)
    run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep_window(16384, 16384))
    seqlens = (300, 129)
    cu = _cu(seqlens)
    T, m, Hq, Hk, D = cu[-1].item(), 300, 8, 2, 64
    q, k, v = (_randn(T, h, D, dtype=torch.bfloat16, seed=s) for h, s in ((Hq, 4), (Hk, 5), (Hk, 6)))
    mask = prepare(("causal",), batch=2, heads=Hq, seqlen_q=m, seqlen_k=m, cu_seqlens_q=cu, cu_seqlens_k=cu)
    starts = cu[:-1].long()
    for extent in (1, 512):
        rel = _randn(T, Hq, extent, dtype=torch.float32, seed=7) * 0.5

        def score_fn(rel_leaf, extent=extent):
            def fn(s, b, h, qi, ki):
                row, hh, rd = torch.broadcast_tensors(starts[b] + qi, h, qi - ki)
                bias = rel_leaf[row.clamp(max=T - 1), hh, rd.clamp(0, extent - 1)]
                return torch.where((rd >= 0) & (rd < extent), s + bias, s)

            return fn

        run_case(
            q, k, v, scale=1.0 / D, mask=mask, keep_fn=keep_causal, score_mod=("rel_bias", rel),
            score_fn=score_fn, cu_q=cu, cu_k=cu, max_q=m, max_k=m, rel=rel,
        )  # fmt: skip


# ---------------------------------------------------------------- layouts and range bounds


def _strided(t):
    """The same values in a [B, H, S, D] (or [H, T, D]) buffer, seen as the kernels' layout."""
    if t.dim() == 4:
        return t.transpose(1, 2).contiguous().transpose(1, 2)
    return t.transpose(0, 1).contiguous().transpose(0, 1)


@pytest.mark.parametrize("name", ["none", "causal", "window64"])
def test_transposed_views(name):
    B, Hq, Hk, D = 2, 4, 2, 64
    spec, keep = MASKS[name]
    for Sq, Sk in ((300, 300), (300, 428)):
        q, k, v = (_strided(t) for t in _dense(B, Hq, Hk, Sq, Sk, D, seed=12))
        assert not q.is_contiguous()
        mask = None if spec is None else prepare(spec, batch=B, heads=Hq, seqlen_q=Sq, seqlen_k=Sk)
        run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep, views=_strided)


@pytest.mark.parametrize(
    "shape,name",
    [
        ((64, 2, 2, 64, 64, 64), "causal"),  # the largest batch
        ((1, 128, 8, 128, 128, 64), "causal"),  # the most heads
        ((1, 128, 128, 64, 64, 64), "none"),
        ((1, 1, 1, 1, 1, 64), "none"),  # one query, one key
        ((2, 2, 1, 1, 1, 128), "causal"),
        ((1, 2, 2, 1, 777, 64), "none"),  # one query, many keys
        ((1, 2, 2, 777, 1, 64), "none"),  # many queries, one key
        ((1, 2, 2, 777, 1, 64), "causal"),
        ((1, 1, 1, 16384, 16384, 64), "causal"),  # the longest sequence
        ((1, 1, 1, 16384, 16384, 64), "window64"),
        ((1, 2, 1, 16384, 16384, 128), "none"),
        ((1, 1, 1, 16384, 16000, 64), "causal"),  # with block lists
    ],
    ids=str,
)
def test_range_bounds(shape, name):
    B, Hq, Hk, Sq, Sk, D = shape
    q, k, v = _dense(B, Hq, Hk, Sq, Sk, D, seed=13)
    spec, keep = MASKS[name]
    mask = None if spec is None else prepare(spec, batch=B, heads=Hq, seqlen_q=Sq, seqlen_k=Sk)
    run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep)


def test_backward_is_deterministic():
    B, Hq, Hk, D = 1, 8, 2, 128
    for Sq, Sk in ((512, 512), (512, 700)):
        q, k, v = _dense(B, Hq, Hk, Sq, Sk, D, seed=15)
        mask = prepare(("causal",), batch=B, heads=Hq, seqlen_q=Sq, seqlen_k=Sk)
        out = torch.empty(B, Sq, Hq, D, dtype=q.dtype, device="cuda")
        lse = torch.empty(B, Hq, Sq, device="cuda")
        forward(q, k, v, out, lse, scale=D**-0.5, mask=mask)
        dout = torch.randn_like(out)
        grads = []
        for _ in range(2):
            g = tuple(torch.empty_like(t) for t in (q, k, v))
            backward(dout, q, k, v, out, lse, *g, scale=D**-0.5, mask=mask)
            grads.append(g)
        assert all(torch.equal(a, b) for a, b in zip(*grads))


@pytest.mark.parametrize("what", ["k_batch", "q_batch", "kv_heads"])
def test_expanded_inputs(what):
    """Inputs with zero strides (expanded views), as main's kernels take them: read right, same results
    as the materialized tensors."""
    B, Hq, Hk, S, D = 2, 4, 4, 256, 64
    q, k, v = _dense(B, Hq, Hk, S, S, D, seed=31)
    if what == "k_batch":
        k = k[:1].expand(B, S, Hk, D)
    elif what == "q_batch":
        q = q[:1].expand(B, S, Hq, D)
    else:
        k, v = k[:, :, :1].expand(B, S, Hk, D), v[:, :, :1].expand(B, S, Hk, D)
    assert 0 in q.stride() + k.stride()
    mask = prepare(("causal",), batch=B, heads=Hq, seqlen_q=S, seqlen_k=S)
    run_case(q, k, v, scale=D**-0.5, mask=mask, keep_fn=keep_causal)


# ---------------------------------------------------------------- what the Cell refuses


def test_refuses_what_is_outside_the_claim():
    B, Hq, Hk, S, D = 1, 4, 2, 128, 64
    q, k, v = _dense(B, Hq, Hk, S, S, D)
    out = torch.full((B, S, Hq, D), 7.0, dtype=q.dtype, device="cuda")
    lse = torch.full((B, Hq, S), 7.0, device="cuda")
    causal = prepare(("causal",), batch=B, heads=Hq, seqlen_q=S, seqlen_k=S)
    k2, v2 = _dense(B, Hq, Hk, S, 2 * S, D)[1:]
    lists = prepare(("causal",), batch=B, heads=Hq, seqlen_q=S, seqlen_k=2 * S)
    other = prepare(("causal",), batch=B, heads=Hq, seqlen_q=2 * S, seqlen_k=2 * S)
    f32 = [t.float() for t in (q, k, v)]
    calls = {
        "fp32 inputs": (f32, dict()),
        "mixed dtypes": ((q, k.half(), v), dict()),
        "inputs on the CPU": ([t.cpu() for t in (q, k, v)], dict()),
        "q of another rank": ((q[0], k, v), dict()),
        "a k without a unit last stride": ((q, k.transpose(1, 3).contiguous().transpose(1, 3), v), dict()),
        "heads that do not divide": ((q[:, :, :3].contiguous(), k, v), dict()),
        "a head dim outside the claim": (
            (q[..., :48].contiguous(), k[..., :48].contiguous(), v[..., :48].contiguous()),
            dict(),
        ),
        "dv above dqk": ((q[..., :32].contiguous(), k[..., :32].contiguous(), v), dict()),
        "a sequence above 16384": (
            (
                q,
                torch.zeros(B, 16385, Hk, D, dtype=q.dtype, device="cuda"),
                torch.zeros(B, 16385, Hk, D, dtype=q.dtype, device="cuda"),
            ),
            dict(),
        ),
        "a mask of another shape": ((q, k, v), dict(mask=other)),
        "a mask that is not a context": ((q, k, v), dict(mask=("causal",))),
        "num_splits with block lists": ((q, k2, v2), dict(mask=lists, num_splits=2)),
        "num_splits above 16": ((q, k, v), dict(num_splits=17)),
        "num_splits of 0": ((q, k, v), dict(num_splits=0)),
        "an unknown score mod": ((q, k, v), dict(score_mod=("alibi", 1.0))),
        "a softcap of 0": ((q, k, v), dict(score_mod=("softcap", 0.0))),
        "rel_bias on a dense call": (
            (q, k, v),
            dict(score_mod=("rel_bias", torch.zeros(S, Hq, 8, device="cuda"))),
        ),
        "a scale of 0": ((q, k, v), dict(scale=0.0)),
        "varlen arguments on a dense call": ((q, k, v), dict(max_seqlen_q=S)),
    }
    for what, (tensors, kw) in calls.items():
        kw = {"scale": 0.125, "mask": causal, **kw}
        with pytest.raises(ValueError):
            forward(*tensors, out, lse, **kw)
            pytest.fail(f"accepted {what}")
    with pytest.raises(ValueError):
        forward(q, k, v, out[:, :-1], lse, scale=0.125)
    with pytest.raises(ValueError):  # an expanded output
        forward(q, k, v, out[:, :1].expand(B, S, Hq, D), lse, scale=0.125)
    with pytest.raises(ValueError):
        forward(q, k, v, out, lse.transpose(1, 2).contiguous().transpose(1, 2), scale=0.125)
    torch.cuda.synchronize()
    assert (out == 7.0).all() and (lse == 7.0).all(), "a refused call wrote its outputs"

    dq, dk, dv = (torch.full_like(t, 7.0) for t in (q, k, v))
    with pytest.raises(ValueError):
        backward(out, q, k, v, out, lse, dq[:, 1:], dk, dv, scale=0.125)
    with pytest.raises(ValueError):
        backward(out, q, k, v, out, lse, dq, dk, dv, scale=0.125, score_grad=torch.zeros(3, device="cuda"))
    with pytest.raises(ValueError):
        backward(out, q, k, v, out, lse, dq, dk, dv, scale=0.125, dlse=torch.zeros(3, device="cuda"))
    assert all((t == 7.0).all() for t in (dq, dk, dv))

    bad_masks = [
        ("alibi",),
        ("causal", 1),
        ("sliding_window", 10),
        ("sliding_window", -1, 0),
        ("document", torch.zeros(B, S, dtype=torch.int64, device="cuda")),
        ("document", torch.zeros(B, S + 1, dtype=torch.int32, device="cuda")),
    ]
    for bad in bad_masks:
        with pytest.raises(ValueError):
            prepare(bad, batch=B, heads=Hq, seqlen_q=S, seqlen_k=S)
    with pytest.raises(ValueError):
        prepare(("causal",), batch=B, heads=Hq, seqlen_q=S, seqlen_k=16385)
    with pytest.raises(ValueError):
        prepare(("causal",), batch=65, heads=Hq, seqlen_q=S, seqlen_k=S)
    cu = _cu((64, 64))
    with pytest.raises(ValueError):
        prepare(
            ("document", torch.zeros(2, 64, dtype=torch.int32, device="cuda")),
            batch=2,
            heads=Hq,
            seqlen_q=64,
            seqlen_k=64,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
        )
    with pytest.raises(ValueError):
        prepare(("causal",), batch=3, heads=Hq, seqlen_q=64, seqlen_k=64, cu_seqlens_q=cu, cu_seqlens_k=cu)
    ctx = prepare(("causal",), batch=2, heads=Hq, seqlen_q=64, seqlen_k=64, cu_seqlens_q=cu, cu_seqlens_k=cu)
    qv, kv, vv = (_randn(128, h, D, dtype=torch.bfloat16, seed=1) for h in (Hq, Hk, Hk))
    ov, lv = torch.empty(128, Hq, D, dtype=qv.dtype, device="cuda"), torch.empty(Hq, 128, device="cuda")
    kw = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=64, max_seqlen_k=64, scale=0.125, mask=ctx)
    for rel in (
        torch.zeros(128, Hq, 513, device="cuda"),
        torch.zeros(128, Hq, 8, device="cuda", dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError):
            forward(qv, kv, vv, ov, lv, score_mod=("rel_bias", rel), **kw)
    other_cu = cu.clone()
    with pytest.raises(ValueError):
        forward(qv, kv, vv, ov, lv, **{**kw, "cu_seqlens_q": other_cu, "cu_seqlens_k": other_cu})


def test_supports_agrees_with_the_kernel():
    """The declared shapes and supports() against the entry. (kernels.accepts() is not used: it
    turns down every call of a Cell without a layout, and this operator has none.)"""
    from primus_turbo import kernels

    cell = kernels.by_id(KERNEL_ID)
    supports = kernels.supports(cell)

    def accepted(shape, precision="bf16"):
        return cell.covers(shape) and supports(kernels.request(cell, shape, precision=precision))

    shape = dict(b=1, sq=128, sk=128, hq=4, hk=2, dqk=64, dv=64)
    assert accepted(shape) and accepted(shape, "fp16")
    assert accepted({**shape, "dqk": 192, "dv": 128})
    for refused in ({"hq": 3}, {"dqk": 48, "dv": 48}, {"dqk": 64, "dv": 128}, {"sq": 16385}, {"b": 65}):
        assert not accepted({**shape, **refused}), refused
    q, k, v = _dense(1, 3, 2, 128, 128, 64)
    with pytest.raises(ValueError):
        forward(q, k, v, torch.empty_like(q), torch.empty(1, 3, 128, device="cuda"), scale=0.125)
    q, k, v = _dense(1, 4, 2, 128, 128, 64, 128)
    with pytest.raises(ValueError):
        forward(
            q,
            k,
            v,
            torch.empty(1, 128, 4, 128, dtype=q.dtype, device="cuda"),
            torch.empty(1, 4, 128, device="cuda"),
            scale=0.125,
        )
