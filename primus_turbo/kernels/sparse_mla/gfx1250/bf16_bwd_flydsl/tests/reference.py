###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The inputs and the fp32 reference of the tests: DeepSeek-V4 single-latent sparse MLA in plain torch.

``build`` makes the inputs of main's tests (tests/pytorch/ops/test_attention.py, ``_build_sparse_mla``): per token
a 128-row sliding window over the token's own latent rows, and for a compressed layer (cr > 0) a pool of rows after
them, random (cr 4, the indexer's top-k) or causal blocks (cr 128); top-k padded with -1 to a multiple of 64, the
64 rope columns of q and kv zero. ``reference`` computes from the definitions in fp32, in chunks of tokens, and
shares no code with any kernel.
"""

import torch

D, DQK, W = 512, 576, 128


def build(cr, heads, seqlen, pool=0, topk_pool=0, seed=0):
    """(q, kv, topk_indices, sink, grad_out) of main's tests."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev, dt = "cuda", torch.bfloat16
    latent = torch.randn(seqlen, D, generator=gen, device=dev, dtype=dt)
    q = torch.randn(seqlen, heads, D, generator=gen, device=dev, dtype=dt)
    q = torch.cat([q, torch.zeros(seqlen, heads, DQK - D, device=dev, dtype=dt)], -1)
    sink = torch.randn(heads, generator=gen, device=dev, dtype=torch.float32) * 0.1
    grad_out = torch.randn(seqlen, heads, D, generator=gen, device=dev, dtype=dt)
    tok = torch.arange(seqlen, device=dev).view(seqlen, 1)
    win = tok - W + 1 + torch.arange(W, device=dev).view(1, W)
    win = torch.where(win >= 0, win, torch.full_like(win, -1))
    if cr == 0:
        kv = latent.unsqueeze(1)
        topk = win
    else:
        p = torch.randn(pool, D, generator=gen, device=dev, dtype=dt)
        kv = torch.cat([latent, p], 0).unsqueeze(1)
        if cr == 4:
            pool_topk = seqlen + torch.randint(0, pool, (seqlen, topk_pool), generator=gen, device=dev)
        else:
            ps = torch.arange(pool, device=dev).view(1, pool)
            visible = ((ps + 1) * cr - 1) <= tok
            pool_topk = torch.where(visible, seqlen + ps, torch.full_like(ps.expand(seqlen, pool), -1))
        topk = torch.cat([win, pool_topk], 1)
    pad = ((topk.shape[1] + 63) // 64) * 64 - topk.shape[1]
    if pad > 0:
        topk = torch.cat([topk, torch.full((seqlen, pad), -1, device=dev, dtype=topk.dtype)], 1)
    kv = torch.cat([kv, torch.zeros(kv.shape[0], 1, DQK - D, device=dev, dtype=dt)], -1)
    return q.contiguous(), kv.contiguous(), topk.to(torch.int32).contiguous(), sink, grad_out


def variant(name, cr, seqlen):
    """(heads, pool, topk_pool) of main's variants: flash (64 heads, index top-k 512), pro (128 heads, 1024)."""
    heads, cap = {"flash": (64, 512), "pro": (128, 1024)}[name]
    if cr == 0:
        return heads, 0, 0
    pool = max(seqlen // cr, 1)
    return heads, pool, (min(cap, pool) if cr == 4 else 0)


def random_case(tokens, heads, kv_rows, topk, seed=0, invalid=0.25):
    """Arbitrary indices: any kv row, repeats allowed, a share of -1 slots (every row keeps at least one row)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev, dt = "cuda", torch.bfloat16
    q = torch.randn(tokens, heads, D, generator=gen, device=dev, dtype=dt)
    q = torch.cat([q, torch.zeros(tokens, heads, DQK - D, device=dev, dtype=dt)], -1).contiguous()
    kv = torch.randn(kv_rows, 1, D, generator=gen, device=dev, dtype=dt)
    kv = torch.cat([kv, torch.zeros(kv_rows, 1, DQK - D, device=dev, dtype=dt)], -1).contiguous()
    idx = torch.randint(0, kv_rows, (tokens, topk), generator=gen, device=dev)
    drop = torch.rand(tokens, topk, generator=gen, device=dev) < invalid
    drop[:, 0] = False
    topk_indices = torch.where(drop, torch.full_like(idx, -1), idx).to(torch.int32).contiguous()
    sink = torch.randn(heads, generator=gen, device=dev, dtype=torch.float32) * 0.1
    grad_out = torch.randn(tokens, heads, D, generator=gen, device=dev, dtype=dt)
    return q, kv, topk_indices, sink, grad_out


def packed(topk_indices, seqlen):
    """Two sequences packed in one: window slots before the start of a token's sequence become -1."""
    start = (torch.arange(seqlen, device="cuda") // (seqlen // 2) * (seqlen // 2)).view(seqlen, 1)
    win = topk_indices[:, :W]
    win = torch.where(win >= start, win, torch.full_like(win, -1))
    return torch.cat([win, topk_indices[:, W:]], 1).contiguous()


def reference(q, kv, topk_indices, sink, scale, do=None, o=None, chunk=256):
    """fp32 (o, lse) or, with ``do``, (o, lse, dq, dkv, dsink): softmax over the named rows (and the sink) of
    q[..., :512] . kv[..., :512] * scale; K == V == kv[..., :512]; dq and dkv are 0 in the last 64 columns. The
    gradients take delta = rowsum(o * do) from ``o`` when it is given (the o a backward kernel is handed: with a
    sink, or rows that repeat one kv row, dS is a small difference and the rounding of o in it matters)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    T, H, dqk = q.shape
    kvf = kv.reshape(kv.shape[0], -1)[:, :D].float()
    out = torch.empty(T, H, D, device=q.device)
    lse = torch.empty(T, H, device=q.device)
    grads = do is not None
    if grads:
        dq = torch.zeros(T, H, dqk, device=q.device)
        dkv = torch.zeros(kv.shape[0], dqk, device=q.device)
        dsink = torch.zeros(H, device=q.device, dtype=torch.float64)
    for t0 in range(0, T, chunk):
        t1 = min(T, t0 + chunk)
        idx = topk_indices[t0:t1].long()
        valid = idx >= 0
        g = kvf[idx.clamp(min=0)]  # [c, K, D]
        qc = q[t0:t1, :, :D].float()
        s = torch.einsum("chd,ckd->chk", qc, g) * scale
        s = s.masked_fill(~valid[:, None, :], float("-inf"))
        if sink is not None:
            l = torch.logsumexp(torch.cat([s, sink.float().view(1, H, 1).expand(t1 - t0, H, 1)], -1), -1)
        else:
            l = torch.logsumexp(s, -1)
        p = torch.exp(s - l[..., None])
        oc = torch.einsum("chk,ckd->chd", p, g)
        out[t0:t1], lse[t0:t1] = oc, l
        if grads:
            dof = do[t0:t1].float()
            delta = (dof * (oc if o is None else o[t0:t1].float())).sum(-1)
            ds = p * (torch.einsum("chd,ckd->chk", dof, g) - delta[..., None])
            dq[t0:t1, :, :D] = torch.einsum("chk,ckd->chd", ds, g) * scale
            contrib = torch.einsum("chk,chd->ckd", ds, qc) * scale + torch.einsum("chk,chd->ckd", p, dof)
            contrib = contrib * valid[..., None]
            dkv[:, :D].index_add_(0, idx.clamp(min=0).reshape(-1), contrib.reshape(-1, D))
            if sink is not None:
                dsink -= (torch.exp(sink.float().view(1, H) - l) * delta).sum(0).double()
    if not grads:
        return out, lse
    return out, lse, dq, dkv.view(kv.shape), (dsink.float() if sink is not None else None)


def snr(ref, out):
    """10 log10(|ref|^2 / |ref - out|^2) in dB, in float64."""
    ref, out = ref.double(), out.double()
    return (10 * torch.log10(ref.pow(2).sum() / ((ref - out).pow(2).sum() + 1e-30))).item()
