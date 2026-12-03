###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A toy language model for end-to-end zero-logprob tests of the RL attention.

Architecture: token embedding, then blocks with attention and MLP in parallel off one residual
stream (x += attn(norm_a(x)) + mlp(norm_m(x))), GQA attention with interleaved-pair rotary
embeddings, a tanh-GELU gated MLP, and a final norm + vocabulary projection. Weights are random.

Batch invariance outside attention is by construction: every reduction is a Triton kernel tiled over
rows in which an output depends on its own input row only, reduced in an order fixed at compile time
(projections with the RMS normalization fused in, the gated activation, the log-sum-exp over the
vocabulary); the rest are single elementwise operations (embedding lookup, residual adds, the rotary
turn in its own kernel).

``LMSampler`` generates greedily through the engine of rl_engine.py (one paged K/V store per layer,
pages shared; decode-only ticks replayed from whole-model graphs); ``lm_train_logprobs`` recomputes
the finished sequences in one packed forward with autograd enabled.
"""

import itertools
import random
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from primus_turbo.pytorch.ops.attention.rl_attention import create_block_mask, rl_flash_attn_varlen_func
from tests.pytorch.ops import rl_engine as E

# ------------------------------------------------------------------------------------------- kernels
# Tiled over (16 rows) x (columns); an output element depends on its own input row only, reduced in a
# K / vocabulary order fixed at compile time, so the result does not depend on how many rows a call has.

ROWS = 16


@triton.jit
def _tiled_proj(X, G, W, Y, M, K: tl.constexpr, N: tl.constexpr, NORM: tl.constexpr, BM: tl.constexpr,
                BN: tl.constexpr, BK: tl.constexpr):  # fmt: skip
    """Y = (rmsnorm(X) * G if NORM else X) @ W.T; the norm's sum of squares is a first pass over K."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    live = r < M
    if NORM:
        squares = tl.zeros([BM], dtype=tl.float32)
        for k0 in tl.static_range(0, K, BK):
            kk = k0 + tl.arange(0, BK)
            xt = tl.load(X + r[:, None] * K + kk[None, :], mask=live[:, None] & (kk[None, :] < K), other=0.0)
            squares += tl.sum(xt * xt, axis=1)
        scale = tl.rsqrt(squares / K + 1e-5)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in tl.static_range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        xt = tl.load(X + r[:, None] * K + kk[None, :], mask=live[:, None] & (kk[None, :] < K), other=0.0)
        if NORM:
            xt = xt * scale[:, None] * tl.load(G + kk, mask=kk < K, other=0.0)[None, :]
        wt = tl.load(W + c[None, :] * K + kk[:, None], mask=(c[None, :] < N) & (kk[:, None] < K), other=0.0)
        acc += tl.dot(xt, wt, input_precision="ieee")
    tl.store(Y + r[:, None] * N + c[None, :], acc, mask=live[:, None] & (c[None, :] < N))


@triton.jit
def _tiled_gelu_gate(U, Y, M, F: tl.constexpr, BM: tl.constexpr, BF: tl.constexpr):
    """Y = gelu_tanh(U[:, :F]) * U[:, F:]."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    f = tl.arange(0, BF)
    ok = (r[:, None] < M) & (f[None, :] < F)
    at = U + r[:, None] * (2 * F) + f[None, :]
    gate, value = tl.load(at, mask=ok, other=0.0), tl.load(at + F, mask=ok, other=0.0)
    cubic = 0.7978845608 * (gate + 0.044715 * gate * gate * gate)
    tl.store(Y + r[:, None] * F + f[None, :], gate * tl.sigmoid(2.0 * cubic) * value, mask=ok)


@triton.jit
def _tiled_rotary(QK, POS, M, STRIDE: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr, BM: tl.constexpr):
    """In place: pairs (2i, 2i + 1) of the first HEADS heads turned by pos * 10000 ** (-2i / D)."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    i = tl.arange(0, D // 2)
    live = r < M
    turn = tl.load(POS + r, mask=live, other=0).to(tl.float32)[:, None] * tl.exp(i.to(tl.float32) * (-18.420680743952367 / D))[None, :]
    cs, sn = tl.cos(turn), tl.sin(turn)
    for h in tl.static_range(HEADS):
        even = QK + r[:, None] * STRIDE + h * D + 2 * i[None, :]
        a = tl.load(even, mask=live[:, None], other=0.0)
        b = tl.load(even + 1, mask=live[:, None], other=0.0)
        tl.store(even, a * cs - b * sn, mask=live[:, None])
        tl.store(even + 1, b * cs + a * sn, mask=live[:, None])


@triton.jit
def _tiled_vocab_stats(L, T, LP, TOP_LP, TOP, M, V: tl.constexpr, BM: tl.constexpr, BV: tl.constexpr):
    """Per row: logprob of T, the argmax (first of ties) and its logprob. Pass 1 finds the max and its
    index tile by tile, pass 2 sums exp(x - max)."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    live = r < M
    top = tl.full([BM], -float("inf"), dtype=tl.float32)
    where = tl.zeros([BM], dtype=tl.int32)
    for v0 in tl.static_range(0, V, BV):
        vv = v0 + tl.arange(0, BV)
        x = tl.load(L + r[:, None] * V + vv[None, :], mask=live[:, None] & (vv[None, :] < V), other=-float("inf"))
        tile_top = tl.max(x, axis=1)
        better = tile_top > top
        where = tl.where(better, tl.argmax(x, axis=1) + v0, where)
        top = tl.where(better, tile_top, top)
    mass = tl.zeros([BM], dtype=tl.float32)
    for v0 in tl.static_range(0, V, BV):
        vv = v0 + tl.arange(0, BV)
        x = tl.load(L + r[:, None] * V + vv[None, :], mask=live[:, None] & (vv[None, :] < V), other=-float("inf"))
        mass += tl.sum(tl.exp(x - top[:, None]), axis=1)
    log_z = top + tl.log(mass)
    picked = tl.load(L + r * V + tl.load(T + r, mask=live, other=0), mask=live, other=0.0)
    tl.store(LP + r, picked - log_z, mask=live)
    tl.store(TOP_LP + r, top - log_z, mask=live)
    tl.store(TOP + r, where, mask=live)


def proj(x, w, gain=None):
    m, k = x.shape
    n = w.shape[0]
    y = torch.empty(m, n, device=x.device, dtype=torch.float32)
    if m:
        grid = (triton.cdiv(m, ROWS), triton.cdiv(n, 64))
        _tiled_proj[grid](x, gain if gain is not None else x, w, y, m, K=k, N=n, NORM=gain is not None, BM=ROWS,
                          BN=64, BK=32)  # fmt: skip
    return y


def gated_gelu(u):
    m, f = u.shape[0], u.shape[1] // 2
    y = torch.empty(m, f, device=u.device, dtype=torch.float32)
    if m:
        _tiled_gelu_gate[(triton.cdiv(m, ROWS),)](u, y, m, F=f, BM=ROWS, BF=triton.next_power_of_2(f))
    return y


def rotate_(qkv, positions, heads, d):
    m = qkv.shape[0]
    if m:
        _tiled_rotary[(triton.cdiv(m, ROWS),)](qkv, positions, m, STRIDE=qkv.shape[1], HEADS=heads, D=d, BM=ROWS)
    return qkv


def vocab_logprobs(logits, targets):
    """(logprob of each row's target, argmax, argmax logprob)."""
    m, v = logits.shape
    lp, top_lp = (torch.empty(m, device=logits.device, dtype=torch.float32) for _ in range(2))
    top = torch.empty(m, device=logits.device, dtype=torch.int32)
    if m:
        _tiled_vocab_stats[(triton.cdiv(m, ROWS),)](logits, targets, lp, top_lp, top, m, V=v, BM=ROWS, BV=128)
    return lp, top, top_lp


# ------------------------------------------------------------------------------------------- model


@dataclass
class LMConfig:
    hq: int
    hkv: int
    head_dim: int
    windows: tuple  # per block: window in keys counting the query's own, or None
    sinks: bool
    vocab: int = 500
    width: int = 192
    ffn: int = 384


class ToyLM:
    def __init__(self, cfg: LMConfig, seed: int = 0):
        self.cfg = c = cfg
        g = torch.Generator(device=E.DEV).manual_seed(seed + 1000)

        def param(*shape, std, shift=0.0):
            return (torch.randn(*shape, device=E.DEV, generator=g) * std + shift).requires_grad_()

        qkv_out = (c.hq + 2 * c.hkv) * c.head_dim
        self.embed = param(c.vocab, c.width, std=0.8)
        self.blocks = [
            dict(
                g_attn=param(c.width, std=0.05, shift=1.0),
                g_mlp=param(c.width, std=0.05, shift=1.0),
                w_qkv=param(qkv_out, c.width, std=1.6 / c.width**0.5),
                w_out=param(c.width, c.hq * c.head_dim, std=0.7 / (c.hq * c.head_dim) ** 0.5),
                w_up=param(2 * c.ffn, c.width, std=1.0 / c.width**0.5),
                w_down=param(c.width, c.ffn, std=0.7 / c.ffn**0.5),
                sinks=param(c.hq, std=1.3) if c.sinks else None,
                window_left=(w - 1) if w else -1,
            )
            for w in c.windows
        ]
        self.g_final = param(c.width, std=0.05, shift=1.0)
        self.w_vocab = param(c.vocab, c.width, std=2.5 / c.width**0.5)

    def logits(self, tokens, positions, attend):
        """``attend(block, q, k, v)`` gets bf16 q / k / v (views of one fused buffer) and returns the
        attention output [n, Hq, D]."""
        c = self.cfg
        x = self.embed[tokens]
        for b, blk in enumerate(self.blocks):
            qkv = proj(x, blk["w_qkv"], blk["g_attn"])
            rotate_(qkv, positions, c.hq + c.hkv, c.head_dim)
            fused = qkv.view(-1, c.hq + 2 * c.hkv, c.head_dim).bfloat16()
            q, k, v = fused.split([c.hq, c.hkv, c.hkv], dim=1)
            attn = proj(attend(b, q, k, v).float().flatten(1), blk["w_out"])
            mlp = proj(gated_gelu(proj(x, blk["w_up"], blk["g_mlp"])), blk["w_down"])
            x = x + attn
            x = x + mlp
        return proj(x, self.w_vocab, self.g_final)


# ------------------------------------------------------------------------------------------- sampler


class LMSampler:
    """Greedy generation through the engine: one KVPool allocates pages for every block (the other
    blocks' K / V live in same-shaped stores), eager calls for ticks with prefill, whole-model graphs
    for decode-only ticks."""

    def __init__(self, model: ToyLM, backend: str, page: int, *, mask=None, graphs=True, decode_options=None):
        self.model, self.backend, self.page, self.mask, self.graphs = model, backend, page, mask, graphs
        self.decode_options = decode_options
        self.width = E.MAX_LEN // page
        self.bank = None

    def _meta(self, size, tokens):
        z = dict(device=E.DEV)
        return dict(
            tok=torch.zeros(tokens, dtype=torch.int64, **z), pos=torch.zeros(tokens, dtype=torch.int64, **z),
            tgt=torch.zeros(tokens, dtype=torch.int32, **z), page=torch.full((tokens,), self.pool.dummy_page, **z),
            off=torch.zeros(tokens, dtype=torch.int64, **z), cu=torch.arange(size + 1, dtype=torch.int32, **z),
            lens=torch.ones(size, dtype=torch.int32, **z), lo=torch.zeros(tokens, dtype=torch.int32, **z),
            hi=torch.zeros(tokens, dtype=torch.int32, **z),
            table=torch.full((size, self.width), self.pool.dummy_page, dtype=torch.int32, **z),
        )  # fmt: skip

    def _step(self, m, max_q, max_k):
        c = self.model.cfg
        extra = self.decode_options if (self.decode_options and max_q == 1) else {}

        def attend(b, q, k, v):
            kc, vc = self.stores[b]
            kc[m["page"], m["off"]] = k
            vc[m["page"], m["off"]] = v
            mask = create_block_mask(m["lo"], m["hi"], cu_seqlens_q=m["cu"], seq_lens=m["lens"]) if self.mask else None
            out = torch.empty(q.shape[0], c.hq, c.head_dim, device=E.DEV, dtype=torch.bfloat16)
            E.rl_paged_attention_func(
                q, kc, vc, m["cu"], m["lens"], m["table"], max_q, max_k, c.head_dim**-0.5,
                window_left=self.model.blocks[b]["window_left"], block_mask=mask, sinks=self.model.blocks[b]["sinks"],
                kernel_options={"BACKEND": self.backend, **extra}, out=out,
            )  # fmt: skip
            return out

        return vocab_logprobs(self.model.logits(m["tok"], m["pos"], attend), m["tgt"])

    def _load(self, m, rows, seqs, pad_size=None):
        """Write one tick's metadata into ``m``; ``pad_size`` pads a decode tick to a graph size."""
        n = sum(b - a for _, a, b in rows)
        size = pad_size or len(rows)
        tok, pos, tgt, pages, offs, lo, hi = [], [], [], [], [], [], []
        for sid, a, b in rows:
            p, o = self.pool.slots(sid, a, b)
            pages += p.tolist()
            offs += o.tolist()
            tok += seqs[sid][a:b]
            pos += range(a, b)
            tgt += [seqs[sid][i + 1] if i + 1 < len(seqs[sid]) else 0 for i in range(a, b)]
            if self.mask:
                lo += self.corpus.lo[sid][a:b].tolist()
                hi += self.corpus.hi[sid][a:b].tolist()
        rest = (pad_size or n) - n if pad_size else 0
        m["tok"][: n + rest] = torch.tensor(tok + [0] * rest)
        m["pos"][: n + rest] = torch.tensor(pos + [0] * rest)
        m["tgt"][: n + rest] = torch.tensor(tgt + [0] * rest, dtype=torch.int32)
        m["page"][: n + rest] = torch.tensor(pages + [self.pool.dummy_page] * rest)
        m["off"][: n + rest] = torch.tensor(offs + [0] * rest)
        m["cu"][:] = torch.tensor([0, *itertools.accumulate(b - a for _, a, b in rows), *([n] * (size - len(rows)))],
                                  dtype=torch.int32)  # fmt: skip
        m["lens"][:] = torch.tensor([b for _, _, b in rows] + [0] * (size - len(rows)), dtype=torch.int32)
        m["table"][: len(rows)] = self.pool.table([sid for sid, _, _ in rows], self.width)
        m["table"][len(rows) :] = -1
        if self.mask:
            m["lo"][: n + rest] = torch.tensor(lo + [0] * rest, dtype=torch.int32)
            m["hi"][: n + rest] = torch.tensor(hi + [0] * rest, dtype=torch.int32)

    def generate(self, prompt_lens, gen_lens, arrivals, budget, *, seed=0):
        """Returns (token lists, logprob lists, kind lists): position p holds the logprob of token
        p + 1 and the kind of call that produced it."""
        c = self.model.cfg
        reqs = E.requests(prompt_lens, gen_lens, arrivals)
        self.corpus = E.Corpus(reqs, (c.hq, c.hkv, c.head_dim), mask=self.mask, seed=seed)
        rng = random.Random(seed + 61)
        seqs = {r.sid: [rng.randrange(c.vocab) for _ in range(r.prompt_len)] for r in reqs}
        self.pool = E.KVPool(E.KVPool.pages_needed(reqs, self.page), self.page, c.hkv, c.head_dim, seed=seed)
        self.stores = [(self.pool.k, self.pool.v)] + [
            (torch.empty_like(self.pool.k).uniform_(-9, 9), torch.empty_like(self.pool.v).uniform_(-9, 9))
            for _ in c.windows[1:]
        ]
        ticks = E.Scheduler(self.corpus, budget, random.Random(seed + 3)).ticks()
        logprob = {r.sid: [None] * (r.length - 1) for r in reqs}
        kind = {r.sid: [None] * (r.length - 1) for r in reqs}
        prompts = {r.sid: r.prompt_len for r in reqs}
        lengths = {r.sid: r.length for r in reqs}
        with torch.inference_mode():
            decodes = [t for t in ticks if t.decode_only]
            if self.graphs and decodes:
                self.bank = E.GraphBank(lambda s: self._meta(s, s), lambda m: self._step(m, 1, E.MAX_LEN),
                                        max(len(t.rows) for t in decodes))  # fmt: skip
            for tick in ticks:
                n = tick.tokens
                if self.bank is not None and tick.decode_only:
                    _, (lp, top, top_lp) = self.bank.run(len(tick.rows), lambda m, s: self._load(m, tick.rows, seqs, s))
                    how = E.KIND_GRAPH
                else:
                    m = self._meta(len(tick.rows), n)
                    self._load(m, tick.rows, seqs)
                    lp, top, top_lp = self._step(m, max(b - a for _, a, b in tick.rows), max(b for _, _, b in tick.rows))
                    how = None
                lp, top, top_lp = lp[:n].tolist(), top[:n].tolist(), top_lp[:n].tolist()
                spots = [(sid, p) for sid, a, b in tick.rows for p in range(a, b)]
                for (sid, p), known, nxt, nxt_lp in zip(spots, lp, top, top_lp):
                    if p + 1 >= lengths[sid]:
                        continue  # the last position predicts nothing kept
                    generated = p + 1 == len(seqs[sid])
                    if generated:
                        seqs[sid].append(nxt)
                    logprob[sid][p] = nxt_lp if generated else known
                    kind[sid][p] = how or (E.KIND_PREFILL if p < prompts[sid] else E.KIND_EAGER)
        return seqs, logprob, kind


def lm_train_logprobs(model: ToyLM, backend: str, seqs: dict, corpus=None, *, seed=0, filler_len=151):
    """Recompute every sequence in one packed forward (random order, a filler document), autograd on,
    per-token visibility in global key indices with each block's window folded in."""
    c = model.cfg
    rng = random.Random(seed + 13)
    order = list(seqs)
    rng.shuffle(order)
    order.insert(rng.randrange(len(order) + 1), None)
    docs = [[rng.randrange(c.vocab) for _ in range(filler_len)] if s is None else seqs[s] for s in order]
    starts = [0, *itertools.accumulate(len(d) for d in docs)]
    tokens = torch.tensor([t for d in docs for t in d], device=E.DEV)
    positions = torch.cat([torch.arange(len(d), device=E.DEV) for d in docs])
    lo = torch.empty(starts[-1], dtype=torch.int32, device=E.DEV)
    hi = torch.empty_like(lo)
    for s, a, b in zip(order, starts[:-1], starts[1:]):
        if corpus is not None and s is not None and s in corpus.lo:
            lo[a:b], hi[a:b] = corpus.lo[s][: b - a] + a, corpus.hi[s][: b - a] + a
        else:
            lo[a:b] = a
            hi[a:b] = torch.arange(a, b, dtype=torch.int32, device=E.DEV)
    cu = torch.tensor(starts, dtype=torch.int32, device=E.DEV)
    longest = max(len(d) for d in docs)

    def attend(b, q, k, v):
        return rl_flash_attn_varlen_func(
            q, k, v, cu, cu, longest, longest, c.head_dim**-0.5,
            block_mask=create_block_mask(lo, hi, window_left=model.blocks[b]["window_left"]), sinks=model.blocks[b]["sinks"],
            kernel_options={"BACKEND": backend},
        )  # fmt: skip

    with torch.enable_grad():
        logits = model.logits(tokens, positions, attend)
    targets = torch.roll(tokens, -1).to(torch.int32)
    lp = vocab_logprobs(logits.detach(), targets)[0].tolist()
    return {s: lp[a : b - 1] for s, a, b in zip(order, starts[:-1], starts[1:]) if s is not None}
