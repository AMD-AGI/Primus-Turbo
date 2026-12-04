###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""RL attention benchmark (single GPU): the batch-invariant kernel on rollout and training shapes.

Phases, all with bf16 / fp16 and real model head shapes (heads sharded by --tp-size):
  - decode  : paged KV cache, one query token per sequence, batch x context sweep. Reports time and
              KV bandwidth. Baseline: aiter unified_attention (the Triton kernel SGLang / vLLM use).
  - decode-graph : decode replayed from one HIP graph captured with max_seqlen_k = --graph-max-ctx
              (a serving engine's max model length), against a graph at max_seqlen_k = ctx; checks
              the bits match. Not in the default phases.
  - prefill : paged KV cache, a chunk of query tokens on top of existing context. Same baseline.
  - train   : packed varlen sequences, forward and forward + backward. Reports time and TFLOPS.
              Baseline: Turbo's default flash_attn_varlen_func backend (not batch invariant).

The RL kernel runs on each backend in --backend (TRITON, FLYDSL; columns prefixed triton / flydsl)
three ways: built-in causal, the same causal mask written as visibility intervals ("+mask", the
overhead of create_block_mask), and an image-span mask ("+image", a bidirectional span inside a
causal sequence; train only, models without a sliding window). The paged cache uses 64-key pages,
which both backends take. The two backends give different bits; every bitwise check stays within one. Sliding-window models pass their window.

With --check, each case also verifies accuracy against the baseline (SNR) and, for decode and
prefill, that the rollout result equals a training forward of the same tokens bitwise.

Timing (--timing): "warm" (default) times one call on one cache with triton.testing.do_bench, so
small decodes run mostly from on-die caches. "cold" times decode / prefill the way a serving
engine sees them: K and V in one buffer of at least 4 GiB with shuffled pages, block tables
--max-model-len keys wide, and one HIP graph replaying one call per disjoint set of pages, so each
replay reads at least 1 GiB of K/V; the median of 30 replays after 5 warm-ups, divided by the calls
per replay. --graph-safe adds a column per backend with max_seqlen_k = --max-model-len (what a
decode graph captured once passes). --model takes "name-tpN" for one GPU's heads under tensor
parallelism N (e.g. llama3-8b-tp4), or a custom shape hqH-hkvK-dD[-wW][-sinks][-tpN] (e.g.
hq48-hkv8-d128, hq64-hkv4-d64-w128-sinks), --pages the page sizes (64 and 128 both work on both backends).

--suite sets every default to the serving-oriented grid, powers of two plus points in between:
per-GPU shapes (llama3-8b at TP 4 and 2, qwen3-32b at TP 4, gpt-oss-120b at TP 8 and 2) then the
whole models; decode B 1 / 4 / 16 / 24 / 64 / 96 / 256 x 4096 / 10000 / 32768 keys, exact and
graph-safe; prefill chunks of 2048 / 5000 / 8192 queries ending at 8192 / 20000 / 32768 keys;
training packs of about 32K tokens (one document, 4x8192, 6x5461, 16x2048, 40x819, 64x512 and a
mixed pack); pages 64 and 128; cold timing.

    python benchmark/ops/training/bench_rl_attention.py [--phase decode prefill train]
        [--model llama3-8b gpt-oss-120b] [--backend TRITON FLYDSL] [--tp-size N] [--check] [-o out.csv]
        [--decode-batch 1 8 32 --decode-ctx 131072 262144 524288]
    python benchmark/ops/training/bench_rl_attention.py --phase decode-graph [--graph-max-ctx 131072]
    python benchmark/ops/training/bench_rl_attention.py --suite [--backend FLYDSL] [--model llama3-8b-tp4]
"""

import argparse
import re
import statistics
from datetime import datetime

import pandas as pd
import torch
import triton
from tabulate import tabulate

from primus_turbo.pytorch.ops.attention import (
    flash_attn_varlen_func,
    rl_flash_attn_varlen_func,
    rl_paged_attention_func,
)
from primus_turbo.pytorch.ops.attention.rl_attention import create_block_mask

MODELS = {
    # https://huggingface.co/meta-llama/Llama-3.1-8B
    "llama3-8b": {"num_q_heads": 32, "num_kv_heads": 8, "head_dim": 128, "window": -1, "sinks": False},
    # https://huggingface.co/Qwen/Qwen3-32B
    "qwen3-32b": {"num_q_heads": 64, "num_kv_heads": 8, "head_dim": 128, "window": -1, "sinks": False},
    # https://huggingface.co/openai/gpt-oss-120b  (sliding-window layers: window 128, attention sinks)
    "gpt-oss-120b": {"num_q_heads": 64, "num_kv_heads": 8, "head_dim": 64, "window": 128, "sinks": True},
    # gpt-oss-120b's full-attention layers (alternating with the window-128 ones): no window, sinks
    "gpt-oss-120b-full": {"num_q_heads": 64, "num_kv_heads": 8, "head_dim": 64, "window": -1, "sinks": True},
}

DECODE_CASES = [(1, 4096), (8, 4096), (64, 4096), (256, 2048), (1, 32768), (8, 32768), (32, 32768)]
# Real rollout decode shapes: batch 64-256 per GPU, context 4k-32k.
DECODE_CASES += [(b, c) for c in (4096, 16384, 32768) for b in (64, 128, 256) if (b, c) not in DECODE_CASES]
PREFILL_CASES = [(1, 4096, 512), (4, 4096, 512), (1, 16384, 2048), (8, 2048, 2048)]  # (batch, ctx, q_len)
TRAIN_PACKS = {"8x4096": [4096] * 8, "4x8192": [8192] * 4, "2x16384": [16384] * 2}  # document lengths
BLOCK_SIZE = 64

# --suite: one GPU's heads under tensor parallelism first (fewer heads per call, where rollout gaps
# show), then the whole models.
SUITE_MODELS = [
    "llama3-8b-tp4", "llama3-8b-tp2", "qwen3-32b-tp4", "gpt-oss-120b-tp8", "gpt-oss-120b-tp2",
    "llama3-8b", "qwen3-32b", "gpt-oss-120b",
]  # fmt: skip
# Powers of two plus points in between: batches that are not powers of two (padded decode graph
# sizes, uneven program counts) and contexts that are not page or segment multiples (partial last
# page and segment).
SUITE_DECODE = [(b, c) for b in (1, 4, 16, 24, 64, 96, 256) for c in (4096, 10000, 32768)]
SUITE_PREFILL = [(1, c, n) for n in (2048, 5000, 8192) for c in (8192, 20000, 32768)]  # chunk n ending at c
SUITE_TRAIN = {  # 32K-token packs (the uneven ones a few tokens short)
    "1x32768": [32768],
    "4x8192": [8192] * 4,
    "6x5461": [5461] * 6,
    "16x2048": [2048] * 16,
    "40x819": [819] * 40,
    "64x512": [512] * 64,
    "mixed": [16384, 6000, 4096, 3000, 2048, 775, 300, 128, 34, 2, 1],
}
COLD_READ_BYTES = 1 << 30  # K/V read per graph replay (1 GiB, several times the on-die caches)
COLD_CACHE_BYTES = 1 << 32  # minimum K/V buffer (4 GiB)

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def bench_ms(fn):
    return triton.testing.do_bench(fn, warmup=25, rep=100)


def bench_graph_ms(fn, iters=200):
    """Milliseconds per call of ``fn`` captured once in a HIP graph and replayed."""
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(10):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def bench_cold_us(calls, replays=30, warmup=5):
    """Microseconds per call: one HIP graph runs every call in ``calls`` (each on its own pages);
    the median over ``replays`` replays after ``warmup``, divided by the number of calls."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for call in calls:
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for call in calls:
            call()
    times = []
    for _ in range(warmup + replays):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / len(calls))
    return statistics.median(times[warmup:])


def compute_snr(ref, actual):
    ref, actual = ref.double(), actual.double()
    return (10 * torch.log10(ref.norm().pow(2) / ((ref - actual).norm().pow(2) + 1e-12))).item()


def bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


CUSTOM_SHAPE = re.compile(r"hq(\d+)-hkv(\d+)-d(\d+)(?:-w(\d+))?(-sinks)?")
SHAPE_HELP = (
    f"a model from {list(MODELS)} or a shape hqH-hkvK-dD[-wW][-sinks] (query heads, KV heads, head size, "
    "sliding window, attention sinks; e.g. hq48-hkv8-d128, hq64-hkv4-d64-w128-sinks), either optionally "
    "with -tpN for one GPU's heads under tensor parallelism N"
)


def _model_spec(name):
    """MODELS entry of a model name or a custom shape spec (see SHAPE_HELP), or None."""
    if name in MODELS:
        return MODELS[name]
    match = CUSTOM_SHAPE.fullmatch(name)
    if match is None:
        return None
    hq, hkv, d, window, sinks = match.groups()
    return {"num_q_heads": int(hq), "num_kv_heads": int(hkv), "head_dim": int(d),
            "window": int(window) if window else -1, "sinks": bool(sinks)}  # fmt: skip


def split_model(spec):
    """("llama3-8b-tp4") -> ("llama3-8b", 4); a plain name or shape -> (name, None)."""
    match = re.fullmatch(r"(.+)-tp(\d+)", spec)
    if match and _model_spec(match.group(1)) is not None:
        return match.group(1), int(match.group(2))
    if _model_spec(spec) is None:
        raise ValueError(f"unknown model {spec!r}: expected {SHAPE_HELP}")
    return spec, None


def heads(model, tp_size):
    name, tp = split_model(model)
    tp = tp or tp_size
    m = _model_spec(name)
    if m["num_q_heads"] % m["num_kv_heads"]:
        raise ValueError(f"{name}: query heads must be a multiple of KV heads")
    if m["num_q_heads"] % tp or (m["num_kv_heads"] >= tp and m["num_kv_heads"] % tp):
        raise ValueError(f"{name} does not split over TP={tp}")
    hq, hkv = m["num_q_heads"] // tp, max(m["num_kv_heads"] // tp, 1)
    return hq, hkv, m["head_dim"], m["window"], m["sinks"]


def causal_bounds(q_lens, k_lens, window_left=-1):
    """Global-index (lo, hi) of bottom-right causal attention, narrowed by a window."""
    lo, hi, base = [], [], 0
    for ql, kl in zip(q_lens, k_lens):
        pos = torch.arange(kl - ql, kl) + base
        start = torch.full_like(pos, base)
        lo.append(torch.maximum(start, pos - window_left) if window_left >= 0 else start)
        hi.append(pos)
        base += kl
    return torch.cat(lo).int().cuda(), torch.cat(hi).int().cuda()


def image_bounds(num_seqs, seqlen, span=(256, 1280)):
    """Causal sequences with a bidirectional span [span) (e.g. an image) in each."""
    pos = torch.arange(seqlen)
    lo, hi = torch.zeros(seqlen, dtype=torch.long), pos.clone()
    hi[span[0] : span[1]] = span[1] - 1
    base = (torch.arange(num_seqs) * seqlen).repeat_interleave(seqlen)
    return (lo.repeat(num_seqs) + base).int().cuda(), (hi.repeat(num_seqs) + base).int().cuda()


def paged_inputs(batch, ctx, q_len, hq, hkv, d, dtype, page=BLOCK_SIZE):
    num_blocks = batch * triton.cdiv(ctx, page)
    k_cache = torch.randn(num_blocks, page, hkv, d, dtype=dtype, device="cuda")
    v_cache = torch.randn_like(k_cache)
    block_table = torch.randperm(num_blocks, device="cuda", dtype=torch.int32).view(batch, -1)
    q = torch.randn(batch * q_len, hq, d, dtype=dtype, device="cuda")
    seq_lens = torch.full((batch,), ctx, dtype=torch.int32, device="cuda")
    cu_q = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32, device="cuda")
    return q, k_cache, v_cache, block_table, seq_lens, cu_q


class ColdPaged:
    """``num_sets`` copies of a (batch, ctx, q_len) rollout call over disjoint shuffled pages of one
    K/V buffer of at least COLD_CACHE_BYTES, with block tables ``width_keys`` wide; together the sets
    read at least COLD_READ_BYTES, so a graph replaying all of them finds none of it in cache."""

    def __init__(self, batch, ctx, q_len, hq, hkv, d, dtype, page, width_keys):
        pages = triton.cdiv(ctx, page)
        page_bytes = 2 * page * hkv * d * torch.finfo(dtype).bits // 8
        self.num_sets = triton.cdiv(COLD_READ_BYTES, batch * pages * page_bytes)
        num_pages = max(self.num_sets * batch * pages, triton.cdiv(COLD_CACHE_BYTES, page_bytes))
        kv = torch.randn(2, num_pages, page, hkv, d, dtype=dtype, device="cuda")
        self.k_cache, self.v_cache = kv.unbind(0)
        perm = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
        width = max(triton.cdiv(width_keys, page), pages)
        self.block_tables = torch.zeros(self.num_sets, batch, width, dtype=torch.int32, device="cuda")
        self.block_tables[..., :pages] = perm[: self.num_sets * batch * pages].view(self.num_sets, batch, pages)
        self.q = torch.randn(self.num_sets, batch * q_len, hq, d, dtype=dtype, device="cuda")
        self.out = torch.empty_like(self.q)
        self.seq_lens = torch.full((batch,), ctx, dtype=torch.int32, device="cuda")
        self.cu_q = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32, device="cuda")


def gather_contiguous(k_cache, block_table, ctx):
    """The paged cache as contiguous [batch * ctx, Hkv, D], in sequence order."""
    return k_cache[block_table.long()].flatten(1, 2)[:, :ctx].flatten(0, 1).contiguous()


def _aiter_unified_attention():
    try:
        from aiter.ops.triton.attention.unified_attention import unified_attention

        return unified_attention
    except Exception:  # aiter is optional; the baseline column is left empty without it
        return None


def _rollout_case(phase, model, batch, ctx, q_len, shape, dtype, check, unified_attention, backends, page=BLOCK_SIZE,
                  timing="warm", graph_safe=False, max_model_len=131072):  # fmt: skip
    hq, hkv, d, window, has_sinks = shape
    scale = d**-0.5
    sinks = torch.randn(hq, device="cuda") if has_sinks else None
    mask = create_block_mask(*causal_bounds([q_len] * batch, [ctx] * batch, window))
    keys_read = ctx if window < 0 else min(ctx, window + q_len)
    kv_bytes = 2 * batch * keys_read * hkv * d * torch.finfo(dtype).bits // 8
    row = {"phase": phase, "model": model, "page": page, "batch": batch, "ctx": ctx, "q_len": q_len}
    if timing == "cold":
        cold = ColdPaged(batch, ctx, q_len, hq, hkv, d, dtype, page, max_model_len)
        sets = [
            (cold.q[s], cold.k_cache, cold.v_cache, cold.cu_q, cold.seq_lens, cold.block_tables[s], cold.out[s])
            for s in range(cold.num_sets)
        ]

        def timed(make):  # make(set) -> zero-argument call on that set's pages
            return bench_cold_us([make(*st) for st in sets])

    else:
        q, k_cache, v_cache, block_table, seq_lens, cu_q = paged_inputs(batch, ctx, q_len, hq, hkv, d, dtype, page)
        if graph_safe:
            wide = torch.zeros(batch, triton.cdiv(max_model_len, page), dtype=torch.int32, device="cuda")
            wide[:, : block_table.shape[1]] = block_table
            block_table = wide
        sets = [(q, k_cache, v_cache, cu_q, seq_lens, block_table, torch.empty_like(q))]

        def timed(make):
            return bench_ms(make(*sets[0])) * 1e3

    q, k_cache, v_cache, cu_q, seq_lens, block_table, _ = sets[0]

    t_aiter, aiter_out = float("nan"), None
    if unified_attention is not None and not has_sinks:

        def aiter_call(q, k_cache, v_cache, cu_q, seq_lens, block_table, out):
            return lambda: unified_attention(
                q, k_cache, v_cache, out, cu_q, q_len, seq_lens, ctx, scale, True, (window, -1),
                block_table, 0, None, None, None,
            )  # fmt: skip

        try:
            t_aiter = timed(aiter_call)
            aiter_out = torch.empty_like(q)
            aiter_call(q, k_cache, v_cache, cu_q, seq_lens, block_table, aiter_out)()
        except Exception as e:  # e.g. aiter without graph-capture support for this case
            print(f"  aiter skipped for {model} {batch}x{ctx}: {type(e).__name__}: {e}")
    row["aiter_us"] = round(t_aiter, 1)

    for backend in backends:
        opts = {"BACKEND": backend}
        name = backend.lower()

        def rl_call(q, k_cache, v_cache, cu_q, seq_lens, block_table, out, block_mask=None, max_k=ctx, opts=opts):
            w = -1 if block_mask is not None else window
            return lambda: rl_paged_attention_func(
                q, k_cache, v_cache, cu_q, seq_lens, block_table, q_len, max_k, scale, window_left=w,
                block_mask=block_mask, sinks=sinks, kernel_options=opts, out=out,
            )  # fmt: skip

        t_rl = timed(rl_call)
        t_mask = timed(lambda *st: rl_call(*st, block_mask=mask))
        row[f"{name}_us"] = round(t_rl, 1)
        row[f"{name}+mask_us"] = round(t_mask, 1)
        if graph_safe and phase == "decode":
            row[f"{name}_graph_safe_us"] = round(timed(lambda *st: rl_call(*st, max_k=max_model_len)), 1)
        row[f"{name}_vs_aiter"] = round(t_aiter / t_rl, 2)
        row[f"{name}_kv_GB/s"] = round(kv_bytes / (t_rl * 1e-6) / 1e9)
        if check:

            def rl(block_mask=None):
                out = torch.empty_like(q)
                rl_call(q, k_cache, v_cache, cu_q, seq_lens, block_table, out, block_mask=block_mask)()
                return out

            if aiter_out is not None:
                row[f"{name}_snr_db"] = round(compute_snr(aiter_out, rl()), 1)
            k = gather_contiguous(k_cache, block_table[:, : triton.cdiv(ctx, page)], ctx)
            v = gather_contiguous(v_cache, block_table[:, : triton.cdiv(ctx, page)], ctx)
            cu_k = torch.arange(0, (batch + 1) * ctx, ctx, dtype=torch.int32, device="cuda")
            train = rl_flash_attn_varlen_func(
                q, k, v, cu_q, cu_k, q_len, ctx, scale, window, sinks=sinks, kernel_options=opts
            )
            row[f"{name}==train"] = bits_equal(rl(), train) and bits_equal(rl(mask), train)
    return row


def bench_rollout(phase, model, tp_size, dtype, check, backends, decode_cases=DECODE_CASES, prefill_cases=PREFILL_CASES,
                  pages=(BLOCK_SIZE,), timing="warm", graph_safe=False, max_model_len=131072):  # fmt: skip
    shape = heads(model, tp_size)
    unified_attention = _aiter_unified_attention()
    cases = [(b, c, 1) for b, c in decode_cases] if phase == "decode" else prefill_cases
    rows = []
    for page in pages:
        for batch, ctx, q_len in cases:
            rows.append(
                _rollout_case(phase, model, batch, ctx, q_len, shape, dtype, check, unified_attention, backends,
                              page, timing, graph_safe, max_model_len)  # fmt: skip
            )
            torch.cuda.empty_cache()
    return rows


def _graph_case(model, batch, ctx, max_ctx, shape, dtype, backends, page=BLOCK_SIZE):
    """Decode as a serving engine captures it: one HIP graph with max_seqlen_k = max_ctx (the
    model's max length) replayed at the real context, against a graph captured at max_seqlen_k =
    ctx. The block table has max_ctx // BLOCK_SIZE columns, as an engine allocates it."""
    hq, hkv, d, window, has_sinks = shape
    scale = d**-0.5
    sinks = torch.randn(hq, device="cuda") if has_sinks else None
    q, k_cache, v_cache, block_table, seq_lens, cu_q = paged_inputs(batch, ctx, 1, hq, hkv, d, dtype, page)
    wide = torch.zeros(batch, triton.cdiv(max_ctx, page), dtype=torch.int32, device="cuda")
    wide[:, : block_table.shape[1]] = block_table
    row = {"phase": "decode-graph", "model": model, "page": page, "batch": batch, "ctx": ctx, "max_ctx": max_ctx}
    for backend in backends:
        opts = {"BACKEND": backend}
        name = backend.lower()

        def rl(max_k, opts=opts):
            return rl_paged_attention_func(
                q, k_cache, v_cache, cu_q, seq_lens, wide, 1, max_k, scale, window_left=window, sinks=sinks,
                kernel_options=opts,
            )  # fmt: skip

        t_ctx = bench_graph_ms(lambda: rl(ctx)) * 1e3
        t_max = bench_graph_ms(lambda: rl(max_ctx)) * 1e3
        row[f"{name}_graph_us"] = round(t_ctx, 1)
        row[f"{name}_graph_max_us"] = round(t_max, 1)
        row[f"{name}_max/ctx"] = round(t_max / t_ctx, 2)
        row[f"{name}_bits_equal"] = bits_equal(rl(ctx), rl(max_ctx))
    return row


def bench_decode_graph(model, tp_size, dtype, backends, decode_cases, max_ctx, pages=(BLOCK_SIZE,)):
    shape = heads(model, tp_size)
    return [
        _graph_case(model, b, c, max_ctx, shape, dtype, backends, page)
        for page in pages
        for b, c in decode_cases
        if c <= max_ctx
    ]


def _time_fwd_and_fwdbwd(fn, dout):
    with torch.no_grad():
        fwd = bench_ms(fn)
    return fwd, bench_ms(lambda: fn().backward(dout))


def pack_bounds(docs, window_left=-1):
    """Causal per-document visibility of a pack, narrowed by a window, in global key indices."""
    return causal_bounds(docs, docs, window_left)


def _train_case(model, pack, docs, shape, dtype, check, backends):
    hq, hkv, d, window, has_sinks = shape
    scale = d**-0.5
    total, longest = sum(docs), max(docs)
    q = torch.randn(total, hq, d, dtype=dtype, device="cuda", requires_grad=True)
    k = torch.randn(total, hkv, d, dtype=dtype, device="cuda", requires_grad=True)
    v = torch.randn(total, hkv, d, dtype=dtype, device="cuda", requires_grad=True)
    sinks = torch.randn(hq, device="cuda", requires_grad=True) if has_sinks else None
    dout = torch.randn(total, hq, d, dtype=dtype, device="cuda")
    cu = torch.tensor([0] + list(torch.tensor(docs).cumsum(0)), dtype=torch.int32, device="cuda")
    causal = create_block_mask(*pack_bounds(docs, window))
    uniform = len(set(docs)) == 1 and docs[0] >= 1280
    image = create_block_mask(*image_bounds(len(docs), docs[0])) if uniform else None
    args = (q, k, v, cu, cu, longest, longest, scale)
    variants = {
        "turbo": lambda: flash_attn_varlen_func(
            *args[:7], softmax_scale=scale, causal=True, window_size=(window, 0), sink=sinks
        )
    }
    for backend in backends:
        opts = {"BACKEND": backend}
        name = backend.lower()
        variants[name] = lambda o=opts: rl_flash_attn_varlen_func(
            *args, window, sinks=sinks, kernel_options=o
        )
        variants[f"{name}+mask"] = lambda o=opts: rl_flash_attn_varlen_func(
            *args, block_mask=causal, sinks=sinks, kernel_options=o
        )
        # the span ignores sliding windows, so it is only comparable without one
        if window < 0 and image is not None:
            variants[f"{name}+image"] = lambda o=opts: rl_flash_attn_varlen_func(
                *args, block_mask=image, sinks=sinks, kernel_options=o
            )
    row = {"phase": "train", "model": model, "pack": pack, "tokens": total}
    for name, fn in variants.items():
        try:
            fwd, fwdbwd = _time_fwd_and_fwdbwd(fn, dout)
        except Exception as e:  # e.g. the default backend lacks a feature (sinks, windows)
            print(f"  {name} skipped for {model} {pack}: {type(e).__name__}: {e}")
            fwd = fwdbwd = float("nan")
        row[f"{name}_fwd_ms"], row[f"{name}_fwdbwd_ms"] = round(fwd, 3), round(fwdbwd, 3)
    # causal FLOPs: 4 * Hq * D per (query, key) pair kept; the backward is about 2.5 forwards
    kept = sum(n * (n + 1) / 2 if window < 0 else n * min(window + 1, n) for n in docs)
    flops = 4 * kept * hq * d
    for backend in backends:
        name = backend.lower()
        row[f"{name}_fwd_tflops"] = round(flops / (row[f"{name}_fwd_ms"] * 1e-3) / 1e12, 1)
        row[f"{name}_fwdbwd_tflops"] = round(3.5 * flops / (row[f"{name}_fwdbwd_ms"] * 1e-3) / 1e12, 1)
        if check:
            with torch.no_grad():
                if row["turbo_fwd_ms"] == row["turbo_fwd_ms"]:  # the baseline ran (not NaN)
                    row[f"{name}_snr_db"] = round(compute_snr(variants["turbo"](), variants[name]()), 1)
                row[f"{name}_mask==builtin"] = bits_equal(variants[name](), variants[f"{name}+mask"]())
    return row


def bench_train(model, tp_size, dtype, check, backends, packs=TRAIN_PACKS):
    shape = heads(model, tp_size)
    rows = []
    for pack, docs in packs.items():
        rows.append(_train_case(model, pack, docs, shape, dtype, check, backends))
        torch.cuda.empty_cache()
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark batch-invariant RL attention")
    parser.add_argument(
        "--phase", nargs="+", default=None, choices=["decode", "decode-graph", "prefill", "train"],
        help="default: decode prefill train",
    )  # fmt: skip
    parser.add_argument(
        "--model", nargs="+", default=None,
        help=f"{SHAPE_HELP}; default: all models",
    )  # fmt: skip
    parser.add_argument("--backend", nargs="+", default=["TRITON", "FLYDSL"], choices=["TRITON", "FLYDSL"])
    parser.add_argument("--tp-size", type=int, default=1, help="shard attention heads over this many ranks")
    parser.add_argument("--dtype", default="bf16", choices=list(_DTYPES))
    parser.add_argument("--check", action="store_true", help="also check accuracy and rollout == train bits")
    parser.add_argument("--decode-batch", nargs="+", type=int, help="decode batches (with --decode-ctx)")
    parser.add_argument("--decode-ctx", nargs="+", type=int, help="decode contexts, e.g. 131072 262144 524288")
    parser.add_argument(
        "--graph-max-ctx", type=int, default=131072, help="decode-graph: max_seqlen_k a captured graph passes"
    )
    parser.add_argument("--pages", nargs="+", type=int, default=None, help="page sizes (default 64)")
    parser.add_argument("--timing", choices=["warm", "cold"], default=None, help="rollout timing (default warm)")
    parser.add_argument("--graph-safe", action="store_true", default=None,
                        help="decode: also time max_seqlen_k = --max-model-len")  # fmt: skip
    parser.add_argument("--max-model-len", type=int, default=131072, help="block table width and graph-safe bound")
    parser.add_argument("--suite", action="store_true", help="serving-oriented defaults (see the module docstring)")
    parser.add_argument("-o", "--output", help="CSV path (default: rl_attention_<date>_<gpu>.csv)")
    args = parser.parse_args(argv)

    suite = args.suite
    phases = args.phase or ["decode", "prefill", "train"]
    models = args.model or (SUITE_MODELS if suite else list(MODELS))
    pages = args.pages or ([64, 128] if suite else [BLOCK_SIZE])
    timing = args.timing or ("cold" if suite else "warm")
    graph_safe = args.graph_safe if args.graph_safe is not None else suite
    for model in models:
        heads(model, args.tp_size)  # fail early on an unknown name or a TP that does not divide the heads
    dtype = _DTYPES[args.dtype]
    decode_cases = SUITE_DECODE if suite else DECODE_CASES
    if args.decode_batch or args.decode_ctx:
        decode_cases = [
            (b, c) for c in args.decode_ctx or sorted({c for _, c in decode_cases})
            for b in args.decode_batch or sorted({b for b, _ in decode_cases})
        ]  # fmt: skip
    prefill_cases = SUITE_PREFILL if suite else PREFILL_CASES
    packs = SUITE_TRAIN if suite else TRAIN_PACKS
    gpu = torch.cuda.get_device_name(0)
    print(f"{gpu}, triton {triton.__version__}, {args.dtype}, tp {args.tp_size}, pages {pages}, timing {timing}")
    results = []
    for phase in phases:
        rows = []
        for model in models:
            if phase == "train":
                rows += bench_train(model, args.tp_size, dtype, args.check, args.backend, packs)
            elif phase == "decode-graph":
                rows += bench_decode_graph(
                    model, args.tp_size, dtype, args.backend, decode_cases, args.graph_max_ctx, pages
                )
            else:
                rows += bench_rollout(phase, model, args.tp_size, dtype, args.check, args.backend, decode_cases,
                                      prefill_cases, pages, timing, graph_safe, args.max_model_len)  # fmt: skip
        print(f"\n{phase}")
        print(tabulate(rows, headers="keys", tablefmt="github"))
        results += rows
    name = args.output or f"rl_attention_{datetime.now():%Y%m%d}_{gpu.replace(' ', '_')}.csv"
    pd.DataFrame(results).to_csv(name, index=False)
    print(f"\nwrote {name}")


if __name__ == "__main__":
    main()
