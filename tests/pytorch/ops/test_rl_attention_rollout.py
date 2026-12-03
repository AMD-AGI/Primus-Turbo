###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""RL attention behind a small serving engine (tests/pytorch/ops/rl_engine.py): every token's rollout
output equals its packed training output bitwise, on each backend.

Environment:
* PRIMUS_TURBO_RL_ATTN_TEST_SHAPES="name=HQ/HKV/D,..." adds head shapes to the shape sweep.
* PRIMUS_TURBO_RL_ATTN_LARGE=1 adds the large tier (hundreds of requests, a long prompt in large
  chunks, KV caches over 2**31 elements).
* PRIMUS_TURBO_RL_ATTN_PROBE=1 adds the padding-row robustness probe (in a subprocess).
"""

import os
import random
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950
from tests.pytorch.ops import rl_engine as E

BACKENDS = ["TRITON"] + (["FLYDSL"] if is_gfx950() else [])
ROOT = Path(__file__).resolve().parents[3]
LARGE = os.environ.get("PRIMUS_TURBO_RL_ATTN_LARGE") == "1"
PROBE = os.environ.get("PRIMUS_TURBO_RL_ATTN_PROBE") == "1"

# (Hq, Hkv, D). Whole models and one GPU's share under tensor parallelism.
HEADS = {
    "llama3": (32, 8, 128),
    "gpt-oss": (64, 8, 64),
    "llama3-tp4": (8, 2, 128),
    "gpt-oss-tp8": (8, 1, 64),
}
for _item in filter(None, (x.strip() for x in os.environ.get("PRIMUS_TURBO_RL_ATTN_TEST_SHAPES", "").split(","))):
    _name, _, _dims = _item.partition("=")
    HEADS[_name] = tuple(int(x) for x in _dims.split("/"))
MORE_HEADS = {
    "llama3-tp2": (16, 4, 128),
    "llama3-tp8": (4, 1, 128),
    "qwen3-tp2": (32, 4, 128),
    "qwen3-tp8": (8, 1, 128),
    "gpt-oss-tp2": (32, 4, 64),
    "mqa-d128": (16, 1, 128),
    "group3-d64": (12, 4, 64),
}
# Attention features: (with sinks, window in keys counting the query's own).
FEATURES = {
    "plain": (False, None),
    "sinks": (True, None),
    "sinks+w128": (True, 128),
    "w3000": (False, 3000),  # several 1024-key segments wide
}
# The default workload: prompt lengths from 1 to several segments, staggered arrivals, a budget that
# is not a power of two.
WORKLOAD = dict(
    prompts=[1, 2, 100, 513, 1024, 1100, 2047, 4100, 6500],
    gens=[20, 31, 12, 25, 18, 7, 33, 16, 10],
    arrivals=[0, 0, 2, 1, 0, 5, 3, 8, 0],
    budget=1536,
)


@dataclass(frozen=True)
class Scenario:
    backend: str
    heads: tuple
    feature: str = "plain"
    mask: Optional[str] = None  # None (no mask passed), "positions" or "mixed"
    page: int = 64
    graphs: bool = True
    order: str = "rotate"
    interleaved: bool = False
    high_offsets: bool = False
    fused_q: bool = True
    inference: bool = True
    train: tuple = ()  # pack_forward keyword overrides, as (key, value) pairs
    workload: Optional[tuple] = None  # (prompts, gens, arrivals, budget); WORKLOAD when None
    seed: int = 2


def run(sc: Scenario):
    if sc.backend == "FLYDSL" and (sc.heads[2] not in (64, 128) or sc.page % 64):
        pytest.skip("FLYDSL takes D 64 / 128 and pages that are multiples of 64")
    prompts, gens, arrivals, budget = sc.workload or tuple(WORKLOAD.values())
    reqs = E.requests(prompts, gens, arrivals)
    corpus = E.Corpus(reqs, sc.heads, mask=sc.mask, seed=sc.seed)
    pool = E.KVPool(
        E.KVPool.pages_needed(reqs, sc.page, high_offsets=sc.high_offsets,
                              page_elems=sc.page * sc.heads[1] * sc.heads[2], interleaved=sc.interleaved),
        sc.page, sc.heads[1], sc.heads[2], interleaved=sc.interleaved, high_offsets=sc.high_offsets, seed=sc.seed,
    )  # fmt: skip
    with_sinks, window = FEATURES[sc.feature]
    window_left = window - 1 if window else -1
    sinks = E.sink_logits(sc.heads[0], sc.seed) if with_sinks else None
    options = {"BACKEND": sc.backend}
    setup = E.AttnSetup(sc.heads[2] ** -0.5, window_left, sinks, options, fused_q=sc.fused_q, inference=sc.inference)
    ticks = E.Scheduler(corpus, budget, random.Random(sc.seed), order=sc.order).ticks()
    engine = E.Engine(corpus, pool, setup, graphs=sc.graphs)
    got, kinds = engine.run(ticks)
    del pool
    want = E.pack_forward(corpus, scale=sc.heads[2] ** -0.5, window_left=window_left, sinks=sinks, options=options,
                          seed=sc.seed, **dict(sc.train))  # fmt: skip
    torch.cuda.empty_cache()
    return E.mismatch_report(got, kinds, want), engine


def check(sc: Scenario, min_graph_sizes=2):
    report, engine = run(sc)
    assert not report, report
    if sc.graphs and engine.bank is not None:
        assert len(engine.bank.used) >= min_graph_sizes, f"graph sizes replayed: {sorted(engine.bank.used)}"
    return engine


GRID = [
    ("plain", None),
    ("plain", "positions"),
    ("sinks", "mixed"),
    ("sinks+w128", None),
    ("sinks+w128", "mixed"),
    ("w3000", "positions"),
]


@pytest.mark.parametrize("feature,mask", GRID, ids=[f"{f}-{m or 'nomask'}" for f, m in GRID])
@pytest.mark.parametrize("heads", list(HEADS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_engine_rollout_bitwise(backend, heads, feature, mask):
    page = (64, 128)[(GRID.index((feature, mask)) + list(HEADS).index(heads)) % 2]
    check(Scenario(backend, HEADS[heads], feature, mask, page))


@pytest.mark.parametrize("heads", list(MORE_HEADS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_engine_rollout_more_head_shapes(backend, heads):
    check(Scenario(backend, MORE_HEADS[heads], "sinks", "positions", page=128))


VARIANTS = {
    "eager-only": dict(graphs=False, feature="sinks+w128", mask="positions"),
    "shuffled-rows": dict(order="shuffle", feature="sinks", mask="mixed", page=128),
    "trainer-window-arg": dict(feature="sinks+w128", train=(("fold_window", False),)),
    "trainer-no-mask": dict(feature="sinks+w128", train=(("fold_window", False), ("with_mask", False))),
    "trainer-contiguous-loose-max": dict(feature="sinks+w128", train=(("fused", False), ("loose_max", True))),
    "interleaved-kv-contiguous-q-grad-mode": dict(heads=HEADS["llama3-tp4"], feature="sinks", mask="mixed",
                                                  interleaved=True, fused_q=False, inference=False),
}


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_engine_rollout_variants(backend, variant):
    sc = replace(Scenario(backend, HEADS["gpt-oss"]), **VARIANTS[variant])
    check(sc, min_graph_sizes=0 if not sc.graphs else 2)


# ------------------------------------------------------------------------------------------- graph replay

# Starting contexts near page and 1024-key segment boundaries, and long ones; each step a different
# subset of the sequences decodes one token.
REPLAY_START = [1, 60, 126, 1000, 2040, 4070, 9000, 24000]
REPLAY = [
    ("llama3", "plain", 128),
    ("gpt-oss", "sinks+w128", 64),
    ("gpt-oss-tp8", "sinks", 64),
    ("llama3-tp4", "w3000", 128),
]


@pytest.mark.parametrize("masked", [False, True], ids=["nomask", "mask"])
@pytest.mark.parametrize("inference", [True, False], ids=["inference", "grad"])
@pytest.mark.parametrize("heads,feature,page", REPLAY)
@pytest.mark.parametrize("backend", BACKENDS)
def test_graph_replays_equal_eager_calls(backend, heads, feature, page, inference, masked):
    shape = HEADS[heads]
    if backend == "FLYDSL" and shape[2] not in (64, 128):
        pytest.skip("FLYDSL takes D 64 / 128")
    steps = 36
    reqs = E.requests(REPLAY_START, [steps] * len(REPLAY_START))
    corpus = E.Corpus(reqs, shape, mask="positions" if masked else None, seed=4)
    pool = E.KVPool(E.KVPool.pages_needed(reqs, page), page, shape[1], shape[2], seed=4)
    with_sinks, window = FEATURES[feature]
    setup = E.AttnSetup(shape[2] ** -0.5, window - 1 if window else -1, E.sink_logits(shape[0], 4) if with_sinks else None,
                        {"BACKEND": backend}, inference=inference)  # fmt: skip
    engine = E.Engine(corpus, pool, setup)
    with torch.inference_mode(inference):
        for r in reqs:
            pool.put(r.sid, 0, corpus.k[r.sid][: r.prompt_len - 1], corpus.v[r.sid][: r.prompt_len - 1])
    engine.prepare_graphs(len(reqs))
    filled = {r.sid: r.prompt_len - 1 for r in reqs}
    bad = []
    for step in range(steps):
        # membership pattern: everyone, then thinning and regrowing subsets
        members = [r.sid for r in reqs if step % 6 == 0 or (r.sid * 3 + step) % (2 + step % 4) != 0] or [step % len(reqs)]
        rows = [(s, filled[s], filled[s] + 1) for s in members]
        with torch.inference_mode(inference):
            for s, a, b in rows:
                pool.put(s, a, corpus.k[s][a:b], corpus.v[s][a:b])
                filled[s] = b
        q, lens, table, lo, hi = engine.gather(rows)
        graph = engine.replay(q, lens, table, lo, hi)
        eager = engine.eager(q, lens, table, lo, hi, [1] * len(rows))
        for row in (graph.view(torch.int16) != eager.view(torch.int16)).flatten(1).any(1).nonzero().flatten().tolist():
            bad.append(f"step {step}: {len(rows)} rows, seq {members[row]} at {int(lens[row])} keys")
    assert len(engine.bank.used) >= 3, sorted(engine.bank.used)
    assert not bad, f"{len(bad)} graph rows differ from eager calls: " + "; ".join(bad[:6])


# ------------------------------------------------------------------------------------------- large tier

_rng = random.Random(41)
MANY = ([_rng.randint(1, 1400) for _ in range(300)], [_rng.randint(20, 44) for _ in range(300)], None, 6144)
LONG = ([36000, 2500], [10, 18], [0, 1], 6144)
needs_large = pytest.mark.skipif(not LARGE, reason="large tier: set PRIMUS_TURBO_RL_ATTN_LARGE=1")


@needs_large
@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("heads,feature", [("llama3", "plain"), ("gpt-oss", "sinks+w128")])
@pytest.mark.parametrize("backend", BACKENDS)
def test_large_many_requests(backend, heads, feature, page):
    engine = check(Scenario(backend, HEADS[heads], feature, "positions", page, workload=MANY))
    assert max(engine.bank.used) >= 192, sorted(engine.bank.used)


@needs_large
@pytest.mark.parametrize("heads,feature", [("llama3", "sinks"), ("gpt-oss", "w3000"), ("gpt-oss", "sinks+w128")])
@pytest.mark.parametrize("backend", BACKENDS)
def test_large_long_prompt(backend, heads, feature):
    check(Scenario(backend, HEADS[heads], feature, None, 128, workload=LONG), min_graph_sizes=1)


@needs_large
@pytest.mark.parametrize("heads,page,interleaved", [("gpt-oss", 64, False), ("llama3", 128, True)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_large_kv_past_2_31_elements(backend, heads, page, interleaved):
    check(Scenario(backend, HEADS[heads], "sinks", "positions", page, interleaved=interleaved, high_offsets=True))


# ------------------------------------------------------------------------------------------- probe


@pytest.mark.skipif(not PROBE, reason="robustness probe: set PRIMUS_TURBO_RL_ATTN_PROBE=1")
@pytest.mark.parametrize("heads,page,with_sinks", [("gpt-oss", 64, True), ("llama3", 128, False), ("gpt-oss-tp8", 128, True)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_padding_rows_ignore_arbitrary_visibility(backend, heads, page, with_sinks):
    """Padding rows of a decode graph carry arbitrary visibility; the real rows must equal eager calls
    and nothing may be read out of bounds. A subprocess, since a fault aborts the process; a pass is
    evidence, not proof (a stray read faults only on unmapped memory)."""
    if backend == "FLYDSL" and HEADS[heads][2] not in (64, 128):
        pytest.skip("FLYDSL takes D 64 / 128")
    code = (
        "import sys; from tests.pytorch.ops import rl_engine as E; "
        f"sys.exit(min(E.padding_probe({backend!r}, {HEADS[heads]!r}, {page}, {with_sinks}), 99))"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=1200)
    tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-6:])
    assert proc.returncode == 0, f"probe exit {proc.returncode} (differing rows or a fault):\n{tail}"
