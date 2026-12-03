###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""End to end with the RL attention: a toy language model (tests/pytorch/ops/rl_toy_lm.py) samples
through the engine and is recomputed by a packed trainer; every logprob must agree bitwise.

Negative controls check that the harness can fail: rollouts with a deliberate bug (decode calls with
another reduction order, or sequence positions converted with stale key starts) must be reported.
"""

import random
from dataclasses import dataclass, field

import numpy as np
import pytest

from primus_turbo.pytorch.core.utils import is_gfx950
from tests.pytorch.ops import rl_engine as E
from tests.pytorch.ops.rl_toy_lm import LMConfig, LMSampler, ToyLM, lm_train_logprobs

BACKENDS = ["TRITON"] + (["FLYDSL"] if is_gfx950() else [])


def _model(name):
    """name -> LMConfig. "d64": 12 query / 3 KV heads of size 64, sinks in every block, 128-key windows
    in the outer of three blocks. "d128": 4 query heads on one KV head of size 128, a 1500-key window
    (past a 1024-key segment) in the middle block."""
    if name == "d64":
        return LMConfig(12, 3, 64, (128, None, 128), True)
    return LMConfig(4, 1, 128, (None, 1500, None), False)


# (prompt length, generated tokens, arrival tick) per request, and the token budget of a tick
REQUESTS = [(17, 30, 0), (250, 26, 0), (600, 20, 2), (1100, 14, 4), (2100, 9, 7)]
TICK_BUDGET = 384
WRONG_DECODE_ORDER = {"TRITON": {"TILE_SIZE": 32}, "FLYDSL": {"SEGMENT_SIZE": 2048}}


@dataclass
class Tally:
    per_kind: dict = field(default_factory=dict)  # kind -> [total, mismatched]
    examples: list = field(default_factory=list)
    graph_sizes: set = field(default_factory=set)

    def mismatched(self, *kinds):
        return sum(self.per_kind.get(k, [0, 0])[1] for k in kinds)

    def __str__(self):
        counts = ", ".join(f"{k}: {bad}/{tot}" for k, (tot, bad) in sorted(self.per_kind.items()))
        return f"{counts}; e.g. {' | '.join(self.examples)}"


def sample_and_train(backend, model_name, page, mask, *, graphs=True, decode_options=None) -> Tally:
    model = ToyLM(_model(model_name), seed=0)
    sampler = LMSampler(model, backend, page, mask=mask, graphs=graphs, decode_options=decode_options)
    prompts, gens, arrivals = (list(col) for col in zip(*REQUESTS))
    seqs, sampled, kinds = sampler.generate(prompts, gens, arrivals, TICK_BUDGET)
    trained = lm_train_logprobs(model, backend, seqs, sampler.corpus if mask else None)
    tally = Tally(graph_sizes=set(sampler.bank.used) if sampler.bank else set())
    for sid in seqs:
        a = np.asarray(sampled[sid], dtype=np.float32)
        b = np.asarray(trained[sid], dtype=np.float32)
        assert a.shape == b.shape == (len(seqs[sid]) - 1,)
        assert np.isfinite(a).all() and (a <= 0).all(), f"sequence {sid}: sampled logprobs out of range"
        differ = a.view(np.int32) != b.view(np.int32)
        for pos, (k, d) in enumerate(zip(kinds[sid], differ)):
            entry = tally.per_kind.setdefault(k, [0, 0])
            entry[0] += 1
            if d:
                entry[1] += 1
                if len(tally.examples) < 4:
                    tally.examples.append(f"seq {sid} pos {pos} ({k}): {a[pos]!r} vs {b[pos]!r}")
    return tally


CASES = [(m, page, mask) for m in ("d64", "d128") for page in (64, 128) for mask in (None, "mixed")]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", CASES, ids=[f"{m}-page{p}-{k or 'causal'}" for m, p, k in CASES])
def test_sampler_and_trainer_logprobs_agree(backend, case):
    tally = sample_and_train(backend, *case)
    assert len(tally.graph_sizes) >= 2, f"decode graph sizes replayed: {sorted(tally.graph_sizes)}"
    assert all(tally.per_kind.get(k, [0])[0] for k in (E.KIND_PREFILL, E.KIND_EAGER, E.KIND_GRAPH)), tally.per_kind
    assert not tally.mismatched(*tally.per_kind), f"sampler and trainer logprobs differ: {tally}"


@pytest.mark.parametrize("backend", BACKENDS)
def test_sampler_without_graphs(backend):
    tally = sample_and_train(backend, "d64", 64, None, graphs=False)
    assert not tally.mismatched(*tally.per_kind), f"sampler and trainer logprobs differ: {tally}"


# ------------------------------------------------------------------------------------------- negative controls


@pytest.mark.parametrize("backend", BACKENDS)
def test_lm_reports_a_decode_order_bug(backend):
    tally = sample_and_train(backend, "d128", 64, None, decode_options=WRONG_DECODE_ORDER[backend])
    assert tally.mismatched(E.KIND_GRAPH, E.KIND_EAGER), f"a decode-only reduction-order bug went unreported: {tally}"


CONTROLS = {
    "decode-order": lambda backend: dict(decode_options=WRONG_DECODE_ORDER[backend]),
    "stale-key-starts": lambda backend: dict(bug="stale_key_starts"),
}


@pytest.mark.parametrize("control", list(CONTROLS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_engine_reports_rollout_bugs(backend, control):
    heads = (32, 8, 128)
    reqs = E.requests([1, 2, 100, 513, 1024, 1100, 2047, 4100, 6500], [20, 31, 12, 25, 18, 7, 33, 16, 10],
                      [0, 0, 2, 1, 0, 5, 3, 8, 0])  # fmt: skip
    corpus = E.Corpus(reqs, heads, mask="positions", seed=8)
    pool = E.KVPool(E.KVPool.pages_needed(reqs, 64), 64, heads[1], heads[2], seed=8)
    setup = E.AttnSetup(heads[2] ** -0.5, options={"BACKEND": backend}, **CONTROLS[control](backend))
    got, kinds = E.Engine(corpus, pool, setup).run(E.Scheduler(corpus, 1536, random.Random(8)).ticks())
    want = E.pack_forward(corpus, scale=heads[2] ** -0.5, options={"BACKEND": backend}, seed=8)
    assert E.mismatch_report(got, kinds, want), f"the {control} bug went unreported"
