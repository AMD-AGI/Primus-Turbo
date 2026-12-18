###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Flux P3 MXFP4 tuner times its plain swizzle candidates and returns the plain winner. No GPU.

The launch builder, the compile and the CUDA events are replaced by a clock the fake launches advance, so these tests
pin the tuner's bookkeeping (which launches it builds, which config it keeps), not how fast anything is. The tuner
used to build and race the epilogue twins (taccw, coop) of its winner as well. It looked the winner up in
``_MXFP4_AT_CACHE`` under a key shorter than the one it had stored it under, and the ``KeyError`` was swallowed, so no
twin was ever built and the plain winner was always returned. A twin build is not part of the tuner now; these
tests fail if one is attempted, whether or not its exception would be swallowed.
"""

import pytest
import torch

pytest.importorskip("flydsl")

from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel_p3 as P  # noqa: E402

_SHAPE = (4096, 4096, 12288)  # K >= 11008: the heuristic group_n plus two neighbours
_PLAIN_KEY_SLOTS = slice(10, 12)  # (taccw, coop) in a plain candidate's _MXFP4_AT_CACHE key


class _Clock:
    t = 0.0


class _Event:
    def record(self):
        self.t = _Clock.t

    def elapsed_time(self, other):
        return other.t - self.t


class _Raw:
    def __init__(self, cost):
        self.cost = cost


class _Tuner:
    """What the fake launch builder saw, and what it should charge or refuse."""

    def __init__(self):
        self.built = []  # one dict per launch the tuner asked for
        self.cost = {}  # (gm, gn, xcd) -> time of that plain launch
        self.fail = set()  # (gm, gn, xcd) whose build raises


@pytest.fixture
def tuner(monkeypatch):
    t = _Tuner()

    def get_launch(
        K, gm, xcd, gn, wlv=10, elgk=9, *, taccw=False, coop=False, k_real=None, row_bytes=None, **kw
    ):
        t.built.append(
            dict(
                gm=gm,
                gn=gn,
                xcd=xcd,
                wlv=wlv,
                elgk=elgk,
                taccw=taccw,
                coop=coop,
                k_real=k_real,
                row_bytes=row_bytes,
            )
        )
        if (gm, gn, xcd) in t.fail:
            raise RuntimeError("no build here")
        # A twin is the cheapest launch there is, so a race that built one would keep it.
        return _Raw(0.1 if (taccw or coop) else t.cost[(gm, gn, xcd)]), True

    def compile_out(raw, args, out_index=2):
        def run(*_):
            _Clock.t += raw.cost

        return run

    monkeypatch.setattr(P, "_get_mxfp4_fused_launch", get_launch)
    monkeypatch.setattr(P, "compile_with_scratch_out", compile_out)
    monkeypatch.setattr(P, "_mxfp4_mn_specialise", lambda M, N: None)
    monkeypatch.setattr(P, "_MXFP4_AT_CACHE", {})
    monkeypatch.setattr(P, "_MXFP4_CFG_CACHE", {})
    monkeypatch.setattr(torch.cuda, "Event", lambda enable_timing=False: _Event())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return t


@pytest.mark.parametrize("winner", [0, 1, 2])
@pytest.mark.parametrize("k_real,row_bytes", [(None, None), (4000, None), (None, 2112)])
def test_only_plain_candidates_are_built_and_the_plain_winner_is_returned(tuner, winner, k_real, row_bytes):
    M, N, K = _SHAPE
    cands = P._mxfp4_swizzle_candidates(M, N, K)
    assert len(cands) == 3
    tuner.cost = {c: 1.0 if i == winner else 1.2 for i, c in enumerate(cands)}

    cfg = P._autotune_mxfp4_config(M, N, K, (object(),), False, k_real=k_real, row_bytes=row_bytes)

    assert [(b["gm"], b["gn"], b["xcd"]) for b in tuner.built] == cands, "one build per candidate, in order"
    assert not [b for b in tuner.built if b["taccw"] or b["coop"]], "no epilogue twin is built"
    assert {(b["wlv"], b["elgk"]) for b in tuner.built} == {(10, P._MXFP4_DENSE_ELGK)}
    assert {(b["k_real"], b["row_bytes"]) for b in tuner.built} == {(k_real, row_bytes)}
    assert cfg == (*cands[winner], 10, P._MXFP4_DENSE_ELGK, False, False)
    # Only the plain candidates are in the compiled cache.
    assert len(P._MXFP4_AT_CACHE) == len(cands)
    assert {key[_PLAIN_KEY_SLOTS] for key in P._MXFP4_AT_CACHE} == {(False, False)}
    # A second call is served from the config cache.
    assert P._autotune_mxfp4_config(M, N, K, (object(),), False, k_real=k_real, row_bytes=row_bytes) == cfg
    assert len(tuner.built) == len(cands)


def test_a_candidate_that_fails_to_build_is_skipped(tuner):
    M, N, K = _SHAPE
    cands = P._mxfp4_swizzle_candidates(M, N, K)
    tuner.cost = {c: 1.0 + 0.1 * i for i, c in enumerate(cands)}
    tuner.fail = {cands[0]}  # the fastest one
    cfg = P._autotune_mxfp4_config(M, N, K, (object(),), False)
    assert cfg == (*cands[1], 10, P._MXFP4_DENSE_ELGK, False, False)
    assert not [b for b in tuner.built if b["taccw"] or b["coop"]]


def test_the_heuristic_config_is_the_fallback_when_no_candidate_builds(tuner):
    M, N, K = _SHAPE
    tuner.fail = set(P._mxfp4_swizzle_candidates(M, N, K))
    cfg = P._autotune_mxfp4_config(M, N, K, (object(),), False)
    assert cfg == (*P._mxfp4_nt_config(M, N, K), 10, P._MXFP4_DENSE_ELGK, False, False)
    assert not [b for b in tuner.built if b["taccw"] or b["coop"]]
