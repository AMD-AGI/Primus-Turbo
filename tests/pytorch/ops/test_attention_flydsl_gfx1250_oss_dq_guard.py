###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL GPT-OSS attention (gfx1250_oss) dQ: the detect + repair guard (bwd_dq_sched GUARD_MAX, bwd_dq_fallback).

In training on MI455X, k_oss_bwd_dq rarely (~1e-3 of the calls) stores non-finite or ~1e20+ dQ for one (batch, q
block) of every head, from inputs that are bitwise intact; the cause is not known. Before FINAL stores an item, every
wave compares its max |dQ accumulator| (rows inside the sequence; NaN counts as failed) with the call's bound
(256 scale max|K| max|V| max|dO|, twice the math's); a failed item runs once more from its table row, then is stored
and counted, and two device-gated Triton kernels enqueued after k_dq (no host sync) recompute the call's dQ. The
codegen test runs on the CPU; the numeric tests need a gfx1250 card and run in subprocesses (the flags are read at
import): the normal path, every item forced through one redo (GUARD_FORCE=1: bit-identical) and every check failing
(GUARD_FAIL=1, or an inf bound: the dQ is the Triton sink bwd's, bit for bit; dK / dV untouched), with and
without GUARD_SYNC.
"""

import os
import re
import subprocess
import sys

import pytest
import torch


def _is_gfx1250():
    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1250")


_RUN = r"""
import hashlib, sys, torch
from primus_turbo.flydsl.attention.gfx1250_oss import bwd as bm
from primus_turbo.flydsl.attention.gfx1250_oss.bwd import flash_attn_oss_bwd
from primus_turbo.triton.attention.gptoss_sink_attn import sink_attn_bwd, sink_attn_fwd
torch.manual_seed(0)
B, S, H, HK, D = 1, 1024, 64, 8, 64  # S % 128 == 0 (the kernels' contract), not a multiple of the 384-row q block: a partial last item
assert S % 128 == 0, "the kernels (and the Triton reference) need seqlen % 128 == 0"
dev = "cuda"
q = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
k = torch.randn(B, S, HK, D, device=dev, dtype=torch.bfloat16)
v = torch.randn(B, S, HK, D, device=dev, dtype=torch.bfloat16)
do = torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16)
sink = torch.randn(H, device=dev, dtype=torch.float32)
sc = D ** -0.5
o, lse = sink_attn_fwd(q, k, v, sink, sc, (-1, 0))
dq, dk, dv, _ = flash_attn_oss_bwd(do, q, k, v, o, lse, sink, sc, H)
rq, rk, rv, _ = sink_attn_bwd(do, q, k, v, o, lse, sink, sc, (-1, 0))
torch.cuda.synchronize()
gc = bm.guard_counts(q.device)
rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
h = lambda t: hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
print("RESULT", h(dq), h(dk), h(dv), rel(dq, rq), rel(dk, rk), rel(dv, rv), bool(torch.isfinite(dq).all()),
      gc["redo"], gc["failed"], h(rq))
"""


def test_dq_codegen_has_guard():
    from primus_turbo.flydsl.attention.gfx1250_oss import bwd_dq_sched as s

    txt = [l.split("//")[0].split(";")[0].strip() for l in s.all_regions()["MAIN"]]
    labels = {t[:-1].rsplit("_", 1)[-1]: i for i, t in enumerate(txt) if t.endswith(":")}
    for name in ("ITEM", "X", "GOK", "REDO"):
        assert name in labels, name
    assert labels["ITEM"] < labels["X"] < labels["GOK"] < labels["REDO"]
    # the check reads every dQ accumulator once (plus one max per 16-row fragment group), then branches to REDO
    # (while redos are left) or GOK; FINAL's stores come after GOK only; REDO goes back to ITEM (the row read again)
    chk = txt[labels["X"] : labels["GOK"]]
    assert sum(t.startswith("v_maximum_f32") for t in chk) == 8 * s.NKV * s.NDO_QK + s.NKV
    assert any(t.startswith("s_cbranch_scc1") and t.endswith("_REDO") for t in chk)
    assert not any(t.startswith(("buffer_store", "global_store")) for t in chk)
    assert any(t.startswith("s_branch ") and t.endswith("_ITEM") for t in txt[labels["REDO"] :])
    # the item and its loop leave the guard's persistent SGPRs alone (s66 the bound, s67 the redo count)
    guard = {"s66", "s67"}
    for t in txt[labels["ITEM"] : labels["X"]]:
        regs = set(re.findall(r"(?<![\w$.\[:])s\d+\b", t))
        for m in re.finditer(r"s\[(\d+):(\d+)\]", t):
            regs |= {f"s{i}" for i in range(int(m.group(1)), int(m.group(2)) + 1)}
        assert not (regs & guard), t


def test_flydsl_oss_is_full_causal_only():
    # the guard's Triton repair (bwd_dq_fallback) is the full-causal path only: these kernels never take a
    # sliding-window (or non-causal) layer, those stay on the Triton sink attention
    from primus_turbo.flydsl.attention.gfx1250_oss.interface import supported

    q = torch.empty(1, 1024, 64, 64, dtype=torch.bfloat16)
    k = torch.empty(1, 1024, 8, 64, dtype=torch.bfloat16)
    assert supported(q, k, k, True, (128, 0)) is not None
    assert supported(q, k, k, False, (-1, -1)) is not None
    assert supported(q, k, k, True, (-1, 0)) == "device"  # (a CPU tensor: everything else accepted)


def _run(flags, sync="0"):
    env = dict(os.environ, PRIMUS_GPTOSS_FLY_FLAGS=flags, PRIMUS_GPTOSS_FLY_DQ_GUARD_SYNC=sync)
    r = subprocess.run([sys.executable, "-c", _RUN], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    return next(l for l in r.stdout.splitlines() if l.startswith("RESULT")).split()[1:]


@pytest.mark.skipif(not _is_gfx1250(), reason="needs a gfx1250 (MI455X) card")
def test_dq_guard_paths():
    out = {f: _run(f) for f in ("GUARD_FORCE=0", "GUARD_FORCE=1", "GUARD_FAIL=1")}
    out["sync"] = _run("GUARD_FAIL=1", sync="1")
    out["inf"] = _run("GUARD_BOUND_INF=1")  # a non-finite bound fails closed
    for f, res in out.items():
        rq, rk, rv, finite = float(res[3]), float(res[4]), float(res[5]), res[6]
        assert finite == "True", f
        assert rq < 2e-2 and rk < 2e-2 and rv < 2e-2, (f, res)
    # the normal path: nothing redone, nothing failed
    assert out["GUARD_FORCE=0"][7:9] == ["0", "0"], out
    # every item redone once, nothing failed; a redone item gives the same bits
    n = int(out["GUARD_FORCE=1"][7])
    assert n > 0 and out["GUARD_FORCE=1"][8] == "0", out
    assert out["GUARD_FORCE=0"][:3] == out["GUARD_FORCE=1"][:3], out
    # every check failing: GUARD_MAX (1) redo per item, every item failed, the dQ is the Triton sink bwd's bit for bit
    # (the gated repair), dK / dV untouched
    for f in ("GUARD_FAIL=1", "sync", "inf"):
        r = out[f]
        assert r[7:9] == [str(n), str(n)], (f, r)
        assert r[0] == r[9] and float(r[3]) == 0.0, (f, r)
        assert r[1:3] == out["GUARD_FORCE=0"][1:3], (f, r)
