###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Host side of the gfx1250 GPT-OSS attention backward (head dim 64, GQA, sink, causal):

  delta     (Triton, bwd_delta) NL = -log2(e) lse, ND = -scale rowsum(O dO), the sink gradient
  k_dkdv    (bwd_dkdv_kernel) dK / dV per q head over 384-row kv blocks (GQA as MHA on K / V of kv head h / g;
            no dS scratch), summed over each group by torch
  k_dq      (bwd_dq_kernel) dQ over 384-row q blocks, S / dP recomputed (the k_dkdv generator with the roles of
            queries and keys swapped)
"""

import inspect
import os

import flydsl.compiler as flyc
import torch

from . import bwd_delta
from . import bwd_dkdv_items as _items
from . import bwd_dkdv_kernel as _dkdv
from . import bwd_dq_items as _qitems
from . import bwd_dq_fallback as _dqfb
from . import bwd_dq_kernel as _dq
from .common import num_cus

_PARAMS = {}
_COMPILED = {}
STREAMS = os.environ.get("PRIMUS_GPTOSS_FLYDSL_BWD_STREAMS", "1") == "2"  # side stream off by default: ~1/4 runs hit Inf at iter 2 with it on (x27/x28)
_SIDE = {}


def _positional(launcher, **kwargs):
    names = _PARAMS.get(launcher)
    if names is None:
        names = _PARAMS[launcher] = tuple(inspect.signature(launcher.func).parameters)
    if len(kwargs) != len(names):
        raise TypeError(f"{launcher.func.__name__} takes {names}, got {tuple(kwargs)}")
    return tuple(kwargs[n] for n in names)


def _launch(launcher, args):
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    key = (launcher, tuple((a.dtype, a.dim()) for a in tensors), tensors[0].device.index)
    fn = _COMPILED.get(key)
    if fn is not None:
        fn(*args)
        return
    fn = flyc.compile(launcher, *args)
    if fn is not None:
        _COMPILED[key] = fn


# the k_dq guard (bwd_dq_sched): per device, int32 [8] on the GPU (CNT): items redone, items stored failed in all calls,
# c = 256 scale (fp32), items stored failed in this call (the gate of the Triton repair, bwd_dq_fallback), max |dO|,
# |K|, |V| (k_delta). GUARD_SYNC (debug): a sync after every call and a warning when it needed the repair.
GUARD_SYNC = os.environ.get("PRIMUS_GPTOSS_FLY_DQ_GUARD_SYNC", "0") == "1"
_GUARD = {}


def _guard_buf(device, scale):
    g = _GUARD.get(device.index)
    if g is None:
        g = _GUARD[device.index] = dict(buf=torch.zeros(8, dtype=torch.int32, device=device), scale=None, seen=0)
    if g["scale"] != scale:  # words 2..6 for a call: c, then zeros (once per scale: an H2D copy)
        w = torch.zeros(5, dtype=torch.int32)
        w[:1] = torch.tensor([256.0 * scale], dtype=torch.float32).view(torch.int32)
        g["init"], g["scale"] = w.to(device), scale
    return g


def guard_counts(device=None):
    """k_dq's guard on `device` so far (synchronizes): items redone, items stored failed (their calls' dQ came from
    the Triton repair)."""
    g = _GUARD.get((device or torch.device("cuda", torch.cuda.current_device())).index)
    if g is None:
        return dict(redo=0, failed=0)
    c = g["buf"].tolist()
    return dict(redo=c[0], failed=c[1])


def flash_attn_oss_bwd(dout, q, k, v, out, lse, sink, softmax_scale, hs, skip=""):
    """(dq, dk, dv, dsink) on the kernels' layout: q [B, S, H, 64], k / v [B, S, Hk, 64] contiguous bf16, out / dout
    [B, S, H, 64] any batch / seq / head strides (a strided dout is copied to q's layout by the delta kernel),
    lse [B, H, S] fp32 (natural log, the sink included), sink fp32 [hs] or None. skip: "dkdv" / "dq" (timing only)."""
    b, sq, h, d = q.shape
    skv, hk = k.shape[1], k.shape[2]
    g = h // hk
    scale = float(softmax_scale)
    stream = torch.cuda.current_stream()
    # the k_dq guard: this call's words (c, the gate 0, the maxima 0), the maxima from k_delta; dout0: the caller's
    # dO (the repair reads it, not the delta kernel's copy)
    G = _guard_buf(q.device, scale) if skip != "dq" else None
    if G is not None:
        G["buf"][2:7].copy_(G["init"])
    dout0 = dout
    nl, nd, dsink, dout = bwd_delta.delta(out, dout, lse, sink, scale, hs, *(
        (G["buf"][4:7], k, v) if G is not None else ()))
    ncu = num_cus(q.device)
    dq = torch.empty_like(q)
    if skip != "dq":
        # Built before ev: a first-call table is an H2D copy on `stream` that k_dq on the side stream must see.
        qtable, qnwg, qnslot = _qitems.item_table(b, sq, skv, h, ncu, q.device, g)
    ev = None
    if STREAMS and not skip:
        ev = torch.cuda.Event()
        ev.record(stream)  # k_delta's NL / ND and the dq table: what k_dq on the side stream waits for
    native = _dkdv.sched.GQA_NATIVE
    dke = torch.empty((b, skv, h, d), dtype=q.dtype, device=q.device) if g > 1 and not native else torch.empty_like(k)
    dve = torch.empty_like(dke)
    nl_bytes = b * h * sq * 4
    if skip != "dkdv":
        table, nwg, nslot = _items.item_table(b, sq, skv, h, 0, h, ncu, q.device, g)
        args = _positional(
            _dkdv.launch_dkdv, Q=q, K=k, V=v, DO=dout, NL=nl, ND=nd, DV_=dve, DK=dke,
            DS=dke.view(-1, _items.DSL_BLK_B // 2), TBL=table, scale=scale, Hq=h, Hk=hk, nl_bytes=nl_bytes,
            nslot=nslot, nwg=nwg, stream=stream,
        )
        _launch(_dkdv.launch_dkdv, args)
    if skip != "dq":
        # PRIMUS_GPTOSS_FLYDSL_BWD_STREAMS=2: k_dq on a side stream (it fills the CUs k_dkdv's tail leaves idle)
        side = None
        if ev is not None:
            key = (q.device.index, stream.cuda_stream)
            side = _SIDE.get(key)
            if side is None:
                side = _SIDE[key] = torch.cuda.Stream(device=q.device)
            side.wait_event(ev)
        args = _positional(
            _dq.launch_dq, Q=q, K=k, V=v, DO=dout, NL=nl, ND=nd, DQ=dq, TBL=qtable, CNT=G["buf"], scale=scale, Hq=h, Hk=hk,
            nl_bytes=nl_bytes, nslot=qnslot, nwg=qnwg, stream=side if side is not None else stream,
        )
        _launch(_dq.launch_dq, args)
        if side is not None:
            for t in (q, k, v, dout, nl, nd, dq, qtable):
                t.record_stream(side)
            stream.wait_stream(side)
        # the repair: the call's dQ from the Triton sink bwd's kernels, run only if k_dq stored a failed item (their
        # gate: no host sync); from the call's own inputs (out / lse / the caller's dout), not k_delta's outputs
        _dqfb.gated_dq(G["buf"][3:4], dout0, q, k, v, out, lse, dq, scale)
        if GUARD_SYNC:
            n_ = int(G["buf"][1])
            if n_ > G["seen"]:
                import warnings
                warnings.warn(f"k_oss_bwd_dq: {n_ - G['seen']} dQ item(s) failed the guard; the call's dQ came from "
                              "the Triton repair")
                G["seen"] = n_
    if g > 1 and not native:
        dk = dke.view(b, skv, hk, g, d).sum(3)
        dv = dve.view(b, skv, hk, g, d).sum(3)
    else:
        dk, dv = dke, dve
    return dq, dk, dv, dsink
