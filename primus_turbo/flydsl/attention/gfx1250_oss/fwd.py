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

"""Host entry of the gfx1250 GPT-OSS attention forward (head dim 64, GQA, learned sink, causal)."""

import contextlib
import os
from typing import Optional, Tuple

import flydsl.compiler as flyc
import torch

from . import NUM_XCD
from .common import num_cus
from .fwd_kernel import BM, D_QK, D_V, launch_oss_fwd

_COMPILED = {}  # device index -> flyc.compile's CompiledFunction (every shape-dependent argument is a runtime scalar)
PERSIST = os.environ.get("PRIMUS_GPTOSS_FLY_FWD_PERSIST", "1") == "1"


def launch_grid(b: int, sq: int, skv: int, h: int, device) -> Tuple[int, int]:
    """(npw, nqb): see the gfx1250_gqa forward (persistent workgroups when every XCD group takes whole q-block rows and
    an even number of steps; else 0, one workgroup per q block)."""
    nqb = -(-sq // BM)
    if not PERSIST or skv != sq or sq % BM:
        return 0, nqb
    cus = num_cus(device)
    per_group, hb = cus // NUM_XCD, b * h
    if cus % NUM_XCD or per_group % nqb or hb % NUM_XCD:
        return 0, nqb
    steps, rem = divmod(hb // NUM_XCD, per_group // nqb)
    return (cus if rem == 0 and steps % 2 == 0 else 0), nqb


def fold(t: torch.Tensor) -> Optional[torch.Tensor]:
    """[B, S, H, 64] as the kernels' contiguous [B', S, H', 64]: bshd storage as is, sbhd storage (the permuted view
    of a contiguous [S, B, H, 64]) as [1, S, B H, 64]. None for any other layout."""
    if t.is_contiguous():
        return t
    b, s, h, d = t.shape
    if b == 1 or t.permute(1, 0, 2, 3).is_contiguous():
        return t.permute(1, 0, 2, 3).reshape(1, s, b * h, d)
    return None


def flash_attn_oss_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: Optional[torch.Tensor],
    softmax_scale: float,
    hs: int,
    out_sbhd: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Causal GQA attention forward, head dim 64, on the kernels' layout: q [B, S, H, 64], k / v [B, S, Hk, 64]
    contiguous bf16 (Hk divides H; sbhd callers fold batch into heads, fold()), sink fp32 [hs] (q head j uses
    sink[j % hs]) or None. Returns out [B, S, H, 64] bf16 (out_sbhd: a view of sbhd storage) and lse [B, H, S] fp32 (natural log, the sink included)."""
    b, sq, h, _ = q.shape
    skv, hk = k.shape[1], k.shape[2]
    if out_sbhd:
        # out in sbhd storage ([S, B, H, 64] contiguous, returned as its [B, S, H, 64] view): what an sbhd caller
        # reshapes to [S, B, H 64] with no copy
        ostore = torch.empty((sq, b, h, D_V), dtype=q.dtype, device=q.device)
        out = ostore.permute(1, 0, 2, 3)
    else:
        ostore = out = torch.empty((b, sq, h, D_V), dtype=q.dtype, device=q.device)
    ob, os_ = out.stride(0), out.stride(1)
    lse = torch.empty((b, h, sq), dtype=torch.float32, device=q.device)
    if sink is None:
        sink_t, hs = lse, 0
    else:
        sink_t = sink if sink.dtype == torch.float32 and sink.is_contiguous() else sink.float().contiguous()
    on_q_device = q.device.type != "cuda" or q.device.index == torch.cuda.current_device()
    with contextlib.nullcontext() if on_q_device else torch.cuda.device(q.device):
        npw, nqb = launch_grid(b, sq, skv, h, q.device)
        args = (ostore, q, k, v, lse, sink_t, float(softmax_scale), sq, skv, h, hk, b, hs, nqb, npw, ob, os_,
                torch.cuda.current_stream())
        fn = _COMPILED.get(q.device.index)
        if fn is not None:
            fn(*args)
        else:
            fn = flyc.compile(launch_oss_fwd, *args)
            if fn is not None:
                _COMPILED[q.device.index] = fn
    return out, lse
