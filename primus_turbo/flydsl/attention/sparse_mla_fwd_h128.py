###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Specialized 128-head sparse-MLA forward dispatcher on gfx950 (DeepSeek-V4 Pro).

Selects between two zero-spill, sw16 bank-conflict-free async buffer_load_lds kernels:
  - topk <= 256 (cr=0 SWA-128, cr=128 HCA): two 64-head WGs per token co-located on the
    same XCD (64 KB LDS -> 2 WGs/CU = 8 waves/CU) to overlap barrier and prologue latency.
  - topk > 256 (cr=4 long top-k): one 4-wave WG per token (32 heads/wave x 512 dims, AGPR
    accumulators, 128 KB LDS), sharing one KV gather across all 128 heads and reusing every
    V^T ds_read_b64_tr_b16 pair across two head-tiles.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from primus_turbo.flydsl.attention.sparse_mla_fwd_h64 import is_h64_supported
from primus_turbo.flydsl.attention.sparse_mla_fwd_h128_2wg import build_h128_2wg
from primus_turbo.flydsl.attention.sparse_mla_fwd_h128_32h import build_fwd_32h

_LOG2E = 1.4426950408889634
_COMPILED_CACHE: dict = {}
_DUMMY_SINK_CACHE: dict = {}


def is_h128_supported() -> bool:
    return is_h64_supported()


def sparse_mla_fwd_h128(q, kv, topk_indices, attn_sink=None, kv_lora_rank=512, scale=None):
    """128-head sparse-MLA forward on gfx950. Returns (o, lse)."""
    total_tokens, num_heads, d_qk = q.shape
    assert num_heads == 128 and kv_lora_rank == 512
    num_kv = kv.shape[0]
    topk_k = topk_indices.shape[1]

    if scale is None:
        scale = 1.0 / math.sqrt(d_qk)
    scale_log2e = float(scale * _LOG2E)

    has_sink = attn_sink is not None
    if has_sink:
        sink_t = attn_sink.contiguous()
    else:
        sink_t = _DUMMY_SINK_CACHE.get(q.device)
        if sink_t is None:
            sink_t = torch.empty(1, dtype=torch.float32, device=q.device)
            _DUMMY_SINK_CACHE[q.device] = sink_t

    o = torch.empty(total_tokens, num_heads, kv_lora_rank, dtype=q.dtype, device=q.device)
    lse = torch.empty(total_tokens, num_heads, dtype=torch.float32, device=q.device)
    if total_tokens == 0:
        return o, lse

    mode = "2wg" if topk_k <= 256 else "32h1w"
    args = (
        q.view(total_tokens, -1),
        kv.view(num_kv, -1),
        topk_indices,
        sink_t,
        o.view(total_tokens, -1),
        lse,
        int(total_tokens),
        int(num_kv),
        int(topk_k),
        scale_log2e,
        fx.Stream(torch.cuda.current_stream()),
    )
    key = (mode, has_sink, d_qk, q.dtype, kv.dtype, topk_indices.dtype, sink_t.dtype, o.dtype, lse.dtype)
    compiled = _COMPILED_CACHE.get(key)
    if compiled is None:
        if mode == "2wg":
            jf = build_h128_2wg(has_sink, d_qk, kv_aux=0)
        else:
            jf = build_fwd_32h(has_sink, d_qk, has_rope=False, num_heads=128, xcd_chunk=32, kv_aux=0, num_hg=1)
        compiled = flyc.compile(jf, *args)
        _COMPILED_CACHE[key] = compiled
    compiled(*args)
    return o, lse
