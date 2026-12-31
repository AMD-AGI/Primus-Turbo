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

"""Native 128-head sparse-MLA backward drivers on gfx950 (DeepSeek-V4 Pro).

Three paths sharing one deterministic 2-pass H=128 sink-gradient reduction:
  - sparse_mla_bwd_h128_swa   (cr=0 SWA-128): zero-copy num_hg=2 closed-form SWA.
  - sparse_mla_bwd_h128_cr128 (cr>=64 HCA):   zero-copy num_hg=2 closed-form HCA.
  - sparse_mla_bwd_h128_split (cr=4 & general topk % 64 == 0): 2-WG/CU sw16 0-BC
    dsp + dq kernels, 1-WG 1-barrier ping-pong interm (128-head Q/dO in 128 VGPRs),
    and the deterministic segmented gather/merge/cast from sparse_mla_bwd_v2.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from primus_turbo.flydsl.attention import sparse_mla_bwd_v2
from primus_turbo.flydsl.attention.sparse_mla_bwd_h128_band import build_band_kernels
from primus_turbo.flydsl.attention.sparse_mla_bwd_h128_dq import build_dq_2k_kernels
from primus_turbo.flydsl.attention.sparse_mla_bwd_h128_dq_band import build_dq_band_kernel
from primus_turbo.flydsl.attention.sparse_mla_bwd_h128_interm import build_interm_h128_v3_kernel
from primus_turbo.flydsl.attention.sparse_mla_bwd_h128_swa import build_swa_kernels

_LOG2E = 1.4426950408889634
_MAX_INTERM_SLOTS = 68 * 1024 * 1024
_H128_CACHE: dict = {}
_AUX_STREAMS: dict = {}


def _build_dsink_h128():
    """Deterministic 2-pass fp32 d_sink reduction for H=128 (zero float atomics)."""
    H = 128

    @fx.struct
    class SinkP1Shared128:
        red: fx.Array[fx.Float32, 256, 16]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dsink_split_h128_kernel(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        Partial: fx.Tensor,
        T_len: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SinkP1Shared128).peek()
        red_ptr = lds.red.ptr
        b = fx.Int32(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        head = tid & 127
        sink_h = fx.ptr_load(fx.get_iter(Sink) + fx.Int64(head))
        lse_base = fx.get_iter(LSE)
        delta_base = fx.get_iter(Delta)
        c_log2e = fx.Float32(_LOG2E)
        total_elems = fx.Int64(T_len) * H
        base = fx.Int64(b) * (64 * H) + fx.Int64(tid)

        acc = fx.Float32(0.0)
        for s in range_constexpr(32):  # 64 * 128 / 256 = 32 steps
            g = base + fx.Int64(s * 256)
            if g < total_elems:
                lse_v = fx.ptr_load(lse_base + g)
                del_v = fx.ptr_load(delta_base + g)
                p_s = fx.Float32(rocdl.exp2(T.f32, ((sink_h - lse_v) * c_log2e).ir_value()))
                acc = acc + p_s * del_v

        fx.ptr_store(acc, red_ptr + tid)
        gpu.barrier()
        if tid < H:
            psum = fx.ptr_load(red_ptr + tid) + fx.ptr_load(red_ptr + (tid + H))
            fx.ptr_store(psum, fx.get_iter(Partial) + fx.Int64(b) * H + fx.Int64(tid))

    @fx.struct
    class SinkP2Shared128:
        red: fx.Array[fx.Float32, 512, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def _dsink_final_h128_kernel(
        Partial: fx.Tensor,
        dSink: fx.Tensor,
        n_blk: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SinkP2Shared128).peek()
        red_ptr = lds.red.ptr
        tid = fx.Int32(gpu.thread_idx.x)
        h = tid & 127
        sub = tid >> 7  # 0..3
        part_base = fx.get_iter(Partial)
        nb4 = (n_blk + 3) // 4
        acc_init = [fx.Float32(0.0)]
        for j, st in range(0, nb4, 1, init=acc_init):
            b = fx.Int32(j) * 4 + sub
            inb = b < n_blk
            b_c = inb.select(b, fx.Int32(0))
            v = fx.ptr_load(part_base + fx.Int64(b_c) * H + fx.Int64(h))
            acc_final = yield [st[0] + inb.select(v, fx.Float32(0.0))]
        fx.ptr_store(acc_final, red_ptr + tid)
        gpu.barrier()
        if sub == 0:
            total = (
                fx.ptr_load(red_ptr + tid)
                + fx.ptr_load(red_ptr + (tid + H))
                + fx.ptr_load(red_ptr + (tid + 2 * H))
                + fx.ptr_load(red_ptr + (tid + 3 * H))
            )
            fx.ptr_store(fx.Float32(0.0) - total, fx.get_iter(dSink) + fx.Int64(h))

    @flyc.jit
    def launch_dsink_p1(
        Sink: fx.Tensor, LSE: fx.Tensor, Delta: fx.Tensor, Partial: fx.Tensor,
        T_len: fx.Int32, n_blk: fx.Int32, stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dsink_split_h128_kernel(Sink, LSE, Delta, Partial, T_len).launch(
            grid=(n_blk, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_dsink_p2(
        Partial: fx.Tensor, dSink: fx.Tensor, n_blk: fx.Int32, stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dsink_final_h128_kernel(Partial, dSink, n_blk).launch(
            grid=(1, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch_dsink_p1, launch_dsink_p2


def _get_entry(D_V: int, D_QK: int):
    key = ("h128", D_V, D_QK)
    e = _H128_CACHE.get(key)
    if e is None:
        l_dsp, l_dq = build_dq_2k_kernels(128, D_V, D_QK, has_rope=False, xcd_chunk=32, kv_aux=0)
        l_in = build_interm_h128_v3_kernel(D_V, D_QK)
        l_dq_band = build_dq_band_kernel(64, D_V, D_QK, num_hg=2)
        l_swa_dsp, l_swa_dq = build_swa_kernels(64, D_V, D_QK, num_hg=2)
        l_dkv_swa_d256, l_dkv_swa_d128, l_dkv_pool_d256, l_dkv_pool_red = build_band_kernels(
            64, D_V, D_QK, num_hg=2
        )
        l_ds1, l_ds2 = _build_dsink_h128()
        e = {
            "launch_dsp": l_dsp,
            "launch_dq": l_dq,
            "launch_in": l_in,
            "launch_dq_band": l_dq_band,
            "launch_swa_dsp": l_swa_dsp,
            "launch_swa_dq": l_swa_dq,
            "launch_dkv_swa_d256": l_dkv_swa_d256,
            "launch_dkv_swa_d128": l_dkv_swa_d128,
            "launch_dkv_pool_d256": l_dkv_pool_d256,
            "launch_dkv_pool_red": l_dkv_pool_red,
            "launch_dsink_p1": l_ds1,
            "launch_dsink_p2": l_ds2,
        }
        for name in list(e.keys()):
            if name.startswith("launch_"):
                e[name[len("launch_") :]] = None
        _H128_CACHE[key] = e
    return e


def _run_or_compile(entry: dict, name: str, args: tuple):
    fn = entry[name]
    if fn is None:
        fn = flyc.compile(entry["launch_" + name], *args)
        entry[name] = fn
    fn(*args)


def _run_dsink(entry: dict, attn_sink, lse, delta, T_len: int, dev, stream):
    if attn_sink is None:
        return None
    H = 128
    d_sink = torch.empty((H,), dtype=torch.float32, device=dev)
    n_blk = (T_len + 63) // 64
    partial = torch.empty((n_blk, H), dtype=torch.float32, device=dev)
    _run_or_compile(entry, "dsink_p1", (attn_sink.contiguous(), lse, delta, partial, T_len, n_blk, stream))
    _run_or_compile(entry, "dsink_p2", (partial, d_sink, n_blk, stream))
    return d_sink


def sparse_mla_bwd_h128_swa(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """Zero-copy native H=128 closed-form SWA backward (cr=0, K_len <= 128)."""
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    K_len = topk_indices.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)
    if T_len == 0:
        ds0 = None if attn_sink is None else torch.zeros_like(attn_sink)
        return torch.empty_like(q), torch.zeros_like(kv), ds0

    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    dev = q.device
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()
    stream = fx.Stream(torch.cuda.current_stream(dev))
    entry = _get_entry(D_V, D_QK)

    dq = torch.empty_like(q)
    dkv_2d = torch.empty((T_len, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)
    ds_buf = torch.empty((2, T_len, K_len, 64), dtype=torch.bfloat16, device=dev)
    p_buf = torch.empty((2, T_len, K_len, 64), dtype=torch.bfloat16, device=dev)

    _run_or_compile(
        entry, "swa_dsp",
        (q, kv_2d, do_lora, topk_indices, lse, delta, ds_buf, p_buf, 0, T_len, K_len, num_kv, float(scale), stream),
    )
    _run_or_compile(
        entry, "swa_dq",
        (kv_2d, topk_indices, ds_buf, dq, 0, T_len, K_len, num_kv, stream),
    )
    swa_name = "dkv_swa_d128" if T_len <= 10240 else "dkv_swa_d256"
    _run_or_compile(entry, swa_name, (q, do_lora, ds_buf, p_buf, dkv_2d, T_len, K_len, stream))
    d_sink = _run_dsink(entry, attn_sink, lse, delta, T_len, dev, stream)
    return dq, dkv_2d.view_as(kv), d_sink


def sparse_mla_bwd_h128_cr128(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """Zero-copy native H=128 closed-form HCA backward (cr >= 64)."""
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    K_len = topk_indices.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)
    if T_len == 0:
        ds0 = None if attn_sink is None else torch.zeros_like(attn_sink)
        return torch.empty_like(q), torch.zeros_like(kv), ds0

    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    npool = num_kv - T_len
    cr_pool = T_len // npool
    dev = q.device
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()
    stream = fx.Stream(torch.cuda.current_stream(dev))
    entry = _get_entry(D_V, D_QK)

    dq = torch.empty_like(q)
    dkv_2d = torch.empty((num_kv, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)
    ds_buf = torch.empty((2, T_len, K_len, 64), dtype=torch.bfloat16, device=dev)
    p_buf = torch.empty((2, T_len, K_len, 64), dtype=torch.bfloat16, device=dev)

    n_splits = 512 if T_len >= 49152 else (256 if T_len >= 12288 else 128)
    max_splits = max(8, ((T_len // 64) // 8) * 8)
    n_splits = min(n_splits, max_splits)
    t_step = (T_len + n_splits - 1) // n_splits
    s_end = (T_len + t_step - 1) // t_step
    partial = torch.empty((n_splits, npool, D_V), dtype=torch.float32, device=dev)

    _run_or_compile(
        entry, "dq_band",
        (q, kv_2d, o, do_lora, topk_indices, lse, delta, dq, ds_buf, p_buf, 0, T_len, K_len, float(scale), 1, stream),
    )
    swa_name = "dkv_swa_d128" if T_len <= 10240 else "dkv_swa_d256"
    _run_or_compile(entry, swa_name, (q, do_lora, ds_buf, p_buf, dkv_2d, T_len, K_len, stream))
    _run_or_compile(
        entry, "dkv_pool_d256",
        (q, do_lora, ds_buf, p_buf, partial, T_len, K_len, npool, cr_pool, n_splits, t_step, stream),
    )
    _run_or_compile(entry, "dkv_pool_red", (partial, dkv_2d, T_len, npool, cr_pool, s_end, t_step, stream))
    d_sink = _run_dsink(entry, attn_sink, lse, delta, T_len, dev, stream)
    return dq, dkv_2d.view_as(kv), d_sink


def sparse_mla_bwd_h128_split(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """Native H=128 split backward (2-WG/CU dsp+dq + 1-WG 1-barrier interm + v2 deterministic gather)."""
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    K_len = topk_indices.shape[1]
    assert H == 128 and D_V == 512 and K_len % 64 == 0
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)
    if T_len == 0:
        ds0 = None if attn_sink is None else torch.zeros_like(attn_sink)
        return torch.empty_like(q), torch.zeros_like(kv), ds0

    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    dev = q.device
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()

    dq = torch.empty_like(q)
    dkv_f32 = torch.empty((num_kv, D_V), dtype=torch.float32, device=dev)
    dkv_2d = torch.empty((num_kv, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)
    corr_dummy = torch.empty(1, dtype=torch.float32, device=dev)

    t_chunk_max = max(1, min(T_len, _MAX_INTERM_SLOTS // max(K_len, 1)))
    num_k32 = (K_len + 31) // 32
    interm = torch.empty((t_chunk_max, K_len, D_V), dtype=torch.bfloat16, device=dev)
    ds_buf = torch.empty((t_chunk_max, num_k32, 2, 2048), dtype=torch.bfloat16, device=dev)
    p_buf = torch.empty((t_chunk_max, num_k32, 2, 2048), dtype=torch.bfloat16, device=dev)

    entry = _get_entry(D_V, D_QK)
    v2_entry = sparse_mla_bwd_v2._get_entry(64, D_V, D_QK)
    main_s = torch.cuda.current_stream(dev)
    aux_s = _AUX_STREAMS.get(dev)
    if aux_s is None:
        aux_s = torch.cuda.Stream(device=dev)
        _AUX_STREAMS[dev] = aux_s
    stream = fx.Stream(main_s)

    use_i16 = num_kv <= 65535
    sort_bias = 0 if num_kv <= 32767 else 32767
    max_n = t_chunk_max * K_len
    max_gt = 1024 if max_n >= 8 * 1024 * 1024 else (512 if max_n >= 1024 * 1024 else 256)
    max_nb = (max_n + max_gt - 1) // max_gt
    bf_kv = torch.empty((max_nb,), dtype=torch.int32, device=dev)
    bl_kv = torch.empty((max_nb,), dtype=torch.int32, device=dev)
    bf_v = torch.empty((max_nb, D_V), dtype=torch.float32, device=dev)
    bl_v = torch.empty((max_nb, D_V), dtype=torch.float32, device=dev)

    for ci, t_start in enumerate(range(0, T_len, t_chunk_max)):
        t_chunk = min(t_chunk_max, T_len - t_start)
        in_s = interm[:t_chunk]
        ds_s, p_s = ds_buf[:t_chunk], p_buf[:t_chunk]
        n_tot = t_chunk * K_len
        use_ovl = n_tot >= 512 * 1024

        if use_ovl:
            aux_s.wait_stream(main_s)
            with torch.cuda.stream(aux_s):
                if ci == 0:
                    dkv_f32.zero_()
                ftk = topk_indices[t_start : t_start + t_chunk].reshape(-1)
                if use_i16:
                    keys = (ftk - sort_bias) if sort_bias else ftk
                    sv16, si64 = torch.sort(keys.to(torch.int16), stable=True)
                    skv = sv16.to(torch.int32)
                    if sort_bias:
                        skv += sort_bias
                else:
                    skv, si64 = torch.sort(ftk, stable=True)
                inv = si64.to(torch.int32)
            if ci == 0:
                dkv_f32.record_stream(aux_s)
        elif ci == 0:
            dkv_f32.zero_()

        _run_or_compile(
            entry, "dsp",
            (q, kv_2d, o, do_lora, topk_indices, lse, delta, corr_dummy, ds_s, p_s,
             t_start, t_chunk, K_len, num_kv * D_QK * 2, float(scale), stream),
        )
        _run_or_compile(
            entry, "dq",
            (kv_2d, topk_indices, ds_s, p_s, corr_dummy, dq,
             t_start, t_chunk, K_len, num_kv * D_QK * 2, stream),
        )
        _run_or_compile(
            entry, "in",
            (q, do_lora, topk_indices, ds_s, p_s, in_s, t_start, t_chunk, K_len, stream),
        )

        if use_ovl:
            main_s.wait_stream(aux_s)
            skv.record_stream(main_s)
            inv.record_stream(main_s)
        else:
            ftk = topk_indices[t_start : t_start + t_chunk].reshape(-1)
            if use_i16:
                keys = (ftk - sort_bias) if sort_bias else ftk
                sv16, si64 = torch.sort(keys.to(torch.int16), stable=True)
                skv = sv16.to(torch.int32)
                if sort_bias:
                    skv += sort_bias
            else:
                skv, si64 = torch.sort(ftk, stable=True)
            inv = si64.to(torch.int32)

        gt = 1024 if n_tot >= 8 * 1024 * 1024 else (512 if n_tot >= 1024 * 1024 else 256)
        nb = (n_tot + gt - 1) // gt
        sparse_mla_bwd_v2._run_or_compile(
            v2_entry, "gather",
            (in_s, skv, inv, dkv_f32, bf_kv[:nb], bf_v[:nb], bl_kv[:nb], bl_v[:nb],
             n_tot, gt, 1 if ci == 0 else 0, stream),
        )
        sparse_mla_bwd_v2._run_or_compile(
            v2_entry, "bmerge",
            (bf_kv[:nb], bf_v[:nb], bl_kv[:nb], bl_v[:nb], dkv_f32, nb, 1 if ci == 0 else 0, stream),
        )

    sparse_mla_bwd_v2._run_or_compile(v2_entry, "cast", (dkv_f32, dkv_2d, num_kv, stream))
    d_sink = _run_dsink(entry, attn_sink, lse, delta, T_len, dev, stream)
    return dq, dkv_2d.view_as(kv), d_sink
