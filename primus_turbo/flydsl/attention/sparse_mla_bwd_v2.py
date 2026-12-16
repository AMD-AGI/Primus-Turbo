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

"""High-throughput FlyDSL 0.5.x sparse-MLA backward kernels for gfx950 (MI355X, H=64).

Architecture:
1. _bwd_dq_ds_p_kernel: 4 waves (1 wave/SIMD = 512 vector regs/wave, 0 spills, 144 KB LDS), B_K=64.
   Register-resident Q/dO, 2x8 burst coalesced Phase-0 with NT O loads and inline delta,
   1x16 burst K-load via rocdl.readlane SGPR indices, 3-bit XOR swizzle, 16x16x32 MFMAs,
   2-stage LDS software pipelining, and 128B full-line NT stores for P, dS, and dQ.
2. _bwd_dkv_interm_kernel: 8 waves (2 waves/SIMD, 0 spills, 160 KB LDS), B_K=64.
   Permanent XOR-swizzled Q_lds + dO_lds, cooperative 16 KB dsp_lds, 2-stage dS/P prefetch,
   ds_read_b64_tr_b16, and 128B full-line NT stores to Interm.
3. Deterministic zero-atomic segmented gather-reduce (Pass 1 U16+U4 NT gather + Pass 2
   contiguous boundary-span merge) + stream-overlapped stable sort & d_sink reduction.

The kernels of 1 and 2 are built in sparse_mla_bwd_v2_fused.py, those of 3 in sparse_mla_bwd_v2_dkv.py, the closed-form
window / pool kernels in sparse_mla_bwd_v2_band.py; this file keeps the drivers and the d_sink reduction.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from primus_turbo.flydsl.attention.sparse_mla_bwd_v2_band import build_band_kernels
from primus_turbo.flydsl.attention.sparse_mla_bwd_v2_dkv import build_dkv_kernels
from primus_turbo.flydsl.attention.sparse_mla_bwd_v2_fused import build_fused_kernels
from primus_turbo.flydsl.attention.sparse_mla_bwd_v2_swa import build_swa_kernels

_LOG2E = 1.4426950408889634
_KERNEL_CACHE: dict = {}
_AUX_STREAMS: dict = {}
# FP contraction only (no reassociation/unsafe-math): contracts mul+add into FMA in the dQ/P/dS kernels.
_COMPILE_HINTS: dict = {
    "dq_swa": {"fastmath": "contract"},
    "dq_swa_dsp": {"fastmath": "contract"},
}

# Cap intermediate workspace to ~68M slots (~68 GiB fused / ~87 GiB split on MI355X).
_MAX_INTERM_SLOTS = 68 * 1024 * 1024


def supports_v2_flydsl() -> bool:
    """True when the installed FlyDSL has the APIs these kernels use (0.3.4.1 and 0.5.4 do)."""
    return (
        hasattr(fx, "struct")
        and hasattr(fx, "SharedAllocator")
        and hasattr(fx, "generic_load")
        and hasattr(fx, "generic_store")
        and hasattr(rocdl, "cdna4")
    )


def _build_split_kernels(H: int, D_V: int, D_QK: int):
    assert H == 64 and D_V == 512 and D_QK >= D_V

    launch_dq, launch_dq_swa, launch_fused, launch_dkv = build_fused_kernels(H, D_V, D_QK)
    launch_dq_swa_dsp, launch_dq_swa_dq = build_swa_kernels(H, D_V, D_QK)
    launch_gather, launch_bmerge, launch_cast = build_dkv_kernels(H, D_V, D_QK)
    launch_dkv_swa_d256, launch_dkv_swa_d128, launch_dkv_pool_d256, launch_dkv_pool_reduce = (
        build_band_kernels(H, D_V, D_QK)
    )

    @fx.struct
    class SinkP1Shared:
        red: fx.Array[fx.Float32, 256, 16]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dsink_split_kernel(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        Partial: fx.Tensor,
        T_len: fx.Int32,
    ):
        """Pass 1: 100% coalesced reads of LSE/Delta[t, h] across 64-token blocks -> Partial[b, 64]."""
        lds = fx.SharedAllocator().allocate(SinkP1Shared).peek()
        red_ptr = lds.red.ptr
        b = fx.Int32(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        head = tid % H
        sink_h = fx.ptr_load(fx.get_iter(Sink) + fx.Int64(head))
        lse_base = fx.get_iter(LSE)
        delta_base = fx.get_iter(Delta)
        c_log2e = fx.Float32(_LOG2E)
        total_elems = fx.Int64(T_len) * H
        base = fx.Int64(b) * (64 * H) + fx.Int64(tid)

        acc = fx.Float32(0.0)
        for s in range_constexpr(16):  # 64 * 64 / 256 = 16 steps
            g = base + fx.Int64(s * 256)
            if g < total_elems:
                lse_v = fx.ptr_load(lse_base + g)
                del_v = fx.ptr_load(delta_base + g)
                p_s = fx.Float32(rocdl.exp2(T.f32, ((sink_h - lse_v) * c_log2e).ir_value()))
                acc = acc + p_s * del_v

        fx.ptr_store(acc, red_ptr + tid)
        gpu.barrier()
        if tid < H:
            psum = (
                fx.ptr_load(red_ptr + tid)
                + fx.ptr_load(red_ptr + (tid + H))
                + fx.ptr_load(red_ptr + (tid + 2 * H))
                + fx.ptr_load(red_ptr + (tid + 3 * H))
            )
            fx.ptr_store(psum, fx.get_iter(Partial) + fx.Int64(b) * H + fx.Int64(tid))

    @fx.struct
    class SinkP2Shared:
        red: fx.Array[fx.Float32, 512, 16]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def _dsink_final_kernel(
        Partial: fx.Tensor,
        dSink: fx.Tensor,
        n_blk: fx.Int32,
    ):
        """Pass 2: deterministic 8-way-per-head reduction of Partial[0..n_blk-1, h] -> dSink[h] = -sum.

        Eight 64-lane groups (sub = tid // H) each sum every 8th row (64-head coalesced loads) and
        group 0 combines them through LDS; the split and add order are fixed, so it is deterministic.
        """
        lds = fx.SharedAllocator().allocate(SinkP2Shared).peek()
        red_ptr = lds.red.ptr
        tid = fx.Int32(gpu.thread_idx.x)
        h = tid % H
        sub = tid // H  # 0..7
        part_base = fx.get_iter(Partial)
        nb8 = (n_blk + 7) // 8
        acc_init = [fx.Float32(0.0)]
        for j, st in range(0, nb8, 1, init=acc_init):
            b = fx.Int32(j) * 8 + sub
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
                + fx.ptr_load(red_ptr + (tid + 4 * H))
                + fx.ptr_load(red_ptr + (tid + 5 * H))
                + fx.ptr_load(red_ptr + (tid + 6 * H))
                + fx.ptr_load(red_ptr + (tid + 7 * H))
            )
            fx.ptr_store(fx.Float32(0.0) - total, fx.get_iter(dSink) + fx.Int64(h))

    @flyc.jit
    def launch_dsink_p1(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        Partial: fx.Tensor,
        T_len: fx.Int32,
        n_blk: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dsink_split_kernel(Sink, LSE, Delta, Partial, T_len).launch(
            grid=(n_blk, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_dsink_p2(
        Partial: fx.Tensor,
        dSink: fx.Tensor,
        n_blk: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dsink_final_kernel(Partial, dSink, n_blk).launch(grid=(1, 1, 1), block=(512, 1, 1), stream=stream)

    return (
        launch_dq,
        launch_dq_swa,
        launch_dq_swa_dsp,
        launch_dq_swa_dq,
        launch_fused,
        launch_dkv,
        launch_dkv_swa_d256,
        launch_dkv_swa_d128,
        launch_dkv_pool_d256,
        launch_dkv_pool_reduce,
        launch_gather,
        launch_bmerge,
        launch_cast,
        launch_dsink_p1,
        launch_dsink_p2,
    )


def _get_entry(H: int, D_V: int, D_QK: int):
    key = ("v2", H, D_V, D_QK)
    entry = _KERNEL_CACHE.get(key)
    if entry is None:
        (
            launch_dq,
            launch_dq_swa,
            launch_dq_swa_dsp,
            launch_dq_swa_dq,
            launch_fused,
            launch_dkv,
            launch_dkv_swa_d256,
            launch_dkv_swa_d128,
            launch_dkv_pool_d256,
            launch_dkv_pool_reduce,
            launch_gather,
            launch_bmerge,
            launch_cast,
            launch_dsink_p1,
            launch_dsink_p2,
        ) = _build_split_kernels(H, D_V, D_QK)
        entry = {
            "launch_dq": launch_dq,
            "launch_dq_swa": launch_dq_swa,
            "launch_dq_swa_dsp": launch_dq_swa_dsp,
            "launch_dq_swa_dq": launch_dq_swa_dq,
            "launch_fused": launch_fused,
            "launch_dkv": launch_dkv,
            "launch_dkv_swa_d256": launch_dkv_swa_d256,
            "launch_dkv_swa_d128": launch_dkv_swa_d128,
            "launch_dkv_pool_d256": launch_dkv_pool_d256,
            "launch_dkv_pool_reduce": launch_dkv_pool_reduce,
            "launch_gather": launch_gather,
            "launch_bmerge": launch_bmerge,
            "launch_cast": launch_cast,
            "launch_dsink_p1": launch_dsink_p1,
            "launch_dsink_p2": launch_dsink_p2,
            "dq": None,
            "dq_swa": None,
            "dq_swa_dsp": None,
            "dq_swa_dq": None,
            "fused": None,
            "dkv": None,
            "dkv_swa_d256": None,
            "dkv_swa_d128": None,
            "dkv_pool_d256": None,
            "dkv_pool_reduce": None,
            "gather": None,
            "bmerge": None,
            "cast": None,
            "dsink_p1": None,
            "dsink_p2": None,
        }
        _KERNEL_CACHE[key] = entry
    return entry


def _run_or_compile(entry: dict, name: str, args: tuple):
    fn = entry[name]
    if fn is None:
        hints = _COMPILE_HINTS.get(name)
        if hints:
            with CompilationContext.compile_hints(hints):
                fn = flyc.compile(entry["launch_" + name], *args)
        else:
            fn = flyc.compile(entry["launch_" + name], *args)
        entry[name] = fn
    fn(*args)


def _run_dsink(entry: dict, attn_sink, lse, delta, T_len: int, H: int, dev, stream):
    d_sink = torch.empty((H,), dtype=torch.float32, device=dev)
    n_blk = (T_len + 63) // 64
    partial = torch.empty((n_blk, H), dtype=torch.float32, device=dev)
    _run_or_compile(entry, "dsink_p1", (attn_sink, lse, delta, partial, T_len, n_blk, stream))
    _run_or_compile(entry, "dsink_p2", (partial, d_sink, n_blk, stream))
    return d_sink


def sparse_mla_bwd_v2_swa(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """V2 KV-centric SWA backward for pure sliding-window (num_kv == T, topk == 128, H == 64).

    Eliminates the 17.2 GB Interm write+read roundtrip:
    1. _bwd_dq_ds_p_kernel computes dQ, delta, dS[T, 128, 64], P[T, 128, 64] (2.15 GB at T=64k).
    2. KV-centric _bwd_dkv_swa_d{128,256}_kernel accumulates dKV directly in fp32 and stores bf16.
    """
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    K_len = topk_indices.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)

    kv_2d = kv.reshape(-1, D_QK)
    dev = q.device
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()

    dq = torch.empty_like(q)
    dkv_2d = torch.empty((T_len, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)
    ds_buf = torch.empty((T_len, K_len, H), dtype=torch.bfloat16, device=dev)
    p_buf = torch.empty((T_len, K_len, H), dtype=torch.bfloat16, device=dev)

    stream = fx.Stream(torch.cuda.current_stream(dev))
    entry = _get_entry(H, D_V, D_QK)

    if K_len <= 128:
        # Two-kernel 2-WG/CU split: P/dS/delta first, then dQ = dS @ K.
        num_kv = int(kv_2d.shape[0])
        _run_or_compile(
            entry,
            "dq_swa_dsp",
            (
                q,
                kv_2d,
                do_lora,
                topk_indices,
                lse,
                delta,
                ds_buf,
                p_buf,
                0,
                T_len,
                K_len,
                num_kv,
                float(scale),
                stream,
            ),
        )
        _run_or_compile(
            entry,
            "dq_swa_dq",
            (
                kv_2d,
                topk_indices,
                ds_buf,
                dq,
                0,
                T_len,
                K_len,
                num_kv,
                stream,
            ),
        )
    else:
        _run_or_compile(
            entry,
            "dq",
            (
                q,
                kv_2d,
                o,
                do_lora,
                topk_indices,
                lse,
                delta,
                dq,
                ds_buf,
                p_buf,
                0,
                T_len,
                K_len,
                float(scale),
                1,
                stream,
            ),
        )
    swa_name = "dkv_swa_d128" if T_len <= 10240 else "dkv_swa_d256"
    _run_or_compile(entry, swa_name, (q, do_lora, ds_buf, p_buf, dkv_2d, T_len, K_len, stream))

    d_sink = (
        _run_dsink(entry, attn_sink, lse, delta, T_len, H, dev, stream) if attn_sink is not None else None
    )
    return dq, dkv_2d.unsqueeze(1), d_sink


def sparse_mla_bwd_v2_cr128(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """V2 KV-centric SWA + direct causal-pool backward for deterministic HCA (cr>=64, H==64).

    Eliminates Interm, sort, and segmented gather completely:
    1. _bwd_dq_ds_p_kernel computes dQ, delta, dS[T, K, 64], P[T, K, 64].
    2. _bwd_dkv_swa_d{128,256}_kernel writes local window dKV[0:T] directly in bf16.
    3. _bwd_dkv_pool_d256_kernel + _dkv_pool_reduce_kernel writes pool dKV[T:T+npool] deterministically.
    """
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    K_len = topk_indices.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)

    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    npool = num_kv - T_len
    cr_pool = T_len // npool
    dev = q.device
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()

    dq = torch.empty_like(q)
    dkv_2d = torch.empty((num_kv, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)
    ds_buf = torch.empty((T_len, K_len, H), dtype=torch.bfloat16, device=dev)
    p_buf = torch.empty((T_len, K_len, H), dtype=torch.bfloat16, device=dev)

    # Choose n_splits (multiple of 8 for balanced XCD assignment) to keep tail effect tiny
    n_splits = 512 if T_len >= 49152 else (256 if T_len >= 12288 else 128)
    max_splits = max(8, ((T_len // 64) // 8) * 8)
    n_splits = min(n_splits, max_splits)
    t_step = (T_len + n_splits - 1) // n_splits
    s_end = (T_len + t_step - 1) // t_step
    partial = torch.empty((n_splits, npool, D_V), dtype=torch.float32, device=dev)

    stream = fx.Stream(torch.cuda.current_stream(dev))
    entry = _get_entry(H, D_V, D_QK)

    _run_or_compile(
        entry,
        "dq",
        (
            q,
            kv_2d,
            o,
            do_lora,
            topk_indices,
            lse,
            delta,
            dq,
            ds_buf,
            p_buf,
            0,
            T_len,
            K_len,
            float(scale),
            1,
            stream,
        ),
    )
    swa_name = "dkv_swa_d128" if T_len <= 10240 else "dkv_swa_d256"
    _run_or_compile(entry, swa_name, (q, do_lora, ds_buf, p_buf, dkv_2d, T_len, K_len, stream))
    _run_or_compile(
        entry,
        "dkv_pool_d256",
        (q, do_lora, ds_buf, p_buf, partial, T_len, K_len, npool, cr_pool, n_splits, t_step, stream),
    )
    _run_or_compile(
        entry,
        "dkv_pool_reduce",
        (partial, dkv_2d, T_len, npool, cr_pool, s_end, t_step, stream),
    )

    d_sink = (
        _run_dsink(entry, attn_sink, lse, delta, T_len, H, dev, stream) if attn_sink is not None else None
    )
    return dq, dkv_2d.unsqueeze(1), d_sink


def run_fused_dq_interm(q, kv, o, do, topk_indices, lse, delta, dq, interm, scale, stream):
    """Run the V2 fused dQ + dKV_interm kernel (producing dq, delta, and interm in one pass)."""
    T_len, H, D_QK = q.shape
    D_V = interm.shape[-1]
    K_len = topk_indices.shape[1]
    kv_2d = kv.reshape(-1, D_QK)
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()
    entry = _get_entry(H, D_V, D_QK)
    _run_or_compile(
        entry,
        "fused",
        (
            q,
            kv_2d,
            o,
            do_lora,
            topk_indices,
            lse,
            delta,
            dq,
            interm,
            0,
            T_len,
            K_len,
            float(scale),
            1,
            int(kv_2d.shape[0]),
            fx.Stream(stream),
        ),
    )


def sparse_mla_bwd_v2_split(
    q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None, use_fused=False
):
    """V2 backward (split or fused dQ+Interm) + deterministic segmented gather for H=64, D_V=512."""
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    K_len = topk_indices.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)

    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    dev = q.device
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()

    dq = torch.empty_like(q)
    dkv_f32 = torch.empty((num_kv, D_V), dtype=torch.float32, device=dev)
    dkv_2d = torch.empty((num_kv, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)

    t_chunk_max = max(1, min(T_len, _MAX_INTERM_SLOTS // max(K_len, 1)))
    interm = torch.empty((t_chunk_max, K_len, D_V), dtype=torch.bfloat16, device=dev)
    if not use_fused:
        ds_buf = torch.empty((t_chunk_max, K_len, H), dtype=torch.bfloat16, device=dev)
        p_buf = torch.empty((t_chunk_max, K_len, H), dtype=torch.bfloat16, device=dev)

    main_s = torch.cuda.current_stream(dev)
    aux_s = _AUX_STREAMS.get(dev)
    if aux_s is None:
        aux_s = torch.cuda.Stream(device=dev)
        _AUX_STREAMS[dev] = aux_s

    stream = fx.Stream(main_s)
    entry = _get_entry(H, D_V, D_QK)

    # 16-bit sort keys while num_kv fits them: kv - bias, with -1 slots on -32768 - bias (sorted first, as before)
    use_i16_sort = num_kv <= 65535
    sort_bias = 0 if num_kv <= 32767 else 32767

    max_n_total = t_chunk_max * K_len
    max_g_tile = 1024 if max_n_total >= 8 * 1024 * 1024 else (512 if max_n_total >= 1024 * 1024 else 256)
    max_n_blocks = (max_n_total + max_g_tile - 1) // max_g_tile
    b_first_kv = torch.empty((max_n_blocks,), dtype=torch.int32, device=dev)
    b_last_kv = torch.empty((max_n_blocks,), dtype=torch.int32, device=dev)
    b_first_val = torch.empty((max_n_blocks, D_V), dtype=torch.float32, device=dev)
    b_last_val = torch.empty((max_n_blocks, D_V), dtype=torch.float32, device=dev)

    for chunk_idx, t_start in enumerate(range(0, T_len, t_chunk_max)):
        t_chunk = min(t_chunk_max, T_len - t_start)
        interm_slice = interm[:t_chunk]

        n_total = t_chunk * K_len
        use_ovl = n_total >= 512 * 1024

        if use_ovl:
            aux_s.wait_stream(main_s)
            with torch.cuda.stream(aux_s):
                if chunk_idx == 0:
                    dkv_f32.zero_()
                flat_topk = topk_indices[t_start : t_start + t_chunk].reshape(-1)
                if use_i16_sort:
                    keys = (flat_topk - sort_bias) if sort_bias else flat_topk
                    sv16, si64 = torch.sort(keys.to(torch.int16), stable=True)
                    sorted_kv = sv16.to(torch.int32)
                    if sort_bias:
                        sorted_kv += sort_bias
                else:
                    sorted_kv, si64 = torch.sort(flat_topk, stable=True)
                inv_data = si64.to(torch.int32)
            if chunk_idx == 0:
                dkv_f32.record_stream(aux_s)
        elif chunk_idx == 0:
            dkv_f32.zero_()

        if use_fused:
            _run_or_compile(
                entry,
                "fused",
                (
                    q,
                    kv_2d,
                    o,
                    do_lora,
                    topk_indices,
                    lse,
                    delta,
                    dq,
                    interm_slice,
                    t_start,
                    t_chunk,
                    K_len,
                    float(scale),
                    0,
                    num_kv,
                    stream,
                ),
            )
        else:
            ds_slice = ds_buf[:t_chunk]
            p_slice = p_buf[:t_chunk]
            _run_or_compile(
                entry,
                "dq",
                (
                    q,
                    kv_2d,
                    o,
                    do_lora,
                    topk_indices,
                    lse,
                    delta,
                    dq,
                    ds_slice,
                    p_slice,
                    t_start,
                    t_chunk,
                    K_len,
                    float(scale),
                    0,
                    stream,
                ),
            )
            _run_or_compile(
                entry,
                "dkv",
                (q, do_lora, topk_indices, ds_slice, p_slice, interm_slice, t_start, t_chunk, K_len, stream),
            )

        if use_ovl:
            main_s.wait_stream(aux_s)
            sorted_kv.record_stream(main_s)
            inv_data.record_stream(main_s)
        else:
            flat_topk = topk_indices[t_start : t_start + t_chunk].reshape(-1)
            if use_i16_sort:
                keys = (flat_topk - sort_bias) if sort_bias else flat_topk
                sv16, si64 = torch.sort(keys.to(torch.int16), stable=True)
                sorted_kv = sv16.to(torch.int32)
                if sort_bias:
                    sorted_kv += sort_bias
            else:
                sorted_kv, si64 = torch.sort(flat_topk, stable=True)
            inv_data = si64.to(torch.int32)

        g_tile = 1024 if n_total >= 8 * 1024 * 1024 else (512 if n_total >= 1024 * 1024 else 256)
        n_blocks = (n_total + g_tile - 1) // g_tile
        if n_blocks > b_first_kv.shape[0]:
            b_first_kv = torch.empty((n_blocks,), dtype=torch.int32, device=dev)
            b_last_kv = torch.empty((n_blocks,), dtype=torch.int32, device=dev)
            b_first_val = torch.empty((n_blocks, D_V), dtype=torch.float32, device=dev)
            b_last_val = torch.empty((n_blocks, D_V), dtype=torch.float32, device=dev)

        is_first = 1 if chunk_idx == 0 else 0
        _run_or_compile(
            entry,
            "gather",
            (
                interm_slice,
                sorted_kv,
                inv_data,
                dkv_f32,
                b_first_kv,
                b_first_val,
                b_last_kv,
                b_last_val,
                n_total,
                g_tile,
                is_first,
                stream,
            ),
        )
        _run_or_compile(
            entry,
            "bmerge",
            (b_first_kv, b_first_val, b_last_kv, b_last_val, dkv_f32, n_blocks, is_first, stream),
        )

    _run_or_compile(entry, "cast", (dkv_f32, dkv_2d, num_kv, stream))
    d_sink = (
        _run_dsink(entry, attn_sink, lse, delta, T_len, H, dev, stream) if attn_sink is not None else None
    )
    return dq, dkv_2d.unsqueeze(1), d_sink
