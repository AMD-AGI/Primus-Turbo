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

"""Sparse-MLA backward for gfx950 with a scored RoPE tail (DeepSeek-V3.2 / GLM-5.3 form), 64 heads.

Three stages, in chunks of tokens: (1) dq, and P and dS per slot; (2) the per-slot dkv contributions (interm);
(3) a sort of the indices and a gather-reduce of interm per kv row into an fp32 dkv, then a cast to bf16.
The sort and the zeroing of dkv run on a second CUDA stream beside stages 1 and 2. Columns 512..575 of dq and
dkv get the score term only.

Stage 1 is built in sparse_mla_rope_bwd_dq.py, stages 2 and 3 in sparse_mla_rope_bwd_dkv.py; this file keeps
the driver (chunks, streams, scratch) and the d_sink reduction.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.attention.sparse_mla_rope_bwd_dkv import build_dkv_kernels
from primus_turbo.flydsl.attention.sparse_mla_rope_bwd_dq import build_dq_kernels

LOG2E = 1.4426950408889634


def is_rope_bwd_supported() -> bool:
    """True when the installed FlyDSL has the APIs these kernels use (0.3.4.1 and 0.5.4 do)."""
    return (
        T is not None and hasattr(rocdl, "cdna4") and hasattr(fx, "struct") and hasattr(fx, "SharedAllocator")
    )


_KERNEL_CACHE = {}
_AUX_STREAMS = {}

# Scratch bytes of one (token, slot) pair: interm (576 bf16) and one P and one dS value per head (64 bf16 each).
_SLOT_SCRATCH_BYTES = 576 * 2 + 2 * 64 * 2
# Token chunks are whole multiples of this (the 256 CUs of MI350X and MI355X)
_CHUNK_GRAIN = 256


def _build_bwd_kernels(H: int, D_V: int, D_QK: int):
    assert H == 64 and D_V == 512 and D_QK == 576
    D_ROPE = D_QK - D_V
    assert D_ROPE == 64

    launch_dq = build_dq_kernels(H, D_V, D_QK)
    launch_dkv, launch_prep_i16, launch_gather_i16, launch_gather_i16_cz, launch_gather_i32, launch_cast = (
        build_dkv_kernels(H, D_V, D_QK)
    )

    @fx.struct
    class SinkShared:
        red: fx.Array[fx.Float32, 256, 16]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dsink_reduce_kernel(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dSink: fx.Tensor,
        T_len: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SinkShared).peek()
        red_ptr = lds.red.ptr
        h = fx.Int32(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        sink_h = fx.ptr_load(fx.get_iter(Sink) + fx.Int64(h))
        lse_base = fx.get_iter(LSE)
        delta_base = fx.get_iter(Delta)
        c_log2e = fx.Float32(LOG2E)

        num_steps = (T_len + 255) // 256
        acc_init = [fx.Float32(0.0)]
        for st, state in range(0, num_steps, 1, init=acc_init):
            t_idx = fx.Int32(st) * 256 + tid
            acc = state[0]
            if t_idx < T_len:
                off = fx.Int64(t_idx) * H + fx.Int64(h)
                lse_v = fx.ptr_load(lse_base + off)
                del_v = fx.ptr_load(delta_base + off)
                arg = (sink_h - lse_v) * c_log2e
                p_s = fx.Float32(rocdl.exp2(T.f32, arg.ir_value()))
                acc = acc - p_s * del_v
            acc_final = yield [acc]

        fx.ptr_store(acc_final, red_ptr + tid)
        gpu.barrier()
        for stride in range_constexpr(8):
            s = 128 >> stride
            if tid < s:
                v = fx.ptr_load(red_ptr + tid) + fx.ptr_load(red_ptr + (tid + s))
                fx.ptr_store(v, red_ptr + tid)
            gpu.barrier()
        if tid == 0:
            fx.ptr_store(fx.ptr_load(red_ptr), fx.get_iter(dSink) + fx.Int64(h))

    @flyc.jit
    def launch_dsink(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dSink: fx.Tensor,
        T_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dsink_reduce_kernel(Sink, LSE, Delta, dSink, T_len).launch(
            grid=(H, 1, 1), block=(256, 1, 1), stream=stream
        )

    return (
        launch_dq,
        launch_dkv,
        launch_prep_i16,
        launch_gather_i16,
        launch_gather_i16_cz,
        launch_gather_i32,
        launch_cast,
        launch_dsink,
    )


def _get_entry(H, D_V, D_QK, device):
    key = (H, D_V, D_QK, device.index)
    entry = _KERNEL_CACHE.get(key)
    if entry is None:
        (
            launch_dq,
            launch_dkv,
            launch_prep_i16,
            launch_gather_i16,
            launch_gather_i16_cz,
            launch_gather_i32,
            launch_cast,
            launch_dsink,
        ) = _build_bwd_kernels(H, D_V, D_QK)
        entry = {
            "launch_dq": launch_dq,
            "launch_dkv": launch_dkv,
            "launch_prep_i16": launch_prep_i16,
            "launch_gather_i16": launch_gather_i16,
            "launch_gather_i16_cz": launch_gather_i16_cz,
            "launch_gather_i32": launch_gather_i32,
            "launch_cast": launch_cast,
            "launch_dsink": launch_dsink,
            "dq": None,
            "dkv": None,
            "prep_i16": None,
            "gather_i16": None,
            "gather_i16_cz": None,
            "gather_i32": None,
            "cast": None,
            "dsink": None,
        }
        _KERNEL_CACHE[key] = entry
    return entry


def _run_or_compile(entry, name, args):
    fn = entry[name]
    if fn is None:
        entry[name] = flyc.compile(entry["launch_" + name], *args)
    else:
        fn(*args)


def sparse_mla_rope_bwd_flydsl(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """Returns (dq, dkv, d_sink): dq like q, dkv like kv, d_sink (H,) fp32 or None.

    The tokens are processed in chunks whose per-slot scratch (interm, P, dS) fits
    PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB; one token's slots are the smallest chunk."""
    assert q.is_contiguous() and kv.is_contiguous() and o.is_contiguous() and do.is_contiguous()
    assert topk_indices.is_contiguous() and lse.is_contiguous()
    assert q.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16 and topk_indices.dtype == torch.int32
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    D_ROPE = D_QK - D_V
    K_len = topk_indices.shape[1]
    assert K_len % 64 == 0, "topk must be a multiple of 64 (pad with -1)"
    assert o.shape == (T_len, H, D_V) and do.shape == o.shape and lse.shape == (T_len, H)
    if attn_sink is not None:
        assert attn_sink.dtype == torch.float32 and attn_sink.shape == (H,) and attn_sink.is_contiguous()
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)

    kv_orig_shape = kv.shape
    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    dev = q.device
    if T_len == 0:
        d_sink0 = None if attn_sink is None else torch.zeros_like(attn_sink)
        return torch.empty_like(q), torch.zeros_like(kv), d_sink0

    dq = torch.empty_like(q)
    dkv_f32 = torch.empty((num_kv, D_QK), dtype=torch.float32, device=dev)
    dkv_2d = torch.empty((num_kv, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)

    scratch_bytes = envs.PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB << 20
    t_chunk_max = max(1, min(T_len, scratch_bytes // (K_len * _SLOT_SCRATCH_BYTES)))
    if t_chunk_max < T_len and t_chunk_max >= _CHUNK_GRAIN:
        # The dq and interm kernels run one block per token and one block per CU: chunks of whole waves of the grid,
        # of nearly equal size, within the budget (8k: 2 x 4096 instead of 5957 + 2235 tokens)
        cap = t_chunk_max // _CHUNK_GRAIN * _CHUNK_GRAIN
        n_chunks = -(-T_len // cap)
        per_chunk = -(-T_len // n_chunks)
        t_chunk_max = min(cap, -(-per_chunk // _CHUNK_GRAIN) * _CHUNK_GRAIN)
    num_k64_buf = (K_len + 63) // 64
    interm_nope = torch.empty((t_chunk_max, K_len, D_V), dtype=torch.bfloat16, device=dev)
    interm_rope = torch.empty((t_chunk_max, K_len, D_ROPE), dtype=torch.bfloat16, device=dev)
    ds_buf = torch.empty((t_chunk_max, num_k64_buf, 4096), dtype=torch.bfloat16, device=dev)
    p_buf = torch.empty((t_chunk_max, num_k64_buf, 4096), dtype=torch.bfloat16, device=dev)

    main_s = torch.cuda.current_stream(dev)
    aux_s = _AUX_STREAMS.get(dev)
    if aux_s is None:
        aux_s = torch.cuda.Stream(device=dev)
        _AUX_STREAMS[dev] = aux_s

    stream = fx.Stream(main_s)
    aux_fx_stream = fx.Stream(aux_s)
    entry = _get_entry(H, D_V, D_QK, dev)

    if num_kv <= 32768:
        sort_mode = "i16"
        kv_bias = 0
        clamp_zero = 0
        gather_key = "gather_i16"
    elif num_kv <= 65535:
        sort_mode = "i16"
        kv_bias = 32767
        clamp_zero = 0
        gather_key = "gather_i16"
    elif num_kv == 65536:
        sort_mode = "i16"
        kv_bias = 32768
        clamp_zero = 1
        gather_key = "gather_i16_cz"
    else:
        sort_mode = "i32"
        kv_bias = 0
        clamp_zero = 0
        gather_key = "gather_i32"

    key16_buf = (
        torch.empty((t_chunk_max * K_len,), dtype=torch.int16, device=dev) if sort_mode == "i16" else None
    )
    d_sink = torch.empty((H,), dtype=torch.float32, device=dev) if attn_sink is not None else None
    dsink_launched_aux = False

    for chunk_idx, t_start in enumerate(range(0, T_len, t_chunk_max)):
        t_chunk = min(t_chunk_max, T_len - t_start)
        is_last_chunk = (t_start + t_chunk) >= T_len
        inope_slice = interm_nope[:t_chunk]
        irope_slice = interm_rope[:t_chunk]
        ds_slice = ds_buf[:t_chunk]
        p_slice = p_buf[:t_chunk]

        n_total = t_chunk * K_len
        flat_topk = topk_indices[t_start : t_start + t_chunk].reshape(-1)
        # The sort is HBM-bound while dq is LDS/compute-bound: overlap it with dq (not with the
        # HBM-write-bound dkv kernel) at every chunk size where a side stream pays off.
        if n_total >= 512 * 1024:
            ovl_mode = "dq"
        else:
            ovl_mode = "none"

        # Ensure prep_i16 is compiled on main_s before aux_s launch if needed
        if sort_mode == "i16" and entry["prep_i16"] is None and ovl_mode != "none":
            key16_slice = key16_buf[:n_total]
            _run_or_compile(entry, "prep_i16", (flat_topk, key16_slice, n_total, kv_bias, clamp_zero, stream))
            prep_done_on_main = True
        else:
            prep_done_on_main = False

        def _launch_aux_sort():
            aux_s.wait_stream(main_s)
            with torch.cuda.stream(aux_s):
                if chunk_idx == 0:  # noqa: B023
                    dkv_f32.zero_()
                if sort_mode == "i16":
                    key16_slice = key16_buf[:n_total]  # noqa: B023
                    if not prep_done_on_main:  # noqa: B023
                        entry["prep_i16"](flat_topk, key16_slice, n_total, kv_bias, clamp_zero, aux_fx_stream)  # noqa: B023
                    s_kv, s_i64 = torch.sort(key16_slice)
                else:
                    s_kv, s_i64 = torch.sort(flat_topk)  # noqa: B023
                i_data = s_i64.to(torch.int32)
            if chunk_idx == 0:  # noqa: B023
                dkv_f32.record_stream(aux_s)
            flat_topk.record_stream(aux_s)  # noqa: B023
            if key16_buf is not None:
                key16_buf.record_stream(aux_s)
            return s_kv, i_data

        if ovl_mode == "dq":
            # Overlap dkv_f32 zeroing + topk sort on aux_stream concurrently with dq_ds_p + dkv_interm
            sorted_kv, inv_data = _launch_aux_sort()
        elif ovl_mode == "none" and chunk_idx == 0:
            dkv_f32.zero_()

        use_xcd128 = 1 if (num_kv > 49152 and t_chunk >= 1024) else 0
        _run_or_compile(
            entry,
            "dq",
            (
                q,
                kv_2d,
                o,
                do,
                topk_indices,
                lse,
                delta,
                dq,
                ds_slice,
                p_slice,
                t_start,
                t_chunk,
                K_len,
                num_kv * D_QK * 2,
                use_xcd128,
                float(scale),
                stream,
            ),
        )

        if ovl_mode == "dkv":
            # Start the sort after the dq kernel, so that it runs beside the dkv kernel only
            sorted_kv, inv_data = _launch_aux_sort()

        _run_or_compile(
            entry,
            "dkv",
            (
                q,
                do,
                topk_indices,
                ds_slice,
                p_slice,
                inope_slice,
                irope_slice,
                t_start,
                t_chunk,
                K_len,
                stream,
            ),
        )

        if ovl_mode != "none":
            main_s.wait_stream(aux_s)
            sorted_kv.record_stream(main_s)
            inv_data.record_stream(main_s)
        else:
            if sort_mode == "i16":
                key16_slice = key16_buf[:n_total]
                _run_or_compile(
                    entry, "prep_i16", (flat_topk, key16_slice, n_total, kv_bias, clamp_zero, stream)
                )
                sorted_kv, si64 = torch.sort(key16_slice)
            else:
                sorted_kv, si64 = torch.sort(flat_topk)
            inv_data = si64.to(torch.int32)

        if is_last_chunk and attn_sink is not None and entry["dsink"] is not None:
            # d_sink runs on the second stream, beside the gather and the cast
            aux_s.wait_stream(main_s)
            entry["dsink"](attn_sink, lse, delta, d_sink, T_len, aux_fx_stream)
            d_sink.record_stream(aux_s)
            delta.record_stream(aux_s)
            dsink_launched_aux = True

        g_tile = 1024 if n_total >= 12 * 1024 * 1024 else (512 if n_total >= 4 * 1024 * 1024 else 256)
        _run_or_compile(
            entry,
            gather_key,
            (
                inope_slice,
                irope_slice,
                sorted_kv,
                inv_data,
                flat_topk,
                dkv_f32,
                n_total,
                g_tile,
                1 if chunk_idx == 0 else 0,
                kv_bias,
                stream,
            ),
        )

    _run_or_compile(entry, "cast", (dkv_f32, dkv_2d, num_kv, stream))

    if attn_sink is not None:
        if dsink_launched_aux:
            main_s.wait_stream(aux_s)
            d_sink.record_stream(main_s)
        else:
            _run_or_compile(entry, "dsink", (attn_sink, lse, delta, d_sink, T_len, stream))

    return dq, dkv_2d.reshape(kv_orig_shape), d_sink
