###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

"""dsv4s: smaller-output-tile variants of the dsv4up block-FP8 GEMM (gfx1250, Gluon).

Same math and the same per-output K order as dsv4up (wmma_scaled 16x16x128 per 128-wide K chunk, chunks in
ascending K, one fp32 accumulator per output), same packed scale format (gemm_fp8blk_utils: [rows/128, K*4] uint8), so
outputs are bit-identical to dsv4up; more output tiles for small-grid shapes, so more CUs have work.
Tiles (BLOCK_M x BLOCK_N x BK, 3 data slots): 256x128x256 and 128x256x256.
Main loop: upstream gemm_warp_pipeline_cdna5.py mxfp8_gemm_warp_pipeline_bk512 (five-stage warp pipeline, NS data
slots), cluster = 1 (cluster arrive/wait dropped), packed dsv4up scales instead of raw [M, K/32].
"""

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

from primus_turbo.gluon import tdm_cwsr as _tdm_cwsr  # noqa: F401  (CWSR-safe TDM issue hook)
from primus_turbo.gluon.gemm.gemm_fp8blk_kernel import _nb_content_key  # Scheme 4 content key (dsv4up's)

TILES = {
    "256x128s3": (256, 128, 256, 3),
    "128x256s3": (128, 256, 256, 3),
}  # (BM, BN, BK, data slots)


@gluon.jit
def _nb_hash_bit(idx, k):
    """Sign scheme (ops/scheme2.py _hash_bit): counter-hash bit (int32 0/1) of index idx under key k (int32 bits)."""
    x = idx.to(gl.uint32) + k.to(gl.uint32, bitcast=True)
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = (x >> 16) ^ x
    return (x & 1).to(gl.int32)


@gluon.jit
def _nb_fmix(x):
    """murmur3 fmix32 of a uint32 scalar."""
    x = x ^ (x >> 16)
    x = x * 0x85EBCA6B
    x = x ^ (x >> 13)
    x = x * 0xC2B2AE35
    x = x ^ (x >> 16)
    return x


@gluon.jit
def _nb_tile_bit(g, tm, tn, k):
    """Scheme 4 tile sign (int32 0/1) of output tile (g, tm, tn) under key k (as dsv4up's; scheme2.tile_bits)."""
    h = _nb_fmix(g.to(gl.uint32) ^ 0x9E3779B9)
    h = _nb_fmix(h ^ tm.to(gl.uint32))
    h = _nb_fmix(h ^ tn.to(gl.uint32))
    x = _nb_fmix(k.to(gl.uint32, bitcast=True) ^ h)
    return (x & 1).to(gl.int32)


@gluon.jit
def _nb_neg8(x):
    """FP8 tensor x with every sign bit flipped (XOR 0x80; exact)."""
    return (x.to(gl.uint8, bitcast=True) ^ 0x80).to(x.dtype, bitcast=True)


@gluon.jit
def _chiplet(pid, num_workgroups, num_xcds: gl.constexpr):
    xcd = pid % num_xcds
    pos_in_xcd = pid // num_xcds
    min_per_xcd = num_workgroups // num_xcds
    extra_sms = num_workgroups % num_xcds
    offset = xcd * min_per_xcd + min(xcd, extra_sms)
    return offset + pos_in_xcd


@gluon.jit
def _pids(
    M: gl.constexpr,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    GRID_MN: gl.constexpr,
    GROUP_M: gl.constexpr,
):
    pid = gl.program_id(axis=0)
    num_pid_m: gl.constexpr = M // BLOCK_M
    num_pid_n: gl.constexpr = N // BLOCK_N
    pid = _chiplet(pid, GRID_MN, 8)
    num_pid_in_group: gl.constexpr = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + pid % num_pid_in_group % group_size_m
    pid_n = pid % num_pid_in_group // group_size_m
    return pid_m, pid_n


@gluon.jit
def _refill(
    a_desc,
    b_desc,
    as_desc,
    bs_desc,
    a_buf,
    b_buf,
    as_buf,
    bs_buf,
    slot: gl.constexpr,
    BK: gl.constexpr,
):
    tdm.async_load(a_desc, dest=a_buf.index(slot), warp_used_hint=0b00001111)
    tdm.async_load(b_desc, dest=b_buf.index(slot), warp_used_hint=0b00001111)
    tdm.async_load_fused(
        [(as_desc, as_buf.index(slot), 0b00000011), (bs_desc, bs_buf.index(slot), 0b00001100)]
    )
    a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, BK])
    b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, BK])
    as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, BK * 4])  # packed: 4 B per K column
    bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, BK * 4])
    return a_desc, b_desc, as_desc, bs_desc


@gluon.jit
def _scale(
    buf, slot: gl.constexpr, start_k: gl.constexpr, LAYOUT: gl.constexpr, ROWS: gl.constexpr, BK: gl.constexpr
):
    # packed [ROWS/128, BK/32*128] (one BK-wide K step) -> logical [ROWS, BK/32] block-32 scales; 4 per 128 chunk
    s = (
        buf.index(slot)
        .reshape((ROWS // 128, BK // 128, 32, 4, 4))
        .permute((0, 3, 2, 1, 4))
        .reshape((ROWS, BK // 32))
    )
    return s.slice(start_k, 4, 1).load(layout=LAYOUT)


@gluon.jit
def _chunk_load(
    a_buf,
    b_buf,
    as_buf,
    bs_buf,
    slot: gl.constexpr,
    k: gl.constexpr,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    sa: gl.constexpr,
    sb: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BK: gl.constexpr,
):
    a = a_buf.index(slot).slice(k, 128, 1).load(layout=dot_a)
    as_ = _scale(as_buf, slot, k // 32, sa, BLOCK_M, BK)
    b = b_buf.index(slot).slice(k, 128, 1).permute([1, 0]).load(layout=dot_b)
    bs = _scale(bs_buf, slot, k // 32, sb, BLOCK_N, BK)
    return a, as_, b, bs


@gluon.jit
def _step(
    a_buf,
    b_buf,
    as_buf,
    bs_buf,
    slot: gl.constexpr,
    a_desc,
    b_desc,
    as_desc,
    bs_desc,
    acc,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    sa: gl.constexpr,
    sb: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BK: gl.constexpr,
    NS: gl.constexpr,
    XA: gl.constexpr = 0,
):
    # upstream _mxfp8_tiled_bk512_five, 1 CTA: consume slot (its K chunks in order), then refill it NS steps ahead.
    # XA (Scheme 4, in-kernel alternation on A; a step starts at a multiple of 256 = 2 K-blocks): 1 XOR the odd
    # 128-K chunk (Scheme 1), 2 XOR the even chunk (Scheme 1 on -A).
    gl.static_assert(XA == 0 or BK == 256, "sign scheme: the XA chunk parity of _step needs BK == 256")
    tdm.async_wait(3 * (NS - 1))
    with gl.amd.warp_pipeline_stage("s_stage0_load_k0", phase_gap=1):
        a0, as0, b0, bs0 = _chunk_load(
            a_buf, b_buf, as_buf, bs_buf, slot, 0, dot_a, dot_b, sa, sb, BLOCK_M, BLOCK_N, BK
        )
        if XA == 2:
            a0 = _nb_neg8(a0)
    with gl.amd.warp_pipeline_stage("s_stage1_compute_k0"):
        acc = gl.amd.cdna5.wmma_scaled(a0, as0, "e4m3", b0, bs0, "e4m3", acc)
    with gl.amd.warp_pipeline_stage("s_stage2_load_k1"):
        a1, as1, b1, bs1 = _chunk_load(
            a_buf, b_buf, as_buf, bs_buf, slot, 128, dot_a, dot_b, sa, sb, BLOCK_M, BLOCK_N, BK
        )
        if XA == 1:
            a1 = _nb_neg8(a1)
    with gl.amd.warp_pipeline_stage("s_stage3_compute_k1"):
        acc = gl.amd.cdna5.wmma_scaled(a1, as1, "e4m3", b1, bs1, "e4m3", acc)
    with gl.amd.warp_pipeline_stage("s_stage4_refill"):
        a_desc, b_desc, as_desc, bs_desc = _refill(
            a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, as_buf, bs_buf, slot, BK
        )
    return a_desc, b_desc, as_desc, bs_desc, acc


@gluon.jit
def _tail(
    a_buf,
    b_buf,
    as_buf,
    bs_buf,
    slot: gl.constexpr,
    acc,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    sa: gl.constexpr,
    sb: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BK: gl.constexpr,
    XA: gl.constexpr = 0,
):
    gl.static_assert(XA == 0 or BK == 256, "sign scheme: the XA chunk parity of _tail needs BK == 256")
    for k in gl.static_range(0, BK, 128):
        with gl.amd.warp_pipeline_stage("s_tail_load"):
            a, as_, b, bs = _chunk_load(
                a_buf, b_buf, as_buf, bs_buf, slot, k, dot_a, dot_b, sa, sb, BLOCK_M, BLOCK_N, BK
            )
            if (XA == 1 and (k // 128) % 2 == 1) or (XA == 2 and (k // 128) % 2 == 0):
                a = _nb_neg8(a)
        with gl.amd.warp_pipeline_stage("s_tail_compute"):
            acc = gl.amd.cdna5.wmma_scaled(a, as_, "e4m3", b, bs, "e4m3", acc)
    return acc


@gluon.jit
def _epi(
    c_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    stride_cm: gl.constexpr,
    row0,
    col0,
    acc,
    c_shared,
    c_layout: gl.constexpr,
    WMMA: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    ACCUM: gl.constexpr,
    gm0=0,
    gn0=0,
    nb_key_a=None,
    nb_key_b=None,
    nb_glob=None,
    NB_ROWS: gl.constexpr = 0,
    NB_OUT: gl.constexpr = 0,
    nb_sg=0,
    NB_TS: gl.constexpr = 0,
):
    # one LDS tile, TDM store (beta = 1: TDM-load the old C tile, add in fp32, one rounding)
    # NB_OUT (sign scheme, as dsv4up's _store_half): output sign of row m / column n of the GEMM (gm0 / gn0: the
    # tile's first row / column in the unsplit GEMM) = glob ^ hash(m, key_a) ^ hash(n, key_b); applied to the fp32
    # accumulator before a beta-1 add, else to the sign bit of the rounded value.
    c_desc = tdm.make_tensor_descriptor(
        base=c_ptr, shape=(M, N), strides=(stride_cm, 1), block_shape=(BLOCK_M, BLOCK_N), layout=c_layout
    )
    out = acc
    if NB_OUT:
        nb_m = gm0 + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA))
        nb_n = gn0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, WMMA))
        if NB_ROWS:
            nb_r = _nb_hash_bit(nb_m, nb_key_a) ^ nb_glob
            nb_c = _nb_hash_bit(nb_n, nb_key_b)
        elif NB_TS:
            nb_r = nb_m * 0 + (nb_glob ^ nb_sg)  # Scheme 4: -S1(-A) on sigma = -1 tiles
            nb_c = nb_n * 0
        else:
            nb_r = nb_m * 0 + nb_glob
            nb_c = nb_n * 0
    if ACCUM:
        if NB_OUT:  # unsign the fp32 accumulator BEFORE the old C enters
            out = (
                (out.to(gl.int32, bitcast=True) ^ gl.expand_dims(nb_r << 31, 1)) ^ gl.expand_dims(nb_c << 31, 0)
            ).to(gl.float32, bitcast=True)
        gl.barrier()
        tdm.async_load(c_desc, [row0, col0], c_shared)
        tdm.async_wait(0)
        gl.barrier()
        old = c_shared.load(layout=WMMA)
        gl.barrier()
        out = out + old.to(gl.float32)
        c_shared.store(out.to(c_ptr.type.element_ty))
    elif NB_OUT:
        cv = out.to(c_ptr.type.element_ty)
        if c_ptr.type.element_ty.primitive_bitwidth == 16:
            mr = gl.expand_dims((nb_r << 15).to(gl.int16), 1)
            mc = gl.expand_dims((nb_c << 15).to(gl.int16), 0)
            cv = ((cv.to(gl.int16, bitcast=True) ^ mr) ^ mc).to(c_ptr.type.element_ty, bitcast=True)
        else:
            mr = gl.expand_dims(nb_r << 31, 1)
            mc = gl.expand_dims(nb_c << 31, 0)
            cv = ((cv.to(gl.int32, bitcast=True) ^ mr) ^ mc).to(c_ptr.type.element_ty, bitcast=True)
        c_shared.store(cv)
    else:
        c_shared.store(out.to(c_ptr.type.element_ty))
    tdm.async_store(c_desc, [row0, col0], c_shared)
    tdm.async_wait(0)


@gluon.jit
def _nb_mainloop(
    a_buf,
    b_buf,
    as_buf,
    bs_buf,
    a_desc,
    b_desc,
    as_desc,
    bs_desc,
    acc,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    sa: gl.constexpr,
    sb: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    K: gl.constexpr,
    BK: gl.constexpr,
    NS: gl.constexpr,
    XA: gl.constexpr,
):
    # Scheme 4 (NB_TS): one copy of the kernel's main loop + drain per value of the tile sign (XA as in _step)
    iter_max: gl.constexpr = K // BK
    n_main: gl.constexpr = iter_max - NS
    gl.static_assert(6 % NS == 0)
    for _ in range(0, n_main // 6):
        for inner in gl.static_range(6):
            a_desc, b_desc, as_desc, bs_desc, acc = _step(
                a_buf,
                b_buf,
                as_buf,
                bs_buf,
                inner % NS,
                a_desc,
                b_desc,
                as_desc,
                bs_desc,
                acc,
                dot_a,
                dot_b,
                sa,
                sb,
                BLOCK_M,
                BLOCK_N,
                BK,
                NS,
                XA,
            )
    for r in gl.static_range(n_main % 6):
        a_desc, b_desc, as_desc, bs_desc, acc = _step(
            a_buf,
            b_buf,
            as_buf,
            bs_buf,
            r % NS,
            a_desc,
            b_desc,
            as_desc,
            bs_desc,
            acc,
            dot_a,
            dot_b,
            sa,
            sb,
            BLOCK_M,
            BLOCK_N,
            BK,
            NS,
            XA,
        )
    for t in gl.static_range(NS):  # drain: the last NS K steps, no refill
        tdm.async_wait(3 * (NS - 1 - t))
        acc = _tail(
            a_buf, b_buf, as_buf, bs_buf, (n_main + t) % NS, acc, dot_a, dot_b, sa, sb, BLOCK_M, BLOCK_N, BK, XA
        )
    return acc


@gluon.jit(do_not_specialize=["nb_key_a", "nb_key_b", "nb_glob"])
def dsv4s_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    stride_am: gl.constexpr,
    stride_bn: gl.constexpr,
    stride_cm: gl.constexpr,
    stride_scale_a: gl.constexpr,
    stride_scale_b: gl.constexpr,
    GRID_MN: gl.constexpr,
    SHARED_A: gl.constexpr,
    SHARED_B: gl.constexpr,
    SHARED_AS: gl.constexpr,
    SHARED_BS: gl.constexpr,
    WMMA: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BK: gl.constexpr,
    NS: gl.constexpr,
    ACCUM: gl.constexpr,
    GROUP_M: gl.constexpr = 4,
    c1_ptr=None,
    stride_c1m: gl.constexpr = 0,
    SPLIT_AXIS: gl.constexpr = 0,
    SPLIT0: gl.constexpr = 0,
    NUMBUG_CNEG: gl.constexpr = 0,  # sign scheme: selects the compile that gets C-neg on every WMMA (ops/scheme2.py)
    nb_key_a=None,  # sign-scheme output sign (NUMBUG_S3_FUSED; operands arrive producer-signed): int32 key bits of
    nb_key_b=None,  # scheme2.key(c, "A" / "B") and the Scheme 1 output sign bit; None = plain launch
    nb_glob=None,
    NB_ROWS: gl.constexpr = 0,
    NB_OUT: gl.constexpr = 0,
    nb_seed_ptr=None,  # Scheme 4 (NB_TS): int32 device seed, XORed into nb_key_a
    NB_TS: gl.constexpr = 0,  # Scheme 4: random sign per output tile, loop-versioned in-kernel Scheme 1 (A unsigned)
    NB_TSH: gl.constexpr = 0,  # Scheme 4 tile sign from the operand content (PRIMUS_TURBO_S4_SIGN=hash; as dsv4up):
    # nb_key_a = the role key, nb_seed_ptr unused
):
    # C[M,N] (+)= A[M,K] . B[N,K]^T; K-contiguous A/B, row-major C; M % BLOCK_M, N % BLOCK_N, K % BK == 0, K >= 3*BK
    # Every output's chain runs one WMMA per 128-wide K chunk in ascending K (as dsv4up), so the Scheme 1 C-neg compile
    # and the output sign (-1)^(K/128 - 1) are the same as dsv4up's.
    pid_m, pid_n = _pids(M, N, BLOCK_M, BLOCK_N, GRID_MN, GROUP_M)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, WMMA, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, WMMA, 16)
    sa: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_a, [BLOCK_M, 4])
    sb: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_b, [BLOCK_N, 4])
    SK: gl.constexpr = BK * 4
    a_buf = gl.allocate_shared_memory(a_ptr.type.element_ty, [NS, BLOCK_M, BK], SHARED_A)
    b_buf = gl.allocate_shared_memory(b_ptr.type.element_ty, [NS, BLOCK_N, BK], SHARED_B)
    as_buf = gl.allocate_shared_memory(a_scale_ptr.type.element_ty, [NS, BLOCK_M // 128, SK], SHARED_AS)
    bs_buf = gl.allocate_shared_memory(b_scale_ptr.type.element_ty, [NS, BLOCK_N // 128, SK], SHARED_BS)
    a_desc = tdm.make_tensor_descriptor(
        base=a_ptr + pid_m * BLOCK_M * stride_am,
        shape=(M, K),
        strides=(stride_am, 1),
        block_shape=(BLOCK_M, BK),
        layout=SHARED_A,
    )
    b_desc = tdm.make_tensor_descriptor(
        base=b_ptr + pid_n * BLOCK_N * stride_bn,
        shape=(N, K),
        strides=(stride_bn, 1),
        block_shape=(BLOCK_N, BK),
        layout=SHARED_B,
    )
    as_desc = tdm.make_tensor_descriptor(
        base=a_scale_ptr + pid_m * (BLOCK_M // 128) * stride_scale_a,
        shape=(M // 128, K // 32 * 128),
        strides=(stride_scale_a, 1),
        block_shape=(BLOCK_M // 128, SK),
        layout=SHARED_AS,
    )
    bs_desc = tdm.make_tensor_descriptor(
        base=b_scale_ptr + pid_n * (BLOCK_N // 128) * stride_scale_b,
        shape=(N // 128, K // 32 * 128),
        strides=(stride_scale_b, 1),
        block_shape=(BLOCK_N // 128, SK),
        layout=SHARED_BS,
    )
    for s0 in gl.static_range(NS):
        a_desc, b_desc, as_desc, bs_desc = _refill(
            a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, as_buf, bs_buf, s0, BK
        )
    acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA)
    if NB_TS:
        # Scheme 4 (as dsv4up): sigma per output tile from the canonical tile coordinates under nb_key_a ^ device seed;
        # unsigned A, in-kernel alternation; sigma = -1 tiles run the copy that XORs the even 128-K chunks (S1(-A)),
        # the epilogue sign is glob ^ sigma.
        # NB_TS 3: one sigma per launch (NUMBUG_S4_GRAN=call / step): the tile coordinates are left out of the hash
        gl.static_assert((NB_TS == 1 or NB_TS == 3) and NB_ROWS == 0,
                         "NB_TS: Scheme 4 (in-kernel Scheme 1 + tile sign)")
        gl.static_assert(NUMBUG_CNEG == 1, "sign scheme: NB_TS needs the C-neg compile")
        gl.static_assert(NB_TSH == 0 or NB_TS == 1, "NB_TSH: content-hash tile sign needs NB_TS=1 (tile)")
        if NB_TSH:  # content key of this tile (dsv4up's _nb_content_key): first A / B row and their scale rows
            nb_m0 = pid_m.to(gl.int64) * BLOCK_M
            nb_n0 = pid_n.to(gl.int64) * BLOCK_N
            nb_ck = _nb_content_key(nb_key_a, a_ptr + nb_m0 * stride_am, K,
                                    a_scale_ptr + (nb_m0 // 128) * stride_scale_a, K * 4,
                                    b_ptr + nb_n0 * stride_bn, K,
                                    b_scale_ptr + (nb_n0 // 128) * stride_scale_b, K * 4)
            nb_sg = _nb_tile_bit(pid_m * 0, pid_m, pid_n, nb_ck)
        elif NB_TS == 3:
            nb_sg = _nb_tile_bit(pid_m * 0, pid_m * 0, pid_n * 0, nb_key_a ^ gl.load(nb_seed_ptr))
        else:
            nb_sg = _nb_tile_bit(pid_m * 0, pid_m, pid_n, nb_key_a ^ gl.load(nb_seed_ptr))
        if nb_sg != 0:
            acc = _nb_mainloop(a_buf, b_buf, as_buf, bs_buf, a_desc, b_desc, as_desc, bs_desc, acc, dot_a, dot_b, sa,
                               sb, BLOCK_M, BLOCK_N, K, BK, NS, 2)
        else:
            acc = _nb_mainloop(a_buf, b_buf, as_buf, bs_buf, a_desc, b_desc, as_desc, bs_desc, acc, dot_a, dot_b, sa,
                               sb, BLOCK_M, BLOCK_N, K, BK, NS, 1)
    else:
        nb_sg = 0
        iter_max: gl.constexpr = K // BK
        n_main: gl.constexpr = iter_max - NS
        gl.static_assert(6 % NS == 0)
        for _ in range(0, n_main // 6):
            for inner in gl.static_range(6):
                a_desc, b_desc, as_desc, bs_desc, acc = _step(
                    a_buf,
                    b_buf,
                    as_buf,
                    bs_buf,
                    inner % NS,
                    a_desc,
                    b_desc,
                    as_desc,
                    bs_desc,
                    acc,
                    dot_a,
                    dot_b,
                    sa,
                    sb,
                    BLOCK_M,
                    BLOCK_N,
                    BK,
                    NS,
                )
        for r in gl.static_range(n_main % 6):
            a_desc, b_desc, as_desc, bs_desc, acc = _step(
                a_buf,
                b_buf,
                as_buf,
                bs_buf,
                r % NS,
                a_desc,
                b_desc,
                as_desc,
                bs_desc,
                acc,
                dot_a,
                dot_b,
                sa,
                sb,
                BLOCK_M,
                BLOCK_N,
                BK,
                NS,
            )
        for t in gl.static_range(NS):  # drain: the last NS K steps, no refill
            tdm.async_wait(3 * (NS - 1 - t))
            acc = _tail(
                a_buf, b_buf, as_buf, bs_buf, (n_main + t) % NS, acc, dot_a, dot_b, sa, sb, BLOCK_M, BLOCK_N, BK
            )
    a_buf._keep_alive()
    b_buf._keep_alive()
    as_buf._keep_alive()
    bs_buf._keep_alive()
    # epilogue: see _epi
    c_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_N, 8]], [BLOCK_M, BLOCK_N], [1, 0], WMMA.cga_layout
    )
    c_shared = gl.allocate_shared_memory(c_ptr.type.element_ty, [BLOCK_M, BLOCK_N], c_layout)
    if SPLIT_AXIS == 0:
        _epi(
            c_ptr,
            M,
            N,
            stride_cm,
            pid_m * BLOCK_M,
            pid_n * BLOCK_N,
            acc,
            c_shared,
            c_layout,
            WMMA,
            BLOCK_M,
            BLOCK_N,
            ACCUM,
            pid_m * BLOCK_M,
            pid_n * BLOCK_N,
            nb_key_a,
            nb_key_b,
            nb_glob,
            NB_ROWS,
            NB_OUT,
            nb_sg,
            NB_TS,
        )
    else:
        # split-output epilogue (same contract as dsv4up_gemm_split): C = [out0 | out1] along M (SPLIT_AXIS 1) or N
        # (SPLIT_AXIS 2) at SPLIT0 (a multiple of the tile edge), so each tile is stored whole into one output.
        if SPLIT_AXIS == 1:
            M0: gl.constexpr = SPLIT0
            N0: gl.constexpr = N
            M1: gl.constexpr = M - SPLIT0
            N1: gl.constexpr = N
            first = pid_m * BLOCK_M < SPLIT0
            r1 = pid_m * BLOCK_M - SPLIT0
            c1 = pid_n * BLOCK_N
        else:
            M0: gl.constexpr = M
            N0: gl.constexpr = SPLIT0
            M1: gl.constexpr = M
            N1: gl.constexpr = N - SPLIT0
            first = pid_n * BLOCK_N < SPLIT0
            r1 = pid_m * BLOCK_M
            c1 = pid_n * BLOCK_N - SPLIT0
        if first:
            _epi(
                c_ptr,
                M0,
                N0,
                stride_cm,
                pid_m * BLOCK_M,
                pid_n * BLOCK_N,
                acc,
                c_shared,
                c_layout,
                WMMA,
                BLOCK_M,
                BLOCK_N,
                ACCUM,
                pid_m * BLOCK_M,
                pid_n * BLOCK_N,
                nb_key_a,
                nb_key_b,
                nb_glob,
                NB_ROWS,
                NB_OUT,
                nb_sg,
                NB_TS,
            )
        else:
            _epi(c1_ptr, M1, N1, stride_c1m, r1, c1, acc, c_shared, c_layout, WMMA, BLOCK_M, BLOCK_N, ACCUM,
                 pid_m * BLOCK_M, pid_n * BLOCK_N, nb_key_a, nb_key_b, nb_glob, NB_ROWS, NB_OUT, nb_sg, NB_TS)


def shape_supported(M, N, K, tile="256x128s3"):
    bm, bn, bk, ns = TILES[tile]
    return (
        M > 0
        and N > 0
        and M % bm == 0
        and N % bn == 0
        and K % bk == 0
        and K >= (ns + 1) * bk
        and K % 512 == 0
    )


_LAYOUTS = {}
_PLANS = {}


def build_layouts(tile):
    block_m, block_n, block_k, nslot = TILES[tile]
    cga = []
    local_a = gl.PaddedSharedLayout.with_identity_for([[block_k, 16]], [block_m, block_k], [1, 0])
    local_b = gl.PaddedSharedLayout.with_identity_for([[block_k, 16]], [block_n, block_k], [1, 0])
    _, _, local_wmma = gl.amd.cdna5.make_partitioned_dot_layouts(
        block_m,
        block_n,
        local_a,
        local_b,
        8,
        [16, 16, 128],
        a_transposed=False,
        b_transposed=True,
        slice_m=block_m,
        slice_n=block_n,
    )
    load_wmma = gl.amd.AMDWMMALayout(
        3, local_wmma.transposed, local_wmma.warp_bases, local_wmma.reg_bases, local_wmma.instr_shape, cga
    )
    dot_a = gl.DotOperandLayout(0, load_wmma, 16)
    dot_b = gl.DotOperandLayout(1, load_wmma, 16)
    cga_a = dot_a.cga_layout
    cga_b = tuple((basis[1], basis[0]) for basis in dot_b.cga_layout)
    padded_a = gl.PaddedSharedLayout.with_identity_for([[block_k, 16]], [block_m, block_k], [1, 0], cga_a)
    padded_b = gl.PaddedSharedLayout.with_identity_for([[block_k, 16]], [block_n, block_k], [1, 0], cga_b)
    shared_a, shared_b, _ = gl.amd.cdna5.make_partitioned_dot_layouts(
        block_m,
        block_n,
        padded_a,
        padded_b,
        8,
        [16, 16, 128],
        a_transposed=False,
        b_transposed=True,
        slice_m=block_m,
        slice_n=block_n,
    )
    sk = block_k * 4
    shared_as = gl.PaddedSharedLayout.with_identity_for([[256, 8]], [block_m // 128, sk], [1, 0], cga_a)
    shared_bs = gl.PaddedSharedLayout.with_identity_for([[256, 8]], [block_n // 128, sk], [1, 0], cga_b)
    return dict(
        SHARED_A=shared_a,
        SHARED_B=shared_b,
        SHARED_AS=shared_as,
        SHARED_BS=shared_bs,
        WMMA=load_wmma,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BK=block_k,
        NS=nslot,
    )


def _plan(M, N, K, sam, sbn, scm, cdt, accum, tile="256x128s3", group_m=4, split=None):
    key = (M, N, K, sam, sbn, scm, cdt, accum, tile, group_m, split)
    p = _PLANS.get(key)
    if p is None:
        if tile not in _LAYOUTS:
            _LAYOUTS[tile] = build_layouts(tile)
        bm, bn, _, _ = TILES[tile]
        grid_mn = (M // bm) * (N // bn)
        p = (
            (grid_mn,),
            dict(
                M=M,
                N=N,
                K=K,
                stride_am=sam,
                stride_bn=sbn,
                stride_cm=scm,
                stride_scale_a=K // 32 * 128,
                stride_scale_b=K // 32 * 128,
                GRID_MN=grid_mn,
                ACCUM=accum,
                GROUP_M=group_m,
                num_warps=8,
                waves_per_eu=2,
                num_ctas=1,
                **(dict(stride_c1m=split[0], SPLIT_AXIS=split[1], SPLIT0=split[2]) if split else {}),
                **_LAYOUTS[tile],
            ),
        )
        _PLANS[key] = p
    return p


def dsv4s_gemm(
    a,
    b,
    a_packed,
    b_packed,
    out=None,
    out_dtype=torch.bfloat16,
    accumulate=False,
    tile="256x128s3",
    group_m=4,
    nb=None,
):
    """Same contract as dsv4up_gemm, smaller output tiles (see TILES). nb: sign-scheme output-sign arguments
    (scheme2.dense_nb with NB_OPS=0: the operands arrive producer-signed)."""
    M, K = a.shape
    N = b.shape[0]
    assert shape_supported(M, N, K, tile), (M, N, K, tile)
    assert b.shape[1] == K and a.stride(1) == 1 and b.stride(1) == 1
    assert a_packed.shape == (M // 128, K * 4) and b_packed.shape == (N // 128, K * 4)
    assert a_packed.is_contiguous() and b_packed.is_contiguous()
    assert isinstance(accumulate, bool) or accumulate != 2, "dsv4s: no accumulate=2 epilogue (dsv4up_gemm has it)"
    if out is None:
        assert not accumulate
        out = torch.empty((M, N), dtype=out_dtype, device=a.device)
    assert tuple(out.shape) == (M, N) and out.stride(1) == 1
    for t in (a, b, a_packed, b_packed, out):
        assert t.is_cuda and t.data_ptr() != 0 and t.device == a.device
    grid, kw = _plan(
        M, N, K, a.stride(0), b.stride(0), out.stride(0), out.dtype, bool(accumulate), tile, group_m
    )
    _launch(grid, (a, b, out, a_packed, b_packed), kw, nb)
    return out


def _launch(grid, args, kw, nb, **extra):
    """Plain launch, or the sign-scheme launch (C-neg compile when scheme2.CNEG_NOW, output-sign arguments nb)."""
    from primus_turbo.pytorch.ops import scheme2 as _s2

    _s2.guard("dsv4s_gemm")
    cn = int(_s2.CNEG_NOW)
    if not (cn or nb):
        dsv4s_gemm_kernel[grid](*args, **extra, **kw)
        return
    nb = dict(nb or {})
    ops = int(nb.pop("NB_OPS", 1))
    if nb.get("NB_TS"):  # Scheme 4: A unsigned, alternation + tile sign in the (loop-versioned) main loop
        if not (ops == 1 and nb.get("NB_ALT") and not nb.get("NB_ROWS")):
            raise ValueError(f"dsv4s: Scheme 4 needs NB_OPS=1, NB_ALT=1, NB_ROWS=0, got {nb} (NB_OPS={ops})")
        if nb.get("NB_TSH"):
            _s2.check_hash_operands("dsv4s_gemm", args[0], args[1], args[3], args[4])
    elif ops != 0 and (nb.get("NB_ROWS") or nb.get("NB_ALT")):
        raise ValueError(
            "dsv4s: operand signs must come from the producer (NB_OPS=0); in-kernel operand signs are dsv4up only"
        )
    nb.pop("NB_ALT", None)  # the alternation lives in the operands (producer) / the NB_TS main loop and the C-neg compile
    _s2._CNEG_COMPILING = cn  # read by the LLVM-IR hook if this launch compiles
    try:
        dsv4s_gemm_kernel[grid](*args, NUMBUG_CNEG=cn, **nb, **extra, **kw)
    finally:
        _s2._CNEG_COMPILING = 0


def dsv4s_gemm_split(
    a, b, a_packed, b_packed, out0, out1, axis, accumulate=False, tile="256x128s3", group_m=4, nb=None
):
    """dsv4up_gemm_split contract (two row-major outputs, split along "n" or "m" at a multiple of the tile edge) on
    the smaller-tile kernel. Bit-identical to dsv4up_gemm_split / dsv4up_gemm restricted to each output. nb: as
    dsv4s_gemm (output sign indexed by the unsplit GEMM's rows / columns)."""
    M, K = a.shape
    N = b.shape[0]
    bm, bn, _, _ = TILES[tile]
    assert shape_supported(M, N, K, tile), (M, N, K, tile)
    assert b.shape[1] == K and a.stride(1) == 1 and b.stride(1) == 1
    assert a_packed.shape == (M // 128, K * 4) and b_packed.shape == (N // 128, K * 4)
    assert a_packed.is_contiguous() and b_packed.is_contiguous()
    assert isinstance(accumulate, bool) or accumulate != 2, "dsv4s: no accumulate=2 epilogue (dsv4up_gemm_split has it)"
    assert out0.dtype == out1.dtype and out0.stride(1) == 1 and out1.stride(1) == 1
    if axis == "n":
        s0 = out0.shape[1]
        assert out0.shape[0] == M and out1.shape[0] == M and s0 + out1.shape[1] == N, (
            out0.shape,
            out1.shape,
            M,
            N,
        )
        ax, edge = 2, bn
    else:
        s0 = out0.shape[0]
        assert out0.shape[1] == N and out1.shape[1] == N and s0 + out1.shape[0] == M, (
            out0.shape,
            out1.shape,
            M,
            N,
        )
        ax, edge = 1, bm
    assert 0 < s0 and s0 % edge == 0, (s0, edge)
    for t in (a, b, a_packed, b_packed, out0, out1):
        assert t.is_cuda and t.data_ptr() != 0 and t.device == a.device
    grid, kw = _plan(
        M,
        N,
        K,
        a.stride(0),
        b.stride(0),
        out0.stride(0),
        out0.dtype,
        bool(accumulate),
        tile,
        group_m,
        (out1.stride(0), ax, s0),
    )
    _launch(grid, (a, b, out0, a_packed, b_packed), kw, nb, c1_ptr=out1)
    return out0, out1
