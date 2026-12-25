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

"""Batch-invariant FP32 GEMM emulated with six bf16 products (bf16x6), FlyDSL >= 0.5, gfx950.

Both operands arrive pre-split into three bf16 planes laid side by side along K:
``a3 = [hi | mid | lo]`` of shape ``[M, 3 * Kp]`` and ``b3`` of shape ``[N, 3 * Kp]``, with ``Kp``
a multiple of ``block_k`` (the padding is zero). The K loop walks the six plane pairs as one
``6 * Kp`` reduction, smallest products first, into a single fp32 accumulator, and the fp32
result is stored straight from the MFMA registers.

Every program computes one ``block_m x block_n`` tile over the whole K range in a fixed order, so
a row's result never depends on M or on the other rows of the batch.

The main loop is the half-tile interleaved pipeline of FlyDSL's gfx950 a16w16 GEMM: the tile is
four half tiles sharing two-stage direct-to-LDS buffers, and the two halves of the workgroup run
one barrier apart so one half's MFMAs overlap the other's LDS reads.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl

DMA_BYTES = 16
WAVE_SIZE = 64

# (A plane, B plane) per product, smallest first; plane 0 = hi, 1 = mid, 2 = lo.
PAIRS = ((2, 0), (0, 2), (1, 1), (1, 0), (0, 1), (0, 0))
A_PLANE_CODE = sum(a << (2 * p) for p, (a, _) in enumerate(PAIRS))
B_PLANE_CODE = sum(b << (2 * p) for p, (_, b) in enumerate(PAIRS))


@fx.struct
class Bf16x6Param:
    block_m: fx.Constexpr[int]
    block_n: fx.Constexpr[int]
    block_k: fx.Constexpr[int]
    m_waves: fx.Constexpr[int]
    n_waves: fx.Constexpr[int]
    group_m: fx.Constexpr[int]
    block_threads: fx.Constexpr[int]
    ldg_x_threads: fx.Constexpr[int]
    half_ldg_a_iters: fx.Constexpr[int]
    half_ldg_b_iters: fx.Constexpr[int]


def make_param(block_m=256, block_n=256, block_k=64, m_waves=2, n_waves=4, group_m=0):
    vec = DMA_BYTES // 2
    block_threads = m_waves * n_waves * WAVE_SIZE
    ldg_x_threads = block_k // vec
    assert m_waves == 2 and n_waves >= 2 and block_k % 32 == 0
    assert ldg_x_threads * vec == block_k and block_threads % ldg_x_threads == 0
    half_a = block_m // 2 * block_k // (block_threads * vec)
    half_b = block_n // 2 * block_k // (block_threads * vec)
    assert half_a * block_threads * vec == block_m // 2 * block_k
    assert half_b * block_threads * vec == block_n // 2 * block_k
    assert (block_m // 2) % (m_waves * 16) == 0 and (block_n // 2) % (n_waves * 16) == 0
    assert 2 * (block_m + block_n) * block_k * 2 <= 160 * 1024
    return Bf16x6Param(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        m_waves=m_waves,
        n_waves=n_waves,
        group_m=group_m,
        block_threads=block_threads,
        ldg_x_threads=ldg_x_threads,
        half_ldg_a_iters=half_a,
        half_ldg_b_iters=half_b,
    )


def _lds_layout(rows, block_k):
    return fx.make_composed_layout(
        fx.static(fx.SwizzleType.get(3, 3, 3)),
        fx.make_ordered_layout((rows, block_k), (1, 0)),
    )


@flyc.jit
def _block_swizzle(num_pid_m, num_pid_n, pid, group_m: fx.Constexpr[int]):
    simple_m = pid // num_pid_n
    simple_n = pid % num_pid_n
    if const_expr(group_m <= 0):
        return simple_m, simple_n
    num_xcds = 8
    num_wg = num_pid_m * num_pid_n
    wgid = (pid % num_xcds) * (num_wg // num_xcds) + pid // num_xcds
    group_id = wgid // (group_m * num_pid_n)
    intra = wgid % (group_m * num_pid_n)
    first_m = group_id * group_m
    rem = num_pid_m - first_m
    size_m = (rem < group_m).select(rem, group_m)
    use_simple = (num_wg < 256) | ((num_wg % num_xcds) != 0)
    return (
        use_simple.select(simple_m, first_m + intra % size_m),
        use_simple.select(simple_n, intra // size_m),
    )


@flyc.kernel
def gemm_fp32_bf16x6_kernel(
    out: fx.Tensor,
    a3: fx.Tensor,
    b3: fx.Tensor,
    m: fx.Int32,
    n: fx.Int32,
    kp_tiles: fx.Int32,
    a_stride: fx.Int32,
    b_stride: fx.Int32,
    tiled_mma: fx.TiledMma,
    param: Bf16x6Param,
):
    block_m = param.block_m
    block_n = param.block_n
    block_k = param.block_k
    half_m = block_m // 2
    half_n = block_n // 2
    block_threads = param.block_threads
    n_waves = param.n_waves
    half_a_iters = param.half_ldg_a_iters
    half_b_iters = param.half_ldg_b_iters
    vec = DMA_BYTES // 2
    k_mma_iters = block_k // 32
    elem_dtype = fx.BFloat16

    tid = fx.thread_idx.x
    wid = tid // WAVE_SIZE
    num_pid_m = (m + block_m - 1) // block_m
    num_pid_n = (n + block_n - 1) // block_n
    bid_m, bid_n = _block_swizzle(num_pid_m, num_pid_n, fx.block_idx.x, param.group_m)
    block_m_offset = bid_m * block_m
    block_n_offset = bid_n * block_n
    k_tiles = kp_tiles * len(PAIRS)

    @fx.struct
    class SharedStorage:
        a: fx.Array[elem_dtype, 2 * block_m * block_k, 16]
        b: fx.Array[elem_dtype, 2 * block_n * block_k, 16]

    storage = fx.SharedAllocator().allocate(SharedStorage)
    smem_a = storage.a.peek().ptr
    smem_b = storage.b.peek().ptr

    a_buf = fx.rocdl.make_buffer_tensor(a3, max_size=True)
    b_buf = fx.rocdl.make_buffer_tensor(b3, max_size=True)
    out_buf = fx.rocdl.make_buffer_tensor(out, max_size=True)

    s2r_atom = fx.make_copy_atom(fx.UniversalCopy128b(), elem_dtype)
    tiled_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), elem_dtype)
    g2s_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
    wave_offset = rocdl.readfirstlane(fx.Int64.ir_type, fx.Int64(tid // WAVE_SIZE * WAVE_SIZE * DMA_BYTES))

    thr_mma = tiled_mma.thr_slice(tid)
    thr_copy_A = fx.make_tiled_copy_A(tiled_atom, tiled_mma).get_slice(tid)
    thr_copy_B = fx.make_tiled_copy_B(tiled_atom, tiled_mma).get_slice(tid)
    a_lds_layout = _lds_layout(half_m, block_k)
    b_lds_layout = _lds_layout(half_n, block_k)

    def half_a_base(stage, m_part):
        return smem_a + (stage * block_m + m_part * half_m) * block_k

    def half_b_base(stage, n_part):
        return smem_b + (stage * block_n + n_part * half_n) * block_k

    def plane_k_tile(k_tile, code):
        # K tile of the 6 * Kp reduction -> K tile within [hi | mid | lo] of one operand.
        pair = k_tile // kp_tiles
        plane = (fx.Int32(code) >> (pair * 2)) & 3
        return plane * kp_tiles + (k_tile - pair * kp_tiles)

    def load_to_lds(src_base, lds_base, lds_layout, outer_bound, outer_offset, stride, k_tile, iters):
        lds_ptr = lds_base + fx.Int32(wave_offset) // 2
        g2s_layout = fx.make_layout(vec, 1)
        for i in range_constexpr(iters):
            global_tid = block_threads * i + tid
            outer_local = global_tid // param.ldg_x_threads
            k_local = global_tid % param.ldg_x_threads * vec
            k_swz = fx.get_scalar(fx.crd2idx((outer_local, k_local), lds_layout)) % block_k
            global_outer = outer_offset + outer_local
            safe_outer = (global_outer < outer_bound).select(global_outer, 0)
            offset = safe_outer * stride + k_tile * block_k + k_swz
            src = fx.make_view(src_base + offset, g2s_layout)
            dst = fx.make_view(lds_ptr, g2s_layout)
            rocdl.sched_barrier(0)
            fx.copy_atom_call(g2s_atom, src, dst)
            rocdl.sched_barrier(0)
            if i < iters - 1:
                lds_ptr = lds_ptr + block_threads * vec

    def load_a(m_part, k_tile, stage):
        load_to_lds(
            fx.get_iter(a_buf), half_a_base(stage, m_part), a_lds_layout, m, block_m_offset + m_part * half_m,
            a_stride, plane_k_tile(k_tile, A_PLANE_CODE), half_a_iters,
        )  # fmt: skip

    def load_b(n_part, k_tile, stage):
        load_to_lds(
            fx.get_iter(b_buf), half_b_base(stage, n_part), b_lds_layout, n, block_n_offset + n_part * half_n,
            b_stride, plane_k_tile(k_tile, B_PLANE_CODE), half_b_iters,
        )  # fmt: skip

    def make_gC(m_part, n_part):
        return fx.flat_divide(out_buf, (half_m, half_n))[None, None, bid_m * 2 + m_part, bid_n * 2 + n_part]

    row_coords = fx.make_view(0, fx.make_layout((half_m, half_n), (1, 0)))
    col_coords = fx.make_view(0, fx.make_layout((half_m, half_n), (0, 1)))
    thr_cRow = thr_mma.partition_C(row_coords)
    thr_cCol = thr_mma.partition_C(col_coords)

    def load_a_fragment(m_part, read_stage):
        sA = fx.make_view(half_a_base(read_stage, m_part), a_lds_layout)
        frag = thr_mma.make_fragment_A(sA)
        retile = thr_copy_A.retile(frag)
        src = thr_copy_A.partition_S(sA)
        for ki in range_constexpr(k_mma_iters):
            fx.copy(s2r_atom, src[None, None, ki], retile[None, None, ki])
        return frag

    def load_b_fragment(n_part, read_stage):
        sB = fx.make_view(half_b_base(read_stage, n_part), b_lds_layout)
        frag = thr_mma.make_fragment_B(sB)
        retile = thr_copy_B.retile(frag)
        src = thr_copy_B.partition_S(sB)
        for ki in range_constexpr(k_mma_iters):
            fx.copy(s2r_atom, src[None, None, ki], retile[None, None, ki])
        return frag

    def consume(frag_C, frag_A, frag_B):
        rocdl.sched_barrier(0)
        for ki in range_constexpr(k_mma_iters):
            fx.gemm(
                tiled_mma,
                frag_C,
                frag_A[None, None, ki],
                frag_B[None, None, ki],
                frag_C,
                traversal_order=fx.GemmTraversalOrder.KNM,
            )
        rocdl.sched_barrier(0)

    def wait_vmcnt_and_barrier(vmcnt):
        rocdl.s_waitcnt(vmcnt=vmcnt)
        rocdl.s_barrier()

    def store_half_tile(m_part, n_part, frag_C):
        gC = make_gC(m_part, n_part)
        for i in range_constexpr(fx.size(frag_C.shape).unpack()):
            row = fx.get_scalar(thr_cRow[i])
            col = fx.get_scalar(thr_cCol[i])
            if (block_m_offset + m_part * half_m + row < m) and (block_n_offset + n_part * half_n + col < n):
                gC[row, col] = frag_C[i]

    c00 = thr_mma.make_fragment_C(make_gC(0, 0))
    c01 = thr_mma.make_fragment_C(make_gC(0, 1))
    c10 = thr_mma.make_fragment_C(make_gC(1, 0))
    c11 = thr_mma.make_fragment_C(make_gC(1, 1))
    c00.fill(0.0)
    c01.fill(0.0)
    c10.fill(0.0)
    c11.fill(0.0)

    load_b(0, 0, 0)
    load_a(0, 0, 0)
    load_b(1, 0, 0)
    load_a(1, 0, 0)
    rocdl.sched_barrier(0)
    if wid // n_waves == 1:
        rocdl.s_barrier()
        # One barrier ahead, this group's next barrier releases the first group to read stage 0.
        rocdl.s_waitcnt(vmcnt=0)
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)
    load_b(0, 1, 1)
    load_a(0, 1, 1)
    load_b(1, 1, 1)
    rocdl.sched_barrier(0)
    wait_vmcnt_and_barrier(half_b_iters + half_a_iters)

    main_loop_end = k_tiles - 2
    for k_tile in range(0, main_loop_end, 2):
        next_k_tile = k_tile + 2
        # stage 0
        b0 = load_b_fragment(0, 0)
        a0 = load_a_fragment(0, 0)
        load_a(1, k_tile + 1, 1)
        rocdl.s_barrier()
        consume(c00, a0, b0)
        rocdl.s_barrier()
        b1 = load_b_fragment(1, 0)
        load_b(0, next_k_tile, 0)
        rocdl.s_barrier()
        consume(c01, a0, b1)
        rocdl.s_barrier()
        a1 = load_a_fragment(1, 0)
        load_a(0, next_k_tile, 0)
        rocdl.s_barrier()
        consume(c10, a1, b0)
        rocdl.s_barrier()
        b0 = load_b_fragment(0, 1)
        load_b(1, next_k_tile, 0)
        wait_vmcnt_and_barrier(2 * half_b_iters + half_a_iters)
        consume(c11, a1, b1)
        rocdl.s_barrier()
        # stage 1
        a0 = load_a_fragment(0, 1)
        load_a(1, next_k_tile, 0)
        rocdl.s_barrier()
        consume(c00, a0, b0)
        rocdl.s_barrier()
        b1 = load_b_fragment(1, 1)
        load_b(0, next_k_tile + 1, 1)
        rocdl.s_barrier()
        consume(c01, a0, b1)
        rocdl.s_barrier()
        a1 = load_a_fragment(1, 1)
        load_a(0, next_k_tile + 1, 1)
        rocdl.s_barrier()
        consume(c10, a1, b0)
        rocdl.s_barrier()
        load_b(1, next_k_tile + 1, 1)
        wait_vmcnt_and_barrier(half_b_iters + half_a_iters)
        consume(c11, a1, b1)
        rocdl.s_barrier()

    k_tile = main_loop_end
    # stage 0
    b0 = load_b_fragment(0, 0)
    a0 = load_a_fragment(0, 0)
    load_a(1, k_tile + 1, 1)
    rocdl.s_barrier()
    consume(c00, a0, b0)
    rocdl.s_barrier()
    b1 = load_b_fragment(1, 0)
    rocdl.s_barrier()
    consume(c01, a0, b1)
    rocdl.s_barrier()
    a1 = load_a_fragment(1, 0)
    rocdl.s_barrier()
    consume(c10, a1, b0)
    rocdl.s_barrier()
    b0 = load_b_fragment(0, 1)
    if wid // n_waves == 1:
        # As in the prologue: the next barrier releases the first group to read stage 1's A half 0.
        rocdl.s_waitcnt(vmcnt=half_b_iters + half_a_iters)
    rocdl.s_barrier()
    consume(c11, a1, b1)
    wait_vmcnt_and_barrier(0)
    # stage 1
    a0 = load_a_fragment(0, 1)
    rocdl.s_barrier()
    consume(c00, a0, b0)
    rocdl.s_barrier()
    b1 = load_b_fragment(1, 1)
    rocdl.s_barrier()
    consume(c01, a0, b1)
    rocdl.s_barrier()
    a1 = load_a_fragment(1, 1)
    rocdl.s_barrier()
    consume(c10, a1, b0)
    consume(c11, a1, b1)

    store_half_tile(0, 0, c00)
    store_half_tile(0, 1, c01)
    store_half_tile(1, 0, c10)
    store_half_tile(1, 1, c11)


@flyc.jit
def gemm_fp32_bf16x6_launch(
    out: fx.Tensor,
    a3: fx.Tensor,
    b3: fx.Tensor,
    kp_tiles: fx.Int32,
    param: Bf16x6Param,
    stream: fx.Stream = fx.Stream(None),  # noqa: B008
):
    m = fx.Int32(fx.get_scalar(a3.shape[0]))
    n = fx.Int32(fx.get_scalar(b3.shape[0]))
    a_stride = fx.Int32(fx.get_scalar(a3.stride[0]))
    b_stride = fx.Int32(fx.get_scalar(b3.stride[0]))
    mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
    tiled_mma = fx.make_tiled_mma(
        mma_atom,
        fx.make_layout((param.m_waves, param.n_waves, 1), (param.n_waves, 1, 0)),
        fx.make_tile(None, None, fx.make_layout((8, 4), (1, 8))),
    )
    num_pid_m = (m + param.block_m - 1) // param.block_m
    num_pid_n = (n + param.block_n - 1) // param.block_n
    gemm_fp32_bf16x6_kernel._known_block_size = [param.block_threads, 1, 1]
    gemm_fp32_bf16x6_kernel(out, a3, b3, m, n, kp_tiles, a_stride, b_stride, tiled_mma, param).launch(
        grid=(num_pid_m * num_pid_n, 1, 1),
        block=(param.block_threads, 1, 1),
        stream=stream,
    )


_compiled = {}


def gemm_fp32_bf16x6(
    a3: torch.Tensor, b3: torch.Tensor, out: torch.Tensor, param: Bf16x6Param
) -> torch.Tensor:
    """out[M, N] (float32) = sum over the six plane pairs of a3[:, pa] @ b3[:, pb].T."""
    assert a3.dtype == b3.dtype == torch.bfloat16 and out.dtype == torch.float32
    assert a3.shape[1] == b3.shape[1] and a3.shape[1] % (3 * param.block_k) == 0
    kp_tiles = a3.shape[1] // 3 // param.block_k
    stream = torch.cuda.current_stream()
    args = (
        flyc.from_dlpack(out).mark_layout_dynamic(leading_dim=1),
        flyc.from_dlpack(a3).mark_layout_dynamic(leading_dim=1),
        flyc.from_dlpack(b3).mark_layout_dynamic(leading_dim=1),
        kp_tiles,
        param,
        stream,
    )
    key = param.__cache_signature__()
    fn = _compiled.get(key)
    if fn is None:
        fn = _compiled[key] = flyc.compile(gemm_fp32_bf16x6_launch, *args)
    fn(*args)
    return out
