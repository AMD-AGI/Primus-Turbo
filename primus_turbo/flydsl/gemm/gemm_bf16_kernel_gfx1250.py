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

"""Dense BF16 GEMM for gfx1250 (MI455X): ``out = a @ b.T`` (NT), ``a`` ``[M, K]``, ``b`` ``[N, K]``.

One launch, one ``tile_m x tile_n`` tile of ``out`` per workgroup in GROUP_M super-tiles (``group_m``
m-blocks share each run of n-blocks, so a B panel is reused from L2). The tile (``_nt_tile``):

* wave 0 loads the A stage and wave 1 the B stage of each k-tile with the Tensor Data Mover into
  one of two LDS buffers (rows padded by ``LDS_PAD``);
* WMMA 16x16x32 over a ``m_warp x n_warp`` grid of waves, the fragments of a k-tile's 32-wide
  sub-steps in a two-deep ring;
* a split barrier per k-tile with the last sub-step's matrix ops between its signal and its wait;
* ``issue_first``: the next k-tile's loads at the top of the k-tile body, ahead of its fragment
  reads (the buffer they fill was drained by the previous k-tile's fence); ``lds_cosched`` (needs
  ``issue_first``): each sub-step's fragment reads one per matrix op of the previous sub-step;
* the epilogue: accumulators to bf16 in LDS (row-major), then 16-byte buffer stores.

Mega MoE's GEMM tile (``mega/gfx1250/bf16/gemm_nt_tile.py``) runs the same pipeline with a gathered A
and an NN B on top; the two are kept apart.

Tails: the last m-block's TDM extent and stores stop at ``M`` (any ``M``), the last n-block's at
``N`` (a multiple of 8: the epilogue keeps or drops 8-column chunks). ``K`` is a whole number of
k-tiles, at least two: a multiple of 64 and at least 128 (128-wide k-tiles where 128 divides it,
from 256 on).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_store,
    create_buffer_resource_from_addr,
)

__all__ = ["gemm_bf16_nt_gfx1250", "gemm_bf16_nt_gfx1250_supported"]

WAVE = 32
WMMA_M = WMMA_N = 16
WMMA_K = 32
EB = 2  # bf16
LDS_PAD = 16  # bytes after every LDS row: keeps rows 4 dwords apart for conflict-free b128 reads
NUM_BUFFERS = 2
GFX1250_LDS_BYTES = 320 * 1024
WG_BARRIER = -1  # s_barrier_signal / s_barrier_wait id of the workgroup barrier
# the epilogue keeps or drops whole 8-column (16-byte) chunks of a row
N_ALIGN = 8
K_TILE_MIN = 64


def tile_geometry(tile_m: int, tile_n: int, tile_k: int):
    """(LDS row bytes, A stage bytes, buffer pitch, arena bytes) of one tile configuration."""
    lds_row = tile_k * EB + LDS_PAD
    stage_a = ((tile_m * lds_row + 15) // 16) * 16
    stage_b = ((tile_n * lds_row + 15) // 16) * 16
    pitch = ((stage_a + stage_b + 1023) // 1024) * 1024
    arena = max(NUM_BUFFERS * pitch, tile_m * tile_n * EB)
    return lds_row, stage_a, pitch, arena


def resolve_lds_cosched(
    lds_cosched: int, issue_first: int, tile_m: int, tile_n: int, m_warp: int, n_warp: int
):
    """``lds_cosched`` as ``_nt_tile`` takes it: -1 turns it on where the tile allows it.

    It issues one fragment read per matrix op of the previous sub-step, so it needs ``issue_first``
    and fewer reads per sub-step (two per fragment row and column) than matrix ops."""
    m_rep, n_rep = tile_m // m_warp // WMMA_M, tile_n // n_warp // WMMA_N
    allowed = bool(issue_first) and 2 * (m_rep + n_rep) < m_rep * n_rep
    if lds_cosched == -1:
        return int(allowed)
    if lds_cosched not in (0, 1):
        raise ValueError(f"lds_cosched must be -1 (auto), 0 or 1, got {lds_cosched}")
    if lds_cosched and not allowed:
        raise ValueError(
            f"lds_cosched=1 needs issue_first=1 and fewer fragment reads per sub-step than matrix ops, "
            f"got issue_first={int(issue_first)} and {2 * (m_rep + n_rep)} reads for {m_rep * n_rep} "
            f"matrix ops (tile {tile_m}x{tile_n}, {m_warp}x{n_warp} waves)"
        )
    return lds_cosched


def _lds_load_b128():
    layout = fx.make_layout(4, 1)
    atom = fx.make_copy_atom(fx.UniversalCopy(128), fx.Int32)
    ptr_ty = fx.PointerType.get(elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Shared, alignment=16)

    def load(lds_base_idx, byte_offset):
        addr = fx.Int32(lds_base_idx) + fx.Int32(byte_offset)
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        fx.copy_atom_call(atom, fx.Tensor(fx.make_view(fx.inttoptr(ptr_ty, addr), layout)), rmem)
        return rmem.load()

    return load


def _pipeline_fence():
    tdm_ops.tensor_wait(0)
    gpu.barrier()


@ASTRewriter.transform
def _nt_tile(
    base_ptr,
    *,
    gA_base,
    lda: int,
    a_row0,
    gB_base,
    ldb: int,
    blk_n,
    c_addr,
    ldc: int,
    m_rows,
    n_valid,
    i32_k,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    m_warp: int,
    n_warp: int,
    issue_first: bool,
    lds_cosched: bool,
):
    """One ``tile_m x tile_n`` block; must be called by all ``m_warp * n_warp`` waves.

    ``base_ptr`` is the LDS arena (``tile_geometry(...)[3]`` bytes). A is ``gA_base`` (Int8 iterator)
    with row stride ``lda`` elements, this block's rows ``a_row0 ..``; B is ``gB_base`` with row stride
    ``ldb``, this block's rows ``blk_n ..``. C is written at byte address ``c_addr`` with row stride
    ``ldc``, ``m_rows`` rows and ``n_valid`` columns kept."""
    KB = tile_k * EB
    KSB = WMMA_K * EB
    K_WS = tile_k // WMMA_K
    warp_tile_m, warp_tile_n = tile_m // m_warp, tile_n // n_warp
    wmma_m_rep, wmma_n_rep = warp_tile_m // WMMA_M, warp_tile_n // WMMA_N
    n_acc = wmma_m_rep * wmma_n_rep
    num_waves = m_warp * n_warp
    block = num_waves * WAVE
    LDS_ROW, STAGE_A, PITCH, _arena = tile_geometry(tile_m, tile_n, tile_k)
    B_DELTA = STAGE_A
    R = 2  # fragment ring depth
    # Not an assert: without issue_first the co-scheduled loop never issues the next k-tile's
    # loads, so `python -O` would turn a bad combination into stale LDS reads.
    resolve_lds_cosched(int(lds_cosched), issue_first, tile_m, tile_n, m_warp, n_warp)
    assert ldc % 2 == 0, "the epilogue stores whole i32 words"

    tid = fx.Int32(fx.thread_idx.x)
    wave = rocdl.readfirstlane(T.i32, tid // WAVE)
    lane = tid % WAVE
    lane16 = lane % 16
    kgrp = lane // 16
    wave_m = wave // n_warp
    wave_n = wave % n_warp

    n_steady = i32_k // tile_k - fx.Int32(NUM_BUFFERS - 1)
    lda_b = fx.Int64(lda * EB)
    ldb_b = fx.Int64(ldb * EB)

    def _bidx(p):
        return fx.Int64(fx.ptrtoint(p))

    def _buf_ptr(s):
        return fx.add_offset(base_ptr, s * PITCH)

    def _gv(base, off, shape, stride):
        return fx.Tensor(fx.make_view(fx.add_offset(base, off), fx.make_layout(shape, stride)))

    def _lv(ptr, shape, stride):
        return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

    def _tdm(gt, outer, stride):
        return fx.rocdl.make_tdm_atom(
            gt,
            [outer, None],
            strides=[stride, None],
            num_warps=1,
            pad_interval=KB,
            pad_amount=LDS_PAD,
            cache_modifier=0,
            early_timeout=True,
        )

    # the TDM extents stop the loads at the last row of A (m_rows) and of B (n_valid)
    gt_a = _gv(gA_base, fx.Int64(a_row0) * lda_b, (tile_m, KB), (KB, 1))
    atom_a = _tdm(gt_a, m_rows, lda_b)
    gt_b = _gv(gB_base, fx.Int64(blk_n) * ldb_b, (tile_n, KB), (KB, 1))
    atom_b = _tdm(gt_b, n_valid, ldb_b)

    def issue(s, kt):
        pa = _buf_ptr(s)
        koff = fx.Int64(kt) * fx.Int64(KB)
        if wave == fx.Int32(0):
            fx.copy(atom_a, gt_a, _lv(pa, (tile_m, KB), (LDS_ROW, 1)), imm_offset=koff)
        if wave == fx.Int32(1 % num_waves):
            fx.copy(
                atom_b, gt_b, _lv(fx.add_offset(pa, B_DELTA), (tile_n, KB), (LDS_ROW, 1)), imm_offset=koff
            )

    wmb = wave_m * warp_tile_m
    wnb = wave_n * warp_tile_n
    lds_load_b128 = _lds_load_b128()

    def _frag(buf, b0):
        v0 = Vec(lds_load_b128(buf, b0))
        v1 = Vec(lds_load_b128(buf, b0 + 32))
        return v0.shuffle(v1, list(range(8)))

    def load_a(buf, wm, ks):
        row = wmb + wm * WMMA_M + lane16
        return _frag(buf, fx.Int64(row * LDS_ROW + ks * KSB + kgrp * 16))

    def load_b(buf, wn, ks):
        col = wnb + wn * WMMA_N + lane16
        return _frag(buf, fx.Int64(B_DELTA + col * LDS_ROW + ks * KSB + kgrp * 16))

    wmma_atom = fx.make_mma_atom(fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, fx.BFloat16, fx.Float32))
    c_frags = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(n_acc)]
    for cf in c_frags:
        cf.store(Vec.filled(8, 0.0, fx.Float32))

    def _rmem(n, v):
        t = fx.make_rmem_tensor(n, fx.Int32)
        t.store(v)
        return t

    KS_DS = (wmma_m_rep + wmma_n_rep) * 2

    def _load_ks(buf, ks):
        act = [_rmem(8, load_a(buf, wm, ks)) for wm in range_constexpr(wmma_m_rep)]
        wt = [_rmem(8, load_b(buf, wn, ks)) for wn in range_constexpr(wmma_n_rep)]
        return act, wt

    def _mma_ks(state):
        act, wt = state
        for wm in range_constexpr(wmma_m_rep):
            for wn_raw in range_constexpr(wmma_n_rep):
                wn = (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw
                idx = wm * wmma_n_rep + wn
                fx.gemm(wmma_atom, c_frags[idx], wt[wn], act[wm], c_frags[idx])

    def _hold_live(state):
        # `llvm.fake.use` emits nothing; it keeps the running sub-step's fragments allocated until its
        # last matrix op, so the interleaved reads of the next sub-step get other registers
        act, wt = state
        for t in act + wt:
            _llvm.call_intrinsic(None, "llvm.fake.use", [_raw(t.load())], [], [])

    def compute_ktile(buf, prefetch_kt):
        """K_WS sub-steps; the last one is returned to run inside the barrier window."""
        ring = [None] * R
        if const_expr(issue_first and prefetch_kt is not None):
            rocdl.sched_barrier(0)
            issue(prefetch_kt % NUM_BUFFERS, prefetch_kt)
            rocdl.sched_barrier(0)
        ring[0] = _load_ks(buf, 0)
        if const_expr(lds_cosched):
            rocdl.sched_dsrd(KS_DS)
            rocdl.sched_barrier(0)
            for ks in range_constexpr(K_WS):
                # only this sub-step's reads are in flight here (R = 2)
                rocdl.s_wait_dscnt(0)
                if const_expr(ks + 1 < K_WS):
                    ring[(ks + 1) % R] = _load_ks(buf, ks + 1)
                if const_expr(ks < K_WS - 1):
                    _mma_ks(ring[ks % R])
                    for _j in range_constexpr(KS_DS):
                        rocdl.sched_dsrd(1)
                        rocdl.sched_mfma(1)
                    rocdl.sched_mfma(n_acc - KS_DS)
                    # after the group hints: placed before them, the hints are ignored
                    _hold_live(ring[ks % R])
                rocdl.sched_barrier(0)
            return ring[(K_WS - 1) % R]
        for ks in range_constexpr(K_WS):
            if const_expr(ks + 1 < K_WS):
                ring[(ks + 1) % R] = _load_ks(buf, ks + 1)
            rocdl.s_wait_dscnt(min(K_WS - 1 - ks, R - 1) * KS_DS)
            if const_expr(ks == 0 and prefetch_kt is not None and not issue_first):
                rocdl.sched_barrier(0)
                issue(prefetch_kt % NUM_BUFFERS, prefetch_kt)
                rocdl.sched_barrier(0)
            if const_expr(ks < K_WS - 1):
                _mma_ks(ring[ks % R])
        rocdl.sched_dsrd(KS_DS)
        for _ks in range_constexpr(K_WS - 1):
            if const_expr(_ks + 1 < K_WS):
                rocdl.sched_dsrd(KS_DS)
            rocdl.sched_mfma(n_acc)
        rocdl.sched_barrier(0)
        return ring[(K_WS - 1) % R]

    def split_fence(tail):
        tdm_ops.tensor_wait(0)
        rocdl.sched_barrier(0)
        rocdl.s_barrier_signal(WG_BARRIER)
        rocdl.sched_barrier(0)
        _mma_ks(tail)
        rocdl.sched_barrier(0)
        rocdl.s_barrier_wait(WG_BARRIER)

    issue(0, 0)
    _pipeline_fence()
    for kt in range(n_steady):
        buf = _bidx(_buf_ptr(kt % NUM_BUFFERS))
        split_fence(compute_ktile(buf, kt + 1))
    buf = _bidx(_buf_ptr(n_steady % NUM_BUFFERS))
    _mma_ks(compute_ktile(buf, None))

    # ---- epilogue: accumulators -> LDS (row-major tile) -> 16 B buffer stores ----
    accs = [c_frags[idx].load() for idx in range_constexpr(n_acc)]
    _pipeline_fence()
    for wm in range_constexpr(wmma_m_rep):
        row_rel = wmb + wm * WMMA_M + lane16
        for wn in range_constexpr(wmma_n_rep):
            col_rel = wnb + wn * WMMA_N + kgrp * 8
            h = accs[wm * wmma_n_rep + wn].to(fx.BFloat16)
            fx.ptr_store(h.bitcast(fx.Int8), base_ptr + (row_rel * tile_n + col_rel) * EB)
    gpu.barrier()
    chunks_per_row = tile_n * EB // 16
    c_res = create_buffer_resource_from_addr(c_addr, num_records_bytes=m_rows * fx.Int32(ldc * EB))
    dropped = m_rows * fx.Int32(ldc // 2)  # first word past num_records: the store is dropped
    lds_c = fx.Int32(_bidx(base_ptr))
    for i in range_constexpr(tile_m * chunks_per_row // block):
        chunk = tid + fx.Int32(i * block)
        row = chunk // fx.Int32(chunks_per_row)
        c16 = chunk % fx.Int32(chunks_per_row)
        v = lds_load_b128(lds_c, row * fx.Int32(tile_n * EB) + c16 * fx.Int32(16))
        word = row * fx.Int32(ldc // 2) + c16 * fx.Int32(4)
        word = (c16 * fx.Int32(8) < n_valid).select(word, dropped)
        buffer_store(v, c_res, word)


def _tile_mn(pid, m_blocks: int, n_blocks: int, group_m: int):
    """(m-block, n-block) of tile ``pid``: GROUP_M super-tiles over the m-blocks in launch order."""
    num_pid_in_group = fx.Int32(group_m * n_blocks)
    first_m = (pid // num_pid_in_group) * fx.Int32(group_m)
    rest_m = fx.Int32(m_blocks) - first_m
    group_size_m = (rest_m < fx.Int32(group_m)).select(rest_m, fx.Int32(group_m))
    pid_in_group = pid % num_pid_in_group
    lm = rocdl.readfirstlane(T.i32, first_m + pid_in_group % group_size_m)
    nb = rocdl.readfirstlane(T.i32, pid_in_group // group_size_m)
    return lm, nb


@flyc.jit
def _launch_gemm_bf16_nt(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    stream: fx.Stream,
    i32_m: fx.Int32,
    M_BLOCKS: Constexpr[int],
    N: Constexpr[int],
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    group_m: Constexpr[int],
    issue_first: Constexpr[int],
    lds_cosched: Constexpr[int],
):
    block = m_warp * n_warp * WAVE
    arena_bytes = tile_geometry(tile_m, tile_n, tile_k)[3]
    if arena_bytes > GFX1250_LDS_BYTES:
        raise ValueError(f"LDS arena {arena_bytes} B exceeds {GFX1250_LDS_BYTES} B")
    n_blocks = (N + tile_n - 1) // tile_n
    tiles = M_BLOCKS * n_blocks

    @flyc.kernel(name="gemm_bf16_nt_gfx1250", known_block_size=[block, 1, 1])
    def gemm_bf16_nt(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        i32_m: fx.Int32,
    ):
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)
        pid = fx.Int32(fx.block_idx.x)
        block_m, block_n = _tile_mn(pid, M_BLOCKS, n_blocks, group_m)
        m_row = block_m * fx.Int32(tile_m)
        rest_m = i32_m - m_row
        m_rows = (rest_m < fx.Int32(tile_m)).select(rest_m, fx.Int32(tile_m))
        blk_n = block_n * fx.Int32(tile_n)
        c_addr = fx.Int64(fx.ptrtoint(arg_c)) + (fx.Int64(m_row) * fx.Int64(N) + fx.Int64(blk_n)) * fx.Int64(
            EB
        )
        _nt_tile(
            arena.base_ptr,
            gA_base=fx.recast_iter(fx.Int8, arg_a),
            lda=K,
            a_row0=m_row,
            gB_base=fx.recast_iter(fx.Int8, arg_b),
            ldb=K,
            blk_n=blk_n,
            c_addr=c_addr,
            ldc=N,
            m_rows=m_rows,
            n_valid=fx.Int32(N) - blk_n,
            i32_k=fx.Int32(K),
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            m_warp=m_warp,
            n_warp=n_warp,
            issue_first=bool(issue_first),
            lds_cosched=bool(lds_cosched),
        )

    gemm_bf16_nt(arg_c, arg_a, arg_b, i32_m).launch(grid=(tiles, 1, 1), block=(block, 1, 1), stream=stream)


_launch_gemm_bf16_nt.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}

_COMPILED: dict = {}
_CONSTEXPR0 = 5


@functools.lru_cache(maxsize=16)
def _gcn_arch(device_index: int) -> str:
    props = torch.cuda.get_device_properties(device_index)
    return str(getattr(props, "gcnArchName", "") or "")


def _require_gfx1250(device: torch.device) -> None:
    if device.type != "cuda":
        raise RuntimeError(f"the FlyDSL gfx1250 GEMM needs ROCm device tensors, got device '{device}'")
    index = device.index if device.index is not None else torch.cuda.current_device()
    arch = _gcn_arch(index)
    if "gfx1250" not in arch:
        raise RuntimeError(
            f"gemm_bf16_kernel_gfx1250 is built for gfx1250 only (wave32, WMMA, the TDM engine), but device "
            f"{index} reports gcnArchName={arch!r}. Dispatch through gemm / BackendType.FLYDSL instead."
        )


def _as_ptr(t: torch.Tensor):
    return flyc.from_c_void_p(fx.Int8, t.data_ptr(), assumed_align=16)


def _tile_k(K: int) -> int:
    return 128 if K % 128 == 0 and K // 128 >= NUM_BUFFERS else K_TILE_MIN


def gemm_bf16_nt_gfx1250_supported(a: torch.Tensor, b: torch.Tensor, tile_m: int = 256) -> bool:
    """Whether ``gemm_bf16_nt_gfx1250(a, b)`` takes these operands (the device is not checked)."""
    if a.dim() != 2 or b.dim() != 2:
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    M, K = a.shape
    N = b.shape[0]
    ok = b.shape[1] == K and M > 0 and N > 0
    ok = ok and N % N_ALIGN == 0 and K % K_TILE_MIN == 0 and K // _tile_k(K) >= NUM_BUFFERS
    # the epilogue's buffer resource spans tile_m rows of C in 32-bit bytes
    ok = ok and tile_m * N * EB < 2**31
    ok = ok and a.is_contiguous() and b.is_contiguous()
    return ok and a.data_ptr() % 16 == 0 and b.data_ptr() % 16 == 0


def gemm_bf16_nt_gfx1250(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    group_m: int = 16,
    issue_first: int = 1,
    lds_cosched: int = -1,
) -> torch.Tensor:
    """``a @ b.T`` in bf16 (fp32 accumulation): ``a`` ``[M, K]``, ``b`` ``[N, K]``, both contiguous;
    the result ``[M, N]``, into ``out`` when given. ``N`` is a multiple of 8, ``K`` of 64 and at least
    128. ``tile_k`` 0 is 128 when it divides K into two or more k-tiles, else 64. ``issue_first`` and
    ``lds_cosched`` are ``_nt_tile``'s (``lds_cosched`` -1: wherever the tile allows it)."""
    _require_gfx1250(a.device)
    assert gemm_bf16_nt_gfx1250_supported(a, b, tile_m), (
        f"unsupported operands: a {tuple(a.shape)} {a.dtype}, b {tuple(b.shape)} {b.dtype} "
        f"(bf16, contiguous, 16-byte aligned, N % {N_ALIGN} == 0, K % {K_TILE_MIN} == 0, K >= {2 * K_TILE_MIN})"
    )
    M, K = a.shape
    N = b.shape[0]
    tile_k = tile_k or _tile_k(K)
    assert K % tile_k == 0 and K // tile_k >= NUM_BUFFERS, "K must be a whole number of >= 2 k-tiles"
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)
    assert out.shape == (M, N) and out.dtype == a.dtype and out.is_contiguous() and out.data_ptr() % 16 == 0
    args = (
        _as_ptr(out),
        _as_ptr(a),
        _as_ptr(b),
        torch.cuda.current_stream(),
        M,
        (M + tile_m - 1) // tile_m,
        N,
        K,
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        group_m,
        int(issue_first),
        resolve_lds_cosched(lds_cosched, issue_first, tile_m, tile_n, m_warp, n_warp),
    )
    key = args[_CONSTEXPR0:]
    fn = _COMPILED.get(key)
    if fn is None:
        # flyc.compile runs the launch itself (and returns None under FlyDSL's COMPILE_ONLY)
        fn = flyc.compile(_launch_gemm_bf16_nt, *args)
        if fn is not None:
            _COMPILED[key] = fn
    else:
        fn(*args)
    return out
