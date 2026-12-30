###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Persistent Triton grouped-M GEMM (CPU-sync-free) for bf16 and fp16, NT and NN, with the launch configuration for
gfx950.

Migrated from main cacd0a7a: the device code of ``primus_turbo/triton/grouped_gemm/grouped_gemm_kernel.py``
(``_grouped_bf16_persistent_gemm_kernel`` and the tile body it calls) and of ``grouped_gemm_helper.py`` (the tile <->
group mapping, the XCD swizzle, the K loop) is unchanged, its weight segments included, of which ``launch`` passes
one. ``_get_gg_bf16_fwd_config`` is the helper's, reduced to
the gfx950 branch.
``launch`` is the static-stride branch of ``grouped_gemm_triton_kernel``, writing into a given ``out``. The
work-stealing kernel is not here. See ``provenance`` in the manifest.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from primus_turbo.common.triton.gemm_host.knobs import scoped_amd_knobs

from .origami_select import origama_select_params

NUM_XCDS = 8


@functools.lru_cache(maxsize=None)
def _cus_of(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def get_num_cus() -> int:
    """The CUs of the current GPU: main's ``primus_turbo.pytorch.core.utils.get_num_cus``, which is cached for the
    process; here once per GPU."""
    return _cus_of(torch.cuda.current_device())


@functools.lru_cache(maxsize=256)
def _get_gg_bf16_fwd_config(avg_m, N, K, dtype_a, dtype_b, trans_b, G, num_sms):
    """Cached kernel config for BF16 grouped GEMM forward."""
    is_tn = not trans_b
    BLOCK_M, BLOCK_N = 256, 256
    if is_tn:
        BLOCK_K, num_stages_val = 64, 2
    else:
        BLOCK_K, num_stages_val = 32, 3
    group_m = 4
    cache_a, cache_b = ".ca", ".ca"
    chunk_size = 32

    origami_params = origama_select_params(
        avg_m,
        N,
        K,
        dtype_a,
        dtype_a,
        dtype_b,
        trans_a=False,
        trans_b=trans_b,
    )
    if origami_params is not None:
        om, on, ok, ogm, oc_a, oc_b = origami_params
        if min(om, on) >= 128 and ok == BLOCK_K:
            BLOCK_M, BLOCK_N, group_m = om, on, ogm
            cache_a, cache_b = oc_a, oc_b
    return BLOCK_M, BLOCK_N, BLOCK_K, group_m, cache_a, cache_b, num_stages_val, chunk_size


# ===============================================================================
# Device code, unchanged: grouped_gemm_helper.py
# ===============================================================================


@triton.jit
def _chiplet_transform_chunked(
    pid,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    if pid > (NUM_SMS // (NUM_XCDS * CHUNK_SIZE)) * (NUM_XCDS * CHUNK_SIZE):
        return pid
    local_pid = pid // NUM_XCDS
    chunk_idx = local_pid // CHUNK_SIZE
    pos_in_chunk = local_pid % CHUNK_SIZE
    xcd = pid % NUM_XCDS
    return chunk_idx * NUM_XCDS * CHUNK_SIZE + xcd * CHUNK_SIZE + pos_in_chunk


@triton.jit
def _count_group_tiles(
    group_offs_ptr,
    G,
    num_pid_n,
    BLOCK_SIZE_M: tl.constexpr,
):
    """Total number of output tiles across all G groups."""
    total_tiles: tl.int32 = 0
    for _g in range(G):
        m_g = (tl.load(group_offs_ptr + _g + 1) - tl.load(group_offs_ptr + _g)).to(tl.int32)
        total_tiles += tl.cdiv(m_g, BLOCK_SIZE_M) * num_pid_n
    return total_tiles


@triton.jit
def _locate_group(
    global_tile_id,
    group_offs_ptr,
    G,
    num_pid_n,
    BLOCK_SIZE_M: tl.constexpr,
):
    """Resolve a global tile id to the group that owns it.

    Returns ``(group_idx, tile_start, total_tiles)``, where ``tile_start`` is
    the first global tile id belonging to ``group_idx`` (so the group-local id
    is ``global_tile_id - tile_start``) and ``total_tiles`` is the full count
    across all groups.

    Callers must treat ``global_tile_id >= total_tiles`` as out of range and
    skip the tile: past the end, ``group_idx`` has walked off group_offs and
    loading ``group_offs_ptr + group_idx + 1`` would be OOB.
    """
    group_idx: tl.int32 = 0
    tile_start: tl.int32 = 0
    cumsum: tl.int32 = 0
    for _g in range(G):
        m_g_i = (tl.load(group_offs_ptr + _g + 1) - tl.load(group_offs_ptr + _g)).to(tl.int32)
        tiles_g = tl.cdiv(m_g_i, BLOCK_SIZE_M) * num_pid_n
        new_cumsum = cumsum + tiles_g
        if global_tile_id >= new_cumsum:
            group_idx = _g + 1
            tile_start = new_cumsum
        cumsum = new_cumsum
    return group_idx, tile_start, cumsum


@triton.jit
def _gemm_tile_dot(
    A,
    B,
    m_start_g,
    group_idx,
    rm,
    rn,
    K,
    stride_am,
    stride_bg,
    stride_bn,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    """``A[m_start_g + rm, :] @ B[group_idx][:, rn]`` as an fp32 accumulator.

    Takes ``rm``/``rn`` already reduced modulo the group's M and the output N,
    so the caller owns the tile-to-group mapping and any epilogue masking.
    """
    rk = tl.arange(0, BLOCK_SIZE_K)
    # Cast group_idx to int64 to prevent overflow in B group offset
    group_offset_b = group_idx.to(tl.int64) * stride_bg

    A_BASE = A + m_start_g * stride_am + rm[:, None] * stride_am + rk[None, :] * stride_ak
    B_BASE = B + group_offset_b + rk[:, None] * stride_bk + rn[None, :] * stride_bn

    loop_k = tl.cdiv(K, BLOCK_SIZE_K)
    if not EVEN_K:
        loop_k -= 1
    # ``tl.assume(loop_k > 1)`` would be a false assertion for shapes where
    # K <= BLOCK_SIZE_K (loop_k == 1 when EVEN_K, 0 when not). Relax to a
    # condition that always holds, so the compiler can still know the loop
    # count is non-negative without risking miscompilation on tiny K.
    tl.assume(loop_k >= 0)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, loop_k):
        if stride_ak == 1:
            a = tl.load(tl.multiple_of(A_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER_A)
        else:
            a = tl.load(tl.multiple_of(A_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER_A)
        if stride_bk == 1:
            b = tl.load(tl.multiple_of(B_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER_B)
        else:
            b = tl.load(tl.multiple_of(B_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER_B)
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
        A_BASE += BLOCK_SIZE_K * stride_ak
        B_BASE += BLOCK_SIZE_K * stride_bk

    if not EVEN_K:
        rk_last = loop_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
        A_LAST = A + m_start_g * stride_am + rm[:, None] * stride_am + rk_last[None, :] * stride_ak
        B_LAST = B + group_offset_b + rk_last[:, None] * stride_bk + rn[None, :] * stride_bn
        if stride_ak == 1:
            A_LAST = tl.multiple_of(A_LAST, (1, 16))
        else:
            A_LAST = tl.multiple_of(A_LAST, (16, 1))
        if stride_bk == 1:
            B_LAST = tl.multiple_of(B_LAST, (16, 1))
        else:
            B_LAST = tl.multiple_of(B_LAST, (1, 16))
        a = tl.load(A_LAST, mask=rk_last[None, :] < K, other=0.0, cache_modifier=CACHE_MODIFIER_A)
        b = tl.load(B_LAST, mask=rk_last[:, None] < K, other=0.0, cache_modifier=CACHE_MODIFIER_B)
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

    return acc


@triton.jit
def _swizzle_tile(
    local_tile,
    tiles_m,
    tiles_n,
    GROUP_SIZE_M: tl.constexpr,
):
    """Map a group-local tile id to ``(pid_m, pid_n)``, M-major in bands of GROUP_SIZE_M.

    Walking GROUP_SIZE_M rows of tiles before advancing along N lets a band of
    programs share the same B columns, which is what keeps B resident in L2.
    ``tiles_m`` is clamped per band so a short final band stays rectangular.
    """
    num_pid_in_group = GROUP_SIZE_M * tiles_n
    swizzle_group = local_tile // num_pid_in_group
    first_pid_m = swizzle_group * GROUP_SIZE_M
    group_size_m = min(tiles_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
    pid_n = (local_tile % num_pid_in_group) // group_size_m
    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    return pid_m, pid_n


# ===============================================================================
# Device code, unchanged: grouped_gemm_kernel.py
# ===============================================================================


@triton.jit
def _select_segment(group_idx, X, X1, X2, X3, SEG1, SEG2, SEG3, NUM_SEGS: tl.constexpr):
    """``(X_s, group_idx - SEG_s)`` for the segment ``s`` holding ``group_idx`` (see ``MAX_SEGMENTS``); with one
    segment this is ``(X, group_idx)``.

    The pointer a selection returns is no longer a kernel argument, so the AMD backend gives up buffer
    instructions for accesses through it. That costs nothing on the forward kernel's weight loads, which are
    global loads anyway, but would on the variable-K store; see ``_process_variable_k_tile_segments``.
    """
    X_g = X
    group_in_seg = group_idx
    if NUM_SEGS > 1:
        X_g = tl.where(group_idx >= SEG1, X1, X_g)
        group_in_seg = tl.where(group_idx >= SEG1, group_idx - SEG1, group_in_seg)
    if NUM_SEGS > 2:
        X_g = tl.where(group_idx >= SEG2, X2, X_g)
        group_in_seg = tl.where(group_idx >= SEG2, group_idx - SEG2, group_in_seg)
    if NUM_SEGS > 3:
        X_g = tl.where(group_idx >= SEG3, X3, X_g)
        group_in_seg = tl.where(group_idx >= SEG3, group_idx - SEG3, group_in_seg)
    return X_g, group_in_seg


@triton.jit
def _process_grouped_gemm_tile(
    global_tile_id,
    A,
    B,
    B1,
    B2,
    B3,
    C,
    group_offs_ptr,
    G,
    SEG1,
    SEG2,
    SEG3,
    N,
    K,
    stride_am,
    stride_bg,
    stride_bn,
    stride_cm,
    stride_cn,
    num_pid_n,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    NUM_SEGS: tl.constexpr,
):
    """Compute one output tile given its global tile id within the persistent loop.

    The weights come in ``NUM_SEGS`` segments: groups ``[SEG_s, SEG_{s+1})`` (``SEG_0 = 0``) read
    ``B_s[g - SEG_s]``. With one segment the selection below compiles away.
    """
    group_idx, tile_start, total_tiles = _locate_group(
        global_tile_id, group_offs_ptr, G, num_pid_n, BLOCK_SIZE_M
    )
    # Defensive bound: past total_tiles, group_idx has walked off the end of
    # group_offs and the loads below would be OOB. All current callers
    # bound-check, so this is a guard against future misuse.
    if global_tile_id >= total_tiles:
        return

    local_tile = global_tile_id - tile_start
    m_start_g = tl.load(group_offs_ptr + group_idx)  # keep int64 to avoid address overflow
    M_g = (tl.load(group_offs_ptr + group_idx + 1) - tl.load(group_offs_ptr + group_idx)).to(tl.int32)
    tiles_m_g = tl.cdiv(M_g, BLOCK_SIZE_M)
    pid_m, pid_n = _swizzle_tile(local_tile, tiles_m_g, num_pid_n, GROUP_SIZE_M)

    # -- Address computation --
    rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
    rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

    B_g, group_in_seg = _select_segment(group_idx, B, B1, B2, B3, SEG1, SEG2, SEG3, NUM_SEGS)
    acc = _gemm_tile_dot(
        A,
        B_g,
        m_start_g,
        group_in_seg,
        rm,
        rn,
        K,
        stride_am,
        stride_bg,
        stride_bn,
        stride_ak=stride_ak,
        stride_bk=stride_bk,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        EVEN_K=EVEN_K,
        CACHE_MODIFIER_A=CACHE_MODIFIER_A,
        CACHE_MODIFIER_B=CACHE_MODIFIER_B,
        ALLOW_TF32=ALLOW_TF32,
    )

    # -- Store --
    c = acc.to(C.type.element_ty)
    rm_s = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M_g
    rn_s = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
    c_mask = (rm_s[:, None] < M_g) & (rn_s[None, :] < N)
    C_ = C + m_start_g * stride_cm + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
    tl.store(C_, c, c_mask)


@triton.jit()
def _grouped_bf16_persistent_gemm_kernel(
    # Pointers
    A,  # [M_total, K]
    B,  # [G, ?, ?]  -- (K,N) or (N,K) depending on trans_b; first weight segment
    C,  # [M_total, N]
    group_offs_ptr,  # [G+1] int64
    # Dimensions
    G,  # number of groups (runtime)
    N,
    K,
    # Strides
    stride_am,  # A row stride
    stride_bg,  # B group stride: b.stride(0)
    stride_bn,  # B N-stride (within a group)
    stride_cm,  # C row stride
    stride_cn,  # C col stride
    # Weight segments 1..3 and their first groups (see _process_grouped_gemm_tile); unused when NUM_SEGS <= s
    B1,
    B2,
    B3,
    SEG1,
    SEG2,
    SEG3,
    # Constexpr strides (for compiler optimisation)
    stride_ak: tl.constexpr,  # A K-stride (=1 when trans_a=False, contiguous)
    stride_bk: tl.constexpr,  # B K-stride (=1 when trans_b=True)
    # Tile config
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    ALLOW_TF32: tl.constexpr = torch.backends.cuda.matmul.allow_tf32,
    NUM_SEGS: tl.constexpr = 1,
):
    """Persistent grouped GEMM kernel (CPU-sync-free) -- static stride.

    One kernel launch processes ALL groups x ALL tiles.
    Each persistent CU strides through global tile IDs (block_id += grid_size)
    and dispatches per-tile work via ``_process_grouped_gemm_tile``.
    """
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)

    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_tiles = _count_group_tiles(group_offs_ptr, G, num_pid_n, BLOCK_SIZE_M)

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    for global_tile_id in range(pid, total_tiles, NUM_SMS):
        _process_grouped_gemm_tile(
            global_tile_id,
            A,
            B,
            B1,
            B2,
            B3,
            C,
            group_offs_ptr,
            G,
            SEG1,
            SEG2,
            SEG3,
            N,
            K,
            stride_am,
            stride_bg,
            stride_bn,
            stride_cm,
            stride_cn,
            num_pid_n,
            stride_ak=stride_ak,
            stride_bk=stride_bk,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
            GROUP_SIZE_M=GROUP_SIZE_M,
            EVEN_K=EVEN_K,
            CACHE_MODIFIER_A=CACHE_MODIFIER_A,
            CACHE_MODIFIER_B=CACHE_MODIFIER_B,
            ALLOW_TF32=ALLOW_TF32,
            NUM_SEGS=NUM_SEGS,
        )


# ===============================================================================
# Launcher
# ===============================================================================


@scoped_amd_knobs
def launch(a, b, group_offs, out, trans_b, num_cu):
    """``out[offs[g]:offs[g+1]] = a[offs[g]:offs[g+1]] @ op(b[g])`` for every group, ``op`` a transposition with
    ``trans_b``, on at most ``num_cu`` CUs when it is not None. The caller has checked the operands (``entry.py``).

    The static-stride branch of main's ``grouped_gemm_triton_kernel`` with one weight segment and ``out`` given."""
    M_total, K = a.shape
    G = b.shape[0]
    if trans_b:
        N = b.shape[1]
        stride_bk = b.stride(2)  # K is the fast dimension (=1 for contiguous)
        stride_bn = b.stride(1)  # N-stride
    else:
        N = b.shape[2]
        stride_bk = b.stride(1)  # K-stride
        stride_bn = b.stride(2)  # N is the fast dimension (=1 for contiguous)
    stride_ak = a.stride(1)  # =1 for contiguous a

    # Kernel config (cached -- origami + LDS check run only on first call per shape)
    device_num_cus = get_num_cus()
    num_sms = min(num_cu, device_num_cus) if num_cu is not None and num_cu > 0 else device_num_cus
    avg_m = max(M_total // max(G, 1), 256)
    BLOCK_M, BLOCK_N, BLOCK_K, group_m, cache_a, cache_b, num_stages_val, chunk_size = (
        _get_gg_bf16_fwd_config(avg_m, N, K, a.dtype, b.dtype, trans_b, G, num_sms)
    )
    even_k = K % BLOCK_K == 0

    _grouped_bf16_persistent_gemm_kernel[(num_sms,)](
        a,
        b,
        out,
        group_offs,
        G,
        N,
        K,
        a.stride(0),
        b.stride(0),
        stride_bn,
        out.stride(0),
        out.stride(1),
        b,  # weight segments 1..3 and their first groups: one segment
        b,
        b,
        G,
        G,
        G,
        stride_ak=stride_ak,
        stride_bk=stride_bk,
        BLOCK_SIZE_M=BLOCK_M,
        BLOCK_SIZE_N=BLOCK_N,
        BLOCK_SIZE_K=BLOCK_K,
        GROUP_SIZE_M=group_m,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CHUNK_SIZE=chunk_size,
        EVEN_K=even_k,
        CACHE_MODIFIER_A=cache_a,
        CACHE_MODIFIER_B=cache_b,
        NUM_SEGS=1,
        num_warps=8,
        num_stages=num_stages_val,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
