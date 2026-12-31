###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Persistent Triton variable-K grouped GEMM (CPU-sync-free) for bf16 and fp16, the weight gradient of a mixture of
experts: ``out[g] = lhs[rows of g].T @ rhs[rows of g]``, with the launch configuration for gfx1250.

Migrated from main cacd0a7a: the device code of ``primus_turbo/triton/grouped_gemm/grouped_gemm_kernel.py``
(``_grouped_variable_k_gemm_kernel`` and what it calls) and of ``grouped_gemm_helper.py`` (the XCD swizzle, the tile
swizzle) with one change: each group's length is read from ``group_lens_ptr`` instead of being the difference of two
offsets, so that padding rows the offsets leave are not summed (main's callers never had any). Its output segments
are kept, of which ``launch`` passes one. ``_get_gg_bf16_vk_config`` is main's, reduced to
the branch of every architecture but gfx950 (tuned on gfx942).
``_get_gg_bf16_vk_alt_tile`` drops its ``is_gfx950()`` test, false here, and the cost model of the
device-side tile choice reads the lengths too.
``launch`` is the static-stride branch of ``grouped_gemm_variable_k_triton_kernel`` with a given ``out``. The
work-stealing kernel is not here. See ``provenance`` in the manifest.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from primus_turbo.common.triton.gemm_host.knobs import scoped_amd_knobs

NUM_XCDS = 8


@functools.lru_cache(maxsize=None)
def _cus_of(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def get_num_cus() -> int:
    """The CUs of the current GPU: main's ``primus_turbo.pytorch.core.utils.get_num_cus``, which is cached for the
    process; here once per GPU."""
    return _cus_of(torch.cuda.current_device())


@functools.lru_cache(maxsize=256)
def _get_gg_bf16_vk_config(OUT_M, OUT_N, avg_k, dtype_lhs, dtype_rhs, G, num_sms):
    """Cached kernel config for BF16 grouped GEMM variable-K backward."""
    # BLOCK_K=32 (not 64): on Triton 3.8.0 the 256x256x64 variable-K tile
    # overflows the VGPR file and spills (n_regs=256, n_spills=65), making
    # this kernel up to 5.4x slower than on Triton 3.7.1 (AIMA-250). BK=32
    # keeps the 256x256 output tile, drops spills to 0, and is 1.6-3.5x
    # faster in microbench / 1.44x faster end-to-end. Matches gfx950 above.
    #
    # The persistent grid hands tile t to CTA t % num_sms, and a tile takes time proportional to
    # its group's K, which is only known on the device. When the grid has more than one round of
    # tiles, halving the tile stacks a CTA's tiles from more groups and can end up slower than
    # 256x256 for some token distributions. So use 256x128 / 128x256 (BLOCK_K=64, no VGPR
    # spills) only when they fit in a single round: every CTA then runs one tile, the longest
    # tile is half as long for any distribution, and an under-filled grid gets more CTAs busy.
    # The tile must divide OUT_N: the epilogue wraps a partial last N tile onto the first
    # columns, which races under beta=1 accumulation.
    BLOCK_M, BLOCK_N, BLOCK_K = 256, 256, 32
    for bm, bn in ((256, 128), (128, 256)):
        if OUT_N % bn == 0 and G * triton.cdiv(OUT_M, bm) * triton.cdiv(OUT_N, bn) <= num_sms:
            BLOCK_M, BLOCK_N, BLOCK_K = bm, bn, 64
            break
    group_m = 4
    num_stages_val = 2
    cache_a, cache_b = ".ca", ".ca"
    chunk_size = 64 if num_sms >= NUM_XCDS * 64 else 32

    return BLOCK_M, BLOCK_N, BLOCK_K, group_m, cache_a, cache_b, num_stages_val, chunk_size


# Cost model the variable-K kernel uses to pick between the two tile shapes on the device: a tile
# takes about COST0 + K_g * COSTK (units of 0.5 ns; K_g is its group's row count). Fitted on
# MI300X from two evenly distributed fc2 wgrad runs, then used unchanged.
_VK_COST_BIG = (26200, 141)  # 256x256x32
_VK_COST_ALT = (16800, 79)  # 256x128x64 / 128x256x64
# The alternative tile is used only if its estimated makespan is below this percentage of the
# default tile's; the margin covers the model error (up to ~7% measured).
_VK_ALT_MAX_PCT = 92
# More rounds than this and the model's error compounds; the default tile is kept.
_VK_ALT_MAX_ROUNDS = 4
# Choosing on the device costs ~2 us per launch (a dependent read of group_offs before the first
# tile). It is offered only when the kernel is known to run at least this long (microseconds), so
# that cost stays within ~1%.
_VK_ALT_MIN_US = 200


@functools.lru_cache(maxsize=256)
def _get_gg_bf16_vk_alt_tile(OUT_M, OUT_N, G, num_sms, BLOCK_M, BLOCK_N):
    """Smaller (BLOCK_M, BLOCK_N) the static variable-K kernel may pick on the device, or None.

    Only for the gfx942 default tile when the grid has several rounds (when the split tiles fit in
    one, ``_get_gg_bf16_vk_config`` already chose them). The kernel then compares the makespan of
    both layouts for the actual group sizes and runs the faster one.
    """
    if (BLOCK_M, BLOCK_N) != (256, 256) or OUT_N % 128 != 0:
        return None
    rounds_big = triton.cdiv(G * triton.cdiv(OUT_M, 256) * triton.cdiv(OUT_N, 256), num_sms)
    rounds_alt = triton.cdiv(G * triton.cdiv(OUT_M, 256) * triton.cdiv(OUT_N, 128), num_sms)
    return (256, 128) if 2 <= rounds_big and rounds_alt <= _VK_ALT_MAX_ROUNDS else None


def _get_gg_bf16_vk_alt_kwargs(OUT_M, OUT_N, G, num_sms, BLOCK_M, BLOCK_N, avg_k):
    """Extra constexprs that make the static variable-K kernel choose its tile on the device (or {}).

    ``avg_k`` is the mean group size. The kernel takes at least the default tile's total cost spread
    over the CTAs, whatever the distribution; shorter than ``_VK_ALT_MIN_US`` keeps the default.
    """
    alt = _get_gg_bf16_vk_alt_tile(OUT_M, OUT_N, G, num_sms, BLOCK_M, BLOCK_N)
    if alt is None:
        return {}
    tiles = G * triton.cdiv(OUT_M, BLOCK_M) * triton.cdiv(OUT_N, BLOCK_N)
    if tiles * (_VK_COST_BIG[0] + _VK_COST_BIG[1] * avg_k) / (num_sms * 2000) < _VK_ALT_MIN_US:
        return {}
    return dict(
        ALT_BLOCK_M=alt[0],
        ALT_BLOCK_N=alt[1],
        ALT_BLOCK_K=64,
        BIG_ROUNDS=triton.cdiv(G * triton.cdiv(OUT_M, BLOCK_M) * triton.cdiv(OUT_N, BLOCK_N), num_sms),
        ALT_ROUNDS=triton.cdiv(G * triton.cdiv(OUT_M, alt[0]) * triton.cdiv(OUT_N, alt[1]), num_sms),
        SMS_POW2=triton.next_power_of_2(num_sms),
        COST_BIG0=_VK_COST_BIG[0],
        COST_BIGK=_VK_COST_BIG[1],
        COST_ALT0=_VK_COST_ALT[0],
        COST_ALTK=_VK_COST_ALT[1],
        ALT_MAX_PCT=_VK_ALT_MAX_PCT,
    )


# ===============================================================================
# Device code: grouped_gemm_helper.py, unchanged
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
# Device code: grouped_gemm_kernel.py, the lengths from group_lens_ptr
# ===============================================================================


@triton.jit
def _process_variable_k_tile(
    global_tile,
    LHS,
    RHS,
    C,
    C_FIRST_GROUP,  # group stored at C[0]: group g goes to C[g - C_FIRST_GROUP]
    scale,  # per-CTA constant; ignored when IS_FP8=False
    group_offs_ptr,
    group_lens_ptr,
    OUT_M,
    OUT_N,
    stride_lhs_m,
    stride_rhs_m,
    stride_cg,
    stride_cm,
    stride_cn,
    tiles_m,
    tiles_n,
    tiles_per_group,
    stride_lhs_n: tl.constexpr,
    stride_rhs_n: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    IS_FP8: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BETA_IS_ONE: tl.constexpr,
):
    """Compute one variable-K output tile given its global tile id.

    With ``BETA_IS_ONE=True`` the tile is accumulated into whatever ``C`` already
    holds (``C += LHS_g^T @ RHS_g``) instead of overwriting it, which is the
    ``D = beta*D + alpha*A*B`` pattern with beta=1.
    """
    # -- Map to (group, local_tile) -- simple div/mod, O(1) --
    group_idx = global_tile // tiles_per_group
    local_tile = global_tile - group_idx * tiles_per_group

    pid_m, pid_n = _swizzle_tile(local_tile, tiles_m, tiles_n, GROUP_SIZE_M)

    # -- Group boundaries --
    m_start = tl.load(group_offs_ptr + group_idx)
    M_g = tl.load(group_lens_ptr + group_idx).to(tl.int32)
    if BETA_IS_ONE:
        # A group without rows adds nothing to its output: neither read nor write it.
        has_rows = M_g > 0
    else:
        has_rows = True
    if has_rows:
        # -- Output indices --
        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % OUT_M
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % OUT_N
        rk = tl.arange(0, BLOCK_SIZE_K)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # -- Base pointers (LHS^T[rm, rk] = LHS[m_start + rk, rm]) --
        LHS_BASE = LHS + m_start * stride_lhs_m + rm[:, None] * stride_lhs_n + rk[None, :] * stride_lhs_m
        RHS_BASE = RHS + m_start * stride_rhs_m + rk[:, None] * stride_rhs_m + rn[None, :] * stride_rhs_n

        # -- K-loop over M_g (variable per group, always masked) --
        loop_k = tl.cdiv(M_g, BLOCK_SIZE_K)
        acc_dtype = tl.float32
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

        for k in range(loop_k):
            k_start = k * BLOCK_SIZE_K
            mask_k = (k_start + tl.arange(0, BLOCK_SIZE_K)) < M_g

            if stride_lhs_n == 1:
                a = tl.load(
                    tl.multiple_of(LHS_BASE, (16, 1)),
                    mask=mask_k[None, :],
                    other=0.0,
                    cache_modifier=CACHE_MODIFIER_A,
                )
            else:
                a = tl.load(
                    tl.multiple_of(LHS_BASE, (1, 16)),
                    mask=mask_k[None, :],
                    other=0.0,
                    cache_modifier=CACHE_MODIFIER_A,
                )
            if stride_rhs_n == 1:
                b = tl.load(
                    tl.multiple_of(RHS_BASE, (1, 16)),
                    mask=mask_k[:, None],
                    other=0.0,
                    cache_modifier=CACHE_MODIFIER_B,
                )
            else:
                b = tl.load(
                    tl.multiple_of(RHS_BASE, (16, 1)),
                    mask=mask_k[:, None],
                    other=0.0,
                    cache_modifier=CACHE_MODIFIER_B,
                )

            if IS_FP8:
                acc += tl.dot(a, b, input_precision="ieee")
            else:
                acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

            LHS_BASE += BLOCK_SIZE_K * stride_lhs_m
            RHS_BASE += BLOCK_SIZE_K * stride_rhs_m

        # -- Apply scaling and store --
        if IS_FP8:
            acc *= scale
        rm_s = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        rn_s = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        rn_s = tl.max_contiguous(tl.multiple_of(rn_s, BLOCK_SIZE_N), BLOCK_SIZE_N)
        c_mask = (rm_s[:, None] < OUT_M) & (rn_s[None, :] < OUT_N)
        C_ = (
            C
            + (group_idx - C_FIRST_GROUP).to(tl.int64) * stride_cg
            + rm_s[:, None] * stride_cm
            + rn_s[None, :] * stride_cn
        )
        if BETA_IS_ONE:
            # Read the previous value of this tile and fold it into the FP32
            # accumulator before the cast. Costs one extra HBM read per output tile,
            # which is nearly free in the bandwidth-bound regime since the tile is
            # written anyway, and it removes the standalone accumulation kernel the
            # caller would otherwise have to launch over the whole output.
            acc += tl.load(C_, mask=c_mask, other=0.0).to(acc_dtype)
        c = acc.to(C.type.element_ty)
        tl.store(C_, c, c_mask)


@triton.jit
def _pick(s: tl.constexpr, X0, X1, X2, X3):
    """``X_s``, resolved at compile time, so a pointer comes back as the kernel argument itself."""
    X = X0
    if s == 1:
        X = X1
    if s == 2:
        X = X2
    if s == 3:
        X = X3
    return X


@triton.jit
def _process_variable_k_tile_segments(
    global_tile,
    LHS,
    RHS,
    C,
    C1,
    C2,
    C3,
    scale,
    group_offs_ptr,
    group_lens_ptr,
    SEG1,
    SEG2,
    SEG3,
    OUT_M,
    OUT_N,
    stride_lhs_m,
    stride_rhs_m,
    stride_cg,
    stride_cm,
    stride_cn,
    tiles_m,
    tiles_n,
    tiles_per_group,
    stride_lhs_n: tl.constexpr,
    stride_rhs_n: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    IS_FP8: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BETA_IS_ONE: tl.constexpr,
    NUM_SEGS: tl.constexpr,
):
    """``_process_variable_k_tile`` with the output in ``NUM_SEGS`` segments, the same way as the forward
    kernel's weights: group ``g`` in ``[SEG_s, SEG_{s+1})`` writes ``C_s[g - SEG_s]``.

    Each segment gets its own copy of the whole tile, called with that segment's kernel-argument pointer.
    Through a selected pointer the AMD backend would give up buffer instructions for the output, and a branch
    around the epilogue alone keeps the accumulator live across it and spills; both measured +13% on a BF16
    wgrad. An offset between segments from one base pointer is no option either: it breaks the backend's
    assumption that a buffer access stays within 2 GB of its argument.
    """
    if NUM_SEGS == 1:
        _process_variable_k_tile(
            global_tile,
            LHS,
            RHS,
            C,
            0,
            scale,
            group_offs_ptr,
            group_lens_ptr,
            OUT_M,
            OUT_N,
            stride_lhs_m,
            stride_rhs_m,
            stride_cg,
            stride_cm,
            stride_cn,
            tiles_m,
            tiles_n,
            tiles_per_group,
            stride_lhs_n,
            stride_rhs_n,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            GROUP_SIZE_M,
            IS_FP8,
            CACHE_MODIFIER_A,
            CACHE_MODIFIER_B,
            ALLOW_TF32,
            BETA_IS_ONE,
        )
    else:
        group_idx = global_tile // tiles_per_group
        for s in tl.static_range(NUM_SEGS):
            first = _pick(s, 0, SEG1, SEG2, SEG3)
            if s == NUM_SEGS - 1:
                in_segment = group_idx >= first
            else:
                in_segment = (group_idx >= first) & (group_idx < _pick(s + 1, 0, SEG1, SEG2, SEG3))
            if in_segment:
                _process_variable_k_tile(
                    global_tile,
                    LHS,
                    RHS,
                    _pick(s, C, C1, C2, C3),
                    first,
                    scale,
                    group_offs_ptr,
                    group_lens_ptr,
                    OUT_M,
                    OUT_N,
                    stride_lhs_m,
                    stride_rhs_m,
                    stride_cg,
                    stride_cm,
                    stride_cn,
                    tiles_m,
                    tiles_n,
                    tiles_per_group,
                    stride_lhs_n,
                    stride_rhs_n,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                    BLOCK_SIZE_K,
                    GROUP_SIZE_M,
                    IS_FP8,
                    CACHE_MODIFIER_A,
                    CACHE_MODIFIER_B,
                    ALLOW_TF32,
                    BETA_IS_ONE,
                )


@triton.jit
def _variable_k_static_loop(
    pid,
    total_tiles,
    LHS,
    RHS,
    C,
    C1,
    C2,
    C3,
    scale,
    group_offs_ptr,
    group_lens_ptr,
    SEG1,
    SEG2,
    SEG3,
    OUT_M,
    OUT_N,
    stride_lhs_m,
    stride_rhs_m,
    stride_cg,
    stride_cm,
    stride_cn,
    tiles_m,
    tiles_n,
    tiles_per_group,
    stride_lhs_n: tl.constexpr,
    stride_rhs_n: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    IS_FP8: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BETA_IS_ONE: tl.constexpr,
    NUM_SEGS: tl.constexpr,
):
    """Static persistent loop of the variable-K kernel: this CTA takes tiles pid, pid + NUM_SMS, ..."""
    for global_tile in range(pid, total_tiles, NUM_SMS):
        _process_variable_k_tile_segments(
            global_tile,
            LHS,
            RHS,
            C,
            C1,
            C2,
            C3,
            scale,
            group_offs_ptr,
            group_lens_ptr,
            SEG1,
            SEG2,
            SEG3,
            OUT_M,
            OUT_N,
            stride_lhs_m,
            stride_rhs_m,
            stride_cg,
            stride_cm,
            stride_cn,
            tiles_m,
            tiles_n,
            tiles_per_group,
            stride_lhs_n=stride_lhs_n,
            stride_rhs_n=stride_rhs_n,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
            GROUP_SIZE_M=GROUP_SIZE_M,
            IS_FP8=IS_FP8,
            CACHE_MODIFIER_A=CACHE_MODIFIER_A,
            CACHE_MODIFIER_B=CACHE_MODIFIER_B,
            ALLOW_TF32=ALLOW_TF32,
            BETA_IS_ONE=BETA_IS_ONE,
            NUM_SEGS=NUM_SEGS,
        )


@triton.jit
def _vk_makespan(
    group_offs_ptr,
    group_lens_ptr,
    total_tiles,
    tiles_per_group,
    NUM_SMS: tl.constexpr,
    SMS_POW2: tl.constexpr,
    ROUNDS: tl.constexpr,
    COST0: tl.constexpr,
    COSTK: tl.constexpr,
):
    """Estimated finish time of the static schedule: the largest per-CTA sum of tile costs.

    CTA c runs tiles c, c + NUM_SMS, ...; a tile of group g costs ``COST0 + K_g * COSTK``.
    The sum is exact integer arithmetic, so every CTA gets the same answer.
    """
    cta = tl.arange(0, SMS_POW2)
    busy = tl.zeros((SMS_POW2,), dtype=tl.int64)
    for r in tl.static_range(ROUNDS):
        tile = r * NUM_SMS + cta
        valid = (cta < NUM_SMS) & (tile < total_tiles)
        g = tile // tiles_per_group
        rows = tl.load(group_lens_ptr + g, mask=valid, other=0)
        busy += tl.where(valid, COST0 + rows * COSTK, 0)
    return tl.max(busy, axis=0)


@triton.jit
def _vk_use_alt(
    group_offs_ptr,
    group_lens_ptr,
    G,
    tiles_per_group,
    tiles_per_group_alt,
    NUM_SMS: tl.constexpr,
    SMS_POW2: tl.constexpr,
    BIG_ROUNDS: tl.constexpr,
    ALT_ROUNDS: tl.constexpr,
    COST_BIG0: tl.constexpr,
    COST_BIGK: tl.constexpr,
    COST_ALT0: tl.constexpr,
    COST_ALTK: tl.constexpr,
    ALT_MAX_PCT: tl.constexpr,
):
    """True when the alternative tile shape is estimated to finish clearly before the default one."""
    span_big = _vk_makespan(
        group_offs_ptr,
        group_lens_ptr,
        G * tiles_per_group,
        tiles_per_group,
        NUM_SMS,
        SMS_POW2,
        BIG_ROUNDS,
        COST_BIG0,
        COST_BIGK,
    )
    span_alt = _vk_makespan(
        group_offs_ptr,
        group_lens_ptr,
        G * tiles_per_group_alt,
        tiles_per_group_alt,
        NUM_SMS,
        SMS_POW2,
        ALT_ROUNDS,
        COST_ALT0,
        COST_ALTK,
    )
    return span_alt * 100 < span_big * ALT_MAX_PCT


@triton.jit()
def _grouped_variable_k_gemm_kernel(
    # C[g] = LHS_g^T @ RHS_g [* scale if IS_FP8]
    LHS,
    RHS,
    C,  # first output segment
    LHS_scale_ptr,
    RHS_scale_ptr,  # only used if IS_FP8
    group_offs_ptr,  # [G+1] int64
    group_lens_ptr,  # [G] int64: rows of group g from group_offs_ptr[g]
    G,  # number of groups
    OUT_M,
    OUT_N,  # output dimensions (fixed across groups)
    # Strides
    stride_lhs_m,
    stride_rhs_m,
    stride_cg,
    stride_cm,
    stride_cn,
    # Output segments 1..3 and their first groups (see _process_variable_k_tile_segments); unused when
    # NUM_SEGS <= s
    C1,
    C2,
    C3,
    SEG1,
    SEG2,
    SEG3,
    stride_lhs_n: tl.constexpr,
    stride_rhs_n: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    IS_FP8: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    ALLOW_TF32: tl.constexpr = torch.backends.cuda.matmul.allow_tf32,
    BETA_IS_ONE: tl.constexpr = False,
    ALT_BLOCK_M: tl.constexpr = 0,
    ALT_BLOCK_N: tl.constexpr = 0,
    ALT_BLOCK_K: tl.constexpr = 0,
    BIG_ROUNDS: tl.constexpr = 0,
    ALT_ROUNDS: tl.constexpr = 0,
    SMS_POW2: tl.constexpr = 0,
    COST_BIG0: tl.constexpr = 0,
    COST_BIGK: tl.constexpr = 0,
    COST_ALT0: tl.constexpr = 0,
    COST_ALTK: tl.constexpr = 0,
    ALT_MAX_PCT: tl.constexpr = 0,
    NUM_SEGS: tl.constexpr = 1,
):
    """Persistent grouped variable-K GEMM kernel for backward (static stride).

    With ``BETA_IS_ONE=True`` the kernel computes ``C = C + LHS_g^T @ RHS_g``, so a
    caller holding a gradient-accumulation buffer can pass it as ``C`` and have the
    accumulation folded into the GEMM's epilogue.

    With ``ALT_BLOCK_M != 0`` the kernel holds a second tile shape and, from the group sizes in
    ``group_lens_ptr``, picks the one whose static schedule finishes first (``_vk_makespan``) before
    it starts, so the choice needs no host sync and no extra launch. Each output tile is computed
    by one CTA with the same K order under either shape.
    """
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)

    tiles_m = tl.cdiv(OUT_M, BLOCK_SIZE_M)
    tiles_n = tl.cdiv(OUT_N, BLOCK_SIZE_N)
    tiles_per_group = tiles_m * tiles_n
    total_tiles = G * tiles_per_group

    tl.assume(stride_lhs_m > 0)
    tl.assume(stride_lhs_n > 0)
    tl.assume(stride_rhs_m > 0)
    tl.assume(stride_rhs_n > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    scale = tl.zeros((), dtype=tl.float32)
    if IS_FP8:
        scale = tl.load(LHS_scale_ptr) * tl.load(RHS_scale_ptr)

    if ALT_BLOCK_M != 0:
        tiles_m_alt = tl.cdiv(OUT_M, ALT_BLOCK_M)
        tiles_n_alt = tl.cdiv(OUT_N, ALT_BLOCK_N)
        tiles_per_group_alt = tiles_m_alt * tiles_n_alt
        use_alt = _vk_use_alt(
            group_offs_ptr,
            group_lens_ptr,
            G,
            tiles_per_group,
            tiles_per_group_alt,
            NUM_SMS,
            SMS_POW2,
            BIG_ROUNDS,
            ALT_ROUNDS,
            COST_BIG0,
            COST_BIGK,
            COST_ALT0,
            COST_ALTK,
            ALT_MAX_PCT,
        )
        if use_alt:
            _variable_k_static_loop(
                pid,
                G * tiles_per_group_alt,
                LHS,
                RHS,
                C,
                C1,
                C2,
                C3,
                scale,
                group_offs_ptr,
                group_lens_ptr,
                SEG1,
                SEG2,
                SEG3,
                OUT_M,
                OUT_N,
                stride_lhs_m,
                stride_rhs_m,
                stride_cg,
                stride_cm,
                stride_cn,
                tiles_m_alt,
                tiles_n_alt,
                tiles_per_group_alt,
                stride_lhs_n,
                stride_rhs_n,
                ALT_BLOCK_M,
                ALT_BLOCK_N,
                ALT_BLOCK_K,
                GROUP_SIZE_M,
                NUM_SMS,
                IS_FP8,
                CACHE_MODIFIER_A,
                CACHE_MODIFIER_B,
                ALLOW_TF32,
                BETA_IS_ONE,
                NUM_SEGS,
            )
        else:
            _variable_k_static_loop(
                pid,
                total_tiles,
                LHS,
                RHS,
                C,
                C1,
                C2,
                C3,
                scale,
                group_offs_ptr,
                group_lens_ptr,
                SEG1,
                SEG2,
                SEG3,
                OUT_M,
                OUT_N,
                stride_lhs_m,
                stride_rhs_m,
                stride_cg,
                stride_cm,
                stride_cn,
                tiles_m,
                tiles_n,
                tiles_per_group,
                stride_lhs_n,
                stride_rhs_n,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                GROUP_SIZE_M,
                NUM_SMS,
                IS_FP8,
                CACHE_MODIFIER_A,
                CACHE_MODIFIER_B,
                ALLOW_TF32,
                BETA_IS_ONE,
                NUM_SEGS,
            )
    else:
        _variable_k_static_loop(
            pid,
            total_tiles,
            LHS,
            RHS,
            C,
            C1,
            C2,
            C3,
            scale,
            group_offs_ptr,
            group_lens_ptr,
            SEG1,
            SEG2,
            SEG3,
            OUT_M,
            OUT_N,
            stride_lhs_m,
            stride_rhs_m,
            stride_cg,
            stride_cm,
            stride_cn,
            tiles_m,
            tiles_n,
            tiles_per_group,
            stride_lhs_n,
            stride_rhs_n,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            GROUP_SIZE_M,
            NUM_SMS,
            IS_FP8,
            CACHE_MODIFIER_A,
            CACHE_MODIFIER_B,
            ALLOW_TF32,
            BETA_IS_ONE,
            NUM_SEGS,
        )


# ===============================================================================
# Launcher
# ===============================================================================


@scoped_amd_knobs
def launch(lhs, rhs, group_offs, group_lens, out, accumulate, num_cu):
    """``out[g] = lhs[rows of g].T @ rhs[rows of g]``, or ``+=`` with ``accumulate``, the rows of group g being the
    ``group_lens[g]`` from ``group_offs[g]``; on at most ``num_cu`` CUs when it is not None. The caller has checked
    the operands (``entry.py``).

    The static-stride branch of main's ``grouped_gemm_variable_k_triton_kernel`` with one output segment."""
    OUT_M = lhs.shape[1]
    OUT_N = rhs.shape[1]
    G = group_lens.shape[0]

    device_num_cus = get_num_cus()
    num_sms = min(num_cu, device_num_cus) if num_cu is not None and num_cu > 0 else device_num_cus
    dummy_scale = torch.empty(1, device=lhs.device, dtype=torch.float32)

    avg_m_g = max(lhs.shape[0] // max(G, 1), 256)
    BLOCK_M, BLOCK_N, BLOCK_K, group_m, cache_a, cache_b, num_stages_val, chunk_size = _get_gg_bf16_vk_config(
        OUT_M, OUT_N, avg_m_g, lhs.dtype, rhs.dtype, G, num_sms
    )
    alt_kwargs = _get_gg_bf16_vk_alt_kwargs(
        OUT_M, OUT_N, G, num_sms, BLOCK_M, BLOCK_N, lhs.shape[0] / max(G, 1)
    )

    _grouped_variable_k_gemm_kernel[(num_sms,)](
        lhs,
        rhs,
        out,
        dummy_scale,
        dummy_scale,  # unused for BF16
        group_offs,
        group_lens,
        G,
        OUT_M,
        OUT_N,
        lhs.stride(0),
        rhs.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out,  # output segments 1..3 and their first groups: one segment
        out,
        out,
        G,
        G,
        G,
        stride_lhs_n=lhs.stride(1),
        stride_rhs_n=rhs.stride(1),
        BLOCK_SIZE_M=BLOCK_M,
        BLOCK_SIZE_N=BLOCK_N,
        BLOCK_SIZE_K=BLOCK_K,
        GROUP_SIZE_M=group_m,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CHUNK_SIZE=chunk_size,
        IS_FP8=False,
        CACHE_MODIFIER_A=cache_a,
        CACHE_MODIFIER_B=cache_b,
        BETA_IS_ONE=accumulate,
        **alt_kwargs,
        NUM_SEGS=1,
        num_warps=8,
        num_stages=num_stages_val,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
