###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Grouped GEMM Triton persistent kernels (CPU-sync-free) -- BF16/FP16.

Static-stride and work-stealing variants share per-tile helpers and live
in the same module.

Contains:
  - _process_grouped_gemm_tile             -- per-tile compute body (forward)
  - _grouped_bf16_persistent_gemm_kernel   -- BF16/FP16 forward, static stride
  - _grouped_bf16_persistent_gemm_kernel_ws -- BF16/FP16 forward, work stealing
  - _process_variable_k_tile               -- per-tile compute body (variable-K)
  - _grouped_variable_k_gemm_kernel        -- variable-K backward, static stride
  - _grouped_variable_k_gemm_kernel_ws     -- variable-K backward, work stealing

Public API:
  - grouped_gemm_triton_kernel            -- BF16/FP16 forward (work_steal kwarg)
  - grouped_gemm_variable_k_triton_kernel -- variable-K backward (work_steal kwarg)

The tile <-> group mapping, XCD swizzle, forward tile config and the output
padding-tail pass are shared with the other grouped-GEMM kernels and live in
grouped_gemm_helper.py.

FP8 kernels (tensorwise + blockwise) are in grouped_gemm_fp8_kernel.py.

Environment variable: PRIMUS_TURBO_GROUPED_GEMM_BACKEND=TRITON activates these kernels.
"""

from __future__ import annotations

import functools
from typing import Sequence

import torch
import triton
import triton.language as tl

from primus_turbo.pytorch.core.utils import get_num_cus, is_gfx950
from primus_turbo.triton.grouped_gemm.grouped_gemm_helper import (
    NUM_XCDS,
    _chiplet_transform_chunked,
    _count_group_tiles,
    _gemm_tile_dot,
    _get_gg_bf16_fwd_config,
    _locate_group,
    _swizzle_tile,
)
from primus_turbo.triton.utils.origami import origama_select_params
from primus_turbo.triton.utils.triton_knobs_helper import scoped_amd_knobs

# ===============================================================================
# Hardware constants (lazy init)
# ===============================================================================

# Padding for the work-stealing per-XCD atomic counter slots: 64 * 4B = 256 B
# = one MI355X L2 line per slot, so the eight XCDs do not false-share a cache
# line. Used by the WS variants of the persistent kernels below.
COUNTER_STRIDE = 64

# ----------------------------------------------------------------------------
# Per-device cached counter buffer for the work-stealing kernels.
#
# Layout: [xcd0_slot, ..., xcd7_slot, global_slot], each slot
# COUNTER_STRIDE int32 elements wide. The kernel zeros the buffer before each
# launch on the active stream.
#
# Caveat: a singleton per device is not stream-safe. Concurrent WS launches
# on different streams of the same device would race on the same slots. Safe
# under the typical single-stream autograd graph; multi-stream callers should
# pass an explicit ``ws_counter`` to the kernel entry points.
# ----------------------------------------------------------------------------
_triton_ws_counters: dict[torch.device, torch.Tensor] = {}


def _get_triton_ws_counter(device: torch.device) -> torch.Tensor:
    """Return the per-device WS counter buffer, allocating on first use."""
    buf = _triton_ws_counters.get(device)
    if buf is None:
        buf = torch.zeros(
            (NUM_XCDS + 1) * COUNTER_STRIDE,
            dtype=torch.int32,
            device=device,
        )
        _triton_ws_counters[device] = buf
    return buf


# ===============================================================================
# Cached config selection (avoids per-call origami / LDS overhead)
# ===============================================================================


@functools.lru_cache(maxsize=256)
def _get_gg_bf16_vk_config(OUT_M, OUT_N, avg_k, dtype_lhs, dtype_rhs, G, num_sms):
    """Cached kernel config for BF16 grouped GEMM variable-K backward."""
    if is_gfx950():
        BLOCK_M, BLOCK_N = 256, 256
        BLOCK_K, num_stages_val = 32, 3
        group_m = 4
        cache_a, cache_b = ".ca", ".ca"
        chunk_size = 32

        origami_params = origama_select_params(
            OUT_M,
            OUT_N,
            avg_k,
            dtype_lhs,
            dtype_lhs,
            dtype_rhs,
            trans_a=True,
            trans_b=False,
        )
        if origami_params is not None:
            om, on, ok, ogm, oc_a, oc_b = origami_params
            if min(om, on) >= 128 and ok == BLOCK_K:
                BLOCK_M, BLOCK_N, group_m = om, on, ogm
                cache_a, cache_b = oc_a, oc_b
    else:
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
    if is_gfx950() or (BLOCK_M, BLOCK_N) != (256, 256) or OUT_N % 128 != 0:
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
# Grouped GEMM -- Persistent Kernel (CPU-sync-free)
#
# Computes: out[offs[g]:offs[g+1], :] = A[offs[g]:offs[g+1], :] @ B_view[g]
#   for g = 0, 1, ..., G-1
#
# Design:
#   Single persistent kernel processes ALL groups x ALL tiles.
#   Each CU computes total_tiles and group mapping on-the-fly via O(G)
#   linear scan of group_offs (G is small, <=256, data cached in L2).
#   Zero CPU synchronization -- group_offs read entirely on GPU.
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


# -----------------------------------------------------------------------------
# Per-tile compute body -- lifted into a @triton.jit helper so both the static
# and work-stealing persistent loops can call it.
# -----------------------------------------------------------------------------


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


# -----------------------------------------------------------------------------
# Work-stealing persistent kernel.
#
# Replaces the static stride (block_id += grid_size) with an atomicAdd-based
# tile claim. Phase 1: each XCD has a dedicated counter and CTAs on that XCD
# race to claim up to ``local_per_xcd`` tiles in the contiguous slice
# ``[xcd_id * local_per_xcd, (xcd_id + 1) * local_per_xcd)`` -- preserves L2
# locality (consecutive tiles share B[g] data). Phase 2: tiles past the
# per-XCD budget are claimed from a single global counter by whichever CU
# finishes phase 1 first -- cross-XCD work stealing.
#
# Special cases of ``local_per_xcd``:
#   = ceil(total_tiles / NUM_XCDS) -> per-XCD only (phase 2 empty)
#   = 0                            -> global only (phase 1 empty)
#   = anything in between          -> hierarchical
#
# Counter buffer layout (caller-allocated int32, length
# ``(NUM_XCDS + 1) * COUNTER_STRIDE``):
#   tile_counter_ptr   = base
#   tile_counter_ptr + xcd_id * COUNTER_STRIDE -> per-XCD slots
#   global_counter_ptr = tile_counter_ptr + NUM_XCDS * COUNTER_STRIDE
# The host wrapper zeros it on the active stream before each launch.
# -----------------------------------------------------------------------------


# ``local_per_xcd`` is 1 when there are few tiles, and Triton makes an integer argument equal to 1 a constant,
# which has no ``.to``.
@triton.jit(do_not_specialize=["local_per_xcd"])
def _grouped_bf16_persistent_gemm_kernel_ws(
    A,
    B,
    C,
    group_offs_ptr,
    tile_counter_ptr,
    global_counter_ptr,
    G,
    N,
    K,
    stride_am,
    stride_bg,
    stride_bn,
    stride_cm,
    stride_cn,
    local_per_xcd,
    B1,
    B2,
    B3,
    SEG1,
    SEG2,
    SEG3,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    EVEN_K: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    COUNTER_STRIDE: tl.constexpr,
    ALLOW_TF32: tl.constexpr = torch.backends.cuda.matmul.allow_tf32,
    NUM_SEGS: tl.constexpr = 1,
):
    """Persistent grouped GEMM with per-XCD + global-fallback work stealing."""
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    total_tiles = _count_group_tiles(group_offs_ptr, G, num_pid_n, BLOCK_SIZE_M)

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # AMD pid -> XCD mapping is round-robin. When the persistent grid is
    # capped to fewer CUs than there are XCDs (NUM_SMS < NUM_XCDS), only
    # XCD ids [0, NUM_SMS) ever issue phase-1 claims, so both the per-XCD
    # slot count AND the phase-1 ID span must use min(NUM_SMS, NUM_XCDS).
    # Otherwise phase 2 starts past where phase 1 actually ended and the
    # tiles in the gap are silently dropped. The public ``grouped_gemm``
    # API rejects num_cu != None + schedule="work_steal" so callers should
    # never hit this branch from the high-level op, but the kernel-level
    # entry point exposes num_cu directly -- belt-and-braces.
    ACTIVE_XCDS: tl.constexpr = min(NUM_SMS, NUM_XCDS)
    xcd_id = pid % ACTIVE_XCDS
    local_counter = tile_counter_ptr + xcd_id * COUNTER_STRIDE
    per_xcd = local_per_xcd.to(tl.int32)
    phase1_total = (per_xcd * ACTIVE_XCDS).to(tl.int32)

    # Single unified loop with one call site for the per-tile body.
    # (Inlining the per-tile body twice -- once per phase -- produced phase-2
    # NaN on the Triton-AMD backend even with no register spilling reported.
    # Folding both phases into one while loop sidesteps the issue.)
    in_phase2 = False
    done = False
    while not done:
        if in_phase2:
            g_idx = tl.atomic_add(global_counter_ptr, 1, sem="relaxed", scope="gpu")
            tile_id = phase1_total + g_idx
        else:
            local_idx = tl.atomic_add(local_counter, 1, sem="relaxed", scope="gpu")
            if local_idx >= per_xcd:
                in_phase2 = True
                g_idx = tl.atomic_add(global_counter_ptr, 1, sem="relaxed", scope="gpu")
                tile_id = phase1_total + g_idx
            else:
                tile_id = xcd_id * per_xcd + local_idx

        if tile_id >= total_tiles:
            done = True
        else:
            _process_grouped_gemm_tile(
                tile_id,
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


# A grouped GEMM's weights (or variable-K outputs) may come in up to this many segments: each segment is a
# [G_s, ...] tensor holding groups [sum(G_0..G_{s-1}), sum(G_0..G_s)), e.g. an MoE layer's own experts and
# its replica slots. The kernels take every segment's pointer as an argument: no device-side pointer table,
# and no offsets between segments either, which would break the AMD backend's assumption that a buffer access
# stays within 2 GB of its argument pointer.
MAX_SEGMENTS = 4


def _segments(x, what: str):
    """``(segments, first group of each segment, total groups, group stride)`` of a tensor or a sequence of
    up to ``MAX_SEGMENTS`` 3D tensors that agree in every dim but the first, in dtype, device and strides."""
    segs = [x] if isinstance(x, torch.Tensor) else list(x)
    assert 1 <= len(segs) <= MAX_SEGMENTS, f"{what}: 1 to {MAX_SEGMENTS} segments, got {len(segs)}"
    first = segs[0]
    starts, total = [], 0
    for s in segs:
        assert s.ndim == 3, f"{what}: segments must be 3D, got {tuple(s.shape)}"
        assert s.shape[1:] == first.shape[1:], (
            f"{what}: segment shapes {tuple(s.shape)} / {tuple(first.shape)}"
        )
        assert s.dtype == first.dtype and s.device == first.device, (
            f"{what}: segments differ in dtype or device"
        )
        assert s.stride(1) == first.stride(1) and s.stride(2) == first.stride(2), (
            f"{what}: segment strides differ"
        )
        starts.append(total)
        total += s.shape[0]
    # a one-group segment's stride(0) is never used
    group_strides = {s.stride(0) for s in segs if s.shape[0] > 1}
    assert len(group_strides) <= 1, f"{what}: segments have different group strides {sorted(group_strides)}"
    stride_g = group_strides.pop() if group_strides else first.stride(0)
    return segs, starts, total, stride_g


def _segment_args(segs, starts, total):
    """Kernel arguments ``(seg1..3 pointers, SEG1..3, NUM_SEGS)``; unused slots repeat segment 0 / ``total``."""
    ptrs = [segs[i] if i < len(segs) else segs[0] for i in range(1, MAX_SEGMENTS)]
    firsts = [starts[i] if i < len(segs) else total for i in range(1, MAX_SEGMENTS)]
    return ptrs, firsts, len(segs)


@scoped_amd_knobs
def grouped_gemm_triton_kernel(
    a: torch.Tensor,
    b: torch.Tensor | Sequence[torch.Tensor],
    group_offs: torch.Tensor,
    trans_b: bool = False,
    *,
    num_cu: int | None = None,
    work_steal: bool = False,
    ws_mode: str = "auto",
    ws_counter: torch.Tensor | None = None,
) -> torch.Tensor:
    """Persistent grouped GEMM (CPU-sync-free) using Triton.

    Computes: out[offs[g]:offs[g+1], :] = a[offs[g]:offs[g+1], :] @ B_view[g]
    for g = 0, ..., G-1, where B_view[g] is b[g] or b[g]^T depending on trans_b.

    Single kernel launch, zero CPU synchronization.

    Args:
        a: [M_total, K] BF16/FP16 input (trans_a=False always).
        b: [G, K, N] or [G, N, K] (if trans_b) BF16/FP16 weights, or up to ``MAX_SEGMENTS`` such tensors
            ([G_s, ...] each, sum(G_s) == G) whose groups follow one another; see ``_segments``.
        group_offs: [G+1] int64 prefix sum of group lengths.
        trans_b: If True, b[g] is [N, K] (transposed).
        num_cu: Cap the persistent-grid size at this many CUs (clamped to the
            device's CU count). ``None`` uses every CU on the device.
        work_steal: When True, dispatch to the WS variant of the persistent
            kernel -- CTAs claim tiles via ``tl.atomic_add`` so fast CUs absorb
            work that slow CUs would have done (straggler tolerance under
            collective overlap). Default False (static stride).
        ws_mode: WS scheduling policy when ``work_steal=True`` -- one of
            ``"auto"`` (default, kernel-aware heuristic), ``"per-xcd"``,
            ``"global"``, ``"hierarchical"``. Ignored when ``work_steal=False``.
        ws_counter: Optional int32 buffer of length
            ``(NUM_XCDS + 1) * COUNTER_STRIDE``. When None and ``work_steal``
            is True, a per-device singleton buffer is used (see the wrapper
            in ``grouped_gemm_impl.py``). The singleton is **not stream-safe**:
            concurrent WS launches on different streams of the same device
            would race on the same counter slots. Safe under the typical
            single-stream autograd graph; for multi-stream concurrent use,
            pass an explicit per-stream ``ws_counter``.

    Returns:
        [M_total, N] BF16/FP16 output.
    """
    assert a.ndim == 2, f"a must be 2D, got {a.shape}"
    segs, seg_starts, G, stride_bg = _segments(b, "b")
    seg_ptrs, seg_firsts, num_segs = _segment_args(segs, seg_starts, G)
    b = segs[0]
    assert a.dtype in (torch.bfloat16, torch.float16), f"Unsupported dtype: {a.dtype}"
    assert b.dtype in (torch.bfloat16, torch.float16), f"Unsupported dtype: {b.dtype}"
    if num_segs > 1:
        assert group_offs.shape[0] == G + 1, f"group_offs has {group_offs.shape[0]} entries for {G} groups"

    M_total, K_a = a.shape

    if trans_b:
        N, K_b = b.shape[1], b.shape[2]
        stride_bk = b.stride(2)  # K is the fast dimension (=1 for contiguous)
        stride_bn = b.stride(1)  # N-stride
    else:
        K_b, N = b.shape[1], b.shape[2]
        stride_bk = b.stride(1)  # K-stride
        stride_bn = b.stride(2)  # N is the fast dimension (=1 for contiguous)

    assert K_a == K_b, f"K mismatch: a has K={K_a}, b has K={K_b}"
    K = K_a

    stride_ak = a.stride(1)  # =1 for contiguous a

    # Output
    out = torch.empty((M_total, N), device=a.device, dtype=a.dtype)

    # Kernel config (cached -- origami + LDS check run only on first call per shape)
    device_num_cus = get_num_cus()
    num_sms = min(num_cu, device_num_cus) if num_cu is not None and num_cu > 0 else device_num_cus
    avg_m = max(M_total // max(G, 1), 256)
    BLOCK_M, BLOCK_N, BLOCK_K, group_m, cache_a, cache_b, num_stages_val, chunk_size = (
        _get_gg_bf16_fwd_config(avg_m, N, K, a.dtype, b.dtype, trans_b, G, num_sms)
    )
    even_k = K % BLOCK_K == 0

    if work_steal:
        # Resolve ws_mode -> numeric local_per_xcd via the sync-free metadata
        # heuristic (uses a.size(0) and group_offs shape -- no tensor reads).
        from primus_turbo.triton.grouped_gemm.ws_triton_heuristic import (
            approximate_triton_total_tiles,
            resolve_triton_ws_local_per_xcd,
        )

        if ws_counter is None:
            # Default: per-device singleton (not stream-safe; see module docstring).
            ws_counter = _get_triton_ws_counter(a.device)
        expected = (NUM_XCDS + 1) * COUNTER_STRIDE
        if ws_counter.numel() < expected or ws_counter.dtype != torch.int32 or not ws_counter.is_cuda:
            raise ValueError(
                f"work_steal=True requires an int32 ws_counter on CUDA with at least "
                f"{expected} elements; got numel={ws_counter.numel()}, "
                f"dtype={ws_counter.dtype}, device={ws_counter.device}"
            )
        ws_counter.zero_()
        total_tiles = approximate_triton_total_tiles(
            a.shape[0],
            group_offs.shape[0] - 1,
            N,
            block_m=BLOCK_M,
            block_n=BLOCK_N,
        )
        local_per_xcd = resolve_triton_ws_local_per_xcd(
            ws_mode,
            total_tiles,
            num_sms,
            num_xcds=NUM_XCDS,
        )
        _grouped_bf16_persistent_gemm_kernel_ws[(num_sms,)](
            a,
            b,
            out,
            group_offs,
            ws_counter,
            ws_counter[NUM_XCDS * COUNTER_STRIDE :],
            G,
            N,
            K,
            a.stride(0),
            stride_bg,
            stride_bn,
            out.stride(0),
            out.stride(1),
            local_per_xcd,
            *seg_ptrs,
            *seg_firsts,
            stride_ak=stride_ak,
            stride_bk=stride_bk,
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=BLOCK_K,
            GROUP_SIZE_M=group_m,
            NUM_SMS=num_sms,
            NUM_XCDS=NUM_XCDS,
            EVEN_K=even_k,
            CACHE_MODIFIER_A=cache_a,
            CACHE_MODIFIER_B=cache_b,
            COUNTER_STRIDE=COUNTER_STRIDE,
            NUM_SEGS=num_segs,
            num_warps=8,
            num_stages=num_stages_val,
            waves_per_eu=0,
            matrix_instr_nonkdim=16,
            kpack=1,
        )
        return out

    _grouped_bf16_persistent_gemm_kernel[(num_sms,)](
        a,
        b,
        out,
        group_offs,
        G,
        N,
        K,
        a.stride(0),
        stride_bg,
        stride_bn,
        out.stride(0),
        out.stride(1),
        *seg_ptrs,
        *seg_firsts,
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
        NUM_SEGS=num_segs,
        num_warps=8,
        num_stages=num_stages_val,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return out


# ===============================================================================
# Grouped Variable-K GEMM -- Persistent Kernel (backward pass, CPU-sync-free)
#
# Computes: C[g] = LHS[offs[g]:offs[g+1]]^T @ RHS[offs[g]:offs[g+1]] [* scale]
#   for g = 0, 1, ..., G-1
#
# Used in backward pass where both LHS and RHS are 2D tensors sliced by groups.
# Output is 3D: [G, OUT_M, OUT_N].
# All groups share the same output dimensions; only the inner product dim (M_g)
# varies per group, making group->tile mapping a simple div/mod.
# ===============================================================================


# -----------------------------------------------------------------------------
# Per-tile compute body for the variable-K kernel -- shared between the static
# and work-stealing persistent loops.
# -----------------------------------------------------------------------------


@triton.jit
def _process_variable_k_tile(
    global_tile,
    LHS,
    RHS,
    C,
    C_FIRST_GROUP,  # group stored at C[0]: group g goes to C[g - C_FIRST_GROUP]
    scale,  # per-CTA constant; ignored when IS_FP8=False
    group_offs_ptr,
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
    M_g = (tl.load(group_offs_ptr + group_idx + 1) - m_start).to(tl.int32)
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
        lo = tl.load(group_offs_ptr + g, mask=valid, other=0)
        hi = tl.load(group_offs_ptr + g + 1, mask=valid, other=0)
        busy += tl.where(valid, COST0 + (hi - lo) * COSTK, 0)
    return tl.max(busy, axis=0)


@triton.jit
def _vk_use_alt(
    group_offs_ptr,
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
    ``group_offs_ptr``, picks the one whose static schedule finishes first (``_vk_makespan``) before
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


# -----------------------------------------------------------------------------
# Work-stealing variant of the variable-K kernel. Same per-XCD + global
# fallback scheme as the forward WS kernel above.
# -----------------------------------------------------------------------------


# ``local_per_xcd`` is 1 when there are few tiles, and Triton makes an integer argument equal to 1 a constant,
# which has no ``.to``.
@triton.jit(do_not_specialize=["local_per_xcd"])
def _grouped_variable_k_gemm_kernel_ws(
    LHS,
    RHS,
    C,
    LHS_scale_ptr,
    RHS_scale_ptr,  # only used if IS_FP8
    group_offs_ptr,
    tile_counter_ptr,
    global_counter_ptr,
    G,
    OUT_M,
    OUT_N,
    stride_lhs_m,
    stride_rhs_m,
    stride_cg,
    stride_cm,
    stride_cn,
    local_per_xcd,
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
    IS_FP8: tl.constexpr,
    CACHE_MODIFIER_A: tl.constexpr,
    CACHE_MODIFIER_B: tl.constexpr,
    COUNTER_STRIDE: tl.constexpr,
    ALLOW_TF32: tl.constexpr = torch.backends.cuda.matmul.allow_tf32,
    BETA_IS_ONE: tl.constexpr = False,
    NUM_SEGS: tl.constexpr = 1,
):
    """Variable-K persistent GEMM with per-XCD + global-fallback work stealing.

    ``BETA_IS_ONE`` behaves as in :func:`_grouped_variable_k_gemm_kernel`.
    """
    pid = tl.program_id(0)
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

    # See the forward WS kernel for the ACTIVE_XCDS rationale: when
    # NUM_SMS < NUM_XCDS, both the per-XCD slot count and the phase-1 ID
    # span must be capped at the active XCD count, or phase 2 skips past
    # the gap and silently drops tiles.
    ACTIVE_XCDS: tl.constexpr = min(NUM_SMS, NUM_XCDS)
    xcd_id = pid % ACTIVE_XCDS
    local_counter = tile_counter_ptr + xcd_id * COUNTER_STRIDE
    per_xcd = local_per_xcd.to(tl.int32)
    phase1_total = (per_xcd * ACTIVE_XCDS).to(tl.int32)

    in_phase2 = False
    done = False
    while not done:
        if in_phase2:
            g_idx = tl.atomic_add(global_counter_ptr, 1, sem="relaxed", scope="gpu")
            tile_id = phase1_total + g_idx
        else:
            local_idx = tl.atomic_add(local_counter, 1, sem="relaxed", scope="gpu")
            if local_idx >= per_xcd:
                in_phase2 = True
                g_idx = tl.atomic_add(global_counter_ptr, 1, sem="relaxed", scope="gpu")
                tile_id = phase1_total + g_idx
            else:
                tile_id = xcd_id * per_xcd + local_idx

        if tile_id >= total_tiles:
            done = True
        else:
            _process_variable_k_tile_segments(
                tile_id,
                LHS,
                RHS,
                C,
                C1,
                C2,
                C3,
                scale,
                group_offs_ptr,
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


# -- Public API -- Variable-K BF16 grouped GEMM (backward) --


@scoped_amd_knobs
def grouped_gemm_variable_k_triton_kernel(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    group_offs: torch.Tensor,
    *,
    num_cu: int | None = None,
    work_steal: bool = False,
    ws_mode: str = "auto",
    ws_counter: torch.Tensor | None = None,
    beta: float = 0.0,
    out: torch.Tensor | Sequence[torch.Tensor] | None = None,
) -> torch.Tensor | list[torch.Tensor]:
    """Variable-K grouped BF16/FP16 GEMM (backward) using Triton.

    Computes C[g] = beta * C[g] + lhs[offs[g]:offs[g+1]]^T @ rhs[offs[g]:offs[g+1]]
    Output: [G, OUT_M, OUT_N].

    Args:
        lhs: [M_total, OUT_M] BF16/FP16 (after trans_c swap, this is grad_out).
        rhs: [M_total, OUT_N] BF16/FP16 (after trans_c swap, this is a).
        group_offs: [G+1] int64 prefix sum.
        num_cu: Cap the persistent-grid size at this many CUs (clamped to the
            device's CU count). ``None`` uses every CU on the device.
        work_steal: When True, dispatch to the WS variant. See
            ``grouped_gemm_triton_kernel`` for the API contract.
        ws_mode: ``"auto"`` / ``"per-xcd"`` / ``"global"`` / ``"hierarchical"``.
        ws_counter: Optional int32 buffer (per-device singleton managed by
            the higher-level wrapper when None). See
            ``grouped_gemm_triton_kernel`` for the single-stream caveat.
        beta: Either ``0.0`` (overwrite, the default) or ``1.0`` (accumulate:
            ``out += lhs^T @ rhs``); no other value is supported. ``beta=1.0``
            requires ``out`` and folds the accumulation into the GEMM epilogue,
            removing the separate elementwise add the caller would otherwise run
            over the whole output. Groups without rows are left as they are: their
            output is neither read nor written.
        out: Optional pre-allocated output buffer of shape ``(G, OUT_M, OUT_N)``.
            When given, the kernel writes (or accumulates, see ``beta``) into it
            instead of allocating, and its dtype decides the output dtype. Strides
            are read off the tensor, so non-contiguous views are fine. May also be
            up to ``MAX_SEGMENTS`` ``(G_s, OUT_M, OUT_N)`` tensors with sum(G_s) == G
            (see ``_segments``), e.g. one gradient buffer per weight segment.

    Returns:
        [G, OUT_M, OUT_N] output (``out`` itself when it was given).
    """
    assert lhs.ndim == 2 and rhs.ndim == 2
    assert lhs.shape[0] == rhs.shape[0]
    OUT_M = lhs.shape[1]
    OUT_N = rhs.shape[1]
    G = group_offs.shape[0] - 1

    assert beta in (0.0, 1.0), f"Only beta=0 (overwrite) or beta=1 (accumulate) supported, got {beta}"
    if out is None:
        assert beta == 0.0, "beta=1.0 requires an explicit `out` buffer to accumulate into"
        out = torch.empty((G, OUT_M, OUT_N), device=lhs.device, dtype=lhs.dtype)
    segs, seg_starts, G_out, stride_cg = _segments(out, "out")
    seg_ptrs, seg_firsts, num_segs = _segment_args(segs, seg_starts, G_out)
    c = segs[0]
    expected_shape = (G, OUT_M, OUT_N)
    assert (G_out, *c.shape[1:]) == expected_shape, (
        f"out shape {(G_out, *c.shape[1:])} must equal (G, OUT_M, OUT_N) = {expected_shape}"
    )
    assert c.device == lhs.device, "out must be on same device as lhs"

    device_num_cus = get_num_cus()
    num_sms = min(num_cu, device_num_cus) if num_cu is not None and num_cu > 0 else device_num_cus
    dummy_scale = torch.empty(1, device=lhs.device, dtype=torch.float32)

    avg_m_g = max(lhs.shape[0] // max(G, 1), 256)
    BLOCK_M, BLOCK_N, BLOCK_K, group_m, cache_a, cache_b, num_stages_val, chunk_size = _get_gg_bf16_vk_config(
        OUT_M, OUT_N, avg_m_g, lhs.dtype, rhs.dtype, G, num_sms
    )

    if work_steal:
        from primus_turbo.triton.grouped_gemm.ws_triton_heuristic import (
            compute_triton_variable_k_total_tiles,
            resolve_triton_ws_local_per_xcd,
        )

        if ws_counter is None:
            ws_counter = _get_triton_ws_counter(lhs.device)
        expected = (NUM_XCDS + 1) * COUNTER_STRIDE
        if ws_counter.numel() < expected or ws_counter.dtype != torch.int32 or not ws_counter.is_cuda:
            raise ValueError(
                f"work_steal=True requires an int32 ws_counter on CUDA with at least "
                f"{expected} elements; got numel={ws_counter.numel()}, "
                f"dtype={ws_counter.dtype}, device={ws_counter.device}"
            )
        ws_counter.zero_()
        # Variable-K total_tiles is exact from integer shapes -- no sync.
        total_tiles = compute_triton_variable_k_total_tiles(
            G,
            OUT_M,
            OUT_N,
            block_m=BLOCK_M,
            block_n=BLOCK_N,
        )
        local_per_xcd = resolve_triton_ws_local_per_xcd(
            ws_mode,
            total_tiles,
            num_sms,
            num_xcds=NUM_XCDS,
            kernel_kind="variable_k",
        )
        _grouped_variable_k_gemm_kernel_ws[(num_sms,)](
            lhs,
            rhs,
            c,
            dummy_scale,
            dummy_scale,
            group_offs,
            ws_counter,
            ws_counter[NUM_XCDS * COUNTER_STRIDE :],
            G,
            OUT_M,
            OUT_N,
            lhs.stride(0),
            rhs.stride(0),
            stride_cg,
            c.stride(1),
            c.stride(2),
            local_per_xcd,
            *seg_ptrs,
            *seg_firsts,
            stride_lhs_n=lhs.stride(1),
            stride_rhs_n=rhs.stride(1),
            BLOCK_SIZE_M=BLOCK_M,
            BLOCK_SIZE_N=BLOCK_N,
            BLOCK_SIZE_K=BLOCK_K,
            GROUP_SIZE_M=group_m,
            NUM_SMS=num_sms,
            NUM_XCDS=NUM_XCDS,
            IS_FP8=False,
            CACHE_MODIFIER_A=cache_a,
            CACHE_MODIFIER_B=cache_b,
            COUNTER_STRIDE=COUNTER_STRIDE,
            BETA_IS_ONE=(beta == 1.0),
            NUM_SEGS=num_segs,
            num_warps=8,
            num_stages=num_stages_val,
            waves_per_eu=0,
            matrix_instr_nonkdim=16,
            kpack=1,
        )
        return out

    alt_kwargs = _get_gg_bf16_vk_alt_kwargs(
        OUT_M, OUT_N, G, num_sms, BLOCK_M, BLOCK_N, lhs.shape[0] / max(G, 1)
    )

    _grouped_variable_k_gemm_kernel[(num_sms,)](
        lhs,
        rhs,
        c,
        dummy_scale,
        dummy_scale,  # unused for BF16
        group_offs,
        G,
        OUT_M,
        OUT_N,
        lhs.stride(0),
        rhs.stride(0),
        stride_cg,
        c.stride(1),
        c.stride(2),
        *seg_ptrs,
        *seg_firsts,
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
        BETA_IS_ONE=(beta == 1.0),
        **alt_kwargs,
        NUM_SEGS=num_segs,
        num_warps=8,
        num_stages=num_stages_val,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return out
