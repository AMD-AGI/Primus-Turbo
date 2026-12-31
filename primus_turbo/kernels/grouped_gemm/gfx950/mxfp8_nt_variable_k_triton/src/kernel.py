###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The persistent variable-K MXFP8 Triton kernel and its launcher, moved unchanged from main (see ``provenance`` in
the manifest).

From ``primus_turbo/triton/grouped_gemm/grouped_gemm_fp8_kernel.py``: ``_resolve_variable_k_out``, ``VEC_SIZE``,
``_grouped_mxfp8_variable_k_gemm_kernel`` and ``grouped_gemm_mxfp8_variable_k_triton_kernel``. From
``primus_turbo/triton/grouped_gemm/grouped_gemm_helper.py``: ``NUM_XCDS`` and ``_chiplet_transform_chunked``. The
compiler knobs are the component ``triton/gemm_host``. The checks of a call are in ``entry.py``.
"""

import torch
import triton
import triton.language as tl

from primus_turbo.common.triton.gemm_host.knobs import scoped_amd_knobs

# ===============================================================================
# Hardware constants
# ===============================================================================

NUM_XCDS = 8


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


def _resolve_variable_k_out(
    out: torch.Tensor | None,
    beta: float,
    shape: tuple[int, int, int],
    device: torch.device,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Validate a variable-K wrapper's optional ``out`` buffer, or allocate one.

    ``beta=0.0`` overwrites the output and is the default; ``beta=1.0`` accumulates
    (``out += lhs^T @ rhs``) inside the GEMM epilogue and therefore needs the caller
    to supply the buffer to accumulate into. Strides are read off ``out`` at launch,
    so non-contiguous views are fine.
    """
    assert beta in (0.0, 1.0), f"Only beta=0 (overwrite) or beta=1 (accumulate) supported, got {beta}"
    if out is None:
        assert beta == 0.0, "beta=1.0 requires an explicit `out` buffer to accumulate into"
        return torch.empty(shape, device=device, dtype=out_dtype)

    assert tuple(out.shape) == shape, f"out shape {tuple(out.shape)} must equal (G, OUT_M, OUT_N) = {shape}"
    assert out.device == device, "out must be on same device as lhs"
    return out


# ###########################################################################
#
#  PART 3 — MXFP8 (MX_BLOCKWISE) Grouped GEMM
#
#  Persistent grouped MXFP8 kernels (gfx950) mirroring the blockwise kernels'
#  scheduling, but the inner K-loop uses hardware block-scaled MMA via
#  tl.dot_scaled with E8M0 (VEC_SIZE=32) scales (e4m3 / e5m2 elements). Scales
#  are stored transposed (K/32, M) / (G, K/32, N) for a coalesced per-K-iter
#  load, transposed back in-reg for tl.dot_scaled.
#
#    forward (NT):   C[g] = A[g] @ B[g]^T
#    variable-K wgrad: C[g] = LHS[g] @ RHS[g]^T, reduction over the padded M_g
#
# ###########################################################################


VEC_SIZE = 32


# ═══════════════════════════════════════════════════════════════════════════════
# Variable-K backward (wgrad): C[g] = LHS[g] @ RHS[g]^T, reduction over M_g (dim1)
#   LHS = grad_out_col (OUT_M=N, M_total) e4m3, LHS_scale (N, M_total//32) u8
#   RHS = a_col        (OUT_N=K, M_total) e4m3, RHS_scale (K, M_total//32) u8
#   C   = (G, N, K)
#   go_pad: padded per-group offsets along M (each M_g a multiple of 128 → no mask)
# ═══════════════════════════════════════════════════════════════════════════════


@triton.jit
def _grouped_mxfp8_variable_k_gemm_kernel(
    LHS,
    RHS,
    C,
    LHS_scale,
    RHS_scale,
    go_pad_ptr,
    G,
    OUT_M,
    OUT_N,
    stride_lm,
    stride_lk,
    stride_rm,
    stride_rk,
    stride_cg,
    stride_cm,
    stride_cn,
    stride_lsm,
    stride_lsk,
    stride_rsm,
    stride_rsk,
    BLOCK_SIZE_M: tl.constexpr,  # over OUT_M (N)
    BLOCK_SIZE_N: tl.constexpr,  # over OUT_N (K)
    BLOCK_SIZE_K: tl.constexpr,  # reduction over M_g
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    CACHE_MODIFIER: tl.constexpr,
    VEC: tl.constexpr,
    LHS_FMT: tl.constexpr,  # "e4m3"/"e5m2" — independent (HYBRID wgrad is
    RHS_FMT: tl.constexpr,  # e5m2 grad_out x e4m3 activation)
    BETA_IS_ONE: tl.constexpr = False,
):
    """With ``BETA_IS_ONE=True`` the kernel computes ``C = C + LHS[g] @ RHS[g]^T``,
    folding a gradient accumulation into the epilogue."""
    pid = tl.program_id(0)
    if NUM_XCDS != 1:
        pid = _chiplet_transform_chunked(pid, NUM_SMS, NUM_XCDS, CHUNK_SIZE)
    tiles_m = tl.cdiv(OUT_M, BLOCK_SIZE_M)
    tiles_n = tl.cdiv(OUT_N, BLOCK_SIZE_N)
    tiles_per_group = tiles_m * tiles_n
    total_tiles = G * tiles_per_group

    tl.assume(stride_lm > 0)
    tl.assume(stride_rm > 0)
    tl.assume(stride_cm > 0)

    for global_tile in range(pid, total_tiles, NUM_SMS):
        # ── Map to (group, local_tile) ──
        group_idx = global_tile // tiles_per_group
        local_tile = global_tile - group_idx * tiles_per_group

        # ── Swizzle local tile → (pid_m, pid_n) ──
        num_pid_in_group = GROUP_SIZE_M * tiles_n
        swizzle_group = local_tile // num_pid_in_group
        first_pid_m = swizzle_group * GROUP_SIZE_M
        group_size_m = min(tiles_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
        pid_n = (local_tile % num_pid_in_group) // group_size_m
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)

        # ── Group boundaries (M_g padded to BLOCK_SIZE_K → no K-mask) ──
        m_start = tl.load(go_pad_ptr + group_idx)  # int64
        M_g = (tl.load(go_pad_ptr + group_idx + 1) - m_start).to(tl.int32)

        rm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % OUT_M
        rn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % OUT_N
        rk = tl.arange(0, BLOCK_SIZE_K)
        rks = tl.arange(0, BLOCK_SIZE_K // VEC)
        rm = tl.max_contiguous(tl.multiple_of(rm, BLOCK_SIZE_M), BLOCK_SIZE_M)
        rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # L as (BM, BK), R directly as (BK, BN) (M contiguous) — no in-reg
        # transpose, which otherwise inflates VGPRs and forces small tiles.
        L_BASE = LHS + rm[:, None] * stride_lm + (m_start + rk[None, :]) * stride_lk
        R_BASE = RHS + (m_start + rk[:, None]) * stride_rk + rn[None, :] * stride_rm
        sk0 = (m_start // VEC).to(tl.int32)
        # scales transposed (M/VEC, OUT): coalesced load along OUT dim, trans in-reg
        LS_BASE = LHS_scale + (sk0 + rks[:, None]) * stride_lsk + rm[None, :] * stride_lsm
        RS_BASE = RHS_scale + (sk0 + rks[:, None]) * stride_rsk + rn[None, :] * stride_rsm

        acc_dtype = tl.float32
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
        loop_k = M_g // BLOCK_SIZE_K  # padded → no mask
        for _ in range(loop_k):
            l = tl.load(tl.multiple_of(L_BASE, (1, 16)), cache_modifier=CACHE_MODIFIER)  # (BM, BK)
            r = tl.load(tl.multiple_of(R_BASE, (16, 1)), cache_modifier=CACHE_MODIFIER)  # (BK, BN)
            ls = tl.trans(tl.load(LS_BASE))  # (BK//VEC, BM) -> (BM, BK//VEC)
            rs = tl.trans(tl.load(RS_BASE))
            acc = tl.dot_scaled(l, ls, LHS_FMT, r, rs, RHS_FMT, acc)
            L_BASE += BLOCK_SIZE_K * stride_lk
            R_BASE += BLOCK_SIZE_K * stride_rk
            LS_BASE += (BLOCK_SIZE_K // VEC) * stride_lsk
            RS_BASE += (BLOCK_SIZE_K // VEC) * stride_rsk

        rm_s = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        rn_s = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        cmask = (rm_s[:, None] < OUT_M) & (rn_s[None, :] < OUT_N)
        C_ = C + group_idx.to(tl.int64) * stride_cg + rm_s[:, None] * stride_cm + rn_s[None, :] * stride_cn
        if BETA_IS_ONE:
            acc += tl.load(C_, mask=cmask, other=0.0).to(acc_dtype)
        c = acc.to(C.type.element_ty)
        tl.store(C_, c, cmask)


@scoped_amd_knobs
def grouped_gemm_mxfp8_variable_k_triton_kernel(
    lhs,
    lhs_scale,
    rhs,
    rhs_scale,
    go_pad,
    OUT_M,
    OUT_N,
    G,
    out_dtype=torch.bfloat16,
    num_cu=None,
    beta: float = 0.0,
    out=None,
):
    """C[g] (OUT_M,OUT_N) = beta * C[g] + lhs[:,g] @ rhs[:,g]^T.

    lhs (OUT_M,M_total), rhs (OUT_N,M_total). ``out`` / ``beta`` behave as in
    ``grouped_gemm_fp8_tensorwise_variable_k_triton_kernel``.
    """
    c = _resolve_variable_k_out(out, beta, (G, OUT_M, OUT_N), lhs.device, out_dtype)
    ls = lhs_scale.view(torch.uint8)
    rs = rhs_scale.view(torch.uint8)
    # Per-operand format (independent) — HYBRID wgrad pairs e5m2 grad_out with
    # e4m3 activation.
    lhs_fmt = "e5m2" if lhs.dtype == torch.float8_e5m2 else "e4m3"
    rhs_fmt = "e5m2" if rhs.dtype == torch.float8_e5m2 else "e4m3"
    cu = num_cu if num_cu is not None else torch.cuda.get_device_properties(lhs.device).multi_processor_count
    # Asymmetric 256x128 tile: with the R operand loaded directly as (BK,BN)
    # (no in-reg transpose) the VGPR budget fits 256x128, matching the
    # tensorwise variable_k throughput (~3.7x over the old 128x128 + r.T).
    BM, BN, BK = 256, 128, 128
    tiles_m = (OUT_M + BM - 1) // BM
    tiles_n = (OUT_N + BN - 1) // BN
    GM = 8 if min(tiles_m, tiles_n) < 16 else 4
    total_tiles = G * tiles_m * tiles_n
    num_sms = min(total_tiles, cu)
    chunk = 64 if num_sms >= NUM_XCDS * 64 else 32
    _grouped_mxfp8_variable_k_gemm_kernel[(num_sms,)](
        lhs,
        rhs,
        c,
        ls,
        rs,
        go_pad,
        G,
        OUT_M,
        OUT_N,
        lhs.stride(0),
        lhs.stride(1),
        rhs.stride(0),
        rhs.stride(1),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        ls.stride(0),  # stride_lsm (OUT_M);  ls is (OUT_M, M/VEC)
        ls.stride(1),  # stride_lsk (M/VEC, contiguous)
        rs.stride(0),  # stride_rsm (OUT_N);  rs is (OUT_N, M/VEC)
        rs.stride(1),  # stride_rsk (M/VEC, contiguous)
        BLOCK_SIZE_M=BM,
        BLOCK_SIZE_N=BN,
        BLOCK_SIZE_K=BK,
        GROUP_SIZE_M=GM,
        NUM_SMS=num_sms,
        NUM_XCDS=NUM_XCDS,
        CHUNK_SIZE=chunk,
        CACHE_MODIFIER=".ca",
        VEC=VEC_SIZE,
        LHS_FMT=lhs_fmt,
        RHS_FMT=rhs_fmt,
        BETA_IS_ONE=(beta == 1.0),
        num_warps=8,
        num_stages=3,
        waves_per_eu=2,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return c
