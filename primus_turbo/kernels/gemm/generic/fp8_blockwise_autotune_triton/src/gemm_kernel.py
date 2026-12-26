###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton FP8 GEMM with one scale per block of 128, NT / NN / TN, tuned per shape, for gfx942, gfx950 and gfx1250.

Migrated from ``primus_turbo/triton/gemm/gemm_fp8_kernel.py`` (see ``provenance`` in the manifest); the compiler
knob helper it uses is in the component triton/gemm_host. The device
kernel has one change: edge tiles (M or N not whole tiles) claim no contiguity they do not have. ``triton.autotune`` compiles and times its search space at the first call of a
shape (M, N, K), so that call takes minutes.
"""

from __future__ import annotations

import functools
import itertools

import torch
import triton
import triton.language as tl

from primus_turbo.common.triton.gemm_host.knobs import scoped_amd_triton_knobs

# The architectures whose search space was widened where it was tuned: BLOCK_N 64 beside 128, and num_stages 3 where
# the layout allows it. The others search the space tuned on gfx942.
WIDE = frozenset({"gfx950"})


@functools.lru_cache(maxsize=None)
def arch(device: int) -> str:
    """The gfx ID of a GPU, without its target features."""
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]


# ═══════════════════════════════════════════════════════════════════════════════
# Blockwise autotune configs
# Fixed: BLOCK_K=128, wpe=2, mfma=16
# Variable: BLOCK_M, BLOCK_N (wide only), kpack, GROUP_M, CHUNK, num_stages
#
# ``allow_num_stages_3`` is a per-autotune-wrapper switch. The TN/wgrad
# specialisation of the unified kernel uses dual strided-K loads
# (A_K_CONTIGUOUS=False, B_K_CONTIGUOUS=False); on triton 3.7.0 the AMD
# backend hits ``llvm/ADT/Sequence.h:275: Assertion `Begin <= End`'' (SIGABRT,
# uncatchable by autotune) when ``num_stages=3`` is combined with that load
# pattern. The contiguous-K NT/NN specialisations do not exercise that backend
# path, so they keep the full ns=[1,2,3] space on gfx950. This matches the
# historic TN-wgrad-only fragility noted in tips.md (R57: dual-strided loads
# need different code-gen guards than the other two layouts).
# ═══════════════════════════════════════════════════════════════════════════════
def _get_blockwise_autotune_configs(
    wide: bool,
    allow_num_stages_3: bool = True,
    extra_matrix_instr_nonkdim: list | None = None,
):
    """Generate blockwise FP8 GEMM autotune configs.

    Args:
        wide: the search space of the architectures in ``WIDE``.
        allow_num_stages_3: whether to include `num_stages=3` candidates (wide only).
            Set False for the dual strided-K wgrad kernel which hits a
            Triton 3.7.0 LLVM-backend assertion at ns=3.
        extra_matrix_instr_nonkdim: extra `matrix_instr_nonkdim` values to
            stack on top of the Triton default (which selects 32x32x64 for
            FP8 on gfx950). For example, passing ``[16]`` doubles the
            candidate space by emitting an extra copy of every (BM, BN,
            ns, gm, chunk) tuple with ``matrix_instr_nonkdim=16`` so the
            autotuner can pick `v_mfma_f32_16x16x128_f8f6f4` when that
            instruction wins (typically the AGPR-bound NN/dgrad path).
            ``None`` keeps the original search space.
    """
    configs = []
    num_stage_values = [1, 2, 3] if wide and allow_num_stages_3 else [1, 2]
    block_n_values = [64, 128] if wide else [128]
    for block_m, block_n, kp, gm, chunk, ns in itertools.product(
        [128, 256],
        block_n_values,
        [1, 2],
        [4, 8],
        [32, 64],
        num_stage_values,
    ):
        nw = 4 if block_m == 128 else 8
        # Default-nonkdim (Triton picks 32x32x64 for FP8 on gfx950).
        configs.append(
            triton.Config(
                {
                    "BLOCK_M": block_m,
                    "BLOCK_N": block_n,
                    "BLOCK_K": 128,
                    "GROUP_M": gm,
                    "NUM_XCDS": 8,
                    "CHUNK": chunk,
                },
                num_warps=nw,
                num_stages=ns,
                pre_hook=None,
            )
        )
        # Extra nonkdim variants are only added for BM=256 + nw=8 configs,
        # which is the only branch where 32x32x64 actually overflows into
        # AGPR. BM=128 + nw=4 already fits 16 AGPR comfortably, so we keep
        # the search space tight and skip the duplicate compile cost there.
        if extra_matrix_instr_nonkdim and block_m == 256:
            for nonkdim in extra_matrix_instr_nonkdim:
                configs.append(
                    triton.Config(
                        {
                            "BLOCK_M": block_m,
                            "BLOCK_N": block_n,
                            "BLOCK_K": 128,
                            "GROUP_M": gm,
                            "NUM_XCDS": 8,
                            "CHUNK": chunk,
                            "matrix_instr_nonkdim": nonkdim,
                        },
                        num_warps=nw,
                        num_stages=ns,
                        pre_hook=None,
                    )
                )
    return configs


# ═══════════════════════════════════════════════════════════════════════════════
# Unified blockwise FP8 GEMM kernel — single jit body shared by NT/NN/TN.
#
# Layout differences are guarded by `tl.constexpr` flags so each (key tuple)
# compiles to an independent binary equivalent to the previous per-layout
# kernels (NT forward, NN dgrad, TN wgrad). The mapping is:
#
#     Layout │ A_K_CONTIGUOUS │ B_K_CONTIGUOUS │ SCALE_2D_B │ EVEN_K │ TRANS_C_STORE
#     ───────┼────────────────┼────────────────┼────────────┼────────┼──────────────
#     NT     │ True           │ True           │ True       │ K%128==0 │ False
#     NN     │ True           │ False          │ True       │ K%128==0 │ False
#     TN     │ False          │ False          │ False      │ False    │ True
#
# Kept invariants (do not break without re-benchmarking):
#   * `EVEN_K` fast path skips the K-tail mask on NT/NN (R26: removes two
#     `v_cmp_*` + one `v_cndmask_*` per K iteration). TN keeps the mask path
#     because its `b_ptrs += BLOCK_K * stride_bk_val` arithmetic combined with
#     `num_stages=3` triggered the historic Triton 3.7 LLVM-backend
#     `Begin <= End` assertion; the TN autotune wrapper below already drops
#     `ns=3`, but EVEN_K=False on TN is the matched safety net documented in
#     `pr_report_blockwise_gemm_triton.md` §3.2.
#   * `TRANS_C_STORE=True` takes the `tl.trans(acc)` epilogue so the BF16
#     write coalesces into `(buffer|global)_store_dwordx4` under
#     `trans_c=True` (stride_cm=1, stride_cn=N). NT/NN (`trans_c=False`) keep
#     the direct store; their output buffer is BN-contiguous, so the direct
#     epilogue is already vectorised.
#
# Three `triton.autotune` wrappers below specialise the kernel along the
# dimensions that historically required separate search spaces (configs in the
# wide space, then in the other):
#   * NT  : 96 / 32 configs, key=("M","N","K","EVEN_K"), keeps `num_stages=3`.
#   * NN  : 144 / 48 configs (+ matrix_instr_nonkdim=16 stack on BM=256),
#           key=("M","N","K","EVEN_K"), keeps `num_stages=3` (the nonkdim=16
#           candidate is what avoids the 16-AGPR overflow on
#           BM=256/nw=8/ns=3 documented in §3.3).
#   * TN  : 64 / 32 configs (no `num_stages=3` — dual strided-K + ns=3 hits the
#           Triton 3.7 AMD-backend assertion mentioned above),
#           key=("M","N","K").
# ═══════════════════════════════════════════════════════════════════════════════
@triton.jit
def _blockwise_fp8_unified_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    A_scales_ptr,
    B_scales_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak_val,
    stride_bk_val,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_as_k,
    stride_as_m,
    stride_bs_0,
    stride_bs_1,
    NUM_SMS,
    NUM_K_BLOCKS,
    A_K_CONTIGUOUS: tl.constexpr,
    B_K_CONTIGUOUS: tl.constexpr,
    SCALE_2D_B: tl.constexpr,
    EVEN_K: tl.constexpr,
    TRANS_C_STORE: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)

    # XCD-aware PID transform (inlined from _chiplet_transform_chunked
    # because NUM_SMS is not constexpr in this kernel).
    if NUM_XCDS != 1:
        full_chunk_pids = (NUM_SMS // (NUM_XCDS * CHUNK)) * (NUM_XCDS * CHUNK)
        if pid <= full_chunk_pids:
            local_pid = pid // NUM_XCDS
            chunk_idx = local_pid // CHUNK
            pos_in_chunk = local_pid % CHUNK
            xcd = pid % NUM_XCDS
            pid = chunk_idx * NUM_XCDS * CHUNK + xcd * CHUNK + pos_in_chunk

    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    total = num_m * num_n
    grp = GROUP_M * num_n

    tl.assume(stride_am > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    for tid in range(pid, total, NUM_SMS):
        gid = tid // grp
        fm = gid * GROUP_M
        gs = min(num_m - fm, GROUP_M)
        pm = fm + (tid % grp) % gs
        pn = (tid % grp) // gs
        tl.assume(pm >= 0)
        tl.assume(pn >= 0)

        # An edge tile wraps around: its indices are contiguous only where M and N are whole tiles.
        rm = (pm * BLOCK_M + tl.arange(0, BLOCK_M)) % M
        rn = (pn * BLOCK_N + tl.arange(0, BLOCK_N)) % N
        if EVEN_M:
            rm = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
        if EVEN_N:
            rn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
        rk = tl.arange(0, BLOCK_K)

        if A_K_CONTIGUOUS:
            a_ptrs = A_ptr + rm[:, None].to(tl.int64) * stride_am + rk[None, :].to(tl.int64)
        else:
            a_ptrs = A_ptr + rm[:, None].to(tl.int64) * stride_am + rk[None, :].to(tl.int64) * stride_ak_val

        if B_K_CONTIGUOUS:
            b_ptrs = B_ptr + rk[:, None].to(tl.int64) + rn[None, :].to(tl.int64) * stride_bn
        else:
            b_ptrs = B_ptr + rk[:, None].to(tl.int64) * stride_bk_val + rn[None, :].to(tl.int64) * stride_bn

        as_ptrs = A_scales_ptr + rm * stride_as_m

        if SCALE_2D_B:
            # Blockwise B scales are still stored on 128-column granularity even
            # when autotune tries a narrower output tile such as BLOCK_N=64.
            scale_block_n = (pn * BLOCK_N) // 128
            bs_ptr_base = B_scales_ptr + scale_block_n * stride_bs_0
        else:
            bs_ptrs = B_scales_ptr + rn * stride_bs_0

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for ki in range(NUM_K_BLOCKS):
            if EVEN_K:
                a = tl.load(a_ptrs, cache_modifier=".ca")
                b = tl.load(b_ptrs, cache_modifier=".ca")
            else:
                k_remaining = K - ki * BLOCK_K
                mask_k_col = rk[None, :] < k_remaining
                mask_k_row = rk[:, None] < k_remaining
                a = tl.load(a_ptrs, mask=mask_k_col, other=0.0, cache_modifier=".ca")
                b = tl.load(b_ptrs, mask=mask_k_row, other=0.0, cache_modifier=".ca")

            partial = tl.dot(a, b)

            a_s = tl.load(as_ptrs + ki * stride_as_k)

            if SCALE_2D_B:
                b_s = tl.load(bs_ptr_base + ki * stride_bs_1)
                acc += partial * (a_s * b_s)[:, None]
            else:
                b_s = tl.load(bs_ptrs + ki * stride_bs_1)
                acc += partial * a_s[:, None] * b_s[None, :]

            if A_K_CONTIGUOUS:
                a_ptrs += BLOCK_K
            else:
                a_ptrs += BLOCK_K * stride_ak_val

            if B_K_CONTIGUOUS:
                b_ptrs += BLOCK_K
            else:
                b_ptrs += BLOCK_K * stride_bk_val

        offs_m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        if TRANS_C_STORE:
            # `trans_c=True` flips the output to (N, M) with stride_cm=1 and
            # stride_cn=N. Without `tl.trans`, the BF16 store degrades to
            # 64×buffer_store_short per tile; transposing here lets the
            # compiler emit (buffer|global)_store_dwordx4 ×4-8.
            c_ptrs_t = (
                C_ptr + offs_n[:, None].to(tl.int64) * stride_cn + offs_m[None, :].to(tl.int64) * stride_cm
            )
            mask_t = (offs_n[:, None] < N) & (offs_m[None, :] < M)
            acc_t = tl.trans(acc.to(C_ptr.type.element_ty))
            tl.store(c_ptrs_t, acc_t, mask_t)
        else:
            c_ptrs = (
                C_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :].to(tl.int64) * stride_cn
            )
            mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
            tl.store(c_ptrs, acc.to(C_ptr.type.element_ty), mask)


@functools.lru_cache(maxsize=None)
def _autotuned(wide: bool):
    """``(NT, NN, TN)``: the layout-specialised autotune wrappers around the shared jit body, of one search space.
    Each wrapper owns an independent `Autotuner` instance with its own config search space and best-config cache;
    the underlying jit kernel is shared, so binaries are still emitted per (autotune key + constexpr) tuple. Made at
    the first call of a search space: an Autotuner reads Triton's settings when it is made."""
    return (
        triton.autotune(
            configs=_get_blockwise_autotune_configs(wide),
            key=["M", "N", "K", "EVEN_K"],
        )(_blockwise_fp8_unified_kernel),
        triton.autotune(
            configs=_get_blockwise_autotune_configs(wide, extra_matrix_instr_nonkdim=[16]),
            key=["M", "N", "K", "EVEN_K"],
        )(_blockwise_fp8_unified_kernel),
        triton.autotune(
            configs=_get_blockwise_autotune_configs(wide, allow_num_stages_3=False),
            key=["M", "N", "K"],
        )(_blockwise_fp8_unified_kernel),
    )


def launch(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    out: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
) -> None:
    """``out[M, N]``: the sum over blocks of K of ``op(a) @ op(b)`` times their scales. The caller has checked the
    operands (``entry.py``)."""
    is_tn = trans_a and not trans_b
    nt_kernel, nn_kernel, tn_kernel = _autotuned(arch(a.device.index) in WIDE)

    # ── Operand views: always [M, K] @ [K, N] inside the kernel.
    A_view = a.T if trans_a else a
    B_view = b.T if trans_b else b
    M, K = A_view.shape
    _, N = B_view.shape

    # ── Layout-specialised settings. The only true per-layout differences are:
    # how A/B scales are laid out, which autotune wrapper owns the search
    # space/cache, and the three constexpr flags (SCALE_2D_B/EVEN_K/TRANS_C_STORE).
    #
    # TN safety notes (Round-6 P2-#7.6):
    #   * TRANS_C_STORE=True lets the BF16 epilogue coalesce into dwordx4 under
    #     the (N, M) output buffer; without it the wgrad path emits
    #     64×buffer_store_short per tile.
    #   * EVEN_K=False keeps the mask-load path for the dual strided-K loads, the
    #     matched-pair safety net for the Triton 3.7 `Begin <= End` LLVM-backend
    #     assertion (the TN autotune wrapper already drops num_stages=3).
    if not trans_a and trans_b:
        # NT
        A_scales_arg = a_scale_inv.T.contiguous()  # [K//128, M]
        B_scales_arg = b_scale_inv  # [N//128, K//128]
        autotune_kernel = nt_kernel
        SCALE_2D_B, EVEN_K, TRANS_C_STORE = True, (K % 128) == 0, False
    elif not trans_a and not trans_b:
        # NN — kernel expects [N_output_blocks, K_inner_blocks] for B_scales,
        # while quantization stores it as [N//128, K//128] over the original
        # weight; the .T.contiguous() rebuilds the indexing the kernel reads.
        A_scales_arg = a_scale_inv.T.contiguous()
        B_scales_arg = b_scale_inv.T.contiguous()
        autotune_kernel = nn_kernel
        SCALE_2D_B, EVEN_K, TRANS_C_STORE = True, (K % 128) == 0, False
    else:
        # TN
        A_scales_arg = a_scale_inv
        B_scales_arg = b_scale_inv
        autotune_kernel = tn_kernel
        SCALE_2D_B, EVEN_K, TRANS_C_STORE = False, False, True

    # Scale strides:
    #   * SCALE_2D_B=True  (NT/NN): A_scales/B_scales are stored as [outer, inner],
    #     so stride(0)/stride(1) directly map to (outer, inner) the kernel needs.
    #   * SCALE_2D_B=False (TN):    B_scales is [K//128, N] but the kernel addresses
    #     it as `pn * stride_bs_0 + ki * stride_bs_1` (N-step then K-step), hence
    #     the (1, 0) swap.
    stride_as_k, stride_as_m = A_scales_arg.stride(0), A_scales_arg.stride(1)
    if SCALE_2D_B:
        stride_bs_0, stride_bs_1 = B_scales_arg.stride(0), B_scales_arg.stride(1)
    else:
        stride_bs_0, stride_bs_1 = B_scales_arg.stride(1), B_scales_arg.stride(0)

    stride_cm, stride_cn = out.stride(0), out.stride(1)

    num_k = (K + 127) // 128
    NUM_SMS = ((M + 127) // 128) * ((N + 127) // 128)

    # gfx950 enables its full knob set for the scope; gfx942 enables
    # use_async_copy/scalarize_packed_fops only for NT/NN (TN/wgrad regresses
    # ~5-8%). The scope restores every knob on exit.
    with scoped_amd_triton_knobs(gfx942_enable=not is_tn):
        autotune_kernel[(NUM_SMS,)](
            A_view,
            B_view,
            out,
            A_scales_arg,
            B_scales_arg,
            M,
            N,
            K,
            A_view.stride(0),
            A_view.stride(1),
            B_view.stride(0),
            B_view.stride(1),
            stride_cm,
            stride_cn,
            stride_as_k,
            stride_as_m,
            stride_bs_0,
            stride_bs_1,
            NUM_SMS,
            num_k,
            A_K_CONTIGUOUS=not trans_a,
            B_K_CONTIGUOUS=trans_b,
            SCALE_2D_B=SCALE_2D_B,
            EVEN_K=EVEN_K,
            TRANS_C_STORE=TRANS_C_STORE,
            EVEN_M=M % 256 == 0,  # the largest BLOCK_M and BLOCK_N of the search space
            EVEN_N=N % 128 == 0,
        )
