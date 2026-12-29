###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Batch-invariant float32 GEMM ``C = A @ B`` with a selectable precision.

One program per output tile, a K loop with a fixed ``BLOCK_K``, ``tl.dot`` into a float32
accumulator, no split-K. Each output element is reduced in an order fixed by K, ``BLOCK_K``, the
precision and the matrix instruction; the tile shape, which follows M, only regroups the outputs.
So a row of A gets the same bits whatever else is in the batch (a decode step of one token or a
training batch of thousands), and every call is deterministic.

Precisions:

* ``ieee``: exact float32 products, float32 accumulation (float32 MFMA on gfx950).
* ``bf16x6``: each operand split into three bfloat16 parts, six bfloat16 MFMA products per K tile;
  float32 accurate.
* ``bf16x3``: two bfloat16 parts, three products; faster, below float32 accuracy.
* ``bf16``: operands rounded to bfloat16, one product, float32 accumulation and output.
"""

import triton
import triton.language as tl

PRECISIONS = ("ieee", "bf16x6", "bf16x3", "bf16")

#: Upper M of each tile bucket but the last; the tile shape may change between buckets (it only
#: regroups outputs), BLOCK_K and the matrix instruction may not.
M_BUCKETS = (256, 2048, 8192)

#: (precision, N class) -> BLOCK_K and, per M bucket, (BLOCK_M, BLOCK_N, num_warps, num_stages[,
#: waves_per_eu]). "router": N <= 512 (MoE routers); "dense": larger N.
CONFIGS = {
    ("ieee", "router"): (128, ((16, 16, 2, 2), (32, 32, 4, 2), (32, 32, 4, 2), (64, 64, 4, 2))),
    ("ieee", "dense"): (32, ((256, 128, 8, 2),) * 4),
    ("bf16x6", "router"): (128, ((16, 16, 2, 3), (32, 32, 4, 3), (32, 64, 4, 3), (64, 64, 4, 2))),
    ("bf16x6", "dense"): (64, ((128, 64, 4, 1, 2),) * 4),
    ("bf16x3", "router"): (128, ((16, 16, 2, 3), (32, 32, 4, 3), (32, 64, 4, 3), (64, 64, 4, 2))),
    ("bf16x3", "dense"): (64, ((128, 128, 8, 2),) * 4),
    ("bf16", "router"): (128, ((16, 16, 2, 3), (32, 32, 4, 3), (32, 64, 4, 3), (64, 64, 4, 2))),
    ("bf16", "dense"): (32, ((256, 128, 8, 2),) * 4),
}


def n_class(n: int) -> str:
    return "router" if n <= 512 else "dense"


def config_for(precision: str, m: int, n: int):
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, waves_per_eu) for a call."""
    block_k, tiles = CONFIGS[(precision, n_class(n))]
    block_m, block_n, warps, stages, *wpe = tiles[sum(m > limit for limit in M_BUCKETS)]
    return block_m, block_n, block_k, warps, stages, (wpe[0] if wpe else 0)


@triton.jit
def gemm_fp32_batch_invariant_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    PRECISION: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    # Grouped tile order for cache reuse: it changes which program computes a tile, not how.
    group = pid // (GROUP_M * num_n)
    first_m = group * GROUP_M
    size_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % (GROUP_M * num_n)) % size_m
    pid_n = (pid % (GROUP_M * num_n)) // size_m

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rm[:, None].to(tl.int64) * stride_am + rk[None, :].to(tl.int64) * stride_ak
    b_ptrs = b_ptr + rk[:, None].to(tl.int64) * stride_bk + rn[None, :].to(tl.int64) * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (k0 + rk[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(k0 + rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        if PRECISION == "bf16":
            acc = tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), acc)
        else:
            acc = tl.dot(a, b, acc, input_precision=PRECISION)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = c_ptr + rm[:, None].to(tl.int64) * stride_cm + rn[None, :].to(tl.int64) * stride_cn
    tl.store(c_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def split_bf16x3_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """x (float32, flat) -> three bfloat16 planes hi, mid, lo at out, out + n, out + 2n, with
    hi = bf16(x), mid = bf16(x - hi), lo = bf16(x - hi - mid) (each difference exact in float32)."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    hi = x.to(tl.bfloat16)
    r = x - hi.to(tl.float32)
    mid = r.to(tl.bfloat16)
    lo = (r - mid.to(tl.float32)).to(tl.bfloat16)
    tl.store(out_ptr + offs, hi, mask=mask)
    tl.store(out_ptr + n + offs, mid, mask=mask)
    tl.store(out_ptr + 2 * n + offs, lo, mask=mask)


@triton.jit
def split_bf16x3_rows_kernel(
    x_ptr, out_ptr, R, K, KP, stride_r, stride_k,
    BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    """x (float32 [R, K], any strides) -> out (bfloat16 [R, 3 * KP], contiguous) holding the hi, mid
    and lo planes of each row side by side at columns 0, KP and 2 * KP, zero over [K, KP)."""
    offs_r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    in_mask = (offs_r[:, None] < R) & (offs_k[None, :] < K)
    x = tl.load(
        x_ptr + offs_r[:, None].to(tl.int64) * stride_r + offs_k[None, :].to(tl.int64) * stride_k,
        mask=in_mask, other=0.0,
    )  # fmt: skip
    hi = x.to(tl.bfloat16)
    r = x - hi.to(tl.float32)
    mid = r.to(tl.bfloat16)
    lo = (r - mid.to(tl.float32)).to(tl.bfloat16)
    out = out_ptr + offs_r[:, None].to(tl.int64) * (3 * KP) + offs_k[None, :]
    out_mask = (offs_r[:, None] < R) & (offs_k[None, :] < KP)
    tl.store(out, hi, mask=out_mask)
    tl.store(out + KP, mid, mask=out_mask)
    tl.store(out + 2 * KP, lo, mask=out_mask)


@triton.jit
def gemm_bf16x6_split_b_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K, plane_b,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):  # fmt: skip
    """bf16x6 with only B split beforehand (b points at its hi plane, mid and lo ``plane_b`` apart):
    for routers, whose small B tile every M tile would otherwise re-split. A is split in registers
    exactly as ``split_bf16x3_kernel`` does; products and accumulators as in
    ``gemm_bf16x6_split_kernel``."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = pid // (GROUP_M * num_n)
    first_m = group * GROUP_M
    size_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % (GROUP_M * num_n)) % size_m
    pid_n = (pid % (GROUP_M * num_n)) // size_m

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rm[:, None].to(tl.int64) * stride_am + rk[None, :].to(tl.int64) * stride_ak
    b_ptrs = b_ptr + rk[:, None].to(tl.int64) * stride_bk + rn[None, :].to(tl.int64) * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    small = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        mask_b = (k0 + rk[:, None] < K) & (rn[None, :] < N)
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & (k0 + rk[None, :] < K), other=0.0)
        a_hi = a.to(tl.bfloat16)
        r = a - a_hi.to(tl.float32)
        a_mid = r.to(tl.bfloat16)
        a_lo = (r - a_mid.to(tl.float32)).to(tl.bfloat16)
        b_hi = tl.load(b_ptrs, mask=mask_b, other=0.0)
        b_mid = tl.load(b_ptrs + plane_b, mask=mask_b, other=0.0)
        b_lo = tl.load(b_ptrs + 2 * plane_b, mask=mask_b, other=0.0)
        small = tl.dot(a_mid, b_mid, small)
        small = tl.dot(a_lo, b_hi, small)
        small = tl.dot(a_hi, b_lo, small)
        small = tl.dot(a_mid, b_hi, small)
        small = tl.dot(a_hi, b_mid, small)
        acc = tl.dot(a_hi, b_hi, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    acc = acc + small
    c_ptrs = c_ptr + rm[:, None].to(tl.int64) * stride_cm + rn[None, :].to(tl.int64) * stride_cn
    tl.store(c_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def gemm_bf16x6_split_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K, plane_a, plane_b,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):  # fmt: skip
    """bf16x6 on operands split once beforehand (``split_bf16x3_kernel``): a and b point at their hi
    plane, the mid and lo planes follow ``plane_*`` elements apart with the same strides. The five
    small products accumulate apart from hi * hi over the whole K loop (so the large partial sum
    does not swamp them), smallest first, and the two sums are added once at the end."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = pid // (GROUP_M * num_n)
    first_m = group * GROUP_M
    size_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % (GROUP_M * num_n)) % size_m
    pid_n = (pid % (GROUP_M * num_n)) // size_m

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rm[:, None].to(tl.int64) * stride_am + rk[None, :].to(tl.int64) * stride_ak
    b_ptrs = b_ptr + rk[:, None].to(tl.int64) * stride_bk + rn[None, :].to(tl.int64) * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    small = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        mask_a = (rm[:, None] < M) & (k0 + rk[None, :] < K)
        mask_b = (k0 + rk[:, None] < K) & (rn[None, :] < N)
        a_hi = tl.load(a_ptrs, mask=mask_a, other=0.0)
        a_mid = tl.load(a_ptrs + plane_a, mask=mask_a, other=0.0)
        a_lo = tl.load(a_ptrs + 2 * plane_a, mask=mask_a, other=0.0)
        b_hi = tl.load(b_ptrs, mask=mask_b, other=0.0)
        b_mid = tl.load(b_ptrs + plane_b, mask=mask_b, other=0.0)
        b_lo = tl.load(b_ptrs + 2 * plane_b, mask=mask_b, other=0.0)
        small = tl.dot(a_mid, b_mid, small)
        small = tl.dot(a_lo, b_hi, small)
        small = tl.dot(a_hi, b_lo, small)
        small = tl.dot(a_mid, b_hi, small)
        small = tl.dot(a_hi, b_mid, small)
        acc = tl.dot(a_hi, b_hi, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    acc = acc + small
    c_ptrs = c_ptr + rm[:, None].to(tl.int64) * stride_cm + rn[None, :].to(tl.int64) * stride_cn
    tl.store(c_ptrs, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))
