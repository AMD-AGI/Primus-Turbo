###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Fused in-place merge of one ring-attention block into the running output (``usp/attention_ring.py``).

Each ring step returns a normalised block output ``block_out`` and its log-sum-exp ``block_lse``. The running
fp32 output ``out`` and log-sum-exp ``lse`` absorb it with

    out = out - sigmoid(block_lse - lse) * (out - block_out)
    lse = lse - logsigmoid(lse - block_lse)

(the form of https://github.com/zhuzilin/ring-flash-attention/pull/34#issuecomment-2076126795). The kernel does this in
one pass over ``out``: it reads ``block_out`` in whatever dtype and strides the attention kernel wrote it (bshd, sbhd
or bhsd storage), reads ``block_lse`` in its own ``[B, H, S]`` layout without a transposed copy, and writes ``out`` and
``lse`` in place.

Every output element is computed from its own inputs by one fixed sequence of fp32 operations, so the bits do not
depend on the launch: no atomics, no split reductions, no autotuning, and the same values on the first call in a
process as on any later call.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# Elements of ``out`` one program handles: BLOCK_S rows of BLOCK_D channels.
_TILE_ELEMS = 4096
_MAX_BLOCK_D = 256
_NUM_WARPS = 4
_MAX_GRID_YZ = 65535


@triton.jit
def _ring_merge_kernel(
    OUT,
    LSE,
    BLOCK_OUT,
    BLOCK_LSE,
    S,
    D,
    stride_o_b,
    stride_o_s,
    stride_o_h,
    stride_o_d,
    stride_l_b,
    stride_l_s,
    stride_l_h,
    stride_bo_b,
    stride_bo_s,
    stride_bo_h,
    stride_bo_d,
    stride_bl_b,
    stride_bl_h,
    stride_bl_s,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_D_TILES: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    # grid (cdiv(S, BLOCK_S), H, B): a program owns BLOCK_S consecutive rows of one (batch, head). Its lse values are
    # read and written once, and each ``out`` element is read once and written once by the same program.
    # The per-row values are [BLOCK_S, 1] tensors, loaded in the layout of the tile itself: they broadcast over the
    # channels in registers, with no layout conversion through shared memory in between.
    #
    # ``lse`` is read and written in place, so its store is the last thing the program does, behind a barrier. The
    # compiler may load the same lse row a second time, in another thread layout (one copy for the log-sum-exp update, one
    # for the weight of the ``out`` update) instead of converting it. A store placed earlier could then land between
    # two threads' loads of the same row: the weights would differ from launch to launch.
    pid_s = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    rows = (pid_s * BLOCK_S + tl.arange(0, BLOCK_S))[:, None]
    row_ok = rows < S
    rows = rows.to(tl.int64)

    lse_ptrs = LSE + b * stride_l_b + rows * stride_l_s + h * stride_l_h
    lse = tl.load(lse_ptrs, mask=row_ok, other=0.0)
    block_lse = tl.load(
        BLOCK_LSE + b * stride_bl_b + h * stride_bl_h + rows * stride_bl_s, mask=row_ok, other=0.0
    )
    block_lse = block_lse.to(tl.float32)

    # The weight is the sigmoid of block_lse minus lse, written as one over one plus exp of y: fp subtraction is exactly
    # antisymmetric, so y is the negative of block_lse minus lse and both forms give the same bits.
    y = lse - block_lse
    weight = 1.0 / (1.0 + libdevice.exp(y))

    # lse - logsigmoid(y) with logsigmoid(y) = min(y, 0) - log1p(exp(-|y|)). Finite rows are evaluated as
    # max(lse, block_lse) + log1p(exp(-|y|)) in fp64 and rounded once, so the fp32 result is (all but) the correctly
    # rounded value. A row with an infinite or NaN lse takes the formula as written, in fp32, except that an lse of
    # -inf adds nothing: the merged lse is the other one, where the formula itself would give NaN (-inf + inf).
    log_sig = tl.where(y < 0.0, y, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(y)))
    lse64 = lse.to(tl.float64)
    block_lse64 = block_lse.to(tl.float64)
    exact = tl.maximum(lse64, block_lse64) + libdevice.log1p(libdevice.exp(-tl.abs(lse64 - block_lse64)))
    literal = tl.where(
        lse == float("-inf"), block_lse, tl.where(block_lse == float("-inf"), lse, lse - log_sig)
    )
    new_lse = tl.where(tl.abs(y) < float("inf"), exact.to(tl.float32), literal)

    # ``out`` follows ``lse``: a row without keys adds nothing, so the merged row is the other one, picked, not computed.
    # With a running -inf and a block that has keys the weight is exactly one and the computed row is o - (o - bo): it
    # rounds, or is NaN when ``o`` is. With a block -inf the weight is zero and 0 * (o - bo) is NaN when the block's
    # ``out`` is. So a block -inf adds nothing whatever the running row holds (both -inf included): its ``out`` is
    # ignored and the running row is not stored. A running -inf takes the block's ``out``.
    run_empty = lse == float("-inf")
    block_empty = block_lse == float("-inf")

    out_rows = OUT + b * stride_o_b + rows * stride_o_s + h * stride_o_h
    blk_rows = BLOCK_OUT + b * stride_bo_b + rows * stride_bo_s + h * stride_bo_h
    neg_w = -weight
    for t in tl.static_range(NUM_D_TILES):
        # 64-bit channel index: the strides of out and block_out are arbitrary, so cols * stride must not wrap in 32 bits
        cols = (t * BLOCK_D + tl.arange(0, BLOCK_D))[None, :].to(tl.int64)
        out_ptrs = out_rows + cols * stride_o_d
        blk_ptrs = blk_rows + cols * stride_bo_d
        if EVEN_D:
            mask = row_ok
        else:
            mask = row_ok & (cols < D)
        o = tl.load(out_ptrs, mask=mask, other=0.0)
        bo = tl.load(blk_ptrs, mask=mask, other=0.0).to(tl.float32)
        # out - w * (out - bo), one fused multiply-add after the subtraction
        merged = tl.fma(tl.broadcast_to(neg_w, o.shape), o - bo, o)
        tl.store(out_ptrs, tl.where(run_empty, bo, merged), mask=mask & ~block_empty)
    tl.debug_barrier()
    tl.store(lse_ptrs, new_lse, mask=row_ok)


def _check(name: str, t: torch.Tensor, shape, dtypes) -> None:
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"ring merge: {name} has shape {tuple(t.shape)}, expected {tuple(shape)}")
    if t.dtype not in dtypes:
        raise ValueError(f"ring merge: {name} has dtype {t.dtype}, expected one of {dtypes}")


def ring_merge_(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> None:
    """Merge one ring block into the running output, in place.

    Args:
        out: running output, fp32 ``[B, S, H, D]``, any strides (bshd, sbhd and bhsd storage included). Updated in place.
        lse: running log-sum-exp, fp32 ``[B, S, H, 1]``, any strides. Updated in place.
        block_out: the block's output, ``[B, S, H, D]``, fp32, fp16 or bf16, any strides.
        block_lse: the block's log-sum-exp, ``[B, H, S]``, fp32, fp16 or bf16, any strides (read without a transposed copy).

    A running or block lse of ``-inf`` (a row without keys) adds nothing: the row of ``lse`` and of ``out`` becomes the other
    one, picked and not computed, so a NaN in the ``out`` of a row without keys (the block's, or the running row's while its
    lse is ``-inf``) never reaches a row that has keys. A block ``-inf`` leaves the running ``out`` and lse as they are and
    ignores the block's ``out``, whatever the running lse is. A running ``-inf`` with keys in the block takes the block's
    ``out`` and lse. So a row with both ``-inf`` keeps its lse ``-inf`` and the ``out`` it held (not the formula's NaN), which
    the first block with keys then replaces. Other infinite or NaN lse values give what the formula above gives in fp32.
    ``out`` and ``lse`` must not overlap the block tensors.
    """
    if not (out.is_cuda and lse.is_cuda and block_out.is_cuda and block_lse.is_cuda):
        raise ValueError("ring merge: the kernel needs CUDA tensors (CPU tensors take the eager path)")
    if out.dim() != 4:
        raise ValueError(f"ring merge: out must be [B, S, H, D], got {tuple(out.shape)}")
    B, S, H, D = out.shape
    if len({t.device for t in (out, lse, block_out, block_lse)}) != 1:
        raise ValueError("ring merge: all tensors must be on the same device")
    _check("out", out, (B, S, H, D), (torch.float32,))
    _check("lse", lse, (B, S, H, 1), (torch.float32,))
    _check("block_out", block_out, (B, S, H, D), (torch.float32, torch.float16, torch.bfloat16))
    _check("block_lse", block_lse, (B, H, S), (torch.float32, torch.float16, torch.bfloat16))
    if B == 0 or S == 0 or H == 0 or D == 0:
        return
    if H > _MAX_GRID_YZ or B > _MAX_GRID_YZ:
        raise ValueError(f"ring merge: batch ({B}) and heads ({H}) must be at most {_MAX_GRID_YZ}")

    block_d = min(triton.next_power_of_2(D), _MAX_BLOCK_D)
    block_s = max(1, _TILE_ELEMS // block_d)
    grid = (triton.cdiv(S, block_s), H, B)
    with torch.cuda.device(out.device):
        _ring_merge_kernel[grid](
            out,
            lse,
            block_out,
            block_lse,
            S,
            D,
            *out.stride(),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            *block_out.stride(),
            *block_lse.stride(),
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            NUM_D_TILES=triton.cdiv(D, block_d),
            EVEN_D=(D % block_d == 0),
            num_warps=_NUM_WARPS,
        )
