###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch helpers, ``torch.library`` operators (with fake implementations) and input validation for the fused QK RMSNorm (across all
heads of q or k, N channels) + interleaved RoPE (head dim HD) of Wan DiT self-attention. The operators are traced by torch.compile (dynamo / AOTAutograd) instead
of breaking the graph around raw Triton launches; the autograd formula lives in ``primus_turbo.pytorch.ops.rope``."""

from __future__ import annotations

from typing import Tuple

import torch
import triton

from primus_turbo.triton.rope.qk_rmsnorm_rope_across_heads_kernel import (
    copy_rows_colsum_kernel,
    qk_rmsnorm_rope_across_heads_bwd_kernel,
    qk_rmsnorm_rope_across_heads_fwd_kernel,
)

BWD_PROGS = 1024
# One program keeps a whole row of q (or k) in registers, so the channel count is bounded.
MAX_N = 16384


def _launch_config(N):
    """(BLOCK, forward warps, backward warps) for N channels; N = 5120 keeps the tuned BLOCK 8192 / 8 / 4."""
    block = triton.next_power_of_2(N)
    if block <= 2048:
        return block, 4, 4
    if block <= 8192:
        return block, 8, 4
    return block, 16, 8


def fwd_one(x2d, gamma, cos, sin, S, eps, out=None):
    T, N = x2d.shape
    HD = cos.shape[1]
    assert x2d.stride(1) == 1
    block, fwd_warps, _ = _launch_config(N)
    out = torch.empty(T, N, dtype=torch.bfloat16, device=x2d.device) if out is None else out
    rstd = torch.empty(T, dtype=torch.float32, device=x2d.device)
    qk_rmsnorm_rope_across_heads_fwd_kernel[(T,)](
        x2d, x2d.stride(0), gamma, cos, sin, out, rstd, S, eps, N=N, HD=HD, BLOCK=block, num_warps=fwd_warps
    )
    return out, rstd


def bwd_one(d2d, x2d, gamma, cos, sin, rstd, S, dx2d, db=None):
    """Writes dx2d and returns the gamma gradient. With ``db`` (an fp32 [N] tensor), also writes the fp32 column sums
    of the stored dx2d into it, from the same pass."""
    T, N = x2d.shape
    HD = cos.shape[1]
    block, _, bwd_warps = _launch_config(N)
    nprog = min(BWD_PROGS, T)
    dgp = torch.empty(nprog, N, dtype=torch.float32, device=x2d.device)
    dbp = dgp if db is None else torch.empty(nprog, N, dtype=torch.float32, device=x2d.device)
    qk_rmsnorm_rope_across_heads_bwd_kernel[(nprog,)](
        d2d,
        d2d.stride(0),
        x2d,
        x2d.stride(0),
        gamma,
        cos,
        sin,
        rstd,
        dx2d,
        dx2d.stride(0),
        dgp,
        dbp,
        T,
        S,
        N=N,
        HD=HD,
        BLOCK=block,
        BIAS_GRAD=db is not None,
        num_warps=bwd_warps,
    )
    if db is not None:
        torch.sum(dbp, 0, out=db)
    return dgp.sum(0).to(gamma.dtype)


def copy_colsum(src2d, dst2d, db):
    """dst2d = src2d, and the fp32 column sums of src2d into ``db`` (fp32 [N]), in one pass."""
    T, N = src2d.shape
    block, _, bwd_warps = _launch_config(N)
    nprog = min(BWD_PROGS, T)
    dbp = torch.empty(nprog, N, dtype=torch.float32, device=src2d.device)
    copy_rows_colsum_kernel[(nprog,)](
        src2d, src2d.stride(0), dst2d, dst2d.stride(0), dbp, T, N=N, BLOCK=block, num_warps=bwd_warps
    )
    torch.sum(dbp, 0, out=db)


@torch.library.custom_op("primus_turbo::qk_rmsnorm_rope_across_heads", mutates_args=(), device_types="cuda")
def qk_rmsnorm_rope_across_heads_fwd_impl(
    qkv: torch.Tensor,
    gamma_q: torch.Tensor,
    gamma_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    S = cos.shape[0]
    N = qkv.shape[1] // 3
    q, rq = fwd_one(qkv[:, :N], gamma_q.contiguous(), cos, sin, S, eps)
    k, rk = fwd_one(qkv[:, N : 2 * N], gamma_k.contiguous(), cos, sin, S, eps)
    return q, k, rq, rk


@qk_rmsnorm_rope_across_heads_fwd_impl.register_fake
def _fwd_fake(qkv, gamma_q, gamma_k, cos, sin, eps):
    T, N = qkv.shape[0], qkv.shape[1] // 3
    q = qkv.new_empty((T, N), dtype=torch.bfloat16)
    k = qkv.new_empty((T, N), dtype=torch.bfloat16)
    rq = qkv.new_empty((T,), dtype=torch.float32)
    rk = qkv.new_empty((T,), dtype=torch.float32)
    return q, k, rq, rk


@torch.library.custom_op(
    "primus_turbo::qk_rmsnorm_rope_across_heads_bwd", mutates_args=(), device_types="cuda"
)
def qk_rmsnorm_rope_across_heads_bwd_impl(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    qkv: torch.Tensor,
    gamma_q: torch.Tensor,
    gamma_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    bias_grad: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (dqkv, dgamma_q, dgamma_k, dbias). With ``bias_grad``, dbias is the fp32 [3 * N] column sums of the
    stored dqkv (the gradient of a bias the projection producing qkv added), written by the same kernels; otherwise an
    empty fp32 tensor."""
    S = cos.shape[0]
    N = qkv.shape[1] // 3
    # The kernels need unit stride along the channel axis; anything else (expanded or transposed grads) is made contiguous.
    dq = dq if dq.stride(1) == 1 else dq.contiguous()
    dk = dk if dk.stride(1) == 1 else dk.contiguous()
    dqkv = torch.empty_like(qkv)
    db = torch.empty(3 * N if bias_grad else 0, dtype=torch.float32, device=qkv.device)
    dbq, dbk, dbv = (db[:N], db[N : 2 * N], db[2 * N :]) if bias_grad else (None, None, None)
    dgq = bwd_one(dq, qkv[:, :N], gamma_q.contiguous(), cos, sin, rstd_q, S, dqkv[:, :N], dbq)
    dgk = bwd_one(dk, qkv[:, N : 2 * N], gamma_k.contiguous(), cos, sin, rstd_k, S, dqkv[:, N : 2 * N], dbk)
    if bias_grad:
        copy_colsum(dv if dv.stride(1) == 1 else dv.contiguous(), dqkv[:, 2 * N :], dbv)
    else:
        dqkv[:, 2 * N :].copy_(dv)
    return dqkv, dgq, dgk, db


@qk_rmsnorm_rope_across_heads_bwd_impl.register_fake
def _bwd_fake(dq, dk, dv, qkv, gamma_q, gamma_k, cos, sin, rstd_q, rstd_k, bias_grad=False):
    N = qkv.shape[1] // 3
    db = qkv.new_empty((3 * N if bias_grad else 0,), dtype=torch.float32)
    return torch.empty_like(qkv), torch.empty_like(gamma_q), torch.empty_like(gamma_k), db


def qk_rmsnorm_rope_across_heads_check(qkv, gamma_q, gamma_k, freqs_cos, freqs_sin, eps):
    if qkv.dim() != 2 or qkv.shape[1] == 0 or qkv.shape[1] % 3 != 0:
        raise ValueError(
            f"qk_rmsnorm_rope_across_heads: qkv must be [T, 3 * N] (q, k and v of N channels each); got {tuple(qkv.shape)}"
        )
    N = qkv.shape[1] // 3
    if qkv.dtype != torch.bfloat16:
        raise ValueError(f"qk_rmsnorm_rope_across_heads: qkv must be bfloat16, got {qkv.dtype}")
    if qkv.stride(1) != 1:
        raise ValueError("qk_rmsnorm_rope_across_heads: qkv needs unit stride along the channel axis")
    if eps is None:
        raise ValueError("qk_rmsnorm_rope_across_heads: eps must be a float, got None")
    for name, g in (("gamma_q", gamma_q), ("gamma_k", gamma_k)):
        if g.shape != (N,):
            raise ValueError(
                f"qk_rmsnorm_rope_across_heads: {name} must have shape ({N},), got {tuple(g.shape)}"
            )
    if gamma_q.dtype != gamma_k.dtype:
        raise ValueError("qk_rmsnorm_rope_across_heads: gamma_q and gamma_k must share a dtype")
    if freqs_cos.shape != freqs_sin.shape or freqs_cos.dim() != 4:
        raise ValueError("qk_rmsnorm_rope_across_heads: freqs_cos / freqs_sin must both be [1, S, 1, HD]")
    if freqs_cos.shape[0] != 1 or freqs_cos.shape[2] != 1:
        raise ValueError(
            f"qk_rmsnorm_rope_across_heads: freqs must be [1, S, 1, HD], got {tuple(freqs_cos.shape)}"
        )
    HD = freqs_cos.shape[3]
    if HD == 0 or HD % 2 != 0 or N % HD != 0:
        raise ValueError(
            f"qk_rmsnorm_rope_across_heads: the head dim HD = {HD} of the freqs must be even (interleaved RoPE pairs) "
            f"and divide N = {N}"
        )
    if N > MAX_N:
        raise ValueError(
            f"qk_rmsnorm_rope_across_heads: N = {N} channels per q / k is above the {MAX_N} one program holds"
        )
    if not (freqs_cos.is_floating_point() and freqs_sin.is_floating_point()):
        raise ValueError("qk_rmsnorm_rope_across_heads: freqs must be floating point")
    if qkv.shape[0] % freqs_cos.shape[1] != 0:
        raise ValueError(
            f"qk_rmsnorm_rope_across_heads: T={qkv.shape[0]} is not a multiple of S={freqs_cos.shape[1]}"
        )
    if not qkv.is_cuda:
        raise ValueError(f"qk_rmsnorm_rope_across_heads: qkv must be a CUDA tensor, got device {qkv.device}")
    for name, t in (
        ("gamma_q", gamma_q),
        ("gamma_k", gamma_k),
        ("freqs_cos", freqs_cos),
        ("freqs_sin", freqs_sin),
    ):
        if t.device != qkv.device:
            raise ValueError(
                f"qk_rmsnorm_rope_across_heads: {name} must be on qkv's device {qkv.device}, got {t.device}"
            )
