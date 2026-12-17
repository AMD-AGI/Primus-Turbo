###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################
"""Tensorwise FP8 Linear GEMM (fwd / dgrad / wgrad) on the dsv4up Gluon kernel (gfx1250).

Used by FP8GemmTensorFunction when PRIMUS_TURBO_TENSORWISE_DSV4UP != 0 and the shapes fit. Per-tensor power-of-two
scales broadcast into dsv4up's E8M0 scale planes (see triton/quantization/quant_tw_dsv4up.py). Same NT formulation
as the block path: fwd Y = X.W^T, dgrad dX = dY.(W^T)^T, wgrad dW = (dY^T).(X^T)^T with beta-1 epilogue into
main_grad.
"""

import os

import torch

_ON = os.environ.get("PRIMUS_TURBO_TENSORWISE_DSV4UP", "1") != "0"
# PRIMUS_TURBO_TW_DELAYED=1: activations / output grads use the previous step's amax of the same tensor (kept on device
# on the weight parameter), so the quant is one pass that also records this step's amax. Weights stay current.
_DELAYED = os.environ.get("PRIMUS_TURBO_TW_DELAYED", "0") == "1"


def quant(x, owner=None, key=None, pad_to=None, nb=None):
    """tw_quant_dual of x, current scaling, or delayed (per (owner, key) amax history) under PRIMUS_TURBO_TW_DELAYED.
    nb: sign-scheme producer signs (scheme2.mxq_nb), see tw_quant_dual."""
    from primus_turbo.triton.quantization.quant_tw_dsv4up import tw_amax, tw_quant_dual

    if not _DELAYED or owner is None:
        return tw_quant_dual(x, pad_to=pad_to, nb=nb)
    st = owner.__dict__.setdefault("_primus_tw_amax", {})
    bufs = st.get(key)
    if bufs is None:  # first use: current amax, then start the history
        prev = tw_amax(x)
        nxt = torch.empty(1, dtype=torch.float32, device=x.device)
        res = tw_quant_dual(x, amax=prev, amax_out=nxt, pad_to=pad_to, nb=nb)
    else:
        prev, nxt = bufs
        res = tw_quant_dual(x, amax=prev, amax_out=nxt, pad_to=pad_to, nb=nb)
    st[key] = (nxt, prev)
    return res


def usable(a, b, trans_a, trans_b, a_dtype, g_dtype) -> bool:
    if not _ON or trans_a or not trans_b or a.dim() != 2 or b.dim() != 2:
        return False
    if a_dtype != torch.float8_e4m3fn or g_dtype != torch.float8_e4m3fn:
        return False
    if a.dtype not in (torch.bfloat16, torch.float16) or b.dtype != a.dtype:
        return False
    from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g

    if not g.enabled():
        return False
    M, K = a.shape
    N = b.shape[0]
    ss = g.shape_supported
    return ss(M, N, K) and ss(M, K, N) and ss(N, K, M)


def gemm_nt(a, b, pa, pb, out_dtype=torch.bfloat16, out=None, accumulate=False):
    from primus_turbo.pytorch.kernels.gemm import gemm_fp8_gluon_gfx1250_impl as g

    return g.gemm_nt(a, b, pa, pb, out_dtype, out=out, accumulate=accumulate)
