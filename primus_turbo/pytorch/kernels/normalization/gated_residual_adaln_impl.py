###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Custom ops of the DiT gated residual + adaLN modulation (``gated_residual_adaln``): per stream
``x1 = x + g * a`` and ``y = LN(x1) * (1 + s) + h``, both streams in one launch.

Both passes are FlyDSL kernels (gfx950); a Triton kernel adds the backward's per-workgroup partial
sums of the shift, scale and gate gradients per sample.

With the out-projections' biases (``bias_img`` / ``bias_txt``, BF16 ``[C]``) the attention outputs ``a``
are taken without their bias: the forward adds it (rounded to BF16 as a separate add rounds it) and the
backward returns the biases' gradients ``sum(da)`` over each stream's rows as a sixth output.
"""

from typing import Optional, Tuple

import torch
import triton

from primus_turbo.flydsl.normalization.gated_residual_adaln_kernel import (
    BWD_ROWS,
    N_SUMS,
    flydsl_gated_residual_adaln_bwd,
    flydsl_gated_residual_adaln_fwd,
    gated_residual_adaln_supported,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.triton.reduce.colsum_kernel import sample_colsum_kernel


def _require_gfx950():
    if not is_gfx950():
        raise RuntimeError("gated_residual_adaln: its FlyDSL kernels are built for gfx950")


def gated_residual_adaln_shape_error(
    x_img, a_img, g_img, s_img, h_img, x_txt, a_txt, g_txt, s_txt, h_txt, bias_img=None, bias_txt=None
) -> Optional[str]:
    """Why ``gated_residual_adaln`` cannot take these operands, or None.

    The limits come from the FlyDSL kernels' tiling and apply on every arch, so a call is accepted or
    rejected the same way everywhere: BF16 CUDA ``[B, S_*, C]`` streams with the same B and C, each
    sequence length a multiple of 32 (a backward workgroup's 32 rows lie in one sample), C a multiple of
    1536 (three waves of 64 lanes x 8 values per row), and ``[B, C]`` modulation vectors with unit column
    stride and one row stride (chunks of one modulation GEMM output). With biases (both or neither) each is
    a BF16 ``[C]`` CUDA vector. A caller with other shapes keeps its unfused path.
    """
    vectors = (g_img, s_img, h_img, g_txt, s_txt, h_txt)
    for name, a, x in (("a_img", a_img, x_img), ("a_txt", a_txt, x_txt)):
        if a.shape != x.shape or a.dtype != x.dtype or a.device != x.device:
            return f"{name} must match its stream's x, got {a.dtype} {tuple(a.shape)} for {x.dtype} {tuple(x.shape)}"
    if not gated_residual_adaln_supported(x_img, x_txt, vectors):
        return (
            "needs BF16 CUDA [B, S, C] streams with sequence lengths that are multiples of 32 and C a "
            "multiple of 1536, and [B, C] modulation vectors with unit column stride and one row stride; "
            f"got x_img {x_img.dtype} {tuple(x_img.shape)}, x_txt {x_txt.dtype} {tuple(x_txt.shape)}, vectors "
            + ", ".join(f"{tuple(v.shape)}/{v.stride()}" for v in vectors)
        )
    if (bias_img is None) != (bias_txt is None):
        return "bias_img and bias_txt must be given together"
    if bias_img is not None:
        c = x_img.shape[-1]
        for name, b in (("bias_img", bias_img), ("bias_txt", bias_txt)):
            if b.dtype != x_img.dtype or b.device != x_img.device or b.shape != (c,):
                return f"{name} must be a {x_img.dtype} [C] vector on the streams' device, got {b.dtype} {tuple(b.shape)}"
    return None


@torch.library.custom_op("primus_turbo::gated_residual_adaln_fwd_impl", mutates_args=(), device_types="cuda")
def gated_residual_adaln_fwd_impl(
    x_img: torch.Tensor,
    a_img: torch.Tensor,
    g_img: torch.Tensor,
    s_img: torch.Tensor,
    h_img: torch.Tensor,
    x_txt: torch.Tensor,
    a_txt: torch.Tensor,
    g_txt: torch.Tensor,
    s_txt: torch.Tensor,
    h_txt: torch.Tensor,
    eps: float,
    bias_img: Optional[torch.Tensor] = None,
    bias_txt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per stream ``x1 = x + g[:, None] * a`` and ``layer_norm(x1) * (1 + s[:, None]) + h[:, None]``, as
    ``(x1_img, y_img, x1_txt, y_txt, FP32 [rows, 2] row mean and rstd)``; the statistics are for the
    backward. With the biases ``a`` stands for ``a + bias``, rounded to BF16."""
    _require_gfx950()
    return flydsl_gated_residual_adaln_fwd(
        x_img, a_img, g_img, s_img, h_img, x_txt, a_txt, g_txt, s_txt, h_txt, eps, bias_img, bias_txt
    )


@gated_residual_adaln_fwd_impl.register_fake
def _gated_residual_adaln_fwd_impl_fake(
    x_img: torch.Tensor,
    a_img: torch.Tensor,
    g_img: torch.Tensor,
    s_img: torch.Tensor,
    h_img: torch.Tensor,
    x_txt: torch.Tensor,
    a_txt: torch.Tensor,
    g_txt: torch.Tensor,
    s_txt: torch.Tensor,
    h_txt: torch.Tensor,
    eps: float,
    bias_img: Optional[torch.Tensor] = None,
    bias_txt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_rows = x_img.shape[0] * (x_img.shape[1] + x_txt.shape[1])
    return (
        x_img.new_empty(x_img.shape),
        x_img.new_empty(x_img.shape),
        x_txt.new_empty(x_txt.shape),
        x_txt.new_empty(x_txt.shape),
        x_img.new_empty((n_rows, 2), dtype=torch.float32),
    )


@torch.library.custom_op("primus_turbo::gated_residual_adaln_bwd_impl", mutates_args=(), device_types="cuda")
def gated_residual_adaln_bwd_impl(
    gy_img: torch.Tensor,
    gx_img: torch.Tensor,
    x_img: torch.Tensor,
    a_img: torch.Tensor,
    g_img: torch.Tensor,
    s_img: torch.Tensor,
    gy_txt: torch.Tensor,
    gx_txt: torch.Tensor,
    x_txt: torch.Tensor,
    a_txt: torch.Tensor,
    g_txt: torch.Tensor,
    s_txt: torch.Tensor,
    stats: torch.Tensor,
    bias_img: Optional[torch.Tensor] = None,
    bias_txt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(gradients of x_img, a_img, x_txt, a_txt, [2B, 3, C] shift, scale and gate gradients, image
    samples first, and the biases' gradients [2, C], image first, ``[0, C]`` without biases)`` for the
    gradients ``gy`` of the LayerNorm outputs and ``gx`` of ``x1``. With the biases ``a`` is the
    forward's, without them."""
    _require_gfx950()
    dx_img, da_img, dx_txt, da_txt, part, pbias = flydsl_gated_residual_adaln_bwd(
        gy_img,
        gx_img,
        x_img,
        a_img,
        g_img,
        s_img,
        gy_txt,
        gx_txt,
        x_txt,
        a_txt,
        g_txt,
        s_txt,
        stats,
        bias_img,
        bias_txt,
    )
    batch, n_img, c = x_img.shape
    n_txt = x_txt.shape[1]
    n_cols = N_SUMS * c
    vec = torch.empty((2 * batch, N_SUMS, c), device=x_img.device, dtype=g_img.dtype)
    # The partials of a sample's rows are consecutive within its stream, image samples first.
    if n_img == n_txt:
        launches = ((part, vec, 2 * batch, n_img // BWD_ROWS),)
    else:
        n_img_parts = batch * n_img // BWD_ROWS
        launches = (
            (part[:n_img_parts], vec[:batch], batch, n_img // BWD_ROWS),
            (part[n_img_parts:], vec[batch:], batch, n_txt // BWD_ROWS),
        )
    for src, out, n_samples, parts_per_sample in launches:
        sample_colsum_kernel[(n_samples, triton.cdiv(n_cols, 256))](
            src, out, parts_per_sample, n_cols, BLOCK_P=8, BLOCK_C=256, num_warps=4
        )
    dbias = x_img.new_empty((0, c))
    if pbias is not None:
        # The bias gradient is the column sum over all of a stream's workgroup partials: a "sample" of its own.
        dbias = bias_img.new_empty((2, c))
        n_img_parts = batch * n_img // BWD_ROWS
        n_txt_parts = batch * n_txt // BWD_ROWS
        bias_launches = (
            ((pbias, dbias, 2, n_img_parts),)
            if n_img_parts == n_txt_parts
            else (
                (pbias[:n_img_parts], dbias[:1], 1, n_img_parts),
                (pbias[n_img_parts:], dbias[1:], 1, n_txt_parts),
            )
        )
        for src, out, n_streams, parts in bias_launches:
            sample_colsum_kernel[(n_streams, triton.cdiv(c, 64))](
                src, out, parts, c, BLOCK_P=16, BLOCK_C=64, num_warps=2
            )
    return dx_img, da_img, dx_txt, da_txt, vec, dbias


@gated_residual_adaln_bwd_impl.register_fake
def _gated_residual_adaln_bwd_impl_fake(
    gy_img: torch.Tensor,
    gx_img: torch.Tensor,
    x_img: torch.Tensor,
    a_img: torch.Tensor,
    g_img: torch.Tensor,
    s_img: torch.Tensor,
    gy_txt: torch.Tensor,
    gx_txt: torch.Tensor,
    x_txt: torch.Tensor,
    a_txt: torch.Tensor,
    g_txt: torch.Tensor,
    s_txt: torch.Tensor,
    stats: torch.Tensor,
    bias_img: Optional[torch.Tensor] = None,
    bias_txt: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        x_img.new_empty(x_img.shape),
        x_img.new_empty(x_img.shape),
        x_txt.new_empty(x_txt.shape),
        x_txt.new_empty(x_txt.shape),
        g_img.new_empty((2 * x_img.shape[0], N_SUMS, x_img.shape[2])),
        x_img.new_empty((0 if bias_img is None else 2, x_img.shape[2])),
    )
