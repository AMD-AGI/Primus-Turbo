###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FP8 tensorwise grouped GEMM's expert wgrad and dgrad as one hipBLASLt GEMM per expert.

Two opt-in paths for the backward of the tensorwise ``grouped_gemm_fp8`` (and of the grouped MLP,
which runs the same ops), each behind its own switch in ``primus_turbo.common.envs``:

- **wgrad** (``PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_WGRAD=1``). ``dW_g = dY_g^T X_g`` contracts
  over each expert's token rows of the row-major FP8 operands the backward already holds (``dY``
  [T, N], ``X`` [T, K]). :func:`grouped_gemm_fp8_wgrad_scaled_mm` copies those FP8 bytes (no
  requantization: same values, same scales) into ``[N, Tp]`` and ``[K, Tp]`` layouts, contiguous
  along the tokens (the contraction), where each expert's rows start at a multiple of ``ALIGN`` and
  the gap is zero, then runs
  ``torch._scaled_mm`` (hipBLASLt, TN) per expert, in ``ROW_CHUNK``-row pieces of the output. The
  zero padding adds nothing, so the result differs from the Triton kernel's only by FP32
  accumulation order. Only the overwriting wgrad (beta=0) takes it; the accumulating one
  (``grouped_gemm_fp8_variable_k_accum_impl``) keeps its backend. Turbo's own hipBLASLt and CK
  variable-K backends decline these inputs (padded pitch).
- **dgrad** (``PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_DGRAD=1``). ``dX_g = dY_g W_g`` reads ``W_g``
  [Np, Kp] N-major; :func:`grouped_gemm_fp8_dgrad_scaled_mm` runs one ``torch._scaled_mm`` per
  expert on a transposed copy ``W^T`` [G, n_out, Np] of the FP8 weight (same bytes, same scale). The
  copy is kept on the weight tensor (:func:`transposed_weight`), so several micro-batches that share
  one quantized weight make it once. Only the shapes in ``DGRAD_SHAPES`` take it, where it was
  measured faster than the Triton kernel; the result differs by FP32 accumulation order.

Both read the group sizes on the host (one synchronization per call). They run only when the backend is
left to the default: an explicit backend (``GlobalBackendManager`` or ``PRIMUS_TURBO_GROUPED_GEMM_BACKEND``)
or auto-tuning keeps the dispatcher's choice, as does CUDA-graph capture. A call they take is recorded in
the dispatch report as HIPBLASLT, chosen by the user. They were measured on gfx942 (MI325X) at the
GPT-OSS-20B expert shapes; on other architectures they are untested for speed.
"""

from __future__ import annotations

import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import BackendChoice, GlobalBackendManager
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.triton.grouped_gemm.grouped_gemm_fp8_transpose_kernel import (
    grouped_transpose_fp8,
)

# Each expert's rows start at a multiple of this in the transposed wgrad operands.
ALIGN = 128
# Output rows per wgrad hipBLASLt call; a larger output is split into pieces of this many rows.
ROW_CHUNK = 2880
# The transpose kernel unrolls over the experts; more than this keeps the default backend.
MAX_GROUPS = 64
# torch._scaled_mm (hipBLASLt FP8) needs the output dimensions to be multiples of this.
SCALED_MM_ALIGN = 16
# (contraction pitch, output columns) of the dgrad calls that run on hipBLASLt: GPT-OSS-20B's fc1
# dgrad, 0.93 of the Triton kernel's time on one MI325X (0.95 with the weight copy shared by five
# micro-batches). Its fc2 dgrad (2944, 2880) measured 0.94-0.96 and stays on Triton.
DGRAD_SHAPES = {(5760, 2880)}

# Operand dtype pairs torch._scaled_mm takes: both of one FP8 family (OCP or fnuz), not both E5M2.
_SCALED_MM_PAIRS = {
    (x, y)
    for e4m3, e5m2 in (
        (torch.float8_e4m3fn, torch.float8_e5m2),
        (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz),
    )
    for x, y in ((e4m3, e4m3), (e4m3, e5m2), (e5m2, e4m3))
}
_OUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_WT_ATTR = "_primus_turbo_scaled_mm_wt"


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def backend_left_to_default(
    default_backend_choice: BackendChoice, user_backend_choice: BackendChoice | None
) -> bool:
    """Whether the dispatcher would run its default backend: no backend set in code or the environment,
    and no auto-tuning. Only then do the paths here take a call."""
    if user_backend_choice is not None and (
        user_backend_choice.backend is not None or user_backend_choice.auto_tune
    ):
        return False
    return not (default_backend_choice.auto_tune or GlobalBackendManager.auto_tune_enabled())


def _fp8_tensorwise(a, b, a_scales, b_scales, granularity, out_dtype) -> bool:
    return (
        ScalingGranularity(granularity) == ScalingGranularity.TENSORWISE
        and (a.dtype, b.dtype) in _SCALED_MM_PAIRS
        and a_scales.numel() == 1
        and b_scales.numel() == 1
        and a_scales.dtype == torch.float32
        and b_scales.dtype == torch.float32
        and out_dtype in _OUT_DTYPES
    )


def wgrad_dims(a, b, m_real, n_real) -> tuple[int, int]:
    """Output rows and columns of a ``trans_c`` variable-K call: ``out[g] = b_g^T a_g``."""
    return (b.shape[1] if m_real is None else m_real), (a.shape[1] if n_real is None else n_real)


def dgrad_width(b, n_real) -> int:
    """Output columns of an NN grouped call on ``b`` [G, Np, Kp]."""
    return b.shape[-1] if n_real is None else n_real


def takes_wgrad(
    a, b, a_scales, b_scales, group_lens, trans_a, trans_b, trans_c, out_dtype, granularity, m_real, n_real
) -> bool:
    """Whether a variable-K call is a tensorwise wgrad this path runs (the switch is on, no capture)."""
    if not envs.PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_WGRAD:
        return False
    if not (trans_a and not trans_b and trans_c and a.dim() == 2 and b.dim() == 2):
        return False
    rows, cols = wgrad_dims(a, b, m_real, n_real)
    return (
        _fp8_tensorwise(a, b, a_scales, b_scales, granularity, out_dtype)
        and a.stride(1) == 1
        and b.stride(1) == 1
        and a.device == b.device
        and rows <= b.shape[1]
        and cols <= a.shape[1]
        and rows % SCALED_MM_ALIGN == 0
        and cols % SCALED_MM_ALIGN == 0
        and 0 < group_lens.numel() <= MAX_GROUPS
        and not _capturing()
    )


def takes_dgrad(
    a,
    b,
    a_scales,
    b_scales,
    group_lens,
    trans_a,
    trans_b,
    out_dtype,
    granularity,
    n_real,
    group_offs_out,
    b_k_blocked,
) -> bool:
    """Whether an NN grouped call is a tensorwise dgrad at a shape this path runs (the switch is on, no
    capture)."""
    if not envs.PRIMUS_TURBO_GROUPED_GEMM_FP8_HIPBLASLT_DGRAD:
        return False
    if trans_a or trans_b or a.dim() != 2 or b.dim() != 3 or group_offs_out is not None or b_k_blocked:
        return False
    n_out = dgrad_width(b, n_real)
    return (
        (a.shape[1], n_out) in DGRAD_SHAPES
        and _fp8_tensorwise(a, b, a_scales, b_scales, granularity, out_dtype)
        and a.stride(1) == 1
        and a.device == b.device
        and b.shape[1] == a.shape[1]
        and n_out <= b.shape[-1]
        and group_lens.numel() == b.shape[0] <= MAX_GROUPS
        and not _capturing()
    )


def host_group_lens(group_lens: torch.Tensor, group_offs: torch.Tensor) -> list[int] | None:
    """The group sizes on the host (one synchronization), or None unless the groups are packed: the
    offsets start at 0 and each one is the previous plus the group's size. The paths here index rows
    by the sizes; packed groups are what the tensorwise ops produce."""
    G = group_lens.numel()
    if group_offs.numel() != G + 1:
        return None
    values = torch.cat([group_lens.reshape(-1).long(), group_offs.reshape(-1).long()]).tolist()
    lens, offs = values[:G], values[G:]
    if offs[0] != 0 or any(n < 0 or offs[g + 1] - offs[g] != n for g, n in enumerate(lens)):
        return None
    return lens


def padded_offsets(lens: list[int], align: int = ALIGN) -> list[int]:
    """Host list of the groups' padded starts (G + 1 entries)."""
    poffs = [0]
    for n in lens:
        poffs.append(poffs[-1] + (n + align - 1) // align * align)
    return poffs


def grouped_gemm_fp8_wgrad_scaled_mm(
    go: torch.Tensor,
    a: torch.Tensor,
    go_scale_inv: torch.Tensor,
    a_scale_inv: torch.Tensor,
    lens: list[int],
    group_offs: torch.Tensor,
    n_out: int,
    k_out: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """``out[g] = (go_g^T a_g) * go_scale_inv * a_scale_inv``, shape [G, n_out, k_out].

    ``go`` [T, >=n_out] and ``a`` [T, >=k_out] are row-major FP8 with tensorwise scales; ``lens`` are
    the packed group sizes on the host (:func:`host_group_lens`) and ``group_offs`` their offsets on
    the device. Extra memory while it runs: (n_out + k_out) bytes per token row, each group's rows
    rounded up to ``ALIGN``.
    """
    G = len(lens)
    poffs = padded_offsets(lens)
    Tp = poffs[-1]
    out = torch.empty(G, n_out, k_out, device=go.device, dtype=out_dtype)
    if Tp == 0:
        return out.zero_()
    poffs_dev = torch.tensor(poffs, device=go.device, dtype=torch.int64)
    go_t = grouped_transpose_fp8(go, group_offs, poffs_dev, Tp, n_out)
    a_t = grouped_transpose_fp8(a, group_offs, poffs_dev, Tp, k_out)
    chunk = ROW_CHUNK or n_out
    for g in range(G):
        if lens[g] == 0:
            out[g].zero_()
            continue
        s, e = poffs[g], poffs[g + 1]
        b_g = a_t[:, s:e].t()
        for r in range(0, n_out, chunk):
            torch._scaled_mm(
                go_t[r : r + chunk, s:e],
                b_g,
                scale_a=go_scale_inv,
                scale_b=a_scale_inv,
                out_dtype=out_dtype,
                out=out[g, r : r + chunk],
            )
    return out


def transposed_weight(b: torch.Tensor, n_out: int) -> torch.Tensor:
    """``b`` [G, Np, >=n_out] -> contiguous [G, n_out, Np], kept on ``b`` while ``b`` is unchanged.

    The copy lives as an attribute of the tensor object, so it goes when the weight goes: one copy per
    live FP8 weight (G * n_out * Np bytes), and a weight quantized again into a new tensor (even at the
    same address) never sees an old copy. A weight quantized inside the op, from a BF16 weight, is a new
    tensor at every call and gets a new copy each time; the reuse is for a caller that quantizes once and
    passes the same FP8 weight to several micro-batches. The copy is made again when ``b``'s address,
    layout or version changes. A caller that rewrites an FP8 weight in place in a way PyTorch's version
    counter does not see (a collective, a raw pointer write, a write through ``.data``) must bump its
    version (``torch.autograd.graph.increment_version``), as for any cached derivative of a tensor.
    Inference tensors have no version counter: their copy is made at every call and not kept.
    """
    if b.is_inference():
        return b[:, :, :n_out].transpose(1, 2).contiguous()
    key = (b.data_ptr(), tuple(b.shape), tuple(b.stride()), b._version, n_out)
    hit = getattr(b, _WT_ATTR, None)
    if hit is not None and hit[0] == key:
        return hit[1]
    wt = b[:, :, :n_out].transpose(1, 2).contiguous()
    setattr(b, _WT_ATTR, (key, wt))
    return wt


def grouped_gemm_fp8_dgrad_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale_inv: torch.Tensor,
    b_scale_inv: torch.Tensor,
    lens: list[int],
    n_out: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """``out[rows_g] = (a[rows_g] @ b[g][:, :n_out]) * a_scale_inv * b_scale_inv``, [a.shape[0], n_out].

    ``a`` [T, Np] and ``b`` [G, Np, Kp] are row-major FP8 with tensorwise scales; ``lens`` are the
    packed group sizes on the host. Rows past the last group are zero, as ``grouped_gemm_fp8_impl``'s
    tail pass leaves them for the default backend. Extra memory: the transposed weight, G * n_out * Np
    bytes, while ``b`` lives (:func:`transposed_weight`).
    """
    wt = transposed_weight(b, n_out)
    out = torch.empty(a.shape[0], n_out, device=a.device, dtype=out_dtype)
    s = 0
    for g, n in enumerate(lens):
        if n:
            torch._scaled_mm(
                a[s : s + n],
                wt[g].t(),
                scale_a=a_scale_inv,
                scale_b=b_scale_inv,
                out_dtype=out_dtype,
                out=out[s : s + n],
            )
        s += n
    if s < a.shape[0]:
        out[s:].zero_()
    return out
