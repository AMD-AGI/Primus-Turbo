###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entries of grouped_gemm_glu/gfx950/fp8_tensorwise_flydsl: checks, then the launchers of ``glu_kernel.py``
unchanged. See ``contract`` in the manifest.

``glu``: the fc1 forward, ``intermediate = (a * a_scale) @ (b[g] * b_scale).T`` per group and
``act = f(gate) * up * probs`` in one launch. ``dglu``: the fc2 dgrad,
``dact = (a * a_scale) @ (b[g] * b_scale)`` per group consumed in registers into ``out`` (the gradient of
``intermediate``) and ``grad_probs``.
"""

import functools

import torch

from .gemm_epilogue_helper import AMAX_PARTIAL_SLOTS, SUPPORTED_ACTIVATIONS
from .glu_kernel import (
    grouped_gemm_fp8_dglu_grad_probs_partial_spec,
    grouped_gemm_fp8_tensorwise_epi_dglu_flydsl_kernel,
    grouped_gemm_fp8_tensorwise_epi_glu_flydsl_kernel,
)

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_OUT = (torch.bfloat16, torch.float16)
MIN_K = 132  # two K steps of 128, the kernels' pipeline being two steps deep, and k a multiple of K_STEP
K_STEP = 4  # main's kernels give wrong sums for a k that is not a multiple of 4 (k = 129, 130, 255, 257, 385 tried)
# The claimed range (manifest shapes); what is outside was not run.
G_MAX, M_MAX, I_MAX, K_MAX = 256, 262144, 16384, 16384


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (9, 5)


def _common(name, a, b, a_scale, b_scale, probs, group_offs, outs, activation, clamp_limit, cap_cu, amax_partial):
    if a.dim() != 2 or b.dim() != 3:
        raise ValueError(f"{name}: a is [m, k] and b [g, ., .], got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"{name}: a and b are float8_e4m3fn or float8_e5m2, got {a.dtype} and {b.dtype}")
    for s, label in ((a_scale, "a_scale"), (b_scale, "b_scale")):
        if s.dtype != torch.float32 or s.numel() != 1:
            raise ValueError(f"{name}: {label} is one float32 value (the dequantizing factor), got {s.dtype} {tuple(s.shape)}")
    m, g = a.shape[0], b.shape[0]
    if probs.dtype != torch.float32 or tuple(probs.shape) != (m,):
        raise ValueError(f"{name}: probs is float32 [{m}], got {probs.dtype} {tuple(probs.shape)}")
    if group_offs.dtype != torch.int64 or tuple(group_offs.shape) != (g + 1,):
        raise ValueError(f"{name}: group_offs is int64 [{g + 1}], got {group_offs.dtype} {tuple(group_offs.shape)}")
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"{name}: activation is one of {SUPPORTED_ACTIVATIONS}, not {activation!r}")
    if clamp_limit is not None and not (isinstance(clamp_limit, (int, float)) and float(clamp_limit) > 0.0):
        raise ValueError(f"{name}: clamp_limit is None or a positive number, not {clamp_limit!r}")
    if not isinstance(cap_cu, int) or isinstance(cap_cu, bool) or cap_cu < 0:
        raise ValueError(f"{name}: cap_cu is an int >= 0 (0: no limit), not {cap_cu!r}")
    tensors = [a, b, a_scale, b_scale, probs, group_offs, *outs]
    if amax_partial is not None:
        if amax_partial.dtype != torch.float32 or tuple(amax_partial.shape) != (AMAX_PARTIAL_SLOTS,):
            raise ValueError(
                f"{name}: amax_partial is None or float32 [{AMAX_PARTIAL_SLOTS}], got "
                f"{amax_partial.dtype} {tuple(amax_partial.shape)}"
            )
        tensors.append(amax_partial)
    cur = torch.cuda.current_device()
    for t in tensors:
        if not t.is_cuda or t.get_device() != cur or not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError(
                f"{name}: every tensor is contiguous, on the current device cuda:{cur} and aligned to 16 bytes"
            )
    if not _is_gfx950(cur):
        raise RuntimeError("grouped_gemm_glu/gfx950/fp8_tensorwise_flydsl runs on gfx950 only")


DGLU_I_STEP = 8  # dglu's epilogue moves 8 columns of 16 bits per access and masks whole runs past i


def _range(name, g, m, i, k):
    if not (1 <= g <= G_MAX and 1 <= m <= M_MAX and 1 <= i <= I_MAX and MIN_K <= k <= K_MAX):
        raise ValueError(
            f"{name}: (g, m, i, k) = {(g, m, i, k)} is outside the claimed range g [1, {G_MAX}], m [1, {M_MAX}], "
            f"i [1, {I_MAX}], k [{MIN_K}, {K_MAX}]"
        )
    if k % K_STEP:
        raise ValueError(f"{name}: k is a multiple of {K_STEP}, got {k}")
    if name == "dglu" and i % DGLU_I_STEP:
        raise ValueError(f"dglu: i is a multiple of {DGLU_I_STEP}, got {i}")


def glu(
    a, a_scale, b, b_scale, probs, group_offs, intermediate, act, *, activation="silu", clamp_limit=None, cap_cu=0,
    amax_partial=None,
):
    """fc1 forward: ``a`` [m, k] FP8, ``b`` [g, 2i, k] FP8 (NT, gate rows then up rows), ``probs`` [m] float32,
    ``group_offs`` int64 [g + 1]; writes ``intermediate`` [m, 2i] and ``act`` [m, i] (bfloat16 or float16, the same),
    and, when given, the abs-max of ``act`` into ``amax_partial`` (float32 [1024], zeroed by the caller: its max)."""
    _common("glu", a, b, a_scale, b_scale, probs, group_offs, (intermediate, act), activation, clamp_limit, cap_cu,
            amax_partial)
    (m, k), (g, n2, k_b) = a.shape, b.shape
    if k_b != k or n2 % 2:
        raise ValueError(f"glu: b is [g, 2i, {k}], got {tuple(b.shape)}")
    i = n2 // 2
    _range("glu", g, m, i, k)
    if intermediate.dtype not in _OUT or act.dtype != intermediate.dtype:
        raise ValueError(f"glu: intermediate and act are both bfloat16 or both float16, got {intermediate.dtype} and {act.dtype}")
    if tuple(intermediate.shape) != (m, n2) or tuple(act.shape) != (m, i):
        raise ValueError(
            f"glu: intermediate is [{m}, {n2}] and act [{m}, {i}], got {tuple(intermediate.shape)} and {tuple(act.shape)}"
        )
    grouped_gemm_fp8_tensorwise_epi_glu_flydsl_kernel(
        a,
        b,
        a_scale,
        b_scale,
        probs,
        group_offs,
        act,
        intermediate,
        trans_b=True,
        activation=activation,
        clamp_limit=clamp_limit,
        out_dtype=intermediate.dtype,
        num_cu=cap_cu or None,
        amax_partial=amax_partial,
    )


def dglu(
    a, a_scale, b, b_scale, probs, group_offs, intermediate, out, grad_probs, *, activation="silu", clamp_limit=None,
    cap_cu=0, amax_partial=None,
):
    """fc2 dgrad: ``a`` [m, k] FP8 (the gradient of fc2's output), ``b`` [g, k, i_pitch] FP8 (NN, fc2's weight; the
    columns past ``i`` of a padded pitch are not read), ``intermediate`` [m, 2i] (what ``glu`` wrote); writes ``out``
    [m, 2i] (the gradient of ``intermediate``, its dtype) and ``grad_probs`` [m] float32, and, when given, the abs-max
    of ``out`` into ``amax_partial``."""
    _common("dglu", a, b, a_scale, b_scale, probs, group_offs, (intermediate, out, grad_probs), activation,
            clamp_limit, cap_cu, amax_partial)
    (m, k), (g, k_b, pitch) = a.shape, b.shape
    if intermediate.dim() != 2 or intermediate.shape[0] != m or intermediate.shape[1] % 2:
        raise ValueError(f"dglu: intermediate is [{m}, 2i], got {tuple(intermediate.shape)}")
    i = intermediate.shape[1] // 2
    if k_b != k or pitch < i:
        raise ValueError(f"dglu: b is [g, {k}, i_pitch >= {i}], got {tuple(b.shape)}")
    _range("dglu", g, m, i, k)
    if intermediate.dtype not in _OUT or out.dtype != intermediate.dtype or tuple(out.shape) != (m, 2 * i):
        raise ValueError(
            f"dglu: intermediate is bfloat16 or float16 and out [{m}, {2 * i}] of its dtype, got "
            f"{intermediate.dtype} and {out.dtype} {tuple(out.shape)}"
        )
    if grad_probs.dtype != torch.float32 or tuple(grad_probs.shape) != (m,):
        raise ValueError(f"dglu: grad_probs is float32 [{m}], got {grad_probs.dtype} {tuple(grad_probs.shape)}")
    spec = grouped_gemm_fp8_dglu_grad_probs_partial_spec(a, b, i_real=i)
    partial = (torch.zeros if spec.needs_zero else torch.empty)(spec.shape, device=a.device, dtype=torch.float32)
    grouped_gemm_fp8_tensorwise_epi_dglu_flydsl_kernel(
        a,
        b,
        a_scale,
        b_scale,
        intermediate,
        group_offs,
        probs,
        out,
        partial,
        trans_b=False,
        activation=activation,
        clamp_limit=clamp_limit,
        num_cu=cap_cu or None,
        i_real=i if i != pitch else None,
        amax_partial=amax_partial,
    )
    torch.sum(partial, dim=0, out=grad_probs)
