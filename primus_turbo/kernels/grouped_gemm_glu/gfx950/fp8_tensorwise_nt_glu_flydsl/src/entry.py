###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of grouped_gemm_glu/gfx950/fp8_tensorwise_nt_glu_flydsl: checks, then the launcher of ``glu_kernel.py``
unchanged. See ``contract`` in the manifest.

The fc1 forward: ``intermediate = (a * a_scale) @ (b[g] * b_scale).T`` per group and ``act = f(gate) * up * probs``
in one launch.
"""

import functools

import torch

from .gemm_epilogue_helper import AMAX_PARTIAL_SLOTS, SUPPORTED_ACTIVATIONS
from .glu_kernel import grouped_gemm_fp8_tensorwise_epi_glu_flydsl_kernel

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
        raise RuntimeError("grouped_gemm_glu/gfx950/fp8_tensorwise_nt_glu_flydsl runs on gfx950 only")


def _range(name, g, m, i, k):
    if not (1 <= g <= G_MAX and 1 <= m <= M_MAX and 1 <= i <= I_MAX and MIN_K <= k <= K_MAX):
        raise ValueError(
            f"{name}: (g, m, i, k) = {(g, m, i, k)} is outside the claimed range g [1, {G_MAX}], m [1, {M_MAX}], "
            f"i [1, {I_MAX}], k [{MIN_K}, {K_MAX}]"
        )
    if k % K_STEP:
        raise ValueError(f"{name}: k is a multiple of {K_STEP}, got {k}")


def run(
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


