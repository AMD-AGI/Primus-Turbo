###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""``gemm_nt``, the entry of gemm/gfx1250/bf16_nt_tdm_flydsl: checks, configuration, compilation and launch. See
``contract`` in the manifest."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .kernel import (
    EB,
    K_TILE_MIN,
    N_ALIGN,
    NUM_BUFFERS,
    _launch_gemm_bf16_nt,
    resolve_lds_cosched,
)

TILE_M, TILE_N = 256, 256
M_WARP, N_WARP = 4, 2
GROUP_M = 16
ISSUE_FIRST = 1
LDS_COSCHED = resolve_lds_cosched(-1, ISSUE_FIRST, TILE_M, TILE_N, M_WARP, N_WARP)
MAX_DIM = 1 << 24

_COMPILED: dict = {}  # (the GPU, the constexprs) -> compiled launcher


@functools.lru_cache(maxsize=None)
def _is_gfx1250(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (12, 5)


def _tile_k(K: int) -> int:
    return 128 if K % 128 == 0 and K // 128 >= NUM_BUFFERS else K_TILE_MIN


def _refusal(a: torch.Tensor, b: torch.Tensor) -> str:
    """Why the operands are outside the contract, or an empty string."""
    if a.dim() != 2 or b.dim() != 2 or b.shape[1] != a.shape[1]:
        return f"a is [m, k] and b [n, k], got {tuple(a.shape)} and {tuple(b.shape)}"
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return f"a and b are bfloat16, got {a.dtype} and {b.dtype}"
    (M, K), N = a.shape, b.shape[0]
    # (n: the epilogue's buffer resource spans TILE_M rows of out in 32-bit bytes)
    if not 1 <= M <= MAX_DIM or not 1 <= N or TILE_M * N * EB >= 2**31 or N % N_ALIGN:
        return (
            f"m is 1 to {MAX_DIM}, n a multiple of {N_ALIGN} below {2**31 // (TILE_M * EB)}, got m={M}, n={N}"
        )
    if K % K_TILE_MIN or not NUM_BUFFERS * K_TILE_MIN <= K <= MAX_DIM:
        return f"k is a multiple of {K_TILE_MIN}, {NUM_BUFFERS * K_TILE_MIN} to {MAX_DIM}, got {K}"
    if not a.is_contiguous() or not b.is_contiguous():
        return "a and b are contiguous"
    return ""


def takes(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether the kernel runs on these operands as they are (the device is not checked)."""
    return not _refusal(a, b) and a.data_ptr() % 16 == 0 and b.data_ptr() % 16 == 0


def _as_ptr(t: torch.Tensor):
    return flyc.from_c_void_p(fx.Int8, t.data_ptr(), assumed_align=16)


def gemm_nt(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``out[m, n] = a[m, k] @ b[n, k].T`` in bf16 (fp32 accumulation) on torch's current stream."""
    why = _refusal(a, b)
    if why:
        raise ValueError(why)
    (M, K), N = a.shape, b.shape[0]
    if out.shape != (M, N) or out.dtype != a.dtype or not out.is_contiguous() or out.data_ptr() % 16:
        raise ValueError(
            f"out is a contiguous, 16-byte aligned bfloat16 [{M}, {N}], got {out.dtype} {tuple(out.shape)}"
        )
    if not a.is_cuda or b.device != a.device or out.device != a.device:
        raise ValueError(f"a, b and out are on one GPU, got {a.device}, {b.device} and {out.device}")
    index = a.device.index
    if not _is_gfx1250(index):
        raise RuntimeError(
            "gemm/gfx1250/bf16_nt_tdm_flydsl runs on gfx1250 only (wave32, WMMA, the TDM engine)"
        )
    if a.data_ptr() % 16:
        a = a.clone()
    if b.data_ptr() % 16:
        b = b.clone()
    if torch.cuda.current_device() == index:
        _launch(a, b, out, M, N, K, index)
    else:  # the launch is on the calling thread's current device
        with torch.cuda.device(index):
            _launch(a, b, out, M, N, K, index)


def _launch(a, b, out, M, N, K, index) -> None:
    const = (
        (M + TILE_M - 1) // TILE_M,
        N,
        K,
        TILE_M,
        TILE_N,
        _tile_k(K),
        M_WARP,
        N_WARP,
        GROUP_M,
        ISSUE_FIRST,
        LDS_COSCHED,
        index,
    )
    args = (_as_ptr(out), _as_ptr(a), _as_ptr(b), torch.cuda.current_stream(), M, *const)
    fn = _COMPILED.get(const)
    if fn is None:
        # flyc.compile runs the launch itself (and returns None under FlyDSL's COMPILE_ONLY)
        fn = flyc.compile(_launch_gemm_bf16_nt, *args)
        if fn is not None:
            _COMPILED[const] = fn
    else:
        fn(*args)
