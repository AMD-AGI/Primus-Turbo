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

"""The entries of grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl: checks, configuration, compilation and launch. See
``contract`` in the manifest."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .config import pick_config, refusal
from .kernel import _launch_grouped_bf16_variable_k
from .tables import expert_table

MAX_DIM = 1 << 24
MAX_G = 512

_COMPILED: dict = {}  # constexprs, the GPU last -> compiled launcher


@functools.lru_cache(maxsize=None)
def _is_gfx1250(device_index: int) -> bool:
    return tuple(torch.cuda.get_device_capability(device_index)) == (12, 5)


def _index_ok(t: torch.Tensor, count: int) -> bool:
    return t.dtype == torch.int64 and tuple(t.shape) == (count,) and t.is_contiguous()


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t``, or a copy that starts at a multiple of 16 bytes."""
    return t.clone() if t.data_ptr() % 16 else t


def _as_ptr(t: torch.Tensor):
    return flyc.from_c_void_p(fx.Int8, t.data_ptr(), assumed_align=16)


@functools.lru_cache(maxsize=4096)
def _constexprs(
    m: int, n: int, k: int, g: int, fp16: bool, accumulate: int, out_f32: bool, device: int
) -> tuple:
    cfg = pick_config(m, n, max(1, k // g), g, accumulate, out_f32)
    return (
        g,
        -(-m // cfg.tile_m),
        -(-n // cfg.tile_n),
        m * n,
        cfg.tile_m,
        cfg.tile_n,
        cfg.tile_k,
        cfg.num_buffers,
        int(fp16),
        cfg.num_xcd,
        cfg.xcd_band,
        cfg.wmma_b2b,
        cfg.split_bar,
        cfg.persist,
        cfg.epi_chunk,
        cfg.lds_cosched,
        cfg.mc_m,
        cfg.mc_n,
        cfg.head_pipe,
        cfg.vk_seam,
        cfg.vk_stagger,
        cfg.accum,
        cfg.accum_c16,
        cfg.xcd_band_skew,
        cfg.skew_lpt,
        device,
    )


@functools.lru_cache(maxsize=4096)
def _refusal(m: int, n: int, k: int, g: int, accumulate: bool) -> str | None:
    if not 1 <= g <= MAX_G or not 0 <= k <= MAX_DIM or not 1 <= m <= MAX_DIM:
        return f"1 to {MAX_G} groups, m and k up to {MAX_DIM}, got g={g}, m={m}, k={k}"
    if not 1 <= n < 1 << 21:  # (the epilogue's buffer resource spans 256 rows of out in 32-bit bytes)
        return f"n is 1 to {(1 << 21) - 1}, got {n}"
    return refusal(m, n, accumulate)


def takes(m: int, n: int, k: int, g: int, accumulate: bool = False) -> bool:
    """Whether the kernel runs this shape."""
    return _refusal(m, n, k, g, accumulate) is None


def grouped_gemm_variable_k(
    a: torch.Tensor,
    b: torch.Tensor,
    group_offs: torch.Tensor,
    group_lens: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``out[g] = a[rows of g].T @ b[rows of g]``, ``out`` in the dtype of a and b."""
    grouped_gemm_variable_k_into(a, b, group_offs, group_lens, out)


def grouped_gemm_variable_k_into(
    a: torch.Tensor,
    b: torch.Tensor,
    group_offs: torch.Tensor,
    group_lens: torch.Tensor | None,
    out: torch.Tensor,
    accumulate: int = 0,
) -> None:
    """``out[g] (+)= a[rows of g].T @ b[rows of g]`` in bf16 or fp16 (fp32 accumulation) on torch's current stream.

    ``accumulate`` 1 adds to ``out``, which has the dtype of a and b or fp32; 2 stores the fp32 sums into an fp32 ``out``
    without reading it: what 1 leaves in a zeroed one. ``group_lens`` None: the groups have no padding rows."""
    if a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[0]:
        raise ValueError(f"a is [k, m] and b [k, n], got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.dtype not in (torch.bfloat16, torch.float16) or b.dtype != a.dtype:
        raise ValueError(f"a and b are bfloat16 or float16, got {a.dtype} and {b.dtype}")
    if accumulate not in (0, 1, 2):
        raise ValueError(f"accumulate is 0, 1 or 2, got {accumulate}")
    accumulate = int(accumulate)
    dtypes = ((a.dtype,), (a.dtype, torch.float32), (torch.float32,))[accumulate]
    if out.dtype not in dtypes:
        raise ValueError(
            f"out is {' or '.join(map(str, dtypes))} for accumulate={accumulate}, got {out.dtype}"
        )
    (k, m), n, g = a.shape, b.shape[1], group_offs.numel() - 1
    if tuple(out.shape) != (g, m, n) or out.data_ptr() % 16:
        raise ValueError(f"out is a 16-byte aligned [{g}, {m}, {n}], got {tuple(out.shape)}")
    if not (a.is_contiguous() and b.is_contiguous() and out.is_contiguous()):
        raise ValueError("a, b and out are contiguous")
    if not _index_ok(group_offs, g + 1) or not (group_lens is None or _index_ok(group_lens, g)):
        raise ValueError(f"group_offs is a contiguous int64 [{g + 1}] and group_lens [{g}]")
    why = _refusal(m, n, k, g, bool(accumulate))
    if why:
        raise ValueError(why)
    if not out.is_cuda or any(
        t is not None and t.device != out.device for t in (a, b, group_offs, group_lens)
    ):
        raise ValueError("a, b, group_offs, group_lens and out are on one GPU")
    index = out.device.index
    if not _is_gfx1250(index):
        raise RuntimeError("grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl runs on gfx1250 only")
    if k == 0:
        if accumulate != 1:
            out.zero_()
        return
    if torch.cuda.current_device() == index:
        _launch(a, b, group_offs, group_lens, out, m, n, k, g, accumulate, index)
    else:  # the launch is on the calling thread's current device
        with torch.cuda.device(index):
            _launch(a, b, group_offs, group_lens, out, m, n, k, g, accumulate, index)


def _launch(a, b, group_offs, group_lens, out, m, n, k, g, accumulate, index) -> None:
    fp16, out_f32 = a.dtype == torch.float16, out.dtype == torch.float32
    const = _constexprs(m, n, k, g, fp16, accumulate, out_f32, index)
    a, b = _aligned(a), _aligned(b)
    table = expert_table(group_offs, group_lens, index)
    args = (_as_ptr(out), _as_ptr(a), _as_ptr(b), _as_ptr(table), torch.cuda.current_stream(), m, n, *const)
    fn = _COMPILED.get(const)
    if fn is not None:
        fn(*args)
        return
    # Compiles and runs this call (None: compile only). A second call here would accumulate twice.
    fn = flyc.compile(_launch_grouped_bf16_variable_k, *args)
    if fn is not None:
        _COMPILED[const] = fn
