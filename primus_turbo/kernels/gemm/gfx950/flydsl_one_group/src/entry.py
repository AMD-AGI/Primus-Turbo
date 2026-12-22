###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dense NT GEMM on the FlyDSL grouped GEMM kernel, launched with a single group.

The device code is not in this Cell: it is the production grouped NT forward kernel
(``primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py``) and the bf16 GEMM tile it is
built from, imported as declared ``legacy_deps``. This file is the launcher: it checks the
operands, describes them as one group of ``m`` rows, and writes into the caller's ``out``.
"""

from collections import OrderedDict

import flydsl.compiler as flyc
import torch

from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel import (
    _ab_ty,
    _compile_grouped_bf16_nt,
    _ptr_only_view,
    build_m_tile_table,
    m_tile_upper_bound,
)

DTYPES = (torch.bfloat16, torch.float16)
MAX_DIM = 16384  # the upper end of every range in the manifest's shapes
K_MULTIPLE = 64  # the K block of the tile: there is no K tail
K_MIN = 128  # and its pipeline needs two K blocks
# The launch configuration grouped_gemm_bf16_nt_flydsl_kernel uses by default.
BLOCK_M, BLOCK_N, GROUP_M, NUM_XCD, XCD_BAND = 256, 256, 4, 8, 32

# Compiled launches, one per (M tile count, n, k, dtype, device), and the M tile tables, one per
# (m, device). Both are derived from the arguments alone; the oldest entries are dropped.
_CACHE_SIZE = 64
_compiled = OrderedDict()
_tile_tables = OrderedDict()


def _cached(cache, key, make):
    value = cache.get(key)
    if value is None:
        value = cache[key] = make()
        if len(cache) > _CACHE_SIZE:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    return value


def _m_tiles(m, upper, device):
    """The (group, first row, row count) table of one group of ``m`` rows."""

    def make():
        offs = torch.tensor([0, m], dtype=torch.int64, device=device)
        return build_m_tile_table(offs[1:] - offs[:-1], offs, BLOCK_M, upper).reshape(-1)

    return _cached(_tile_tables, (m, device), make)


def gemm_nt(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``out[m, n] = a[m, k] @ b[n, k].T`` on torch's current stream. See ``contract`` in the manifest.

    Raises ValueError for operands outside the contract; nothing is written then."""
    for name, t in (("a", a), ("b", b), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.ndim != 2:
            raise ValueError(f"{name} must be a 2-D torch tensor")
        if not t.is_cuda or t.device != a.device:
            raise ValueError(f"{name} must be on the same GPU as a (it is on {t.device})")
        if t.dtype != a.dtype:
            raise ValueError(f"{name} is {t.dtype} but a is {a.dtype}: one dtype for a, b and out")
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if a.dtype not in DTYPES:
        raise ValueError(f"dtype must be bfloat16 or float16, not {a.dtype}")
    (m, k), n = a.shape, b.shape[0]
    if b.shape[1] != k or tuple(out.shape) != (m, n):
        raise ValueError(
            f"shapes must be a [m, k], b [n, k], out [m, n]; got a {tuple(a.shape)}, b {tuple(b.shape)}, "
            f"out {tuple(out.shape)}"
        )
    if not all(1 <= d <= MAX_DIM for d in (m, n)) or not K_MIN <= k <= MAX_DIM:
        raise ValueError(
            f"m and n must be in [1, {MAX_DIM}] and k in [{K_MIN}, {MAX_DIM}]; got m={m}, n={n}, k={k}"
        )
    if k % K_MULTIPLE:
        raise ValueError(f"k must be a multiple of {K_MULTIPLE}, got {k}")

    upper = m_tile_upper_bound(m, BLOCK_M, 1)
    args = (
        _ptr_only_view(a),
        flyc.from_torch_tensor(b.reshape(-1)),
        flyc.from_torch_tensor(out),
        _m_tiles(m, upper, a.device),
        n,
        torch.cuda.current_stream(a.device),
    )

    def compile_launch():
        launch = _compile_grouped_bf16_nt(
            upper,
            n,
            k,
            1,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            GROUP_M=GROUP_M,
            num_xcd=NUM_XCD,
            xcd_band=XCD_BAND,
            cap_cu=0,
            ab_ty=_ab_ty(a.dtype),
            out_fp16=a.dtype == torch.float16,
        )
        return flyc.compile(launch, *args)

    _cached(_compiled, (upper, n, k, a.dtype, a.device), compile_launch)(*args)
