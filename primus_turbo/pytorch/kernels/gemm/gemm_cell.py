###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""GEMM through Kernel Cells: the opt-in ``CELL`` backend of the bf16 / fp16 / fp32 GEMM.

Off unless the user asks for it twice: pins the backend (``PRIMUS_TURBO_GEMM_BACKEND="BF16:CELL"``,
or ``GlobalBackendManager.set_gemm_backend(BackendType.CELL, PrecisionType.BF16_FP16_FP32)``) and names the Cells to use, in the
order to try them (``PRIMUS_TURBO_GEMM_CELLS="gemm/gfx950/bf16_nt_zero_hipkittens,gemm/gfx950/general_hipblaslt"``,
or ``set_gemm_cells([...])``). Without the pin this backend handles nothing, so it is never the
default, a fallback or an auto-tune candidate, and the dispatcher behaves as it did without it.

For one call, the Cells that declare the call's layout and precision and whose ``shapes`` cover
it are tried in the given order. A Cell that refuses the call (``ValueError``: outside its
contract, nothing written) passes it to the next. When none takes it the call raises: it is
never sent to a backend that is not a Cell. The order is the user's; nothing here ranks Cells.

Not done through Cells: accumulation into ``out`` (the fused weight-gradient pattern), which
this backend reports as unsupported.
"""

import functools
from typing import Iterable, Optional, Tuple

import torch

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    KernelBackend,
    PrecisionType,
)

__all__ = ["GEMMCellBackend", "gemm_cells", "set_gemm_cells"]

_PRECISION = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
_LAYOUT = {(False, True): "NT", (False, False): "NN", (True, False): "TN"}
_cells: Optional[Tuple[str, ...]] = None


def set_gemm_cells(kernel_ids: Optional[Iterable[str]]) -> None:
    """Name the GEMM Cells the ``CELL`` backend uses, in the order to try them; ``None`` returns
    to ``PRIMUS_TURBO_GEMM_CELLS``."""
    global _cells
    _cells = None if kernel_ids is None else tuple(kernel_ids)
    _candidates.cache_clear()


def gemm_cells() -> Tuple[str, ...]:
    """The kernel IDs in force: those set in code, else ``PRIMUS_TURBO_GEMM_CELLS``."""
    if _cells is not None:
        return _cells
    value = envs.PRIMUS_TURBO_GEMM_CELLS
    return tuple(item.strip() for item in value.split(",") if item.strip()) if value else ()


@functools.lru_cache(maxsize=None)
def _cell(kernel_id: str):
    from primus_turbo import kernels

    cell = kernels.by_id(kernel_id)
    if cell.operator != "gemm":
        raise ValueError(f"{kernel_id} is a Cell of {cell.operator}, not of gemm")
    return cell


@functools.lru_cache(maxsize=None)
def _entry(kernel_id: str, layout: str):
    from primus_turbo import kernels

    cell = _cell(kernel_id)
    return kernels.entry(cell, layout.lower() if len(cell.layouts) > 1 else None)


@functools.lru_cache(maxsize=4096)
def _candidates(cells: Tuple[str, ...], layout: str, precision: str, m: int, n: int, k: int):
    """The kernel IDs among ``cells`` that declare the layout and precision and cover the shape."""
    shape = {"m": m, "n": n, "k": k}
    return tuple(
        kernel_id
        for kernel_id in cells
        if layout in _cell(kernel_id).layouts
        and precision in _cell(kernel_id).precisions
        and _cell(kernel_id).covers(shape)
    )


def _request(a, trans_a, b, trans_b, trans_c):
    """``(a, b, layout, m, n, k)`` of the GEMM as a Cell sees it, or None for one no layout names.
    ``trans_c`` is the same product with the operands exchanged: ``(A B)^T = B^T A^T``."""
    if trans_c:
        a, b, trans_a, trans_b = b, a, not trans_b, not trans_a
    layout = _LAYOUT.get((trans_a, trans_b))
    if layout is None or a.ndim != 2 or b.ndim != 2:
        return None
    m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    n = b.shape[0] if trans_b else b.shape[1]
    return a, b, layout, m, n, k


class GEMMCellBackend(KernelBackend):
    @staticmethod
    def can_handle(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> bool:
        pinned = GlobalBackendManager.get_gemm_backend(PrecisionType.BF16_FP16_FP32)
        if pinned is None or pinned.backend is not BackendType.CELL or inplace_add_to_out:
            return False
        if a.dtype not in _PRECISION or b.dtype != a.dtype or out_dtype != a.dtype:
            return False
        request = _request(a, trans_a, b, trans_b, trans_c)
        if request is None:
            return False
        _, _, layout, m, n, k = request
        return bool(_candidates(gemm_cells(), layout, _PRECISION[a.dtype], m, n, k))

    @staticmethod
    def execute(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        a, b, layout, m, n, k = _request(a, trans_a, b, trans_b, trans_c)
        candidates = _candidates(gemm_cells(), layout, _PRECISION[a.dtype], m, n, k)
        out = torch.empty((m, n), dtype=out_dtype, device=a.device)
        refusals = []
        for kernel_id in candidates:
            try:
                _entry(kernel_id, layout)(a, b, out)
                return out
            except ValueError as refusal:  # outside this Cell's contract: nothing was written
                refusals.append(f"{kernel_id}: {refusal}")
        raise ValueError(
            f"no GEMM Cell of {list(gemm_cells())} takes {layout} {_PRECISION[a.dtype]} m={m} n={n} k={k}: "
            + "; ".join(refusals)
        )
