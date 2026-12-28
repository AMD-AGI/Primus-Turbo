###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The words the dense GEMMs of every precision share for a call ``op(a) @ op(b)``: its shape, its layout, its Cells'
common part, and what a tuned winner is remembered by."""

from typing import Optional, Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.kernels._dispatch_cells import Cells, aligned
from primus_turbo.kernels.gemm import defaults

__all__ = ["LAYOUT", "GEMMCells", "get_gemm_logical_shape", "tune_key"]

# (trans_a, trans_b) -> the layout as the harnesses of the Kernel Cells name it
LAYOUT = {(False, True): "NT", (False, False): "NN", (True, False): "TN", (True, True): "TT"}


class GEMMCells(Cells):
    """The Cells of the dense GEMM, whatever the precision: which one a backend runs by default is in ``defaults/``."""

    operator = "gemm"

    def default_cell(
        self, technology: str, arch: str, harness: str, layout: str
    ) -> Optional[Tuple[str, bool]]:
        return defaults.cell(arch, technology, harness)

    def default_backend(self, arch: str, harness: str) -> Optional[BackendType]:
        return defaults.of(arch).backend.get(harness)

    def library(self, technology: str, arch: str, harness: str) -> bool:
        return defaults.library(arch, technology, harness)

    def why_no_form(self, field: str, value) -> str:
        if field == "write":
            return (
                "it does not accumulate into an existing output (the fused weight gradient, "
                "fuse_bgrad_accum_pattern); turn the fusion off, or pin a backend"
            )
        return super().why_no_form(field, value)


def get_gemm_logical_shape(
    a: torch.Tensor, b: torch.Tensor, trans_a: bool, trans_b: bool
) -> tuple[int, int, int]:
    """``(M, N, K)`` of ``op(a) @ op(b)``."""
    assert a.ndim == 2 and b.ndim == 2, (
        f"Expected both a and b to be 2D tensors, but got a.ndim={a.ndim}, b.ndim={b.ndim}"
    )
    m, ka = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    n, kb = (b.shape[0], b.shape[1]) if trans_b else (b.shape[1], b.shape[0])
    assert ka == kb, f"GEMM K mismatch: a has K={ka}, b has K={kb}"
    return m, n, ka


def tune_key(a, b, inplace_add_to_out=False, out=None, **kwargs) -> tuple:
    """What a dispatcher's own key (shape, dtypes, transpositions) leaves out and which implementation can run a call,
    or is the fastest, depends on: the architecture, the strides and alignment of the operands, and accumulation into
    ``out`` with its dtype and strides."""
    into = (out.dtype, tuple(out.stride()), aligned(out)) if inplace_add_to_out and out is not None else None
    return (
        arch_of(a.device.index) if a.is_cuda else "",
        tuple(a.stride()),
        tuple(b.stride()),
        aligned(a),
        aligned(b),
        bool(inplace_add_to_out),
        into,
    )
