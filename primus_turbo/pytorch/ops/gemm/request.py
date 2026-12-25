###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The words the dense GEMMs of every precision share for a call ``op(a) @ op(b)``: its shape, its layout, and what a
tuned winner is remembered by."""

import torch

from primus_turbo.common.device import arch_of
from primus_turbo.kernels._dispatch_cells import aligned

__all__ = ["LAYOUT", "TRANSPOSED", "get_gemm_logical_shape", "tune_key"]

# (trans_a, trans_b) -> the layout as the harnesses of the Kernel Cells name it, for the calls the dispatchers offer
# the Cells. TT is left out: no Cell is offered such a call, the backends run it themselves
LAYOUT = {(False, True): "NT", (False, False): "NN", (True, False): "TN"}
# every pair, as the backends call a Cell's entry with it: ``run(..., layout=TRANSPOSED[trans_a, trans_b])``
TRANSPOSED = {**LAYOUT, (True, True): "TT"}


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
