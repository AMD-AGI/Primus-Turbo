###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tilescale GEMM kernels Primus-Turbo provides, as plain data.

Each kernel computes ``out[M, N] = A[M, K] @ B[N, K]^T (+ bias[N])`` in bf16 on A6W6 operands in the tilescale
layout (``primus_turbo.pytorch.core.tilescale``), one 256x256 output tile per workgroup, for every M and N that
are multiples of 256 and every K of its class: a multiple of 512, at least ``kmin``, with ``K/128 = kcls (mod 12)``
(the kernels' K loop repeats every 12 K128 steps).

The kernels are FlyDSL source (``primus_turbo.flydsl.gemm.tilescale``), compiled on first use; ``kmin`` is the
K128 step count their generator emits outside the loop (``ts_gemm_hybrid_asm.generic_kmin``), which a test checks.

This module imports nothing but the standard library, so callers deciding per GEMM inside compiled regions can
consult it as plain arithmetic.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

__all__ = [
    "TILESCALE_ARCHS",
    "TILESCALE_KERNELS",
    "TilescaleKernel",
    "tilescale_kernel_for",
]

TILESCALE_ARCHS = ("gfx950",)

# K-loop classes: K/128 mod 12 (K a multiple of 512, so K/128 is even).
_KLOOP_PERIOD = 12


@dataclass(frozen=True)
class TilescaleKernel:
    """One tilescale A6W6 kernel and the GEMMs it serves.

    ``name``: the kernel's symbol (``ts_gemm_hybrid_kernel.generic_kernel_name``). ``kcls``: K/128 mod 12. ``kmin``: the
    smallest K it serves.
    """

    name: str
    bias: bool
    kcls: int
    kmin: int

    def serves(self, m: int, n: int, k: int) -> bool:
        if m <= 0 or n <= 0 or m % 256 or n % 256 or k % 512 or k < self.kmin:
            return False
        return (k // 128) % _KLOOP_PERIOD == self.kcls


def _a6w6(kcls: int, kmin: int, bias: bool) -> TilescaleKernel:
    return TilescaleKernel(
        name=f"ts_gemm_a6w6_generic_kc{kcls}" + ("_bias" if bias else ""), bias=bias, kcls=kcls, kmin=kmin
    )


TILESCALE_KERNELS: Tuple[TilescaleKernel, ...] = tuple(
    _a6w6(kcls, kmin, bias) for kcls, kmin in ((0, 3072), (4, 2048), (8, 2560)) for bias in (False, True)
)


def tilescale_kernel_for(m: int, n: int, k: int, *, bias: bool = False) -> Optional[TilescaleKernel]:
    """The A6W6 kernel serving ``out[m, n] = A @ B^T`` (``K = k``, with or without ``bias``), or ``None``."""
    for kern in TILESCALE_KERNELS:
        if kern.bias == bool(bias) and kern.serves(m, n, k):
            return kern
    return None
