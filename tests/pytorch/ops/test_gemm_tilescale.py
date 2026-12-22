###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tilescale A6W6 GEMM kernels through their launcher (``ts_gemm_hybrid_kernel.ts_gemm_a6_generic``).

Kernel checks need gfx950 and skip elsewhere (CI's GPU lane is gfx942): every kernel against the fp64 product of its
dequantized operands, repeatability, row slices of a larger output and CUDA graph capture. Validation of operands
is the caller's (the MXFP6 GEMM's tilescale entry, ``test_gemm_tilescale_dispatch.py``).
"""

import pytest
import torch

import primus_turbo.pytorch.core.tilescale as TS
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm.gemm_tilescale_utils import (
    TILESCALE_KERNELS,
    tilescale_kernel_for,
)
from tests.pytorch.ref.tilescale_ref import dequant_ref

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="tilescale GEMMs require gfx950"
)


def _kernel(name):
    return next(k for k in TILESCALE_KERNELS if k.name == name)


def _operands(kernel, m, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randint(0, 64, (m, k), dtype=torch.uint8, device="cuda", generator=g)
    b = torch.randint(0, 64, (n, k), dtype=torch.uint8, device="cuda", generator=g)
    sa = torch.randint(118, 133, (m, k // 32), dtype=torch.uint8, device="cuda", generator=g)
    sb = torch.randint(118, 133, (n, k // 32), dtype=torch.uint8, device="cuda", generator=g)
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda", generator=g) if kernel.bias else None
    return a, b, sa, sb, bias


def _packed(a, b, sa, sb):
    return (
        TS.pack_fp6_codes(a),
        TS.pack_scales(sa, is_b=False),
        TS.pack_fp6_codes(b),
        TS.pack_scales(sb, is_b=True),
    )


def _run(kernel, a, b, sa, sb, bias, out=None):
    from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_kernel import ts_gemm_a6_generic

    m, k = a.shape
    n = b.shape[0]
    if out is None:
        out = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    A, SA, B, SB = _packed(a, b, sa, sb)
    ts_gemm_a6_generic(A, SA, B, SB, out, k, kcls=kernel.kcls, bias=bias)
    return out


def _ks(kernel):
    """The class minimum and the next K of the class (one more trip through the 12-step loop)."""
    return (kernel.kmin, kernel.kmin + 1536)


CASES = [(kern, k) for kern in TILESCALE_KERNELS for k in _ks(kern)]


@requires_gfx950
@pytest.mark.parametrize("kernel,k", CASES, ids=[f"{kern.name}-k{k}" for kern, k in CASES])
def test_vs_fp64(kernel, k):
    m, n = 512, 768
    a, b, sa, sb, bias = _operands(kernel, m, n, k, seed=m + n + k)
    out = _run(kernel, a, b, sa, sb, bias)
    assert tilescale_kernel_for(m, n, k, bias=kernel.bias) == kernel
    da, db = dequant_ref(a, sa, "fp6"), dequant_ref(b, sb, "fp6")
    ref = da @ db.t()
    if bias is not None:
        ref = ref + bias.double()
    err = (out.double() - ref).abs()
    assert float(err.max()) <= float(ref.abs().max()) * 2**-7, float(err.max())
    # per element: one bf16 rounding of the result plus fp32 accumulation error over K products
    bound = ref.abs() * 2**-8 + (da.abs() @ db.abs().t()) * 2**-20
    assert bool((err <= bound).all()), float((err - bound).max())


@requires_gfx950
@pytest.mark.parametrize(
    "name", ["ts_gemm_a6w6_generic_kc4_bias", "ts_gemm_a6w6_generic_kc8", "ts_gemm_a6w6_generic_kc0"]
)
def test_repeatable_and_row_slice(name):
    """Two launches give the same bits; a row range of a larger buffer is written and nothing else."""
    kernel = _kernel(name)
    m, n, k = 768, 512, kernel.kmin
    a, b, sa, sb, bias = _operands(kernel, m, n, k, seed=3)
    first = _run(kernel, a, b, sa, sb, bias)
    again = _run(kernel, a, b, sa, sb, bias)
    assert torch.equal(first.view(torch.int16), again.view(torch.int16))
    big = torch.full((m + 512, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    _run(kernel, a, b, sa, sb, bias, out=big[256 : 256 + m])
    assert torch.equal(big[256 : 256 + m].view(torch.int16), first.view(torch.int16))
    assert bool(big[:256].isnan().all()) and bool(big[256 + m :].isnan().all())


@requires_gfx950
def test_graph_capture():
    from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_kernel import ts_gemm_a6_generic

    kernel = _kernel("ts_gemm_a6w6_generic_kc4")
    m, n, k = 512, 512, 2048
    a, b, sa, sb, _ = _operands(kernel, m, n, k, seed=11)
    A, SA, B, SB = _packed(a, b, sa, sb)
    eager = _run(kernel, a, b, sa, sb, None)

    out = torch.zeros(m, n, dtype=torch.bfloat16, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        ts_gemm_a6_generic(A, SA, B, SB, out, k, kcls=kernel.kcls)  # warm: compiles outside capture
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ts_gemm_a6_generic(A, SA, B, SB, out, k, kcls=kernel.kcls)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), eager.view(torch.int16))
