###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx1250's FlyDSL bf16 dense GEMM (the Kernel Cell ``gemm/gfx1250/bf16_nt_tdm_flydsl``) and its place in
``gemm``'s dispatch (``BackendType.FLYDSL``).

The kernel against an exact reference, bitwise: small-integer operands keep every product and partial sum exact
in fp32, so the only rounding is the result's to bf16. Outputs sit between NaN guard rows: a missed store leaves
NaN, a stray one past ``out`` hits a guard."""

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo.kernels._dispatch_cells import set_kernel_cells
from primus_turbo.kernels.gemm.dispatch_bf16 import _GEMM_BACKENDS
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from tests.pytorch.test_utils import get_tolerances

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()), reason="needs a gfx1250 GPU"
)

if is_gfx1250():
    from primus_turbo.kernels.gemm.gfx1250.bf16_nt_tdm_flydsl.src.entry import run

DEV, BF16 = "cuda", torch.bfloat16
KERNEL = "gemm/gfx1250/bf16_nt_tdm_flydsl"
GUARD = 3  # NaN rows on either side of ``out``


@pytest.fixture(autouse=True)
def _backend_state():
    GlobalBackendManager.reset()
    yield
    set_kernel_cells(None)
    GlobalBackendManager.reset()


def _int_operands(M, N, K, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    a = torch.randint(-2, 3, (M, K), device=DEV, generator=g).to(BF16)
    b = torch.randint(-2, 3, (N, K), device=DEV, generator=g).to(BF16)
    return a, b


def _randn_operands(M, N, K, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    a = torch.randn(M, K, device=DEV, generator=g).to(BF16)
    b = (torch.randn(N, K, device=DEV, generator=g) * K**-0.5).to(BF16)
    return a, b


# one tile with 64-wide k-tiles (K = 128); M and N tails, twice with the same compiled kernel (2 m-blocks);
# the smallest GEMM; 128-wide k-tiles; GPT-OSS's hidden 2880 (64-wide k-tiles); a partial GROUP_M group
# (18 m-blocks); Llama 3 70B's qkv projection under TP4
SHAPES = [
    (256, 256, 128),
    (300, 520, 192),
    (400, 520, 192),
    (1, 8, 128),
    (1024, 1024, 1024),
    (1000, 2056, 2880),
    (17 * 256 + 1, 1536, 512),
    (2048, 2560, 8192),
]


@pytest.mark.parametrize("M, N, K", SHAPES)
def test_kernel_bitwise(M, N, K):
    a, b = _int_operands(M, N, K)
    buf = torch.full((M + 2 * GUARD, N), float("nan"), dtype=BF16, device=DEV)
    out = buf[GUARD : GUARD + M]
    run(a, b, out)
    ref = (a.double() @ b.double().T).to(BF16)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)
    assert buf[:GUARD].isnan().all() and buf[GUARD + M :].isnan().all()


@pytest.mark.parametrize("M, N, K", [(1000, 2056, 2880), (4096, 2560, 8192)])
def test_op_pinned(M, N, K):
    """``turbo.ops.gemm``'s forward with the backend pinned: FlyDSL serves it, within bf16 tolerance of an fp32
    reference and bitwise the kernel's own result."""
    a, b = _randn_operands(M, N, K)
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    reset_dispatch_report()
    out = turbo.ops.gemm(a, b, trans_b=True)
    rows = [(r["dispatcher"], r["backend"], r["source"], r["kernel"]) for r in dispatch_report()]
    assert rows == [("GEMMKernelDispatcher", "FLYDSL", "user", KERNEL)]
    torch.testing.assert_close(out.float(), a.float() @ b.float().T, **get_tolerances(BF16))
    direct = torch.empty_like(out)
    run(a, b, direct)
    assert torch.equal(out, direct)


@pytest.mark.parametrize("cells", [None, (KERNEL,)], ids=["cells_off", "cells_on"])
def test_pins_of_the_kernel(cells):
    """The backend pin and the kernel pin run the same Cell, with the Cells switch on or off. An operand that is not
    16-byte aligned is refused by the backend; the Cell, when it is named, copies it."""
    a, b = _randn_operands(300, 520, 192)
    set_kernel_cells(cells)
    outs = []
    for pin in ({"backend": BackendType.FLYDSL}, {"kernel": KERNEL}):
        GlobalBackendManager.set_gemm_backend(**pin, precision=PrecisionType.BF16_FP16_FP32)
        reset_dispatch_report()
        outs.append(turbo.ops.gemm(a, b, trans_b=True))
        assert [r["kernel"] for r in dispatch_report()] == [KERNEL]
    shifted = torch.cat([a.new_zeros(1), a.reshape(-1)])[1:].view(a.shape)
    outs.append(turbo.ops.gemm(shifted, b, trans_b=True))
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])


def test_autotune_training_step():
    """Auto-tune weighs FlyDSL for the forward and leaves the backward's NN and TN to the others: a whole
    forward + backward runs and matches the fp32 reference."""
    M, N, K = 2048, 1536, 1024
    a, b = _randn_operands(M, N, K)
    dy = torch.randn(M, N, device=DEV, dtype=BF16)
    GlobalBackendManager.set_auto_tune(True)
    reset_dispatch_report()
    ag, bg = a.clone().requires_grad_(), b.clone().requires_grad_()
    out = turbo.ops.gemm(ag, bg, trans_b=True)
    out.backward(dy)
    assert {r["source"] for r in dispatch_report()} == {"autotune"}
    af, bf, dyf = a.float(), b.float(), dy.float()
    tol = get_tolerances(BF16)
    torch.testing.assert_close(out.float(), af @ bf.T, **tol)
    torch.testing.assert_close(ag.grad.float(), dyf @ bf, **tol)
    torch.testing.assert_close(bg.grad.float(), dyf.T @ af, rtol=1e-2, atol=1e-1)


def _can_handle(a, b, trans_a=False, trans_b=True, out_dtype=BF16, trans_c=False, **kwargs):
    kwargs.update(a=a, trans_a=trans_a, b=b, trans_b=trans_b, out_dtype=out_dtype, trans_c=trans_c)
    return _GEMM_BACKENDS[BackendType.FLYDSL].impl.can_handle(**kwargs)


def test_can_handle():
    def t(*shape, dtype=BF16):
        return torch.empty(*shape, dtype=dtype, device=DEV)

    a, b = t(512, 1024), t(768, 1024)
    assert _can_handle(a, b)
    assert _can_handle(t(1, 128), t(8, 128))
    assert _can_handle(t(300, 2880), t(520, 2880))
    # the backward's layouts: NN (dgrad) and TN (wgrad); another output or operand type
    assert not _can_handle(a, t(1024, 768), trans_b=False)
    assert not _can_handle(t(1024, 512), b, trans_a=True)
    assert not _can_handle(a, b, out_dtype=torch.float32)
    assert not _can_handle(
        t(512, 1024, dtype=torch.float16), t(768, 1024, dtype=torch.float16), out_dtype=torch.float16
    )
    # beta = 1 into an existing output
    assert not _can_handle(a, b, inplace_add_to_out=True, out=t(512, 768))
    # N not a multiple of 8; K not a multiple of 64, or a single k-tile; K mismatch
    assert not _can_handle(a, t(100, 1024))
    # a transposed C is the NT product of the operands exchanged, (A B^T)^T = B A^T: its N is A's M
    assert _can_handle(a, b, trans_c=True)
    assert not _can_handle(t(100, 1024), b, trans_c=True)
    assert not _can_handle(t(512, 96), t(768, 96))
    assert not _can_handle(t(512, 64), t(768, 64))
    assert not _can_handle(a, t(768, 512))
    # strided operands; one not 16-byte aligned is taken, the entry copies it
    assert not _can_handle(t(1024, 512).T, b)
    assert _can_handle(t(512 * 1024 + 1)[1:].view(512, 1024), b)


def test_transposed_c_and_unaligned_operand():
    """The calls of ``test_can_handle`` that the backend takes in another form, bitwise against the exact product."""
    M, N, K = 304, 520, 192
    a, b = _int_operands(M, N, K)
    ref = (a.double() @ b.double().T).to(BF16)
    execute = _GEMM_BACKENDS[BackendType.FLYDSL].impl.execute
    out = execute(a=a, trans_a=False, b=b, trans_b=True, out_dtype=BF16, trans_c=True)
    assert out.shape == (N, M) and torch.equal(out, ref.T)
    unaligned = torch.empty(M * K + 1, dtype=BF16, device=DEV)[1:].view(M, K)
    unaligned.copy_(a)
    out = execute(a=unaligned, trans_a=False, b=b, trans_b=True, out_dtype=BF16, trans_c=False)
    assert torch.equal(out, ref)
