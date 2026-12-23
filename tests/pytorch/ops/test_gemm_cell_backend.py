###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The public GEMM through Kernel Cells: the opt-in CELL backend (``kernels/gemm/gemm_cell.py``).

Needs one gfx950 GPU and hipcc (the native Cells are built on first use).
"""

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo import kernels
from primus_turbo.kernels import _build
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.kernels.gemm import gemm_cell
from primus_turbo.pytorch.kernels.gemm.gemm_cell import GEMMCellBackend, set_gemm_cells
from tests.pytorch.test_utils import get_tolerances

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("the GEMM Cells are validated for gfx950", allow_module_level=True)
HIPBLASLT, HIPKITTENS = "gemm/gfx950/general_hipblaslt", "gemm/gfx950/bf16_nt_zero_hipkittens"
if _build.hipcc() is None and _build.built(kernels.by_id(HIPBLASLT)) is None:
    pytest.skip("needs hipcc to build the native Cells, or a shipped build", allow_module_level=True)
_HK = kernels.by_id(HIPKITTENS)
if _build.built(_HK) is None and not (_HK.root.parent / "3rdparty" / "hipkittens" / "include").is_dir():
    pytest.skip(
        "needs a build of the HipKittens Cell, or the 3rdparty/hipkittens submodule", allow_module_level=True
    )
TRITON = "gemm/gfx950/bf16_nt_persistent_triton"
BF16_GROUP = PrecisionType.BF16_FP16_FP32


@pytest.fixture(autouse=True)
def restore_backend_settings():
    yield
    set_gemm_cells(None)
    GlobalBackendManager.reset()
    reset_dispatch_report()


def pin(*cells):
    GlobalBackendManager.set_gemm_backend(BackendType.CELL, BF16_GROUP)
    set_gemm_cells(cells)
    reset_dispatch_report()


def operands(m, n, k, layout, dtype, seed=42):
    torch.manual_seed(seed)
    a = torch.randn((k, m) if layout[0] == "T" else (m, k), dtype=dtype, device="cuda")
    b = torch.randn((n, k) if layout[1] == "T" else (k, n), dtype=dtype, device="cuda")
    return a / a.abs().max(), b / b.abs().max()


def forward_and_backward(a, b, layout, dtype):
    """turbo.ops.gemm against torch on the same operands: output and both gradients."""
    trans_a, trans_b = layout[0] == "T", layout[1] == "T"
    a, b = a.clone().requires_grad_(), b.clone().requires_grad_()
    a_ref, b_ref = a.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
    c_ref = (a_ref.T if trans_a else a_ref) @ (b_ref.T if trans_b else b_ref)
    c = turbo.ops.gemm(a, b, trans_a, trans_b, dtype)
    torch.testing.assert_close(c, c_ref, **get_tolerances(dtype))
    grad = torch.randn_like(c)
    c_ref.backward(grad)
    c.backward(grad)
    torch.testing.assert_close(a.grad, a_ref.grad, **get_tolerances(dtype))
    torch.testing.assert_close(b.grad, b_ref.grad, **get_tolerances(dtype))


def backends_used():
    return {row["backend"] for row in dispatch_report() if row["dispatcher"] == "GEMMKernelDispatcher"}


@pytest.mark.parametrize("m, n, k", [(512, 1024, 256), (300, 520, 100), (1, 7, 5), (2048, 4096, 2048)])
@pytest.mark.parametrize("layout", ["NT", "NN", "TN"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_forward_and_backward_through_cells(m, n, k, layout, dtype):
    """The whole operator on Cells: the forward and the two backward GEMMs (three layouts)."""
    pin(HIPKITTENS, HIPBLASLT)
    forward_and_backward(*operands(m, n, k, layout, dtype), layout, dtype)
    assert backends_used() == {"CELL"}


def test_cells_are_tried_in_the_given_order(monkeypatch):
    ran = []
    real = gemm_cell._entry

    def spy(kernel_id, layout):
        fn = real(kernel_id, layout)

        def call(a, b, out):
            fn(a, b, out)
            ran.append(kernel_id)  # only when the Cell took the call

        return call

    monkeypatch.setattr(gemm_cell, "_entry", spy)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)

    pin(HIPKITTENS, HIPBLASLT)
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    pin(HIPBLASLT, HIPKITTENS)
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    assert ran == [HIPKITTENS, HIPBLASLT]

    # an odd n is inside the first Cell's declared ranges, but its library refuses it: the next Cell takes it
    ran.clear()
    pin(HIPKITTENS, HIPBLASLT)
    a, b = operands(512, 257, 136, "NT", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    assert ran == [HIPBLASLT]
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))

    # fp16 is not a precision of the first Cell: it is not tried at all
    ran.clear()
    a, b = operands(512, 258, 136, "NT", torch.float16)
    turbo.ops.gemm(a, b, False, True, torch.float16)
    assert ran == [HIPBLASLT]


def test_a_python_cell_serves_the_layout_it_implements():
    pin(TRITON)
    a, b = operands(300, 520, 100, "NT", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"CELL"}


def test_a_call_no_cell_takes_raises_and_is_not_sent_elsewhere():
    pin(HIPKITTENS)  # bf16, NT, m a multiple of 256, n even, k a multiple of 8
    cases = {
        "a precision no named Cell has": (operands(512, 258, 136, "NT", torch.float16), "NT", torch.float16),
        "a layout no named Cell has": (operands(512, 258, 136, "NN", torch.bfloat16), "NN", torch.bfloat16),
        "a shape outside the declared ranges": (
            operands(512, 258, 4, "NT", torch.bfloat16),
            "NT",
            torch.bfloat16,
        ),
        "a shape every named Cell refuses": (
            operands(300, 258, 136, "NT", torch.bfloat16),
            "NT",
            torch.bfloat16,
        ),
    }
    for what, ((a, b), layout, dtype) in cases.items():
        with pytest.raises(ValueError):
            turbo.ops.gemm(a, b, layout[0] == "T", layout[1] == "T", dtype)
            pytest.fail(f"accepted {what}")
    assert backends_used() <= {"CELL"}

    pin()  # CELL pinned, no Cell named
    with pytest.raises(ValueError):
        turbo.ops.gemm(*operands(512, 258, 136, "NT", torch.bfloat16), False, True, torch.bfloat16)

    pin("gemm/gfx950/no_such_cell")
    with pytest.raises(Exception, match="no_such_cell"):
        turbo.ops.gemm(*operands(512, 258, 136, "NT", torch.bfloat16), False, True, torch.bfloat16)


def test_without_the_pin_the_dispatcher_is_unchanged():
    """Naming Cells without pinning CELL changes nothing: CELL handles no call, so it is neither the
    default nor a fallback nor an auto-tune candidate."""
    set_gemm_cells((HIPKITTENS, HIPBLASLT))
    reset_dispatch_report()
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    kwargs = dict(a=a, trans_a=False, b=b, trans_b=True, out_dtype=torch.bfloat16, trans_c=False)
    assert not GEMMCellBackend.can_handle(**kwargs)
    forward_and_backward(a, b, "NT", torch.bfloat16)
    assert backends_used() == {"HIPBLASLT"}

    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16_GROUP)
    reset_dispatch_report()
    assert not GEMMCellBackend.can_handle(**kwargs)
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    assert backends_used() == {"TRITON"}


def test_accumulation_into_out_is_not_done_through_cells():
    pin(HIPKITTENS, HIPBLASLT)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    out = torch.zeros((512, 258), dtype=torch.bfloat16, device="cuda")
    kwargs = dict(a=a, trans_a=False, b=b, trans_b=True, out_dtype=torch.bfloat16, trans_c=False)
    assert GEMMCellBackend.can_handle(**kwargs)
    assert not GEMMCellBackend.can_handle(**kwargs, inplace_add_to_out=True, out=out)


def test_the_transposed_output():
    """trans_c: the [n, m] result, computed as the product of the exchanged operands."""
    pin(HIPBLASLT)
    a, b = operands(300, 520, 100, "NT", torch.bfloat16)
    kwargs = dict(a=a, trans_a=False, b=b, trans_b=True, out_dtype=torch.bfloat16, trans_c=True)
    assert GEMMCellBackend.can_handle(**kwargs)
    out = GEMMCellBackend.execute(**kwargs)
    torch.testing.assert_close(out, (a @ b.T).T, **get_tolerances(torch.bfloat16))
