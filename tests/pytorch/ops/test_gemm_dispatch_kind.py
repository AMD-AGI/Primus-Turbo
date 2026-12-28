###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``kernels/gemm/dispatch.py``: without auto-tune a call is checked against the Cells' contracts once per kind (the
dispatcher's ``make_key``). Later calls of that kind run what the first was given; a refusal of the Cell has the call
checked again. Needs a GPU whose TRITON backend runs a Cell (``kernels/gemm/defaults``)."""

import pytest
import torch

from primus_turbo.common.backend import BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.kernels.gemm import defaults, dispatch
from primus_turbo.kernels.gemm import dispatch_bf16 as bf16
from primus_turbo.pytorch.core.backend import dispatch_report, reset_dispatch_report

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if defaults.cell(arch_of(torch.cuda.current_device()), "triton", "gemm") is None:
    pytest.skip("the TRITON backend runs no Cell on this GPU", allow_module_level=True)

BF16 = PrecisionType.BF16_FP16_FP32


@pytest.fixture(autouse=True)
def clean():
    GlobalBackendManager.reset()
    dispatch_cells.set_kernel_cells(None)
    reset_dispatch_report()
    yield
    GlobalBackendManager.reset()
    dispatch_cells.set_kernel_cells(None)
    reset_dispatch_report()


def operands(m=256, n=512, k=384):
    torch.manual_seed(0)
    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((n, k), dtype=torch.bfloat16, device="cuda")
    return a, b


def close(out, a, b):
    torch.testing.assert_close(out.float(), (a.float() @ b.float().T), rtol=2e-2, atol=2e-2 * k_scale(a))


def k_scale(a):
    return a.shape[1] ** 0.5


def kernels_run():
    rows = [row for row in dispatch_report() if row["dispatcher"] == "GEMMKernelDispatcher"]
    return {row["kernel"]: row["calls"] for row in rows}


def test_a_call_is_checked_once_per_kind(monkeypatch):
    worded = []
    real = bf16.CELLS.calls
    monkeypatch.setattr(bf16.CELLS, "calls", lambda **kw: worded.append(1) or real(**kw))
    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16)
    a, b = operands()
    for _ in range(3):
        close(dispatch.gemm(a, False, b, True, torch.bfloat16), a, b)
    assert len(worded) == 1
    close(dispatch.gemm(a[:128], False, b, True, torch.bfloat16), a[:128], b)  # another shape: another kind
    assert len(worded) == 2
    GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, BF16)  # another pin: another kind
    close(dispatch.gemm(a, False, b, True, torch.bfloat16), a, b)
    close(dispatch.gemm(a, False, b, True, torch.bfloat16), a, b)
    assert len(worded) == 3  # a library's too, once: it runs the forms of its TAKES
    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16)  # the first kind again: kept
    close(dispatch.gemm(a, False, b, True, torch.bfloat16), a, b)
    assert len(worded) == 3
    triton = defaults.cell(arch_of(a.get_device()), "triton", "gemm")[0]
    assert kernels_run() == {triton: 5, "legacy/hipblaslt": 2}  # every call is reported


def test_a_refusal_has_the_call_checked_again(monkeypatch):
    """A Cell that refuses a call of a kind it took (a property the key does not hold changed, nothing written): the
    call is checked again and runs."""
    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16)
    a, b = operands()
    dispatch.gemm(a, False, b, True, torch.bfloat16)
    refused, real = [], dispatch_cells._entry

    def entry(kernel_id, layout):
        run = real(kernel_id, layout)

        def refuses_once(*args, **kwargs):
            if not refused:
                refused.append(kernel_id)
                raise ValueError("a property the key does not hold")
            return run(*args, **kwargs)

        return refuses_once

    monkeypatch.setattr(dispatch_cells, "_entry", entry)
    close(dispatch.gemm(a, False, b, True, torch.bfloat16), a, b)
    assert len(refused) == 1


def test_auto_tune_keeps_its_own_winners(monkeypatch):
    """With auto-tune on, the choice is the tuner's: nothing is kept by kind."""
    a, b = operands()
    GlobalBackendManager.set_auto_tune(True)
    dispatch.gemm(a, False, b, True, torch.bfloat16)
    assert not bf16.GEMMKernelDispatcher._chosen
    GlobalBackendManager.reset()  # also clears what was kept
    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16)
    dispatch.gemm(a, False, b, True, torch.bfloat16)
    assert len(bf16.GEMMKernelDispatcher._chosen) == 1
    dispatch_cells.set_kernel_cells(True)  # the switch of the Cells clears it too
    assert not bf16.GEMMKernelDispatcher._chosen
