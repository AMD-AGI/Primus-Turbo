###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``pytorch/ops/gemm/dispatch/api.py``: without auto-tune a call is checked against the Cells' contracts once per kind
(the dispatcher's ``make_key``). Later calls of that kind run what the first was given; a refusal of the Cell has the
call checked again, except for a call into the caller's ``out``, which is checked first and runs at most once. Needs a
GPU whose TRITON backend runs a Cell (``pytorch/ops/gemm/dispatch/policies``)."""

import pytest
import torch

from primus_turbo.common.backend import BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of
from primus_turbo.pytorch.core.backend import dispatch_report, reset_dispatch_report
from primus_turbo.pytorch.core.dispatch import _cells as dispatch_cells
from primus_turbo.pytorch.ops.gemm.dispatch import _bf16 as bf16
from primus_turbo.pytorch.ops.gemm.dispatch import api as dispatch
from primus_turbo.pytorch.ops.gemm.dispatch import policies

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if policies.cell(arch_of(torch.cuda.current_device()), "triton", "gemm") is None:
    pytest.skip("the TRITON backend runs no Cell on this GPU", allow_module_level=True)

pytestmark = pytest.mark.gfx1250  # the dispatch is the same on every GPU, and gfx1250's TRITON runs a Cell
BF16 = PrecisionType.BF16_FP16_FP32


@pytest.fixture(autouse=True)
def clean():
    GlobalBackendManager.reset()
    dispatch_cells.forget_cells()
    reset_dispatch_report()
    yield
    GlobalBackendManager.reset()
    dispatch_cells.forget_cells()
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
    triton = policies.cell(arch_of(a.get_device()), "triton", "gemm")[0]
    assert kernels_run() == {triton: 5, "gemm/generic/bf16_hipblaslt": 2}  # every call is reported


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


def test_a_call_into_out_runs_at_most_once(monkeypatch):
    """A call that adds into the caller's ``out`` is handed to one kernel once. An entry that writes and then raises, on
    a kept kind and on a new one: its error reaches the caller, nothing else runs on ``out``, and ``out`` holds one
    product."""
    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16)
    a, b = operands()
    dispatch.gemm_add(
        a, False, b, True, torch.bfloat16, False, torch.zeros(a.shape[0], b.shape[0], device="cuda")
    )
    runs, real = [], dispatch_cells._entry

    def entry(kernel_id, layout):
        run = real(kernel_id, layout)

        def writes_then_raises(*args, **kwargs):
            runs.append(kernel_id)
            run(*args, **kwargs)
            raise ValueError("after writing")

        return writes_then_raises

    monkeypatch.setattr(dispatch_cells, "_entry", entry)
    for rows in (a.shape[0], 128):  # the kept kind, then another one
        out = torch.zeros(rows, b.shape[0], device="cuda")
        with pytest.raises(dispatch_cells.CellRefused, match="after writing"):
            dispatch.gemm_add(a[:rows], False, b, True, torch.bfloat16, False, out)
        close(out, a[:rows], b)
    assert len(runs) == 2


def test_a_call_into_out_is_checked_before_it_runs(monkeypatch):
    """The kept choice runs a call into the caller's ``out`` only where it takes that call. Here every call has one key,
    so a call that the kept Cell does not take (an ``out`` of another shape) comes as a kept kind: it is chosen in full
    before anything runs, and the pin's error is raised with ``out`` untouched."""
    monkeypatch.setattr(bf16.GEMMKernelDispatcher, "_call_kind", classmethod(lambda cls, *args: "one kind"))
    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16)
    a, b = operands()
    dispatch.gemm_add(
        a, False, b, True, torch.bfloat16, False, torch.zeros(a.shape[0], b.shape[0], device="cuda")
    )
    runs, real = [], dispatch_cells._entry
    monkeypatch.setattr(
        dispatch_cells, "_entry", lambda kernel_id, layout: runs.append(kernel_id) or real(kernel_id, layout)
    )
    wrong = torch.zeros(a.shape[0], b.shape[0] + 16, device="cuda")
    with pytest.raises(ValueError):
        dispatch.gemm_add(a, False, b, True, torch.bfloat16, False, wrong)
    assert runs == [] and not wrong.any()


def test_auto_tune_says_which_cell_broke_its_contract(monkeypatch):
    """A Cell that refuses, while it is timed, a call its contract accepts is said once to have broken its contract; a
    candidate that cannot run for another reason is not."""
    said = []
    monkeypatch.setattr(dispatch_cells.logger, "warning", lambda message, **kwargs: said.append(message))
    refused = dispatch_cells.CellRefused(
        "Kernel Cell x refused a call that its manifest and its supports function accept"
    )
    bf16.GEMMKernelDispatcher._candidate_failed(None, refused)
    bf16.GEMMKernelDispatcher._candidate_failed(None, RuntimeError("no build of it here"))
    assert len(said) == 1 and "error of the Cell's contract" in said[0]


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
    dispatch_cells.forget_cells()  # and so does forgetting the Cells
    assert not bf16.GEMMKernelDispatcher._chosen


def test_meta_contiguous_is_is_contiguous():
    """The contiguity the words of a call read from its metadata is that of the tensor, for every kind of view."""
    t = torch.zeros(4, 6, 8, device="cuda")
    views = [
        t,
        t.transpose(1, 2),
        t[:, ::2],
        t[::2],
        t[:1],
        t[:, :1, :],
        t.unsqueeze(1),
        t[0].expand(3, 6, 8),
    ]
    views += [t[:, :0], torch.zeros(1, 1, device="cuda").t(), torch.zeros(5, 1, device="cuda")[:, :1]]
    for view in views:
        meta = dispatch_cells.tensor_meta(view)
        assert dispatch_cells.meta_contiguous(meta[0], meta[2]) is view.is_contiguous(), (
            view.shape,
            view.stride(),
        )


def test_the_words_of_a_call_are_those_of_its_metadata():
    """A call is worded from its request metadata alone, once per metadata: other tensors with the same metadata reuse
    the words, and data at another alignment is another call."""
    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16)
    a, b = operands()
    call = dict(a=a, trans_a=False, b=b, trans_b=True, out_dtype=torch.bfloat16, trans_c=False)
    meta = bf16.GEMMKernelDispatcher.request_meta(**call)
    assert bf16.GEMMKernelDispatcher.request_meta(**{**call, "a": a.clone(), "b": b.clone()}) == meta
    shifted = torch.zeros(a.numel() + 1, dtype=a.dtype, device="cuda")[1:].view_as(a).copy_(a)
    assert bf16.GEMMKernelDispatcher.request_meta(**{**call, "a": shifted}) != meta
    before = bf16._calls_of.cache_info()
    words = bf16.CELLS.calls(**call)
    assert bf16.CELLS.calls(**{**call, "a": a.clone(), "b": b.clone()}) == words
    after = bf16._calls_of.cache_info()
    assert after.misses - before.misses <= 1 and after.hits - before.hits >= 1
    close(dispatch.gemm(shifted, False, b, True, torch.bfloat16), a, b)
