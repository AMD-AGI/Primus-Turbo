###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The line between ``pytorch/ops/grouped_gemm/bf16.py``, which knows the training step, and
``pytorch/ops/grouped_gemm/dispatch/api.py``, which knows the kernels: what each asks of the other. The choices are
checked for every architecture on any host (the architecture is faked); the weight gradients run on the GPU."""

from pathlib import Path

import pytest
import torch

from primus_turbo.common.device import arch_of
from primus_turbo.kernels import _build, discover
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.dispatch import _cells as dispatch_cells
from primus_turbo.pytorch.ops import grouped_gemm as public_grouped_gemm
from primus_turbo.pytorch.ops.grouped_gemm import grouped_gemm_variable_k_accum_impl
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import _fp8 as dispatch_fp8
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import _shared as grouped_shared
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import api as dispatch
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import policies

pytestmark = pytest.mark.gfx1250

BF16 = torch.bfloat16
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture
def arch(monkeypatch):
    """Sets the architecture the dispatch sees, with the CK kernels built (``ck``) for the Cells that require CK."""

    def fake(name, ck=True):
        for module in (dispatch, dispatch_fp8):
            for attr, value in (("arch_of", lambda index=None: name), ("build_ck", lambda: ck)):
                if hasattr(module, attr):
                    monkeypatch.setattr(module, attr, value)
        monkeypatch.setattr(_build, "_installed", lambda library: ck if library == "ck" else True)
        dispatch_cells._lacks.cache_clear()

    return fake


@pytest.fixture
def pin():
    """Pins the bf16 grouped GEMM's backend, as a user does, and restores the settings afterwards."""
    yield lambda backend: GlobalBackendManager.set_grouped_gemm_backend(backend, PrecisionType.BF16_FP16_FP32)
    GlobalBackendManager.reset()


def _operands(groups=4, rows=256, m=128, n=192, device="cpu"):
    """A variable-K call's operands and its even groups."""
    a, b = (torch.zeros(rows, w, dtype=BF16, device=device) for w in (m, n))
    lens = torch.full((groups,), rows // groups, dtype=torch.int64, device=device)
    offs = torch.arange(groups + 1, device=device) * (rows // groups)
    return a, b, lens, offs


@pytest.mark.parametrize(
    "name, ck, schedule, accumulate, want",
    [
        ("gfx942", True, "static", False, "CK"),
        ("gfx942", False, "static", False, "HIPBLASLT"),
        ("gfx942", True, "static", True, "HIPBLASLT"),
        ("gfx950", True, "static", False, "FLYDSL"),
        ("gfx950", True, "static", True, "HIPBLASLT"),
        ("gfx1250", True, "static", False, "FLYDSL"),
        ("gfx1250", True, "static", True, "FLYDSL"),
    ],
)
def test_the_default_backend(arch, name, ck, schedule, accumulate, want):
    arch(name, ck)
    a = _operands()[0]
    contracts = ("grouped_gemm_variable_k",) if accumulate else ("grouped_gemm", "grouped_gemm_variable_k")
    assert {dispatch._default(a, schedule, c, accumulate).backend.name for c in contracts} == {want}


def test_every_default_cell_exists():
    """The defaults name Cells of their own operator, architecture, contract, layout and technology, each with the
    manifest that says what it takes; the default backend of a contract runs one of them."""
    known = {cell.kernel_id: cell for cell in discover(operator="grouped_gemm")[0]}
    archs = sorted(p.stem for p in Path(policies.__file__).parent.glob("gfx*.py"))
    assert archs == ["gfx1250", "gfx942", "gfx950"]
    bf16 = {("grouped_gemm", "NT"), ("grouped_gemm", "NN"), ("grouped_gemm_variable_k", "TN")}
    mxfp8 = {("grouped_gemm_mxfp8", "NT"), ("grouped_gemm_mxfp8_variable_k", "NT")}
    tensorwise = {
        (f"grouped_gemm_fp8_tensorwise{k}", layout)
        for k, layout in (("", "NT"), ("", "NN"), ("_variable_k", "TN"))
    }
    rowwise = {
        (c.replace("tensorwise", "rowwise"), layout) for c, layout in tensorwise
    }  # CK's alone: no gfx1250
    for arch_name in archs:
        here = policies.of(arch_name)
        want = bf16 | tensorwise
        want |= rowwise if arch_name == "gfx942" else mxfp8 | (rowwise if arch_name == "gfx950" else set())
        assert {(c, layout) for _, c, layout in here.cells} == want
        for technology, contract, layout in here.cells:
            kernel_id, _ = policies.cell(arch_name, technology, contract, layout)
            cell = known[kernel_id]
            assert arch_name in cell.archs and layout in cell.layouts
            assert (cell.harness, cell.backend) == (contract, technology)
        for contract, backend in here.backend.items():
            assert any(key[:2] == (backend.name.lower(), contract) for key in here.cells)


@pytest.mark.parametrize(
    "name, ck", [("gfx942", True), ("gfx950", True), ("gfx1250", False), ("gfx90a", True)]
)
def test_where_the_libraries_run(arch, name, ck):
    """Where a library computes a call is the architectures of its Cells: CK's have no gfx1250, hipBLASLt's list
    all three; an architecture without them has none. The default of FP8 scaled per tensor or per row follows: CK
    where its Cell loads and the call does not accumulate, else hipBLASLt."""
    arch(name)
    known = name in ("gfx942", "gfx950", "gfx1250")
    ck_cells = ["bf16_grouped_m_ck", "bf16_variable_k_ck"]
    ck_cells += [
        f"fp8_{s}_{sig}_ck" for s in ("tensorwise", "rowwise") for sig in ("grouped_m", "variable_k")
    ]
    for name_ in ck_cells:
        assert (name in dispatch_cells.cell_of(f"grouped_gemm/generic/{name_}").archs) is (ck and known)
    hipblaslt_cells = ["bf16_grouped_m_hipblaslt", "bf16_variable_k_hipblaslt"]
    hipblaslt_cells += ["fp8_tensorwise_grouped_m_hipblaslt", "fp8_tensorwise_variable_k_hipblaslt"]
    for name_ in hipblaslt_cells:
        assert (name in dispatch_cells.cell_of(f"grouped_gemm/generic/{name_}").archs) is known
    a = _operands()[0]
    want = "CK" if ck and known else "HIPBLASLT"
    for harness in ("grouped_gemm_fp8_tensorwise", "grouped_gemm_fp8_rowwise"):
        assert dispatch_fp8._default(a, harness).backend.name == want
        assert dispatch_fp8._default(a, f"{harness}_variable_k").backend.name == want
        assert dispatch_fp8._default(a, f"{harness}_variable_k", accumulate=True).backend.name == "HIPBLASLT"


@pytest.mark.parametrize("name, prefers", [("gfx942", False), ("gfx950", False), ("gfx1250", True)])
def test_who_prefers_merged_writes(arch, name, prefers):
    """Merging pays where the kernel that multiplies also reads ``out``; one expert is a dense GEMM, which is
    not merged anywhere."""
    arch(name)
    assert dispatch.prefers_merged_writes(torch.ones(4)) is prefers
    assert dispatch.prefers_merged_writes(torch.ones(1)) is False


def test_a_tuned_choice_serves_only_calls_its_backend_takes():
    """A cached choice runs without ``can_handle``, so what ``can_handle`` looks at is in the key: the CU budget, the
    schedule, contiguity, and an accumulating call's ``out``, by dtype and alignment, and whether it may be replaced,
    which words the call otherwise."""
    a, b, lens, offs = _operands()
    kw = dict(a=a, b=b, group_lens=lens, group_offs=offs, trans_a=True, trans_b=False, trans_c=True)
    kw.update(num_cu=None)
    bucket = torch.zeros(4 * 192 * 128 + 8)
    key = dispatch.GroupedGEMMVariableKKernelDispatcher.make_key
    keys = [
        key(**kw),
        key(**{**kw, "num_cu": 32}),
        key(**kw, schedule="work_steal"),
        key(**{**kw, "a": torch.zeros(256, 256, dtype=BF16)[:, :128]}),
        key(**kw, inplace_add_to_out=True, out=bucket[:-8].view(4, 192, 128)),
        key(**kw, inplace_add_to_out=True, out=bucket[1:-7].view(4, 192, 128)),
        key(**kw, inplace_add_to_out=True, out=torch.zeros(4, 192, 128, dtype=BF16)),
        key(**kw, inplace_add_to_out=True, out=bucket[:-8].view(4, 192, 128), may_store=True),
    ]
    assert len(set(keys)) == len(keys)
    assert key(**kw) == keys[0]

    w = torch.zeros(4, 192, 128, dtype=BF16)
    kw = dict(a=a, b=w, group_lens=lens, group_offs=offs, trans_a=False, trans_b=True, num_cu=None)
    key = dispatch.GroupedGEMMKernelDispatcher.make_key
    assert len({key(**kw), key(**{**kw, "num_cu": 32}), key(**kw, schedule="work_steal")}) == 3


def test_auto_tune_writes_a_buffer_of_its_own(monkeypatch):
    """The candidates of an accumulating call are timed on a zeroed copy, on even groups and without the leave to
    store: the caller's ``out`` is written once, by the winner. The call they time is worded again."""
    monkeypatch.setattr(
        grouped_shared, "group_offs_from_lens", lambda lens: torch.cat([lens[:1] * 0, lens.cumsum(0)])
    )
    a, b, _, _ = _operands()
    lens = torch.tensor([200, 0, 55, 1])
    out = torch.ones(4, 192, 128)
    timed = dispatch.GroupedGEMMVariableKKernelDispatcher._tuning_inputs(
        dict(a=a, b=b, group_lens=lens, group_offs=None, out=out, may_store=True, _worded=object())
    )
    assert timed["group_lens"].tolist() == [64] * 4 and timed["group_offs"].tolist() == [0, 64, 128, 192, 256]
    assert timed["out"] is not out and not timed["out"].any() and timed["may_store"] is False
    assert "_worded" not in timed
    assert out.all()


@pytest.mark.parametrize(
    "dispatcher, want",
    [
        (dispatch_fp8.GroupedGEMMFP8KernelDispatcher, [256, 256, 256, 224]),
        (dispatch_fp8.GroupedGEMMFP8VariableKKernelDispatcher, [256, 256, 256, 128]),
    ],
)
def test_mxfp8_auto_tune_keeps_the_groups_padded(monkeypatch, dispatcher, want):
    """The MXFP8 contracts have every group a multiple of 32 rows of ``a`` (grouped-M) or of 128 of its columns
    (variable-K), and so have the even groups the candidates are timed on; the rest of ``a`` is left out."""
    monkeypatch.setattr(
        grouped_shared, "group_offs_from_lens", lambda lens: torch.cat([lens[:1] * 0, lens.cumsum(0)])
    )
    kw = dict(
        a=torch.zeros(1000, 1000), group_lens=torch.tensor([200, 0, 55, 1]), group_offs=None, trans_a=False
    )
    assert dispatcher._tuning_inputs({**kw, "granularity": dispatch_fp8.MX})["group_lens"].tolist() == want
    tensorwise = dispatcher._tuning_inputs({**kw, "granularity": dispatch_fp8.TENSORWISE})
    assert tensorwise["group_lens"].tolist() == [250] * 4


@needs_gpu
def test_a_call_is_checked_once_per_kind(monkeypatch):
    """The way of every operator (``CellDispatcher.dispatch``): without auto-tune a call is worded and checked against
    the Cells' contracts once per kind, and later calls of that kind run what the first was given."""
    here = arch_of(torch.cuda.current_device())
    if policies.cell(here, "flydsl", "grouped_gemm", "NT") is None:
        pytest.skip("the grouped GEMM runs no Cell by default on this GPU")
    GlobalBackendManager.reset()
    dispatch_cells.forget_cells()
    reset_dispatch_report()
    worded, real = [], dispatch.GROUPED_M.calls
    monkeypatch.setattr(dispatch.GROUPED_M, "calls", lambda **kw: worded.append(1) or real(**kw))
    torch.manual_seed(0)
    a = torch.randn(512, 256, dtype=BF16, device="cuda")
    w = torch.randn(4, 256, 256, dtype=BF16, device="cuda")
    lens = torch.tensor([100, 0, 156, 256], dtype=torch.int64, device="cuda")
    offs = dispatch.group_offs_from_lens(lens)
    want = torch.cat([a[o : o + n].float() @ w[g].float().T for g, (o, n) in enumerate(zip(offs, lens))])
    for _ in range(3):
        torch.testing.assert_close(
            dispatch.grouped_gemm(a, w, lens, offs, True).float(), want, rtol=2e-2, atol=0.5
        )
    assert len(worded) == 1
    dispatch.grouped_gemm(a, w[:, :128], lens, offs, True)  # another n: another kind
    assert len(worded) == 2
    rows = [row for row in dispatch_report() if row["dispatcher"] == "GroupedGEMMKernelDispatcher"]
    assert sum(row["calls"] for row in rows) == 4  # every call is reported
    GlobalBackendManager.reset()  # also forgets what was kept
    assert not dispatch.GroupedGEMMKernelDispatcher._chosen
    reset_dispatch_report()


def test_only_a_pinned_backend_may_store(pin, monkeypatch):
    """The dispatcher's own choice (default, fallback or tuned) can change between the writes of one ``out``, and the
    first-write rule does not see a write by a backend that only adds: the caller's leave to store reaches a
    pinned backend alone."""
    asked = []
    stub = classmethod(lambda cls, *choices, **kw: asked.append(kw["may_store"]) or kw["may_store"])
    monkeypatch.setattr(dispatch.GroupedGEMMVariableKKernelDispatcher, "dispatch", stub)
    call = (*_operands(), True, torch.zeros(4, 192, 128))
    assert dispatch.grouped_gemm_variable_k_into(*call, may_store=True) is False
    pin(BackendType.FLYDSL)
    assert dispatch.grouped_gemm_variable_k_into(*call, may_store=True) is True
    assert dispatch.grouped_gemm_variable_k_into(*call, may_store=False) is False
    assert asked == [False, True, False]


@needs_gpu
@pytest.mark.parametrize("stores", [True, False])
def test_what_is_recorded_is_what_the_operator_reports(first_write, monkeypatch, stores):
    """PyTorch says whether ``out`` may be replaced (the step's first write, allowed by the caller); the operator says
    whether it was, and only then is the write recorded for the consumer that skips clearing ``out``."""
    asked = []

    def into(*args, may_store, **kw):
        asked.append(may_store)
        return may_store and stores

    monkeypatch.setattr(dispatch, "grouped_gemm_variable_k_into", into)
    call = _operands(device="cuda")
    out = torch.zeros(4, 192, 128, device="cuda")
    write = dict(trans_c=True, out=out, num_cu=None)
    grouped_gemm_variable_k_accum_impl(*call, **write, allow_overwrite=True)  # no consumer has begun a step
    first_write.begin_step()
    grouped_gemm_variable_k_accum_impl(*call, **write)  # the caller does not allow it
    grouped_gemm_variable_k_accum_impl(*call, **write, allow_overwrite=True)
    assert asked == [False, False, True]
    first_write.begin_step()
    recorded = {(out.data_ptr(), out.numel(), out.dtype)} if stores else set()
    assert set(first_write.first_write_slices()) == recorded


def _step(w, lens_of_step, seed, trans_b, fuse="megatron"):
    """The micro-batches of one step through the public op, forward and backward."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    n, k = (w.shape[1], w.shape[2]) if trans_b else (w.shape[2], w.shape[1])
    for lens in lens_of_step:
        rows = sum(lens)
        x, dy = (torch.randn(rows, c, device="cuda", generator=g).to(BF16) for c in (k, n))
        lens = torch.tensor(lens, dtype=torch.int64, device="cuda")
        public_grouped_gemm(x, w, lens, trans_b=trans_b, fuse_bgrad_accum_pattern=fuse).backward(dy)


def _weight(trans_b, fill=0.0):
    shape = (4, 192, 128) if trans_b else (4, 128, 192)
    g = torch.Generator(device="cuda").manual_seed(5)
    w = torch.nn.Parameter(torch.randn(shape, device="cuda", generator=g).to(BF16))
    w.main_grad = torch.full(shape, fill, device="cuda")
    w.grad_added_to_main_grad = False
    return w


@needs_gpu
@pytest.mark.parametrize("trans_b", [True, False])
def test_merged_micro_batches_add_what_separate_ones_add(first_write, monkeypatch, trans_b):
    """Merging is PyTorch's to do and the operator's to ask for. With an operator that asks for it, the wgrads of a
    step's two micro-batches are one product, added to a main_grad that is not zero, and equal to the two products;
    with one that does not, each micro-batch writes."""
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_MERGE", "2")
    into, writes = dispatch.grouped_gemm_variable_k_into, []

    def counted(a, *args, **kw):
        writes.append(a.shape[0])
        return into(a, *args, **kw)

    monkeypatch.setattr(dispatch, "grouped_gemm_variable_k_into", counted)
    step = [[100, 0, 28, 128], [64, 1, 191, 0]]
    got = {}
    for prefers in (True, False):
        monkeypatch.setattr(dispatch, "prefers_merged_writes", lambda lens, p=prefers: p)
        w = _weight(trans_b, fill=3.0)
        first_write.begin_step(writes_per_step=2)
        _step(w, step, seed=11, trans_b=trans_b)
        got[prefers] = w.main_grad
        assert writes == ([512] if prefers else [256, 256])
        writes.clear()
    assert (got[False] - 3.0).abs().max() > 1  # there is a gradient, and it was added
    torch.testing.assert_close(got[True], got[False], rtol=1e-5, atol=1e-3)


@needs_gpu
def test_the_fused_gradient_is_the_returned_one(pin):
    """Written into main_grad or returned: the same product, whichever backend makes it."""
    lens = [[100, 0, 28, 128]]
    for backend in (None, BackendType.HIPBLASLT):
        if backend is not None:
            pin(backend)
        fused, returned = _weight(True, fill=2.0), _weight(True)
        _step(fused, lens, seed=3, trans_b=True)
        _step(returned, lens, seed=3, trans_b=True, fuse=None)
        assert fused.grad_added_to_main_grad and returned.grad.dtype == BF16
        torch.testing.assert_close(fused.main_grad - 2.0, returned.grad.float(), rtol=2**-7, atol=2e-3)
