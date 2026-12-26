###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells in the GEMM dispatch (``kernels/_dispatch_cells.py``): the three selection modes, what
auto-tune times and caches, and the kernel the dispatch report names."""

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo import kernels
from primus_turbo.kernels import _build
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.kernels._dispatch_cells import set_kernel_cells
from primus_turbo.pytorch.core.backend import (
    BackendChoice,
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.ops.gemm import gemm_accum_impl
from primus_turbo.pytorch.ops.gemm.bf16 import (
    _GEMM_BACKENDS,
    CELLS,
    GEMMHipBLASLtBackend,
    GEMMKernelDispatcher,
)
from tests.pytorch.test_utils import get_tolerances

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
if tuple(torch.cuda.get_device_capability()) != (9, 5):
    pytest.skip("the GEMM Cells are validated for gfx950", allow_module_level=True)
HIPBLASLT, HIPKITTENS = "gemm/gfx950/general_hipblaslt", "gemm/gfx950/bf16_nt_hipkittens"
if _build.hipcc() is None and _build.built(kernels.by_id(HIPBLASLT)) is None:
    pytest.skip("needs hipcc to build the native Cells, or a shipped build", allow_module_level=True)
_HK = kernels.by_id(HIPKITTENS)
if _build.built(_HK) is None and not (_HK.root.parent / "3rdparty" / "hipkittens" / "include").is_dir():
    pytest.skip(
        "needs a build of the HipKittens Cell, or the 3rdparty/hipkittens submodule", allow_module_level=True
    )
TRITON = "gemm/gfx950/bf16_persistent_triton"
BF16_GROUP = PrecisionType.BF16_FP16_FP32


FLYDSL = "gemm/gfx950/bf16_nt_one_group_flydsl"


@pytest.fixture(autouse=True)
def only_the_cells_of_this_file(monkeypatch):
    """The tests name the Cell they expect. A Cell added later, maybe with narrower shapes, is no
    candidate here, so adding one edits nothing in this file."""
    real = dispatch_cells._automatic
    monkeypatch.setattr(
        dispatch_cells,
        "_automatic",
        lambda kernel_id: kernel_id in (HIPBLASLT, HIPKITTENS, TRITON, FLYDSL) and real(kernel_id),
    )


@pytest.fixture(autouse=True)
def restore_backend_settings():
    yield
    set_kernel_cells(None)  # also clears the tune caches
    GlobalBackendManager.reset()
    reset_dispatch_report()


def cells(on, backend=None):
    """Cells on (True, or the kernel IDs to use) or off, with a backend pinned or the default one."""
    GlobalBackendManager.reset()
    if backend is not None:
        GlobalBackendManager.set_gemm_backend(backend, BF16_GROUP)
    set_kernel_cells(on)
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


def kernels_run():
    """{kernel ID: calls} of the dense GEMMs since the last reset, from the dispatch report."""
    rows = [row for row in dispatch_report() if row["dispatcher"] == "GEMMKernelDispatcher"]
    out = {}
    for row in rows:
        out[row["kernel"]] = out.get(row["kernel"], 0) + row["calls"]
    return out


def backends_used():
    return {row["backend"] for row in dispatch_report() if row["dispatcher"] == "GEMMKernelDispatcher"}


def kw(a, b, layout="NT", dtype=torch.bfloat16, **more):
    return dict(
        a=a, trans_a=layout[0] == "T", b=b, trans_b=layout[1] == "T", out_dtype=dtype, trans_c=False, **more
    )


@pytest.mark.parametrize("m, n, k", [(512, 1024, 256), (300, 520, 100), (1, 7, 5), (2048, 4096, 2048)])
@pytest.mark.parametrize("layout", ["NT", "NN", "TN"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_the_default_backend_runs_its_cell(m, n, k, layout, dtype):
    """Nothing pinned, Cells on: the operator's forward and its two backward GEMMs (three layouts)
    are dispatched to the default backend as before, and that backend runs its Cell."""
    cells(True)
    forward_and_backward(*operands(m, n, k, layout, dtype), layout, dtype)
    assert backends_used() == {"HIPBLASLT"}
    assert kernels_run() == {HIPBLASLT: 3}


@pytest.mark.parametrize("off", [None, False], ids=["unset", "turned off"])
def test_off_is_the_dispatch_as_it_was(off):
    """The default: no Cell runs but the ones a backend runs by default (``ops/gemm/defaults``), a wrapped backend
    handles what the class it wraps handles, and the backend made of Cells alone handles nothing, so it is no default or
    fallback."""
    cells(off)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    forward_and_backward(a, b, "NT", torch.bfloat16)
    assert backends_used() == {"HIPBLASLT"} and kernels_run() == {"legacy/hipblaslt": 3}
    wrapped = _GEMM_BACKENDS[BackendType.HIPBLASLT].impl
    assert issubclass(wrapped, GEMMHipBLASLtBackend)
    triton = _GEMM_BACKENDS[BackendType.TRITON].impl
    for layout, dtype in (
        ("NT", torch.bfloat16),
        ("NN", torch.float16),
        ("TN", torch.float32),
        ("TT", torch.bfloat16),
    ):
        x, y = operands(64, 48, 32, layout, dtype)
        assert wrapped.can_handle(**kw(x, y, layout, dtype)) == GEMMHipBLASLtBackend.can_handle(
            **kw(x, y, layout, dtype)
        )
        # the Triton backend is its Cell: bf16 and fp16, every layout
        want = None if dtype == torch.float32 else CELLS.cell_backend(TRITON)
        assert triton.select(**kw(x, y, layout, dtype)) is want
    assert not _GEMM_BACKENDS[BackendType.HIPKITTENS].impl.can_handle(**kw(a, b))
    GlobalBackendManager.set_gemm_backend(BackendType.HIPKITTENS, BF16_GROUP)
    with pytest.raises(ValueError, match="cannot handle"):
        turbo.ops.gemm(a, b, False, True, torch.bfloat16)


def test_a_pinned_backend_runs_its_cell_and_its_own_kernel_for_the_rest():
    cells((HIPBLASLT,), BackendType.HIPBLASLT)
    a, b = operands(300, 520, 100, "NT", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"HIPBLASLT"} and kernels_run() == {HIPBLASLT: 1}

    # k beyond the Cell's range: the backend's existing kernel runs, as before
    a, b = operands(64, 96, 20000, "NT", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"HIPBLASLT"} and kernels_run() == {HIPBLASLT: 1, "legacy/hipblaslt": 1}


def refuse(kernel_id, layout):
    def entry(a, b, out):
        raise ValueError(f"{kernel_id} refuses")  # what a Cell does outside its contract

    return entry


@pytest.mark.parametrize("mode", ["default", "backend pin", "kernel pin"])
def test_a_cell_that_refuses_a_call_it_supports_is_an_error_in_every_mode(monkeypatch, mode):
    """Not a silent run of another kernel, which the report would then name wrongly."""
    monkeypatch.setattr(dispatch_cells, "_entry", refuse)
    cells(True, BackendType.HIPBLASLT if mode == "backend pin" else None)
    if mode == "kernel pin":
        GlobalBackendManager.set_gemm_backend(kernel=HIPBLASLT, precision=BF16_GROUP)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    with pytest.raises(RuntimeError, match="general_hipblaslt refused a call"):
        turbo.ops.gemm(a, b, False, True, torch.bfloat16)


def test_a_backend_made_of_cells():
    """HIPKITTENS has no GEMM kernel outside Cells: it can be pinned once Cells are on, and a call
    its Cells do not take is refused the way any pinned backend refuses."""
    cells(True, BackendType.HIPKITTENS)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"HIPKITTENS"} and kernels_run() == {HIPKITTENS: 1}
    refused = {
        "a precision": (operands(512, 258, 136, "NT", torch.float16), "NT", torch.float16),
        "a layout": (operands(512, 258, 136, "NN", torch.bfloat16), "NN", torch.bfloat16),
        "a shape outside the declared ranges": (
            operands(512, 258, 4, "NT", torch.bfloat16),
            "NT",
            torch.bfloat16,
        ),
        "a shape the library refuses": (operands(300, 258, 136, "NT", torch.bfloat16), "NT", torch.bfloat16),
    }
    for what, ((x, y), layout, dtype) in refused.items():
        with pytest.raises(ValueError):
            turbo.ops.gemm(x, y, layout[0] == "T", layout[1] == "T", dtype)
            pytest.fail(f"accepted {what}")


def test_flydsl_can_be_pinned_where_its_cell_covers_the_call():
    """On gfx950 the FLYDSL backend has no dense bf16 kernel of its own; its Cell serves NT."""
    cells(True, BackendType.FLYDSL)
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"FLYDSL"} and kernels_run() == {FLYDSL: 1}


def test_named_cells_are_the_only_ones_used():
    cells((TRITON,))
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    assert kernels_run() == {"legacy/hipblaslt": 1}  # the hipBLASLt Cell is not named
    cells((TRITON,), BackendType.TRITON)
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    assert kernels_run() == {TRITON: 1}
    cells(("gemm/gfx950/no_such_cell",))
    with pytest.raises(Exception, match="no_such_cell"):
        turbo.ops.gemm(a, b, False, True, torch.bfloat16)


def names(candidates):
    return sorted(getattr(c, "kernel", c.__name__) for c in candidates)


def test_auto_tune_times_every_implementation_by_itself():
    """Cells on: the candidates are the existing kernels and each Cell that can run the call, not
    one entry per backend, and none twice (the Triton backend runs the Triton Cell). Cells
    off: the existing kernel of each backend, as before."""
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    cells(True)
    assert names(GEMMKernelDispatcher._tune_candidates(**kw(a, b))) == sorted(
        ["GEMMHipBLASLtBackend", FLYDSL, HIPBLASLT, HIPKITTENS, TRITON]
    )
    # k = 100: below the FlyDSL Cell's range, and not a multiple of 8 for the HipKittens Cell
    x, y = operands(512, 258, 100, "NT", torch.bfloat16)
    assert names(GEMMKernelDispatcher._tune_candidates(**kw(x, y))) == sorted(
        ["GEMMHipBLASLtBackend", HIPBLASLT, TRITON]
    )
    # NN: the hipBLASLt and the Triton Cell have the layout
    x, y = operands(512, 258, 256, "NN", torch.bfloat16)
    assert names(GEMMKernelDispatcher._tune_candidates(**kw(x, y, "NN"))) == sorted(
        ["GEMMHipBLASLtBackend", HIPBLASLT, TRITON]
    )
    # unset, auto-tune takes the Cells all the same; turned off, it times the existing kernels alone
    cells(None)
    assert names(GEMMKernelDispatcher._tune_candidates(**kw(a, b))) == sorted(
        ["GEMMHipBLASLtBackend", FLYDSL, HIPBLASLT, HIPKITTENS, TRITON]
    )
    cells(False)
    assert GEMMKernelDispatcher._tune_candidates(**kw(a, b)) == [
        GEMMHipBLASLtBackend,
        CELLS.cell_backend(TRITON),
    ]
    # a Cell that is not a candidate does not remove the backend that runs it, nor the Cell another one runs by default
    cells((HIPBLASLT,))
    assert names(GEMMKernelDispatcher._tune_candidates(**kw(a, b))) == sorted(
        ["GEMMHipBLASLtBackend", HIPBLASLT, TRITON]
    )


def test_auto_tune_runs_the_winner_and_reports_its_backend():
    cells(True)
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    for _ in range(3):  # the later calls are served from the tune cache
        out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
        torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    winner = GEMMKernelDispatcher._cache.get(GEMMKernelDispatcher.make_key(**kw(a, b)))
    assert winner in GEMMKernelDispatcher._tune_candidates(**kw(a, b))
    rows = [r for r in dispatch_report() if r["dispatcher"] == "GEMMKernelDispatcher"]
    assert {r["source"] for r in rows} == {"autotune"} and sum(r["calls"] for r in rows) == 3
    assert backends_used() == {GEMMKernelDispatcher._enum_for_impl(winner).name}
    assert kernels_run() == {winner.kernel_id(**kw(a, b)): 3}  # the race itself is not counted


def test_auto_tune_never_times_another_kernel_in_place_of_a_cell(monkeypatch):
    """A Cell that fails while it is timed is out of the race. It used to pass the call on, and the
    time of another kernel would have been its result."""
    entry = dispatch_cells._entry
    ran = []

    def broken(kernel_id, layout):
        ran.append(kernel_id)
        return refuse(kernel_id, layout) if kernel_id == HIPKITTENS else entry(kernel_id, layout)

    monkeypatch.setattr(dispatch_cells, "_entry", broken)
    for backend in (GEMMHipBLASLtBackend,):  # the other backends run Cells, through the broken entry
        monkeypatch.setattr(backend, "execute", staticmethod(lambda **kwargs: pytest.fail("ran for a Cell")))
    cells((HIPKITTENS,))
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    monkeypatch.setattr(
        GEMMKernelDispatcher,
        "_tune_candidates",
        classmethod(lambda cls, **kwargs: [CELLS.cell_backend(HIPKITTENS)]),
    )
    assert GEMMKernelDispatcher.tune(**kw(a, b)) is None and set(ran) == {HIPKITTENS}


def test_the_tune_key_has_what_decides_the_implementation():
    """Calls of one shape that different implementations may serve do not share a cached winner."""
    cells(True)
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    wide = torch.zeros((512, 512), dtype=a.dtype, device=a.device)
    wide[:, ::2] = a
    shifted = torch.zeros(a.numel() + 1, dtype=a.dtype, device=a.device)[1:].view_as(a).copy_(a)
    out = torch.zeros((512, 258), dtype=a.dtype, device=a.device)
    calls = {
        "plain": kw(a, b),
        "strided": kw(wide[:, ::2], b),
        "unaligned": kw(shifted, b),
        "accumulate": kw(a, b, inplace_add_to_out=True, out=out),
        "accumulate, fp32": kw(a, b, inplace_add_to_out=True, out=out.float()),
    }
    keys = {name: GEMMKernelDispatcher.make_key(**call) for name, call in calls.items()}
    assert len(set(keys.values())) == len(calls), keys
    assert all("gfx950" in key for key in keys.values())
    assert GEMMKernelDispatcher.make_key(**kw(a.clone(), b.clone())) == keys["plain"]
    # a winner of the plain call that takes contiguous operands only is not used for the strided one
    GlobalBackendManager.set_auto_tune(True)
    GEMMKernelDispatcher._cache.put(keys["plain"], CELLS.cell_backend(HIPKITTENS))
    result = GEMMKernelDispatcher.dispatch(BackendChoice(backend=BackendType.TRITON), **calls["strided"])
    torch.testing.assert_close(result, a @ b.T, **get_tolerances(torch.bfloat16))
    assert HIPKITTENS not in kernels_run()


@pytest.mark.parametrize("on", [None, True], ids=["Cells off", "Cells on"])
def test_auto_tune_of_one_op_does_not_accumulate_the_race(on):
    """With auto-tune asked for this op alone, the race of an accumulating GEMM runs on a scratch
    buffer too: ``out`` receives the product once."""
    cells(on)
    GlobalBackendManager.set_gemm_backend(auto_tune=True, precision=BF16_GROUP)
    a, b = operands(256, 128, 192, "TN", torch.bfloat16)
    out = torch.ones((256, 128), dtype=torch.float32, device="cuda")
    gemm_accum_impl(a, True, b, False, torch.bfloat16, False, out)
    torch.testing.assert_close(out, 1 + a.float().T @ b.float(), rtol=1e-2, atol=1e-2)


def test_a_kernel_id_pins_one_cell():
    """Without the switch: naming a Cell is explicit enough."""
    cells(None)
    assert GlobalBackendManager._parse_backend_choice(TRITON.upper()).kernel == TRITON
    GlobalBackendManager.set_gemm_backend(kernel=TRITON, precision=BF16_GROUP)
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    forward = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(forward, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"TRITON"} and kernels_run() == {TRITON: 1}

    # the pin is that Cell and nothing else: a call it does not take is refused
    GlobalBackendManager.set_gemm_backend(kernel=HIPKITTENS, precision=BF16_GROUP)
    x, y = operands(512, 258, 256, "NN", torch.bfloat16)
    with pytest.raises(ValueError, match="bf16_nt_hipkittens"):
        turbo.ops.gemm(x, y, False, False, torch.bfloat16)
    GlobalBackendManager.set_gemm_backend(kernel="gemm/gfx950/no_such_cell", precision=BF16_GROUP)
    with pytest.raises(Exception, match="no_such_cell"):
        turbo.ops.gemm(a, b, False, True, torch.bfloat16)

    # accumulation into out is a form of the Triton Cell's contract, which the pinned Cell runs; a Cell without that
    # form refuses it like any other call, and nothing runs elsewhere
    GlobalBackendManager.set_gemm_backend(kernel=TRITON, precision=BF16_GROUP)
    GlobalBackendManager.set_auto_tune(True)  # not even timed for it
    out = torch.ones((512, 258), dtype=torch.float32, device="cuda")
    gemm_accum_impl(a, False, b, True, torch.bfloat16, False, out)
    torch.testing.assert_close(out, 1 + (a @ b.T).float(), **get_tolerances(torch.bfloat16))
    assert kernels_run() == {TRITON: 2}
    GlobalBackendManager.set_gemm_backend(kernel=HIPKITTENS, precision=BF16_GROUP)
    out = torch.zeros((512, 258), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="does not accumulate"):
        gemm_accum_impl(a, False, b, True, torch.bfloat16, False, out)
    assert not out.any() and kernels_run() == {TRITON: 2}


def test_cells_compete_without_records_when_they_can_be_built_here(monkeypatch):
    from primus_turbo.kernels import _records as records

    monkeypatch.setattr(records, "evidence", lambda *a, **k: pytest.fail("the dispatch read the records"))
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    cells(True)
    assert HIPBLASLT in names(GEMMKernelDispatcher._tune_candidates(**kw(a, b)))
    real = kernels.available
    monkeypatch.setattr(kernels, "available", lambda cell: cell.kernel_id != HIPBLASLT and real(cell))
    cells(True)
    assert HIPBLASLT not in names(GEMMKernelDispatcher._tune_candidates(**kw(a, b)))
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    assert kernels_run() == {"legacy/hipblaslt": 1}
    cells((HIPBLASLT,))
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    assert kernels_run() == {HIPBLASLT: 1}


def test_a_kernel_pin_is_refused_by_a_dispatcher_without_cells():
    from primus_turbo.kernels._dispatch import AutoKernelDispatcher

    with pytest.raises(ValueError, match="has no Kernel Cells"):
        AutoKernelDispatcher.dispatch(
            BackendChoice(backend=BackendType.HIPBLASLT), BackendChoice(kernel=TRITON)
        )


def test_supports_keeps_a_cell_out_before_it_is_called(monkeypatch):
    def never(kernel_id, layout):
        raise AssertionError(f"{kernel_id} was called")

    cells(True, BackendType.FLYDSL)
    monkeypatch.setattr(dispatch_cells, "_entry", never)
    a, b = operands(512, 258, 200, "NT", torch.bfloat16)  # inside the Cell's shapes, k not a multiple of 64
    assert not _GEMM_BACKENDS[BackendType.FLYDSL].impl.can_handle(**kw(a, b))
    with pytest.raises(ValueError, match="cannot handle"):
        turbo.ops.gemm(a, b, False, True, torch.bfloat16)


def test_accumulation_into_out_runs_on_the_existing_kernel():
    cells(True)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    out = torch.zeros((512, 258), dtype=torch.bfloat16, device="cuda")
    wrapped = _GEMM_BACKENDS[BackendType.HIPBLASLT].impl
    accumulate = dict(**kw(a, b), inplace_add_to_out=True, out=out)
    assert wrapped.select(**accumulate) is GEMMHipBLASLtBackend
    wrapped.execute(**accumulate)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert not _GEMM_BACKENDS[BackendType.HIPKITTENS].impl.can_handle(
        **kw(a, b), inplace_add_to_out=True, out=out
    )


def test_the_transposed_output():
    """trans_c: the [n, m] result, computed by the Cell as the product of the exchanged operands."""
    cells(True)
    a, b = operands(300, 520, 100, "NT", torch.bfloat16)
    kwargs = dict(a=a, trans_a=False, b=b, trans_b=True, out_dtype=torch.bfloat16, trans_c=True)
    wrapped = _GEMM_BACKENDS[BackendType.HIPBLASLT].impl
    assert wrapped.select(**kwargs) is CELLS.cell_backend(HIPBLASLT)
    torch.testing.assert_close(wrapped.execute(**kwargs), (a @ b.T).T, **get_tolerances(torch.bfloat16))


# ---- the Triton GEMM, which runs its Cell for every call ----


@pytest.mark.parametrize("on", [None, True], ids=["Cells off", "Cells on"])
def test_the_triton_backend_runs_its_cell_whatever_the_switch(on):
    """Forward and backward of a linear layer: NT, NN and TN."""
    cells(on, BackendType.TRITON)
    forward_and_backward(*operands(300, 520, 100, "NT", torch.bfloat16), "NT", torch.bfloat16)
    assert backends_used() == {"TRITON"} and kernels_run() == {TRITON: 3}


@pytest.mark.parametrize("m, n, k", [(300, 520, 100), (513, 1025, 3585), (4700, 4800, 96)])
def test_the_triton_backend_keeps_its_whole_contract(m, n, k):
    """What the Cell's harness has no form for still works through the backend."""
    a, b = operands(m, n, k, "NT", torch.bfloat16)
    ref = a.double() @ b.double().T
    close = dict(rtol=1e-2, atol=float(ref.abs().max()) / 128)
    bf16, fp32 = torch.bfloat16, torch.float32

    triton = _GEMM_BACKENDS[BackendType.TRITON].impl
    names = ("a", "trans_a", "b", "trans_b", "out_dtype", "trans_c")

    def check(want, *args, **kwargs):
        torch.testing.assert_close(triton.execute(**dict(zip(names, args)), **kwargs).double(), want, **close)

    check(ref, a, False, b, True, bf16, False)
    check(ref, a, False, b, True, fp32, False)
    check(ref.T, a, False, b, True, bf16, True)
    check(ref, a, False, b.T, False, bf16, False)  # NN on NT storage: K contiguous in both
    check(ref, a.T.contiguous(), True, b, True, bf16, False)  # both transposed
    check((a[:1].double() @ b.double().T).expand(m, n), a[:1].expand(m, k), False, b, True, bf16, False)
    for trans_c, shape in ((False, (m, n)), (True, (n, m))):
        out = torch.ones(shape, dtype=fp32, device="cuda")
        want = 1 + (ref.T if trans_c else ref)
        check(want, a, False, b, True, bf16, trans_c, inplace_add_to_out=True, out=out)
        torch.testing.assert_close(out.double(), want, **close)


def test_non_contiguous_operands_through_the_operator():
    cells(None, BackendType.TRITON)
    m, n, k = 300, 520, 100
    a, b = operands(m, n, k, "NT", torch.bfloat16)
    wide = torch.zeros((m, 3 * k), dtype=a.dtype, device=a.device)
    wide[:, ::3] = a
    stored_kn = b.T.contiguous()
    want = a @ b.T
    for x, y in ((wide[:, ::3], b), (a, stored_kn.T), (wide[:, ::3], stored_kn.T)):
        x, y = x.detach().requires_grad_(), y.detach().requires_grad_()
        out = turbo.ops.gemm(x, y, False, True, torch.bfloat16)
        torch.testing.assert_close(out, want, **get_tolerances(torch.bfloat16))
        out.backward(torch.ones_like(out))
        torch.testing.assert_close(x.grad, b.sum(0).expand(m, k), rtol=5e-2, atol=5e-2)
    assert kernels_run() == {TRITON: 9}  # 3 forwards and their 6 gradients


@pytest.mark.parametrize(
    "pin",
    [dict(backend=BackendType.TRITON), dict(kernel=TRITON), dict(kernel=HIPKITTENS)],
    ids=["backend", "kernel", "native kernel"],
)
def test_a_captured_graph_replays_the_cell(pin):
    """Forward in a CUDA / HIP graph: new operand values, the same kernel, the new product."""
    cells(None)
    GlobalBackendManager.set_gemm_backend(precision=BF16_GROUP, **pin)
    a, b = operands(512, 1024, 256, "NT", torch.bfloat16)
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)  # compiled and loaded before the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    x, y = operands(512, 1024, 256, "NT", torch.bfloat16, seed=7)
    a.copy_(x), b.copy_(y)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x @ y.T, **get_tolerances(torch.bfloat16))
    assert set(kernels_run()) == {pin.get("kernel", TRITON)}
