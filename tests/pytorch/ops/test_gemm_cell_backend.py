###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Kernel Cells in the GEMM dispatch: each backend offers the Cells of its technology before its
own kernel, once ``PRIMUS_TURBO_KERNEL_CELLS`` turns them on (``kernels/gemm/gemm_cell.py``)."""

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo import kernels
from primus_turbo.kernels import _build
from primus_turbo.pytorch.core.backend import (
    BackendChoice,
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.kernels.gemm import gemm_cell
from primus_turbo.pytorch.kernels.gemm.gemm_cell import (
    cell_calls,
    reset_cell_calls,
    set_kernel_cells,
)
from primus_turbo.pytorch.kernels.gemm.gemm_impl import (
    _GEMM_BACKENDS,
    GEMMHipBLASLtBackend,
    GEMMKernelDispatcher,
    GEMMTritonBackend,
)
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


FLYDSL = "gemm/gfx950/bf16_nt_one_group_flydsl"


@pytest.fixture(autouse=True)
def restore_backend_settings():
    yield
    set_kernel_cells(None)  # also clears the tune caches
    GlobalBackendManager.reset()
    reset_dispatch_report()
    reset_cell_calls()


def cells(on, backend=None):
    """Cells on (True, or the kernel IDs to use) or off, with a backend pinned or the default one."""
    GlobalBackendManager.reset()
    if backend is not None:
        GlobalBackendManager.set_gemm_backend(backend, BF16_GROUP)
    set_kernel_cells(on)
    reset_dispatch_report()
    reset_cell_calls()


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
    assert cell_calls() == {HIPBLASLT: 3}


def test_off_is_the_dispatch_as_it_was():
    """The default: no Cell runs, a wrapped backend handles what the class it wraps handles, and the
    backend made of Cells handles nothing, so it is no default, fallback or auto-tune candidate."""
    cells(None)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    forward_and_backward(a, b, "NT", torch.bfloat16)
    assert backends_used() == {"HIPBLASLT"} and cell_calls() == {}
    for backend, existing in (
        (BackendType.HIPBLASLT, GEMMHipBLASLtBackend),
        (BackendType.TRITON, GEMMTritonBackend),
    ):
        wrapped = _GEMM_BACKENDS[backend].impl
        assert issubclass(wrapped, existing)
        for layout, dtype in (("NT", torch.bfloat16), ("NN", torch.float16), ("TN", torch.float32)):
            x, y = operands(64, 48, 32, layout, dtype)
            assert wrapped.can_handle(**kw(x, y, layout, dtype)) == existing.can_handle(
                **kw(x, y, layout, dtype)
            )
    assert not _GEMM_BACKENDS[BackendType.HIPKITTENS].impl.can_handle(**kw(a, b))
    GlobalBackendManager.set_gemm_backend(BackendType.HIPKITTENS, BF16_GROUP)
    with pytest.raises(ValueError, match="cannot handle"):
        turbo.ops.gemm(a, b, False, True, torch.bfloat16)


def test_a_pinned_backend_runs_its_cell_and_its_own_kernel_for_the_rest():
    cells(True, BackendType.TRITON)
    a, b = operands(300, 520, 100, "NT", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"TRITON"} and cell_calls() == {TRITON: 1}

    # NN is not a layout of the Triton Cell: the backend's existing kernel runs, as before
    a, b = operands(300, 520, 100, "NN", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, False, torch.bfloat16)
    torch.testing.assert_close(out, a @ b, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"TRITON"} and cell_calls() == {TRITON: 1}


def test_a_cell_that_refuses_passes_the_call_to_the_existing_kernel(monkeypatch):
    def refuse(kernel_id, layout):
        def entry(a, b, out):
            raise ValueError(f"{kernel_id} refuses")  # what a Cell does outside its contract

        return entry

    monkeypatch.setattr(gemm_cell, "_entry", refuse)
    cells(True)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"HIPBLASLT"} and cell_calls() == {}


def test_a_backend_made_of_cells():
    """HIPKITTENS has no GEMM kernel outside Cells: it can be pinned once Cells are on, and a call
    its Cells do not take is refused the way any pinned backend refuses."""
    cells(True, BackendType.HIPKITTENS)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"HIPKITTENS"} and cell_calls() == {HIPKITTENS: 1}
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
    assert backends_used() == {"FLYDSL"} and cell_calls() == {FLYDSL: 1}


def test_named_cells_are_the_only_ones_used():
    cells((TRITON,))
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    assert backends_used() == {"HIPBLASLT"} and cell_calls() == {}  # the hipBLASLt Cell is not named
    cells((TRITON,), BackendType.TRITON)
    turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    assert cell_calls() == {TRITON: 1}
    cells(("gemm/gfx950/no_such_cell",))
    with pytest.raises(Exception, match="no_such_cell"):
        turbo.ops.gemm(a, b, False, True, torch.bfloat16)


def names(candidates):
    return sorted(getattr(c, "kernel", c.__name__) for c in candidates)


def test_auto_tune_times_every_implementation_by_itself():
    """Cells on: the candidates are the existing kernels and each Cell that can run the call, not
    one entry per backend. Cells off: the registered backends, as before."""
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    cells(True)
    assert names(GEMMKernelDispatcher._tune_candidates(**kw(a, b))) == sorted(
        ["GEMMHipBLASLtBackend", "GEMMTritonBackend", FLYDSL, HIPBLASLT, HIPKITTENS, TRITON]
    )
    # k = 100: below the FlyDSL Cell's range, and not a multiple of 8 for the HipKittens Cell
    x, y = operands(512, 258, 100, "NT", torch.bfloat16)
    assert names(GEMMKernelDispatcher._tune_candidates(**kw(x, y))) == sorted(
        ["GEMMHipBLASLtBackend", "GEMMTritonBackend", HIPBLASLT, TRITON]
    )
    # NN: only the hipBLASLt Cell has the layout
    x, y = operands(512, 258, 256, "NN", torch.bfloat16)
    assert names(GEMMKernelDispatcher._tune_candidates(**kw(x, y, "NN"))) == sorted(
        ["GEMMHipBLASLtBackend", "GEMMTritonBackend", HIPBLASLT]
    )
    cells(None)
    off = GEMMKernelDispatcher._tune_candidates(**kw(a, b))
    assert off == [e.impl for e in _GEMM_BACKENDS.values() if e.autotune and e.impl.can_handle(**kw(a, b))]
    assert names(off) == ["GEMMHipBLASLtBackendWithCells", "GEMMTritonBackendWithCells"]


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
    if hasattr(winner, "kernel"):  # a Cell won: it served the calls after the race
        assert cell_calls()[winner.kernel] >= 3


def test_a_cached_winner_that_refuses_a_later_call_is_not_the_end(monkeypatch):
    """The tune cache is keyed by shape, so a Cell that won a shape can meet a call of that shape
    it does not take: the call goes to the first backend that handles it."""
    cells(True)
    GlobalBackendManager.set_auto_tune(True)
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    GEMMKernelDispatcher._cache.put(
        GEMMKernelDispatcher.make_key(**kw(a, b)), gemm_cell.cell_backend(HIPKITTENS)
    )

    def refuse(kernel_id, layout):
        def entry(a, b, out):
            raise ValueError(f"{kernel_id} refuses")

        return entry

    monkeypatch.setattr(gemm_cell, "_entry", refuse)
    out = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert cell_calls() == {}


def test_a_kernel_id_pins_one_cell():
    """Without the switch: naming a Cell is explicit enough."""
    cells(None)
    assert GlobalBackendManager._parse_backend_choice(TRITON.upper()).kernel == TRITON
    GlobalBackendManager.set_gemm_backend(kernel=TRITON, precision=BF16_GROUP)
    a, b = operands(512, 258, 256, "NT", torch.bfloat16)
    forward = turbo.ops.gemm(a, b, False, True, torch.bfloat16)
    torch.testing.assert_close(forward, a @ b.T, **get_tolerances(torch.bfloat16))
    assert backends_used() == {"TRITON"} and cell_calls() == {TRITON: 1}

    # the pin is that Cell and nothing else: a call it does not take is refused
    x, y = operands(512, 258, 256, "NN", torch.bfloat16)
    with pytest.raises(ValueError, match="bf16_nt_persistent_triton"):
        turbo.ops.gemm(x, y, False, False, torch.bfloat16)
    GlobalBackendManager.set_gemm_backend(kernel="gemm/gfx950/no_such_cell", precision=BF16_GROUP)
    with pytest.raises(Exception, match="no_such_cell"):
        turbo.ops.gemm(a, b, False, True, torch.bfloat16)

    # accumulation into out is not a call Cells take: dispatched as if nothing were pinned
    GlobalBackendManager.set_gemm_backend(kernel=TRITON, precision=BF16_GROUP)
    out = torch.zeros((512, 258), dtype=torch.bfloat16, device="cuda")
    GEMMKernelDispatcher.dispatch(
        BackendChoice(backend=BackendType.HIPBLASLT),
        GlobalBackendManager.get_gemm_backend(BF16_GROUP),
        **kw(a, b),
        inplace_add_to_out=True,
        out=out,
    )
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert cell_calls() == {TRITON: 1}


def test_a_kernel_pin_is_refused_by_a_dispatcher_without_cells():
    from primus_turbo.pytorch.core.backend import AutoKernelDispatcher

    with pytest.raises(ValueError, match="has no Kernel Cells"):
        AutoKernelDispatcher.dispatch(
            BackendChoice(backend=BackendType.HIPBLASLT), BackendChoice(kernel=TRITON)
        )


def test_supports_keeps_a_cell_out_before_it_is_called(monkeypatch):
    def never(kernel_id, layout):
        raise AssertionError(f"{kernel_id} was called")

    cells(True, BackendType.FLYDSL)
    monkeypatch.setattr(gemm_cell, "_entry", never)
    a, b = operands(512, 258, 200, "NT", torch.bfloat16)  # inside the Cell's shapes, k not a multiple of 64
    assert not _GEMM_BACKENDS[BackendType.FLYDSL].impl.can_handle(**kw(a, b))
    with pytest.raises(ValueError, match="cannot handle"):
        turbo.ops.gemm(a, b, False, True, torch.bfloat16)


def test_accumulation_into_out_runs_on_the_existing_kernel():
    cells(True)
    a, b = operands(512, 258, 136, "NT", torch.bfloat16)
    out = torch.zeros((512, 258), dtype=torch.bfloat16, device="cuda")
    wrapped = _GEMM_BACKENDS[BackendType.HIPBLASLT].impl
    wrapped.execute(**kw(a, b), inplace_add_to_out=True, out=out)
    torch.testing.assert_close(out, a @ b.T, **get_tolerances(torch.bfloat16))
    assert cell_calls() == {}
    assert not _GEMM_BACKENDS[BackendType.HIPKITTENS].impl.can_handle(
        **kw(a, b), inplace_add_to_out=True, out=out
    )


def test_the_transposed_output():
    """trans_c: the [n, m] result, computed by the Cell as the product of the exchanged operands."""
    cells(True)
    a, b = operands(300, 520, 100, "NT", torch.bfloat16)
    kwargs = dict(a=a, trans_a=False, b=b, trans_b=True, out_dtype=torch.bfloat16, trans_c=True)
    out = _GEMM_BACKENDS[BackendType.HIPBLASLT].impl.execute(**kwargs)
    torch.testing.assert_close(out, (a @ b.T).T, **get_tolerances(torch.bfloat16))
    assert cell_calls() == {HIPBLASLT: 1}
