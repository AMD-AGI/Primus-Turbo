###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo/kernels/_dispatch_cells.py``: a Cell that cannot be loaded here (its native build fails) is tried
once per process and leaves a backend that runs the same kernel compiled otherwise in the race. Host-only: the Cell,
its words and its backend are stand-ins."""

from types import SimpleNamespace

import pytest

from primus_turbo import kernels
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.kernels._dispatch import BackendEntry, KernelBackend

CELL = "gemm/gfx950/fake_mxfp8_hip"
CALL = dispatch_cells.Call("gfx950", "NT", "mxfp8_e4m3", (("m", 256), ("n", 256), ("k", 512)))


class _Words(dispatch_cells.Cells):
    operator, harness = "gemm", "gemm_mxfp8"

    def calls(self, **kwargs):
        return (CALL,)


class _Turbo(KernelBackend):
    """A backend whose own kernel is the Cell's, compiled into the package."""

    technology = "hip"

    @staticmethod
    def kernel_id(**kwargs):
        return CELL

    @classmethod
    def always(cls, **kwargs):
        return cls


@pytest.fixture
def build(monkeypatch):
    """``{"fails": bool}``, and the layouts the Cell's entry was asked for."""
    state, asked = {"fails": True}, []

    def entry(cell, layout=None):
        asked.append(layout)
        if state["fails"]:
            raise RuntimeError("hipcc: the build failed")
        return lambda *operands, **form: None

    monkeypatch.setattr(kernels, "entry", entry)
    cell = SimpleNamespace(backend="hip", harness="gemm_mxfp8")
    monkeypatch.setattr(dispatch_cells, "_cell", lambda k: SimpleNamespace(kernel_id=k, **vars(cell)))
    monkeypatch.setattr(dispatch_cells, "_of_backend", lambda *a: (CELL,) if a[3] == "hip" else ())
    monkeypatch.setattr(dispatch_cells, "_technologies", lambda *a: ("hip",))
    monkeypatch.setattr(dispatch_cells, "_supported", lambda kernel_id, call: True)
    monkeypatch.setattr(dispatch_cells, "_automatic", lambda kernel_id, call: True)
    dispatch_cells.set_kernel_cells(True)
    yield state, asked
    dispatch_cells.set_kernel_cells(None)


def test_a_cell_that_does_not_load_is_tried_once(build):
    state, asked = build
    assert not dispatch_cells._loads(CELL, "NT") and not dispatch_cells._loads(CELL, "NT")
    with pytest.raises(RuntimeError, match="the build failed"):  # where it was to run, the error
        dispatch_cells._entry(CELL, "NT")
    assert asked == ["NT"]
    dispatch_cells.set_kernel_cells(True)  # forgets it
    state["fails"] = False
    assert dispatch_cells._loads(CELL, "NT") and asked == ["NT", "NT"]


def test_the_backend_runs_its_own_kernel_when_the_cell_does_not_load(build):
    state, asked = build
    words, backends = _Words(), {"TURBO": BackendEntry(_Turbo)}
    assert words.tune_candidates(backends) == [_Turbo]
    assert words.tune_candidates(backends) == [_Turbo] and asked == ["NT"]
    dispatch_cells.set_kernel_cells(True)
    state["fails"] = False
    found = words.tune_candidates(backends)  # the Cell competes, and the same kernel is not timed twice
    assert len(found) == 1 and found[0] is not _Turbo and found[0].kernel == CELL
