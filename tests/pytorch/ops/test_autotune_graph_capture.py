###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Auto-tune and a real CUDA graph: the captured call runs the winner of the calls before the capture, and the graph
replays it on new inputs. The timer is the test's, so that a kernel which is not the default wins. What a capture may
not touch (the tuning file, the timer) is tested without a GPU in ``tests/pytorch/core/test_autotune_store.py``."""

import gc

import pytest
import torch

import primus_turbo.pytorch as turbo
from primus_turbo.kernels import _dispatch_cells as dispatch_cells
from primus_turbo.kernels import _tune_store as tune_store
from primus_turbo.kernels.gemm.dispatch_bf16 import GEMMKernelDispatcher
from primus_turbo.kernels.gemm.dispatch_fp8 import GEMMFP8KernelDispatcher
from primus_turbo.kernels.grouped_gemm.dispatch import GroupedGEMMKernelDispatcher
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
BF16 = PrecisionType.BF16_FP16_FP32


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("PRIMUS_TURBO_KERNEL_CELLS", raising=False)
    monkeypatch.delenv("PRIMUS_TURBO_AUTO_TUNE", raising=False)
    dispatch_cells.set_kernel_cells(None)
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield
    dispatch_cells.set_kernel_cells(None)
    GlobalBackendManager.reset()
    reset_dispatch_report()
    gc.collect()  # a graph that is garbage ends the process when it is collected while another one is captured


def name(impl, kwargs):
    return impl.kernel_id(**kwargs) or impl.__name__


@pytest.fixture
def favour(monkeypatch):
    """``favour(dispatcher, winner)``: every candidate runs when it is timed, and ``winner`` is the fastest. Returns the
    list of what is timed."""

    def install(dispatcher, winner=None):
        timed = []

        def profile(cls, backend, **kwargs):
            timed.append(name(backend, kwargs))
            backend.execute(**kwargs)
            return 0.1 if timed[-1] == winner else 1.0

        monkeypatch.setattr(dispatcher, "profile", classmethod(profile))
        dispatcher._cache.clear()
        return timed

    return install


def rows(dispatcher):
    return [
        (r["source"], r.get("kernel"), r.get("tune"))
        for r in dispatch_report()
        if r["dispatcher"] == dispatcher.__name__
    ]


def operands(seed, m=512, n=1024, k=256):
    torch.manual_seed(seed)
    a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda") / 8
    return a, torch.randn(n, k, dtype=torch.bfloat16, device="cuda") / 8


def captured(call, a, b):
    """``replay(x, y)``: the graph of ``call(a, b)``, run on other values."""
    gc.collect()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        out = call(a, b)

    def replay(x, y):
        a.copy_(x)
        b.copy_(y)
        graph.replay()
        torch.cuda.synchronize()
        return out.clone()

    return replay


def close(out, ref):
    torch.testing.assert_close(out.double(), ref, rtol=2e-2, atol=2e-2 * float(ref.abs().max()))


def dense(a, b):
    return turbo.ops.gemm(a, b, trans_b=True)


def candidates(restrict=None):
    a, b = operands(0)
    call = dict(a=a, trans_a=False, b=b, trans_b=True, out_dtype=a.dtype, trans_c=False)
    return [name(impl, call) for impl in GEMMKernelDispatcher._candidates_for(call, restrict)]


def test_a_captured_gemm_runs_the_winner_of_its_warm_up_and_replays_it(favour, monkeypatch):
    """Every implementation that competes for the call wins once, the default included."""
    names = candidates()
    assert "legacy/hipblaslt" in names
    if len(names) == 1:
        pytest.skip("hipBLASLt is the only implementation of this call here")
    GlobalBackendManager.set_auto_tune(True)
    for kernel in names:
        timed = favour(GEMMKernelDispatcher, kernel)
        monkeypatch.setenv("PRIMUS_TURBO_AUTOTUNE_CACHE", "off")
        a, b = operands(1)
        close(dense(a, b), a.double() @ b.double().T)
        assert set(timed) == set(names)

        timed.clear()
        reset_dispatch_report()
        replay = captured(dense, a, b)
        assert rows(GEMMKernelDispatcher) == [("autotune", kernel, {"memory": 1})]
        assert timed == []
        for seed in (2, 3):
            x, y = operands(seed)
            close(replay(x, y), x.double() @ y.double().T)


def test_a_captured_gemm_leaves_the_tuning_file_alone(favour, monkeypatch):
    GlobalBackendManager.set_auto_tune(True)
    kernel = candidates()[-1]
    timed = favour(GEMMKernelDispatcher, kernel)
    a, b = operands(1)
    dense(a, b)
    GEMMKernelDispatcher._cache.clear()
    timed.clear()
    dense(a, b)  # as in a later process: the winner comes from the file
    assert timed == [] and [r[2] for r in rows(GEMMKernelDispatcher)] == [{"fresh": 1, "disk": 1}]

    touched = []
    for method in ("path", "lookup", "records", "signature_lock", "save"):
        monkeypatch.setattr(
            tune_store.TuneStore, method, lambda self, *args, _name=method, **kw: touched.append(_name)
        )
    reset_dispatch_report()
    replay = captured(dense, a, b)
    assert rows(GEMMKernelDispatcher) == [("autotune", kernel, {"memory": 1})]
    assert touched == [] and timed == []
    x, y = operands(2)
    close(replay(x, y), x.double() @ y.double().T)


def test_a_capture_without_a_warm_up_runs_the_default(favour):
    a, b = operands(1)
    dense(a, b)  # not tuned, but hipBLASLt has loaded what it needs, which a capture cannot do
    GlobalBackendManager.set_auto_tune(True)
    timed = favour(GEMMKernelDispatcher)
    reset_dispatch_report()
    replay = captured(dense, a, b)
    assert rows(GEMMKernelDispatcher) == [("default", "legacy/hipblaslt", None)] and timed == []
    x, y = operands(2)
    close(replay(x, y), x.double() @ y.double().T)


def test_a_captured_gemm_of_a_pinned_backend_runs_the_winner_of_that_backend(favour):
    GlobalBackendManager.set_auto_tune(True)
    GlobalBackendManager.set_gemm_backend(BackendType.TRITON, BF16)
    names = candidates(BackendType.TRITON)
    if not names:
        pytest.skip("no Triton kernel for this call here")
    timed = favour(GEMMKernelDispatcher, names[-1])
    a, b = operands(1)
    dense(a, b)
    assert set(timed) == set(names)
    timed.clear()
    reset_dispatch_report()
    replay = captured(dense, a, b)
    assert rows(GEMMKernelDispatcher) == [("user", names[-1], {"memory": 1})] and timed == []
    x, y = operands(2)
    close(replay(x, y), x.double() @ y.double().T)


def test_make_graphed_callables_warms_up_and_captures_a_training_step(favour):
    """The public way to capture forward and backward: its own warm-up iterations tune the three GEMMs."""
    kernel = next((k for k in candidates() if "triton" in k), None)
    if kernel is None:
        pytest.skip("no Triton kernel for this call here")
    GlobalBackendManager.set_auto_tune(True)
    timed = favour(GEMMKernelDispatcher, kernel)

    class Layer(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = torch.nn.Parameter(weight)

        def forward(self, x):
            return turbo.ops.gemm(x, self.weight, trans_b=True)

    a, w = operands(1)
    layer = torch.cuda.make_graphed_callables(Layer(w), (a.clone().requires_grad_(),))
    fresh = {r[1]: r[2]["fresh"] for r in rows(GEMMKernelDispatcher) if "fresh" in (r[2] or {})}
    assert fresh == {kernel: 3} and all(r[0] == "autotune" for r in rows(GEMMKernelDispatcher))
    timed.clear()
    x = operands(2)[0].requires_grad_()
    y = layer(x)
    grad = torch.ones_like(y) / 64
    y.backward(grad)
    close(y, x.double() @ w.double().T)
    close(x.grad, grad.double() @ w.double())
    close(layer.weight.grad, grad.double().T @ x.double())
    assert timed == []


# ---- the dispatchers of the other GEMMs share the rule ----


@pytest.mark.parametrize("dispatcher", [GEMMFP8KernelDispatcher, GroupedGEMMKernelDispatcher])
def test_a_captured_call_of_another_gemm_runs_the_winner_of_its_warm_up(favour, monkeypatch, dispatcher):
    """Every candidate wins once."""
    monkeypatch.setenv("PRIMUS_TURBO_AUTOTUNE_CACHE", "off")  # each round times them all again
    group_lens = torch.tensor([100, 156, 200, 56], device="cuda")
    group_offs = torch.cat([group_lens.new_zeros(1), group_lens.cumsum(0)])

    def run(a, b):
        if dispatcher is GEMMFP8KernelDispatcher:
            return turbo.ops.gemm_fp8(a, b, trans_b=True)
        return turbo.ops.grouped_gemm(a, b.view(4, -1, b.shape[1]), group_lens, group_offs, trans_b=True)

    GlobalBackendManager.set_auto_tune(True)
    a, b = operands(1)
    timed = favour(dispatcher)
    run(a, b)
    names = list(dict.fromkeys(timed))
    for kernel in names:
        timed = favour(dispatcher, kernel)
        run(a, b)
        assert set(timed) == set(names)
        timed.clear()
        reset_dispatch_report()
        replay = captured(run, a, b)
        ((source, _, how),) = rows(dispatcher)
        assert (source, how) == ("autotune", {"memory": 1}) and timed == []
        x, y = operands(2)
        torch.testing.assert_close(replay(x, y), run(x, y), rtol=0, atol=0)
