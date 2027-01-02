###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` and FakeTensor behaviour of the two mutating custom ops of the two-segment MXFP6 GEMM:
``gemm_fp6_cat_out_impl`` (the op) and ``_gemm_tilescale_cat_out`` (the private kernel op behind its FLYDSL_HYBRID
entry). Both write ``out`` and ``h`` and return nothing.

Host only (CPU / meta tensors, no GPU): the schema declares exactly ``out`` and ``h`` as written, the registered
fakes have the real ops' signatures, the ops accept every argument under FakeTensorMode and leave the tensors they are
given as they were, and a function that allocates
``out`` and ``h`` and calls the op traces with ``fullgraph=True`` and runs through the functionalized graph (on meta
tensors, whose kernel is the fake).

gfx950 (skipped elsewhere): the compiled run writes what the eager run writes, bit for bit, for the FLYDSL entry on
AITER's layout, the FLYDSL_HYBRID entry on tilescale operands and the kernel op itself.
"""

import inspect

import pytest
import torch

from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_cat_impl as cat
from primus_turbo.pytorch.kernels.gemm import gemm_tilescale_impl as impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import mxfp6_pack_role
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    quantize_mxfp6_row,
)

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="MXFP6 GEMMs require gfx950"
)

HYBRID = BackendType.FLYDSL_HYBRID
OP_NAMES = ["gemm_fp6_cat_out_impl", "_gemm_tilescale_cat_out"]
# the op takes the layout and the config's default backend after k2, the kernel op does not
_OP_TAIL = {"gemm_fp6_cat_out_impl": ("tilescale", HYBRID.value), "_gemm_tilescale_cat_out": ()}
# (a, a_scale, b, b_scale, a2, a2_scale, b2, b2_scale, bias, x, gate): the operands, then ``out``, ``h``, ``k``, ``k2``
_N_IN = 11


def _op(name):
    return getattr(torch.ops.primus_turbo, name).default


# ── host only ─────────────────────────────────────────────────────────────────────────────────────────────────


def _host_operands(device, m=256, n=256, k=768, k2=768, batch=8):
    """The smallest shape both segments allow, with every buffer of the size the op expects (the values are never
    read)."""
    u8 = lambda nbytes: torch.zeros(nbytes, dtype=torch.uint8, device=device)  # noqa: E731
    bf = lambda *shape: torch.zeros(*shape, dtype=torch.bfloat16, device=device)  # noqa: E731
    return [
        u8(m * k * 3 // 4), u8(m * k // 32), u8(n * k * 3 // 4), u8(n * k // 32),
        u8(m * k2 * 3 // 4), u8(m * k2 // 32), u8(n * k2 * 3 // 4), u8(n * k2 // 32),
        bf(n), bf(m, n), bf(batch, 3 * n)[:, :n], bf(m, n), bf(m, n), k, k2,
    ]  # fmt: skip


@pytest.mark.parametrize("name", OP_NAMES)
def test_the_op_writes_out_and_h_and_nothing_else(name):
    """Functionalization copies exactly the arguments the schema marks as written: ``out`` and ``h``."""
    schema = _op(name)._schema
    written = [arg.name for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write]
    assert written == ["out", "h"]
    assert len(schema.returns) == 0


@pytest.mark.parametrize("name", OP_NAMES)
def test_the_fake_has_the_signature_of_the_real_op(name):
    """``register_fake`` was given a function with the real op's parameters, defaults included. The ops return nothing,
    so torch supplies a fake of its own when none is registered and no behaviour tells the two apart: the registered
    function is compared with the real one directly. The test is stricter than torch, which passes every argument of
    the schema and only fails on a parameter the fake lacks or names differently."""
    op = {
        "gemm_fp6_cat_out_impl": cat.gemm_fp6_cat_out_impl,
        "_gemm_tilescale_cat_out": impl._gemm_tilescale_cat_out,
    }
    real = inspect.signature(op[name]._init_fn).parameters.values()
    fake = inspect.signature(op[name]._abstract_fn).parameters.values()
    assert [(p.name, p.default) for p in fake] == [(p.name, p.default) for p in real]


@pytest.mark.parametrize("name", OP_NAMES)
def test_fake_tensors(name):
    """Under FakeTensorMode the op returns nothing, takes the optional arguments of the real op, and leaves its
    arguments' shapes, dtypes and strides alone (it validates and launches nothing)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    op, ops = _op(name), _host_operands("cpu")
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:
        fakes = [mode.from_tensor(t) if isinstance(t, torch.Tensor) else t for t in ops]
        meta = lambda: [(t.shape, t.dtype, t.stride(), t.device) for t in fakes[:-2]]  # noqa: E731
        before = meta()
        assert op(*fakes) is None
        if _OP_TAIL[name]:
            assert op(*fakes, *_OP_TAIL[name]) is None
            assert op(*fakes, "aiter", BackendType.FLYDSL.value) is None
        assert meta() == before


@pytest.mark.parametrize("name", OP_NAMES)
def test_traces_under_compile_without_graph_breaks(name):
    """A function that allocates ``out`` and ``h`` and calls the op compiles with ``fullgraph=True`` and runs through
    the functionalized graph; on meta tensors the kernel is the fake, so its outputs are the allocations' shapes."""
    op, ops = _op(name), _host_operands("meta")
    m, n = ops[9].shape

    def fn(*ins):
        out, h = torch.empty_like(ins[9]), torch.empty_like(ins[9])
        op(*ins[:_N_IN], out, h, ops[13], ops[14], *_OP_TAIL[name])
        return out * 2, h * 2

    for res in torch.compile(fn, backend="aot_eager", fullgraph=True)(*ops[:_N_IN]):
        assert res.shape == (m, n) and res.dtype == torch.bfloat16 and res.device.type == "meta"


# ── gfx950 ────────────────────────────────────────────────────────────────────────────────────────────────────

_GPU_SHAPE = (1024, 3072, 3072, 12288, 4)  # (M, N, K, K2, gate rows): served by the two-segment kernel


@pytest.fixture
def _clean():
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield
    GlobalBackendManager.reset()
    reset_dispatch_report()


def _gpu_operands(layout, seed=0):
    """The operands of the op packed for ``layout`` (the packs of the same data in either layout)."""
    m, n, k, k2, batch = _GPU_SHAPE
    g = torch.Generator(device="cuda").manual_seed(seed)
    bf = torch.bfloat16
    xa = torch.randn(m, k, device="cuda", generator=g).to(bf)
    xm = torch.randn(m, k2, device="cuda", generator=g).to(bf)
    wa = (torch.randn(n, k, device="cuda", generator=g) * 0.02).to(bf)
    wm = (torch.randn(n, k2, device="cuda", generator=g) * 0.02).to(bf)
    bias = torch.randn(n, device="cuda", generator=g).to(bf)
    x = torch.randn(m, n, device="cuda", generator=g).to(bf)
    gate = (0.1 * torch.randn(batch, 3 * n, device="cuda", generator=g)).to(bf)[:, 2 * n :]
    role_a, role_b = mxfp6_pack_role(layout, True), mxfp6_pack_role(layout, False)
    packs = []
    for xx, ww in ((xa, wa), (xm, wm)):
        a, sa = quantize_mxfp6_row(xx, role_a)
        b, sb = quantize_mxfp6_row(ww, role_b)
        packs += [a, sa, b, sb]
    return (*packs, bias, x, gate)


def _into_fresh_outputs(call):
    """A function of the operands that allocates ``out`` and ``h``, has ``call(*operands, out, h)`` fill them and
    returns both (doubled, so that the result is not the mutated buffer itself)."""

    def run(*ins):
        out, h = torch.empty_like(ins[9]), torch.empty_like(ins[9])
        call(*ins[:_N_IN], out, h)
        return out * 2, h * 2

    return run


@requires_gfx950
@pytest.mark.parametrize(
    "layout, default_backend", [("aiter", None), ("tilescale", HYBRID.value)], ids=["flydsl_aiter", "hybrid"]
)
def test_the_op_compiled_writes_what_the_eager_op_writes(_clean, layout, default_backend):
    """``gemm_fp6_cat_out_impl`` on AITER's layout (the FLYDSL entry: two native GEMMs and the torch epilogue) and on
    tilescale operands (the two-segment kernel), compiled and eager, same bits."""
    _, _, k, k2, _ = _GPU_SHAPE
    ins = _gpu_operands(layout)
    run = _into_fresh_outputs(lambda *args: cat.gemm_fp6_cat_out_impl(*args, k, k2, layout, default_backend))
    want = run(*ins)
    got = torch.compile(run, fullgraph=True)(*ins)
    for g, w in zip(got, want):
        assert torch.equal(g, w)


@requires_gfx950
def test_the_kernel_op_compiled_writes_what_the_eager_op_writes(_clean):
    """The private kernel op on tilescale operands, compiled and eager, same bits."""
    _, _, k, k2, _ = _GPU_SHAPE
    ins = _gpu_operands("tilescale")
    run = _into_fresh_outputs(lambda *args: impl._gemm_tilescale_cat_out(*args, k, k2))
    want = run(*ins)
    got = torch.compile(run, fullgraph=True)(*ins)
    for g, w in zip(got, want):
        assert torch.equal(g, w)
