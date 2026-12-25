###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 fused MLP (``mlp_fp6``) tests.

Host tests run everywhere: the custom ops get a CPU kernel here, and the packers, the GEMM and the activation
prologue they call are replaced by host code (the reference quantizer, a dequantised GEMM, the ATen GELU), so what is
checked is the composition: which packer writes which operand in which layout, what is saved for backward, and that
the fused chain equals the unfused ``gemm_fp6`` -> bias -> GELU -> ``gemm_fp6`` chain it replaces. Kernel tests need
gfx950 and skip elsewhere: the fused op against that unfused chain at real Flux shapes, error ratios against an
fp32 reference for the output and every gradient.

``fuse_bgrad_accum_pattern="megatron"`` (the weight and fc1 bias gradients go to ``main_grad``) is tested the same
way: on the host that the gradients land in the buffers as the default path returns them, added (beta = 1) or stored
(beta = 0), that each op argument has its fake, and that bad operands are refused; on gfx950 that the output, the
input gradient and every ``main_grad`` are bit-identical to a reference composition, ported below as Primus's Megatron
MXFP6 extension composes the block (its MLP Function with the weight-gradient and bias-gradient helpers) from the same
Turbo packers and GEMMs, including a second microbatch accumulating on the first.
"""

import importlib

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

import primus_turbo.common.envs as envs
from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    Format,
    ScalingGranularity,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import fp6_a6w6_kernel_set as a6w6set
from primus_turbo.pytorch.kernels.gemm import mlp_fp6_impl as impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    Mxfp6Plan,
    gemm_fp6_impl,
    gemm_fp6_out_impl,
    mxfp6_linear_plan,
    mxfp6_pack_role,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6Prologue,
    mxfp6_col_sum_rows,
    mxfp6_pack_sizes,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
)
from primus_turbo.pytorch.ops.gemm_fp6 import gemm_fp6
from primus_turbo.pytorch.ops.mlp_fp6 import mlp_fp6
from tests.pytorch.ops.determinism_helper import (  # noqa: F401  (_det_seed: fixture)
    _det_seed,
    check_determinism,
    make_generator,
    randn,
)
from tests.pytorch.ref.quantization_ref import (
    dequantize_mxfp6_ref,
    mxfp6_apply_prologue_ref,
    quantize_mxfp6_ref,
)
from tests.pytorch.test_utils import relative_error

# `primus_turbo.pytorch.ops.<name>` is the function (the package re-exports it over the submodule): the modules
# the tests patch come from sys.modules.
OPS_MLP = importlib.import_module("primus_turbo.pytorch.ops.mlp_fp6")
OPS_GEMM = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp6")

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 kernels require gfx950"
)

AITER_CFG = Float6QuantConfig(operand_layout="aiter")
BF16 = torch.bfloat16


# ── the custom ops on CPU ───────────────────────────────────────────────────────────────────────────────────

_cpu_kernels_registered = False


def _register_cpu_kernels():
    """Give the (cuda-only) ops a CPU kernel that runs their plain bodies, so the host tests go through the real
    schemas and the real dispatcher. The bodies call the packers and the GEMM by module name, which the tests patch."""
    global _cpu_kernels_registered
    if _cpu_kernels_registered:
        return

    def fwd(x, w1, b1, w2, fc1_layouts, fc2_layouts, want_grad, default_backend=None):
        return impl._mlp_fp6_fwd(x, w1, b1, w2, fc1_layouts, fc2_layouts, want_grad, default_backend)

    def bwd(*args):
        # the dispatcher passes the arguments positionally and may leave off trailing defaults (the body has them too)
        return impl._mlp_fp6_bwd(*args)

    def wgrad_into(
        g_col, g_col_s, a_col, a_col_s, main_grad, n, k, m, layout, default_backend=None, overwrite=False
    ):
        return impl._wgrad_into(
            g_col, g_col_s, a_col, a_col_s, n, k, m, layout, default_backend, main_grad, overwrite
        )

    def bgrad_into(grad_b1, main_grad, overwrite=False):
        return impl._bgrad_into(grad_b1, main_grad, overwrite)

    impl.mlp_fp6_fwd_impl.register_kernel("cpu")(fwd)
    impl.mlp_fp6_bwd_impl.register_kernel("cpu")(bwd)
    impl.mxfp6_wgrad_into_.register_kernel("cpu")(wgrad_into)
    impl.mlp_fp6_bgrad_into_.register_kernel("cpu")(bgrad_into)
    _cpu_kernels_registered = True


_register_cpu_kernels()


# ── host stand-ins for the packers and the GEMM ─────────────────────────────────────────────────────────────


class _Stubs:
    """Stand-ins for ``quantize_mxfp6_dual`` / ``quantize_mxfp6_row`` / ``quantize_mxfp6_fused_dual`` /
    ``gemm_fp6_impl`` / ``gemm_fp6_out_impl``, logging each call. ``real=True``: AITER-layout reference packs and a dequantised GEMM, whose
    results are those of the kernels (up to the GEMM's rounding). ``real=False``: zero blobs of exactly the sizes
    each layout has, and a GEMM that checks its operands are the sizes ``layout`` reads, so a pack written in the
    wrong layout, or saved or routed to the wrong GEMM, fails there."""

    def __init__(self, real: bool):
        self.real = real
        self.log = []

    def _pack(self, x, layout, col):
        """The pack of ``x`` contracting its last axis (``col=False``) or its first (``col=True``)."""
        rows, k = (x.shape[1], x.shape[0]) if col else tuple(x.shape)
        if self.real:
            return quantize_mxfp6_ref(x.T.contiguous() if col else x)
        packed, scale = mxfp6_pack_sizes(rows, k, layout)
        return torch.zeros(packed, dtype=torch.uint8), torch.zeros(scale, dtype=torch.uint8)

    def dual(self, x, row_layout="aiter", col_layout="aiter"):
        self.log.append(("dual", tuple(x.shape), row_layout, col_layout))
        return (*self._pack(x, row_layout, False), *self._pack(x, col_layout, True))

    def row(self, x, layout="aiter"):
        self.log.append(("row", tuple(x.shape), layout))
        return self._pack(x, layout, False)

    def fused(
        self,
        x,
        aux=None,
        bias=None,
        prologue=MXFP6Prologue.IDENTITY,
        want_col_sum=False,
        row_layout="aiter",
        col_layout="aiter",
    ):
        rows, cols = x.shape
        self.log.append(
            ("fused", int(prologue), want_col_sum, row_layout, col_layout, aux is not None, bias is not None)
        )
        v = mxfp6_apply_prologue_ref(x, aux, bias, int(prologue))
        packs = (*self._pack(v, row_layout, False), *self._pack(v, col_layout, True))
        if not want_col_sum:
            return (*packs, x.new_empty((0,), dtype=torch.float32))
        # the kernel's partials: one fp32 row per 64 rows of the (rows-padded) activation
        return (*packs, v.float().reshape(mxfp6_col_sum_rows(rows), -1, cols).sum(1))

    def gemm(
        self,
        a,
        a_s,
        b,
        b_s,
        m,
        n,
        k,
        out_dtype,
        granularity,
        bias=None,
        layout="aiter",
        default_backend=None,
    ):
        self.log.append(("gemm", (m, n, k), layout, default_backend))
        return self._gemm(a, a_s, b, b_s, m, n, k, out_dtype, layout)

    def _gemm(self, a, a_s, b, b_s, m, n, k, out_dtype, layout):
        if self.real:
            out = dequantize_mxfp6_ref(a, a_s, m, k) @ dequantize_mxfp6_ref(b, b_s, n, k).T
            return out.to(out_dtype)
        for name, blobs, rows, is_a in (("A", (a, a_s), m, True), ("B", (b, b_s), n, False)):
            role = mxfp6_pack_role(layout, is_a)
            expect = mxfp6_pack_sizes(rows, k, role)
            got = (blobs[0].numel(), blobs[1].numel())
            assert got == expect, (
                f"{layout} GEMM {m}x{n}x{k}: operand {name} is {got} bytes, a {role} pack is {expect}"
            )
        return torch.zeros((m, n), dtype=out_dtype)

    def out_gemm(
        self,
        a,
        a_s,
        b,
        b_s,
        out,
        m,
        n,
        k,
        granularity,
        bias=None,
        record_ownership=False,
        layout="aiter",
        default_backend=None,
    ):
        """``gemm_fp6_out_impl``: the GEMM stored into ``out`` with beta = 0, reported as overwritten on request."""
        self.log.append(("out_gemm", (m, n, k), layout, record_ownership))
        out.copy_(self._gemm(a, a_s, b, b_s, m, n, k, out.dtype, layout))
        if record_ownership:
            grad_ownership.record_overwrite(out)


def _install(monkeypatch, real: bool) -> _Stubs:
    stubs = _Stubs(real)
    for module, names in (
        (
            a6w6set,
            (
                "quantize_mxfp6_dual",
                "quantize_mxfp6_row",
                "quantize_mxfp6_fused_dual",
                "gemm_fp6_impl",
                "gemm_fp6_out_impl",
            ),
        ),
        (OPS_GEMM, ("quantize_mxfp6_dual", "gemm_fp6_impl")),
    ):
        for name in names:
            stub = {
                "quantize_mxfp6_dual": stubs.dual,
                "quantize_mxfp6_row": stubs.row,
                "quantize_mxfp6_fused_dual": stubs.fused,
                "gemm_fp6_impl": stubs.gemm,
                "gemm_fp6_out_impl": stubs.out_gemm,
            }[name]
            monkeypatch.setattr(module, name, stub)
    for module in (OPS_MLP, OPS_GEMM):
        monkeypatch.setattr(module, "check_mxfp6_support", lambda device: (True, ""))
    return stubs


def _plan(fwd: str, dgrad: str, wgrad: str) -> Mxfp6Plan:
    """What ``mxfp6_linear_plan`` makes of ``trans_a=False, trans_b=True`` for those GEMM layouts."""
    role = mxfp6_pack_role
    packs = {
        "a_k": role(fwd, True),
        "b_k": role(fwd, False),
        "b_n": role(dgrad, False),
        "g_n": role(dgrad, True),
        "g_m": role(wgrad, True),
        "a_m": role(wgrad, False),
    }
    return Mxfp6Plan(fwd, dgrad, wgrad, packs)


def _operands(m, k, f, h, *, b1=True, b2=True, requires_grad=True):
    def make(*shape, scale=1.0):
        return (torch.randn(shape) * scale).to(BF16).requires_grad_(requires_grad)

    x = make(m, k)
    w1 = make(f, k, scale=k**-0.5)
    w2 = make(h, f, scale=f**-0.5)
    return x, w1, make(f, scale=0.5) if b1 else None, w2, make(h, scale=0.5) if b2 else None


def _unfused(x, w1, b1, w2, b2, config):
    """The chain ``mlp_fp6`` fuses: two ``gemm_fp6`` linears around the bias and the tanh GELU."""
    y1 = gemm_fp6(x, w1, trans_b=True, config=config)
    pre = y1 if b1 is None else y1 + b1
    out = gemm_fp6(F.gelu(pre, approximate="tanh"), w2, trans_b=True, config=config)
    return out if b2 is None else out + b2


def _clone(*tensors):
    return [None if t is None else t.detach().clone().requires_grad_(t.requires_grad) for t in tensors]


# ── the fused chain equals the unfused one ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("with_b1, with_b2", [(True, True), (True, False), (False, False)])
def test_fused_chain_equals_unfused_chain(monkeypatch, with_b1, with_b2):
    """On AITER-layout reference packs: the output and the x, w1, w2 and b2 gradients are bit-identical to the
    unfused chain's, b1's gradient equal up to its summation order."""
    stubs = _install(monkeypatch, real=True)
    torch.manual_seed(0)
    m, k, f, h = 256, 256, 512, 256
    ops = _operands(m, k, f, h, b1=with_b1, b2=with_b2)
    grad_out = torch.randn(m, h).to(BF16)

    ref_ops = _clone(*ops)
    ref = _unfused(*ref_ops, AITER_CFG)
    ref.backward(grad_out)
    stubs.log.clear()
    got_ops = _clone(*ops)
    got = mlp_fp6(*got_ops, config=AITER_CFG)
    got.backward(grad_out)

    assert torch.equal(got, ref)
    for name, r, g in zip(("x", "w1", "b1", "w2", "b2"), ref_ops, got_ops):
        if r is None:
            continue
        if name == "b1":
            assert relative_error(r.grad, g.grad) < 1e-2, name
        else:
            assert torch.equal(g.grad, r.grad), name
    # no unfused-chain GEMM-packer call: the activation and fc1's output gradient are packed by the fused packer
    fused = [entry for entry in stubs.log if entry[0] == "fused"]
    assert [entry[1:3] for entry in fused] == [(1, False), (2, with_b1)]
    assert [entry[5:] for entry in fused] == [(False, with_b1), (True, with_b1)]


def test_forward_without_backward_packs_only_rows(monkeypatch):
    """A forward nothing differentiates (no_grad, or no operand requiring grad) packs only the rows its GEMMs read,
    and equals the forward of one that is differentiated."""
    stubs = _install(monkeypatch, real=True)
    torch.manual_seed(1)
    ops = _operands(256, 256, 512, 256)
    with_grad = mlp_fp6(*ops, config=AITER_CFG)
    assert with_grad.requires_grad

    for detached, ctx in ((False, torch.no_grad()), (True, torch.enable_grad())):
        stubs.log.clear()
        with ctx:
            out = mlp_fp6(*(t.detach() if detached else t for t in ops), config=AITER_CFG)
        assert not out.requires_grad and torch.equal(out, with_grad)
        assert [entry[0] for entry in stubs.log] == ["row", "row", "row", "gemm", "fused", "gemm"]
        assert [entry[1:3] for entry in stubs.log if entry[0] == "fused"] == [(1, False)]


# ── layouts: each pack in the layout of the GEMM that reads it ───────────────────────────────────────────────

PLANS = [
    pytest.param((_plan("aiter", "aiter", "aiter"),) * 2, id="aiter"),
    pytest.param((_plan("tilescale", "tilescale", "tilescale"),) * 2, id="tilescale"),
    pytest.param((_plan("aiter", "fp4", "fp4"),) * 2, id="mxfp6_fwd_mxfp4_bwd"),
    pytest.param((_plan("fp4", "fp4", "fp4"),) * 2, id="mxfp4_fwd_and_bwd"),
    pytest.param(
        (_plan("aiter", "fp4", "tilescale"), _plan("tilescale", "aiter", "fp4")), id="mixed_per_linear"
    ),
]
M, K, F_, H = 256, 512, 768, 1024  # distinct, so a blob routed to the wrong GEMM has the wrong size


@pytest.mark.parametrize("plans", PLANS)
@pytest.mark.parametrize("with_b1", [True, False])
def test_packs_follow_the_plans(monkeypatch, plans, with_b1):
    """Every packer writes the layout of the GEMM that reads the pack, as ``mxfp6_linear_plan`` plans it, and every
    saved pack reaches the GEMM that contracts it: the GEMM stub checks each operand's size against its layout.
    A layout the plan names for a forward in another format reaches the op the same way."""
    stubs = _install(monkeypatch, real=False)
    p1, p2 = plans
    monkeypatch.setattr(OPS_MLP, "mxfp6_linear_plan", lambda m, n, k, **kw: p1 if (n, k) == (F_, K) else p2)
    config = Float6QuantConfig(operand_layout="aiter", default_backend=BackendType.FLYDSL_HYBRID)
    db = BackendType.FLYDSL_HYBRID.value
    x, w1, b1, w2, b2 = _operands(M, K, F_, H, b1=with_b1, b2=False)

    out = mlp_fp6(x, w1, b1, w2, config=config)
    out.backward(torch.zeros(M, H, dtype=BF16))

    assert stubs.log == [
        ("dual", (M, K), p1.packs["a_k"], p1.packs["a_m"]),
        ("dual", (F_, K), p1.packs["b_k"], p1.packs["b_n"]),
        ("dual", (H, F_), p2.packs["b_k"], p2.packs["b_n"]),
        ("gemm", (M, F_, K), p1.fwd, db),
        ("fused", int(MXFP6Prologue.BIAS_GELU), False, p2.packs["a_k"], p2.packs["a_m"], False, with_b1),
        ("gemm", (M, H, F_), p2.fwd, db),
        ("dual", (M, H), p2.packs["g_n"], p2.packs["g_m"]),
        ("gemm", (M, F_, H), p2.dgrad, db),
        ("gemm", (H, F_, M), p2.wgrad, db),
        (
            "fused",
            int(MXFP6Prologue.BIAS_GELU_BACKWARD),
            with_b1,
            p1.packs["g_n"],
            p1.packs["g_m"],
            True,
            with_b1,
        ),
        ("gemm", (M, K, F_), p1.dgrad, db),
        ("gemm", (F_, K, M), p1.wgrad, db),
    ]
    assert out.shape == (M, H) and x.grad.shape == (M, K) and w1.grad.shape == (F_, K)
    assert w2.grad.shape == (H, F_)
    assert (b1.grad.shape == (F_,)) if with_b1 else (b1 is None)


def test_helper_plan_is_the_linear_plan():
    """``_plan`` (what the tests above expect) is ``mxfp6_linear_plan`` of the ``trans_b=True`` linear."""
    for m, n, k in ((M, F_, K), (M, H, F_)):
        planned = mxfp6_linear_plan(m, n, k, trans_a=False, trans_b=True, config=AITER_CFG)
        assert planned == _plan("aiter", "aiter", "aiter")


def test_roles_reject_malformed_layouts():
    for bad in ("aiter", "aiter,aiter", "aiter,aiter,aiter,aiter", "aiter,aiter,nope", ""):
        with pytest.raises(ValueError, match="fwd,dgrad,wgrad"):
            a6w6set._roles(bad)
    assert impl.join_mlp_fp6_layouts(_plan("aiter", "fp4", "tilescale")) == "aiter,fp4,tilescale"


# ── the fakes ─────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("plans", PLANS)
@pytest.mark.parametrize("want_grad", [True, False])
def test_fakes_match_the_bodies(monkeypatch, plans, want_grad):
    """The fakes (what inductor allocates from) return the shapes and dtypes the bodies return, for every layout."""
    _install(monkeypatch, real=False)
    p1, p2 = plans
    l1, l2 = impl.join_mlp_fp6_layouts(p1), impl.join_mlp_fp6_layouts(p2)
    x, w1, b1, w2, _ = _operands(M, K, F_, H, b2=False, requires_grad=False)

    real_fwd = torch.ops.primus_turbo.mlp_fp6_fwd_impl(x, w1, b1, w2, l1, l2, want_grad, None)
    with FakeTensorMode() as mode:
        fake_fwd = torch.ops.primus_turbo.mlp_fp6_fwd_impl(
            *(None if t is None else mode.from_tensor(t) for t in (x, w1, b1, w2)), l1, l2, want_grad, None
        )
    assert [(t.shape, t.dtype) for t in fake_fwd] == [(t.shape, t.dtype) for t in real_fwd]
    if not want_grad:
        assert all(t.numel() == 0 for t in real_fwd[1:])
        return

    grad_out = torch.randn(M, H).to(BF16)
    for want_b1_grad in (True, False):
        args = (grad_out, *real_fwd[1:], b1, l1, l2, K, want_b1_grad, None)
        real_bwd = torch.ops.primus_turbo.mlp_fp6_bwd_impl(*args)
        with FakeTensorMode() as mode:
            fake_bwd = torch.ops.primus_turbo.mlp_fp6_bwd_impl(
                *(mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args)
            )
        assert [(t.shape, t.dtype) for t in fake_bwd] == [(t.shape, t.dtype) for t in real_bwd]
        assert real_bwd[2].shape == ((F_,) if want_b1_grad else (0,))


@pytest.mark.parametrize("plans", PLANS)
@pytest.mark.parametrize("to_main_grad", [(True, True), (True, False), (False, True), (False, False)])
def test_fake_of_the_backward_op_covers_the_weights_sent_to_main_grad(monkeypatch, plans, to_main_grad):
    """With ``w1_to_main_grad`` / ``w2_to_main_grad`` the backward op's fake returns the shapes and dtypes its body
    does: a gradient sent to a buffer is empty and the packs its wgrad GEMM reads come back, the packs of a weight
    that is not are empty, and what the weights' ``wgrad_into_`` ops read is the size they expect."""
    _install(monkeypatch, real=False)
    p1, p2 = plans
    l1, l2 = impl.join_mlp_fp6_layouts(p1), impl.join_mlp_fp6_layouts(p2)
    x, w1, b1, w2, _ = _operands(M, K, F_, H, b2=False, requires_grad=False)
    real_fwd = torch.ops.primus_turbo.mlp_fp6_fwd_impl(x, w1, b1, w2, l1, l2, True, None)
    args = (torch.randn(M, H).to(BF16), *real_fwd[1:], b1, l1, l2, K, True, None, *to_main_grad)

    real_bwd = torch.ops.primus_turbo.mlp_fp6_bwd_impl(*args)
    with FakeTensorMode() as mode:
        fake_bwd = torch.ops.primus_turbo.mlp_fp6_bwd_impl(
            *(mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args)
        )
    assert [(t.shape, t.dtype) for t in fake_bwd] == [(t.shape, t.dtype) for t in real_bwd]
    grad_x, grad_w1, grad_b1, grad_w2, g1_col, g1_col_s, g2_col, g2_col_s = real_bwd
    assert grad_x.shape == (M, K) and grad_b1.shape == (F_,)  # b1's gradient is always returned
    assert grad_w1.shape == ((0,) if to_main_grad[0] else (F_, K))
    assert grad_w2.shape == ((0,) if to_main_grad[1] else (H, F_))
    for on, packs, (rows, layout) in zip(
        to_main_grad, ((g1_col, g1_col_s), (g2_col, g2_col_s)), ((F_, p1.packs["g_m"]), (H, p2.packs["g_m"]))
    ):
        sizes = mxfp6_pack_sizes(rows, M, layout) if on else (0, 0)
        assert tuple(t.numel() for t in packs) == tuple(sizes)


def test_the_ops_write_the_buffers_they_are_given_and_nothing_else():
    """The backward op mutates nothing; each ``*_into_`` op mutates its ``main_grad`` and only that, so the compiler
    never has two buffers of one storage to reinplace in an op (impl module docstring). Read off the schemas."""

    def written(op):
        return [a.name for a in op._schema.arguments if a.alias_info is not None and a.alias_info.is_write]

    assert written(torch.ops.primus_turbo.mlp_fp6_fwd_impl.default) == []
    assert written(torch.ops.primus_turbo.mlp_fp6_bwd_impl.default) == []
    assert written(torch.ops.primus_turbo.mxfp6_wgrad_into_.default) == ["main_grad"]
    assert written(torch.ops.primus_turbo.mlp_fp6_bgrad_into_.default) == ["main_grad"]


@pytest.mark.parametrize("overwrite", [False, True, None])
def test_fakes_of_the_into_ops_write_nothing_and_return_nothing(monkeypatch, overwrite):
    _install(monkeypatch, real=False)
    layout = "aiter"
    packed, scale = mxfp6_pack_sizes(H, M, layout)
    packs = [torch.zeros(packed, dtype=torch.uint8), torch.zeros(scale, dtype=torch.uint8)]
    apacked, ascale = mxfp6_pack_sizes(F_, M, layout)
    packs += [torch.zeros(apacked, dtype=torch.uint8), torch.zeros(ascale, dtype=torch.uint8)]
    with FakeTensorMode() as mode:
        fakes = [mode.from_tensor(t) for t in packs]
        main_grad = mode.from_tensor(torch.zeros(H, F_, dtype=BF16))
        assert (
            torch.ops.primus_turbo.mxfp6_wgrad_into_(*fakes, main_grad, H, F_, M, layout, None, overwrite)
            is None
        )
        bias = mode.from_tensor(torch.zeros(F_, dtype=BF16))
        assert torch.ops.primus_turbo.mlp_fp6_bgrad_into_(bias, bias.clone(), overwrite) is None


# ── validation ────────────────────────────────────────────────────────────────────────────────────────────


def _good():
    return _operands(256, 256, 512, 256, requires_grad=False)


def test_rejects_a_bad_config():
    x, w1, b1, w2, b2 = _good()
    with pytest.raises(TypeError, match="Float6QuantConfig"):
        mlp_fp6(x, w1, b1, w2, b2, config="mxfp6")


@pytest.mark.parametrize("which", ["x", "w1", "w2", "b1", "b2"])
def test_rejects_non_bf16(which):
    ops = dict(zip(("x", "w1", "b1", "w2", "b2"), _good()))
    ops[which] = ops[which].float()
    with pytest.raises(TypeError, match=f"bf16.*{which}=torch.float32"):
        mlp_fp6(ops["x"], ops["w1"], ops["b1"], ops["w2"], ops["b2"], config=AITER_CFG)


def test_rejects_other_devices():
    x, w1, b1, w2, b2 = _good()
    with pytest.raises(ValueError, match="one device.*w1"):
        mlp_fp6(x, w1.to("meta"), b1, w2, b2, config=AITER_CFG)


@pytest.mark.parametrize(
    "shapes, match",
    [
        (((256, 256), (512, 256), (256, 512)), None),  # valid
        (((2, 256, 256), (512, 256), (256, 512)), "expected 2D"),
        (((256, 256), (512, 512), (256, 512)), "K mismatch"),
        (((256, 256), (512, 256), (256, 256)), "F mismatch"),
        (((200, 256), (512, 256), (256, 512)), "M=200"),
        (((256, 256), (500, 256), (256, 500)), "F=500"),
        (((256, 256), (512, 256), (100, 512)), "H=100"),
        (((256, 288), (512, 288), (256, 512)), "K=288"),
    ],
)
def test_shape_checks(shapes, match):
    x, w1, w2 = (torch.empty(shape, dtype=BF16) for shape in shapes)
    problem = impl.mlp_fp6_shape_error(x, w1, w2)
    if match is None:
        assert problem is None
    else:
        assert match in problem
        with pytest.raises(ValueError, match=match):
            mlp_fp6(x, w1, None, w2, config=AITER_CFG)


def test_rejects_bad_bias_shapes():
    x, w1, b1, w2, b2 = _good()
    with pytest.raises(ValueError, match=r"b1 must have shape \(512,\)"):
        mlp_fp6(x, w1, b1[:256], w2, b2, config=AITER_CFG)
    with pytest.raises(ValueError, match=r"b2 must have shape \(256,\)"):
        mlp_fp6(x, w1, b1, w2, b2[:128], config=AITER_CFG)


def test_refuses_without_mxfp6_support(monkeypatch):
    monkeypatch.setattr(OPS_MLP, "check_mxfp6_support", lambda device: (False, "needs gfx950"))
    x, w1, b1, w2, b2 = _good()
    with pytest.raises(RuntimeError, match="needs gfx950"):
        mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG)


def test_bodies_refuse_malformed_layout_strings():
    x, w1, b1, w2, _ = _good()
    with pytest.raises(ValueError, match="fwd,dgrad,wgrad"):
        impl._mlp_fp6_fwd(x, w1, b1, w2, "aiter", "aiter,aiter,aiter", False, None)


# ── gradients into main_grad (fuse_bgrad_accum_pattern="megatron") ─────────────────────────────────────────────

SWITCH = "PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT"


@pytest.fixture
def overwrite_switch(monkeypatch):
    """Sets ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`` (which the process reads once) for one test, and clears the
    ownership log around it. No CUDA graph is being captured (asking needs a device, which the host tests lack)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def set_switch(on: bool):
        monkeypatch.setenv(SWITCH, "1" if on else "0")
        envs.reset_cache(SWITCH)

    grad_ownership.begin_step()
    grad_ownership.begin_step()
    yield set_switch
    monkeypatch.delenv(SWITCH, raising=False)
    envs.reset_cache(SWITCH)
    grad_ownership.begin_step()
    grad_ownership.begin_step()


def _with_main_grads(tensors, dtype=BF16, poison=False):
    """Give each tensor of ``tensors`` that requires a gradient the ``main_grad`` and the ``grad_added_to_main_grad``
    flag Megatron's distributed optimizer sets up: random contents (so an add shows), or NaN (``poison``, so an element
    a store misses shows)."""
    for t in tensors:
        if t is not None and t.requires_grad:
            t.main_grad = (
                torch.full(t.shape, float("nan"), dtype=dtype)
                if poison
                else (torch.randn(t.shape) * 0.1).to(dtype)
            )
            t.grad_added_to_main_grad = False
    return tensors


def _slice_of(t):
    return (t.data_ptr(), t.numel(), t.dtype)


def _run_pair(ops, grad_out, config=AITER_CFG, main_dtype=BF16, poison=False):
    """The default path on a copy of ``ops`` (gradients returned) and the Megatron path on another (gradients in
    ``main_grad``, which starts as ``priors``); returns ``(ref_out, got_out, ref_ops, got_ops, priors)``."""
    ref_ops = _clone(*ops)
    ref_out = mlp_fp6(*ref_ops, config=config)
    ref_out.backward(grad_out)
    got_ops = _clone(*ops)
    _with_main_grads(got_ops[1:4], main_dtype, poison)
    priors = [None if t is None or not hasattr(t, "main_grad") else t.main_grad.clone() for t in got_ops]
    got_out = mlp_fp6(*got_ops, config=config, fuse_bgrad_accum_pattern="megatron")
    got_out.backward(grad_out)
    return ref_out, got_out, ref_ops, got_ops, priors


@pytest.mark.parametrize("main_dtype", [BF16, torch.float32])
@pytest.mark.parametrize("with_b1", [True, False])
def test_megatron_pattern_adds_the_gradients_into_main_grad(
    monkeypatch, overwrite_switch, main_dtype, with_b1
):
    """Without the overwrite switch every gradient the default path returns is added into its ``main_grad`` (beta = 1,
    in the buffer's dtype); autograd gets a placeholder for it, ``grad_added_to_main_grad`` is set, and ``x`` and
    ``b2`` (not fused) get their gradients as before."""
    _install(monkeypatch, real=True)
    overwrite_switch(False)
    torch.manual_seed(11)
    ops = _operands(256, 256, 512, 256, b1=with_b1)
    grad_out = torch.randn(256, 256).to(BF16)

    ref_out, got_out, ref_ops, got_ops, priors = _run_pair(ops, grad_out, main_dtype=main_dtype)

    assert torch.equal(got_out, ref_out)
    for name, ref, got, prior in zip(("x", "w1", "b1", "w2", "b2"), ref_ops, got_ops, priors):
        if ref is None:
            continue
        if name in ("x", "b2"):
            assert torch.equal(got.grad, ref.grad), name
            continue
        assert got.grad_added_to_main_grad, name
        assert got.grad.shape == got.shape  # the placeholder: never read
        assert got.main_grad.dtype == main_dtype
        assert torch.equal(got.main_grad, prior.add_(ref.grad)), name
    assert not grad_ownership.begin_step()  # nothing was stored with beta = 0


@pytest.mark.parametrize("main_dtype", [BF16, torch.float32])
def test_megatron_pattern_overwrite_switch(monkeypatch, overwrite_switch, main_dtype):
    """With the switch and a bf16 ``main_grad`` the gradients are stored with beta = 0 (a NaN-poisoned buffer comes
    back finite and equal to the returned gradient) and each slice is reported as overwritten; an fp32 ``main_grad``
    still takes the add."""
    _install(monkeypatch, real=True)
    overwrite_switch(True)
    torch.manual_seed(12)
    ops = _operands(256, 256, 512, 256)
    grad_out = torch.randn(256, 256).to(BF16)

    ref_out, got_out, ref_ops, got_ops, priors = _run_pair(
        ops, grad_out, main_dtype=main_dtype, poison=main_dtype == BF16
    )
    assert torch.equal(got_out, ref_out)
    if main_dtype == BF16:
        for name, ref, got in zip(("x", "w1", "b1", "w2", "b2"), ref_ops, got_ops):
            if name in ("w1", "b1", "w2"):
                assert torch.isfinite(got.main_grad).all(), name
                assert torch.equal(got.main_grad, ref.grad), name
        owned = {_slice_of(t.main_grad) for t in got_ops[1:4]}
        assert grad_ownership.begin_step() == owned
    else:
        for name, ref, got, prior in zip(("x", "w1", "b1", "w2", "b2"), ref_ops, got_ops, priors):
            if name in ("w1", "b1", "w2"):
                assert torch.equal(got.main_grad, prior.add_(ref.grad)), name
        assert not grad_ownership.begin_step()


def test_megatron_pattern_second_microbatch_accumulates(monkeypatch, overwrite_switch):
    """Two backward passes through the same buffers sum their gradients (the second is beta = 1 on the first)."""
    _install(monkeypatch, real=True)
    overwrite_switch(False)
    torch.manual_seed(13)
    ops = _operands(256, 256, 512, 256)
    grads = [torch.randn(256, 256).to(BF16) for _ in range(2)]
    ref_ops = _clone(*ops)
    for g in grads:
        mlp_fp6(*ref_ops, config=AITER_CFG).backward(g)
    got_ops = _with_main_grads(_clone(*ops)[1:4], poison=False)
    for t in got_ops:
        t.main_grad.zero_()
    x, (w1, b1, w2), b2 = ops[0].detach().clone(), got_ops, ops[4]
    for g in grads:
        mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, fuse_bgrad_accum_pattern="megatron").backward(g)
    for ref, got in zip((ref_ops[1], ref_ops[2], ref_ops[3]), got_ops):
        assert torch.equal(got.main_grad, ref.grad)


def test_default_path_leaves_main_grad_alone(monkeypatch, overwrite_switch):
    """Without the pattern the gradients are returned as always, and a ``main_grad`` on the weights is not touched
    (nor ``grad_added_to_main_grad`` set), the overwrite switch notwithstanding."""
    _install(monkeypatch, real=True)
    overwrite_switch(True)
    torch.manual_seed(14)
    ops = _operands(256, 256, 512, 256)[:4] + (None,)
    _with_main_grads(ops[1:4], poison=True)
    mlp_fp6(*ops, config=AITER_CFG, fuse_bgrad_accum_pattern=None).backward(torch.randn(256, 256).to(BF16))
    for t in ops[1:4]:
        assert torch.isnan(t.main_grad).all() and not t.grad_added_to_main_grad  # the poison is still there
        assert torch.isfinite(t.grad).all()  # the gradient came back instead
    assert not grad_ownership.begin_step()


def test_megatron_pattern_only_for_the_gradients_asked_for(monkeypatch, overwrite_switch):
    """A parameter that does not require a gradient needs no ``main_grad`` and gets none; no-grad forwards claim
    nothing."""
    _install(monkeypatch, real=True)
    overwrite_switch(False)
    torch.manual_seed(15)
    x, w1, b1, w2, b2 = _operands(256, 256, 512, 256)
    b1.requires_grad_(False)
    _with_main_grads((w1, w2))  # b1 has none
    mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, fuse_bgrad_accum_pattern="megatron").backward(
        torch.randn(256, 256).to(BF16)
    )
    assert w1.grad_added_to_main_grad and w2.grad_added_to_main_grad and not hasattr(b1, "main_grad")
    assert b1.grad is None and x.grad is not None

    w1.grad_added_to_main_grad = False
    before = w1.main_grad.clone()
    with torch.no_grad():
        mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, fuse_bgrad_accum_pattern="megatron")
    assert not w1.grad_added_to_main_grad and torch.equal(w1.main_grad, before)


@pytest.mark.parametrize("plans", PLANS)
@pytest.mark.parametrize("overwrite", [False, True])
def test_main_grad_stores_follow_the_plans(monkeypatch, overwrite_switch, plans, overwrite):
    """Each weight gradient runs the wgrad GEMM of its linear's plan, in the layout it reads: ``gemm_fp6_out_impl``
    storing into the buffer (and reporting it) with the switch, ``gemm_fp6_impl`` then an add without; the other
    four GEMMs are those of the default path."""
    stubs = _install(monkeypatch, real=False)
    overwrite_switch(overwrite)
    p1, p2 = plans
    monkeypatch.setattr(OPS_MLP, "mxfp6_linear_plan", lambda m, n, k, **kw: p1 if (n, k) == (F_, K) else p2)
    config = Float6QuantConfig(operand_layout="aiter", default_backend=BackendType.FLYDSL_HYBRID)
    db = BackendType.FLYDSL_HYBRID.value
    ops = _operands(M, K, F_, H, b2=False)
    _with_main_grads(ops[1:4])
    mlp_fp6(*ops, config=config, fuse_bgrad_accum_pattern="megatron").backward(torch.zeros(M, H, dtype=BF16))

    wgrads = [
        e for e in stubs.log if e[0] == "out_gemm" or (e[0] == "gemm" and e[1] in ((H, F_, M), (F_, K, M)))
    ]
    if overwrite:
        assert wgrads == [("out_gemm", (H, F_, M), p2.wgrad, True), ("out_gemm", (F_, K, M), p1.wgrad, True)]
    else:
        assert wgrads == [("gemm", (H, F_, M), p2.wgrad, db), ("gemm", (F_, K, M), p1.wgrad, db)]
    assert sum(e[0] == "gemm" for e in stubs.log) == 6 - 2 * overwrite  # fwd 2, dgrad 2 and the wgrads' adds
    expect_owned = {_slice_of(t.main_grad) for t in ops[1:4]} if overwrite else set()
    assert grad_ownership.begin_step() == expect_owned


@pytest.mark.parametrize("wgrad", ["aiter", "tilescale", "fp4"])
def test_overwrite_needs_an_aligned_buffer_off_aiters_layout(monkeypatch, overwrite_switch, wgrad):
    """``gemm_fp6``'s rule: off AITER's layout the store needs a 16-byte aligned ``main_grad`` (a view at an odd offset
    takes the add), on AITER's any contiguous bf16 one."""
    stubs = _install(monkeypatch, real=False)
    overwrite_switch(True)
    plan = _plan("aiter", "aiter", wgrad)
    monkeypatch.setattr(OPS_MLP, "mxfp6_linear_plan", lambda m, n, k, **kw: plan)
    x, w1, b1, w2, _ = _operands(M, K, F_, H, b2=False)
    base = torch.zeros(F_ * K + 8, dtype=BF16)
    w1.main_grad, w1.grad_added_to_main_grad = (
        base[1 : 1 + F_ * K].view(F_, K),
        False,
    )  # 2 bytes off alignment
    assert w1.main_grad.data_ptr() % 16 != 0
    _with_main_grads((w2, b1))
    mlp_fp6(x, w1, b1, w2, config=AITER_CFG, fuse_bgrad_accum_pattern="megatron").backward(
        torch.zeros(M, H, dtype=BF16)
    )
    w1_gemm = next(e for e in stubs.log if e[1] == (F_, K, M))
    assert (w1_gemm[0] == "out_gemm") == (wgrad == "aiter")


def test_megatron_pattern_refuses_bad_operands(monkeypatch):
    _install(monkeypatch, real=False)
    x, w1, b1, w2, b2 = _good()
    x, w1, b1, w2, b2 = (t.requires_grad_(True) for t in (x, w1, b1, w2, b2))
    with pytest.raises(ValueError, match="fuse_bgrad_accum_pattern must be None or 'megatron', got 'te'"):
        mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, fuse_bgrad_accum_pattern="te")
    with pytest.raises(ValueError, match="fuse_bgrad_accum_pattern must be None or 'megatron'"):
        with torch.no_grad():  # refused before the grad mode is looked at
            mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, fuse_bgrad_accum_pattern="")

    pattern = dict(config=AITER_CFG, fuse_bgrad_accum_pattern="megatron")
    with pytest.raises(AssertionError, match="grad_added_to_main_grad"):
        mlp_fp6(x, w1, b1, w2, b2, **pattern)  # no main_grad machinery at all
    for t in (w1, b1, w2):
        t.grad_added_to_main_grad = False
    with pytest.raises(AssertionError, match="main_grad must be set up"):
        mlp_fp6(x, w1, b1, w2, b2, **pattern)  # flag set, buffer missing
    w1.main_grad, b1.main_grad, w2.main_grad = (torch.zeros(t.shape, dtype=BF16) for t in (w1, b1, w2))
    b1.main_grad = torch.zeros(b1.shape[0] + 256, dtype=BF16)
    with pytest.raises(AssertionError, match="same shape"):
        mlp_fp6(x, w1, b1, w2, b2, **pattern)
    b1.main_grad = torch.zeros(b1.shape, dtype=BF16)
    w2.main_grad = torch.zeros(w2.shape, dtype=BF16, device="meta")
    with pytest.raises(ValueError, match=r"w2.main_grad must be on w2's device cpu"):
        mlp_fp6(x, w1, b1, w2, b2, **pattern)


def test_megatron_pattern_claims_nothing_when_a_parameter_is_refused(monkeypatch):
    """The claim is all or nothing: a parameter that fails the check leaves the ones before it unmarked."""
    _install(monkeypatch, real=False)
    x, w1, b1, w2, b2 = (t.requires_grad_(True) for t in _good())
    _with_main_grads((w1, b1, w2))
    del w2.main_grad  # w2, the last to be checked, is the one that fails
    with pytest.raises(AssertionError, match="main_grad must be set up"):
        mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, fuse_bgrad_accum_pattern="megatron")
    assert not any(t.grad_added_to_main_grad for t in (w1, b1, w2))


def test_a_call_refused_after_the_claim_leaves_the_parameters_unmarked(monkeypatch):
    """A caller that catches the error and falls back to another path must not lose the gradients: the framework's hook
    skips a parameter marked ``grad_added_to_main_grad``. The buffer check of ``wgrad_overwrite`` and an error of the
    forward both come after the claim, and both release it; a parameter the caller had marked stays marked."""
    _install(monkeypatch, real=False)
    megatron = dict(config=AITER_CFG, fuse_bgrad_accum_pattern="megatron")
    x, w1, b1, w2, b2 = (t.requires_grad_(True) for t in _good())
    _with_main_grads((w1, b1, w2))
    w2.main_grad = w2.main_grad.float()  # a store into it is refused
    with pytest.raises(ValueError, match=r"wgrad_overwrite\[2\] is True but w2.main_grad is a torch.float32"):
        mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=(False, False, True), **megatron)
    assert not any(t.grad_added_to_main_grad for t in (w1, b1, w2))

    w1.grad_added_to_main_grad = True  # marked by the caller before the call: not ours to release
    with pytest.raises(ValueError, match=r"wgrad_overwrite\[2\] is True"):
        mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=(False, False, True), **megatron)
    assert w1.grad_added_to_main_grad and not b1.grad_added_to_main_grad and not w2.grad_added_to_main_grad
    w1.grad_added_to_main_grad = False

    def refuse(*args, **kwargs):
        raise RuntimeError("the forward refuses")

    monkeypatch.setattr(OPS_MLP.FP6MLPMXFunction, "apply", refuse)
    with pytest.raises(RuntimeError, match="the forward refuses"):
        mlp_fp6(x, w1, b1, w2, b2, **megatron)
    assert not any(t.grad_added_to_main_grad for t in (w1, b1, w2))


def test_the_options_after_config_are_keyword_only():
    x, w1, b1, w2, b2 = _good()
    with pytest.raises(TypeError, match="positional"):
        mlp_fp6(x, w1, b1, w2, b2, AITER_CFG, "megatron")


OVERWRITE_MIXES = [
    pytest.param((True, False, False), id="w1"),
    pytest.param((False, True, True), id="b1_w2"),
    pytest.param((False, True, False), id="b1"),  # b1 and w2 alone: an order swap of the two is caught
    pytest.param((False, False, True), id="w2"),
    pytest.param((True, True, True), id="all"),
    pytest.param((False, False, False), id="none"),
]


@pytest.mark.parametrize("switch", [False, True])
@pytest.mark.parametrize("flags", OVERWRITE_MIXES)
def test_wgrad_overwrite_chooses_per_parameter_and_ignores_the_switch(
    monkeypatch, overwrite_switch, switch, flags
):
    """``wgrad_overwrite=(w1, b1, w2)`` stores each ``True`` gradient into its (NaN-poisoned) ``main_grad`` and adds
    each ``False`` one onto its prior contents, in one call, whichever way ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT``
    is set; exactly the stored slices are reported as overwritten."""
    _install(monkeypatch, real=True)
    overwrite_switch(switch)
    torch.manual_seed(16)
    ops = _operands(256, 256, 512, 256)
    grad_out = torch.randn(256, 256).to(BF16)
    ref_ops = _clone(*ops)
    mlp_fp6(*ref_ops, config=AITER_CFG).backward(grad_out)

    got_ops = _clone(*ops)
    _with_main_grads(got_ops[1:4])
    positions = {"w1": 1, "w2": 3, "b1": 2}  # in ``ops``
    stored = dict(zip(("w1", "b1", "w2"), flags))
    priors = {name: got_ops[pos].main_grad.clone() for name, pos in positions.items()}
    for name, pos in positions.items():
        if stored[name]:
            got_ops[pos].main_grad.fill_(float("nan"))
    out = mlp_fp6(*got_ops, config=AITER_CFG, fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=flags)
    out.backward(grad_out)

    for name, pos in positions.items():
        expected = ref_ops[pos].grad if stored[name] else priors[name].add_(ref_ops[pos].grad)
        assert torch.equal(got_ops[pos].main_grad, expected), name
        assert got_ops[pos].grad_added_to_main_grad, name
    assert grad_ownership.begin_step() == {
        _slice_of(got_ops[pos].main_grad) for name, pos in positions.items() if stored[name]
    }


def test_wgrad_overwrite_leaves_an_already_claimed_parameter_unwritten(monkeypatch, overwrite_switch):
    """The caller may make the ``grad_added_to_main_grad`` claim (a compiled caller can mark the parameters before
    the call): a parameter already marked is not written again, one that is not marked still gets the mark."""
    _install(monkeypatch, real=True)
    overwrite_switch(False)

    class Logged(torch.nn.Parameter):
        stores = []

        def __setattr__(self, name, value):
            Logged.stores.append(name)
            super().__setattr__(name, value)

    torch.manual_seed(17)
    x, w1, b1, w2, b2 = _operands(256, 256, 512, 256)
    w1, b1, w2 = (Logged(t.detach().clone()) for t in (w1, b1, w2))
    claimed = {"w1": True, "b1": False, "w2": True}
    for name, param in zip(("w1", "b1", "w2"), (w1, b1, w2)):
        param.main_grad = torch.zeros(param.shape, dtype=BF16)
        param.grad_added_to_main_grad = claimed[name]
    Logged.stores.clear()
    mlp_fp6(
        x, w1, b1, w2, b2, config=AITER_CFG, fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=(True,) * 3
    ).backward(torch.randn(256, 256).to(BF16))
    assert Logged.stores == ["grad_added_to_main_grad"]  # b1's, the one parameter that was not marked
    assert w1.grad_added_to_main_grad and b1.grad_added_to_main_grad and w2.grad_added_to_main_grad


def test_wgrad_overwrite_refuses_bad_arguments(monkeypatch):
    _install(monkeypatch, real=False)
    x, w1, b1, w2, b2 = (t.requires_grad_(True) for t in _good())
    _with_main_grads((w1, b1, w2))
    megatron = dict(config=AITER_CFG, fuse_bgrad_accum_pattern="megatron")

    with pytest.raises(ValueError, match="needs fuse_bgrad_accum_pattern='megatron'"):
        mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, wgrad_overwrite=(True, True, True))
    with pytest.raises(ValueError, match="needs fuse_bgrad_accum_pattern='megatron'"):
        with torch.no_grad():  # refused before the grad mode is looked at
            mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, wgrad_overwrite=(False, False, False))
    for bad in [(True, True), (True,) * 4, (1, 0, 0), (True, None, False), True, "ttt", 3]:
        with pytest.raises(
            ValueError, match=r"wgrad_overwrite must be a \(w1, b1, w2\) tuple of three bools"
        ):
            mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=bad, **megatron)
    mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=[True, False, False], **megatron)  # a list of three is as good

    # a store needs a parameter that takes a gradient
    with pytest.raises(
        ValueError, match=r"wgrad_overwrite\[1\] is True but b1 has no gradient to store \(it is None\)"
    ):
        mlp_fp6(x, w1, None, w2, b2, wgrad_overwrite=(False, True, False), **megatron)
    with pytest.raises(
        ValueError, match=r"wgrad_overwrite\[1\] is True but b1 has no gradient to store \(it does not"
    ):
        mlp_fp6(x, w1, b1.detach(), w2, b2, wgrad_overwrite=(False, True, False), **megatron)
    mlp_fp6(x, w1, None, w2, b2, wgrad_overwrite=(True, False, True), **megatron)

    # ... into a bf16 contiguous buffer (accumulating into any other is fine)
    w2.main_grad = w2.main_grad.float()
    with pytest.raises(
        ValueError, match=r"wgrad_overwrite\[2\] is True but w2.main_grad is a torch.float32 contig"
    ):
        mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=(False, False, True), **megatron)
    mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=(True, True, False), **megatron)
    w1.main_grad = torch.zeros(w1.shape[1], w1.shape[0], dtype=BF16).T  # right shape, strided
    with pytest.raises(
        ValueError, match=r"wgrad_overwrite\[0\] is True but w1.main_grad is a torch.bfloat16 non-contig"
    ):
        mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=(True, False, False), **megatron)
    mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=(False, True, False), **megatron)


# ── b1's gradient returned: bgrad_into_main_grad=False ─────────────────────────────────────────────────────


def test_bgrad_into_main_grad_refuses_bad_arguments(monkeypatch):
    """``bgrad_into_main_grad=False`` is a mode of the Megatron pattern, and a store of b1 contradicts it: refused
    before anything runs, with a message. ``True`` is the default and needs nothing."""
    _install(monkeypatch, real=False)
    x, w1, b1, w2, b2 = (t.requires_grad_(True) for t in _good())
    _with_main_grads((w1, b1, w2))
    megatron = dict(config=AITER_CFG, fuse_bgrad_accum_pattern="megatron")

    with pytest.raises(
        ValueError, match="bgrad_into_main_grad=False.*needs fuse_bgrad_accum_pattern='megatron'"
    ):
        mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, bgrad_into_main_grad=False)
    with pytest.raises(ValueError, match="needs fuse_bgrad_accum_pattern='megatron'"):
        with torch.no_grad():  # refused before the grad mode is looked at
            mlp_fp6(x, w1, b1, w2, b2, config=AITER_CFG, bgrad_into_main_grad=False)
    mlp_fp6(
        x, w1, b1, w2, b2, config=AITER_CFG, bgrad_into_main_grad=True
    )  # the default, without the pattern
    for bad in (None, 0, 1, "no"):
        with pytest.raises(ValueError, match="bgrad_into_main_grad must be a bool"):
            mlp_fp6(x, w1, b1, w2, b2, bgrad_into_main_grad=bad, **megatron)

    # b1 is not stored into main_grad, so a True for it in the tuple is a contradiction; False (nothing stored) is fine
    with pytest.raises(
        ValueError,
        match=r"wgrad_overwrite\[1\] \(b1\) is True but bgrad_into_main_grad=False.*pass False for b1",
    ):
        mlp_fp6(
            x, w1, b1, w2, b2, wgrad_overwrite=(False, True, False), bgrad_into_main_grad=False, **megatron
        )
    with pytest.raises(ValueError, match=r"wgrad_overwrite\[1\] \(b1\) is True"):
        mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=(True, True, True), bgrad_into_main_grad=False, **megatron)
    for flags in ((True, False, True), (False, False, False), [True, False, False]):
        mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=flags, bgrad_into_main_grad=False, **megatron)
    mlp_fp6(x, w1, b1, w2, b2, wgrad_overwrite=(True, True, True), bgrad_into_main_grad=True, **megatron)


BGRAD_OFF_TUPLES = [
    pytest.param(None, id="none"),
    pytest.param((False, False, False), id="add"),
    pytest.param((True, False, True), id="store"),
    pytest.param((True, False, False), id="w1_stored"),
    pytest.param((False, False, True), id="w2_stored"),
]


@pytest.mark.parametrize("switch", [False, True])
@pytest.mark.parametrize("flags", BGRAD_OFF_TUPLES)
def test_bgrad_into_main_grad_false_returns_b1s_gradient_as_usual(
    monkeypatch, overwrite_switch, switch, flags
):
    """With ``bgrad_into_main_grad=False`` b1 needs no ``main_grad`` and no claim: its gradient comes back through
    autograd exactly as the default path returns it, ``mlp_fp6_bgrad_into_`` is not called and nothing is reported for
    it; w1 and w2 go to their ``main_grad`` as before (stored or added, by the tuple or the switch). With the default
    the same call sends b1's gradient to ``main_grad`` through that op."""
    _install(monkeypatch, real=True)
    overwrite_switch(switch)
    torch.manual_seed(19)
    ops = _operands(256, 256, 512, 256)
    grad_out = torch.randn(256, 256).to(BF16)
    ref_ops = _clone(*ops)
    mlp_fp6(*ref_ops, config=AITER_CFG).backward(grad_out)

    calls = []
    real_op = OPS_MLP.mlp_fp6_bgrad_into_
    monkeypatch.setattr(OPS_MLP, "mlp_fp6_bgrad_into_", lambda *args: calls.append(args) or real_op(*args))
    megatron = dict(config=AITER_CFG, fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=flags)

    got_ops = _clone(*ops)
    _with_main_grads((got_ops[1], got_ops[3]), poison=True)  # b1 has neither a main_grad nor a claim
    mlp_fp6(*got_ops, bgrad_into_main_grad=False, **megatron).backward(grad_out)

    assert calls == []
    assert not hasattr(got_ops[2], "main_grad") and not hasattr(got_ops[2], "grad_added_to_main_grad")
    assert torch.equal(got_ops[2].grad, ref_ops[2].grad) and got_ops[2].grad.dtype == BF16
    assert torch.equal(got_ops[0].grad, ref_ops[0].grad) and torch.equal(got_ops[4].grad, ref_ops[4].grad)
    stores = {1: flags[0] if flags else switch, 3: flags[2] if flags else switch}
    for pos, name in ((1, "w1"), (3, "w2")):
        got = got_ops[pos]
        assert got.grad_added_to_main_grad, name
        assert got.grad.shape == got.shape and got.grad.dtype == got.dtype, name  # the placeholder
    # poisoned buffers: a store makes them finite and equal to the returned gradient, an add leaves the NaN prior
    for pos in (1, 3):
        stored = torch.isfinite(got_ops[pos].main_grad).all().item()
        assert stored == stores[pos], pos
        if stored:
            assert torch.equal(got_ops[pos].main_grad, ref_ops[pos].grad), pos
    assert grad_ownership.begin_step() == {_slice_of(got_ops[pos].main_grad) for pos in (1, 3) if stores[pos]}

    # the default sends b1's gradient to main_grad through the op
    calls.clear()
    got_ops = _clone(*ops)
    _with_main_grads(got_ops[1:4])
    mlp_fp6(*got_ops, bgrad_into_main_grad=True, **{**megatron, "wgrad_overwrite": flags}).backward(grad_out)
    assert len(calls) == 1 and got_ops[2].grad_added_to_main_grad


@pytest.mark.parametrize("wgrad", ["aiter", "tilescale", "fp4"])
def test_wgrad_overwrite_needs_an_aligned_buffer_off_aiters_layout(monkeypatch, wgrad):
    """The switch's rule, as an error for a caller that asked for the store: off AITER's layout a ``main_grad`` at an
    odd offset (a bf16 buffer without the distributed optimizer's padding) cannot be stored into; AITER's reads any."""
    _install(monkeypatch, real=False)
    plan = _plan("aiter", "aiter", wgrad)
    monkeypatch.setattr(OPS_MLP, "mxfp6_linear_plan", lambda m, n, k, **kw: plan)
    x, w1, b1, w2, _ = _operands(M, K, F_, H, b2=False)
    base = torch.zeros(F_ * K + 8, dtype=BF16)
    _with_main_grads((b1, w2))
    w1.main_grad, w1.grad_added_to_main_grad = base[1 : 1 + F_ * K].view(F_, K), False  # 2 bytes off
    assert w1.main_grad.data_ptr() % 16 != 0
    call = lambda flags: mlp_fp6(  # noqa: E731
        x, w1, b1, w2, config=AITER_CFG, fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=flags
    )
    call((False, True, True))  # accumulating, or storing into the aligned ones, is fine
    if wgrad == "aiter":
        call((True, True, True))
    else:
        with pytest.raises(
            ValueError,
            match=rf"wgrad_overwrite\[0\] is True but w1.main_grad is not 16-byte aligned.*{wgrad!r}",
        ):
            call((True, True, True))


def test_wgrad_overwrite_does_not_read_the_address_while_compiling(monkeypatch):
    """``data_ptr()`` is not available on a traced tensor, so while compiling the forward leaves the alignment of a
    store buffer to the GEMM (which raises at runtime) instead of reading it."""
    _install(monkeypatch, real=False)
    plan = _plan("aiter", "aiter", "tilescale")
    monkeypatch.setattr(OPS_MLP, "mxfp6_linear_plan", lambda m, n, k, **kw: plan)
    x, w1, b1, w2, _ = _operands(M, K, F_, H, b2=False)
    base = torch.zeros(F_ * K + 8, dtype=BF16)
    _with_main_grads((b1, w2))
    w1.main_grad, w1.grad_added_to_main_grad = base[1 : 1 + F_ * K].view(F_, K), False  # 2 bytes off
    assert w1.main_grad.data_ptr() % 16 != 0

    def call():
        mlp_fp6(
            x, w1, b1, w2, config=AITER_CFG, fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=(True,) * 3
        )

    with pytest.raises(ValueError, match="not 16-byte aligned"):
        call()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    call()  # the address is not looked at


# ── kernels (gfx950) ───────────────────────────────────────────────────────────────────────────────────────────

# (M, K, F, H): a small MLP, and a Flux double-block feed-forward at 8192 tokens
SMALL_SHAPE, FLUX_SHAPE = (512, 1024, 2048, 1024), (8192, 3072, 12288, 3072)
KERNEL_SHAPES = [pytest.param(SMALL_SHAPE, id="small"), pytest.param(FLUX_SHAPE, id="flux_ff")]
KERNEL_CONFIGS = {
    "mxfp6_bwd": Float6QuantConfig(),
    "mxfp4_bwd": Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2),
    "hybrid": Float6QuantConfig(default_backend=BackendType.FLYDSL_HYBRID),
    # MXFP6 forward with FLYDSL_HYBRID GEMMs and MXFP4 dgrad / wgrad
    "recipe": Float6QuantConfig(
        default_backend=BackendType.FLYDSL_HYBRID, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2
    ),
}
# The fused packer evaluates GELU as 2 / (1 + exp(-2u)) where the unfused chain uses ATen's: a few packed codes per
# million differ by one step, so the two chains' errors against the fp32 reference differ by far less than this.
ERROR_RATIO = 1.10


def _fp32_reference(x, w1, b1, w2, b2, grad_out):
    leaves = [t.detach().float().requires_grad_(True) for t in (x, w1, b1, w2, b2)]
    xf, w1f, b1f, w2f, b2f = leaves
    out = F.gelu(xf @ w1f.T + b1f, approximate="tanh") @ w2f.T + b2f
    out.backward(grad_out.float())
    return out.detach(), [t.grad for t in leaves]


@requires_gfx950
@pytest.mark.parametrize("config_name", list(KERNEL_CONFIGS))
@pytest.mark.parametrize("shape", KERNEL_SHAPES)
def test_fused_error_against_fp32_reference_is_the_unfused_chains(shape, config_name):
    """The output and the x, w1, b1, w2 and b2 gradients of ``mlp_fp6`` are as close to an fp32 reference as the
    unfused ``gemm_fp6`` chain's: the ratio of the two chains' errors is at most 1.10 for every one of them."""
    config = KERNEL_CONFIGS[config_name]
    m, k, f, h = shape
    torch.manual_seed(7)
    device = torch.device("cuda")

    def make(*dims, scale=1.0):
        return (torch.randn(dims, device=device) * scale).to(BF16)

    ops = (
        make(m, k),
        make(f, k, scale=k**-0.5),
        make(f, scale=0.5),
        make(h, f, scale=f**-0.5),
        make(h, scale=0.5),
    )
    grad_out = make(m, h)
    ref_out, ref_grads = _fp32_reference(*ops, grad_out)

    def run(fn):
        leaves = [t.detach().clone().requires_grad_(True) for t in ops]
        out = fn(*leaves, config)
        out.backward(grad_out)
        return out.detach(), [t.grad for t in leaves]

    fused_out, fused_grads = run(lambda x, w1, b1, w2, b2, c: mlp_fp6(x, w1, b1, w2, b2, config=c))
    unfused_out, unfused_grads = run(_unfused)

    for name, ref, fused, unfused in zip(
        ("out", "x", "w1", "b1", "w2", "b2"),
        (ref_out, *ref_grads),
        (fused_out, *fused_grads),
        (unfused_out, *unfused_grads),
    ):
        e_fused, e_unfused = relative_error(ref, fused), relative_error(ref, unfused)
        assert e_fused < 0.5, f"{name}: error {e_fused:.4f} against the fp32 reference"
        assert e_fused <= ERROR_RATIO * e_unfused + 1e-4, (
            f"{name}: fused {e_fused:.5f}, unfused {e_unfused:.5f}"
        )
        assert relative_error(unfused, fused) < 2e-2, (
            f"{name}: the two chains differ by more than their noise"
        )


@requires_gfx950
def test_forward_without_backward_equals_forward_with_it():
    m, k, f, h = 512, 1024, 2048, 1024
    torch.manual_seed(3)
    x, w1, b1, w2, b2 = (
        (torch.randn(dims, device="cuda") * 0.1).to(BF16).requires_grad_(True)
        for dims in ((m, k), (f, k), (f,), (h, f), (h,))
    )
    with_grad = mlp_fp6(x, w1, b1, w2, b2)
    with torch.no_grad():
        without = mlp_fp6(x, w1, b1, w2, b2)
    assert with_grad.requires_grad and not without.requires_grad
    assert torch.equal(with_grad, without)


@requires_gfx950
@pytest.mark.parametrize("config_name", ["mxfp6_bwd", "mxfp4_bwd"])
def test_ops_fake_matches_real(config_name):
    m, k, f, h = 512, 1024, 2048, 1024
    config = KERNEL_CONFIGS[config_name]
    plan1 = mxfp6_linear_plan(m, f, k, trans_b=True, config=config, device=torch.device("cuda"))
    plan2 = mxfp6_linear_plan(m, h, f, trans_b=True, config=config, device=torch.device("cuda"))
    l1, l2 = impl.join_mlp_fp6_layouts(plan1), impl.join_mlp_fp6_layouts(plan2)
    x, w1, b1, w2 = (torch.randn(dims, device="cuda").to(BF16) for dims in ((m, k), (f, k), (f,), (h, f)))
    real = impl.mlp_fp6_fwd_impl(x, w1, b1, w2, l1, l2, True, None)
    grad_out = torch.randn(m, h, device="cuda").to(BF16)
    real_bwd = impl.mlp_fp6_bwd_impl(grad_out, *real[1:], b1, l1, l2, k, True, None)
    with FakeTensorMode() as mode:
        fake = impl.mlp_fp6_fwd_impl(*(mode.from_tensor(t) for t in (x, w1, b1, w2)), l1, l2, True, None)
        fake_bwd = impl.mlp_fp6_bwd_impl(
            mode.from_tensor(grad_out),
            *(mode.from_tensor(t) for t in fake[1:]),
            mode.from_tensor(b1),
            l1,
            l2,
            k,
            True,
            None,
        )
    assert [(t.shape, t.dtype) for t in fake] == [(t.shape, t.dtype) for t in real]
    assert [(t.shape, t.dtype) for t in fake_bwd] == [(t.shape, t.dtype) for t in real_bwd]


@requires_gfx950
def test_torch_compile_forward_and_backward():
    """The op traces (the fakes allocate) and a compiled step matches the eager one."""
    m, k, f, h = 512, 1024, 2048, 1024
    torch.manual_seed(5)
    ops = tuple(
        (torch.randn(dims, device="cuda") * 0.1).to(BF16) for dims in ((m, k), (f, k), (f,), (h, f), (h,))
    )
    grad_out = torch.randn(m, h, device="cuda").to(BF16)

    def run(fn):
        leaves = [t.detach().clone().requires_grad_(True) for t in ops]
        out = fn(*leaves)
        out.backward(grad_out)
        return out.detach(), [t.grad for t in leaves]

    eager_out, eager_grads = run(lambda *a: mlp_fp6(*a))
    compiled = torch.compile(lambda *a: mlp_fp6(*a), backend="inductor", fullgraph=True)
    comp_out, comp_grads = run(compiled)
    for name, e, c in zip(
        ("out", "x", "w1", "b1", "w2", "b2"), (eager_out, *eager_grads), (comp_out, *comp_grads)
    ):
        assert relative_error(e, c) < 1e-2, name


# ── the backend and the layouts the op uses, under strict dispatch (gfx950) ───────────────────────────────────

# FLYDSL_HYBRID is raced or planned only where the MXFP6 setting names it (a pin, ``Float6QuantConfig.default_backend``
# or an MXFP6 autotune request); the layout of ``"auto"`` is AITER's otherwise. The bit-identity tests below compare the
# op with a reference that asks the same plan functions the same questions, so they would pass whichever backend and
# layout the plan gave; these tests state them. ``PRIMUS_TURBO_STRICT_DISPATCH=1`` turns a warned fallback to another
# backend into an error, so a call that did not get the backend and the layout asked for cannot pass.


@pytest.fixture
def strict_dispatch(monkeypatch):
    """Strict dispatch with no backend pin, no process-wide autotune and an empty dispatch report."""
    for name in ("PRIMUS_TURBO_GEMM_BACKEND", "PRIMUS_TURBO_AUTO_TUNE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield
    monkeypatch.undo()
    GlobalBackendManager.reset()
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    reset_dispatch_report()


def _spy_the_gemms(monkeypatch):
    """Call-through spies on the two GEMM entries the op calls: ``(entry, (m, n, k), layout, default_backend)``."""
    log = []
    real, real_out = a6w6set.gemm_fp6_impl, a6w6set.gemm_fp6_out_impl

    def gemm(
        a, a_s, b, b_s, m, n, k, out_dtype, granularity, bias=None, layout="aiter", default_backend=None
    ):
        log.append(("gemm", (m, n, k), layout, default_backend))
        return real(a, a_s, b, b_s, m, n, k, out_dtype, granularity, bias, layout, default_backend)

    def out_gemm(
        a,
        a_s,
        b,
        b_s,
        out,
        m,
        n,
        k,
        granularity,
        bias=None,
        record_ownership=False,
        layout="aiter",
        default_backend=None,
    ):
        log.append(("out_gemm", (m, n, k), layout, default_backend))
        return real_out(
            a, a_s, b, b_s, out, m, n, k, granularity, bias, record_ownership, layout, default_backend
        )

    monkeypatch.setattr(a6w6set, "gemm_fp6_impl", gemm)
    monkeypatch.setattr(a6w6set, "gemm_fp6_out_impl", out_gemm)
    return log


def _fp6_dispatch_rows():
    return [r for r in dispatch_report() if r["dispatcher"] == "GEMMFP6KernelDispatcher"]


def _run_and_describe(shape, config, monkeypatch, pattern="plain"):
    """Forward and backward of ``mlp_fp6`` at ``shape`` with the GEMM entries spied: ``(plans, log, rows)``, the plans
    of the two linears, the entries' calls in order, and the MXFP6 dispatcher's ``(backend, source)`` of every call."""
    m, k, f, h = shape
    log = _spy_the_gemms(monkeypatch)
    ops, grads = _gpu_operands(shape, seed=23)
    kwargs = {}
    if pattern == "megatron_store":
        for t in ops[1:4]:
            t.main_grad = torch.zeros(t.shape, dtype=BF16, device="cuda")
            t.grad_added_to_main_grad = False
        kwargs = dict(fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=(True, True, True))
    grad_ownership.begin_step()
    grad_ownership.begin_step()
    try:
        out = mlp_fp6(*ops, config=config, **kwargs)
        out.backward(grads[0])
        torch.cuda.synchronize()
    finally:
        grad_ownership.begin_step()
    if pattern == "megatron_store":
        for name, t in zip(("w1", "b1", "w2"), ops[1:4]):
            assert torch.isfinite(t.main_grad).all() and t.main_grad.abs().max() > 0, name
    plans = tuple(
        mxfp6_linear_plan(m, n, kk, trans_a=False, trans_b=True, config=config, device=ops[0].device)
        for n, kk in ((f, k), (h, f))
    )
    rows = _fp6_dispatch_rows()
    print(
        f"DISPATCH {pattern} {shape}: plans={[tuple(p[:3]) for p in plans]} "
        f"calls={[(c[0], c[1], c[2], c[3]) for c in log]} rows={[(r['backend'], r['source'], r['calls']) for r in rows]}"
    )
    return plans, log, rows


def _assert_fp6_calls_were_dispatched_as(log, rows, backend, source):
    """Every MXFP6 call of ``log`` (all but the MXFP4 ones) went through the dispatcher once, to ``backend``."""
    assert {(r["backend"], r["source"]) for r in rows} == {(backend, source)}, rows
    assert sum(r["calls"] for r in rows) == sum(c[2] != "fp4" for c in log), (log, rows)
    assert [r for r in dispatch_report() if r["source"] == "fallback"] == []


@requires_gfx950
@pytest.mark.parametrize("pattern", ["plain", "megatron_store"])
@pytest.mark.parametrize("config_name", list(KERNEL_CONFIGS))
def test_backend_and_layouts_under_strict_dispatch(config_name, pattern, strict_dispatch, monkeypatch):
    """At the Flux feed-forward shape, the configs that name FLYDSL_HYBRID by ``default_backend`` (``hybrid``, and the
    Flux ``recipe`` with MXFP4 dgrad / wgrad) run every MXFP6 GEMM of the op on it, passed as the default backend (not
    a pin: source ``default``), with the forward GEMMs in the tilescale layout; the configs that do not run them on
    the native FLYDSL kernel on AITER's layout, with no tilescale operand anywhere. MXFP4 backward GEMMs plan ``fp4``.
    Nothing falls back (strict dispatch raises), with the weight gradients computed into ``main_grad`` as well."""
    shape = FLUX_SHAPE
    config = KERNEL_CONFIGS[config_name]
    m, k, f, h = shape
    opted_in = config.default_backend == BackendType.FLYDSL_HYBRID
    fp4_backward = config.dgrad_format == Format.E2M1_X2
    plans, log, rows = _run_and_describe(shape, config, monkeypatch, pattern)

    assert len(log) == 6
    # the forward GEMMs run first, fc1's and then fc2's (the shapes of fc2's forward and fc1's dgrad coincide)
    assert [(c[1], c[2]) for c in log[:2]] == [((m, f, k), plans[0].fwd), ((m, h, f), plans[1].fwd)]
    assert {plan.fwd for plan in plans} == {"tilescale" if opted_in else "aiter"}
    backward = {"fp4"} if fp4_backward else {"tilescale" if opted_in else "aiter"}
    assert {plan.dgrad for plan in plans} | {plan.wgrad for plan in plans} == backward
    assert {c[2] for c in log} == {"tilescale" if opted_in else "aiter"} | backward
    hybrid = BackendType.FLYDSL_HYBRID.value if opted_in else None
    assert {c[3] for c in log} == {hybrid}
    if pattern == "megatron_store":
        assert sorted(c[0] for c in log) == ["gemm"] * 4 + ["out_gemm"] * 2
    _assert_fp6_calls_were_dispatched_as(log, rows, "FLYDSL_HYBRID" if opted_in else "FLYDSL", "default")


@requires_gfx950
@pytest.mark.parametrize("how", ["default_backend", "pin"])
def test_the_flux_recipe_is_opted_in_by_the_config_or_by_a_pin(how, strict_dispatch, monkeypatch):
    """The two explicit ways of naming the hybrid give the same plan and the same GEMMs: the config's
    ``default_backend`` (source ``default``) or ``set_gemm_backend`` for MXFP6 (source ``user``)."""
    shape = FLUX_SHAPE
    if how == "pin":
        config = Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2)
        GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL_HYBRID, PrecisionType.FP6)
    else:
        config = KERNEL_CONFIGS["recipe"]
    plans, log, rows = _run_and_describe(shape, config, monkeypatch)
    assert {plan.fwd for plan in plans} == {"tilescale"}
    assert {plan.dgrad for plan in plans} | {plan.wgrad for plan in plans} == {"fp4"}
    assert {c[2] for c in log} == {"tilescale", "fp4"}
    expected_default = BackendType.FLYDSL_HYBRID.value if how == "default_backend" else None
    assert {c[3] for c in log} == {expected_default}
    _assert_fp6_calls_were_dispatched_as(
        log, rows, "FLYDSL_HYBRID", "default" if how == "default_backend" else "user"
    )


@requires_gfx950
def test_the_process_wide_autotune_alone_keeps_the_native_kernel_on_aiters_layout(
    strict_dispatch, monkeypatch
):
    """``PRIMUS_TURBO_AUTO_TUNE`` with nothing MXFP6-specific is no opt-in: the default config's op plans AITER's
    layout and times and runs the native FLYDSL kernel only, whatever the shape."""
    GlobalBackendManager.set_auto_tune(True)
    plans, log, rows = _run_and_describe(SMALL_SHAPE, KERNEL_CONFIGS["mxfp6_bwd"], monkeypatch)
    assert {layout for plan in plans for layout in plan[:3]} == {"aiter"}
    assert {c[2] for c in log} == {"aiter"} and {c[3] for c in log} == {None}
    assert {r["backend"] for r in rows} == {"FLYDSL"}
    assert {r["backend"] for r in dispatch_report()} == {"FLYDSL"}


# ── A reference composition for the main_grad path (gfx950) ───────────────────────────────────────────────────

# The composition Primus's Megatron MXFP6 extension uses for this block (its MLP Function with the weight-gradient and
# bias-gradient helpers), call for call on the Turbo packers and GEMMs, with its per-weight modes as explicit
# arguments. The layouts of the six GEMMs come from the linears' plans (``mxfp6_linear_plan``), which is what the
# extension asks Turbo for GEMM by GEMM. Only what the test needs: a 2-D input, the layouts and the backend as
# arguments, no no-grad path.
_RETURN, _ACCUMULATE, _OVERWRITE = 0, 1, 2  # returned, added into main_grad, stored into it
_GRAN = ScalingGranularity.MX_BLOCKWISE.value


def _ref_wgrad(mode, weight, g_col, g_col_s, a_col, a_col_s, n, k, m, layout, backend):
    """The reference's wgrad helper: the weight gradient ``[N, K] = g^T @ a`` returned, stored into
    ``weight.main_grad`` with beta = 0 (and reported to the ownership log), or added into it."""
    if mode == _RETURN:
        return gemm_fp6_impl(
            g_col, g_col_s, a_col, a_col_s, n, k, m, BF16, _GRAN, layout=layout, default_backend=backend
        )
    main_grad = weight.main_grad
    if mode == _OVERWRITE:
        gemm_fp6_out_impl(
            g_col,
            g_col_s,
            a_col,
            a_col_s,
            main_grad,
            n,
            k,
            m,
            _GRAN,
            None,
            True,
            layout=layout,
            default_backend=backend,
        )
    else:
        main_grad.add_(
            gemm_fp6_impl(
                g_col, g_col_s, a_col, a_col_s, n, k, m, BF16, _GRAN, layout=layout, default_backend=backend
            )
        )
    return torch.empty_like(weight)


def _ref_small_grad(mode, param, partial):
    """The reference's bias helper: ``partial.sum(0)`` returned, copied into ``main_grad`` or added to it."""
    if mode == _RETURN:
        return partial.sum(0).to(BF16)
    main_grad = param.main_grad
    if mode == _OVERWRITE:
        main_grad.copy_(partial.sum(0).to(main_grad.dtype))
    else:
        main_grad.add_(partial.sum(0).to(param.dtype))
    return torch.empty_like(param)


class _MegatronMLPReference(torch.autograd.Function):
    """The reference MLP Function on a 2-D input: fc1 GEMM, the bias and GELU folded into the packer of fc2's
    operand, fc2 GEMM; backward with ``y1`` and the column packs saved."""

    @staticmethod
    def forward(ctx, x, w1, b1, w2, fc1, fc2, w1_mode, w2_mode, b1_mode, backend):
        (f1, d1, g1), (f2, d2, g2) = fc1, fc2  # each linear's (forward, dgrad, wgrad) GEMM layouts
        role = mxfp6_pack_role
        m, k = x.shape
        f, h = w1.shape[0], w2.shape[0]
        x_row, x_row_s, x_col, x_col_s = quantize_mxfp6_dual(x, role(f1, True), role(g1, False))
        w1_row, w1_row_s, w1_col, w1_col_s = quantize_mxfp6_dual(w1, role(f1, False), role(d1, False))
        y1 = gemm_fp6_impl(
            x_row, x_row_s, w1_row, w1_row_s, m, f, k, BF16, _GRAN, None, layout=f1, default_backend=backend
        )
        a_row, a_row_s, a_col, a_col_s, _ = quantize_mxfp6_fused_dual(
            y1, None, b1, MXFP6Prologue.BIAS_GELU, False, role(f2, True), role(g2, False)
        )
        w2_row, w2_row_s, w2_col, w2_col_s = quantize_mxfp6_dual(w2, role(f2, False), role(d2, False))
        out = gemm_fp6_impl(
            a_row, a_row_s, w2_row, w2_row_s, m, h, f, BF16, _GRAN, None, layout=f2, default_backend=backend
        )
        blobs = (x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s)
        ctx.save_for_backward(y1, *blobs, b1, w1, w2)
        ctx.cfg = (fc1, fc2, (w1_mode, w2_mode, b1_mode), (m, k, f, h), backend)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        y1, *rest = ctx.saved_tensors
        blobs, (b1, w1, w2) = rest[:8], rest[8:]
        x_col, x_col_s, a_col, a_col_s, w1_col, w1_col_s, w2_col, w2_col_s = blobs
        (_, d1, g1), (_, d2, g2) = ctx.cfg[0], ctx.cfg[1]
        w1_mode, w2_mode, b1_mode = ctx.cfg[2]
        m, k, f, h = ctx.cfg[3]
        backend = ctx.cfg[4]
        role = mxfp6_pack_role
        g2_row, g2_row_s, g2_col, g2_col_s = quantize_mxfp6_dual(
            grad_out.contiguous(), role(d2, True), role(g2, True)
        )
        grad_act = gemm_fp6_impl(
            g2_row, g2_row_s, w2_col, w2_col_s, m, f, h, BF16, _GRAN, layout=d2, default_backend=backend
        )
        grad_w2 = _ref_wgrad(w2_mode, w2, g2_col, g2_col_s, a_col, a_col_s, h, f, m, g2, backend)
        g1_row, g1_row_s, g1_col, g1_col_s, b1_sum = quantize_mxfp6_fused_dual(
            y1, grad_act, b1, MXFP6Prologue.BIAS_GELU_BACKWARD, True, role(d1, True), role(g1, True)
        )
        grad_x = gemm_fp6_impl(
            g1_row, g1_row_s, w1_col, w1_col_s, m, k, f, BF16, _GRAN, layout=d1, default_backend=backend
        )
        grad_w1 = _ref_wgrad(w1_mode, w1, g1_col, g1_col_s, x_col, x_col_s, f, k, m, g1, backend)
        grad_b1 = _ref_small_grad(b1_mode, b1, b1_sum)
        return grad_x, grad_w1, grad_b1, grad_w2, None, None, None, None, None, None


def _megatron_reference(x, w1, b1, w2, b2, config, mode):
    """The reference composition on the layouts ``config`` plans for fc1 and fc2 (``mode``: ``_RETURN``,
    ``_ACCUMULATE`` or ``_OVERWRITE``, for the two weights and fc1's bias alike, or a ``(w1, b1, w2)`` tuple of them,
    as Primus picks them per weight); fc2's bias is added by the caller."""
    w1_mode, b1_mode, w2_mode = (mode,) * 3 if isinstance(mode, int) else mode
    m, k = x.shape
    f, h = w1.shape[0], w2.shape[0]
    fc1 = mxfp6_linear_plan(m, f, k, trans_a=False, trans_b=True, config=config, device=x.device)
    fc2 = mxfp6_linear_plan(m, h, f, trans_a=False, trans_b=True, config=config, device=x.device)
    backend = None if config.default_backend is None else config.default_backend.value
    out = _MegatronMLPReference.apply(
        x, w1, b1, w2, tuple(fc1[:3]), tuple(fc2[:3]), w1_mode, w2_mode, b1_mode, backend
    )
    return out if b2 is None else out + b2


def _gpu_operands(shape, seed):
    """``(x, w1, b1, w2, b2)`` bf16 on the GPU as the error test builds them, and a gradient for the output."""
    m, k, f, h = shape
    torch.manual_seed(seed)

    def make(*dims, scale=1.0):
        return (torch.randn(dims, device="cuda") * scale).to(BF16)

    ops = (
        make(m, k),
        make(f, k, scale=k**-0.5),
        make(f, scale=0.5),
        make(h, f, scale=f**-0.5),
        make(h, scale=0.5),
    )
    return tuple(t.requires_grad_(True) for t in ops), [make(m, h) for _ in range(2)]


@requires_gfx950
@pytest.mark.parametrize("config_name", list(KERNEL_CONFIGS))
@pytest.mark.parametrize("shape", KERNEL_SHAPES)
def test_default_path_is_bit_identical_to_the_megatron_composition(config_name, shape):
    """Without the pattern ``mlp_fp6`` returns the output and every gradient bit for bit as the reference composition
    does when it returns them: the op is that composition, with the packers' column sums for fc1's
    bias gradient."""
    config = KERNEL_CONFIGS[config_name]
    ops, grads = _gpu_operands(shape, seed=21)

    def run(fn):
        leaves = _clone(*ops)
        out = fn(*leaves)
        out.backward(grads[0])
        torch.cuda.synchronize()
        return out.detach(), [t.grad for t in leaves]

    got_out, got_grads = run(lambda *a: mlp_fp6(*a, config=config))
    ref_out, ref_grads = run(lambda *a: _megatron_reference(*a, config, _RETURN))
    assert torch.equal(got_out, ref_out)
    for name, ref, got in zip(("x", "w1", "b1", "w2", "b2"), ref_grads, got_grads):
        assert torch.equal(got, ref), name


MAIN_GRAD_MODES = [
    pytest.param(BF16, False, id="accumulate_bf16"),
    pytest.param(torch.float32, False, id="accumulate_fp32"),
    pytest.param(BF16, True, id="overwrite_bf16"),
]


@requires_gfx950
@pytest.mark.parametrize("main_dtype, overwrite", MAIN_GRAD_MODES)
@pytest.mark.parametrize("config_name", ["mxfp6_bwd", "recipe"])
@pytest.mark.parametrize("shape", KERNEL_SHAPES)
def test_main_grad_is_bit_identical_to_the_megatron_function(
    shape, config_name, main_dtype, overwrite, monkeypatch
):
    """``fuse_bgrad_accum_pattern="megatron"`` against the reference Function on identical inputs and identical starting
    ``main_grad``s: the output, ``x``'s gradient and the ``main_grad`` of w1, w2 and b1 are bit-identical after each of
    two microbatches (beta = 1 on a non-zero buffer, fp32 or bf16), or after the single store of the overwrite mode
    (a NaN-poisoned bf16 buffer), whose slices are reported to the ownership log."""
    config = KERNEL_CONFIGS[config_name]
    monkeypatch.setenv(SWITCH, "1" if overwrite else "0")
    envs.reset_cache(SWITCH)
    grad_ownership.begin_step()
    grad_ownership.begin_step()
    try:
        ops, grads = _gpu_operands(shape, seed=22)
        steps = grads[:1] if overwrite else grads
        mode = _OVERWRITE if overwrite else _ACCUMULATE

        def setup():
            leaves = _clone(*ops)
            for t in leaves[1:4]:
                g = torch.Generator(device="cuda").manual_seed(5)  # the same prior in both copies
                t.main_grad = (
                    torch.full(t.shape, float("nan"), dtype=main_dtype, device="cuda")
                    if overwrite
                    else (torch.randn(t.shape, device="cuda", generator=g) * 0.1).to(main_dtype)
                )
                t.grad_added_to_main_grad = False
            return leaves

        ref_ops, got_ops = setup(), setup()
        for step, g_out in enumerate(steps):
            ref_out = _megatron_reference(*ref_ops, config, mode)
            ref_out.backward(g_out)
            ref_written = grad_ownership.begin_step()
            got_out = mlp_fp6(*got_ops, config=config, fuse_bgrad_accum_pattern="megatron")
            got_out.backward(g_out)
            got_written = grad_ownership.begin_step()
            torch.cuda.synchronize()

            assert torch.equal(got_out, ref_out), f"output, microbatch {step}"
            assert torch.equal(got_ops[0].grad, ref_ops[0].grad), f"x gradient, microbatch {step}"
            assert torch.equal(got_ops[4].grad, ref_ops[4].grad), f"b2 gradient, microbatch {step}"
            for name, ref, got in zip(("w1", "b1", "w2"), ref_ops[1:4], got_ops[1:4]):
                assert got.main_grad.dtype == main_dtype
                assert torch.isfinite(got.main_grad.float()).all(), name
                assert torch.equal(got.main_grad, ref.main_grad), f"{name}.main_grad, microbatch {step}"
                assert got.grad_added_to_main_grad, name
                assert got.grad.shape == got.shape and got.grad.dtype == got.dtype, name  # the placeholder
            owned = {_slice_of(t.main_grad) for t in got_ops[1:4]} if overwrite else set()
            assert got_written == owned
            # the reference Function records the weights' stores; fc1's bias is left to the framework's DDP hook
            assert ref_written == ({_slice_of(t.main_grad) for t in ref_ops[1:4:2]} if overwrite else set())
    finally:
        monkeypatch.delenv(SWITCH, raising=False)
        envs.reset_cache(SWITCH)


# (main_grad dtype, how the weights' gradients are stored: "add" onto a prior, or by the caller's tuple or the switch)
BGRAD_OFF_MODES = [
    pytest.param(BF16, "add", id="accumulate_bf16"),
    pytest.param(torch.float32, "add", id="accumulate_fp32"),
    pytest.param(BF16, "tuple", id="overwrite_bf16_tuple"),
    pytest.param(BF16, "switch", id="overwrite_bf16_switch"),
]


@requires_gfx950
@pytest.mark.parametrize("main_dtype, how", BGRAD_OFF_MODES)
@pytest.mark.parametrize("config_name", ["mxfp6_bwd", "recipe"])
@pytest.mark.parametrize("shape", KERNEL_SHAPES)
def test_bgrad_into_main_grad_false_is_bit_identical_to_the_megatron_function(
    shape, config_name, main_dtype, how, overwrite_switch
):
    """A framework with its small-grads routing off: w1 and w2 go to ``main_grad`` (added onto a prior in bf16 or fp32
    over two microbatches, or stored into a NaN-poisoned bf16 buffer by the caller's tuple or the switch), and b1's
    gradient comes back through autograd, after which the framework's hook adds it to b1's ``main_grad`` (bf16 onto
    bf16 or fp32). The output, ``x``'s and ``b2``'s gradients, b1's returned gradient and all three ``main_grad``s are
    bit-identical to the reference Function in the same modes (weights accumulated or stored, b1 returned, then the
    same add); b1 is not claimed and the slices reported are the two weights'."""
    config = KERNEL_CONFIGS[config_name]
    overwrite = how != "add"
    overwrite_switch(how == "switch")
    ops, grads = _gpu_operands(shape, seed=24)
    steps = grads[:1] if overwrite else grads
    weight_mode = _OVERWRITE if overwrite else _ACCUMULATE
    flags = (True, False, True) if how == "tuple" else None

    def setup():
        leaves = _clone(*ops)
        for pos in (1, 2, 3):  # w1, b1, w2
            g = torch.Generator(device="cuda").manual_seed(9)  # the same prior in both copies
            leaves[pos].main_grad = (
                torch.full(leaves[pos].shape, float("nan"), dtype=main_dtype, device="cuda")
                if overwrite and pos != 2  # b1's buffer always has contents: the hook adds to it
                else (torch.randn(leaves[pos].shape, device="cuda", generator=g) * 0.1).to(main_dtype)
            )
            leaves[pos].grad_added_to_main_grad = False
        return leaves

    ref_ops, got_ops = setup(), setup()
    for step, g_out in enumerate(steps):
        ref_out = _megatron_reference(*ref_ops, config, (weight_mode, _RETURN, weight_mode))
        ref_out.backward(g_out)
        ref_written = grad_ownership.begin_step()
        got_out = mlp_fp6(
            *got_ops,
            config=config,
            fuse_bgrad_accum_pattern="megatron",
            wgrad_overwrite=flags,
            bgrad_into_main_grad=False,
        )
        got_out.backward(g_out)
        got_written = grad_ownership.begin_step()
        torch.cuda.synchronize()

        assert torch.equal(got_out, ref_out), f"output, microbatch {step}"
        assert torch.equal(got_ops[0].grad, ref_ops[0].grad), f"x gradient, microbatch {step}"
        assert torch.equal(got_ops[4].grad, ref_ops[4].grad), f"b2 gradient, microbatch {step}"
        assert got_ops[2].grad.dtype == BF16 and torch.equal(got_ops[2].grad, ref_ops[2].grad), "b1 gradient"
        assert not got_ops[2].grad_added_to_main_grad  # b1 is not claimed: the hook adds its gradient
        for ops_ in (ref_ops, got_ops):  # the framework's hook: .grad onto main_grad, then dropped
            ops_[2].main_grad.add_(ops_[2].grad)
            ops_[2].grad = None
        for name, pos in (("w1", 1), ("b1", 2), ("w2", 3)):
            ref, got = ref_ops[pos], got_ops[pos]
            assert got.main_grad.dtype == main_dtype
            assert torch.isfinite(got.main_grad.float()).all(), name
            assert torch.equal(got.main_grad, ref.main_grad), f"{name}.main_grad, microbatch {step}"
        for pos in (1, 3):
            assert got_ops[pos].grad_added_to_main_grad
            assert got_ops[pos].grad.shape == got_ops[pos].shape  # the placeholder
        owned = {_slice_of(got_ops[pos].main_grad) for pos in (1, 3)} if overwrite else set()
        assert got_written == owned
        assert ref_written == ({_slice_of(ref_ops[pos].main_grad) for pos in (1, 3)} if overwrite else set())


# (w1, b1, w2): the mode of each, and the dtype of its main_grad; and the process-wide switch the tuple must outrank
MIXED_MODES = [
    pytest.param(
        (_OVERWRITE, _ACCUMULATE, _ACCUMULATE), (BF16, BF16, torch.float32), True, id="w1_stored_switch_on"
    ),
    pytest.param(
        (_ACCUMULATE, _OVERWRITE, _ACCUMULATE), (torch.float32, BF16, BF16), False, id="b1_stored_switch_off"
    ),
    pytest.param((_ACCUMULATE, _ACCUMULATE, _OVERWRITE), (BF16, BF16, BF16), True, id="w2_stored_switch_on"),
]


@requires_gfx950
@pytest.mark.parametrize("modes, dtypes, switch", MIXED_MODES)
@pytest.mark.parametrize("config_name", ["mxfp6_bwd", "recipe"])
@pytest.mark.parametrize("shape", KERNEL_SHAPES)
def test_wgrad_overwrite_mixed_modes_are_bit_identical_to_the_megatron_function(
    shape, config_name, modes, dtypes, switch, overwrite_switch
):
    """A call that mixes the modes, as Megatron's per-weight choice does (a bf16 contiguous buffer is stored into, any
    other is added to): some gradients are stored (a NaN-poisoned bf16 buffer), the others added (a non-zero prior, bf16
    or fp32), whichever way the process-wide switch is set, and the output, ``x``'s gradient and all three
    ``main_grad``s are bit-identical to the reference Function with the same modes; a second call adds onto all of them.
    The stores are reported (the reference Function reports the weights'; fc1's bias is reported by the framework's
    DDP hook, by the op here)."""
    config = KERNEL_CONFIGS[config_name]
    overwrite_switch(switch)
    ops, grads = _gpu_operands(shape, seed=23)

    def setup():
        leaves = _clone(*ops)
        for t, mode, dtype in zip((leaves[1], leaves[2], leaves[3]), modes, dtypes):  # w1, b1, w2
            g = torch.Generator(device="cuda").manual_seed(7)  # the same prior in both copies
            t.main_grad = (
                torch.full(t.shape, float("nan"), dtype=dtype, device="cuda")
                if mode == _OVERWRITE
                else (torch.randn(t.shape, device="cuda", generator=g) * 0.1).to(dtype)
            )
            t.grad_added_to_main_grad = False
        return leaves

    ref_ops, got_ops = setup(), setup()
    for step, g_out in enumerate(grads):
        step_modes = modes if step == 0 else (_ACCUMULATE,) * 3
        ref_out = _megatron_reference(*ref_ops, config, step_modes)
        ref_out.backward(g_out)
        ref_written = grad_ownership.begin_step()
        got_out = mlp_fp6(
            *got_ops,
            config=config,
            fuse_bgrad_accum_pattern="megatron",
            wgrad_overwrite=tuple(mode == _OVERWRITE for mode in step_modes),
        )
        got_out.backward(g_out)
        got_written = grad_ownership.begin_step()
        torch.cuda.synchronize()

        assert torch.equal(got_out, ref_out), f"output, microbatch {step}"
        assert torch.equal(got_ops[0].grad, ref_ops[0].grad), f"x gradient, microbatch {step}"
        assert torch.equal(got_ops[4].grad, ref_ops[4].grad), f"b2 gradient, microbatch {step}"
        for name, pos in (("w1", 1), ("w2", 3), ("b1", 2)):
            ref, got = ref_ops[pos], got_ops[pos]
            assert torch.isfinite(got.main_grad.float()).all(), name
            assert torch.equal(got.main_grad, ref.main_grad), f"{name}.main_grad, microbatch {step}"
        stored = [
            (name, pos)
            for (name, pos), mode in zip((("w1", 1), ("b1", 2), ("w2", 3)), step_modes)
            if mode == _OVERWRITE
        ]
        assert got_written == {_slice_of(got_ops[pos].main_grad) for _, pos in stored}
        assert ref_written == {_slice_of(ref_ops[pos].main_grad) for name, pos in stored if name != "b1"}


@requires_gfx950
def test_torch_compile_per_block_with_wgrad_overwrite(overwrite_switch):
    """A block-shaped region (the MLP and its residual add) compiled with ``fullgraph=True`` and the caller's claim
    made outside it (as a compiled Megatron block may): every gradient is stored into its ``main_grad`` (bf16,
    NaN-poisoned, bit-identical to the eager call), and the three stores, fc1's bias among them, are still reported to
    ``grad_ownership`` at the buffers' own addresses."""
    overwrite_switch(False)  # the tuple says store: the switch is not consulted
    m, k, f, h = 512, 1024, 2048, 1024
    torch.manual_seed(8)
    ops = tuple((torch.randn(dims, device="cuda") * 0.1).to(BF16) for dims in ((m, k), (f, k), (f,), (h, f)))
    grads = torch.randn(m, h, device="cuda").to(BF16)

    def block(x, w1, b1, w2):
        return x + mlp_fp6(
            x, w1, b1, w2, fuse_bgrad_accum_pattern="megatron", wgrad_overwrite=(True, True, True)
        )

    def run(fn):
        x, w1, b1, w2 = (t.detach().clone().requires_grad_(True) for t in ops)
        for p in (w1, b1, w2):
            p.main_grad, p.grad_added_to_main_grad = (
                torch.full_like(p, float("nan")),
                True,
            )  # claimed by the caller
        fn(x, w1, b1, w2).backward(grads)
        torch.cuda.synchronize()
        written = grad_ownership.begin_step()
        return [x.grad, w1.main_grad, b1.main_grad, w2.main_grad], written, (w1, b1, w2)

    eager, eager_written, eager_params = run(block)
    compiled, compiled_written, params = run(torch.compile(block, backend="inductor", fullgraph=True))
    for name, e, c in zip(("x grad", "w1", "b1", "w2"), eager, compiled):
        assert torch.isfinite(c.float()).all() and e.abs().max() > 0, name
        assert torch.equal(e, c), name
    assert eager_written == {_slice_of(p.main_grad) for p in eager_params}
    assert compiled_written == {_slice_of(p.main_grad) for p in params}


# How the gradients go to main_grad in the flat-buffer tests: the caller's tuple or the switch (None, which the op body
# resolves at runtime), storing (beta = 0, recorded) or adding.
FLAT_MODES = {
    "tuple_store": ((True, True, True), True, True),  # (wgrad_overwrite, switch, stores)
    "switch_store": (None, True, True),
    "tuple_add": ((False, False, False), False, False),
    "switch_add": (None, False, False),
}


def _flat_buffer_step(
    fn, ops, grad_out, sizes, *, pad, stores, as_parameters, previous=None, steps=1, b1_into_main_grad=True
):
    """One backward (or ``steps``) of ``fn`` with the main_grads of w1, b1 and w2 views of one flat bf16 buffer (as
    Megatron's distributed optimizer provides them), behind ``pad`` elements of zeros (so the views do not start at its
    first element), the caller's claim made outside the region. The views start NaN-poisoned (``stores``) or as
    ``previous`` (an add). With ``b1_into_main_grad=False`` b1 is not claimed and its view always holds ``previous``:
    after each backward the framework's hook (here, eagerly) adds its returned ``.grad`` to it. Returns
    ``(x.grad, flat, ownership records of the last step, params, peak growth)`` where the growth is the allocator's
    peak above its level before the last step."""
    flat = torch.zeros(pad + sum(sizes), dtype=BF16, device="cuda")
    x = ops[0].clone().requires_grad_(True)
    w1, b1, w2 = (
        torch.nn.Parameter(t.clone()) if as_parameters else t.clone().requires_grad_(True) for t in ops[1:]
    )
    offset = pad
    for index, (p, n) in enumerate(zip((w1, b1, w2), sizes)):
        view = flat[offset : offset + n]
        b1_off = index == 1 and not b1_into_main_grad
        if stores and not b1_off:
            view.fill_(float("nan"))
        else:
            view.copy_(previous[index].reshape(-1))
        p.main_grad, p.grad_added_to_main_grad = view.view(p.shape), not b1_off
        offset += n
    peak = 0
    for _ in range(steps):
        out = fn(x, w1, b1, w2)
        torch.cuda.synchronize()
        grad_ownership.begin_step()  # only the last step's records are kept
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out.backward(grad_out)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - before
        if not b1_into_main_grad:  # the framework's hook adds the returned gradient to b1's main_grad
            b1.main_grad.add_(b1.grad)
            b1.grad = None
    return x.grad, flat, grad_ownership.begin_step(), (w1, b1, w2), peak


# (mode, weights, whether b1's gradient goes to main_grad): b1 returned through autograd with the tuple's tensors only
FLAT_CASES = [
    pytest.param(mode, weights, True, id=f"{mode}-{weights}")
    for weights in ("tensor", "parameter")
    for mode in FLAT_MODES
] + [pytest.param(mode, "tensor", False, id=f"{mode}-tensor-b1_autograd") for mode in FLAT_MODES]


@requires_gfx950
@pytest.mark.parametrize("mode, weights, b1_into", FLAT_CASES)
def test_torch_compile_flux_config_with_main_grads_in_one_flat_buffer(
    overwrite_switch, mode, weights, b1_into
):
    """The Flux config at the Flux feed-forward shape (its wgrad GEMMs are not in AITER's layout, so a store needs an
    aligned buffer: the address must not be read in traced code), the three main_grads views of one flat gradient
    buffer as Megatron's distributed optimizer provides them (behind a pad, so they are far from its start),
    ``fullgraph=True``, with the caller's claim made outside the region, on plain tensors and on ``nn.Parameter``s.
    Stored (beta = 0) or added into a non-zero prior, by the caller's tuple or by the switch: the flat buffer is
    bit-identical to the eager call, the pad untouched, and the ownership records are exactly the three views' own
    addresses when storing (none when adding): the op writes each buffer in place, on the address it is given. With
    ``bgrad_into_main_grad=False`` b1's gradient is returned (and added to its view by the framework's hook, eagerly,
    after the backward): the buffer is bit-identical too, and the records are w1's and w2's views only."""
    wgrad_overwrite, switch, stores = FLAT_MODES[mode]
    if wgrad_overwrite is not None and not b1_into:
        wgrad_overwrite = (wgrad_overwrite[0], False, wgrad_overwrite[2])  # b1 is not stored into main_grad
    overwrite_switch(switch)
    config = KERNEL_CONFIGS["recipe"]
    m, k, f, h = 8192, 3072, 12288, 3072
    pad = 256 * 2**20
    torch.manual_seed(10)
    dims = ((m, k), (f, k), (f,), (h, f))
    scales = (1.0, k**-0.5, 0.5, f**-0.5)
    ops = tuple((torch.randn(d, device="cuda") * sc).to(BF16) for d, sc in zip(dims, scales))
    previous = [(torch.randn(d, device="cuda") * 0.1).to(BF16) for d in dims[1:]]
    grad_out = torch.randn(m, h, device="cuda").to(BF16)
    sizes = (
        f * k,
        f,
        h * f,
    )  # w1, b1, w2 back to back behind the pad: each a multiple of 8, so 16-byte aligned

    def block(x, w1, b1, w2):
        return x + mlp_fp6(
            x,
            w1,
            b1,
            w2,
            config=config,
            fuse_bgrad_accum_pattern="megatron",
            wgrad_overwrite=wgrad_overwrite,
            bgrad_into_main_grad=b1_into,
        )

    kwargs = dict(
        pad=pad,
        stores=stores,
        as_parameters=weights == "parameter",
        previous=previous,
        b1_into_main_grad=b1_into,
    )
    eager_x, eager_flat, eager_written, eager_params, _ = _flat_buffer_step(
        block, ops, grad_out, sizes, **kwargs
    )
    torch._dynamo.reset()  # every case of this test compiles the same code object: keep clear of the recompile limit
    compiled = torch.compile(block, backend="inductor", fullgraph=True)
    x_grad, flat, written, params, _ = _flat_buffer_step(compiled, ops, grad_out, sizes, **kwargs)

    views = flat[pad:]
    assert torch.isfinite(views.float()).all() and views.abs().max() > 0  # every element stored or added
    assert not flat[:pad].any()  # the pad is untouched
    assert torch.equal(x_grad, eager_x) and torch.equal(flat, eager_flat)
    if not stores:
        assert not torch.equal(
            views[: sizes[0]], previous[0].reshape(-1)
        )  # the add changed what the view held
    recorded = (0, 1, 2) if b1_into else (0, 2)  # w1, (b1), w2: the views the ops write into main_grad
    expected = {_slice_of(params[i].main_grad) for i in recorded} if stores else set()
    assert eager_written == ({_slice_of(eager_params[i].main_grad) for i in recorded} if stores else set())
    assert len(written) == (len(recorded) if stores else 0)
    assert written == expected


@requires_gfx950
@pytest.mark.parametrize("b1_into", [True, False], ids=["b1_main_grad", "b1_autograd"])
@pytest.mark.parametrize("stores", [True, False], ids=["store", "add"])
def test_torch_compile_does_not_clone_the_buffer_behind_a_main_grad(overwrite_switch, stores, b1_into):
    """A compiled backward must not copy the gradient buffer: the ``main_grad``s sit behind a pad of 2^30 elements
    of a flat buffer, as Megatron's sit inside the whole model chunk's, and a clone of the storage up to
    the end of a view (what the compiler does for every mutated argument of an op after the first on one storage) would
    take more than that. The second step's allocator peak stays below an eighth of the pad, with b1's gradient sent to
    its ``main_grad`` or returned (``bgrad_into_main_grad=False``). (The records at the buffers' own addresses, in the
    flat-buffer test above, say the same from the other side.)"""
    overwrite_switch(stores)
    config = KERNEL_CONFIGS["recipe"]
    m, k, f, h = 512, 1024, 2048, 1024
    pad = 2**30
    torch.manual_seed(12)
    dims = ((m, k), (f, k), (f,), (h, f))
    ops = tuple((torch.randn(d, device="cuda") * 0.1).to(BF16) for d in dims)
    previous = [(torch.randn(d, device="cuda") * 0.1).to(BF16) for d in dims[1:]]
    grad_out = torch.randn(m, h, device="cuda").to(BF16)
    sizes = (f * k, f, h * f)

    def block(x, w1, b1, w2):
        return x + mlp_fp6(
            x, w1, b1, w2, config=config, fuse_bgrad_accum_pattern="megatron", bgrad_into_main_grad=b1_into
        )

    kwargs = dict(
        pad=pad, stores=stores, as_parameters=False, previous=previous, steps=2, b1_into_main_grad=b1_into
    )
    _, _, _, _, eager_peak = _flat_buffer_step(block, ops, grad_out, sizes, **kwargs)
    torch._dynamo.reset()  # as above
    compiled = torch.compile(block, backend="inductor", fullgraph=True)
    x_grad, flat, written, params, peak = _flat_buffer_step(compiled, ops, grad_out, sizes, **kwargs)
    assert eager_peak < pad * 2 // 8 and peak < pad * 2 // 8, f"peak growth {peak} bytes (eager {eager_peak})"
    assert torch.isfinite(flat.float()).all() and flat[pad:].abs().max() > 0
    recorded = (0, 1, 2) if b1_into else (0, 2)
    assert written == ({_slice_of(params[i].main_grad) for i in recorded} if stores else set())
    assert len(written) == (len(recorded) if stores else 0)


@requires_gfx950
def test_main_grad_ops_fake_matches_real():
    """The backward op's fake against its body on the GPU with both weights sent to ``main_grad``, and the two
    ``*_into_`` ops that write them, called for w1, w2 and b1 (accumulated and stored): the buffers come out
    finite and non-zero, the fakes return nothing."""
    m, k, f, h = 512, 1024, 2048, 1024
    config = KERNEL_CONFIGS["mxfp6_bwd"]
    plan1 = mxfp6_linear_plan(m, f, k, trans_b=True, config=config, device=torch.device("cuda"))
    plan2 = mxfp6_linear_plan(m, h, f, trans_b=True, config=config, device=torch.device("cuda"))
    l1, l2 = impl.join_mlp_fp6_layouts(plan1), impl.join_mlp_fp6_layouts(plan2)
    x, w1, b1, w2 = (torch.randn(dims, device="cuda").to(BF16) for dims in ((m, k), (f, k), (f,), (h, f)))
    fwd = impl.mlp_fp6_fwd_impl(x, w1, b1, w2, l1, l2, True, None)
    _, _, x_col, x_col_s, a_col, a_col_s, *_ = fwd
    grad_out = torch.randn(m, h, device="cuda").to(BF16)
    args = (grad_out, *fwd[1:], b1, l1, l2, k, True, None, True, True)
    real = impl.mlp_fp6_bwd_impl(*args)
    with FakeTensorMode() as mode:
        fake = impl.mlp_fp6_bwd_impl(
            *(mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args)
        )
    assert [(t.shape, t.dtype) for t in fake] == [(t.shape, t.dtype) for t in real]
    grad_x, grad_w1, grad_b1, grad_w2, g1_col, g1_col_s, g2_col, g2_col_s = real
    assert grad_w1.numel() == 0 and grad_w2.numel() == 0 and grad_b1.shape == (f,)
    assert all(t.numel() > 0 for t in (g1_col, g1_col_s, g2_col, g2_col_s))

    for overwrite in (False, True):
        w1_mg, w2_mg, b1_mg = (torch.zeros(t.shape, dtype=BF16, device="cuda") for t in (w1, w2, b1))
        impl.mxfp6_wgrad_into_(
            g2_col, g2_col_s, a_col, a_col_s, w2_mg, h, f, m, l2.split(",")[2], None, overwrite
        )
        impl.mxfp6_wgrad_into_(
            g1_col, g1_col_s, x_col, x_col_s, w1_mg, f, k, m, l1.split(",")[2], None, overwrite
        )
        impl.mlp_fp6_bgrad_into_(grad_b1, b1_mg, overwrite)
        assert all(torch.isfinite(b.float()).all() and b.abs().max() > 0 for b in (w1_mg, w2_mg, b1_mg))
        assert torch.equal(b1_mg, grad_b1)
        with FakeTensorMode() as mode:
            fakes = [mode.from_tensor(t) for t in (g2_col, g2_col_s, a_col, a_col_s, w2_mg)]
            assert impl.mxfp6_wgrad_into_(*fakes, h, f, m, l2.split(",")[2], None, overwrite) is None
            assert (
                impl.mlp_fp6_bgrad_into_(mode.from_tensor(grad_b1), mode.from_tensor(b1_mg), overwrite)
                is None
            )
    grad_ownership.begin_step()
    grad_ownership.begin_step()


@requires_gfx950
def test_torch_compile_with_main_grad(monkeypatch):
    """The op with the pattern traces (the mutation of each buffer is functionalised) and a
    compiled step leaves the same output, input gradient and ``main_grad`` as the eager one, accumulated twice."""
    monkeypatch.setenv(SWITCH, "0")
    envs.reset_cache(SWITCH)
    m, k, f, h = 512, 1024, 2048, 1024
    torch.manual_seed(6)
    ops = tuple((torch.randn(dims, device="cuda") * 0.1).to(BF16) for dims in ((m, k), (f, k), (f,), (h, f)))
    grads = [torch.randn(m, h, device="cuda").to(BF16) for _ in range(2)]

    def run(fn):
        x, w1, b1, w2 = (t.detach().clone().requires_grad_(True) for t in ops)
        for p in (w1, b1, w2):
            p.main_grad, p.grad_added_to_main_grad = torch.zeros_like(p), False
        for g in grads:
            fn(x, w1, b1, w2).backward(g)
        torch.cuda.synchronize()
        return [x.grad, w1.main_grad, b1.main_grad, w2.main_grad]

    def step(x, w1, b1, w2):
        return mlp_fp6(x, w1, b1, w2, fuse_bgrad_accum_pattern="megatron")

    eager = run(step)
    compiled = run(torch.compile(step, backend="inductor", fullgraph=True))
    for name, e, c in zip(("x grad", "w1", "b1", "w2"), eager, compiled):
        assert e.abs().max() > 0, name
        assert torch.equal(e, c), name
    envs.reset_cache(SWITCH)


# ── determinism (``--deterministic-only``) ─────────────────────────────────────────────────────────────────────

_DET_SHAPE = (512, 1024, 2048, 1024)  # (M, K, F, H)
_DET_SNR_FLOOR = 20
_DET_NAMES = ("x", "w1", "b1", "w2", "b2")


def _det_inputs(seed, microbatches=1, main_grad_dtype=BF16):
    """``(xs, (w1, b1, w2, b2), grad_outs, previous)``: the weights are shared by all microbatches, ``previous`` is the
    non-zero starting ``main_grad`` of w1, b1 and w2."""
    m, k, f, h = _DET_SHAPE
    gen = make_generator(seed)
    weights = (
        randn((f, k), BF16, gen, normalize=True),
        randn((f,), BF16, gen, scale=0.5),
        randn((h, f), BF16, gen, normalize=True),
        randn((h,), BF16, gen, scale=0.5),
    )
    xs = [randn((m, k), BF16, gen, normalize=True) for _ in range(microbatches)]
    grad_outs = [randn((m, h), BF16, gen) for _ in range(microbatches)]
    previous = {
        n: randn(t.shape, main_grad_dtype, gen, scale=0.1) for n, t in zip(("w1", "b1", "w2"), weights)
    }
    return xs, weights, grad_outs, previous


def _det_reference(xs, weights, grad_outs):
    """fp32 references of every microbatch's output and input gradient, and of the gradients summed over them."""
    ref, total = {}, None
    for i, (x, g) in enumerate(zip(xs, grad_outs)):
        out, grads = _fp32_reference(x, *weights, g)
        ref[f"out{i}"], ref[f"dgrad{i}"] = out, grads[0]
        total = grads[1:] if total is None else [a + b for a, b in zip(total, grads[1:])]
    return ref, dict(zip(("w1", "b1", "w2", "b2"), total))


@requires_gfx950
@pytest.mark.deterministic
def test_det_mlp_fp6(request, det_seed):
    """Forward and backward on the default path: every repeat bit-identical to the first."""
    xs, weights, grad_outs, _ = _det_inputs(det_seed)

    def run_once(mid):
        leaves = [t.clone().requires_grad_(True) for t in (xs[0], *weights)]
        out = mlp_fp6(*leaves)
        mid()
        out.backward(grad_outs[0])
        return {"out": out, **{f"grad_{n}": t.grad for n, t in zip(_DET_NAMES, leaves)}}

    out, grads = _fp32_reference(xs[0], *weights, grad_outs[0])
    ref = {"out": out, **{f"grad_{n}": g for n, g in zip(_DET_NAMES, grads)}}
    check_determinism(request.node.nodeid, run_once, ref, snr_floor=_DET_SNR_FLOOR)


def _det_main_grad_run(xs, weights, grad_outs, previous, microbatches, kwargs):
    """``run_once`` for the Megatron pattern: ``previous`` main_grads, ``microbatches`` microbatches through one set of
    weights (each flagged during the forward, as the op requires), the main_grads and b2's gradient returned."""
    w1, b1, w2, b2 = weights

    def run_once(mid):
        params = [t.clone().requires_grad_(True) for t in (w1, b1, w2)]
        for name, p in zip(("w1", "b1", "w2"), params):
            p.main_grad, p.grad_added_to_main_grad = previous[name].clone(), False
        b2_leaf = b2.clone().requires_grad_(True)
        res = {}
        for i in range(microbatches):
            x = xs[i].clone().requires_grad_(True)
            out = mlp_fp6(x, *params[:2], params[2], b2_leaf, fuse_bgrad_accum_pattern="megatron", **kwargs)
            mid()
            out.backward(grad_outs[i])
            res[f"out{i}"], res[f"dgrad{i}"] = out, x.grad
        assert all(p.grad_added_to_main_grad is True for p in params)
        res.update({f"main_grad_{n}": p.main_grad for n, p in zip(("w1", "b1", "w2"), params)})
        res["grad_b2"] = b2_leaf.grad
        return res

    return run_once


@requires_gfx950
@pytest.mark.parametrize("microbatches", [1, 2], ids=["mb1", "mb2"])
@pytest.mark.parametrize("main_grad_dtype", [torch.float32, BF16], ids=["fp32", "bf16"])
@pytest.mark.deterministic
def test_det_mlp_fp6_fused_grad_accum(request, det_seed, overwrite_switch, main_grad_dtype, microbatches):
    """The gradients added into ``main_grad`` (the default, no overwrite), one or two microbatches."""
    overwrite_switch(False)
    xs, weights, grad_outs, previous = _det_inputs(det_seed, microbatches, main_grad_dtype)
    ref, wgrads = _det_reference(xs, weights, grad_outs)
    ref.update({f"main_grad_{n}_delta": wgrads[n] for n in ("w1", "b1", "w2")})
    ref["grad_b2"] = wgrads["b2"]
    views = {
        f"main_grad_{n}_delta": (lambda res, n=n: res[f"main_grad_{n}"].float() - previous[n].float())
        for n in ("w1", "b1", "w2")
    }
    run_once = _det_main_grad_run(xs, weights, grad_outs, previous, microbatches, {})
    check_determinism(request.node.nodeid, run_once, ref, snr_floor=_DET_SNR_FLOOR, snr_views=views)


@requires_gfx950
@pytest.mark.parametrize("how", ["switch", "tuple"])
@pytest.mark.deterministic
def test_det_mlp_fp6_fused_grad_overwrite(request, det_seed, overwrite_switch, how):
    """The gradients stored into a (NaN-poisoned) bf16 ``main_grad`` with beta = 0: by the switch, or by the caller's
    ``wgrad_overwrite`` tuple."""
    overwrite_switch(how == "switch")
    xs, weights, grad_outs, _ = _det_inputs(det_seed)
    previous = {
        n: torch.full(t.shape, float("nan"), dtype=BF16, device="cuda")
        for n, t in zip(("w1", "b1", "w2"), weights)
    }
    ref, wgrads = _det_reference(xs, weights, grad_outs)
    ref.update({f"main_grad_{n}": wgrads[n] for n in ("w1", "b1", "w2")})
    ref["grad_b2"] = wgrads["b2"]
    kwargs = {"wgrad_overwrite": (True, True, True)} if how == "tuple" else {}
    run_once = _det_main_grad_run(xs, weights, grad_outs, previous, 1, kwargs)
    check_determinism(request.node.nodeid, run_once, ref, snr_floor=_DET_SNR_FLOOR)
