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
"""

import importlib

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import mlp_fp6_impl as impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    Mxfp6Plan,
    mxfp6_linear_plan,
    mxfp6_pack_role,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6Prologue,
    mxfp6_col_sum_rows,
    mxfp6_pack_sizes,
)
from primus_turbo.pytorch.ops.gemm_fp6 import gemm_fp6
from primus_turbo.pytorch.ops.mlp_fp6 import mlp_fp6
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
        # the dispatcher passes the arguments positionally and may leave off a trailing default (default_backend)
        return impl._mlp_fp6_bwd(*args, *(None,) * (16 - len(args)))

    impl.mlp_fp6_fwd_impl.register_kernel("cpu")(fwd)
    impl.mlp_fp6_bwd_impl.register_kernel("cpu")(bwd)
    _cpu_kernels_registered = True


_register_cpu_kernels()


# ── host stand-ins for the packers and the GEMM ─────────────────────────────────────────────────────────────


class _Stubs:
    """Stand-ins for ``quantize_mxfp6_dual`` / ``quantize_mxfp6_row`` / ``quantize_mxfp6_fused_dual`` /
    ``gemm_fp6_impl``, logging each call. ``real=True``: AITER-layout reference packs and a dequantised GEMM, whose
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


def _install(monkeypatch, real: bool) -> _Stubs:
    stubs = _Stubs(real)
    for module, names in (
        (impl, ("quantize_mxfp6_dual", "quantize_mxfp6_row", "quantize_mxfp6_fused_dual", "gemm_fp6_impl")),
        (OPS_GEMM, ("quantize_mxfp6_dual", "gemm_fp6_impl")),
    ):
        for name in names:
            stub = {
                "quantize_mxfp6_dual": stubs.dual,
                "quantize_mxfp6_row": stubs.row,
                "quantize_mxfp6_fused_dual": stubs.fused,
                "gemm_fp6_impl": stubs.gemm,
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
            impl._roles(bad)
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


# ── kernels (gfx950) ───────────────────────────────────────────────────────────────────────────────────────────

# (M, K, F, H): a small MLP, and a Flux double-block feed-forward at 8192 tokens
KERNEL_SHAPES = [
    pytest.param((512, 1024, 2048, 1024), id="small"),
    pytest.param((8192, 3072, 12288, 3072), id="flux_ff"),
]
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
