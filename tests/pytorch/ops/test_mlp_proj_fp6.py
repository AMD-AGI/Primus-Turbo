###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 MLP + attention-half out-projection (``mlp_proj_fp6``) tests.

Host tests run everywhere: the custom ops get a CPU kernel here, and the packers, the GEMM and the activation
prologue they call are replaced by host code (the reference quantizer, a dequantised GEMM, the ATen GELU), so what is
checked is the composition: which packer writes which operand in which layout, what is saved for backward, that the
gradient is packed once or twice as the plans ask, and that the fused chain equals the unfused ``gemm_fp6`` -> bias ->
GELU -> concat -> ``gemm_fp6`` chain it replaces (the gradients bit for bit, the output up to the K split's
roundings), and that the two halves of the out-projection's weight are used where they are (no copy, no concatenation). Kernel tests need gfx950 and skip elsewhere: the fused op against that unfused chain at real Flux
single-block shapes, error ratios against an fp32 reference for the output and every gradient.
"""

import importlib

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import fp6_a6w6_kernel_set as a6w6set
from primus_turbo.pytorch.kernels.gemm import mlp_proj_fp6_impl as impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    Mxfp6Plan,
    mxfp6_linear_plan,
    mxfp6_pack_role,
)
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import join_mlp_fp6_layouts
from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_impl import mlp_proj_fp6_pack_x
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6Prologue,
    mxfp6_col_sum_rows,
    mxfp6_pack_sizes,
)
from primus_turbo.pytorch.ops.gemm_fp6 import gemm_fp6
from primus_turbo.pytorch.ops.mlp_proj_fp6 import mlp_proj_fp6
from tests.pytorch.ref.quantization_ref import (
    dequantize_mxfp6_ref,
    mxfp6_apply_prologue_ref,
    quantize_mxfp6_ref,
)
from tests.pytorch.test_utils import relative_error

# `primus_turbo.pytorch.ops.<name>` is the function (the package re-exports it over the submodule): the modules
# the tests patch come from sys.modules.
OPS_PROJ = importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6")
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
    n_fwd, n_bwd = 13, 25

    def fwd(*args):
        # the dispatcher passes the arguments positionally and may leave off a trailing default (default_backend, ...)
        return impl._mlp_proj_fp6_fwd(*args, *(None,) * (n_fwd - len(args)))

    def bwd(*args):
        return impl._mlp_proj_fp6_bwd(*args, *(None,) * (n_bwd - len(args)))

    impl.mlp_proj_fp6_fwd_impl.register_kernel("cpu")(fwd)
    impl.mlp_proj_fp6_bwd_impl.register_kernel("cpu")(bwd)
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
        self.packed = []  # every tensor a packer was handed (to check the weights are packed in place)

    def _pack(self, x, layout, col):
        """The pack of ``x`` contracting its last axis (``col=False``) or its first (``col=True``)."""
        rows, k = (x.shape[1], x.shape[0]) if col else tuple(x.shape)
        if self.real:
            return quantize_mxfp6_ref(x.T.contiguous() if col else x)
        packed, scale = mxfp6_pack_sizes(rows, k, layout)
        return torch.zeros(packed, dtype=torch.uint8), torch.zeros(scale, dtype=torch.uint8)

    def dual(self, x, row_layout="aiter", col_layout="aiter"):
        self.packed.append(x)
        self.log.append(("dual", tuple(x.shape), row_layout, col_layout))
        return (*self._pack(x, row_layout, False), *self._pack(x, col_layout, True))

    def row(self, x, layout="aiter"):
        self.packed.append(x)
        self.log.append(("row", tuple(x.shape), layout))
        return self._pack(x, layout, False)

    def pair(self, x, y, bias=None, row_layout="ts_a", col_layout="fp4_b"):
        """``quantize_mxfp6_pair_dual``: the blobs of the plain dual pack of ``x`` and of the BIAS_GELU pack of ``y``."""
        self.packed.append(x)
        self.log.append(("pair", tuple(x.shape), tuple(y.shape), row_layout, col_layout, bias is not None))
        v = mxfp6_apply_prologue_ref(y, None, bias, int(MXFP6Prologue.BIAS_GELU))
        return (
            *self._pack(x, row_layout, False),
            *self._pack(x, col_layout, True),
            *self._pack(v, row_layout, False),
            *self._pack(v, col_layout, True),
        )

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
        # the packs of x run in the op's own module (``mlp_proj_fp6_pack_x``), everything else in the A6W6 kernel set
        (impl, ("quantize_mxfp6_dual", "quantize_mxfp6_row")),
        (
            a6w6set,
            (
                "quantize_mxfp6_dual",
                "quantize_mxfp6_row",
                "quantize_mxfp6_fused_dual",
                "quantize_mxfp6_pair_dual",
                "gemm_fp6_impl",
            ),
        ),
        (OPS_GEMM, ("quantize_mxfp6_dual", "gemm_fp6_impl")),
    ):
        for name in names:
            stub = {
                "quantize_mxfp6_dual": stubs.dual,
                "quantize_mxfp6_row": stubs.row,
                "quantize_mxfp6_fused_dual": stubs.fused,
                "quantize_mxfp6_pair_dual": stubs.pair,
                "gemm_fp6_impl": stubs.gemm,
            }[name]
            monkeypatch.setattr(module, name, stub)
    for module in (OPS_PROJ, OPS_GEMM):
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


def _operands(m, k, f, h, ko, *, b1=True, b_out=True, requires_grad=True):
    """``(x, w1, b1, o, w_o, w_2, b_out)``: ``w_o [H, Ko]`` and ``w_2 [H, F]`` are the column blocks of one
    ``[H, Ko + F]`` weight."""

    def make(*shape, scale=1.0):
        return (torch.randn(shape) * scale).to(BF16)

    x = make(m, k)
    w1 = make(f, k, scale=k**-0.5)
    o = make(m, ko)
    w_out = make(h, ko + f, scale=(ko + f) ** -0.5)
    ops = (
        x,
        w1,
        make(f, scale=0.5) if b1 else None,
        o,
        w_out[:, :ko].contiguous(),
        w_out[:, ko:].contiguous(),
    )
    ops += (make(h, scale=0.5) if b_out else None,)
    return tuple(None if t is None else t.requires_grad_(requires_grad) for t in ops)


def _unfused(x, w1, b1, o, w_o, w_2, b_out, config):
    """The chain ``mlp_proj_fp6`` fuses, as a Flux single block runs it: fc1, the bias and the tanh GELU, a
    concatenation with ``o``, and ONE out-projection ``gemm_fp6`` over the joint width (the weight is the two blocks
    side by side)."""
    y1 = gemm_fp6(x, w1, trans_b=True, config=config)
    pre = y1 if b1 is None else y1 + b1
    joint = torch.cat([o, F.gelu(pre, approximate="tanh")], dim=1)
    out = gemm_fp6(joint, torch.cat([w_o, w_2], dim=1), trans_b=True, config=config)
    return out if b_out is None else out + b_out


def _clone(*tensors):
    return [None if t is None else t.detach().clone().requires_grad_(t.requires_grad) for t in tensors]


# ── the fused chain equals the unfused one ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("with_b1, with_b_out", [(True, True), (True, False), (False, False)])
def test_fused_chain_equals_unfused_chain(monkeypatch, with_b1, with_b_out):
    """On AITER-layout reference packs: the x, w1, o, w_o and w_2 gradients are bit-identical to the unfused chain's
    (every element is the same dot product over the same blocks; w_o and w_2 are the column blocks of its one weight
    gradient), b1's gradient equal up to its summation order, and
    the output equal up to the K split: two bf16-rounded GEMM outputs summed instead of one accumulation."""
    stubs = _install(monkeypatch, real=True)
    torch.manual_seed(0)
    m, k, f, h, ko = 256, 256, 512, 256, 256
    ops = _operands(m, k, f, h, ko, b1=with_b1, b_out=with_b_out)
    grad_out = torch.randn(m, h).to(BF16)

    ref_ops = _clone(*ops)
    ref = _unfused(*ref_ops, AITER_CFG)
    ref.backward(grad_out)
    stubs.log.clear()
    got_ops = _clone(*ops)
    got = mlp_proj_fp6(*got_ops, config=AITER_CFG)
    got.backward(grad_out)

    assert got.shape == ref.shape and got.dtype == BF16
    assert relative_error(ref, got) < 2e-2  # an extra bf16 rounding of each half; the K split is not bitwise
    for name, r, g in zip(("x", "w1", "b1", "o", "w_o", "w_2", "b_out"), ref_ops, got_ops):
        if r is None:
            continue
        if name == "b1":
            assert relative_error(r.grad, g.grad) < 1e-2, name
        else:
            assert torch.equal(g.grad, r.grad), name
    # the activation and fc1's output gradient are packed by the fused packer, not the plain dual packer
    fused = [entry for entry in stubs.log if entry[0] == "fused"]
    assert [entry[1:3] for entry in fused] == [(1, False), (2, with_b1)]
    assert [entry[5:] for entry in fused] == [(False, with_b1), (True, with_b1)]


def test_the_output_is_the_sum_of_the_two_halves(monkeypatch):
    """``out`` is the sum of the attention half's GEMM and the activation half's GEMM, each rounded to bf16 first, and
    the two weights' gradients are each half's own wgrad."""
    stubs = _install(monkeypatch, real=True)
    torch.manual_seed(2)
    m, k, f, h, ko = 256, 256, 512, 256, 512
    x, w1, b1, o, w_o, w_2, _ = _operands(m, k, f, h, ko, requires_grad=False)
    out = mlp_proj_fp6(x, w1, b1, o, w_o, w_2, None, config=AITER_CFG)

    y1 = gemm_fp6(x, w1, trans_b=True, config=AITER_CFG)
    act = F.gelu(y1 + b1, approximate="tanh")
    part_m = gemm_fp6(act, w_2, trans_b=True, config=AITER_CFG)
    part_o = gemm_fp6(o, w_o, trans_b=True, config=AITER_CFG)
    assert torch.equal(out, part_m + part_o)

    ops = _clone(x, w1, b1, o, w_o, w_2)
    for t in ops:
        t.requires_grad_(True)
    stubs.log.clear()
    mlp_proj_fp6(*ops, None, config=AITER_CFG).backward(torch.randn(m, h).to(BF16))
    assert ops[4].grad.shape == (h, ko) and ops[5].grad.shape == (h, f)


def test_the_weights_are_used_in_place_and_their_gradients_are_not_concatenated(monkeypatch):
    """The two weights are packed as given (no ``contiguous()`` copy of a column half) and the op's two weight
    gradients are returned as two tensors: no tensor of the joint width ``[H, Ko + F]`` is ever made."""
    stubs = _install(monkeypatch, real=False)
    joint_made = []
    cat = torch.cat

    def spy_cat(tensors, *args, **kwargs):
        out = cat(tensors, *args, **kwargs)
        joint_made.append(tuple(out.shape))
        return out

    monkeypatch.setattr(torch, "cat", spy_cat)
    x, w1, b1, o, w_o, w_2, _ = _operands(M, K, F_, H, KO, b_out=False)
    out = mlp_proj_fp6(x, w1, b1, o, w_o, w_2, config=AITER_CFG)
    out.backward(torch.zeros(M, H, dtype=BF16))
    assert (H, KO + F_) not in joint_made
    packed = {(t.data_ptr(), tuple(t.shape)) for t in stubs.packed}
    assert (w_o.data_ptr(), tuple(w_o.shape)) in packed and (w_2.data_ptr(), tuple(w_2.shape)) in packed
    assert w_o.grad.shape == (H, KO) and w_2.grad.shape == (H, F_)


def test_forward_without_backward_packs_only_rows(monkeypatch):
    """A forward nothing differentiates (no_grad, or no operand requiring grad) packs only the rows its GEMMs read,
    and equals the forward of one that is differentiated."""
    stubs = _install(monkeypatch, real=True)
    torch.manual_seed(1)
    ops = _operands(256, 256, 512, 256, 256)
    with_grad = mlp_proj_fp6(*ops, config=AITER_CFG)
    assert with_grad.requires_grad

    for detached, ctx in ((False, torch.no_grad()), (True, torch.enable_grad())):
        stubs.log.clear()
        with ctx:
            out = mlp_proj_fp6(
                *(None if t is None else (t.detach() if detached else t) for t in ops), config=AITER_CFG
            )
        assert not out.requires_grad and torch.equal(out, with_grad)
        # x, w1, w2, o, wo rows; fc1; the fused activation pack; fc2; the attention half
        assert [entry[0] for entry in stubs.log] == [
            "row",
            "row",
            "row",
            "row",
            "row",
            "gemm",
            "fused",
            "gemm",
            "gemm",
        ]
        assert [entry[1:3] for entry in stubs.log if entry[0] == "fused"] == [(1, False)]


# ── x is packed in the caller's graph, where a compiler can share the pack ──────────────────────────────────


def _traced(fn, *operands):
    """The ATen-level graph of ``fn(*operands)`` with the real packers, GEMM and ops under fake tensors (their fakes
    allocate; no kernel runs)."""
    from torch.fx.experimental.proxy_tensor import make_fx

    with torch.enable_grad():
        return make_fx(fn, tracing_mode="fake")(*operands)


def test_x_is_packed_outside_the_op_with_the_packer_call_gemm_fp6_makes(monkeypatch):
    """The compiler shares the pack of ``x`` between ``mlp_proj_fp6`` and a ``gemm_fp6`` of the same ``x`` (the fused q/k/v
    projection of a single block) only when both are plain calls of the packer in one graph with the same operand and
    layouts. A pack inside the opaque op is a second pack. The forward op takes x's row blobs, not ``x``, and the one pack
    of ``x`` in the graph is the call ``gemm_fp6`` makes for the same tensor."""
    monkeypatch.setattr(OPS_PROJ, "check_mxfp6_support", lambda device: (True, ""))
    monkeypatch.setattr(OPS_GEMM, "check_mxfp6_support", lambda device: (True, ""))
    x, w1, b1, o, w_o, w_2, _ = _operands(M, K, F_, H, KO, b_out=False)
    w_qkv = torch.randn(3 * H, K).to(BF16).requires_grad_(True)

    def both(x, w_qkv, w1, b1, o, w_o, w_2):
        return gemm_fp6(x, w_qkv, trans_b=True, config=AITER_CFG), mlp_proj_fp6(
            x, w1, b1, o, w_o, w_2, config=AITER_CFG
        )

    graph = _traced(both, x, w_qkv, w1, b1, o, w_o, w_2).graph
    dual = torch.ops.primus_turbo.quantize_mxfp6_dual_impl.default
    x_node = next(n for n in graph.nodes if n.op == "placeholder" and n.meta["val"].shape == (M, K))
    x_packs = [n for n in graph.nodes if n.target is dual and n.args[0] is x_node]
    assert len(x_packs) == 2  # the qkv linear's and mlp_proj_fp6's, nothing packs x anywhere else
    assert (x_packs[0].args, x_packs[0].kwargs) == (
        x_packs[1].args,
        x_packs[1].kwargs,
    )  # one pack to a compiler

    (fwd,) = [n for n in graph.nodes if n.target is torch.ops.primus_turbo.mlp_proj_fp6_fwd_impl.default]
    row_blob, row_scale = fwd.args[:2]
    assert row_blob.args[0] is x_packs[1] and row_blob.args[1] == 0  # x's row pack (output 0 of the pack)
    assert row_scale.args[0] is x_packs[1] and row_scale.args[1] == 1
    assert x_node not in fwd.args and all(
        not isinstance(a, torch.fx.Node) or a.meta["val"].shape != (M, K) for a in fwd.args[:2]
    )  # the op is not handed x


# ── layouts: each pack in the layout of the GEMM that reads it ───────────────────────────────────────────────


def _same(plan):
    return (plan,) * 3


PLANS = [
    pytest.param(_same(_plan("aiter", "aiter", "aiter")), 1, id="aiter"),
    pytest.param(_same(_plan("tilescale", "tilescale", "tilescale")), 1, id="tilescale"),
    pytest.param(_same(_plan("aiter", "fp4", "fp4")), 1, id="mxfp6_fwd_mxfp4_bwd"),
    pytest.param(_same(_plan("fp4", "fp4", "fp4")), 1, id="mxfp4_fwd_and_bwd"),
    # the attention half's gradient packs are in other layouts than fc2's: the gradient is packed twice
    pytest.param(
        (
            _plan("aiter", "fp4", "tilescale"),
            _plan("tilescale", "aiter", "fp4"),
            _plan("aiter", "fp4", "fp4"),
        ),
        2,
        id="mixed_per_linear",
    ),
]
M, K, F_, H, KO = 256, 512, 768, 1024, 1280  # distinct, so a blob routed to the wrong GEMM has the wrong size


def _shared_g(p2, pp) -> bool:
    return (pp.packs["g_n"], pp.packs["g_m"]) == (p2.packs["g_n"], p2.packs["g_m"])


@pytest.mark.parametrize("plans, n_g_packs", PLANS)
@pytest.mark.parametrize("with_b1", [True, False])
def test_packs_follow_the_plans(monkeypatch, plans, n_g_packs, with_b1):
    """Every packer writes the layout of the GEMM that reads the pack, as ``mxfp6_linear_plan`` plans it, and every
    saved pack reaches the GEMM that contracts it: the GEMM stub checks each operand's size against its layout. The
    gradient is packed once when fc2 and the attention half read it in the same layouts, else once for each."""
    stubs = _install(monkeypatch, real=False)
    p1, p2, pp = plans
    by_shape = {(F_, K): p1, (H, F_): p2, (H, KO): pp}
    monkeypatch.setattr(OPS_PROJ, "mxfp6_linear_plan", lambda m, n, k, **kw: by_shape[(n, k)])
    config = Float6QuantConfig(operand_layout="aiter", default_backend=BackendType.FLYDSL_HYBRID)
    db = BackendType.FLYDSL_HYBRID.value
    x, w1, b1, o, w_o, w_2, _ = _operands(M, K, F_, H, KO, b1=with_b1, b_out=False)

    out = mlp_proj_fp6(x, w1, b1, o, w_o, w_2, config=config)
    out.backward(torch.zeros(M, H, dtype=BF16))

    g_packs = [("dual", (M, H), p2.packs["g_n"], p2.packs["g_m"])]
    if not _shared_g(p2, pp):
        g_packs.append(("dual", (M, H), pp.packs["g_n"], pp.packs["g_m"]))
    assert len(g_packs) == n_g_packs
    assert stubs.log == [
        ("dual", (M, K), p1.packs["a_k"], p1.packs["a_m"]),
        ("dual", (F_, K), p1.packs["b_k"], p1.packs["b_n"]),
        ("dual", (H, F_), p2.packs["b_k"], p2.packs["b_n"]),
        ("dual", (M, KO), pp.packs["a_k"], pp.packs["a_m"]),
        ("dual", (H, KO), pp.packs["b_k"], pp.packs["b_n"]),
        ("gemm", (M, F_, K), p1.fwd, db),
        ("fused", int(MXFP6Prologue.BIAS_GELU), False, p2.packs["a_k"], p2.packs["a_m"], False, with_b1),
        ("gemm", (M, H, F_), p2.fwd, db),
        ("gemm", (M, H, KO), pp.fwd, db),
        *g_packs,
        ("gemm", (M, F_, H), p2.dgrad, db),
        ("gemm", (H, F_, M), p2.wgrad, db),
        ("gemm", (M, KO, H), pp.dgrad, db),
        ("gemm", (H, KO, M), pp.wgrad, db),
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
    assert o.grad.shape == (M, KO) and w_o.grad.shape == (H, KO) and w_2.grad.shape == (H, F_)
    assert (b1.grad.shape == (F_,)) if with_b1 else (b1 is None)


def test_the_gradient_is_packed_twice_only_for_different_roles():
    same = _same(_plan("aiter", "fp4", "fp4"))
    other = (_plan("aiter", "fp4", "fp4"), _plan("aiter", "fp4", "fp4"), _plan("aiter", "aiter", "aiter"))
    assert _shared_g(same[1], same[2])
    assert not _shared_g(other[1], other[2])


def test_helper_plan_is_the_linear_plan():
    """``_plan`` (what the tests above expect) is ``mxfp6_linear_plan`` of the ``trans_b=True`` linear."""
    for m, n, k in ((M, F_, K), (M, H, F_), (M, H, KO)):
        planned = mxfp6_linear_plan(m, n, k, trans_a=False, trans_b=True, config=AITER_CFG)
        assert planned == _plan("aiter", "aiter", "aiter")


# ── merged_act_pack: o is packed in the launch of the activation's pack ─────────────────────────────────────


def _pair_contract_met(monkeypatch):
    """The pair packer's shape contract (and FlyDSL being importable) are the kernel's: the composition tests below
    do not depend on them (``test_quantization_fp6_pair.py`` does)."""
    monkeypatch.setattr(impl, "mxfp6_pair_pack_error", lambda m, w0, w1: None)


def _any_layouts_pair(monkeypatch):
    """Also let layouts other than the pair packer's through, so the stub packers of the AITER-layout reference run
    the merged path (its blobs are then those of the stubs, whatever the layout)."""
    _pair_contract_met(monkeypatch)
    for module in (impl, OPS_PROJ):
        monkeypatch.setattr(module, "mlp_proj_fp6_pair_pack_error", lambda *args: None)


@pytest.mark.parametrize("with_b1", [True, False])
def test_merged_act_pack_packs_o_after_fc1_with_the_activation(monkeypatch, with_b1):
    """With ``merged_act_pack`` the attention output is no longer packed before fc1 by a launch of its own: the pair
    packer packs it with the activation (one call, the activation's layouts), and everything else (the other packs, the
    GEMMs, their order, what is saved) is as without it. The GEMM stub checks that every blob is the size its GEMM's
    layout reads."""
    stubs = _install(monkeypatch, real=False)
    _pair_contract_met(monkeypatch)
    plan = _plan(
        "tilescale", "fp4", "fp4"
    )  # MXFP6 tilescale forward, MXFP4 backward: the pair packer's layouts
    by_shape = {(F_, K): plan, (H, F_): plan, (H, KO): plan}
    monkeypatch.setattr(OPS_PROJ, "mxfp6_linear_plan", lambda m, n, k, **kw: by_shape[(n, k)])
    config = Float6QuantConfig(operand_layout="aiter", default_backend=BackendType.FLYDSL_HYBRID)
    db = BackendType.FLYDSL_HYBRID.value
    x, w1, b1, o, w_o, w_2, _ = _operands(M, K, F_, H, KO, b1=with_b1, b_out=False)

    out = mlp_proj_fp6(x, w1, b1, o, w_o, w_2, config=config, merged_act_pack=True)
    out.backward(torch.zeros(M, H, dtype=BF16))

    p = plan.packs
    assert stubs.log == [
        ("dual", (M, K), p["a_k"], p["a_m"]),
        ("dual", (F_, K), p["b_k"], p["b_n"]),
        ("dual", (H, F_), p["b_k"], p["b_n"]),
        ("dual", (H, KO), p["b_k"], p["b_n"]),  # no pack of o here: it comes with the activation's
        ("gemm", (M, F_, K), plan.fwd, db),
        ("pair", (M, KO), (M, F_), p["a_k"], p["a_m"], with_b1),
        ("gemm", (M, H, F_), plan.fwd, db),
        ("gemm", (M, H, KO), plan.fwd, db),
        ("dual", (M, H), p["g_n"], p["g_m"]),
        ("gemm", (M, F_, H), plan.dgrad, db),
        ("gemm", (H, F_, M), plan.wgrad, db),
        ("gemm", (M, KO, H), plan.dgrad, db),
        ("gemm", (H, KO, M), plan.wgrad, db),
        (
            "fused",
            int(MXFP6Prologue.BIAS_GELU_BACKWARD),
            with_b1,
            p["g_n"],
            p["g_m"],
            True,
            with_b1,
        ),
        ("gemm", (M, K, F_), plan.dgrad, db),
        ("gemm", (F_, K, M), plan.wgrad, db),
    ]
    assert o.grad.shape == (M, KO) and w1.grad.shape == (F_, K)


@pytest.mark.parametrize("with_b1", [True, False])
def test_merged_act_pack_changes_no_result(monkeypatch, with_b1):
    """The pair packer's blobs are the two packers' blobs, so the output and every gradient of the merged forward are
    those of the unmerged one, bit for bit (here on the reference packers)."""
    _install(monkeypatch, real=True)
    _any_layouts_pair(monkeypatch)
    torch.manual_seed(4)
    m, k, f, h, ko = 256, 256, 512, 256, 256
    ops = _operands(m, k, f, h, ko, b1=with_b1, b_out=False)
    grad_out = torch.randn(m, h).to(BF16)

    plain_ops = _clone(*ops)
    plain = mlp_proj_fp6(*plain_ops, config=AITER_CFG)
    plain.backward(grad_out)
    merged_ops = _clone(*ops)
    merged = mlp_proj_fp6(*merged_ops, config=AITER_CFG, merged_act_pack=True)
    merged.backward(grad_out)

    assert torch.equal(merged, plain)
    for name, a, b in zip(("x", "w1", "b1", "o", "w_o", "w_2"), plain_ops, merged_ops):
        if a is not None:
            assert torch.equal(a.grad, b.grad), name


@pytest.mark.parametrize("how", ["no_grad", "nothing_requires_grad"])
def test_merged_act_pack_is_for_the_training_forward(monkeypatch, how):
    """Without a backward the two packs stay two (o is packed in one direction only, which is cheaper than the pair
    packer's both), and the option is not checked there: layouts the pair packer does not write (the AITER ones here,
    the shape contract failing) are an error for the training forward only, so a call that merely evaluates the
    block with ``merged_act_pack=True`` set on the module never raises."""
    stubs = _install(monkeypatch, real=False)
    monkeypatch.setattr(impl, "mxfp6_pair_pack_error", lambda m, w0, w1: "the shape contract fails")
    x, w1, b1, o, w_o, w_2, _ = _operands(M, K, F_, H, KO, b_out=False, requires_grad=how == "no_grad")
    with torch.set_grad_enabled(how != "no_grad"):
        mlp_proj_fp6(x, w1, b1, o, w_o, w_2, config=AITER_CFG, merged_act_pack=True)
    kinds = [entry[0] for entry in stubs.log]
    assert "pair" not in kinds and ("row", (M, KO), "aiter") in stubs.log and "fused" in kinds


def test_merged_act_pack_without_a_backward_is_not_checked_by_the_op(monkeypatch):
    """The forward op itself: ``want_grad=False`` ignores the option (the check is of the packs it would merge)."""
    stubs = _install(monkeypatch, real=True)
    layouts = "aiter,aiter,aiter"
    x, w1, b1, o, w_o, w_2, _ = _operands(256, 256, 512, 256, 256, b_out=False, requires_grad=False)
    x_row, x_row_s, _, _ = mlp_proj_fp6_pack_x(x, layouts, False)
    plain = impl._mlp_proj_fp6_fwd(
        x_row, x_row_s, w1, b1, w_2, o, w_o, layouts, layouts, layouts, False, None, False
    )
    merged = impl._mlp_proj_fp6_fwd(
        x_row, x_row_s, w1, b1, w_2, o, w_o, layouts, layouts, layouts, False, None, True
    )
    assert all(torch.equal(a, b) for a, b in zip(plain, merged))
    assert "pair" not in [entry[0] for entry in stubs.log]


def test_merged_act_pack_is_refused_for_layouts_the_pair_packer_does_not_write(monkeypatch):
    """The pair packer writes MXFP6 tilescale rows and MXFP4 columns; a plan reading another pair of layouts is an
    error, not a silently unmerged forward."""
    _install(monkeypatch, real=False)
    _pair_contract_met(monkeypatch)
    x, w1, b1, o, w_o, w_2, _ = _operands(M, K, F_, H, KO, b_out=False)
    with pytest.raises(ValueError, match=r"merged_act_pack is not available: fc2 reads .*'aiter'"):
        mlp_proj_fp6(x, w1, b1, o, w_o, w_2, config=AITER_CFG, merged_act_pack=True)
    blob = torch.empty(0, dtype=torch.uint8)
    for layouts in ("aiter,aiter,aiter", "tilescale,fp4,aiter", "tilescale,fp4,tilescale"):
        with pytest.raises(ValueError, match="merged_act_pack is not available"):
            impl._mlp_proj_fp6_fwd(
                blob, blob, w1, b1, w_2, o, w_o, layouts, layouts, layouts, True, None, True
            )  # the check comes before any packing


def test_merged_act_pack_refuses_the_shapes_the_pair_packer_does_not_take(monkeypatch):
    _install(monkeypatch, real=False)
    monkeypatch.setattr(impl, "mxfp6_pair_pack_error", lambda m, w0, w1: f"no pair packer for M={m}")
    plan = _plan("tilescale", "fp4", "fp4")
    monkeypatch.setattr(OPS_PROJ, "mxfp6_linear_plan", lambda m, n, k, **kw: plan)
    x, w1, b1, o, w_o, w_2, _ = _operands(M, K, F_, H, KO, b_out=False)
    with pytest.raises(ValueError, match="no pair packer for M=256"):
        mlp_proj_fp6(x, w1, b1, o, w_o, w_2, config=AITER_CFG, merged_act_pack=True)


def test_merged_act_pack_fake_matches_the_body(monkeypatch):
    """The fake of the forward op is the same with and without the merged pack."""
    _install(monkeypatch, real=False)
    _pair_contract_met(monkeypatch)
    plan = _plan("tilescale", "fp4", "fp4")
    layouts = join_mlp_fp6_layouts(plan)
    x, w1, b1, o, wo, w2, _ = _operands(M, K, F_, H, KO, b_out=False, requires_grad=False)
    x_row, x_row_s, _, _ = mlp_proj_fp6_pack_x(x, layouts, False)
    args = (x_row, x_row_s, w1, b1, w2, o, wo)
    real = torch.ops.primus_turbo.mlp_proj_fp6_fwd_impl(*args, layouts, layouts, layouts, True, None, True)
    with FakeTensorMode() as mode:
        fake = torch.ops.primus_turbo.mlp_proj_fp6_fwd_impl(
            *(None if t is None else mode.from_tensor(t) for t in args),
            layouts,
            layouts,
            layouts,
            True,
            None,
            True,
        )
    assert [(t.shape, t.dtype) for t in fake] == [(t.shape, t.dtype) for t in real]


class _TorchColsum:
    """Stand-in for the Triton ``colsum_kernel[grid](src, out, n_rows, n_cols, ...)``: ``out = src.sum(0)``."""

    def __init__(self):
        self.calls = 0

    def __getitem__(self, grid):
        def launch(src, out, n_rows, n_cols, **kw):
            self.calls += 1
            out.copy_(src.sum(0))

        return launch


def test_merged_act_pack_and_triton_colsum_compose(monkeypatch):
    """The two options of the op are independent: every combination of ``merged_act_pack`` and ``triton_colsum`` gives
    the same output and the same gradients bit for bit (on the reference packers and the sum stand-in the colsum's order
    is the eager sum's), and ``triton_colsum`` reaches the column sum through the merged forward, which saves the same
    partials."""
    _install(monkeypatch, real=True)
    _any_layouts_pair(monkeypatch)
    stand_in = _TorchColsum()
    monkeypatch.setattr(a6w6set, "colsum_kernel", stand_in)
    torch.manual_seed(5)
    m, k, f, h, ko = 256, 256, 512, 256, 256
    ops = _operands(m, k, f, h, ko, b1=True, b_out=False)
    grad_out = torch.randn(m, h).to(BF16)

    results = {}
    for merged in (False, True):
        for colsum in (False, True):
            leaves = _clone(*ops)
            stand_in.calls = 0
            out = mlp_proj_fp6(*leaves, config=AITER_CFG, merged_act_pack=merged, triton_colsum=colsum)
            out.backward(grad_out)
            assert stand_in.calls == (1 if colsum else 0), (merged, colsum)
            results[(merged, colsum)] = (out.detach(), [None if t is None else t.grad for t in leaves])
    ref_out, ref_grads = results[(False, False)]
    for key, (out, grads) in results.items():
        assert torch.equal(out, ref_out), key
        for name, a, b in zip(("x", "w1", "b1", "o", "w_o", "w_2", "b_out"), ref_grads, grads):
            if a is not None:
                assert torch.equal(a, b), (key, name)


# ── the fakes ─────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("plans, n_g_packs", PLANS)
@pytest.mark.parametrize("want_grad", [True, False])
def test_fakes_match_the_bodies(monkeypatch, plans, n_g_packs, want_grad):
    """The fakes (what inductor allocates from) return the shapes and dtypes the bodies return, for every layout."""
    _install(monkeypatch, real=False)
    l1, l2, lp = (join_mlp_fp6_layouts(p) for p in plans)
    x, w1, b1, o, wo, w2, _ = _operands(M, K, F_, H, KO, b_out=False, requires_grad=False)
    x_row, x_row_s, x_col, x_col_s = mlp_proj_fp6_pack_x(x, l1, want_grad)  # x is packed by the caller

    real_fwd = torch.ops.primus_turbo.mlp_proj_fp6_fwd_impl(
        x_row, x_row_s, w1, b1, w2, o, wo, l1, l2, lp, want_grad, None
    )
    with FakeTensorMode() as mode:
        fake_fwd = torch.ops.primus_turbo.mlp_proj_fp6_fwd_impl(
            *(None if t is None else mode.from_tensor(t) for t in (x_row, x_row_s, w1, b1, w2, o, wo)),
            l1,
            l2,
            lp,
            want_grad,
            None,
        )
    assert len(real_fwd) == 13  # the two outputs, y1 and the five column packs (x's is the caller's)
    assert [(t.shape, t.dtype) for t in fake_fwd] == [(t.shape, t.dtype) for t in real_fwd]
    if not want_grad:
        assert all(t.numel() == 0 for t in real_fwd[2:])
        assert x_col is None and x_col_s is None
        return

    grad_out = torch.randn(M, H).to(BF16)
    for want_b1_grad in (True, False):
        args = (
            grad_out,
            real_fwd[2],
            x_col,
            x_col_s,
            *real_fwd[3:],
            b1,
            l1,
            l2,
            lp,
            K,
            KO,
            want_b1_grad,
            None,
        )
        real_bwd = torch.ops.primus_turbo.mlp_proj_fp6_bwd_impl(*args)
        with FakeTensorMode() as mode:
            fake_bwd = torch.ops.primus_turbo.mlp_proj_fp6_bwd_impl(
                *(mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args)
            )
        assert [(t.shape, t.dtype) for t in fake_bwd] == [(t.shape, t.dtype) for t in real_bwd]
        assert real_bwd[2].shape == ((F_,) if want_b1_grad else (0,))
        assert [t.shape for t in real_bwd[:2] + real_bwd[3:6]] == [
            (M, K),
            (F_, K),
            (M, KO),
            (H, KO),
            (H, F_),
        ]
        assert len(real_bwd) == 12 and all(
            t.numel() == 0 for t in real_bwd[6:]
        )  # no weight to a buffer: no packs


@pytest.mark.parametrize("operand_dtype", [torch.float16, torch.float32])
def test_fakes_return_bf16_whatever_the_operands_dtype(operand_dtype):
    """The bodies' GEMMs write bf16, so the fakes do too: inductor allocates from the fake, and a fake that followed
    ``o``'s or ``grad_out``'s dtype would hand the compiled graph a buffer of the wrong dtype."""
    l = join_mlp_fp6_layouts(_plan("aiter", "aiter", "aiter"))
    with FakeTensorMode() as mode:
        o = mode.from_tensor(torch.empty(M, KO, dtype=operand_dtype))
        w1 = mode.from_tensor(torch.empty(F_, K, dtype=operand_dtype))
        w2 = mode.from_tensor(torch.empty(H, F_, dtype=operand_dtype))
        wo = mode.from_tensor(torch.empty(H, KO, dtype=operand_dtype))
        x_row = mode.from_tensor(torch.empty(0, dtype=torch.uint8))
        for want_grad in (True, False):
            fwd = impl.mlp_proj_fp6_fwd_impl(x_row, x_row, w1, None, w2, o, wo, l, l, l, want_grad, None)
            assert fwd[0].dtype == fwd[1].dtype == torch.bfloat16
            if want_grad:
                assert fwd[2].dtype == torch.bfloat16  # y1
                assert all(t.dtype == torch.uint8 for t in fwd[3:])
        grad_out = mode.from_tensor(torch.empty(M, H, dtype=operand_dtype))
        y1 = mode.from_tensor(torch.empty(M, F_, dtype=torch.bfloat16))
        packs = [mode.from_tensor(torch.empty(0, dtype=torch.uint8)) for _ in range(12)]
        for want_b1_grad in (True, False):
            bwd = impl.mlp_proj_fp6_bwd_impl(grad_out, y1, *packs, None, l, l, l, K, KO, want_b1_grad, None)
            assert all(t.dtype == torch.bfloat16 for t in bwd[:6])  # later PRs append uint8 pack outputs


# ── validation ────────────────────────────────────────────────────────────────────────────────────────────


def _good():
    return _operands(256, 256, 512, 256, 256, requires_grad=False)


def test_rejects_a_bad_config():
    x, w1, b1, o, w_o, w_2, b_out = _good()
    with pytest.raises(TypeError, match="Float6QuantConfig"):
        mlp_proj_fp6(x, w1, b1, o, w_o, w_2, b_out, config="mxfp6")


@pytest.mark.parametrize("which", ["x", "w1", "o", "w_o", "w_2", "b1", "b_out"])
def test_rejects_non_bf16(which):
    ops = dict(zip(("x", "w1", "b1", "o", "w_o", "w_2", "b_out"), _good()))
    ops[which] = ops[which].float()
    with pytest.raises(TypeError, match=f"bf16.*{which}=torch.float32"):
        mlp_proj_fp6(
            ops["x"], ops["w1"], ops["b1"], ops["o"], ops["w_o"], ops["w_2"], ops["b_out"], config=AITER_CFG
        )


def test_rejects_other_devices():
    x, w1, b1, o, w_o, w_2, b_out = _good()
    with pytest.raises(ValueError, match="one device.*o"):
        mlp_proj_fp6(x, w1, b1, o.to("meta"), w_o, w_2, b_out, config=AITER_CFG)
    with pytest.raises(ValueError, match="one device.*w_2"):
        mlp_proj_fp6(x, w1, b1, o, w_o, w_2.to("meta"), b_out, config=AITER_CFG)


@pytest.mark.parametrize(
    "shapes, match",
    [
        (((256, 256), (512, 256), (256, 256), (256, 256), (256, 512)), None),  # valid
        (((2, 256, 256), (512, 256), (256, 256), (256, 256), (256, 512)), "expected 2D"),
        (((256, 256), (512, 256), (256, 256), (256, 256), (2, 256, 512)), "expected 2D"),
        (((256, 256), (512, 512), (256, 256), (256, 256), (256, 512)), "K mismatch"),
        (((256, 256), (512, 256), (512, 256), (256, 512), (256, 512)), "M mismatch"),
        (((256, 256), (512, 256), (256, 256), (256, 512), (256, 512)), "Ko mismatch"),  # w_o is Ko wide
        (((256, 256), (512, 256), (256, 256), (256, 256), (256, 256)), "F mismatch"),  # w_2 is F wide
        (((256, 256), (512, 256), (256, 256), (256, 256), (512, 512)), "H mismatch"),
        (((200, 256), (512, 256), (200, 256), (256, 256), (256, 512)), "M=200"),
        (((256, 256), (500, 256), (256, 256), (256, 256), (256, 500)), "F=500"),
        (((256, 256), (512, 256), (256, 256), (100, 256), (100, 512)), "H=100"),
        (((256, 288), (512, 288), (256, 256), (256, 256), (256, 512)), "K=288"),
        (((256, 256), (512, 256), (256, 288), (256, 288), (256, 512)), "Ko=288"),
    ],
)
def test_shape_checks(shapes, match):
    x, w1, o, w_o, w_2 = (torch.empty(shape, dtype=BF16) for shape in shapes)
    problem = impl.mlp_proj_fp6_shape_error(x, w1, o, w_o, w_2)
    if match is None:
        assert problem is None
    else:
        assert problem is not None
        import re

        assert re.search(match, problem), problem
        with pytest.raises(ValueError, match=match):
            mlp_proj_fp6(x, w1, None, o, w_o, w_2, config=AITER_CFG)


def test_a_joint_width_weight_is_refused_not_misread():
    """The previous signature took one ``w_out [H, Ko + F]`` then ``b_out``; a call written for it fails by name, not
    silently: the bias lands in the ``w_2`` place (not 2-D), and without a bias ``w_2`` is missing."""
    x, w1, b1, o, w_o, w_2, b_out = _good()
    joint = torch.cat([w_o, w_2], dim=1)
    with pytest.raises(ValueError, match="expected 2D"):
        mlp_proj_fp6(x, w1, b1, o, joint, b_out, config=AITER_CFG)
    with pytest.raises(TypeError, match="w_2"):
        mlp_proj_fp6(x, w1, b1, o, joint, config=AITER_CFG)
    with pytest.raises(ValueError, match="Ko mismatch"):  # the joint weight where w_o goes
        mlp_proj_fp6(x, w1, b1, o, joint, w_2, b_out, config=AITER_CFG)


def test_rejects_bad_bias_shapes():
    x, w1, b1, o, w_o, w_2, b_out = _good()
    with pytest.raises(ValueError, match=r"b1 must have shape \(512,\)"):
        mlp_proj_fp6(x, w1, b1[:256], o, w_o, w_2, b_out, config=AITER_CFG)
    with pytest.raises(ValueError, match=r"b_out must have shape \(256,\)"):
        mlp_proj_fp6(x, w1, b1, o, w_o, w_2, b_out[:128], config=AITER_CFG)


def test_refuses_without_mxfp6_support(monkeypatch):
    monkeypatch.setattr(OPS_PROJ, "check_mxfp6_support", lambda device: (False, "needs gfx950"))
    x, w1, b1, o, w_o, w_2, b_out = _good()
    with pytest.raises(RuntimeError, match="needs gfx950"):
        mlp_proj_fp6(x, w1, b1, o, w_o, w_2, b_out, config=AITER_CFG)


def test_bodies_refuse_malformed_layout_strings():
    x, w1, b1, o, wo, w2, _ = _good()
    blob = torch.empty(0, dtype=torch.uint8)  # x's row pack, which the layout check comes before
    with pytest.raises(ValueError, match="fwd,dgrad,wgrad"):
        impl._mlp_proj_fp6_fwd(
            blob, blob, w1, b1, w2, o, wo, "aiter,aiter,aiter", "aiter,aiter,aiter", "aiter", False, None
        )
    with pytest.raises(ValueError, match="fwd,dgrad,wgrad"):
        impl._mlp_proj_fp6_fwd(
            blob,
            blob,
            w1,
            b1,
            w2,
            o,
            wo,
            "aiter,aiter,aiter",
            "aiter,aiter,nope",
            "aiter,aiter,aiter",
            False,
            None,
        )
    with pytest.raises(ValueError, match="fwd,dgrad,wgrad"):
        mlp_proj_fp6_pack_x(x, "aiter", True)


# ── kernels (gfx950) ───────────────────────────────────────────────────────────────────────────────────────────

# (M, K, F, H, Ko): a small block, and a Flux single block at 8192 tokens (the model's M is 16384): the activation
# 12288 wide, the attention output 3072 wide, the out-projection 3072 x 15360
KERNEL_SHAPES = [
    pytest.param((512, 1024, 2048, 1024, 1024), id="small"),
    pytest.param((8192, 3072, 12288, 3072, 3072), id="flux_single"),
]
RECIPE = Float6QuantConfig(
    default_backend=BackendType.FLYDSL_HYBRID, dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2
)
KERNEL_CONFIGS = {
    "mxfp6_bwd": Float6QuantConfig(),
    "mxfp4_bwd": Float6QuantConfig(dgrad_format=Format.E2M1_X2, wgrad_format=Format.E2M1_X2),
    "hybrid": Float6QuantConfig(default_backend=BackendType.FLYDSL_HYBRID),
    "recipe": RECIPE,  # the recipe of a Flux run: MXFP6 forward on the hybrid backend, MXFP4 backward
}
# The fused packer evaluates GELU as 2 / (1 + exp(-2u)) where the unfused chain uses ATen's: a few packed codes per
# million differ by one step, so the two chains' errors against the fp32 reference differ by far less than this.
ERROR_RATIO = 1.10


def _fp32_reference(x, w1, b1, o, w_o, w_2, b_out, grad_out):
    leaves = [t.detach().float().requires_grad_(True) for t in (x, w1, b1, o, w_o, w_2, b_out)]
    xf, w1f, b1f, of, w_of, w_2f, bf = leaves
    out = of @ w_of.T + F.gelu(xf @ w1f.T + b1f, approximate="tanh") @ w_2f.T + bf
    out.backward(grad_out.float())
    return out.detach(), [t.grad for t in leaves]


@requires_gfx950
@pytest.mark.parametrize("config_name", list(KERNEL_CONFIGS))
@pytest.mark.parametrize("shape", KERNEL_SHAPES)
def test_fused_error_against_fp32_reference_is_the_unfused_chains(shape, config_name):
    """The output and the x, w1, b1, o, w_o, w_2 and b_out gradients of ``mlp_proj_fp6`` are as close to an fp32
    reference as the unfused chain's (one out-projection GEMM over the concatenation): the ratio of the two chains'
    errors is at most 1.10 for every one of them."""
    config = KERNEL_CONFIGS[config_name]
    m, k, f, h, ko = shape
    torch.manual_seed(7)
    device = torch.device("cuda")

    def make(*dims, scale=1.0):
        return (torch.randn(dims, device=device) * scale).to(BF16)

    ops = (
        make(m, k),
        make(f, k, scale=k**-0.5),
        make(f, scale=0.5),
        make(m, ko),
        make(h, ko, scale=(ko + f) ** -0.5),
        make(h, f, scale=(ko + f) ** -0.5),
        make(h, scale=0.5),
    )
    grad_out = make(m, h)
    ref_out, ref_grads = _fp32_reference(*ops, grad_out)

    def run(fn):
        leaves = [t.detach().clone().requires_grad_(True) for t in ops]
        out = fn(*leaves, config)
        out.backward(grad_out)
        return out.detach(), [t.grad for t in leaves]

    fused_out, fused_grads = run(
        lambda x, w1, b1, o, w_o, w_2, b, c: mlp_proj_fp6(x, w1, b1, o, w_o, w_2, b, config=c)
    )
    unfused_out, unfused_grads = run(_unfused)

    for name, ref, fused, unfused in zip(
        ("out", "x", "w1", "b1", "o", "w_o", "w_2", "b_out"),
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
    m, k, f, h, ko = 512, 1024, 2048, 1024, 1024
    torch.manual_seed(3)
    x, w1, b1, o, w_o, w_2, b_out = (
        (torch.randn(dims, device="cuda") * 0.1).to(BF16).requires_grad_(True)
        for dims in ((m, k), (f, k), (f,), (m, ko), (h, ko), (h, f), (h,))
    )
    with_grad = mlp_proj_fp6(x, w1, b1, o, w_o, w_2, b_out)
    with torch.no_grad():
        without = mlp_proj_fp6(x, w1, b1, o, w_o, w_2, b_out)
    assert with_grad.requires_grad and not without.requires_grad
    assert torch.equal(with_grad, without)


@requires_gfx950
@pytest.mark.parametrize("config_name", ["mxfp6_bwd", "recipe"])
def test_ops_fake_matches_real(config_name):
    m, k, f, h, ko = 512, 1024, 2048, 1024, 1024
    config = KERNEL_CONFIGS[config_name]
    dev = torch.device("cuda")
    plans = (
        mxfp6_linear_plan(m, f, k, trans_b=True, config=config, device=dev),
        mxfp6_linear_plan(m, h, f, trans_b=True, config=config, device=dev),
        mxfp6_linear_plan(m, h, ko, trans_b=True, config=config, device=dev),
    )
    l1, l2, lp = (join_mlp_fp6_layouts(p) for p in plans)
    x, w1, b1, w2, o, wo = (
        torch.randn(dims, device="cuda").to(BF16) for dims in ((m, k), (f, k), (f,), (h, f), (m, ko), (h, ko))
    )
    x_row, x_row_s, x_col, x_col_s = mlp_proj_fp6_pack_x(x, l1, True)
    real = impl.mlp_proj_fp6_fwd_impl(x_row, x_row_s, w1, b1, w2, o, wo, l1, l2, lp, True, None)
    grad_out = torch.randn(m, h, device="cuda").to(BF16)
    real_bwd = impl.mlp_proj_fp6_bwd_impl(
        grad_out, real[2], x_col, x_col_s, *real[3:], b1, l1, l2, lp, k, ko, True, None
    )
    with FakeTensorMode() as mode:
        fake = impl.mlp_proj_fp6_fwd_impl(
            *(mode.from_tensor(t) for t in (x_row, x_row_s, w1, b1, w2, o, wo)), l1, l2, lp, True, None
        )
        fake_bwd = impl.mlp_proj_fp6_bwd_impl(
            mode.from_tensor(grad_out),
            mode.from_tensor(fake[2]),
            mode.from_tensor(x_col),
            mode.from_tensor(x_col_s),
            *(mode.from_tensor(t) for t in fake[3:]),
            mode.from_tensor(b1),
            l1,
            l2,
            lp,
            k,
            ko,
            True,
            None,
        )
    assert [(t.shape, t.dtype) for t in fake] == [(t.shape, t.dtype) for t in real]
    assert [(t.shape, t.dtype) for t in fake_bwd] == [(t.shape, t.dtype) for t in real_bwd]


@requires_gfx950
def test_torch_compile_forward_and_backward():
    """The op traces (the fakes allocate) and a compiled step matches the eager one: every gradient the op returns
    bitwise (the compiled graph runs the same opaque kernels), the output and the bias gradient up to the
    elementwise roundings the compiler fuses."""
    m, k, f, h, ko = 512, 1024, 2048, 1024, 1024
    torch.manual_seed(5)
    ops = tuple(
        (torch.randn(dims, device="cuda") * 0.1).to(BF16)
        for dims in ((m, k), (f, k), (f,), (m, ko), (h, ko), (h, f), (h,))
    )
    grad_out = torch.randn(m, h, device="cuda").to(BF16)

    def run(fn):
        leaves = [t.detach().clone().requires_grad_(True) for t in ops]
        out = fn(*leaves)
        out.backward(grad_out)
        return out.detach(), [t.grad for t in leaves]

    eager_out, eager_grads = run(lambda *a: mlp_proj_fp6(*a))
    compiled = torch.compile(lambda *a: mlp_proj_fp6(*a), backend="inductor", fullgraph=True)
    comp_out, comp_grads = run(compiled)
    for name, e, c in zip(
        ("out", "x", "w1", "b1", "o", "w_o", "w_2", "b_out"),
        (eager_out, *eager_grads),
        (comp_out, *comp_grads),
    ):
        if name in ("out", "b_out"):  # the compiled graph rounds the fused sum and bias add once, not twice
            assert relative_error(e, c) < 1e-2, name
        else:
            assert torch.equal(e, c), name


def _merged_act_pack_step(shape, merged, compiled=False, colsum=False):
    """One forward and backward of ``mlp_proj_fp6`` on the recipe config; the output and the seven gradients."""
    m, k, f, h, ko = shape
    torch.manual_seed(11)

    def make(*dims, scale=1.0):
        return (torch.randn(dims, device="cuda") * scale).to(BF16)

    ops = (
        make(m, k),
        make(f, k, scale=k**-0.5),
        make(f, scale=0.5),
        make(m, ko),
        make(h, ko, scale=(ko + f) ** -0.5),
        make(h, f, scale=(ko + f) ** -0.5),
        make(h, scale=0.5),
    )
    grad_out = make(m, h)

    def call(*leaves):
        return mlp_proj_fp6(*leaves, config=RECIPE, merged_act_pack=merged, triton_colsum=colsum)

    fn = torch.compile(call, backend="inductor", fullgraph=True) if compiled else call
    leaves = [t.detach().clone().requires_grad_(True) for t in ops]
    out = fn(*leaves)
    out.backward(grad_out)
    return out.detach(), [t.grad for t in leaves]


@requires_gfx950
def test_merged_act_pack_changes_no_bit_at_the_flux_shape():
    """The pair packer writes the bytes of the two packs it replaces, so the whole step is the same bit for bit:
    the output and the x, w1, b1, o, w_o, w_2 and b_out gradients, at the shape of a Flux single block."""
    shape = (8192, 3072, 12288, 3072, 3072)
    plain_out, plain_grads = _merged_act_pack_step(shape, merged=False)
    merged_out, merged_grads = _merged_act_pack_step(shape, merged=True)
    for name, a, b in zip(
        ("out", "x", "w1", "b1", "o", "w_o", "w_2", "b_out"),
        (plain_out, *plain_grads),
        (merged_out, *merged_grads),
    ):
        assert torch.equal(a, b), name


@requires_gfx950
def test_merged_act_pack_torch_compile_forward_and_backward():
    """The merged forward traces (the fake allocates the eight blobs) and a compiled step runs the same opaque
    kernels as the eager one: every gradient is the same bit for bit (the output up to the elementwise roundings
    the compiler fuses)."""
    shape = (8192, 3072, 12288, 3072, 3072)
    eager_out, eager_grads = _merged_act_pack_step(shape, merged=True)
    comp_out, comp_grads = _merged_act_pack_step(shape, merged=True, compiled=True)
    for name, e, c in zip(
        ("out", "x", "w1", "b1", "o", "w_o", "w_2", "b_out"),
        (eager_out, *eager_grads),
        (comp_out, *comp_grads),
    ):
        if name in ("out", "b_out"):
            assert relative_error(e, c) < 1e-2, name
        else:
            assert torch.equal(e, c), name


@requires_gfx950
def test_merged_act_pack_with_triton_colsum_at_the_flux_shape():
    """Both options on: the pair packer changes no bit (output and every gradient equal the unmerged step's with the same
    column sum, b1's included), and ``triton_colsum`` changes only fc1's bias gradient (the same fp32 partials summed in
    another order, within a relative error of 2**-7 here)."""
    shape = (8192, 3072, 12288, 3072, 3072)
    names = ("out", "x", "w1", "b1", "o", "w_o", "w_2", "b_out")
    plain_out, plain_grads = _merged_act_pack_step(shape, merged=False, colsum=True)
    both_out, both_grads = _merged_act_pack_step(shape, merged=True, colsum=True)
    for name, a, b in zip(names, (plain_out, *plain_grads), (both_out, *both_grads)):
        assert torch.equal(a, b), name
    base_out, base_grads = _merged_act_pack_step(shape, merged=True, colsum=False)
    for name, a, b in zip(names, (base_out, *base_grads), (both_out, *both_grads)):
        if name == "b1":
            assert relative_error(a, b) < 2**-7, name
        else:
            assert torch.equal(a, b), name
