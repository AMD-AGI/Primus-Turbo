###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The unsplit A6W6 form of ``mlp_proj_fp6`` (``w_2=None``: the out-projection as one GEMM over Ko + F, the joined consumer of
the A6W6 kernel set with ``merged_legs``) on the host: the packers and the GEMM are replaced by recorders that return zero
blobs of exactly the sizes each layout has (and a GEMM that checks its operands are the sizes its layout reads), so what is
checked is the composition: how many packs and GEMMs run, with which shapes and layouts, that ``[o | activation]`` is packed
once with no concatenation and no copy, that the dGELU pack reads the projection's input gradient in place, that the fakes
match the bodies, and what the op refuses before anything is packed. The numbers (the joined bytes equal the
concatenation's, the output against the split form) are checked on the GPU in ``test_fp6_fused_ops_gfx950.py``.
"""

import importlib

import pytest
import torch

from primus_turbo.pytorch.core.low_precision import Float6QuantConfig
from primus_turbo.pytorch.kernels.gemm import fp6_a6w6_kernel_set as a6w6set
from primus_turbo.pytorch.kernels.gemm import mlp_proj_fp6_impl as split_impl
from primus_turbo.pytorch.kernels.gemm import mlp_proj_fp6_joined_impl as impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import Mxfp6Plan, mxfp6_pack_role
from primus_turbo.pytorch.kernels.gemm.mlp_fp6_impl import join_mlp_fp6_layouts
from primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_impl import mlp_proj_fp6_pack_x
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6Prologue,
    mxfp6_col_sum_rows,
    mxfp6_pack_sizes,
)
from primus_turbo.pytorch.ops.mlp_proj_fp6 import mlp_proj_fp6

OPS_PROJ = importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6")
BF16 = torch.bfloat16
M, K, F_, H, KO = 512, 256, 512, 256, 256  # Ko + F = 768
CONFIG = Float6QuantConfig()


def _register_cpu_kernels():
    """A CPU kernel for the joined ops that runs their plain bodies (the real schemas and dispatcher; the bodies call the packers
    and the GEMM by module name, which the tests patch)."""

    def fwd(*args):
        return impl._mlp_proj_fp6_joined_fwd(*args, *(None,) * (10 - len(args)))

    def bwd(*args):
        defaults = (None, False)  # default_backend, triton_colsum
        return impl._mlp_proj_fp6_joined_bwd(*args, *defaults[len(args) - 16 :])

    impl.mlp_proj_fp6_joined_fwd_impl.register_kernel("cpu")(fwd)
    impl.mlp_proj_fp6_joined_bwd_impl.register_kernel("cpu")(bwd)


_register_cpu_kernels()


class _Kernels:
    """Recorders in the place of the packers and the GEMM, each returning zero blobs of the sizes its layout gives."""

    def __init__(self):
        self.log = []

    @staticmethod
    def _pack(rows, k, layout):
        packed, scale = mxfp6_pack_sizes(rows, k, layout)
        return torch.zeros(packed, dtype=torch.uint8), torch.zeros(scale, dtype=torch.uint8)

    def dual(self, x, row_layout="aiter", col_layout="aiter"):
        self.log.append(("dual", tuple(x.shape), row_layout, col_layout))
        rows, k = x.shape
        return (*self._pack(rows, k, row_layout), *self._pack(k, rows, col_layout))

    def row(self, x, layout="aiter"):
        self.log.append(("row", tuple(x.shape), layout))
        return self._pack(*x.shape, layout)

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
            (
                "fused",
                int(prologue),
                tuple(x.shape),
                None if aux is None else (tuple(aux.shape), aux.stride(), aux),
                bias is not None,
                want_col_sum,
                row_layout,
                col_layout,
            )
        )
        sums = (mxfp6_col_sum_rows(rows), cols) if want_col_sum else (0, 0)
        return (
            *self._pack(rows, cols, row_layout),
            *self._pack(cols, rows, col_layout),
            torch.zeros(sums, dtype=torch.float32),
        )

    def pair_joined(self, x, y, bias=None, row_layout="ts_a", col_layout="fp4_b", *, joined=False):
        assert joined, "the joined op only uses the joined form of the pair pack"
        self.log.append(
            (
                "pair_joined",
                tuple(x.shape),
                tuple(y.shape),
                bias is not None,
                row_layout,
                col_layout,
            )
        )
        m, w = x.shape[0], x.shape[1] + y.shape[1]
        return (*self._pack(m, w, row_layout), *self._pack(w, m, col_layout))

    def joined_dual(self, x0, x1, aux1, bias1, prologue1, want_col_sum1, row_layout, col_layout):
        self.log.append(
            (
                "joined_dual",
                tuple(x0.shape),
                tuple(x1.shape),
                aux1 is not None,
                bias1 is not None,
                int(prologue1),
                want_col_sum1,
                row_layout,
                col_layout,
            )
        )
        m, w = x0.shape[0], x0.shape[1] + x1.shape[1]
        return (*self._pack(m, w, row_layout), *self._pack(w, m, col_layout), torch.zeros((0, 0)))

    def gemm(
        self, a, a_s, b, b_s, m, n, k, out_dtype, granularity, bias=None, layout="aiter", default_backend=None
    ):
        self.log.append(("gemm", (m, n, k), layout, bias is not None))
        for name, blobs, rows, is_a in (("A", (a, a_s), m, True), ("B", (b, b_s), n, False)):
            role = mxfp6_pack_role(layout, is_a)
            expect = mxfp6_pack_sizes(rows, k, role)
            got = (blobs[0].numel(), blobs[1].numel())
            assert got == expect, (
                f"{layout} GEMM {m}x{n}x{k}: operand {name} is {got} bytes, a {role} pack is {expect}"
            )
        return torch.zeros((m, n), dtype=out_dtype)

    def names(self):
        return [entry[0] for entry in self.log]

    def gemms(self):
        return [entry[1:] for entry in self.log if entry[0] == "gemm"]


def _install(monkeypatch, *, pair_ok=True):
    kernels = _Kernels()
    for module, names in (
        (split_impl, ("quantize_mxfp6_dual", "quantize_mxfp6_row")),
        (
            a6w6set,
            (
                "quantize_mxfp6_dual",
                "quantize_mxfp6_row",
                "quantize_mxfp6_fused_dual",
                "quantize_mxfp6_pair_dual",
                "quantize_mxfp6_joined_dual",
                "gemm_fp6_impl",
            ),
        ),
    ):
        for name in names:
            stub = {
                "quantize_mxfp6_dual": kernels.dual,
                "quantize_mxfp6_row": kernels.row,
                "quantize_mxfp6_fused_dual": kernels.fused,
                "quantize_mxfp6_pair_dual": kernels.pair_joined,
                "quantize_mxfp6_joined_dual": kernels.joined_dual,
                "gemm_fp6_impl": kernels.gemm,
            }[name]
            monkeypatch.setattr(module, name, stub)
    # FlyDSL is not importable on the host: the pair packer's shape contract is stubbed (met, or not)
    monkeypatch.setattr(
        a6w6set,
        "mxfp6_pair_pack_error",
        lambda m, w0, w1, joined=False: None if pair_ok else "no pair packer",
    )
    monkeypatch.setattr(OPS_PROJ, "check_mxfp6_support", lambda device: (True, ""))
    return kernels


def _plan(fwd, dgrad, wgrad) -> Mxfp6Plan:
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


def _use_plan(monkeypatch, plan):
    monkeypatch.setattr(OPS_PROJ, "mxfp6_linear_plan", lambda m, n, k, **kw: plan)


PAIR_PLAN = _plan("tilescale", "fp4", "fp4")  # fwd MXFP6 tilescale, MXFP4 backward: the pair packer's layouts
TS_PLAN = _plan("tilescale", "tilescale", "tilescale")  # tilescale both ways: the joined packer's layouts


def _operands(*, b1=True, b_out=True, requires_grad=True, m=M, ko=KO):
    def make(*shape, scale=1.0):
        return (torch.randn(shape) * scale).to(BF16)

    ops = (
        make(m, K),
        make(F_, K, scale=K**-0.5),
        make(F_, scale=0.5) if b1 else None,
        make(m, ko),
        make(H, ko + F_, scale=(ko + F_) ** -0.5),
    )
    b_out = make(H, scale=0.5) if b_out else None
    return tuple(None if t is None else t.requires_grad_(requires_grad) for t in (*ops, b_out))


def _call(ops, **kw):
    x, w1, b1, o, w_o, b_out = ops
    return mlp_proj_fp6(x, w1, b1, o, w_o, None, b_out, CONFIG, **kw)


# ── the forward ──────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("with_b1", [True, False])
def test_the_forward_packs_o_and_the_activation_once_and_runs_one_gemm_over_ko_plus_f(monkeypatch, with_b1):
    """The pair packer (``joined=True``) packs ``[o | gelu(y1 + b1)]`` in one call after fc1, in the layouts the projection's
    plan gives its activation operand, and the projection is ONE GEMM with K = Ko + F: no pack of ``o`` and none of the
    activation of their own, no second GEMM."""
    kernels = _install(monkeypatch)
    _use_plan(monkeypatch, PAIR_PLAN)
    ops = _operands(b1=with_b1, requires_grad=False)
    out = _call(ops)
    assert out.shape == (M, H) and out.dtype == BF16
    # x (the caller's pack), then both weights (the forward operands only: no backward), fc1, the one joined pack, the one GEMM
    assert kernels.log == [
        ("row", (M, K), "ts_a"),
        ("row", (F_, K), "ts_b"),
        ("row", (H, KO + F_), "ts_b"),
        ("gemm", (M, F_, K), "tilescale", False),  # no bias in the GEMM: the pack adds it
        ("pair_joined", (M, KO), (M, F_), with_b1, "ts_a", "fp4_b"),
        ("gemm", (M, H, KO + F_), "tilescale", False),
    ]


def test_the_training_forward_packs_the_weights_for_the_backward_too(monkeypatch):
    kernels = _install(monkeypatch)
    _use_plan(monkeypatch, PAIR_PLAN)
    _call(_operands())
    assert kernels.names() == ["dual", "dual", "dual", "gemm", "pair_joined", "gemm"]
    assert kernels.log[1][1:] == ((F_, K), "ts_b", "fp4_b") and kernels.log[2][1:] == (
        (H, KO + F_),
        "ts_b",
        "fp4_b",
    )  # the whole [H, Ko + F] weight is one pack: its dgrad operand contracts H


def test_the_joined_packer_serves_layouts_the_pair_packer_does_not_write(monkeypatch):
    kernels = _install(monkeypatch)
    _use_plan(monkeypatch, TS_PLAN)
    _call(_operands(requires_grad=False))
    assert [e for e in kernels.log if e[0] in ("pair_joined", "joined_dual")] == [
        # BIAS_GELU on the second leg, no aux, no column sum, the plan's layouts
        ("joined_dual", (M, KO), (M, F_), False, True, int(MXFP6Prologue.BIAS_GELU), False, "ts_a", "ts_b")
    ]
    assert kernels.gemms()[-1] == ((M, H, KO + F_), "tilescale", False)


def test_the_joined_packer_serves_the_shapes_the_pair_packer_does_not_take(monkeypatch):
    kernels = _install(monkeypatch, pair_ok=False)  # layouts are the pair's, the shape contract is not met
    _use_plan(monkeypatch, PAIR_PLAN)
    _call(_operands(requires_grad=False))
    assert [e[0] for e in kernels.log if e[0] in ("pair_joined", "joined_dual")] == ["joined_dual"]
    assert kernels.log[-2][-2:] == ("ts_a", "fp4_b")


@pytest.mark.parametrize(
    "plan,packer", [(PAIR_PLAN, "quantize_mxfp6_pair_dual"), (TS_PLAN, "quantize_mxfp6_joined_dual")]
)
def test_an_o_the_joined_packers_cannot_read_in_place_is_copied_as_in_the_split_form(
    monkeypatch, plan, packer
):
    """``o`` as a column slice of a wider matrix that starts off a 16-byte boundary: the joined packers read in place and
    refuse such a view, so the forward hands them an aligned contiguous copy, as the split form does."""
    kernels = _install(monkeypatch)
    seen = []
    real = getattr(a6w6set, packer)

    def spy(x, *args, **kw):
        seen.append((x.is_contiguous(), x.data_ptr() % 16))
        return real(x, *args, **kw)

    monkeypatch.setattr(a6w6set, packer, spy)
    _use_plan(monkeypatch, plan)
    x, w1, b1, _, w_o, b_out = _operands(requires_grad=False)
    wide = torch.randn(M, KO + 8).to(BF16)
    o = wide[:, 1 : 1 + KO]
    assert o.stride() == (KO + 8, 1) and o.data_ptr() % 16
    out = _call((x, w1, b1, o, w_o, b_out))
    assert out.shape == (M, H)
    assert seen == [(True, 0)]
    assert kernels.gemms()[-1] == ((M, H, KO + F_), "tilescale", False)


@pytest.mark.parametrize(
    "plan,packer", [(PAIR_PLAN, "quantize_mxfp6_pair_dual"), (TS_PLAN, "quantize_mxfp6_joined_dual")]
)
def test_a_contiguous_o_at_an_odd_storage_offset_is_copied_to_an_aligned_buffer(monkeypatch, plan, packer):
    """``o.contiguous()`` returns a contiguous tensor whose base is misaligned unchanged, so it does not align ``o``: the forward
    hands the packers a ``clone(memory_format=torch.contiguous_format)`` of it, and the packers, which refuse an unaligned base,
    get an operand they can read."""
    kernels = _install(monkeypatch)
    seen = []
    real = getattr(a6w6set, packer)

    def spy(x, *args, **kw):
        seen.append((x.is_contiguous(), x.data_ptr() % 16))
        return real(x, *args, **kw)

    monkeypatch.setattr(a6w6set, packer, spy)
    _use_plan(monkeypatch, plan)
    x, w1, b1, _, w_o, b_out = _operands(requires_grad=False)
    o = torch.randn(M * KO + 16).to(BF16)[1 : 1 + M * KO].view(M, KO)
    assert o.is_contiguous() and o.contiguous() is o and o.data_ptr() % 16 == 2
    out = _call((x, w1, b1, o, w_o, b_out))
    assert out.shape == (M, H)
    assert seen == [(True, 0)]
    assert kernels.gemms()[-1] == ((M, H, KO + F_), "tilescale", False)


def test_the_forward_without_grad_returns_empty_saved_tensors_and_no_weight_column_pack(monkeypatch):
    _install(monkeypatch)
    _use_plan(monkeypatch, PAIR_PLAN)
    x, w1, b1, o, w_o, _ = _operands(requires_grad=False)
    layouts = join_mlp_fp6_layouts(PAIR_PLAN)
    x_row, x_row_s, _, _ = mlp_proj_fp6_pack_x(x, layouts, False)
    out, *saved = impl._mlp_proj_fp6_joined_fwd(x_row, x_row_s, w1, b1, o, w_o, layouts, layouts, False, None)
    assert out.shape == (M, H) and [t.numel() for t in saved] == [0] * 7


# ── the backward ─────────────────────────────────────────────────────────────────────────────────────────────


def test_the_backward_runs_one_projection_dgrad_and_one_wgrad_and_returns_every_gradient(monkeypatch):
    kernels = _install(monkeypatch)
    _use_plan(monkeypatch, PAIR_PLAN)
    x, w1, b1, o, w_o, b_out = _operands()
    out = _call((x, w1, b1, o, w_o, b_out))
    kernels.log.clear()
    out.backward(torch.randn(M, H).to(BF16))
    # grad_out is packed once (dgrad: MXFP4 along H, wgrad: MXFP4 along M); the projection's dgrad is ONE GEMM whose N is Ko + F,
    # then the projection's wgrad, the dGELU pack, fc1's dgrad and wgrad
    assert kernels.names() == ["dual", "gemm", "gemm", "fused", "gemm", "gemm"]
    assert kernels.log[0][1:] == ((M, H), "fp4_a", "fp4_a")
    assert kernels.gemms() == [
        ((M, KO + F_, H), "fp4", False),  # [grad_o | grad_act], contract H
        ((H, KO + F_, M), "fp4", False),  # grad_wo [H, Ko + F], contract M
        ((M, K, F_), "fp4", False),  # grad_x
        ((F_, K, M), "fp4", False),  # grad_w1
    ]
    assert x.grad.shape == x.shape and w1.grad.shape == w1.shape and b1.grad.shape == b1.shape
    assert o.grad.shape == o.shape and b_out.grad.shape == b_out.shape
    assert w_o.grad.shape == (H, KO + F_)  # one weight gradient for the whole weight


def test_grad_act_is_read_in_place_and_grad_o_is_the_other_column_view(monkeypatch):
    """The dGELU pack takes ``grad_act`` as a column view of the projection's ``[M, Ko + F]`` input gradient (row stride
    Ko + F, no copy), and ``grad_o`` is the first Ko columns of the same tensor (autograd would copy it into ``o.grad``, so
    the op is called directly)."""
    kernels = _install(monkeypatch)
    layouts = join_mlp_fp6_layouts(PAIR_PLAN)
    x, w1, b1, o, w_o, _ = _operands(requires_grad=False)
    x_row, x_row_s, x_col, x_col_s = mlp_proj_fp6_pack_x(x, layouts, True)
    _, y1, *saved = torch.ops.primus_turbo.mlp_proj_fp6_joined_fwd_impl(
        x_row, x_row_s, w1, b1, o, w_o, layouts, layouts, True, None
    )
    kernels.log.clear()
    grad_x, grad_w1, grad_b1, grad_o, grad_wo = torch.ops.primus_turbo.mlp_proj_fp6_joined_bwd_impl(
        torch.randn(M, H).to(BF16), y1, x_col, x_col_s, *saved, b1, layouts, layouts, K, KO, True, None, False
    )
    (fused,) = [e for e in kernels.log if e[0] == "fused"]
    assert fused[1:3] == (int(MXFP6Prologue.BIAS_GELU_BACKWARD), (M, F_))
    shape, stride, aux = fused[3]
    assert (shape, stride) == ((M, F_), (KO + F_, 1))
    assert fused[4:6] == (True, True)  # b1 given, bias gradient wanted
    assert grad_o.shape == (M, KO) and grad_o.stride() == (KO + F_, 1)
    assert aux.untyped_storage().data_ptr() == grad_o.untyped_storage().data_ptr()
    assert aux.data_ptr() - grad_o.data_ptr() == KO * grad_o.element_size()
    assert grad_wo.shape == (H, KO + F_) and grad_b1.shape == (F_,)


def test_the_backward_makes_no_bias_gradient_when_b1_needs_none(monkeypatch):
    kernels = _install(monkeypatch)
    _use_plan(monkeypatch, PAIR_PLAN)
    ops = _operands(b1=True)
    ops[2].requires_grad_(False)
    out = _call(ops)
    kernels.log.clear()
    out.backward(torch.randn(M, H).to(BF16))
    fused = [e for e in kernels.log if e[0] == "fused"]
    assert [e[5] for e in fused] == [False] and ops[2].grad is None


def test_the_unsplit_form_adds_b_out_outside_the_op(monkeypatch):
    _install(monkeypatch)
    _use_plan(monkeypatch, PAIR_PLAN)
    ops = _operands()
    out = _call(ops)
    out.sum().backward()
    assert ops[5].grad is not None and torch.equal(ops[5].grad, torch.full((H,), float(M)).to(BF16))


# ── the fakes ────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("want_grad", [True, False])
@pytest.mark.parametrize("plan", [PAIR_PLAN, TS_PLAN], ids=["pair_layouts", "tilescale_layouts"])
def test_the_forward_fake_matches_the_body(monkeypatch, plan, want_grad):
    from torch._subclasses.fake_tensor import FakeTensorMode

    _install(monkeypatch)
    layouts = join_mlp_fp6_layouts(plan)
    x, w1, b1, o, w_o, _ = _operands(requires_grad=False)
    x_row, x_row_s, _, _ = mlp_proj_fp6_pack_x(x, layouts, False)
    args = (x_row, x_row_s, w1, b1, o, w_o)
    real = torch.ops.primus_turbo.mlp_proj_fp6_joined_fwd_impl(*args, layouts, layouts, want_grad, None)
    with FakeTensorMode() as mode:
        fake = torch.ops.primus_turbo.mlp_proj_fp6_joined_fwd_impl(
            *(None if t is None else mode.from_tensor(t) for t in args), layouts, layouts, want_grad, None
        )
    assert [(t.shape, t.dtype) for t in fake] == [(t.shape, t.dtype) for t in real]


@pytest.mark.parametrize("want_b1_grad", [True, False])
@pytest.mark.parametrize("plan", [PAIR_PLAN, TS_PLAN], ids=["pair_layouts", "tilescale_layouts"])
def test_the_backward_fake_matches_the_body(monkeypatch, plan, want_b1_grad):
    from torch._subclasses.fake_tensor import FakeTensorMode

    _install(monkeypatch)
    layouts = join_mlp_fp6_layouts(plan)
    x, w1, b1, o, w_o, _ = _operands(requires_grad=False)
    x_row, x_row_s, x_col, x_col_s = mlp_proj_fp6_pack_x(x, layouts, True)
    out, y1, *saved = torch.ops.primus_turbo.mlp_proj_fp6_joined_fwd_impl(
        x_row, x_row_s, w1, b1, o, w_o, layouts, layouts, True, None
    )
    args = (torch.randn(M, H).to(BF16), y1, x_col, x_col_s, *saved, b1)
    tail = (layouts, layouts, K, KO, want_b1_grad, None, False)
    real = torch.ops.primus_turbo.mlp_proj_fp6_joined_bwd_impl(*args, *tail)
    with FakeTensorMode() as mode:
        fake = torch.ops.primus_turbo.mlp_proj_fp6_joined_bwd_impl(
            *(None if t is None else mode.from_tensor(t) for t in args), *tail
        )
    assert [(t.shape, t.dtype, t.stride()) for t in fake] == [(t.shape, t.dtype, t.stride()) for t in real]


def test_the_ops_refuse_blobs_of_the_wrong_size_in_the_real_body_and_the_fake(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    _install(monkeypatch)
    layouts = join_mlp_fp6_layouts(PAIR_PLAN)
    x, w1, b1, o, w_o, _ = _operands(requires_grad=False)
    x_row, x_row_s, x_col, x_col_s = mlp_proj_fp6_pack_x(x, layouts, True)
    _, y1, cat_col, cat_col_s, w1_col, w1_col_s, wo_col, wo_col_s = (
        torch.ops.primus_turbo.mlp_proj_fp6_joined_fwd_impl(
            x_row, x_row_s, w1, b1, o, w_o, layouts, layouts, True, None
        )
    )
    short = cat_col[:-16]
    args = (
        torch.zeros(M, H, dtype=BF16),
        y1,
        x_col,
        x_col_s,
        short,
        cat_col_s,
        w1_col,
        w1_col_s,
        wo_col,
        wo_col_s,
        b1,
    )
    with pytest.raises(ValueError, match="cat_col has"):
        torch.ops.primus_turbo.mlp_proj_fp6_joined_bwd_impl(*args, layouts, layouts, K, KO, True, None, False)
    with FakeTensorMode() as mode, pytest.raises(ValueError, match="cat_col has"):
        torch.ops.primus_turbo.mlp_proj_fp6_joined_bwd_impl(
            *(None if t is None else mode.from_tensor(t) for t in args),
            layouts,
            layouts,
            K,
            KO,
            True,
            None,
            False,
        )


# ── what the op refuses ──────────────────────────────────────────────────────────────────────────────────────


def test_main_grad_arguments_are_refused_for_the_unsplit_form_before_anything_runs(monkeypatch):
    kernels = _install(monkeypatch)
    _use_plan(monkeypatch, PAIR_PLAN)
    ops = _operands()
    with pytest.raises(
        ValueError, match="fuse_bgrad_accum_pattern='megatron' is not supported with w_2=None"
    ):
        _call(ops, fuse_bgrad_accum_pattern="megatron")
    with pytest.raises(ValueError, match="wgrad_overwrite is not supported with w_2=None"):
        _call(ops, wgrad_overwrite=(False, False, False, False))
    assert kernels.log == []


def test_the_aiter_layout_has_no_joined_pack_and_says_so_before_any_pack(monkeypatch):
    kernels = _install(monkeypatch)
    _use_plan(monkeypatch, _plan("aiter", "aiter", "aiter"))
    with pytest.raises(
        ValueError,
        match=r"w_2=None .* not available .* tilescale layout.*default_backend=BackendType\.FLYDSL_HYBRID",
    ):
        _call(_operands(requires_grad=False))
    assert kernels.log == []


def test_shapes_and_operands_are_checked_before_any_pack(monkeypatch):
    kernels = _install(monkeypatch)
    _use_plan(monkeypatch, PAIR_PLAN)
    x, w1, b1, o, w_o, b_out = _operands(requires_grad=False)
    with pytest.raises(ValueError, match="Ko \\+ F mismatch"):
        _call((x, w1, b1, o, w_o[:, :-256], b_out))
    with pytest.raises(ValueError, match="multiples of 256"):
        _call((x[:, :-16], w1[:, :-16], b1, o, w_o, b_out))
    with pytest.raises(ValueError, match="b1 must have shape"):
        _call((x, w1, b1[:-1], o, w_o, b_out))
    with pytest.raises(TypeError, match="bf16"):
        _call((x, w1, b1, o, w_o.float(), b_out))
    assert kernels.log == []


def test_a_prequantized_weight_is_refused_by_name(monkeypatch):
    """The packs of a pre-quantized weight are of the two column blocks, not of the whole ``[H, Ko + F]`` weight: refused before
    anything is packed (a stand-in subclass here: building a real one needs gathered packs)."""

    class _Pre(torch.Tensor):
        pass

    kernels = _install(monkeypatch)
    _use_plan(monkeypatch, PAIR_PLAN)
    monkeypatch.setattr(OPS_PROJ, "MXFP6PrequantizedWeight", _Pre)
    x, w1, b1, o, w_o, b_out = _operands(requires_grad=False)
    for name, ops in (
        ("w_o", (x, w1, b1, o, w_o.as_subclass(_Pre), b_out)),
        ("w1", (x, w1.as_subclass(_Pre), b1, o, w_o, b_out)),
    ):
        with pytest.raises(ValueError, match=f"{name} is a pre-quantized weight"):
            _call(ops)
    assert kernels.log == []
