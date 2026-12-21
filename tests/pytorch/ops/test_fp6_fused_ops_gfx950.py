###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One gfx950 module for the fused FP6 MLP ops: a row is a recipe x an op x a shape.

Every row is checked three ways, on the public op (forward and backward):

* **bitwise against a reference composition**: the same Turbo kernels called by hand at the op boundary, in this file, with no
  code shared with the kernel set or the halves. ``out`` and every gradient but fc1's bias gradient are compared byte for
  byte; the bias gradient (f32 atomics: not run-to-run bitwise) is held to 2^-8 relative L2, one bf16 place;
* **compiled == eager** (``torch.compile(fullgraph=True)``), the same outputs;
* **kernel-call counts**: how many times each kernel runs in the eager op. A silent decline of a fused kernel (the GELU-dual
  store) cannot pass as fused: a row declares whether the store is taken, and the counts and the kernel's own eligibility
  must agree with it.

A row may carry ``prequant``: its weights are then pre-quantized A6W4 weights (``MXFP6A6W4PrequantizedWeight``, built from the
range-closed planes of a flat bucket, one range per weight), the packs being the bytes ``quant_w_a6w4`` and ``flydsl_quant_mxfp4_h16_col`` write for the bf16 weight. Such a row is
checked three ways as well, against the same row on the bf16 weights:

* **bitwise the bf16 weights' result**: ``out`` and every gradient but fc1's bias gradient, byte for byte;
* **compiled == eager** with the weights as parameters;
* **kernel-call counts**: the row's own list with no weight pack (``quant_w`` and ``w_col`` are zero).

A later stage adds rows (and, for a new op, one driver); it adds no per-stage GPU kit. The module skips as a whole off gfx950.
"""

import dataclasses
import importlib
from collections import Counter
from typing import Callable, Dict, Optional, Tuple

import pytest
import torch

import primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl as t3_impl
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format
from primus_turbo.pytorch.core.utils import is_gfx950_device

GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))
pytestmark = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")

BF16 = torch.bfloat16
FP4 = torch.float4_e2m1fn_x2
E8M0 = torch.float8_e8m0fnu
F4 = Format.E2M1_X2
A6W4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)

# the modules, not the functions the package re-exports under the same names
OPS = {
    "mlp_fp6": importlib.import_module("primus_turbo.pytorch.ops.mlp_fp6"),
    "mlp_proj_fp6": importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6"),
}

# one bf16 place: what the f32 atomics of the dGELU pack move fc1's bias gradient by
BIAS_GRAD_BOUND = 2.0**-8


# ── rows ─────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class Row:
    recipe: str  # "a6w4"
    op: str  # the public op: "mlp_fp6" or "mlp_proj_fp6"
    shape: Tuple[int, ...]  # mlp_fp6: (M, K, F, H); mlp_proj_fp6: (M, K, F, Ko, H), w_o is [H, Ko + F]
    bias: bool = True
    # mlp_fp6: fc1's GELU-dual store is taken at this shape (the kernel's own say)
    store: Optional[bool] = None
    # mlp_proj_fp6: merged_act_pack, the [o | activation] pack in one launch
    merged: Optional[bool] = None
    # the weights are pre-quantized ("planes": one range each); None: bf16 weights
    prequant: Optional[str] = None

    @property
    def id(self) -> str:
        parts = [self.recipe, self.op, "x".join(map(str, self.shape)), "bias" if self.bias else "nobias"]
        if self.merged is not None:
            parts.append("merged" if self.merged else "perleg")
        if self.prequant is not None:
            parts.append(self.prequant)
        return "-".join(parts)


# mlp_fp6: a double-block stream of FLUX.1 (M = 32 x 256 tokens), with and without fc1's bias; and (N, K) = (2048, 2048), a
# shape whose tiles cannot host the fused store (fc1 then runs as the plain GEMM and the legs pack)
# mlp_proj_fp6: a single block of FLUX.1 (M = 32 x 512 tokens, Ko = 3072, the projection one GEMM over K = 15360), the
# [o | activation] pack in one launch or one per leg, and without fc1's bias
ROWS = (
    Row("a6w4", "mlp_fp6", (8192, 3072, 12288, 3072), bias=True, store=True),
    Row("a6w4", "mlp_fp6", (8192, 3072, 12288, 3072), bias=False, store=True),
    Row("a6w4", "mlp_fp6", (1024, 2048, 2048, 1024), bias=True, store=False),
    Row("a6w4", "mlp_proj_fp6", (16384, 3072, 12288, 3072, 3072), bias=True, merged=True),
    Row("a6w4", "mlp_proj_fp6", (16384, 3072, 12288, 3072, 3072), bias=True, merged=False),
    Row("a6w4", "mlp_proj_fp6", (16384, 3072, 12288, 3072, 3072), bias=False, merged=True),
)

# the same ops on pre-quantized weights: a double-block stream and a single block of FLUX.1, the store-declined shape, and the
# single block with the per-leg legs pack
PREQUANT_ROWS = (
    Row("a6w4", "mlp_fp6", (8192, 3072, 12288, 3072), bias=True, store=True, prequant="planes"),
    Row("a6w4", "mlp_fp6", (1024, 2048, 2048, 1024), bias=True, store=False, prequant="planes"),
    Row("a6w4", "mlp_proj_fp6", (16384, 3072, 12288, 3072, 3072), bias=True, merged=True, prequant="planes"),
    Row(
        "a6w4", "mlp_proj_fp6", (16384, 3072, 12288, 3072, 3072), bias=False, merged=False, prequant="planes"
    ),
)


# ── counting the kernels an op runs ──────────────────────────────────────────────────────────────────────────


def count_kernels(monkeypatch) -> Counter:
    """Wrap the kernels the A6W4 ops call by name and count every call. The GELU-dual GEMM is counted apart from the plain
    one, and ``epilogue_packs`` counts the GELU-dual GEMMs that attached the activation's packs."""
    from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm
    from primus_turbo.flydsl.quantization import a6w4_quant
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    counts: Counter = Counter()

    def wrap(module, attr: str, name: str, extra: Optional[Callable] = None):
        real = getattr(module, attr)

        def counted(*args, **kwargs):
            counts[extra(kwargs) if extra else name] += 1
            ret = real(*args, **kwargs)
            if name == "gemm_a6w4" and kwargs.get("gelu") and getattr(ret, "a6w4_dual", None) is not None:
                counts["epilogue_packs"] += 1
            return ret

        monkeypatch.setattr(module, attr, counted)

    wrap(gemm, "gemm_a6w4", "gemm_a6w4", lambda kw: "gemm_epilogue" if kw.get("gelu") else "gemm_plain")
    wrap(a6w4_quant, "quant_w_a6w4", "quant_w")
    wrap(a6w4_quant, "quant_act_a6w4", "quant_act")
    for attr, name in (
        ("flydsl_quant_a6w4_act_dual", "act_dual"),
        ("flydsl_quant_a6w4_act_dual_legs", "legs"),
        ("flydsl_quant_a6w4_act_dual_legs_merged", "legs_merged"),
        ("flydsl_quant_mxfp4_h16_dual", "dual"),
        ("flydsl_quant_mxfp4_h16_col", "w_col"),
        ("flydsl_quant_mxfp4_h16_dual_bias_dgelu", "dgelu"),
    ):
        wrap(h16, attr, name)
    wrap(t3_impl, "_mxfp4_gemm", "fp4_gemm")
    return counts


# ── drivers: one per op ──────────────────────────────────────────────────────────────────────────────────────


class MlpFp6A6W4:
    """``mlp_fp6`` under the A6W4 recipe: ``gelu_tanh(x @ w1.T + b1) @ w2.T``. Leaves: ``x, w1, b1, w2``."""

    names = ("out", "grad_x", "grad_w1", "grad_b1", "grad_w2")
    bias_grad = "grad_b1"
    weight_slots = (1, 3)  # the leaves that are weights: w1, w2

    @staticmethod
    def inputs(row: Row, seed: int = 0):
        m, k, f, h = row.shape
        torch.manual_seed(seed)
        x = torch.randn(m, k, device="cuda", dtype=BF16)
        w1 = torch.randn(f, k, device="cuda", dtype=BF16) * 0.05
        b1 = torch.randn(f, device="cuda", dtype=BF16) * 0.5 if row.bias else None
        w2 = torch.randn(h, f, device="cuda", dtype=BF16) * 0.05
        return (x, w1, b1, w2), torch.randn(m, h, device="cuda", dtype=BF16)

    @staticmethod
    def op(row: Row) -> Callable:
        return lambda x, w1, b1, w2: OPS["mlp_fp6"].mlp_fp6(x, w1, b1, w2, config=A6W4)

    @staticmethod
    def reference(row: Row, leaves, g):
        """The op's kernels in the op's order, composed by hand (the shape of the code before it was split into a kernel set
        and halves): both weights, then x, fc1 (the GELU-dual epilogue when the kernel says it can host the store, else the
        plain GEMM and the legs pack), fc2; then the dual pack of ``g``, fc2's two GEMMs, the dGELU pack, fc1's two GEMMs."""
        from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm
        from primus_turbo.flydsl.quantization import a6w4_quant
        from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

        x, w1, b1, w2 = leaves
        (m, k), f, h = x.shape, w1.shape[0], w2.shape[0]
        wq1, sb1 = a6w4_quant.quant_w_a6w4(w1)
        wq2, sb2 = a6w4_quant.quant_w_a6w4(w2)
        aq, sa, x_col, x_col_s = h16.flydsl_quant_a6w4_act_dual(x)
        if gemm.gelu_dual_eligible(m, f, k, 0):  # a_pack 0: x's row pack is K bytes wide
            pre = gemm.gemm_a6w4(aq, wq1, sa, sb1, f, k, b1, gelu=True, keep_preact=True, act_rounded=False)
            aq2, sa2, a_col, a_col_s = pre.__dict__.pop("a6w4_dual")
        else:
            y = gemm.gemm_a6w4(aq, wq1, sa, sb1, f, k, None)
            pre = y if b1 is None else y + b1
            aq2, sa2, a_col, a_col_s = h16.flydsl_quant_a6w4_act_dual_legs(
                (y,), (True,), None if b1 is None else (b1,)
            )
        out = gemm.gemm_a6w4(aq2, wq2, sa2, sb2, h, f, None)
        g_row, g_row_s, g_col, g_col_s = h16.flydsl_quant_mxfp4_h16_dual(g, FP4)
        w2_col, w2_col_s = h16.flydsl_quant_mxfp4_h16_col(w2, FP4)
        grad_act = t3_impl._mxfp4_gemm(g_row, g_row_s, w2_col, w2_col_s)
        grad_w2 = t3_impl._mxfp4_gemm(g_col, g_col_s, a_col.view(FP4), a_col_s.view(E8M0))
        r1, r1_s, c1, c1_s, grad_b1 = h16.flydsl_quant_mxfp4_h16_dual_bias_dgelu(grad_act, pre, FP4)
        w1_col, w1_col_s = h16.flydsl_quant_mxfp4_h16_col(w1, FP4)
        grad_x = t3_impl._mxfp4_gemm(r1, r1_s, w1_col, w1_col_s)
        grad_w1 = t3_impl._mxfp4_gemm(c1, c1_s, x_col.view(FP4), x_col_s.view(E8M0))
        return out, grad_x, grad_w1, (grad_b1 if b1 is not None else None), grad_w2

    @staticmethod
    def expected_counts(row: Row) -> Dict[str, int]:
        """Kernel calls of one eager forward + backward."""
        taken = bool(row.store)
        return dict(
            quant_w=2,
            act_dual=1,
            quant_act=0,
            gemm_epilogue=1 if taken else 0,
            epilogue_packs=1 if taken else 0,
            gemm_plain=1 if taken else 2,
            legs=0 if taken else 1,
            legs_merged=0,
            dual=1,
            w_col=2,
            dgelu=1,
            fp4_gemm=4,
        )

    @staticmethod
    def check_row(row: Row) -> None:
        """What a row declares about the kernels must be what the kernels say now: a changed tuning table is a loud failure."""
        from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm

        m, k, f, _ = row.shape
        assert gemm.gelu_dual_eligible(m, f, k, 0) is bool(row.store), (
            f"row {row.id}: the GELU-dual store is {'' if row.store else 'not '}expected here and the kernel "
            "says otherwise (the tuned-shape table changed: update the row, do not skip it)"
        )


class MlpProjFp6A6W4:
    """``mlp_proj_fp6`` under the A6W4 recipe, ``w_2=None``: ``cat([o, gelu_tanh(x @ w1.T + b1)], 1) @ w_o.T`` with
    ``w_o [H, Ko + F]`` (one GEMM over Ko + F). Leaves: ``x, w1, b1, o, w_o``."""

    names = ("out", "grad_x", "grad_w1", "grad_b1", "grad_o", "grad_w_o")
    bias_grad = "grad_b1"
    weight_slots = (1, 4)  # the leaves that are weights: w1, w_o

    @staticmethod
    def inputs(row: Row, seed: int = 0):
        m, k, f, ko, h = row.shape
        torch.manual_seed(seed)
        x = torch.randn(m, k, device="cuda", dtype=BF16)
        w1 = torch.randn(f, k, device="cuda", dtype=BF16) * 0.05
        b1 = torch.randn(f, device="cuda", dtype=BF16) * 0.5 if row.bias else None
        o = torch.randn(m, ko, device="cuda", dtype=BF16)
        w_o = torch.randn(h, ko + f, device="cuda", dtype=BF16) * 0.05
        return (x, w1, b1, o, w_o), torch.randn(m, h, device="cuda", dtype=BF16)

    @staticmethod
    def op(row: Row) -> Callable:
        return lambda x, w1, b1, o, w_o: OPS["mlp_proj_fp6"].mlp_proj_fp6(
            x, w1, b1, o, w_o, None, None, A6W4, merged_act_pack=row.merged
        )

    @staticmethod
    def reference(row: Row, leaves, g):
        """The op's kernels in the op's order, composed by hand: both weights, then x, fc1 (b1 in the GEMM's bias epilogue),
        the pack of ``[o | gelu_tanh(preact)]`` (one launch for both legs, or one per leg), the one projection GEMM; then
        the dual pack of ``g``, the one GEMM into ``[M, Ko + F]`` (``grad_o`` and the activation's gradient are column views
        of it), ``grad_w_o``, the dGELU pack, fc1's two GEMMs."""
        from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm
        from primus_turbo.flydsl.quantization import a6w4_quant
        from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

        x, w1, b1, o, w_o = leaves
        k, f = x.shape[1], w1.shape[0]
        h, kp = w_o.shape
        wq1, sb1 = a6w4_quant.quant_w_a6w4(w1)
        wqp, sbp = a6w4_quant.quant_w_a6w4(w_o)
        aq, sa, x_col, x_col_s = h16.flydsl_quant_a6w4_act_dual(x)
        pre = gemm.gemm_a6w4(aq, wq1, sa, sb1, f, k, b1)
        pack = (
            h16.flydsl_quant_a6w4_act_dual_legs_merged if row.merged else h16.flydsl_quant_a6w4_act_dual_legs
        )
        aq2, sa2, cat_col, cat_col_s = pack((o, pre), (False, True), None)
        out = gemm.gemm_a6w4(aq2, wqp, sa2, sbp, h, kp, None)
        g_row, g_row_s, g_col, g_col_s = h16.flydsl_quant_mxfp4_h16_dual(g, FP4)
        w_o_col, w_o_col_s = h16.flydsl_quant_mxfp4_h16_col(w_o, FP4)
        grad_cat = t3_impl._mxfp4_gemm(g_row, g_row_s, w_o_col, w_o_col_s)
        grad_w_o = t3_impl._mxfp4_gemm(g_col, g_col_s, cat_col.view(FP4), cat_col_s.view(E8M0))
        grad_o, grad_act = grad_cat[:, : kp - f], grad_cat[:, kp - f :]
        r1, r1_s, c1, c1_s, grad_b1 = h16.flydsl_quant_mxfp4_h16_dual_bias_dgelu(grad_act, pre, FP4)
        w1_col, w1_col_s = h16.flydsl_quant_mxfp4_h16_col(w1, FP4)
        grad_x = t3_impl._mxfp4_gemm(r1, r1_s, w1_col, w1_col_s)
        grad_w1 = t3_impl._mxfp4_gemm(c1, c1_s, x_col.view(FP4), x_col_s.view(E8M0))
        return out, grad_x, grad_w1, (grad_b1 if b1 is not None else None), grad_o, grad_w_o

    @staticmethod
    def expected_counts(row: Row) -> Dict[str, int]:
        """Kernel calls of one eager forward + backward: ONE legs pack (merged or per leg, never both), two plain GEMMs
        (fc1 with b1 in its epilogue, the projection), no GELU-dual GEMM."""
        return dict(
            quant_w=2,
            act_dual=1,
            quant_act=0,
            gemm_epilogue=0,
            epilogue_packs=0,
            gemm_plain=2,
            legs=0 if row.merged else 1,
            legs_merged=1 if row.merged else 0,
            dual=1,
            w_col=2,
            dgelu=1,
            fp4_gemm=4,
        )

    @staticmethod
    def check_row(row: Row) -> None:
        assert row.merged is not None, f"row {row.id}: mlp_proj_fp6 rows say whether the legs pack is merged"


DRIVERS = {("a6w4", "mlp_fp6"): MlpFp6A6W4, ("a6w4", "mlp_proj_fp6"): MlpProjFp6A6W4}


# ── runs and comparisons ─────────────────────────────────────────────────────────────────────────────────────


def run(call: Callable, leaves, g):
    """Forward and backward of ``call(*leaves)`` on fresh leaves: ``(out, *gradients)``, None for a leaf that is None."""
    fresh = [t.clone().requires_grad_() if t is not None else None for t in leaves]
    out = call(*fresh)
    out.backward(g)
    return (out.detach(), *(t.grad if t is not None else None for t in fresh))


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def assert_same(driver, got, want, what: str) -> None:
    """Every output byte for byte, but the bias gradient: it is None on both sides or within ``BIAS_GRAD_BOUND``."""
    assert len(got) == len(want) == len(driver.names)
    for name, a, b in zip(driver.names, got, want):
        if name == driver.bias_grad:
            assert (a is None) == (b is None), f"{what}: {name} present on one side only"
            if a is not None:
                assert rel_l2(a, b) <= BIAS_GRAD_BOUND, f"{what}: {name} rel L2 {rel_l2(a, b):.3e}"
        else:
            assert a is not None and b is not None, f"{what}: {name} missing"
            assert a.shape == b.shape and a.dtype == b.dtype, f"{what}: {name} shape or dtype"
            assert torch.equal(a, b), f"{what}: {name} differs from the reference composition"


@pytest.fixture(params=ROWS, ids=lambda row: row.id)
def row_and_driver(request):
    row = request.param
    driver = DRIVERS[(row.recipe, row.op)]
    driver.check_row(row)
    return row, driver


def test_the_op_is_bitwise_the_reference_composition(row_and_driver):
    row, driver = row_and_driver
    leaves, g = driver.inputs(row)
    got = run(driver.op(row), leaves, g)
    want = driver.reference(row, tuple(t.clone() if t is not None else None for t in leaves), g)
    assert_same(driver, got, want, row.id)


def test_compiled_equals_eager(row_and_driver):
    row, driver = row_and_driver
    leaves, g = driver.inputs(row)
    eager = run(driver.op(row), leaves, g)
    torch._dynamo.reset()
    try:
        compiled = run(torch.compile(driver.op(row), fullgraph=True), leaves, g)
    finally:
        torch._dynamo.reset()
    assert_same(driver, compiled, eager, row.id + " compiled vs eager")


def test_the_kernels_the_op_runs(row_and_driver, monkeypatch):
    row, driver = row_and_driver
    leaves, g = driver.inputs(row)
    counts = count_kernels(monkeypatch)
    run(driver.op(row), leaves, g)
    want = driver.expected_counts(row)
    assert {name: counts[name] for name in want} == want, f"{row.id}: kernel calls"
    assert set(counts) <= set(want), (
        f"{row.id}: kernels outside the row's list ran: {set(counts) - set(want)}"
    )


# ── rows on pre-quantized weights ────────────────────────────────────────────────────────────────────────────


def prequant_weight(w: torch.Tensor) -> torch.nn.Parameter:
    """``w`` as a pre-quantized A6W4 weight, a parameter: the planes a flat bucket's owner rank writes (one range)."""
    from tests.pytorch.ops.test_mxfp6_a6w4_planes import _weight_from_planes

    return torch.nn.Parameter(_weight_from_planes(w.detach(), [0, w.shape[0]]))


def prequant_params(driver, row: Row, leaves):
    """The call's arguments with every weight pre-quantized and the other leaves fresh leaves that require a gradient."""
    params = []
    for i, t in enumerate(leaves):
        if t is None:
            params.append(None)
        elif i in driver.weight_slots:
            params.append(prequant_weight(t))
        else:
            params.append(t.clone().requires_grad_())
    return params


def run_prequant(call: Callable, params, g):
    """Forward and backward of ``call(*params)``: ``(out, *gradients)`` of every parameter, in the order ``run`` returns them."""
    out = call(*params)
    out.backward(g)
    return (out.detach(), *(p.grad if p is not None else None for p in params))


@pytest.fixture(params=PREQUANT_ROWS, ids=lambda row: row.id)
def prequant_row_and_driver(request):
    row = request.param
    driver = DRIVERS[(row.recipe, row.op)]
    driver.check_row(row)
    return row, driver


def test_pre_quantized_weights_give_the_bytes_of_the_bf16_weights(prequant_row_and_driver):
    row, driver = prequant_row_and_driver
    leaves, g = driver.inputs(row)
    want = run(driver.op(row), leaves, g)
    got = run_prequant(driver.op(row), prequant_params(driver, row, leaves), g)
    assert_same(driver, got, want, row.id + " pre-quantized vs bf16 weights")
    for slot, grad in zip(driver.weight_slots, [got[1 + i] for i in driver.weight_slots]):
        assert type(grad) is torch.Tensor and grad.shape == leaves[slot].shape  # a plain bf16 weight gradient


def test_pre_quantized_compiled_equals_eager(prequant_row_and_driver):
    row, driver = prequant_row_and_driver
    leaves, g = driver.inputs(row)
    eager = run_prequant(driver.op(row), prequant_params(driver, row, leaves), g)
    torch._dynamo.reset()
    try:
        compiled = run_prequant(
            torch.compile(driver.op(row), fullgraph=True), prequant_params(driver, row, leaves), g
        )
    finally:
        torch._dynamo.reset()
    assert_same(driver, compiled, eager, row.id + " compiled vs eager")


def test_the_kernels_the_op_runs_on_pre_quantized_weights(prequant_row_and_driver, monkeypatch):
    row, driver = prequant_row_and_driver
    leaves, g = driver.inputs(row)
    params = prequant_params(driver, row, leaves)  # built before the kernels are counted
    counts = count_kernels(monkeypatch)
    run_prequant(driver.op(row), params, g)
    # the row's own list, but nothing packs a weight: the two forward packs and the two dgrad packs of the plain op
    want = dict(driver.expected_counts(row), quant_w=0, w_col=0)
    assert {name: counts[name] for name in want} == want, f"{row.id}: kernel calls"
    assert set(counts) <= set(want), (
        f"{row.id}: kernels outside the row's list ran: {set(counts) - set(want)}"
    )
