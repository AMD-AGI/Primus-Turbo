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

The A6W6 rows (the MXFP6 forward with the MXFP4 backward and the all-MXFP6 default, on the ops' ``triton_colsum`` and
``merged_act_pack`` options) are the same three checks against the A6W6 composition by hand: every output and gradient byte
for byte, fc1's bias gradient too (its column sums have a fixed order), except with ``triton_colsum`` (another order of the
same fp32 sums: within one bf16 place).

The joined A6W6 rows (``w_2=None``: the out-projection as ONE GEMM over Ko + F, ``A6W6KernelSet(merged_legs=True)``) have the
same three checks against their own composition by hand (one joined pack, one projection GEMM with K = Ko + F, one weight
gradient) and a fourth: finite, and within a bound of the split op (``w_2`` given) fed the two column blocks of the same
weight, since the joined op is not bitwise the split one (one fp32 accumulation over Ko + F rounded once, where the split
op rounds its two halves to bf16 and adds them).

A later stage adds rows (and, for a new op, one driver); it adds no per-stage GPU kit. The module skips as a whole off gfx950.
"""

import dataclasses
import importlib
from collections import Counter
from typing import Callable, Dict, Optional, Tuple

import pytest
import torch

import primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_impl as t3_impl
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import Float6QuantConfig, Format, ScalingGranularity
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    gemm_fp6_impl,
    mxfp6_linear_plan,
    mxfp6_pack_role,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6_PAIR_LAYOUTS,
    MXFP6Prologue,
    mxfp6_pair_pack_error,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
    quantize_mxfp6_joined_dual,
    quantize_mxfp6_pair_dual,
)

GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))
pytestmark = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")

BF16 = torch.bfloat16
FP4 = torch.float4_e2m1fn_x2
E8M0 = torch.float8_e8m0fnu
F4 = Format.E2M1_X2
A6W4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)
# the A6W6 plans: MXFP6 forward on tilescale GEMMs with the MXFP4 backward (the recipe), and the all-MXFP6 default
# (and the hybrid backend with the MXFP6 backward: tilescale layouts both ways, the joined packer's)
A6W6_CONFIGS = {
    "recipe": Float6QuantConfig(default_backend=BackendType.FLYDSL_HYBRID, dgrad_format=F4, wgrad_format=F4),
    "default": Float6QuantConfig(),
    "hybrid": Float6QuantConfig(default_backend=BackendType.FLYDSL_HYBRID),
}
GRAN = ScalingGranularity.MX_BLOCKWISE.value

# the modules, not the functions the package re-exports under the same names
OPS = {
    "mlp_fp6": importlib.import_module("primus_turbo.pytorch.ops.mlp_fp6"),
    "mlp_proj_fp6": importlib.import_module("primus_turbo.pytorch.ops.mlp_proj_fp6"),
}

# one bf16 place: what the f32 atomics of the dGELU pack move fc1's bias gradient by
BIAS_GRAD_BOUND = 2.0**-8
# joined vs split A6W6 (relative L2). The packs are the same bytes in both (every block is the same 32 elements), so the forward
# differs by the split op's bf16 roundings of its two halves and of their sum against the joined op's one: three roundings of
# at most 2^-9 each against one, 2^-7 is twice the expected 2^-8-ish and far below a misplaced K block (order 1). The
# gradients' GEMMs contract H or M with the same operands and differ at most by the tile order of another N (an fp32
# accumulation order, an ulp of a bf16 element now and then, and a flip of an MXFP4 code downstream of it).
JOINED_OUT_BOUND = 2.0**-7
JOINED_GRAD_BOUND = 2.0**-6


# ── rows ─────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class Row:
    recipe: str  # "a6w4" or "a6w6"
    op: str  # the public op: "mlp_fp6" or "mlp_proj_fp6"
    shape: Tuple[int, ...]  # mlp_fp6: (M, K, F, H); mlp_proj_fp6: (M, K, F, Ko, H), w_o is [H, Ko + F]
    bias: bool = True
    # mlp_fp6: fc1's GELU-dual store is taken at this shape (the kernel's own say)
    store: Optional[bool] = None
    # mlp_proj_fp6: merged_act_pack, the [o | activation] pack in one launch
    merged: Optional[bool] = None
    # A6W6: which of A6W6_CONFIGS the op plans with, and its triton_colsum option
    cfg: str = ""
    colsum: bool = False
    # A6W6 mlp_proj_fp6 with w_2=None: the out-projection as one GEMM over Ko + F (the joined consumer)
    joined: bool = False

    @property
    def id(self) -> str:
        parts = [self.recipe, self.op, "x".join(map(str, self.shape)), "bias" if self.bias else "nobias"]
        if self.merged is not None:
            parts.append("merged" if self.merged else "perleg")
        if self.joined:
            parts.append("joined")
        if self.cfg:
            parts.append(self.cfg)
        if self.colsum:
            parts.append("colsum")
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
    # A6W6 mlp_fp6: the double-block stream on the recipe's plans (and with the Triton column sum), a small shape on the
    # default plans without fc1's bias. mlp_proj_fp6 (w_2 given: the two column blocks of the out-projection): the
    # single block with the [o | activation] pack per leg and merged, and a small shape on the default plans
    Row("a6w6", "mlp_fp6", (8192, 3072, 12288, 3072), bias=True, cfg="recipe"),
    Row("a6w6", "mlp_fp6", (8192, 3072, 12288, 3072), bias=True, cfg="recipe", colsum=True),
    Row("a6w6", "mlp_fp6", (1024, 2048, 2048, 1024), bias=False, cfg="default"),
    Row("a6w6", "mlp_proj_fp6", (16384, 3072, 12288, 3072, 3072), bias=True, merged=False, cfg="recipe"),
    Row("a6w6", "mlp_proj_fp6", (16384, 3072, 12288, 3072, 3072), bias=True, merged=True, cfg="recipe"),
    Row(
        "a6w6",
        "mlp_proj_fp6",
        (16384, 3072, 12288, 3072, 3072),
        bias=True,
        merged=False,
        cfg="recipe",
        colsum=True,
    ),
    Row("a6w6", "mlp_proj_fp6", (1024, 1024, 2048, 1024, 1024), bias=True, merged=False, cfg="default"),
    # A6W6 mlp_proj_fp6, w_2=None (one [H, Ko + F] weight, one GEMM over K = 15360 at the single block): the recipe's pair layouts
    # (one pair-pack launch), with fc1's bias, without it and with the Triton column sum; and the hybrid backend with the
    # MXFP6 backward (tilescale both ways: the joined packer) at a small shape, with and without fc1's bias
    Row("a6w6", "mlp_proj_fp6", (16384, 3072, 12288, 3072, 3072), bias=True, cfg="recipe", joined=True),
    Row("a6w6", "mlp_proj_fp6", (16384, 3072, 12288, 3072, 3072), bias=False, cfg="recipe", joined=True),
    Row(
        "a6w6",
        "mlp_proj_fp6",
        (16384, 3072, 12288, 3072, 3072),
        bias=True,
        cfg="recipe",
        colsum=True,
        joined=True,
    ),
    Row("a6w6", "mlp_proj_fp6", (4096, 1024, 2048, 1024, 1024), bias=True, cfg="hybrid", joined=True),
    Row("a6w6", "mlp_proj_fp6", (4096, 1024, 2048, 1024, 1024), bias=False, cfg="hybrid", joined=True),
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


def count_a6w6_kernels(monkeypatch, row: Row) -> Counter:
    """Count the packers and GEMMs the A6W6 ops call, by name, in the modules that call them (the kernel set, and the op's own
    module for the pack of ``x``). A GEMM over the out-projection's whole width is counted apart (``gemm_joined``)."""
    counts: Counter = Counter()
    set_mod = importlib.import_module("primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set")
    proj_mod = importlib.import_module("primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_impl")
    joined_k = row.shape[3] + row.shape[2] if row.op == "mlp_proj_fp6" else None

    def wrap(module, attr: str, name: str):
        real = getattr(module, attr)

        def counted(*args, **kwargs):
            key = "pair_joined" if (name == "pair" and kwargs.get("joined")) else name
            counts[key] += 1
            if name == "gemm" and args[6] == joined_k:
                counts["gemm_joined"] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(module, attr, counted)

    for module in (set_mod, proj_mod):
        wrap(module, "quantize_mxfp6_dual", "dual")
        wrap(module, "quantize_mxfp6_row", "row")
    wrap(set_mod, "quantize_mxfp6_fused_dual", "fused")
    wrap(set_mod, "quantize_mxfp6_pair_dual", "pair")
    wrap(set_mod, "quantize_mxfp6_joined_dual", "joined_dual")
    wrap(set_mod, "gemm_fp6_impl", "gemm")
    return counts


def a6w6_plans(row: Row, device):
    """Each linear's ``(fwd, dgrad, wgrad)`` GEMM layouts, as the op plans them."""
    cfg = A6W6_CONFIGS[row.cfg]
    m = row.shape[0]
    # (N, K) of the linears; one list per op: a dict of both would index shape[4] of an mlp_fp6 row's 4-tuple
    if row.op == "mlp_fp6":  # shape (M, K, F, H)
        dims = [(row.shape[2], row.shape[1]), (row.shape[3], row.shape[2])]
    else:  # mlp_proj_fp6, shape (M, K, F, Ko, H)
        dims = [
            (row.shape[2], row.shape[1]),
            (row.shape[4], row.shape[2]),
            (row.shape[4], row.shape[3]),
        ]
    if row.joined:  # fc1 and the one projection over Ko + F
        dims = [(row.shape[2], row.shape[1]), (row.shape[4], row.shape[3] + row.shape[2])]
    return [
        tuple(mxfp6_linear_plan(m, n, k, trans_a=False, trans_b=True, config=cfg, device=device)[:3])
        for n, k in dims
    ]


# ── drivers: one per op ──────────────────────────────────────────────────────────────────────────────────────


class MlpFp6A6W4:
    """``mlp_fp6`` under the A6W4 recipe: ``gelu_tanh(x @ w1.T + b1) @ w2.T``. Leaves: ``x, w1, b1, w2``."""

    names = ("out", "grad_x", "grad_w1", "grad_b1", "grad_w2")
    bias_grad = "grad_b1"

    @staticmethod
    def bias_bound(row: Row) -> Optional[float]:
        return BIAS_GRAD_BOUND

    @staticmethod
    def counter(monkeypatch, row: Row) -> Counter:
        return count_kernels(monkeypatch)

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

    @staticmethod
    def bias_bound(row: Row) -> Optional[float]:
        return BIAS_GRAD_BOUND

    @staticmethod
    def counter(monkeypatch, row: Row) -> Counter:
        return count_kernels(monkeypatch)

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


class MlpFp6A6W6:
    """``mlp_fp6`` under the A6W6 recipe: ``gelu_tanh(x @ w1.T + b1) @ w2.T``. Leaves: ``x, w1, b1, w2``."""

    names = ("out", "grad_x", "grad_w1", "grad_b1", "grad_w2")
    bias_grad = "grad_b1"

    @staticmethod
    def bias_bound(row: Row) -> Optional[float]:
        return (
            BIAS_GRAD_BOUND if row.colsum else None
        )  # the packer's column sums have a fixed order; Triton's is another

    @staticmethod
    def counter(monkeypatch, row: Row) -> Counter:
        return count_a6w6_kernels(monkeypatch, row)

    inputs = MlpFp6A6W4.inputs

    @staticmethod
    def op(row: Row) -> Callable:
        cfg = A6W6_CONFIGS[row.cfg]
        return lambda x, w1, b1, w2: OPS["mlp_fp6"].mlp_fp6(
            x, w1, b1, w2, None, cfg, triton_colsum=row.colsum
        )

    @staticmethod
    def reference(row: Row, leaves, g):
        """The op's kernels in the op's order, composed by hand (the shape of the code before it was split into a kernel set and
        halves): x, both weights, fc1, the BIAS_GELU pack, fc2; then the dual pack of ``g``, fc2's two GEMMs, the dGELU pack,
        fc1's two GEMMs, the bias gradient's sum."""
        x, w1, b1, w2 = leaves
        (m, k), f, h = x.shape, w1.shape[0], w2.shape[0]
        (f1, d1, g1), (f2, d2, g2) = a6w6_plans(row, x.device)
        be = A6W6_CONFIGS[row.cfg].default_backend
        be = None if be is None else be.value
        role = mxfp6_pack_role

        def gem(a, a_s, b, b_s, mm, nn, kk, layout):
            return gemm_fp6_impl(
                a, a_s, b, b_s, mm, nn, kk, BF16, GRAN, None, layout=layout, default_backend=be
            )

        x_row, x_row_s, x_col, x_col_s = quantize_mxfp6_dual(x, role(f1, True), role(g1, False))
        w1_row, w1_row_s, w1_col, w1_col_s = quantize_mxfp6_dual(w1, role(f1, False), role(d1, False))
        w2_row, w2_row_s, w2_col, w2_col_s = quantize_mxfp6_dual(w2, role(f2, False), role(d2, False))
        y1 = gem(x_row, x_row_s, w1_row, w1_row_s, m, f, k, f1)
        a_row, a_row_s, a_col, a_col_s, _ = quantize_mxfp6_fused_dual(
            y1, None, b1, MXFP6Prologue.BIAS_GELU, False, role(f2, True), role(g2, False)
        )
        out = gem(a_row, a_row_s, w2_row, w2_row_s, m, h, f, f2)
        g2_row, g2_row_s, g2_col, g2_col_s = quantize_mxfp6_dual(g, role(d2, True), role(g2, True))
        grad_act = gem(g2_row, g2_row_s, w2_col, w2_col_s, m, f, h, d2)
        grad_w2 = gem(g2_col, g2_col_s, a_col, a_col_s, h, f, m, g2)
        g1_row, g1_row_s, g1_col, g1_col_s, parts = quantize_mxfp6_fused_dual(
            y1, grad_act, b1, MXFP6Prologue.BIAS_GELU_BACKWARD, b1 is not None, role(d1, True), role(g1, True)
        )
        grad_x = gem(g1_row, g1_row_s, w1_col, w1_col_s, m, k, f, d1)
        grad_w1 = gem(g1_col, g1_col_s, x_col, x_col_s, f, k, m, g1)
        return out, grad_x, grad_w1, (parts.sum(0).to(BF16) if b1 is not None else None), grad_w2

    @staticmethod
    def expected_counts(row: Row) -> Dict[str, int]:
        """Kernel calls of one eager forward + backward: the packs of x, both weights and ``g`` (one dual each), the two
        fused packs, six GEMMs."""
        return dict(dual=4, row=0, fused=2, pair=0, pair_joined=0, joined_dual=0, gemm=6, gemm_joined=0)

    @staticmethod
    def check_row(row: Row) -> None:
        assert row.cfg in A6W6_CONFIGS, f"row {row.id}: an A6W6 row names its plans"


class MlpProjFp6A6W6(MlpFp6A6W6):
    """``mlp_proj_fp6`` under the A6W6 recipe, ``w_2`` given: ``o @ w_o.T + gelu_tanh(x @ w1.T + b1) @ w_2.T`` (the two
    column blocks of the out-projection, two GEMMs summed). Leaves: ``x, w1, b1, o, w_o, w_2``."""

    names = ("out", "grad_x", "grad_w1", "grad_b1", "grad_o", "grad_w_o", "grad_w_2")

    @staticmethod
    def inputs(row: Row, seed: int = 0):
        m, k, f, ko, h = row.shape
        torch.manual_seed(seed)
        x = torch.randn(m, k, device="cuda", dtype=BF16)
        w1 = torch.randn(f, k, device="cuda", dtype=BF16) * 0.05
        b1 = torch.randn(f, device="cuda", dtype=BF16) * 0.5 if row.bias else None
        o = torch.randn(m, ko, device="cuda", dtype=BF16)
        w_o = torch.randn(h, ko, device="cuda", dtype=BF16) * 0.05
        w_2 = torch.randn(h, f, device="cuda", dtype=BF16) * 0.05
        return (x, w1, b1, o, w_o, w_2), torch.randn(m, h, device="cuda", dtype=BF16)

    @staticmethod
    def op(row: Row) -> Callable:
        cfg = A6W6_CONFIGS[row.cfg]
        return lambda x, w1, b1, o, w_o, w_2: OPS["mlp_proj_fp6"].mlp_proj_fp6(
            x, w1, b1, o, w_o, w_2, None, cfg, merged_act_pack=row.merged, triton_colsum=row.colsum
        )

    @staticmethod
    def reference(row: Row, leaves, g):
        """The op's kernels in the op's order, composed by hand: x (the caller's pack), both weights, ``o`` (not merged), ``w_o``,
        fc1, the BIAS_GELU pack (merged: the pair pack of ``o`` and the activation, after fc1), the two output GEMMs, summed;
        then the pack of ``g`` (once when fc2 and the attention half read it in the same layouts), fc2's two GEMMs, the
        attention half's two, the dGELU pack, fc1's two."""
        x, w1, b1, o, w_o, w_2 = leaves
        (m, k), f, h, ko = x.shape, w1.shape[0], w_2.shape[0], o.shape[1]
        (f1, d1, g1), (f2, d2, g2), (fp, dp, gp) = a6w6_plans(row, x.device)
        be = A6W6_CONFIGS[row.cfg].default_backend
        be = None if be is None else be.value
        role = mxfp6_pack_role

        def gem(a, a_s, b, b_s, mm, nn, kk, layout):
            return gemm_fp6_impl(
                a, a_s, b, b_s, mm, nn, kk, BF16, GRAN, None, layout=layout, default_backend=be
            )

        x_row, x_row_s, x_col, x_col_s = quantize_mxfp6_dual(x, role(f1, True), role(g1, False))
        w1_row, w1_row_s, w1_col, w1_col_s = quantize_mxfp6_dual(w1, role(f1, False), role(d1, False))
        w2_row, w2_row_s, w2_col, w2_col_s = quantize_mxfp6_dual(w_2, role(f2, False), role(d2, False))
        if not row.merged:
            o_row, o_row_s, o_col, o_col_s = quantize_mxfp6_dual(o, role(fp, True), role(gp, False))
        wo_row, wo_row_s, wo_col, wo_col_s = quantize_mxfp6_dual(w_o, role(fp, False), role(dp, False))
        y1 = gem(x_row, x_row_s, w1_row, w1_row_s, m, f, k, f1)
        if row.merged:
            o_row, o_row_s, o_col, o_col_s, a_row, a_row_s, a_col, a_col_s = quantize_mxfp6_pair_dual(
                o, y1, b1, role(f2, True), role(g2, False)
            )
        else:
            a_row, a_row_s, a_col, a_col_s, _ = quantize_mxfp6_fused_dual(
                y1, None, b1, MXFP6Prologue.BIAS_GELU, False, role(f2, True), role(g2, False)
            )
        out = gem(a_row, a_row_s, w2_row, w2_row_s, m, h, f, f2) + gem(
            o_row, o_row_s, wo_row, wo_row_s, m, h, ko, fp
        )
        g2_row, g2_row_s, g2_col, g2_col_s = quantize_mxfp6_dual(g, role(d2, True), role(g2, True))
        if (role(dp, True), role(gp, True)) == (role(d2, True), role(g2, True)):
            gp_row, gp_row_s, gp_col, gp_col_s = g2_row, g2_row_s, g2_col, g2_col_s
        else:
            gp_row, gp_row_s, gp_col, gp_col_s = quantize_mxfp6_dual(g, role(dp, True), role(gp, True))
        grad_act = gem(g2_row, g2_row_s, w2_col, w2_col_s, m, f, h, d2)
        grad_w2 = gem(g2_col, g2_col_s, a_col, a_col_s, h, f, m, g2)
        grad_o = gem(gp_row, gp_row_s, wo_col, wo_col_s, m, ko, h, dp)
        grad_wo = gem(gp_col, gp_col_s, o_col, o_col_s, h, ko, m, gp)
        g1_row, g1_row_s, g1_col, g1_col_s, parts = quantize_mxfp6_fused_dual(
            y1, grad_act, b1, MXFP6Prologue.BIAS_GELU_BACKWARD, b1 is not None, role(d1, True), role(g1, True)
        )
        grad_x = gem(g1_row, g1_row_s, w1_col, w1_col_s, m, k, f, d1)
        grad_w1 = gem(g1_col, g1_col_s, x_col, x_col_s, f, k, m, g1)
        return (
            out,
            grad_x,
            grad_w1,
            (parts.sum(0).to(BF16) if b1 is not None else None),
            grad_o,
            grad_wo,
            grad_w2,
        )

    @staticmethod
    def expected_counts(row: Row) -> Dict[str, int]:
        """Kernel calls of one eager forward + backward: the packs of x, w1, w_2, w_o, ``o`` (not when merged: the pair pack)
        and ``g`` (twice when fc2 and the attention half read it in different layouts), the fused pack of the dGELU (and the
        activation's, not when merged), nine GEMMs."""
        _, (_, d2, g2), (_, dp, gp) = a6w6_plans(row, torch.device("cuda"))
        role = mxfp6_pack_role
        shared = (role(dp, True), role(gp, True)) == (role(d2, True), role(g2, True))
        merged = bool(row.merged)
        return dict(
            dual=4 + (0 if merged else 1) + (1 if shared else 2),
            row=0,
            fused=1 if merged else 2,
            pair=int(merged),
            pair_joined=0,
            joined_dual=0,
            gemm=9,
            gemm_joined=0,
        )

    @staticmethod
    def check_row(row: Row) -> None:
        MlpFp6A6W6.check_row(row)
        assert row.merged is not None, f"row {row.id}: mlp_proj_fp6 rows say whether the legs pack is merged"


class MlpProjFp6A6W6Joined(MlpProjFp6A6W6):
    """``mlp_proj_fp6`` under the A6W6 recipe, ``w_2=None``: ``cat([o, gelu_tanh(x @ w1.T + b1)], 1) @ w_o.T`` with ``w_o`` the
    whole ``[H, Ko + F]`` weight, one GEMM over Ko + F. Leaves: ``x, w1, b1, o, w_o``."""

    names = ("out", "grad_x", "grad_w1", "grad_b1", "grad_o", "grad_w_o")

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
        cfg = A6W6_CONFIGS[row.cfg]
        return lambda x, w1, b1, o, w_o: OPS["mlp_proj_fp6"].mlp_proj_fp6(
            x, w1, b1, o, w_o, None, None, cfg, triton_colsum=row.colsum
        )

    @staticmethod
    def pair_packed(row: Row) -> bool:
        """Whether the joined pack is the pair packer's one launch (the projection reads its activation in the pair layouts and
        the packer's shape contract holds), else the joined packer's."""
        m, _, f, ko, _ = row.shape
        _, (fp, _, gp) = a6w6_plans(row, torch.device("cuda"))
        role = mxfp6_pack_role
        return (role(fp, True), role(gp, False)) == MXFP6_PAIR_LAYOUTS and mxfp6_pair_pack_error(
            m, ko, f, joined=True
        ) is None

    @staticmethod
    def reference(row: Row, leaves, g):
        """The op's kernels in the op's order, composed by hand: x (the caller's pack), w1 and the whole ``w_o`` (one dual pack
        each), fc1, the one pack of ``[o | gelu(y1 + b1)]`` (the pair packer's joined form, or the joined packer), ONE GEMM over
        Ko + F; then the pack of ``g``, ONE input-gradient GEMM whose columns are ``[grad_o | grad_act]``, the weight-gradient
        GEMM, the dGELU pack of the ``grad_act`` columns read in place, fc1's two."""
        x, w1, b1, o, w_o = leaves
        (m, k), f, h, ko = x.shape, w1.shape[0], w_o.shape[0], o.shape[1]
        (f1, d1, g1), (fp, dp, gp) = a6w6_plans(row, x.device)
        be = A6W6_CONFIGS[row.cfg].default_backend
        be = None if be is None else be.value
        role = mxfp6_pack_role

        def gem(a, a_s, b, b_s, mm, nn, kk, layout):
            return gemm_fp6_impl(
                a, a_s, b, b_s, mm, nn, kk, BF16, GRAN, None, layout=layout, default_backend=be
            )

        x_row, x_row_s, x_col, x_col_s = quantize_mxfp6_dual(x, role(f1, True), role(g1, False))
        w1_row, w1_row_s, w1_col, w1_col_s = quantize_mxfp6_dual(w1, role(f1, False), role(d1, False))
        wo_row, wo_row_s, wo_col, wo_col_s = quantize_mxfp6_dual(w_o, role(fp, False), role(dp, False))
        y1 = gem(x_row, x_row_s, w1_row, w1_row_s, m, f, k, f1)
        if MlpProjFp6A6W6Joined.pair_packed(row):
            c_row, c_row_s, c_col, c_col_s = quantize_mxfp6_pair_dual(
                o, y1, b1, role(fp, True), role(gp, False), joined=True
            )
        else:
            c_row, c_row_s, c_col, c_col_s, _ = quantize_mxfp6_joined_dual(
                o, y1, None, b1, MXFP6Prologue.BIAS_GELU, False, role(fp, True), role(gp, False)
            )
        out = gem(c_row, c_row_s, wo_row, wo_row_s, m, h, ko + f, fp)
        g_row, g_row_s, g_col, g_col_s = quantize_mxfp6_dual(g, role(dp, True), role(gp, True))
        grad_cat = gem(g_row, g_row_s, wo_col, wo_col_s, m, ko + f, h, dp)
        grad_wo = gem(g_col, g_col_s, c_col, c_col_s, h, ko + f, m, gp)
        grad_o, grad_act = grad_cat[:, :ko], grad_cat[:, ko:]
        g1_row, g1_row_s, g1_col, g1_col_s, parts = quantize_mxfp6_fused_dual(
            y1, grad_act, b1, MXFP6Prologue.BIAS_GELU_BACKWARD, b1 is not None, role(d1, True), role(g1, True)
        )
        grad_x = gem(g1_row, g1_row_s, w1_col, w1_col_s, m, k, f, d1)
        grad_w1 = gem(g1_col, g1_col_s, x_col, x_col_s, f, k, m, g1)
        return out, grad_x, grad_w1, (parts.sum(0).to(BF16) if b1 is not None else None), grad_o, grad_wo

    @staticmethod
    def expected_counts(row: Row) -> Dict[str, int]:
        """Kernel calls of one eager forward + backward: the packs of x, w1, w_o and ``g`` (one dual each), ONE joined pack of
        ``[o | activation]`` (one pair-packer launch, or the joined packer's) and no pack of ``o`` or of the activation of their
        own, the dGELU pack, six GEMMs of which one has K = Ko + F (the projection's forward)."""
        pair = MlpProjFp6A6W6Joined.pair_packed(row)
        return dict(
            dual=4,
            row=0,
            fused=1,
            pair=0,
            pair_joined=int(pair),
            joined_dual=int(not pair),
            gemm=6,
            gemm_joined=1,
        )

    @staticmethod
    def check_row(row: Row) -> None:
        MlpFp6A6W6.check_row(row)
        assert row.merged is None, (
            f"row {row.id}: a joined row packs [o | activation] once; merged_act_pack has no say"
        )

    @staticmethod
    def split_run(row: Row, leaves, g):
        """The split op (``w_2`` given, the two column blocks of ``w_o``) on the same operands: ``(out, grad_x, grad_w1, grad_b1,
        grad_o, grad_w_o)`` with the weight gradient's two blocks joined side by side, as the joined op returns it."""
        cfg = A6W6_CONFIGS[row.cfg]
        x, w1, b1, o, w_o = leaves
        ko = o.shape[1]
        blocks = (x, w1, b1, o, w_o[:, :ko].contiguous(), w_o[:, ko:].contiguous())
        out, grad_x, grad_w1, grad_b1, grad_o, grad_wo, grad_w2 = run(
            lambda x, w1, b1, o, wo, w2: OPS["mlp_proj_fp6"].mlp_proj_fp6(
                x, w1, b1, o, wo, w2, None, cfg, triton_colsum=row.colsum
            ),
            blocks,
            g,
        )
        return out, grad_x, grad_w1, grad_b1, grad_o, torch.cat([grad_wo, grad_w2], dim=1)


DRIVERS = {
    ("a6w4", "mlp_fp6"): MlpFp6A6W4,
    ("a6w4", "mlp_proj_fp6"): MlpProjFp6A6W4,
    ("a6w6", "mlp_fp6"): MlpFp6A6W6,
    ("a6w6", "mlp_proj_fp6"): MlpProjFp6A6W6,
    ("a6w6", "mlp_proj_fp6_joined"): MlpProjFp6A6W6Joined,
}


def driver_of(row: Row):
    return DRIVERS[(row.recipe, row.op + ("_joined" if row.joined else ""))]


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


def assert_same(driver, row: Row, got, want, what: str) -> None:
    """Every output byte for byte, but the bias gradient where the row says its sum is another order: it is None on both sides or
    within the row's bound."""
    assert len(got) == len(want) == len(driver.names)
    bound = driver.bias_bound(row)
    for name, a, b in zip(driver.names, got, want):
        if a is None or b is None:
            assert a is None and b is None, f"{what}: {name} present on one side only"
        elif name == driver.bias_grad and bound is not None:
            assert rel_l2(a, b) <= bound, f"{what}: {name} rel L2 {rel_l2(a, b):.3e}"
        else:
            assert a.shape == b.shape and a.dtype == b.dtype, f"{what}: {name} shape or dtype"
            assert torch.equal(a, b), f"{what}: {name} differs from the reference composition"


@pytest.fixture(params=ROWS, ids=lambda row: row.id)
def row_and_driver(request):
    row = request.param
    driver = driver_of(row)
    driver.check_row(row)
    return row, driver


def test_the_op_is_bitwise_the_reference_composition(row_and_driver):
    row, driver = row_and_driver
    leaves, g = driver.inputs(row)
    got = run(driver.op(row), leaves, g)
    want = driver.reference(row, tuple(t.clone() if t is not None else None for t in leaves), g)
    assert_same(driver, row, got, want, row.id)


def test_compiled_equals_eager(row_and_driver):
    row, driver = row_and_driver
    leaves, g = driver.inputs(row)
    eager = run(driver.op(row), leaves, g)
    torch._dynamo.reset()
    try:
        compiled = run(torch.compile(driver.op(row), fullgraph=True), leaves, g)
    finally:
        torch._dynamo.reset()
    assert_same(driver, row, compiled, eager, row.id + " compiled vs eager")


def test_the_kernels_the_op_runs(row_and_driver, monkeypatch):
    row, driver = row_and_driver
    leaves, g = driver.inputs(row)
    counts = driver.counter(monkeypatch, row)
    run(driver.op(row), leaves, g)
    want = driver.expected_counts(row)
    assert {name: counts[name] for name in want} == want, f"{row.id}: kernel calls"
    assert set(counts) <= set(want), (
        f"{row.id}: kernels outside the row's list ran: {set(counts) - set(want)}"
    )


@pytest.mark.parametrize("row", [r for r in ROWS if r.joined], ids=lambda row: row.id)
def test_the_joined_op_is_finite_and_within_a_bound_of_the_split_op(row):
    """The one A6W6 option that changes numerics: the out-projection as one GEMM over Ko + F. Every output and gradient is
    finite and within the bound of the split op on the same operands (bounds and reasons at ``JOINED_OUT_BOUND``)."""
    driver = driver_of(row)
    driver.check_row(row)
    leaves, g = driver.inputs(row)
    got = run(driver.op(row), leaves, g)
    split = driver.split_run(row, leaves, g)
    assert len(got) == len(split) == len(driver.names)
    for name, a, b in zip(driver.names, got, split):
        if a is None or b is None:
            assert a is None and b is None, f"{row.id}: {name} present on one side only"
            continue
        assert a.shape == b.shape and a.dtype == b.dtype, f"{row.id}: {name} shape or dtype"
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"{row.id}: {name} not finite"
        bound = JOINED_OUT_BOUND if name == "out" else JOINED_GRAD_BOUND
        assert rel_l2(a, b) <= bound, (
            f"{row.id}: {name} rel L2 {rel_l2(a, b):.3e} against the split op (bound {bound:.1e})"
        )
