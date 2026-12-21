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

An A6W4 row may carry ``prequant_kind``: its weights are then pre-quantized A6W4 weights (``MXFP6A6W4PrequantizedWeight``, built from the
range-closed planes of a flat bucket, one range per weight), the packs being the bytes ``quant_w_a6w4`` and ``flydsl_quant_mxfp4_h16_col`` write
for the bf16 weight. Such a row is
checked three ways as well, against the same row on the bf16 weights:

* **bitwise the bf16 weights' result**: ``out`` and every gradient but fc1's bias gradient, byte for byte;
* **compiled == eager** with the weights as parameters;
* **kernel-call counts**: the row's own list with no weight pack (``quant_w`` and ``w_col`` are zero).

A later stage adds rows (and, for a new op, one driver); it adds no per-stage GPU kit. The module skips as a whole off gfx950.

``linear_act_fp6`` feeding ``mlp_proj_fp6`` (the fused first linear of a single block with its activation pending) is one
driver, ``linear_act_mlp_proj``: its reference is the composition of the same kernels by hand in the order of a transformer
single block's fused first linear (one activation dual pack, ONE GEMM over all N with the bias in its epilogue, the pack of
``[o | gelu_tanh(pre)]``, ONE GEMM over Ko + F; the backward's two-source dGELU pack, ONE dgrad over all N), over the packs
of the ONE weight ``linear1`` ``[N, K]`` (the QKV rows, then the MLP's input rows). Its A6W4 rows take the activation's ``[F]``
bias (the head's columns get zeros); their counts say how many pack launches that takes and that no
weight or pack is concatenated (``cat_w``, ``cat_packs``).

The same op under the A6W6 recipe is a second driver, ``LinearActMlpProjA6W6``: ``linear_act_fp6`` (the A6W6 branch: ONE
dual pack of ``x``, ONE GEMM over N = NQ + F with no bias epilogue, returning the head and a ``PendingActivation`` that carries
the activation's bias) feeding ``mlp_proj_fp6``'s pending-activation consumer (ONE joined pack of ``[o | gelu_tanh(pre + b1)]``
read in place, ONE GEMM over Ko + F); the backward packs ``[grad_head | dgelu(grad_act)]`` once (two sources, one joined
pack), runs ONE dgrad over N and ONE wgrad. Its reference is the composition of the same kernels by hand, bitwise, for a bf16
weight or a pre-quantized one, and for the gradients that are returned or stored into / added onto the weight's ``main_grad``,
the ``[N, K]`` view of one flat buffer (``flat_views``); and a fourth check, finite and within a
bound of today's composition (the head as its own ``gemm_fp6``, the activation and the projection as the unsplit
``mlp_proj_fp6``), since one dgrad over N rounds once where the two of today's round twice and are added.
"""

import dataclasses
import functools
import importlib
from collections import Counter
from typing import Callable, Dict, Optional, Tuple

import pytest
import torch
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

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
from tests.pytorch.ops.main_grad_helpers import (
    flat_views,
    fresh_ownership,
    outside_views_untouched,
    records,
    slice_of,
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
    "linear_act_fp6": importlib.import_module("primus_turbo.pytorch.ops.linear_act_fp6"),
    "gemm_fp6": importlib.import_module("primus_turbo.pytorch.ops.gemm_fp6"),
}

# one bf16 place: what the f32 atomics of the dGELU pack move fc1's bias gradient by
BIAS_GRAD_BOUND = 2.0**-8
# joined vs split A6W6 (relative L2). The packs are the same bytes in both (every block is the same 32 elements), so the forward
# differs by the split op's bf16 roundings of its two halves and of their sum against the joined op's one: three roundings of
# at most 2^-9 each against one, 2^-7 is twice the expected 2^-8-ish and far below a misplaced K block (order 1). The
# gradients' GEMMs contract H or M with the same operands and differ at most by the tile order of another N (an fp32
# accumulation order, an ulp of a bf16 element now and then, and a flip of an MXFP4 code downstream of it). The fused first
# linear's weight gradient is measured bitwise the separate linears' on the rows of ``SPLIT_FIRST_ROWS`` (a wgrad GEMM over
# N = NQ + F against NQ and F), pinned by ``test_the_weight_gradient_rows_are_bitwise_the_separate_linears``.
JOINED_OUT_BOUND = 2.0**-7
JOINED_GRAD_BOUND = 2.0**-6


# ── rows ─────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class Row:
    recipe: str  # "a6w4" or "a6w6"
    op: str  # the public op: "mlp_fp6", "mlp_proj_fp6" or "linear_act_mlp_proj" (linear_act_fp6 into mlp_proj_fp6)
    # mlp_fp6: (M, K, F, H); mlp_proj_fp6: (M, K, F, Ko, H), w_o is [H, Ko + F];
    # linear_act_mlp_proj: (M, K, NQ, F, Ko, H), the ONE weight [NQ + F, K], NQ = 3 Ko, w_o [H, Ko + F]
    shape: Tuple[int, ...]
    bias: bool = True
    # mlp_fp6: fc1's GELU-dual store is taken at this shape (the kernel's own say)
    store: Optional[bool] = None
    # mlp_proj_fp6, linear_act_mlp_proj: merged_act_pack, the [o | activation] pack in one launch
    merged: Optional[bool] = None
    # A6W6: which of A6W6_CONFIGS the op plans with, and its triton_colsum option
    cfg: str = ""
    colsum: bool = False
    # A6W6 mlp_proj_fp6 with w_2=None: the out-projection as one GEMM over Ko + F (the joined consumer)
    joined: bool = False
    # A6W6 linear_act_mlp_proj: the weight's gradient goes to its ``main_grad``, the ``[N, K]`` view of one flat buffer
    # (the Megatron pattern): "store" (beta = 0, over NaN: a missed element shows) or "add" (onto a prior); "" returns it
    main_grad: str = ""
    # A6W6 linear_act_mlp_proj with main_grad "store": the activation's bias gradient is returned through autograd
    # (``bgrad_into_main_grad=False``, what Primus's ``flat_fused_wgrad`` passes on zero1_flat) and not stored to a ``main_grad`` view
    # of its own: the flat buffer then holds the weight's and ``w_o``'s views only
    bias_returned: bool = False
    # A6W6 linear_act_mlp_proj: the first linear's weight is a pre-quantized weight (the packs of a gather) and w_o
    # one too: no bf16 weight is packed (they need ``main_grad``: the gradients have nowhere else to go)
    prequant: bool = False
    # A6W6 linear_act_mlp_proj: the head's gradient reaches the producer's backward as a column view of a buffer of the producer's row
    # width N (row stride N), as the q/k/v gradient of ``dit_qk_norm_rope_backward_op`` does: the op reads it in place, and under
    # torch.compile nothing copies it first (the producer's backward must not read a gradient's strides: Dynamo then adds a
    # ``.contiguous()`` to every gradient)
    head_grad_strided: bool = False
    # A6W4 rows on pre-quantized weights ("planes": one range each); None: bf16 weights
    prequant_kind: Optional[str] = None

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
        if self.prequant:
            parts.append("prequant")
        if self.bias_returned:
            parts.append("bias_returned")
        if self.head_grad_strided:
            parts.append("head_grad_strided")
        if self.main_grad:
            parts.append("main_grad_" + self.main_grad)
        if self.prequant_kind is not None:
            parts.append(self.prequant_kind)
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
    # linear_act_fp6 -> mlp_proj_fp6: the whole single block, QKV and MLP-up as ONE weight (N = 21504), one GEMM
    # over N, the projection one GEMM over K = 15360; with the activation's bias, and without a bias with the legs pack one
    # launch per leg
    Row("a6w4", "linear_act_mlp_proj", (16384, 3072, 9216, 12288, 3072, 3072), bias=True, merged=True),
    Row("a6w4", "linear_act_mlp_proj", (16384, 3072, 9216, 12288, 3072, 3072), bias=False, merged=False),
    # the same block under the A6W6 recipe (cfg "recipe": MXFP6 forward, MXFP4 dgrad / wgrad): the consumer is the joined one
    # (no merged_act_pack choice), the gradient pack is ONE two-source joined pack. Returned gradients with fc1's bias and without it;
    # then main_grad (the one weight's main_grad is its [N, K] view of the flat buffer, one wgrad GEMM over it): a store and an add
    # onto a prior, and one pre-quantized weight and a pre-quantized w_o with a store; and a small shape on the hybrid backend with the MXFP6 backward
    # (tilescale both ways: the joined packer's two launches for the forward pack too)
    Row("a6w6", "linear_act_mlp_proj", (16384, 3072, 9216, 12288, 3072, 3072), bias=True, cfg="recipe"),
    Row("a6w6", "linear_act_mlp_proj", (16384, 3072, 9216, 12288, 3072, 3072), bias=False, cfg="recipe"),
    Row(
        "a6w6",
        "linear_act_mlp_proj",
        (16384, 3072, 9216, 12288, 3072, 3072),
        bias=True,
        cfg="recipe",
        main_grad="store",
    ),
    Row(
        "a6w6",
        "linear_act_mlp_proj",
        (16384, 3072, 9216, 12288, 3072, 3072),
        bias=True,
        cfg="recipe",
        main_grad="add",
    ),
    # the zero1_flat case without the gather: the bf16 weight (one parameter over a flat parameter buffer), its
    # ``main_grad`` its view of one flat bf16 gradient buffer, the activation's bias gradient returned; compiled == eager bitwise
    # on the flat buffer
    Row(
        "a6w6",
        "linear_act_mlp_proj",
        (16384, 3072, 9216, 12288, 3072, 3072),
        bias=True,
        cfg="recipe",
        main_grad="store",
        bias_returned=True,
    ),
    # the head's gradient as a strided view (row stride N = NQ + F, what the attention's backward returns: the qk-norm-RoPE gradient is
    # allocated with the strides of its input, a column view of the producer's output): returned gradients and the zero1_flat case; the op
    # reads it in place and the compiled block copies nothing first (bitwise the reference composition, which packs a contiguous one)
    Row(
        "a6w6",
        "linear_act_mlp_proj",
        (16384, 3072, 9216, 12288, 3072, 3072),
        bias=True,
        cfg="recipe",
        head_grad_strided=True,
    ),
    Row(
        "a6w6",
        "linear_act_mlp_proj",
        (16384, 3072, 9216, 12288, 3072, 3072),
        bias=True,
        cfg="recipe",
        main_grad="store",
        bias_returned=True,
        head_grad_strided=True,
    ),
    Row(
        "a6w6",
        "linear_act_mlp_proj",
        (16384, 3072, 9216, 12288, 3072, 3072),
        bias=True,
        cfg="recipe",
        prequant=True,
        main_grad="store",
    ),
    Row(
        "a6w6",
        "linear_act_mlp_proj",
        (4096, 1024, 3072, 2048, 1024, 1024),
        bias=True,
        cfg="hybrid",
    ),
)

# the same ops on pre-quantized weights: a double-block stream and a single block of FLUX.1, the store-declined shape, and the
# single block with the per-leg legs pack
PREQUANT_ROWS = (
    Row("a6w4", "mlp_fp6", (8192, 3072, 12288, 3072), bias=True, store=True, prequant_kind="planes"),
    Row("a6w4", "mlp_fp6", (1024, 2048, 2048, 1024), bias=True, store=False, prequant_kind="planes"),
    Row(
        "a6w4",
        "mlp_proj_fp6",
        (16384, 3072, 12288, 3072, 3072),
        bias=True,
        merged=True,
        prequant_kind="planes",
    ),
    Row(
        "a6w4",
        "mlp_proj_fp6",
        (16384, 3072, 12288, 3072, 3072),
        bias=False,
        merged=False,
        prequant_kind="planes",
    ),
    # linear_act_fp6 -> mlp_proj_fp6 (the single block's fused first linear): the ONE weight [N, K] in one range, with the activation's
    # bias and the merged pack, and without a bias and with the legs pack per leg
    Row(
        "a6w4",
        "linear_act_mlp_proj",
        (16384, 3072, 9216, 12288, 3072, 3072),
        bias=True,
        merged=True,
        prequant_kind="planes",
    ),
    Row(
        "a6w4",
        "linear_act_mlp_proj",
        (16384, 3072, 9216, 12288, 3072, 3072),
        bias=False,
        merged=False,
        prequant_kind="planes",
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
        ("flydsl_quant_mxfp4_h16_dual_bias_legs_dgelu", "legs_dgelu"),
    ):
        wrap(h16, attr, name)
    wrap(t3_impl, "_mxfp4_gemm", "fp4_gemm")

    # concatenations that join weights or their packs: bf16 2D along dim 0 (a weight), uint8 2D along dim 1 (column packs)
    real_cat = torch.cat

    def counted_cat(tensors, dim=0, **kwargs):
        parts = list(tensors)
        if parts and all(t.ndim == 2 for t in parts):
            if parts[0].dtype == BF16 and dim == 0:
                counts["cat_w"] += 1
            elif parts[0].dtype == torch.uint8 and dim == 1:
                counts["cat_packs"] += 1
        return real_cat(parts, dim, **kwargs)

    monkeypatch.setattr(torch, "cat", counted_cat)
    return counts


def count_a6w6_kernels(monkeypatch, row: Row) -> Counter:
    """Count the packers and GEMMs the A6W6 ops call, by name, in the modules that call them (the kernel set, and the op's own
    module for the pack of ``x``). A GEMM over the out-projection's whole width is counted apart (``gemm_joined``)."""
    counts: Counter = Counter()
    set_mod = importlib.import_module("primus_turbo.pytorch.kernels.gemm.fp6_a6w6_kernel_set")
    proj_mod = importlib.import_module("primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_impl")
    fused_first = (
        row.op == "linear_act_mlp_proj"
    )  # (M, K, NQ, F, Ko, H): the first linear is one GEMM over N = NQ + F
    joined_k = row.shape[3] + row.shape[2] if row.op == "mlp_proj_fp6" else None
    if fused_first:
        joined_k, n_all = row.shape[4] + row.shape[3], row.shape[2] + row.shape[3]

    def wrap(module, attr: str, name: str):
        real = getattr(module, attr)

        def counted(*args, **kwargs):
            key = "pair_joined" if (name == "pair" and kwargs.get("joined")) else name
            counts[key] += 1
            if name == "gemm" and args[6] == joined_k:
                counts["gemm_joined"] += 1
            if fused_first and name == "gemm" and len(args) > 6:  # (a, a_s, b, b_s, m, n, k, ...)
                for at, shape_key in ((5, "gemm_over_n"), (6, "gemm_contract_n"), (4, "gemm_rows_n")):
                    if args[at] == n_all:
                        counts[shape_key] += 1
            if (
                fused_first and name == "gemm_out" and len(args) > 5 and args[5] == n_all
            ):  # (.., into, n, k, m, ..)
                counts["gemm_out_rows_n"] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(module, attr, counted)

    for module in (set_mod, proj_mod):
        wrap(module, "quantize_mxfp6_dual", "dual")
        wrap(module, "quantize_mxfp6_row", "row")
    wrap(set_mod, "quantize_mxfp6_fused_dual", "fused")
    wrap(set_mod, "quantize_mxfp6_pair_dual", "pair")
    wrap(set_mod, "quantize_mxfp6_joined_dual", "joined_dual")
    wrap(set_mod, "gemm_fp6_impl", "gemm")
    wrap(set_mod, "gemm_fp6_out_impl", "gemm_out")  # a wgrad stored into main_grad
    return counts


def a6w6_plans(row: Row, device):
    """Each linear's ``(fwd, dgrad, wgrad)`` GEMM layouts, as the op plans them."""
    cfg = A6W6_CONFIGS[row.cfg]
    m = row.shape[0]
    # (N, K) of the linears; one list per op: a dict of all would index shape[4] of an mlp_fp6 row's 4-tuple
    if row.op == "linear_act_mlp_proj":  # the first linear over N = NQ + F, the one projection over Ko + F
        m_, k_, nq, f_, ko, h_ = row.shape
        dims = [(nq + f_, k_), (h_, ko + f_)]
    elif row.joined:  # fc1 and the one projection over Ko + F
        dims = [(row.shape[2], row.shape[1]), (row.shape[4], row.shape[3] + row.shape[2])]
    elif row.op == "mlp_fp6":  # shape (M, K, F, H)
        dims = [(row.shape[2], row.shape[1]), (row.shape[3], row.shape[2])]
    else:  # mlp_proj_fp6, shape (M, K, F, Ko, H)
        dims = [
            (row.shape[2], row.shape[1]),
            (row.shape[4], row.shape[2]),
            (row.shape[4], row.shape[3]),
        ]
    return [
        tuple(mxfp6_linear_plan(m, n, k, trans_a=False, trans_b=True, config=cfg, device=device)[:3])
        for n, k in dims
    ]


# ── drivers: one per op ──────────────────────────────────────────────────────────────────────────────────────


class MlpFp6A6W4:
    """``mlp_fp6`` under the A6W4 recipe: ``gelu_tanh(x @ w1.T + b1) @ w2.T``. Leaves: ``x, w1, b1, w2``."""

    names = ("out", "grad_x", "grad_w1", "grad_b1", "grad_w2")
    bias_grads = ("grad_b1",)

    @staticmethod
    def bias_bound(row: Row) -> Optional[float]:
        return BIAS_GRAD_BOUND

    @staticmethod
    def counter(monkeypatch, row: Row) -> Counter:
        return count_kernels(monkeypatch)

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
            legs_dgelu=0,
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
    bias_grads = ("grad_b1",)

    @staticmethod
    def bias_bound(row: Row) -> Optional[float]:
        return BIAS_GRAD_BOUND

    @staticmethod
    def counter(monkeypatch, row: Row) -> Counter:
        return count_kernels(monkeypatch)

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
            legs_dgelu=0,
            fp4_gemm=4,
        )

    @staticmethod
    def check_row(row: Row) -> None:
        assert row.merged is not None, f"row {row.id}: mlp_proj_fp6 rows say whether the legs pack is merged"


class MlpFp6A6W6:
    """``mlp_fp6`` under the A6W6 recipe: ``gelu_tanh(x @ w1.T + b1) @ w2.T``. Leaves: ``x, w1, b1, w2``."""

    names = ("out", "grad_x", "grad_w1", "grad_b1", "grad_w2")
    bias_grads = ("grad_b1",)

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


def attention_standin(head: torch.Tensor, ko: int) -> torch.Tensor:
    """``o = q + k + v``: the three ``Ko`` blocks of ``head`` summed in f32 and rounded to bf16 once. A sum of bf16 tensors is
    rounded after each add in eager, but inductor fuses it and rounds once, so the two differ in the last bf16 place of
    many elements (``o`` feeds the quantizer, where that moves values across an FP6 step): the stand-in must not
    depend on which of them runs it. The block and the reference use this one function."""
    q, k, v = head[:, :ko], head[:, ko : 2 * ko], head[:, 2 * ko :]
    return (q.float() + k.float() + v.float()).to(BF16)


class StridedHeadGradient(torch.autograd.Function):
    """Identity whose backward returns the gradient as a column view of a wider buffer (row stride ``width``): the head's gradient as
    the attention's backward delivers it (``dit_qk_norm_rope_backward_op`` allocates it with the strides of its input, a column view of
    the producer's ``[M, N]`` output). The rest of the buffer is never read."""

    @staticmethod
    def forward(ctx, head: torch.Tensor, width: int):
        ctx.width = width
        return head.view_as(head)

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        wide = g.new_empty((g.shape[0], ctx.width))
        wide[:, : g.shape[1]].copy_(g)
        return wide[:, : g.shape[1]], None


class LinearActMlpProjA6W4:
    """``linear_act_fp6`` into ``mlp_proj_fp6`` under the A6W4 recipe: the first linear ``x @ w.T + b`` over the ONE weight
    ``[N, K]`` (the QKV rows, then the MLP's input rows) split into ``head [M, NQ]`` and the pending ``pre [M, F]``; the attention
    stand-in ``o = q + k + v`` (the three ``Ko`` blocks of ``head``, summed in f32 and rounded once: see ``attention_standin``; its
    backward is a concatenation, so the reference can do it by hand); then ``cat([o, gelu_tanh(pre)], 1) @ w_o.T``. Leaves: ``x, w,
    b, w_o`` (``b`` None without a bias; the activation's ``[F]``)."""

    names = ("out", "grad_x", "grad_w", "grad_b", "grad_w_o")
    bias_grads = ("grad_b",)
    weight_slots = (1, 3)  # the leaves that are weights: w, w_o

    @staticmethod
    def bias_bound(row: Row) -> Optional[float]:
        return BIAS_GRAD_BOUND

    @staticmethod
    def counter(monkeypatch, row: Row) -> Counter:
        return count_kernels(monkeypatch)

    @staticmethod
    def inputs(row: Row, seed: int = 0):
        m, k, nq, f, ko, h = row.shape
        torch.manual_seed(seed)
        x = torch.randn(m, k, device="cuda", dtype=BF16)
        w = torch.randn(nq + f, k, device="cuda", dtype=BF16) * 0.05
        b = torch.randn(f, device="cuda", dtype=BF16) * 0.5 if row.bias else None
        w_o = torch.randn(h, ko + f, device="cuda", dtype=BF16) * 0.05
        return (x, w, b, w_o), torch.randn(m, h, device="cuda", dtype=BF16)

    @staticmethod
    def op(row: Row) -> Callable:
        _, _, _, f, ko, _ = row.shape

        def block(x, w, b, w_o):
            head, act = OPS["linear_act_fp6"].linear_act_fp6(x, w, b, A6W4, act_features=f)
            o = attention_standin(head, ko)
            return OPS["mlp_proj_fp6"].mlp_proj_fp6(
                act, None, None, o, w_o, None, None, A6W4, merged_act_pack=row.merged
            )

        return block

    @staticmethod
    def reference(row: Row, leaves, g):
        """The kernels in a single block's fused-first-linear order, composed by hand: the weight and ``w_o``, then x
        (the activation dual pack), ONE GEMM over all N with the bias in its epilogue, ``head`` and ``pre`` the column views
        of its output, the pack of ``[o | gelu_tanh(pre)]`` (one launch for both legs, or one per leg), the one projection
        GEMM; then the dual pack of ``g``, the one GEMM into ``[M, Ko + F]`` (``grad_o`` and the activation's gradient are
        column views of it), ``grad_w_o``, the two-source dGELU pack of ``[grad_head | dgelu(grad_act, pre)]`` (its column
        sums are the bias gradient), one dgrad over the weight's column pack and one wgrad. The activation's bias gets
        zeros for the head's columns, and its gradient is the activation's slice."""
        from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm
        from primus_turbo.flydsl.quantization import a6w4_quant
        from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

        x, w, b, w_o = leaves
        k, n, f = x.shape[1], w.shape[0], row.shape[3]
        nq = n - f
        h, kp = w_o.shape
        ko = kp - f
        b_full = None if b is None else torch.cat([torch.zeros(nq, device=b.device, dtype=b.dtype), b])
        wq, sb = a6w4_quant.quant_w_a6w4(w)
        wqp, sbp = a6w4_quant.quant_w_a6w4(w_o)
        aq, sa, x_col, x_col_s = h16.flydsl_quant_a6w4_act_dual(x)
        out = gemm.gemm_a6w4(aq, wq, sa, sb, n, k, b_full)
        head, pre = out[:, :nq], out[:, nq:]
        o = attention_standin(head, ko)
        pack = (
            h16.flydsl_quant_a6w4_act_dual_legs_merged if row.merged else h16.flydsl_quant_a6w4_act_dual_legs
        )
        aq2, sa2, cat_col, cat_col_s = pack((o, pre), (False, True), None)
        y = gemm.gemm_a6w4(aq2, wqp, sa2, sbp, h, kp, None)
        g_row, g_row_s, g_col, g_col_s = h16.flydsl_quant_mxfp4_h16_dual(g, FP4)
        w_o_col, w_o_col_s = h16.flydsl_quant_mxfp4_h16_col(w_o, FP4)
        grad_cat = t3_impl._mxfp4_gemm(g_row, g_row_s, w_o_col, w_o_col_s)
        grad_w_o = t3_impl._mxfp4_gemm(g_col, g_col_s, cat_col.view(FP4), cat_col_s.view(E8M0))
        grad_o, grad_act = grad_cat[:, :ko], grad_cat[:, ko:]
        grad_head = torch.cat([grad_o, grad_o, grad_o], 1)
        r1, r1_s, c1, c1_s, grad_b = h16.flydsl_quant_mxfp4_h16_dual_bias_legs_dgelu(
            grad_head, grad_act, pre, FP4
        )
        w_col, w_col_s = h16.flydsl_quant_mxfp4_h16_col(w, FP4)
        grad_x = t3_impl._mxfp4_gemm(r1, r1_s, w_col, w_col_s)
        grad_w = t3_impl._mxfp4_gemm(c1, c1_s, x_col.view(FP4), x_col_s.view(E8M0))
        grad_b = None if b is None else grad_b[nq:]
        return y, grad_x, grad_w, grad_b, grad_w_o

    @staticmethod
    def expected_counts(row: Row) -> Dict[str, int]:
        """Kernel calls of one eager forward + backward: ONE activation dual pack, two plain GEMMs (all N with the bias in
        its epilogue, the projection), ONE legs pack (merged or per leg, never both), ONE two-source dGELU pack, no
        single-source dGELU pack, four MXFP4 GEMMs (the projection's dgrad and wgrad, then the dgrad over all N and the wgrad).
        The weight and ``w_o`` are one row pack and one column pack each; nothing is concatenated."""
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
            dgelu=0,
            legs_dgelu=1,
            fp4_gemm=4,
            cat_w=0,
            cat_packs=0,
        )

    @staticmethod
    def gemm_shapes(row: Row) -> Dict[str, list]:
        """The GEMMs of one eager forward + backward, in launch order: the forward ones as ``(N, K)``, the MXFP4 ones as
        ``(rows, columns, contraction)`` of the product."""
        m, k, nq, f, ko, h = row.shape
        return dict(
            gemm_a6w4=[(nq + f, k), (h, ko + f)],  # one GEMM over all N, then one over Ko + F
            fp4_gemm=[(m, ko + f, h), (h, ko + f, m), (m, k, nq + f), (nq + f, k, m)],
        )

    @staticmethod
    def check_row(row: Row) -> None:
        m, k, nq, f, ko, h = row.shape
        assert row.merged is not None, (
            f"row {row.id}: linear_act_mlp_proj rows say whether the legs pack is merged"
        )
        assert nq == 3 * ko, (
            f"row {row.id}: the attention stand-in sums the three Ko blocks of the head (NQ = 3 Ko)"
        )


class LinearActMlpProjA6W6(MlpFp6A6W6):
    """``linear_act_fp6`` into ``mlp_proj_fp6`` under the A6W6 recipe: the first linear ``x @ w.T`` over the ONE weight ``[N, K]`` as
    ONE GEMM over N = NQ + F (no bias in it) split into ``head [M, NQ]`` and the pending ``pre [M, F]`` (it carries ``b_m``, the
    activation's bias: the head takes none); the attention stand-in ``o = q + k + v`` (``attention_standin``); then
    ``cat([o, gelu_tanh(pre + b_m)], 1) @ w_o.T`` as ONE GEMM over Ko + F. Leaves: ``x, w, b_m, w_o`` (``b_m`` None without a bias).
    ``run`` builds the parameters of the row itself (a pre-quantized weight, ``main_grad`` views of one flat buffer)."""

    names = ("out", "grad_x", "grad_w", "grad_b_m", "grad_w_o")
    bias_grads = ("grad_b_m",)

    @staticmethod
    def inputs(row: Row, seed: int = 0):
        m, k, nq, f, ko, h = row.shape
        torch.manual_seed(seed)
        x = torch.randn(m, k, device="cuda", dtype=BF16)
        w = torch.randn(nq + f, k, device="cuda", dtype=BF16) * 0.05
        b_m = torch.randn(f, device="cuda", dtype=BF16) * 0.5 if row.bias else None
        w_o = torch.randn(h, ko + f, device="cuda", dtype=BF16) * 0.05
        return (x, w, b_m, w_o), torch.randn(m, h, device="cuda", dtype=BF16)

    @staticmethod
    def op(row: Row) -> Callable:
        """The block over ``(x, w, b_m, w_o)``."""
        cfg = A6W6_CONFIGS[row.cfg]
        f, ko = row.shape[3], row.shape[4]
        mg = row.main_grad
        store = mg == "store"
        pattern = (
            dict(fuse_bgrad_accum_pattern="megatron", bgrad_into_main_grad=not row.bias_returned)
            if mg
            else {}
        )

        def block(x, w, b_m, w_o):
            flags = (
                dict(
                    wgrad_overwrite=(store,) + ((store and not row.bias_returned,) if b_m is not None else ())
                )
                if mg
                else {}
            )
            head, act = OPS["linear_act_fp6"].linear_act_fp6(
                x, w, b_m, cfg, act_features=f, triton_colsum=row.colsum, **pattern, **flags
            )
            if row.head_grad_strided:
                head = StridedHeadGradient.apply(head, row.shape[2] + f)
            o = attention_standin(head, ko)
            flags = dict(wgrad_overwrite=(False, False, store, False)) if mg else {}
            return OPS["mlp_proj_fp6"].mlp_proj_fp6(
                act, None, None, o, w_o, None, None, cfg, **pattern, **flags
            )

        return block

    @staticmethod
    def priors(row: Row):
        """What an add-mode ``main_grad`` holds before the backward, per logical tensor ``(w, b_m, w_o)``."""
        _, k, nq, f, ko, h = row.shape
        gen = torch.Generator(device="cuda").manual_seed(11)
        shapes = [(nq + f, k), (f,) if row.bias else None, (h, ko + f)]
        return [
            None if s is None else (torch.randn(s, device="cuda", generator=gen) * 0.1).to(BF16)
            for s in shapes
        ]

    @staticmethod
    def run(row: Row, call: Callable, leaves, g):
        """Forward and backward of ``call`` on fresh parameters of the row: ``(out, grad_x, grad_w, grad_b_m, grad_w_o)``, the
        gradients read where the row sends them (``.grad``, or the ``main_grad`` views: checked here to be the only bytes written,
        and a store to be recorded at each parameter's own address)."""
        x, w, b_m, w_o = leaves
        (n, k), f, (h, kp) = w.shape, row.shape[3], w_o.shape
        mg = row.main_grad
        if row.prequant:
            from tests.pytorch.ops.test_mxfp6_prequant import _gather

            w_param = torch.nn.Parameter(_gather(w, 8)[0])  # the packs of the one weight
            w_o_param = torch.nn.Parameter(_gather(w_o, 8)[0])
        else:
            w_param = torch.nn.Parameter(w.clone())
            w_o_param = torch.nn.Parameter(w_o.clone())
        b_param = torch.nn.Parameter(b_m.clone()) if b_m is not None else None
        x_leaf = x.clone().requires_grad_()
        flat = views = None
        bias_view = (
            b_param is not None and not row.bias_returned
        )  # the bias gradient goes to a main_grad view of its own
        if mg:
            shapes = [(n, k)] + ([(f,)] if bias_view else []) + [(h, kp)]
            flat, views = flat_views(shapes, pad=1 << 16)
            params = [w_param, *([b_param] if bias_view else []), w_o_param]
            if mg == "add":  # the prior of every view, per logical tensor
                prior = LinearActMlpProjA6W6.priors(row)
                views[0].copy_(prior[0])
                if bias_view:
                    views[1].copy_(prior[1])
                views[-1].copy_(prior[2])
            for p, v in zip(params, views):
                p.main_grad, p.grad_added_to_main_grad = (
                    v,
                    True,
                )  # claimed by the caller, as a compiled caller does
            fresh_ownership()
        out = call(x_leaf, w_param, b_param, w_o_param)
        out.backward(g)
        torch.cuda.synchronize()
        if not mg:
            grad_w = w_param.grad
            grad_b, grad_w_o = (b_param.grad if b_param is not None else None), w_o_param.grad
        else:
            assert outside_views_untouched(flat, views), (
                f"{row.id}: bytes written outside the main_grad views"
            )
            written = records()
            if mg == "store":
                assert {slice_of(v) for v in views} <= written, (
                    f"{row.id}: a store not recorded at a parameter's own address"
                )
            else:
                assert written == frozenset(), f"{row.id}: an add recorded as a store"
            grad_w = views[0]
            grad_b = views[1] if bias_view else (b_param.grad if b_param is not None else None)
            grad_w_o = views[-1]
        return out.detach(), x_leaf.grad, grad_w, grad_b, grad_w_o

    @staticmethod
    def pair_packed(row: Row) -> bool:
        """Whether the consumer's joined pack is the pair packer's one launch (the layouts are the pair ones and its shape contract
        holds), else the joined packer's two."""
        m, f, ko = row.shape[0], row.shape[3], row.shape[4]
        _, (fp, _, gp) = a6w6_plans(row, torch.device("cuda"))
        role = mxfp6_pack_role
        return (role(fp, True), role(gp, False)) == MXFP6_PAIR_LAYOUTS and mxfp6_pair_pack_error(
            m, ko, f, joined=True
        ) is None

    @staticmethod
    def reference(row: Row, leaves, g):
        """The kernels in the order of a single block's fused first linear, composed by hand: the weight and ``w_o`` (one dual
        pack each), then x, ONE GEMM over all N with no bias, ``head`` and ``pre`` the column views of its output, the pack of
        ``[o | gelu_tanh(pre + b_m)]`` (one pair-packer launch, or the joined packer's two), the one projection GEMM; then the dual
        pack of ``g``, the one GEMM into ``[M, Ko + F]`` (``grad_o`` and the activation's gradient are column views of it),
        ``grad_w_o``, the two-source dGELU pack of ``[grad_head | dgelu(grad_act, pre + b_m)]`` (its column sums are the bias
        gradient), ONE dgrad over the weight's column pack and ONE wgrad. An add-mode ``main_grad`` row holds its prior plus
        each weight and bias gradient (bf16 adds, as the op's)."""
        x, w, b_m, w_o = leaves
        (m, k), n, f = x.shape, w.shape[0], row.shape[3]
        nq = n - f
        h, kp = w_o.shape
        ko = kp - f
        (f1, d1, g1), (fp, dp, gp) = a6w6_plans(row, x.device)
        be = A6W6_CONFIGS[row.cfg].default_backend
        be = None if be is None else be.value
        role = mxfp6_pack_role

        def gem(a, a_s, b, b_s, mm, nn, kk, layout):
            return gemm_fp6_impl(
                a, a_s, b, b_s, mm, nn, kk, BF16, GRAN, None, layout=layout, default_backend=be
            )

        w_row, w_row_s, w_col, w_col_s = quantize_mxfp6_dual(w, role(f1, False), role(d1, False))
        wo_row, wo_row_s, wo_col, wo_col_s = quantize_mxfp6_dual(w_o, role(fp, False), role(dp, False))
        x_row, x_row_s, x_col, x_col_s = quantize_mxfp6_dual(x, role(f1, True), role(g1, False))
        out1 = gem(x_row, x_row_s, w_row, w_row_s, m, n, k, f1)
        head, pre = out1[:, :nq], out1[:, nq:]
        o = attention_standin(head, ko)
        if LinearActMlpProjA6W6.pair_packed(row):
            c_row, c_row_s, c_col, c_col_s = quantize_mxfp6_pair_dual(
                o, pre, b_m, role(fp, True), role(gp, False), joined=True
            )
        else:
            c_row, c_row_s, c_col, c_col_s, _ = quantize_mxfp6_joined_dual(
                o, pre, None, b_m, MXFP6Prologue.BIAS_GELU, False, role(fp, True), role(gp, False)
            )
        out = gem(c_row, c_row_s, wo_row, wo_row_s, m, h, kp, fp)
        g_row, g_row_s, g_col, g_col_s = quantize_mxfp6_dual(g, role(dp, True), role(gp, True))
        grad_cat = gem(g_row, g_row_s, wo_col, wo_col_s, m, kp, h, dp)
        grad_w_o = gem(g_col, g_col_s, c_col, c_col_s, h, kp, m, gp)
        grad_o, grad_act = grad_cat[:, :ko], grad_cat[:, ko:]
        grad_head = torch.cat([grad_o, grad_o, grad_o], 1)
        j_row, j_row_s, j_col, j_col_s, parts = quantize_mxfp6_joined_dual(
            grad_head,
            pre,
            grad_act,
            b_m,
            MXFP6Prologue.BIAS_GELU_BACKWARD,
            b_m is not None,
            role(d1, True),
            role(g1, True),
        )
        grad_x = gem(j_row, j_row_s, w_col, w_col_s, m, k, n, d1)
        grad_w = gem(j_col, j_col_s, x_col, x_col_s, n, k, m, g1)
        grad_b = parts.sum(0).to(BF16) if b_m is not None else None
        if row.main_grad == "add":
            prior = LinearActMlpProjA6W6.priors(row)
            grad_w = prior[0].clone().add_(grad_w)
            grad_b = prior[1].clone().add_(grad_b) if grad_b is not None else None
            grad_w_o = prior[2].clone().add_(grad_w_o)
        return out, grad_x, grad_w, grad_b, grad_w_o

    @staticmethod
    def expected_counts(row: Row) -> Dict[str, int]:
        """Calls of the kernels of one eager forward + backward (Python calls: a pre-quantized weight's pack is a call that
        launches nothing): the packs of the weight, x, w_o and ``g`` (one dual each), ONE joined pack of
        ``[o | activation]`` (one pair-packer launch, or the joined packer's) and ONE joined pack of the two gradient sources, no
        single-source one; GEMMs: the first linear over all N (one), the projection over K = Ko + F (one), the projection's dgrad,
        then the dgrad contracting N (one) and the wgrad of N rows (one): a wgrad stored into main_grad is the store GEMM."""
        pair = LinearActMlpProjA6W6.pair_packed(row)
        store = row.main_grad == "store"
        return dict(
            dual=4,
            row=0,
            fused=0,
            pair=0,
            pair_joined=int(pair),
            joined_dual=1 + int(not pair),
            gemm=6 - (2 if store else 0),
            gemm_joined=1,
            gemm_over_n=1,
            gemm_contract_n=1,
            gemm_rows_n=0 if store else 1,
            gemm_out=2 if store else 0,
            gemm_out_rows_n=1 if store else 0,
        )

    @staticmethod
    def check_row(row: Row) -> None:
        MlpFp6A6W6.check_row(row)
        m, k, nq, f, ko, h = row.shape
        assert row.merged is None and not row.joined, (
            f"row {row.id}: the A6W6 consumer packs [o | activation] once; merged_act_pack has no say"
        )
        assert nq == 3 * ko, (
            f"row {row.id}: the attention stand-in sums the three Ko blocks of the head (NQ = 3 Ko)"
        )
        assert row.main_grad in ("", "store", "add"), f"row {row.id}: main_grad is '', 'store' or 'add'"
        assert not row.bias_returned or (row.main_grad == "store" and row.bias), (
            f"row {row.id}: a returned bias gradient is a row of main_grad 'store' with a bias"
        )
        assert not row.head_grad_strided or not row.prequant, (
            f"row {row.id}: the strided head gradient rows run on bf16 weights"
        )
        assert not row.prequant or row.main_grad, (
            f"row {row.id}: a pre-quantized weight needs main_grad for its gradient"
        )

    @staticmethod
    def split_run(row: Row, leaves, g):
        """Today's composition on the same operands: the head as its own ``gemm_fp6`` (``x @ w[:NQ].T``), the activation and the
        projection as the unsplit ``mlp_proj_fp6`` (``x @ w[NQ:].T + b_m``, one GEMM over Ko + F), ``x`` read by both and its gradient
        the sum of theirs, the weight's gradient the two slices'. ``(out, grad_x, grad_w, grad_b_m, grad_w_o)``."""
        cfg = A6W6_CONFIGS[row.cfg]
        nq, ko = row.shape[2], row.shape[4]

        def today(x, w, b_m, w_o):
            head = OPS["gemm_fp6"].gemm_fp6(x, w[:nq], False, True, None, cfg)
            o = attention_standin(head, ko)
            return OPS["mlp_proj_fp6"].mlp_proj_fp6(x, w[nq:], b_m, o, w_o, None, None, cfg)

        return run(today, leaves, g)


DRIVERS = {
    ("a6w4", "mlp_fp6"): MlpFp6A6W4,
    ("a6w4", "mlp_proj_fp6"): MlpProjFp6A6W4,
    ("a6w6", "mlp_fp6"): MlpFp6A6W6,
    ("a6w6", "mlp_proj_fp6"): MlpProjFp6A6W6,
    ("a6w6", "mlp_proj_fp6_joined"): MlpProjFp6A6W6Joined,
    ("a6w4", "linear_act_mlp_proj"): LinearActMlpProjA6W4,
    ("a6w6", "linear_act_mlp_proj"): LinearActMlpProjA6W6,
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
        if name in driver.bias_grads:
            assert (a is None) == (b is None), f"{what}: {name} present on one side only"
            if a is not None:
                if bound is not None:
                    assert rel_l2(a, b) <= bound, f"{what}: {name} rel L2 {rel_l2(a, b):.3e}"
                else:
                    assert a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b), (
                        f"{what}: {name} differs from the reference composition"
                    )
        elif a is None or b is None:
            assert a is None and b is None, f"{what}: {name} present on one side only"
        else:
            assert a.shape == b.shape and a.dtype == b.dtype, f"{what}: {name} shape or dtype"
            assert torch.equal(a, b), f"{what}: {name} differs from the reference composition"


@pytest.fixture(params=ROWS, ids=lambda row: row.id)
def row_and_driver(request):
    row = request.param
    driver = driver_of(row)
    driver.check_row(row)
    return row, driver


def run_row(driver, row: Row, call: Callable, leaves, g):
    """``run`` of the row's driver: a driver that builds its own parameters (``main_grad`` views, pre-quantized weights) has a
    ``run`` of its own."""
    own = getattr(driver, "run", None)
    if own is not None:
        return own(row, call, leaves, g)
    return run(call, leaves, g)


def test_the_op_is_bitwise_the_reference_composition(row_and_driver):
    row, driver = row_and_driver
    leaves, g = driver.inputs(row)
    got = run_row(driver, row, driver.op(row), leaves, g)
    want = driver.reference(row, tuple(t.clone() if t is not None else None for t in leaves), g)
    assert_same(driver, row, got, want, row.id)


def test_compiled_equals_eager(row_and_driver):
    row, driver = row_and_driver
    leaves, g = driver.inputs(row)
    eager = run_row(driver, row, driver.op(row), leaves, g)
    torch._dynamo.reset()
    try:
        compiled = run_row(driver, row, torch.compile(driver.op(row), fullgraph=True), leaves, g)
    finally:
        torch._dynamo.reset()
    assert_same(driver, row, compiled, eager, row.id + " compiled vs eager")


def test_the_kernels_the_op_runs(row_and_driver, monkeypatch):
    row, driver = row_and_driver
    leaves, g = driver.inputs(row)
    counts = driver.counter(monkeypatch, row)
    run_row(driver, row, driver.op(row), leaves, g)
    want = driver.expected_counts(row)
    assert {name: counts[name] for name in want} == want, f"{row.id}: kernel calls"
    assert set(counts) <= set(want), (
        f"{row.id}: kernels outside the row's list ran: {set(counts) - set(want)}"
    )


# ── the A6W6 first linear under activation checkpointing and across a graph break ────────────────────────────────
# (the A6W4 counterparts run on the host in test_linear_act_fp6.py). The pending activation of the A6W6 recipe carries the
# activation's bias as an inner tensor, so a recompute and a graph boundary both have to rebuild it and send its gradient back.

A6W6_BLOCK_ROWS = (
    Row("a6w6", "linear_act_mlp_proj", (4096, 1024, 3072, 2048, 1024, 1024), bias=True, cfg="hybrid"),
    Row("a6w6", "linear_act_mlp_proj", (4096, 1024, 3072, 2048, 1024, 1024), bias=True, cfg="recipe"),
)


@pytest.fixture(params=A6W6_BLOCK_ROWS, ids=lambda row: row.id)
def a6w6_block(request):
    """``(row, driver, leaves, g, eager)``: one small A6W6 block, the leaves, and the eager run every variant is held to."""
    row, driver = request.param, LinearActMlpProjA6W6
    driver.check_row(row)
    leaves, g = driver.inputs(row)
    return row, driver, leaves, g, run(driver.op(row), leaves, g)


def test_a6w6_activation_checkpointing_recomputes_the_block_and_changes_no_bit(a6w6_block, monkeypatch):
    row, driver, leaves, g, want = a6w6_block
    block = driver.op(row)
    counts = driver.counter(monkeypatch, row)
    got = run(lambda *t: checkpoint(block, *t, use_reentrant=False), leaves, g)
    assert_same(driver, row, got, want, row.id + " checkpointed vs eager")
    # the producer's GEMM over all N and the consumer's over Ko + F each ran twice: the forward, and again in the backward
    assert counts["gemm_over_n"] == 2 and counts["gemm_joined"] == 2, dict(counts)


def test_a6w6_selective_checkpointing_can_keep_the_producers_output(a6w6_block, monkeypatch):
    row, driver, leaves, g, want = a6w6_block
    block = driver.op(row)
    producer = torch.ops.primus_turbo.linear_act_fp6_a6w6_fwd_impl.default

    def policy(ctx, op, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE if op == producer else CheckpointPolicy.PREFER_RECOMPUTE

    counts = driver.counter(monkeypatch, row)
    got = run(
        lambda *t: checkpoint(
            block,
            *t,
            use_reentrant=False,
            context_fn=functools.partial(create_selective_checkpoint_contexts, policy),
        ),
        leaves,
        g,
    )
    assert_same(driver, row, got, want, row.id + " selective checkpoint vs eager")
    # the producer's GEMM ran once (its output kept), the consumer's twice (recomputed)
    assert counts["gemm_over_n"] == 1 and counts["gemm_joined"] == 2, dict(counts)


def test_a6w6_compiled_graph_break_between_producer_and_consumer_equals_eager_bitwise(a6w6_block):
    from torch._dynamo.utils import counters

    row, driver, leaves, g, want = a6w6_block
    cfg = A6W6_CONFIGS[row.cfg]
    f, ko = row.shape[3], row.shape[4]

    def broken(x, w, b_m, w_o):
        head, act = OPS["linear_act_fp6"].linear_act_fp6(x, w, b_m, cfg, act_features=f)
        torch._dynamo.graph_break()
        o = attention_standin(head, ko)
        return OPS["mlp_proj_fp6"].mlp_proj_fp6(act, None, None, o, w_o, None, None, cfg)

    torch._dynamo.reset()
    try:
        counters.clear()
        got = run(torch.compile(broken, fullgraph=False), leaves, g)
        assert sum(counters["graph_break"].values()) >= 1
    finally:
        torch._dynamo.reset()
    assert_same(driver, row, got, want, row.id + " compiled with a graph break vs eager")


def test_the_several_segment_form_is_refused_before_any_work():
    """The op takes ONE ``[N, K]`` weight: a tuple of segments is a ``TypeError`` naming that, and nothing is claimed in
    ``grad_ownership``."""
    m, k, nq, f, _, _ = (4096, 1024, 3072, 2048, 1024, 1024)
    x = torch.randn(m, k, device="cuda", dtype=BF16)
    w = torch.nn.Parameter(torch.randn(nq + f, k, device="cuda", dtype=BF16) * 0.05)
    flat, views = flat_views([(nq + f, k)], pad=1 << 16)
    w.main_grad, w.grad_added_to_main_grad = views[0], True
    fresh_ownership()
    for recipe in ("recipe", "a6w4"):
        cfg = A6W4 if recipe == "a6w4" else A6W6_CONFIGS[recipe]
        with pytest.raises(TypeError, match=r"weight must be ONE \[N, K\] tensor"):
            OPS["linear_act_fp6"].linear_act_fp6(x, (w[:nq], w[nq:]), None, cfg, act_features=f)
    assert records() == frozenset() and outside_views_untouched(flat, views)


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


# the A6W6 rows whose gradients are returned: the fused first linear against today's composition
SPLIT_FIRST_ROWS = tuple(
    r for r in ROWS if r.recipe == "a6w6" and r.op == "linear_act_mlp_proj" and not r.main_grad
)


@pytest.mark.parametrize("row", SPLIT_FIRST_ROWS, ids=lambda row: row.id)
def test_the_fused_first_linear_is_finite_and_within_a_bound_of_todays_composition(row):
    """The one A6W6 option of this op that changes numerics: the first linear's two dgrads (the head's and the activation's, each
    rounded to bf16, then added) as ONE dgrad over N. Every output and gradient is finite and within the bound of today's composition
    on the same operands (the head as its own ``gemm_fp6``, the rest the unsplit ``mlp_proj_fp6``); the forward and the weight
    gradients are pinned bitwise by their own tests below, and the bias gradient is the same blocks and the same contractions, so
    it sits far inside the bound (bounds and reasons at ``JOINED_OUT_BOUND``)."""
    driver = driver_of(row)
    driver.check_row(row)
    leaves, g = driver.inputs(row)
    got = run_row(driver, row, driver.op(row), leaves, g)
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
            f"{row.id}: {name} rel L2 {rel_l2(a, b):.3e} against today's composition (bound {bound:.1e})"
        )


@pytest.mark.parametrize("row", SPLIT_FIRST_ROWS, ids=lambda row: row.id)
def test_the_head_and_the_pre_activation_are_bitwise_the_separate_linears(row):
    """The forward of ``linear_act_fp6`` (A6W6) is today's two linears, to the bit: one GEMM over all of N whose rows are the rows of the
    separate GEMMs (``x @ w[:NQ].T`` for the head, ``x @ w[NQ:].T`` for the pre-activation), over the same packs of ``x`` and of the
    weight's blocks. The module docstring of ``linear_act_fp6_a6w6_impl`` and Primus's ``fused_linear1`` say so; this pins it.

    The forward runs under ``torch.no_grad()``, so ``x`` is packed by the row-only pack; training packs it with the row half of
    ``quantize_mxfp6_dual``. The claim carries over to training because that half is pinned equal to the row pack by
    ``test_quantization_fp6.py::test_mxfp6_dual_matches_single_direction_packs`` and
    ``test_quantization_fp6_fp4_directions.py::test_mixed_dual_writes_each_direction_as_alone``. A bias and the head-gradient
    layout play no part in a no-grad forward, so the rows of ``SPLIT_FIRST_ROWS`` are two distinct cases here: the Flux shape
    on the recipe config and the small shape on the hybrid config."""
    driver = driver_of(row)
    driver.check_row(row)
    (x, w, b_m, _), _ = driver.inputs(row)
    cfg = A6W6_CONFIGS[row.cfg]
    nq, f = row.shape[2], row.shape[3]
    with torch.no_grad():
        head, act = OPS["linear_act_fp6"].linear_act_fp6(x, w, b_m, cfg, act_features=f)
        want_head = OPS["gemm_fp6"].gemm_fp6(x, w[:nq], False, True, None, cfg)
        want_pre = OPS["gemm_fp6"].gemm_fp6(x, w[nq:], False, True, None, cfg)
    assert head.shape == want_head.shape and torch.equal(head, want_head), f"{row.id}: head"
    assert act.pre_view().shape == want_pre.shape and torch.equal(act.pre_view(), want_pre), (
        f"{row.id}: pre-activation"
    )


@pytest.mark.parametrize("row", SPLIT_FIRST_ROWS, ids=lambda row: row.id)
def test_the_weight_gradient_rows_are_bitwise_the_separate_linears(row):
    """The weight gradient of ``linear_act_fp6`` (A6W6) is today's two weight gradients, to the bit: its first ``NQ`` rows are
    the weight gradient of the head's own ``gemm_fp6``, the other ``F`` rows the weight gradient of the unsplit ``mlp_proj_fp6``
    (``driver.split_run``, whose full-size gradient of ``w`` is the two slices'). The wgrad GEMM contracts ``M`` at ``N = NQ + F``
    against ``NQ`` and ``F`` there, over the same packs of the gradient and of ``x``, and each output row is one dot product over
    ``M`` in the same blocks; on the rows of ``SPLIT_FIRST_ROWS`` the accumulation order does not depend on the ``N`` of the GEMM,
    and this pins it (another shape could pick another tile or split). Primus's ``fused_linear1`` says so."""
    driver = driver_of(row)
    driver.check_row(row)
    leaves, g = driver.inputs(row)
    got = run_row(driver, row, driver.op(row), leaves, g)
    split = driver.split_run(row, leaves, g)
    i = driver.names.index("grad_w")
    nq = row.shape[2]
    grad_w, want = got[i], split[i]
    assert grad_w.shape == want.shape and grad_w.dtype == want.dtype, f"{row.id}: grad_w shape or dtype"
    assert torch.equal(grad_w[:nq], want[:nq]), f"{row.id}: head rows of the weight gradient"
    assert torch.equal(grad_w[nq:], want[nq:]), f"{row.id}: activation rows of the weight gradient"


# the rows that say which GEMMs they run
GEMM_ROWS = tuple(r for r in ROWS if hasattr(driver_of(r), "gemm_shapes"))


@pytest.mark.parametrize("row", GEMM_ROWS, ids=lambda row: row.id)
def test_the_gemms_the_op_runs(row, monkeypatch):
    """The GEMMs a row declares (``gemm_shapes``): their sizes in launch order, so that one GEMM over all of N and one over
    Ko + F cannot become two smaller ones with the same kernel counts."""
    driver = driver_of(row)
    driver.check_row(row)
    from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned as gemm

    seen = {"gemm_a6w4": [], "fp4_gemm": []}
    real_gemm, real_fp4 = gemm.gemm_a6w4, t3_impl._mxfp4_gemm

    def gemm_spy(aq, wq, sa, sb, n, k, *args, **kwargs):
        seen["gemm_a6w4"].append((n, k))
        return real_gemm(aq, wq, sa, sb, n, k, *args, **kwargs)

    def fp4_spy(a_q, a_s, b_q, b_s):
        seen["fp4_gemm"].append((a_q.shape[0], b_q.shape[0], a_q.shape[1] * 2))  # E2M1: two codes a byte
        return real_fp4(a_q, a_s, b_q, b_s)

    monkeypatch.setattr(gemm, "gemm_a6w4", gemm_spy)
    monkeypatch.setattr(t3_impl, "_mxfp4_gemm", fp4_spy)
    leaves, g = driver.inputs(row)
    run(driver.op(row), leaves, g)
    assert seen == driver.gemm_shapes(row), f"{row.id}: GEMM sizes"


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
    driver = driver_of(row)
    driver.check_row(row)
    return row, driver


def test_pre_quantized_weights_give_the_bytes_of_the_bf16_weights(prequant_row_and_driver):
    row, driver = prequant_row_and_driver
    leaves, g = driver.inputs(row)
    want = run(driver.op(row), leaves, g)
    got = run_prequant(driver.op(row), prequant_params(driver, row, leaves), g)
    assert_same(driver, row, got, want, row.id + " pre-quantized vs bf16 weights")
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
    assert_same(driver, row, compiled, eager, row.id + " compiled vs eager")


def test_the_kernels_the_op_runs_on_pre_quantized_weights(prequant_row_and_driver, monkeypatch):
    row, driver = prequant_row_and_driver
    leaves, g = driver.inputs(row)
    params = prequant_params(driver, row, leaves)  # built before the kernels are counted
    counts = driver.counter(monkeypatch, row)
    run_prequant(driver.op(row), params, g)
    # the row's own list, but nothing packs a weight: the two forward packs and the two dgrad packs of the plain op
    want = dict(driver.expected_counts(row), quant_w=0, w_col=0)
    assert {name: counts[name] for name in want} == want, f"{row.id}: kernel calls"
    assert set(counts) <= set(want), (
        f"{row.id}: kernels outside the row's list ran: {set(counts) - set(want)}"
    )
