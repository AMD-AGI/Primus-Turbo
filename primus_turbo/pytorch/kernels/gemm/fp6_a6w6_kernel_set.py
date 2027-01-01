###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W6 kernel set: MXFP6 (E2M3) activations x MXFP6 weights, the packers and GEMMs ``gemm_fp6`` runs, planned per linear
(``Mxfp6Plan``, passed as its ``"fwd,dgrad,wgrad"`` string: a custom op cannot take a list of strings).

What each role primitive runs (``quantization_fp6_impl`` packers and ``gemm_fp6_impl``, each in the layout the linear's plan
gives that operand, so the packers write every operand in the layout its GEMM reads)::

    pack_act   one plain leg   ``quantize_mxfp6_dual`` (row + wgrad column pack), or ``quantize_mxfp6_row`` without the column
               one GELU leg    ``quantize_mxfp6_fused_dual(..., BIAS_GELU)``: bias and tanh GELU in the packer, the activation
                               never written (no row-only mode: both directions are packed whether or not they are wanted)
               two legs        with ``merged_act_pack``, one plain and one GELU leg: ``quantize_mxfp6_pair_dual``, ONE launch
                               for both operands (the blobs of the two packers it replaces, byte for byte except the row-pack
                               code bytes of a group that holds several infinities), one ``ActOperand`` per leg
               joined legs     with ``merged_legs``, ``[plain | GELU]`` as ONE operand (``joined=True``, one accumulation over
                               the legs' whole width): ``quantize_mxfp6_pair_dual(joined=True)``, ONE launch, when the layouts
                               are ``MXFP6_PAIR_LAYOUTS``, else ``quantize_mxfp6_joined_dual`` (two launches, any tilescale
                               layouts); the blobs of ``quantize_mxfp6_dual`` of ``[o | gelu(y + bias)]``, never assembled
                               (the FlyDSL pair kernel differs from the HIP packers only in the row-pack code bytes of a group
                               that holds several infinities)
    pack_weight                ``quantize_mxfp6_dual`` (forward + dgrad operands in one launch) or ``quantize_mxfp6_row``; a pre-quantized
                               weight (``MXFP6PrequantizedWeight``) answers both with the packs it holds
    fprop      the GEMM        ``gemm_fp6_impl`` (FLYDSL, FLYDSL_HYBRID or AITER by the plan and ``default_backend``); no bias
               with an         in the GEMM: the pre-activation is the bias-free output and the leg ``(y, GELU, bias)`` carries
               activation      the bias, which the consumer's pack adds before its GELU (``Fprop.grad_bias`` is that bias)
    pack_grad  plain           ``quantize_mxfp6_dual``
               GELU'           ``quantize_mxfp6_fused_dual(..., BIAS_GELU_BACKWARD)``: gelu_tanh'(y + bias) * grad, packed without
                               being assembled, and the bias gradient's fp32 column-sum partials
               plain + GELU'   with ``two_source_grad_pack``, ``[plain | gelu_tanh'(y + bias) * grad]`` as ONE gradient operand:
                               ``quantize_mxfp6_joined_dual(x0=plain, x1=y, aux1=grad, bias1=bias, BIAS_GELU_BACKWARD)``, two
                               launches, any tilescale layouts, every source read in place at its own row stride (a producer
                               whose last columns are the activation: the head's gradient and the activation's are the column
                               blocks of one ``[M, N]``); the partials are the activation's columns' only
    finish_bias_grad           ``partials.sum(0).to(bf16)`` or, with ``triton_colsum``, one Triton column sum (the same fp32 sums
                               in another order)
    dgrad, wgrad               ``gemm_fp6_impl`` with the plan's backward layouts; ``wgrad(..., into=)`` is ``gemm_fp6_out_impl``
                               (beta = 0) or the GEMM and an ``add_``, as ``mxfp6_wgrad_into_`` always did

The weights' column (dgrad) operands come out of the forward's one ``pack_weight`` launch and the op saves them (``save_weight``),
so the backward packs no weight. ``saved`` / ``restore`` are the identity on the blobs.

One set is one linear: it is bound to the linear's plan and ``(m, n, k)`` (the forward GEMM is ``[m, k] x [n, k]^T``; the dgrad
and wgrad GEMMs follow from them), so the compositions do not pass dimensions. An op with several linears makes one set per
linear, and a consumer with a weight per leg is handed one per leg (``fp6_halves``). The options are part of the set, not of
the compositions: ``triton_colsum`` (how ``finish_bias_grad`` sums), ``merged_act_pack`` (``pack_act`` of two legs, one
operand each), ``merged_legs`` (``pack_act`` of two legs as one operand: a consumer with ONE weight and one GEMM over the
legs' whole width, ``Caps.joined_legs``; the one option that changes numerics, ``mlp_proj_fp6_joined_impl``) and
``two_source_grad_pack`` (``pack_grad`` of two sources as one operand: a producer whose output ``[M, N]`` is the head and the
pending activation, one dgrad over all ``N``; ``Caps.two_source_grad_pack``, ``linear_act_fp6_a6w6_impl``; the dgrad over
``N`` is one accumulation where the two linears' dgrads were summed in bf16, so it is not today's numerics either).

With ``merged_legs`` and ``two_source_grad_pack`` off this set changes no numerics and no kernel of the A6W6 ops that run on it;
``mlp_fp6_impl`` and ``mlp_proj_fp6_impl`` have the ops, their custom-op schemas, fakes and launch order.
"""

import dataclasses
from typing import NamedTuple, Optional, Sequence, Tuple

import torch
import triton

from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.kernels.gemm.fp6_kernel_set import (
    ActKind,
    ActLeg,
    ActOperand,
    Caps,
    Fprop,
    GradLeg,
    GradOperand,
    Packed,
    WeightOperand,
    refuse,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    MXFP6_GEMM_LAYOUTS,
    gemm_fp6_impl,
    gemm_fp6_out_impl,
    mxfp6_pack_role,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    MXFP6_PAIR_LAYOUTS,
    MXFP6Prologue,
    mxfp6_joined_pack_error,
    mxfp6_pair_pack_error,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
    quantize_mxfp6_joined_dual,
    quantize_mxfp6_pair_dual,
    quantize_mxfp6_row,
)
from primus_turbo.triton.reduce.colsum_kernel import colsum_kernel

__all__ = ["A6W6KernelSet", "grad_joined_pack_error", "joined_pack_error"]

_MX = ScalingGranularity.MX_BLOCKWISE.value
_SEP = ","
_BF16 = torch.bfloat16  # the A6W6 GEMM writes bf16


class _Roles(NamedTuple):
    """The pack layout of each of a linear's six packs, from its GEMM layouts (the plan's ``packs``, for the
    ``trans_a=False, trans_b=True`` linear the fused ops run)."""

    layouts: Tuple[str, str, str]
    a_k: str  # activation, contracting K: the forward's A
    b_k: str  # weight, contracting K: the forward's B
    b_n: str  # weight, contracting N: the dgrad's B
    g_n: str  # output gradient, contracting N: the dgrad's A
    g_m: str  # output gradient, contracting M: the wgrad's A
    a_m: str  # activation, contracting M: the wgrad's B


def _roles(layouts: str) -> _Roles:
    parts = layouts.split(_SEP)
    if len(parts) != 3 or any(p not in MXFP6_GEMM_LAYOUTS for p in parts):
        raise ValueError(
            f"MXFP6 MLP layouts must be 'fwd,dgrad,wgrad' with each one of {sorted(MXFP6_GEMM_LAYOUTS)}, "
            f"got {layouts!r}"
        )
    fwd, dgrad, wgrad = parts
    return _Roles(
        (fwd, dgrad, wgrad),
        a_k=mxfp6_pack_role(fwd, True),
        b_k=mxfp6_pack_role(fwd, False),
        b_n=mxfp6_pack_role(dgrad, False),
        g_n=mxfp6_pack_role(dgrad, True),
        g_m=mxfp6_pack_role(wgrad, True),
        a_m=mxfp6_pack_role(wgrad, False),
    )


def fc1_bias_grad(b1_partials: torch.Tensor, out_dtype: torch.dtype, triton_colsum: bool) -> torch.Tensor:
    """fc1's bias gradient from the packer's fp32 column-sum partials ``[P, F]``: ``.sum(0).to(out_dtype)`` (two eager
    kernels), or with ``triton_colsum`` one Triton column sum that writes ``out_dtype`` directly (same fp32 sums, a
    different order within a column)."""
    if not triton_colsum:
        return b1_partials.sum(0).to(out_dtype)
    parts = b1_partials.contiguous()
    n_parts, n_cols = parts.shape
    grad_b1 = torch.empty((n_cols,), dtype=out_dtype, device=parts.device)
    colsum_kernel[(triton.cdiv(n_cols, 64),)](
        parts, grad_b1, n_parts, n_cols, BLOCK_R=32, BLOCK_C=64, num_warps=4
    )
    return grad_b1


def record_overwrite(main_grad: torch.Tensor) -> None:
    """Report ``main_grad`` as fully replaced, as ``gemm_fp6_out_impl(record_ownership=True)`` does (and not under CUDA
    graph capture: the record is a Python side effect a replay would not repeat)."""
    if not torch.cuda.is_current_stream_capturing():
        grad_ownership.record_overwrite(main_grad)


def can_store(main_grad: torch.Tensor, layout: str) -> bool:
    """Whether a beta = 0 store into ``main_grad`` is possible: what ``gemm_fp6``'s ``_wgrad_overwrite_enabled`` asks of
    the buffer (the switch aside): bf16, contiguous, 16-byte aligned off AITER's layout (the readers there store with
    16-byte accesses), and no CUDA graph capture. Asked in the op body: ``data_ptr()`` is not readable on a traced
    tensor, so a caller that is compiled cannot ask it."""
    return (
        main_grad.dtype == torch.bfloat16
        and main_grad.is_contiguous()
        and (layout == "aiter" or main_grad.data_ptr() % 16 == 0)
        and not torch.cuda.is_current_stream_capturing()
    )


# The tail of a joined-pack error that names the layout: which settings plan the tilescale layouts. Under autotune the plan
# takes them only where the hybrid wins its race (``gemm_fp6_impl._plan_resolve_const``), so the remedy asks for it off.
_TILESCALE_REMEDY = (
    ": only the FLYDSL_HYBRID backend reads them, so pass a Float6QuantConfig with "
    "default_backend=BackendType.FLYDSL_HYBRID and pin no other backend (set_gemm_backend, PRIMUS_TURBO_GEMM_BACKEND), "
    "with autotune off (set_auto_tune, PRIMUS_TURBO_AUTO_TUNE, an MXFP6 autotune request): under autotune the plan takes them only "
    "where the hybrid wins its race"
)


def _joined_packer(roles: _Roles, m: int, w0: int, w1: int) -> Tuple[Optional[str], str]:
    """The packer of the joined operand ``[m, w0] | [m, w1]`` in the activation layouts of ``roles``: ``("pair", "")`` for the
    one-launch pair packer (``MXFP6_PAIR_LAYOUTS`` and its shape contract), ``("joined", "")`` for the joined packer (any
    tilescale layouts, 256-multiples), or ``(None, why)``."""
    if (roles.a_k, roles.a_m) == MXFP6_PAIR_LAYOUTS and mxfp6_pair_pack_error(m, w0, w1, joined=True) is None:
        return "pair", ""
    why = mxfp6_joined_pack_error(m, w0, w1, roles.a_k, roles.a_m)
    return (None, why) if why else ("joined", "")


def joined_pack_error(layouts: str, m: int, w0: int, w1: int) -> Optional[str]:
    """Why ``pack_act(..., joined=True)`` cannot pack ``[m, w0] | [m, w1]`` for the linear whose plan is ``layouts`` (the one
    ``[m, w0 + w1]`` operand of its forward GEMM), or None. Pure arithmetic: a caller checks before it packs anything."""
    roles = _roles(layouts)
    packer, why = _joined_packer(roles, m, w0, w1)
    if packer is not None:
        return None
    # the operand is the activation: packed in the forward GEMM's A layout (a_k) and the wgrad GEMM's B layout (a_m); the
    # dgrad plan is not read here
    how = _TILESCALE_REMEDY if "aiter" in (roles.a_k, roles.a_m) else ""
    return f"{why} (the joined pack needs the tilescale layouts{how}; this linear's are {roles.layouts})"


def grad_joined_pack_error(layouts: str, m: int, w0: int, w1: int) -> Optional[str]:
    """Why ``pack_grad`` of two sources (``two_source_grad_pack``) cannot pack ``[m, w0] | [m, w1]`` as the one gradient
    ``[m, w0 + w1]`` of the linear whose plan is ``layouts``, or None: the joined packer writes tilescale layouts only, and the
    gradient is packed in the dgrad GEMM's A layout and the wgrad GEMM's A layout. Pure arithmetic."""
    roles = _roles(layouts)
    why = mxfp6_joined_pack_error(m, w0, w1, roles.g_n, roles.g_m)
    if not why:
        return None
    # mxfp6_joined_pack_error reports a layout before a shape, so an AITER gradient layout is what ``why`` names
    how = _TILESCALE_REMEDY if "aiter" in (roles.g_n, roles.g_m) else ""
    return f"{why} (the joined gradient pack needs the tilescale layouts{how}; this linear's are {roles.layouts})"


class A6W6KernelSet:
    """The kernel set of ONE linear ``[m, k] x [n, k]^T`` of an A6W6 fused op (module docstring).

    ``layouts``: the linear's plan, ``"fwd,dgrad,wgrad"`` (``join_mlp_fp6_layouts``); ``default_backend``: the
    ``BackendType`` value every GEMM tries first (``Float6QuantConfig.default_backend``), as ``gemm_fp6_impl`` takes it.
    Options: ``triton_colsum`` finishes fc1's bias gradient with one Triton column sum instead of two eager kernels;
    ``merged_act_pack`` lets ``pack_act`` pack two legs (one plain, one GELU) in one launch (the pair packer writes one pair of
    layouts, so both linears must read their activation operand in it: the op checks that before it packs anything);
    ``merged_legs`` (default off) sets ``Caps.joined_legs`` and lets ``pack_act(..., joined=True)`` pack ``[plain | GELU]`` as
    ONE operand for one GEMM over both legs' width, the linear this set is bound to (``k`` = the legs' widths summed): one launch
    when the layouts are ``MXFP6_PAIR_LAYOUTS`` and ``mxfp6_pair_pack_error`` allows the shape, else the joined packer's two
    (any tilescale layouts, 256-multiples); ``joined_pack_error`` is the op's check before it packs anything;
    ``two_source_grad_pack`` (default off) sets ``Caps.two_source_grad_pack`` and lets ``pack_grad`` take two sources, a plain
    gradient and a GELU one, as ONE gradient operand (``[m, n]`` = the two column blocks side by side; ``n`` is the linear's own,
    the producer's): the joined packer's two launches, any tilescale layouts; ``grad_joined_pack_error`` is the op's check."""

    name = "A6W6"
    caps = Caps(
        act_in_pack=frozenset({ActKind.GELU_TANH}),
        act_grad_in_pack=frozenset({ActKind.GELU_TANH}),
        joined_legs=False,
        segmented_legs=True,
        two_source_grad_pack=False,
        epilogue_act=False,
        wgrad_into=True,
    )

    def __init__(
        self,
        layouts: str,
        *,
        m: int,
        n: int,
        k: int,
        default_backend: Optional[int] = None,
        triton_colsum: bool = False,
        merged_act_pack: bool = False,
        merged_legs: bool = False,
        two_source_grad_pack: bool = False,
    ):
        self.roles = _roles(layouts)
        self.m, self.n, self.k = m, n, k
        self.default_backend = default_backend
        self.triton_colsum = triton_colsum
        self.merged_act_pack = merged_act_pack
        self.merged_legs = merged_legs
        self.two_source_grad_pack = two_source_grad_pack
        self.caps = dataclasses.replace(
            type(self).caps, joined_legs=merged_legs, two_source_grad_pack=two_source_grad_pack
        )

    def _check_linear(self, n: int, k: int) -> None:
        if (n, k) != (self.n, self.k):
            raise ValueError(
                f"A6W6 kernel set of the linear [{self.n}, {self.k}] was asked for one of [{n}, {k}]"
            )

    def pack_act(self, legs: Sequence[ActLeg], *, joined: bool, want_col: bool) -> Tuple[ActOperand, ...]:
        if joined:
            return self._pack_joined(legs, want_col)
        for leg in legs:
            if leg.kind is not ActKind.NONE and leg.kind not in self.caps.act_in_pack:
                refuse(self.name, "act_in_pack", f"the activation {leg.kind.name} is not applied in the pack")
        r = self.roles
        if len(legs) == 2:
            return self._pack_pair(legs, want_col)
        if len(legs) != 1:
            refuse(
                self.name,
                "segmented_legs",
                f"{len(legs)} legs: pack one leg per call, or a pair (merged_act_pack)",
            )
        leg = legs[0]
        if leg.kind is ActKind.NONE:
            if leg.bias is not None:
                refuse(
                    self.name,
                    "leg_bias",
                    "a plain leg carries no bias: the packer adds one only before a GELU",
                )
            if want_col:
                row, row_s, col, col_s = quantize_mxfp6_dual(leg.t, r.a_k, r.a_m)
                return (ActOperand(Packed(row, row_s), Packed(col, col_s)),)
            row, row_s = quantize_mxfp6_row(leg.t, r.a_k)
            return (ActOperand(Packed(row, row_s), None),)
        # bias + tanh GELU in the packer; it has no row-only mode, so both directions are packed
        a_row, a_row_s, a_col, a_col_s, _ = quantize_mxfp6_fused_dual(
            leg.t, None, leg.bias, MXFP6Prologue.BIAS_GELU, False, r.a_k, r.a_m
        )
        return (ActOperand(Packed(a_row, a_row_s), Packed(a_col, a_col_s)),)

    def _pack_pair(self, legs: Sequence[ActLeg], want_col: bool) -> Tuple[ActOperand, ...]:
        """One plain and one GELU leg in one launch (``quantize_mxfp6_pair_dual``), one operand per leg in leg order."""
        if not self.merged_act_pack:
            refuse(
                self.name, "merged_act_pack", "two legs are packed in one launch only with merged_act_pack"
            )
        plain = [i for i, leg in enumerate(legs) if leg.kind is ActKind.NONE]
        gelu = [i for i, leg in enumerate(legs) if leg.kind is ActKind.GELU_TANH]
        if len(plain) != 1 or len(gelu) != 1 or legs[plain[0]].bias is not None:
            refuse(self.name, "merged_act_pack", "the pair pack packs one plain leg and one GELU leg")
        if not want_col:
            refuse(self.name, "merged_act_pack", "the pair pack has no row-only mode")
        o, act = legs[plain[0]], legs[gelu[0]]
        r = self.roles
        o_row, o_row_s, o_col, o_col_s, a_row, a_row_s, a_col, a_col_s = quantize_mxfp6_pair_dual(
            o.t, act.t, act.bias, r.a_k, r.a_m
        )
        ops = [None, None]
        ops[plain[0]] = ActOperand(Packed(o_row, o_row_s), Packed(o_col, o_col_s))
        ops[gelu[0]] = ActOperand(Packed(a_row, a_row_s), Packed(a_col, a_col_s))
        return tuple(ops)

    def _pack_joined(self, legs: Sequence[ActLeg], want_col: bool) -> Tuple[ActOperand]:
        """``[plain | GELU]`` as ONE operand over the widths' sum, never assembled: the blobs of ``quantize_mxfp6_dual`` of
        ``[o | gelu_tanh(y + bias)]`` (the FlyDSL pair kernel differs from the HIP packers only in the row-pack code bytes
        of a group that holds several infinities). The packer has no row-only mode: the column operand is made either way,
        and dropped without ``want_col``."""
        if not self.merged_legs:
            refuse(
                self.name,
                "joined_legs",
                "the legs of one consumer are packed as one operand each (merged_legs is off)",
            )
        if (
            len(legs) != 2
            or legs[0].kind is not ActKind.NONE
            or legs[0].bias is not None
            or legs[1].kind is not ActKind.GELU_TANH
        ):
            refuse(self.name, "joined_legs", "the joined pack packs one plain leg followed by one GELU leg")
        o, act = legs
        if any(leg.t.shape[0] != self.m for leg in legs) or o.t.shape[1] + act.t.shape[1] != self.k:
            raise ValueError(
                f"A6W6 joined pack: the legs {tuple(o.t.shape)} and {tuple(act.t.shape)} are not [m, k] = "
                f"[{self.m}, {self.k}] side by side"
            )
        r = self.roles
        packer, why = _joined_packer(r, self.m, o.t.shape[1], act.t.shape[1])
        if packer is None:
            raise ValueError(f"A6W6 joined pack: {why}")
        if packer == "pair":
            row, row_s, col, col_s = quantize_mxfp6_pair_dual(o.t, act.t, act.bias, r.a_k, r.a_m, joined=True)
        else:
            row, row_s, col, col_s, _ = quantize_mxfp6_joined_dual(
                o.t, act.t, None, act.bias, MXFP6Prologue.BIAS_GELU, False, r.a_k, r.a_m
            )
        return (ActOperand(Packed(row, row_s), Packed(col, col_s) if want_col else None),)

    def pack_weight(self, w: torch.Tensor, *, want_bwd: bool) -> WeightOperand:
        r = self.roles
        if want_bwd:
            row, row_s, col, col_s = quantize_mxfp6_dual(w, r.b_k, r.b_n)
            return WeightOperand(Packed(row, row_s), Packed(col, col_s))
        row, row_s = quantize_mxfp6_row(w, r.b_k)
        return WeightOperand(Packed(row, row_s), None)

    def fprop(
        self,
        a: Packed,
        w: Packed,
        *,
        n: int,
        k: int,
        bias: Optional[torch.Tensor],
        act: ActKind = ActKind.NONE,
        alone: bool = False,
    ) -> Fprop:
        self._check_linear(n, k)
        if act is ActKind.NONE:
            return Fprop(self._gemm(a, w, self.m, n, k, 0, bias), None, None)
        if act not in self.caps.act_in_pack:
            refuse(self.name, "act_in_pack", f"the activation {act.name} is not applied in the pack")
        # no bias in the GEMM: the leg's pack adds it (in the packer's prologue), and so does the gradient pack
        y = self._gemm(a, w, self.m, n, k, 0, None)
        return Fprop(y, ActLeg(y, act, bias), bias)

    def _gemm(self, a: Packed, b: Packed, m: int, n: int, k: int, which: int, bias) -> torch.Tensor:
        """``gemm_fp6_impl`` of the plan's GEMM ``which`` (0 forward, 1 dgrad, 2 wgrad)."""
        return gemm_fp6_impl(
            a.q, a.s, b.q, b.s, m, n, k, _BF16, _MX, bias, self.roles.layouts[which], self.default_backend
        )

    def pack_grad(self, legs: Sequence[GradLeg], *, want_bias_grad: bool) -> GradOperand:
        if len(legs) == 2:
            return self._pack_grad_two_sources(legs[0], legs[1], want_bias_grad)
        if len(legs) != 1:
            refuse(self.name, "two_source_grad_pack", "the gradient is packed from one source")
        leg = legs[0]
        r = self.roles
        if leg.kind is ActKind.NONE:
            if want_bias_grad:
                refuse(
                    self.name,
                    "plain gradient pack with a bias gradient",
                    "only the GELU-derivative pack makes the partials of one",
                )
            g_row, g_row_s, g_col, g_col_s = quantize_mxfp6_dual(leg.grad, r.g_n, r.g_m)
            return GradOperand(Packed(g_row, g_row_s), Packed(g_col, g_col_s), ())
        if leg.kind not in self.caps.act_grad_in_pack:
            refuse(
                self.name, "act_grad_in_pack", f"the derivative of {leg.kind.name} is not applied in the pack"
            )
        if leg.pre is None:
            raise ValueError("A6W6 gradient pack: the GELU-derivative pack needs the saved pre-activation")
        # gelu_tanh'(pre + bias) * grad, packed without being assembled; the column sums (when wanted) are the bias gradient
        g_row, g_row_s, g_col, g_col_s, partials = quantize_mxfp6_fused_dual(
            leg.pre, leg.grad, leg.bias, MXFP6Prologue.BIAS_GELU_BACKWARD, want_bias_grad, r.g_n, r.g_m
        )
        return GradOperand(
            Packed(g_row, g_row_s), Packed(g_col, g_col_s), (partials,) if want_bias_grad else ()
        )

    def _pack_grad_two_sources(self, head: GradLeg, act: GradLeg, want_bias_grad: bool) -> GradOperand:
        """``[head.grad | gelu_tanh'(act.pre + act.bias) * act.grad]`` as ONE gradient ``[m, n]``, the plain source first: the
        bytes of ``quantize_mxfp6_dual`` of that matrix, never assembled (the GELU-derivative leg is the BIAS_GELU_BACKWARD
        prologue of the joined packer's second leg). Every source is read in place at its own row stride (the activation's
        gradient is a column block of the consumer's input gradient, its pre-activation a column block of the producer's
        output). The partials, when asked for, are the activation's columns' (the plain source's bias gradient is not this
        pack's)."""
        if not self.two_source_grad_pack:
            refuse(
                self.name,
                "two_source_grad_pack",
                "the gradient is packed from one source (two_source_grad_pack is off)",
            )
        if head.kind is not ActKind.NONE or act.kind is not ActKind.GELU_TANH:
            refuse(
                self.name,
                "two_source_grad_pack of these legs",
                f"the two-source pack takes (NONE, GELU_TANH), got ({head.kind.name}, {act.kind.name})",
            )
        if act.kind not in self.caps.act_grad_in_pack:
            refuse(
                self.name, "act_grad_in_pack", f"the derivative of {act.kind.name} is not applied in the pack"
            )
        if head.pre is not None or head.bias is not None:
            raise ValueError("A6W6 gradient pack: the plain source takes no pre-activation and no bias")
        if act.pre is None:
            raise ValueError("A6W6 gradient pack: the GELU-derivative source needs the saved pre-activation")
        w0, w1 = head.grad.shape[1], act.grad.shape[1]
        if (
            head.grad.shape[0] != self.m
            or act.grad.shape[0] != self.m
            or tuple(act.pre.shape) != tuple(act.grad.shape)
            or w0 + w1 != self.n
        ):
            raise ValueError(
                f"A6W6 gradient pack: the sources {tuple(head.grad.shape)} and {tuple(act.grad.shape)} (pre-activation "
                f"{tuple(act.pre.shape)}) are not the column blocks of the [m, n] = [{self.m}, {self.n}] gradient"
            )
        r = self.roles
        why = grad_joined_pack_error(_SEP.join(r.layouts), self.m, w0, w1)
        if why is not None:
            raise ValueError(f"A6W6 gradient pack: {why}")
        g_row, g_row_s, g_col, g_col_s, partials = quantize_mxfp6_joined_dual(
            head.grad,
            act.pre,
            act.grad,
            act.bias,
            MXFP6Prologue.BIAS_GELU_BACKWARD,
            want_bias_grad,
            r.g_n,
            r.g_m,
        )
        return GradOperand(
            Packed(g_row, g_row_s), Packed(g_col, g_col_s), (partials,) if want_bias_grad else ()
        )

    def finish_bias_grad(self, g: GradOperand) -> Optional[torch.Tensor]:
        # the pack made fp32 partials; the sum runs after the GEMMs that follow the pack, where the op always ran it
        if not g.bias_grads:
            return None
        return fc1_bias_grad(g.bias_grads[0], _BF16, self.triton_colsum)

    def dgrad(self, g_row: Packed, w_bwd: Packed) -> torch.Tensor:
        return self._gemm(g_row, w_bwd, self.m, self.k, self.n, 1, None)

    def wgrad(
        self,
        g_col: Packed,
        a_col: Packed,
        *,
        into: Optional[torch.Tensor] = None,
        overwrite: Optional[bool] = None,
    ) -> Optional[torch.Tensor]:
        layout = self.roles.layouts[2]
        if into is None:
            return self._gemm(g_col, a_col, self.n, self.k, self.m, 2, None)
        # ``into`` [N, K] from the two packs contracting M, stored with beta = 0 (``overwrite``; None: when ``can_store`` says
        # it can) or added into it. The caller's claims on the buffer (grad_added_to_main_grad, grad_ownership) are its own.
        if overwrite is None:
            overwrite = can_store(into, layout)
        if overwrite:
            gemm_fp6_out_impl(
                g_col.q,
                g_col.s,
                a_col.q,
                a_col.s,
                into,
                self.n,
                self.k,
                self.m,
                _MX,
                None,
                True,
                layout,
                self.default_backend,
            )
        else:
            into.add_(self._gemm(g_col, a_col, self.n, self.k, self.m, 2, None))
        return None

    def saved(self, op: Packed) -> Tuple[torch.Tensor, ...]:
        return op.q, op.s

    def restore(self, tensors: Sequence[torch.Tensor]) -> Packed:
        q, s = tensors
        return Packed(q, s)

    def save_weight(self, w: torch.Tensor, op: WeightOperand) -> Tuple[torch.Tensor, ...]:
        # the column half of the forward's one ``pack_weight`` launch: the backward packs no weight
        if op.bwd is None:
            raise ValueError(
                "A6W6 save_weight: the weight was packed without its backward operand (want_bwd=False)"
            )
        return op.bwd.q, op.bwd.s

    def weight_bwd(self, saved: Sequence[torch.Tensor]) -> Packed:
        q, s = saved
        return Packed(q, s)
