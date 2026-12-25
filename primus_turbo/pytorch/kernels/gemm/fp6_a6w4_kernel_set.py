###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The A6W4 kernel set: MXFP6 (E2M3) activations x MXFP4 (E2M1) weights, MXFP4 backward, every operand on the
block-diagonal 16-point Hadamard along its contraction axis (``gemm_fp6_a6w4_impl`` has the recipe and the operand rules).

What each role primitive runs (``flydsl.quantization`` and ``flydsl.gemm`` modules, imported by name when a primitive first
runs, so importing this module loads no FlyDSL kernel; every option is an argument and no environment variable selects a
kernel here)::

    pack_act   one plain leg   ``a6w4_quant.quant_act_a6w4``, or with the column operand
                               ``mxfp4_h16_quant_kernel.flydsl_quant_a6w4_act_dual`` (one read of x)
               other legs      ``flydsl_quant_a6w4_act_dual_legs`` (GELU and a bias per leg in the packer, any row stride,
                               one joined output); with ``merged_legs`` ``flydsl_quant_a6w4_act_dual_legs_merged``
    pack_weight                ``a6w4_quant.quant_w_a6w4`` (forward operand only: ``bwd`` is None whatever is asked)
    weight_bwd                 ``flydsl_quant_mxfp4_h16_col`` on the weight ``save_weight`` handed over (the weight itself:
                               the backward packs its operand after the gradient's, as ``gemm_fp6`` does under this recipe);
                               for a weight that arrived pre-quantized (below) the dgrad pack it holds, no launch
    fprop      the GEMM        ``gemm_a6w4_kernel_tuned.gemm_a6w4`` (a bias in its epilogue); with an activation asked and
               alone           the GELU-dual epilogue (``gelu=True, keep_preact=True, act_rounded=False``) when the kernel
                               says it can host the store (``gelu_dual_eligible``)
    pack_grad  plain           ``flydsl_quant_mxfp4_h16_dual``
               GELU'           ``flydsl_quant_mxfp4_h16_dual_bias_dgelu`` (gelu_tanh'(pre) * grad, packed without being
                               assembled; the column sums, f32 atomics, are the bias gradient)
               plain + GELU'   ``flydsl_quant_mxfp4_h16_dual_bias_legs_dgelu``: the gradient is the two column blocks
                               ``[plain | gelu_tanh'(pre) * grad]`` of one ``[M, N]`` (a producer whose last columns are
                               an activation), packed in one launch without the concatenation or the derivative
                               written; each source and ``pre`` may have any row stride; one column-sum vector over ``N``
    dgrad, wgrad               ``gemm_mxfp4_h16_bwd_impl._mxfp4_gemm`` (the stock MXFP4 GEMM, FLYDSL pinned)

Numerics this set carries (the compositions do not): the bias is in the GEMM's epilogue, so ``Fprop.out`` is the biased
pre-activation and ``Fprop.grad_bias`` is None (the dGELU pack takes no bias input). With the epilogue taken the GELU starts
from the f32 sum before that bf16 rounding (``act_rounded=False``); the pack of a leg that carries a bias does the same, so a
declined store (below) agrees with a taken one up to the epilogue's GELU against torch's. A consumer that joins several legs
gets each leg as the bf16 pre-activation, bias already in it (``alone=False``).

The epilogue is a hint the kernel may decline for a shape its tiles cannot host (``gelu_dual_eligible``). ``fprop`` then never
calls the epilogue GEMM: with no store the kernel does not honour ``keep_preact`` (its C is the GELU of the sum, not the
pre-activation the backward differentiates). It runs the plain GEMM, returns ``out = y + bias`` (bf16, one rounding of
``f32(y) + bias``, the very bytes the taken store keeps) and the leg ``(y, GELU, bias)``: the consumer's pack reads the
bias-free ``y`` and adds the bias in f32 before its GELU. A call that ``gelu_dual_eligible`` said the store fits and that
attaches no packs raises ``RuntimeError``: the two are one function of the shape, so that is a kernel bug, and falling through
would run the GEMM twice. The taken path hands back the pre-activation without its ``a6w4_dual`` attribute: the tensor is
saved for the backward, and an attribute on it would keep the consumer's packs alive until then.

A weight that arrives pre-quantized (``gemm_fp6_a6w4_prequant_impl``: the packs of an FSDP2 gather, or of the planes of a flat
bucket) is packed by nobody here: its forward pack is the ``WeightOperand`` an op body builds from the bytes it holds
(``Packed(wq, sb)``, the bytes ``quant_w_a6w4`` writes), and ``weight_bwd`` is handed the two bytes tensors of its dgrad pack
instead of the weight and returns them typed as ``flydsl_quant_mxfp4_h16_col`` returns them. The kernels that run on them are
the ones that run on packs this set made, so the results are the bytes of the same op on the bf16 weight.

Not built (no caller yet): ``segmented_legs``, a ``wgrad`` that writes into a caller's buffer, a plain gradient pack that
also finishes a bias gradient (``gemm_fp6`` runs ``dual_bias`` itself), a two-source pack of any other pair than
``(plain, GELU')``; each is a flag that is False here (or no argument) and a refusal in the primitive that would need it. The
bias gradient of the dGELU packs comes from f32 atomics, so it is not run-to-run deterministic; no Turbo op has a
deterministic-mode switch for it.
"""

from typing import Optional, Sequence, Tuple

import torch

from primus_turbo.pytorch.core.low_precision import float4_e2m1fn_x2
from primus_turbo.pytorch.kernels.gemm import gemm_mxfp4_h16_bwd_impl as _h16_bwd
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

__all__ = ["A6W4KernelSet"]


class A6W4KernelSet:
    """It holds no config and no plan (the A6W4 recipe has no layouts to choose), so an op body makes one per call. One
    launch option: ``merged_legs`` packs the legs of a consumer that joins two (``[o | activation]``) in ONE launch
    (``flydsl_quant_a6w4_act_dual_legs_merged``, byte-identical to the one-launch-per-leg packer it replaces; any other leg
    count runs the per-leg packer) instead of one launch per leg."""

    name = "A6W4"
    caps = Caps(
        act_in_pack=frozenset({ActKind.GELU_TANH}),
        act_grad_in_pack=frozenset({ActKind.GELU_TANH}),
        joined_legs=True,
        segmented_legs=False,
        two_source_grad_pack=True,
        epilogue_act=True,
        wgrad_into=False,
    )

    def __init__(self, *, merged_legs: bool = False):
        self.merged_legs = merged_legs

    # the kernel modules, imported when a primitive first runs (importing this module loads none of them)
    @staticmethod
    def _gemm():
        from primus_turbo.flydsl.gemm import gemm_a6w4_kernel_tuned

        return gemm_a6w4_kernel_tuned

    @staticmethod
    def _quant():
        from primus_turbo.flydsl.quantization import a6w4_quant

        return a6w4_quant

    @staticmethod
    def _h16():
        from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel

        return mxfp4_h16_quant_kernel

    def pack_act(self, legs: Sequence[ActLeg], *, joined: bool, want_col: bool) -> Tuple[ActOperand, ...]:
        if len(legs) > 1 and not joined:
            refuse(self.name, "segmented_legs", "several legs are packed as one joined operand (joined=True)")
        for leg in legs:
            if leg.kind is not ActKind.NONE and leg.kind not in self.caps.act_in_pack:
                refuse(self.name, "act_in_pack", f"the activation {leg.kind.name} is not applied in the pack")
        if len(legs) == 1 and legs[0].kind is ActKind.NONE and legs[0].bias is None:
            x = legs[0].t
            if want_col:
                # One read of x gives the forward pack and the weight gradient's column pack.
                aq, sa, col, col_s = self._h16().flydsl_quant_a6w4_act_dual(x)
                return (ActOperand(Packed(aq, sa), Packed(col, col_s)),)
            aq, sa = self._quant().quant_act_a6w4(x)
            return (ActOperand(Packed(aq, sa), None),)
        xs = tuple(leg.t for leg in legs)
        gelus = tuple(leg.kind is ActKind.GELU_TANH for leg in legs)
        biases = tuple(leg.bias for leg in legs) if any(leg.bias is not None for leg in legs) else None
        # no row-only mode: the column pack is written whether or not it is wanted
        h16 = self._h16()
        pack = (
            h16.flydsl_quant_a6w4_act_dual_legs_merged
            if self.merged_legs
            else h16.flydsl_quant_a6w4_act_dual_legs
        )
        aq, sa, col, col_s = pack(xs, gelus, biases)
        return (ActOperand(Packed(aq, sa), Packed(col, col_s)),)

    def pack_weight(self, w: torch.Tensor, *, want_bwd: bool) -> WeightOperand:
        # ``want_bwd`` is not read: the dgrad operand is packed in the backward (``weight_bwd``), after the gradient's pack
        wq, sb = self._quant().quant_w_a6w4(w)
        return WeightOperand(Packed(wq, sb), None)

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
        gemm = self._gemm()
        if act is ActKind.NONE:
            return Fprop(gemm.gemm_a6w4(a.q, w.q, a.s, w.s, n, k, bias), None, None)
        if act not in self.caps.act_in_pack:
            refuse(self.name, "act_in_pack", f"the activation {act.name} is not applied in the pack")
        if not alone:
            # the consumer joins this leg with others: the bias in the GEMM's epilogue, the biased bf16 output is the leg
            pre = gemm.gemm_a6w4(a.q, w.q, a.s, w.s, n, k, bias)
            return Fprop(pre, ActLeg(pre, act, None), None)
        m = a.q.shape[0]
        a_pack = 0 if a.q.shape[-1] == k else 1
        if gemm.gelu_dual_eligible(m, n, k, a_pack):
            pre = gemm.gemm_a6w4(
                a.q, w.q, a.s, w.s, n, k, bias, gelu=True, keep_preact=True, act_rounded=False
            )
            packs = pre.__dict__.pop("a6w4_dual", None)
            if packs is None:
                raise RuntimeError(
                    f"A6W4 MLP: gelu_dual_eligible(m={m}, n={n}, k={k}, a_pack={a_pack}) said the GELU-dual store fits, "
                    "but gemm_a6w4(gelu=True) attached no activation packs; the kernel and its eligibility check disagree."
                )
            ready = ActOperand(Packed(packs[0], packs[1]), Packed(packs[2], packs[3]))
            return Fprop(pre, ActLeg(pre, act, None, ready), None)
        y = gemm.gemm_a6w4(a.q, w.q, a.s, w.s, n, k, None)
        pre = y if bias is None else y + bias
        return Fprop(pre, ActLeg(y, act, bias), None)

    def pack_grad(self, legs: Sequence[GradLeg], *, want_bias_grad: bool) -> GradOperand:
        if len(legs) == 2:
            return self._pack_grad_two_sources(legs[0], legs[1])
        if len(legs) != 1:
            refuse(self.name, "two_source_grad_pack", "the gradient is packed from one or two sources")
        leg = legs[0]
        if leg.kind is ActKind.NONE:
            if want_bias_grad:
                refuse(
                    self.name,
                    "plain gradient pack with a bias gradient",
                    "only the dGELU pack finishes one here",
                )
            g_row, g_row_s, g_col, g_col_s = self._h16().flydsl_quant_mxfp4_h16_dual(
                leg.grad, float4_e2m1fn_x2
            )
            return GradOperand(Packed(g_row, g_row_s), Packed(g_col, g_col_s), ())
        if leg.kind not in self.caps.act_grad_in_pack:
            refuse(
                self.name, "act_grad_in_pack", f"the derivative of {leg.kind.name} is not applied in the pack"
            )
        if leg.pre is None or leg.bias is not None:
            raise ValueError(
                "A6W4 gradient pack: the dGELU pack differentiates the saved biased pre-activation and takes no bias "
                f"input (pre given: {leg.pre is not None}, bias given: {leg.bias is not None})"
            )
        # The column sums come out of the pack (f32 atomics), whether or not the caller wants them.
        r1, r1_s, c1, c1_s, grad_bias = self._h16().flydsl_quant_mxfp4_h16_dual_bias_dgelu(
            leg.grad, leg.pre, float4_e2m1fn_x2
        )
        return GradOperand(Packed(r1, r1_s), Packed(c1, c1_s), (grad_bias,))

    def _pack_grad_two_sources(self, head: GradLeg, act: GradLeg) -> GradOperand:
        """``[head.grad | gelu_tanh'(act.pre) * act.grad]`` in one launch: the plain source first, the GELU one last."""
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
            raise ValueError("A6W4 gradient pack: the plain source takes no pre-activation and no bias")
        if act.pre is None or act.bias is not None:
            raise ValueError(
                "A6W4 gradient pack: the dGELU pack differentiates the saved biased pre-activation and takes no bias "
                f"input (pre given: {act.pre is not None}, bias given: {act.bias is not None})"
            )
        # The column sums come out of the pack (f32 atomics), whether or not the caller wants them.
        r, r_s, c, c_s, grad_bias = self._h16().flydsl_quant_mxfp4_h16_dual_bias_legs_dgelu(
            head.grad, act.grad, act.pre, float4_e2m1fn_x2
        )
        return GradOperand(Packed(r, r_s), Packed(c, c_s), (grad_bias,))

    def dgrad(self, g_row: Packed, w_bwd: Packed) -> torch.Tensor:
        # A[rows, c] x B[cols, c]^T on MXFP4 packs, canonical scales (the module attribute: a test or a tap can replace it)
        return _h16_bwd._mxfp4_gemm(g_row.q, g_row.s, w_bwd.q, w_bwd.s)

    def wgrad(
        self,
        g_col: Packed,
        a_col: Packed,
        *,
        into: Optional[torch.Tensor] = None,
        overwrite: Optional[bool] = None,
    ) -> Optional[torch.Tensor]:
        if into is not None:
            refuse(self.name, "wgrad_into", "its weight gradients are returned, not written into a buffer")
        return _h16_bwd._mxfp4_gemm(g_col.q, g_col.s, a_col.q, a_col.s)

    def finish_bias_grad(self, g: GradOperand) -> Optional[torch.Tensor]:
        # the dGELU pack finished it (f32 atomics): nothing is left to do after the GEMMs
        return g.bias_grads[0] if g.bias_grads else None

    def saved(self, op: Packed) -> Tuple[torch.Tensor, ...]:
        # the bytes: different producers type the same pack as fp4 / e8m0 / uint8
        return op.q.view(torch.uint8), op.s.view(torch.uint8)

    def restore(self, tensors: Sequence[torch.Tensor]) -> Packed:
        q, s = tensors
        return Packed(q.view(float4_e2m1fn_x2), s.view(torch.float8_e8m0fnu))

    def save_weight(self, w: torch.Tensor, op: WeightOperand) -> Tuple[torch.Tensor, ...]:
        # the weight itself, the caller's tensor (no copy): the dgrad operand is packed in the backward
        return (w,)

    def weight_bwd(self, saved: Sequence[torch.Tensor]) -> Packed:
        if len(saved) == 2:
            # a weight that arrived pre-quantized: the two uint8 tensors of its dgrad pack (as ``saved`` returns an operand's), no launch
            return self.restore(saved)
        (w,) = saved
        w_col, w_col_s = self._h16().flydsl_quant_mxfp4_h16_col(w, float4_e2m1fn_x2)
        return Packed(w_col, w_col_s)
