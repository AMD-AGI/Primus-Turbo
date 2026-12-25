###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Torch-only stand-ins for the A6W4 kernels the fused ops call, for host tests that run a whole op (autograd, ``torch.compile``)
on CPU tensors.

The stand-ins keep what the ops depend on: every pack is the real bytes' shape (E2M1 codes two to a byte ``[rows, cols / 2]``
and E8M0 scales ``[rows, cols / 32]`` of a pack along the columns), the column pack of a tensor is the pack of its
transpose, a GEMM contracts the packs' columns, a leg pack applies ``gelu_tanh`` (torch's, on the bf16 pre-activation) before
packing, and the two-source gradient pack applies torch's ``gelu_backward`` before packing. The quantizer is a plain
per-32-block power-of-two scaling onto the E2M1 grid, with no Hadamard: it is lossy and deterministic, which is all a
bitwise comparison of two compositions of the same primitives needs. It says nothing about the real kernels' numerics.

``install`` puts the stand-ins where the kernel set imports its kernels from and registers CPU kernels for the custom ops
(which are registered for CUDA only), and returns a ``Calls`` recorder. ``reference_block`` is the same math with an explicit
GELU and autograd deriving its backward: what a fused op must reproduce bit for bit.
"""

import importlib
import sys
import types
from collections import Counter
from typing import Callable, List, Optional, Tuple

import torch

import primus_turbo.pytorch.kernels.gemm.gemm_mxfp4_h16_bwd_impl as h16_bwd
import primus_turbo.pytorch.kernels.gemm.linear_act_fp6_a6w4_impl as linear_impl
import primus_turbo.pytorch.kernels.gemm.mlp_proj_fp6_a6w4_impl as proj_impl

BF16 = torch.bfloat16
_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def pack(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``t [R, C]`` -> E2M1 codes ``[R, C / 2]`` and E8M0 scale bytes ``[R, C / 32]`` (uint8), a pack along the columns."""
    x = t.float().contiguous()
    rows, cols = x.shape
    blocks = x.reshape(rows, cols // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(2.0**-100)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-126, 127)
    v = blocks / torch.exp2(exp)
    code = torch.bucketize(v.abs(), _BOUNDS).to(torch.uint8) | ((v < 0).to(torch.uint8) << 3)
    code = code.reshape(rows, cols)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous(), (exp.squeeze(-1) + 127).to(torch.uint8)


def unpack(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The values of a pack, float32 ``[R, C]``."""
    q = q.view(torch.uint8)
    rows = q.shape[0]
    s = s.view(torch.uint8).reshape(rows, -1)  # a pre-quantized weight's scales arrive flat
    code = torch.stack([q & 0xF, q >> 4], -1).reshape(rows, -1)
    mag = _GRID[(code & 7).long()]
    val = torch.where((code & 8) != 0, -mag, mag)
    return val * torch.exp2(s.float() - 127).repeat_interleave(32, dim=1)


def gemm_nt(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a @ b.t()).to(BF16)


class Calls:
    """The calls the stand-ins received, by name, with the shapes of their tensor arguments."""

    def __init__(self):
        self.log: List[Tuple[str, tuple]] = []

    def add(self, name: str, *args) -> None:
        """One call: the shape of each tensor argument given (a sequence of tensors: the tuple of their shapes), an int argument
        as it is."""

        def shape(a):
            if isinstance(a, torch.Tensor):
                return tuple(a.shape)
            if isinstance(a, (list, tuple)) and a and all(isinstance(t, torch.Tensor) for t in a):
                return tuple(tuple(t.shape) for t in a)
            return a

        self.log.append((name, tuple(shape(a) for a in args)))

    def counts(self) -> Counter:
        return Counter(name for name, _ in self.log)

    def shapes(self, name: str) -> List[tuple]:
        return [shapes for n, shapes in self.log if n == name]

    @property
    def names(self) -> List[str]:
        return [n for n, _ in self.log]


def _stand_ins(calls: Calls):
    def rec(name, fn, *shape_args):
        def wrapped(*args, **kwargs):
            calls.add(name, *(args[i] for i in shape_args))
            return fn(*args, **kwargs)

        return wrapped

    def act_dual(x):
        aq, sa = pack(x)
        col, col_s = pack(x.t())
        return aq, sa, col, col_s

    def legs(xs, gelus, biases=None):
        parts = []
        for i, (x, gelu) in enumerate(zip(xs, gelus)):
            if biases is not None and biases[i] is not None:
                x = x + biases[i]
            parts.append(torch.nn.functional.gelu(x, approximate="tanh") if gelu else x)
        return act_dual(torch.cat(parts, 1))

    def gemm_a6w4(aq, wq, sa, sb, n, k, bias=None, **kwargs):
        assert not kwargs, f"the stand-in GEMM has no epilogue ({kwargs})"
        y = gemm_nt(unpack(aq, sa), unpack(wq, sb))
        return y if bias is None else y + bias

    def dual(g, dtype):
        row, row_s = pack(g)
        col, col_s = pack(g.t())
        return row, row_s, col, col_s

    def col(w, dtype):
        return pack(w.t())

    def legs_dgelu(d_qkv, d_act, pre, dtype):
        g = torch.cat([d_qkv, torch.ops.aten.gelu_backward(d_act, pre, approximate="tanh")], 1)
        return (*dual(g, dtype), g.sum(0))

    def fp4_gemm(a_q, a_s, b_q, b_s):
        return gemm_nt(unpack(a_q, a_s), unpack(b_q, b_s))

    quant = types.SimpleNamespace(
        quant_w_a6w4=rec("quant_w", lambda w: pack(w), 0),
        quant_act_a6w4=rec("quant_act", lambda x: pack(x), 0),
    )
    h16 = types.SimpleNamespace(
        flydsl_quant_a6w4_act_dual=rec("act_dual", act_dual, 0),
        flydsl_quant_a6w4_act_dual_legs=rec("legs", legs, 0),
        flydsl_quant_a6w4_act_dual_legs_merged=rec("legs_merged", legs, 0),
        flydsl_quant_mxfp4_h16_dual=rec("dual", dual, 0),
        flydsl_quant_mxfp4_h16_col=rec("w_col", col, 0),
        flydsl_quant_mxfp4_h16_dual_bias_legs_dgelu=rec("legs_dgelu", legs_dgelu, 0, 1, 2),
    )
    gemm = types.SimpleNamespace(gemm_a6w4=rec("gemm", gemm_a6w4, 0, 4, 5))  # aq, n, k
    return quant, h16, gemm, rec("fp4_gemm", fp4_gemm, 0, 2)


_CPU_REGISTERED = []


def _register_cpu_kernels() -> None:
    """CPU kernels for the custom ops that are registered for CUDA only: the plain bodies, once per process."""
    if _CPU_REGISTERED:
        return
    for op, body in (
        (linear_impl.linear_act_fp6_a6w4_fwd_impl, linear_impl._linear_act_fp6_a6w4_fwd),
        (linear_impl.linear_act_fp6_a6w4_bwd_impl, linear_impl._linear_act_fp6_a6w4_bwd),
        (proj_impl.mlp_proj_fp6_a6w4_act_fwd_impl, proj_impl._mlp_proj_fp6_a6w4_act_fwd),
        (proj_impl.mlp_proj_fp6_a6w4_act_bwd_impl, proj_impl._mlp_proj_fp6_a6w4_act_bwd),
        (linear_impl.linear_act_fp6_a6w4_planes_fwd_impl, linear_impl._linear_act_fp6_a6w4_fwd_planes),
        (linear_impl.linear_act_fp6_a6w4_planes_bwd_impl, linear_impl._linear_act_fp6_a6w4_bwd_planes),
        (proj_impl.mlp_proj_fp6_a6w4_act_planes_fwd_impl, proj_impl._mlp_proj_fp6_a6w4_act_fwd_planes),
        (proj_impl.mlp_proj_fp6_a6w4_act_planes_bwd_impl, proj_impl._mlp_proj_fp6_a6w4_act_bwd_planes),
    ):
        op.register_kernel("cpu")(body)
    _CPU_REGISTERED.append(True)


def _put(monkeypatch, dotted: str, stub) -> None:
    package, leaf = dotted.rsplit(".", 1)
    monkeypatch.setitem(sys.modules, dotted, stub)
    monkeypatch.setattr(importlib.import_module(package), leaf, stub, raising=False)


def install(monkeypatch) -> Calls:
    """Install the stand-ins where the A6W4 kernel set imports its kernels from (a test's ``monkeypatch`` undoes it), register the
    CPU kernels of the ops, and return the recorder of the calls they receive."""
    _register_cpu_kernels()
    calls = Calls()
    quant, h16, gemm, fp4_gemm = _stand_ins(calls)
    _put(monkeypatch, "primus_turbo.flydsl.quantization.a6w4_quant", quant)
    _put(monkeypatch, "primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel", h16)
    _put(monkeypatch, "primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned", gemm)
    monkeypatch.setattr(h16_bwd, "_mxfp4_gemm", fp4_gemm)
    return calls


# ── the reference: explicit GELU, autograd derives the backward ───────────────────────────────────────────────


class _RefLinear(torch.autograd.Function):
    """``x @ w.T`` on the stand-in packs, the backward of the A6W4 recipe: both operands of each GEMM are packs of the gradient
    and of the saved tensors. The bias is added outside (autograd's)."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return gemm_nt(unpack(*pack(x)), unpack(*pack(w)))

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        g = g.contiguous()
        dx = gemm_nt(unpack(*pack(g)), unpack(*pack(w.t())))
        dw = gemm_nt(unpack(*pack(g.t())), unpack(*pack(x.t())))
        return dx, dw


def reference_block(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor],
    w_o: torch.Tensor,
    act_features: int,
    attn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """``cat([attn(head), gelu_tanh(pre)], 1) @ w_o.T`` with ``[head | pre] = x @ w.T + bias`` (``bias`` the whole-width ``[N]``
    one, the head's columns zeros, or None): the GELU written out in torch, autograd deriving the backward, on the same
    stand-in packs and GEMMs as the fused ops."""
    y = _RefLinear.apply(x, w)
    if bias is not None:
        y = y + bias
    n_head = y.shape[1] - act_features
    head, pre = y[:, :n_head], y[:, n_head:]
    act = torch.nn.functional.gelu(pre, approximate="tanh")
    return _RefLinear.apply(torch.cat([attn(head), act], 1), w_o)
