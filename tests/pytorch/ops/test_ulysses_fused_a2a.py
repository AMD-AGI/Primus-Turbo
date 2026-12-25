###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ulysses GemmA2A / A2AGemm fused projections against the unfused reference.

Reference: fp32 ``F.linear`` -> Turbo's ``AttentionCPA2AHelper`` packing -> ``all_to_all_single``
-> unpacking, i.e. the ``flash_attn_usp_func`` sequence order.

The pytest entry launches the ``--quick`` suite under torchrun for every world size the node has
GPUs for. The full suite compiles thousands of shape-specialized kernels, which on a cold FlyDSL
cache takes longer than the CI timeout, so it is run by hand:

    pytest tests/pytorch/ops/test_ulysses_fused_a2a.py --dist-only            # quick, all world sizes
    torchrun --nproc_per_node 8 tests/pytorch/ops/test_ulysses_fused_a2a.py   # full

``--backend hipblaslt`` runs the hipBLASLt GEMM_A2A backend (needs ``_hipblaslt_a2a``) against the
fp32 reference and against FLYDSL on the same inputs, at the model GEMM sizes its library carries
solutions for; ``--robust`` runs the long-loop, alternation and late-writer checks instead:

    torchrun --nproc_per_node 4 tests/pytorch/ops/test_ulysses_fused_a2a.py --backend hipblaslt
    torchrun --nproc_per_node 8 tests/pytorch/ops/test_ulysses_fused_a2a.py --backend hipblaslt --robust
"""

import argparse
import itertools
import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.utils import is_gfx950

# (hq, hkv) as multiples of n: GQA 32/8, MHA 40/40, hkv == n (Qwen3 64/4 at n = 4)
HEAD_CONFIGS = {
    "gqa": lambda n: (32, 8),
    "mha": lambda n: (40, 40),
    "hkv_eq_n": lambda n: (16 * n, n),
}


def _split_qkv_reference(qkv, hq, hkv, d, weight_layout):
    lead = qkv.shape[:2]
    if weight_layout == "interleaved":
        qkv = qkv.view(*lead, hkv, hq // hkv + 2, d)
        q = qkv[..., : hq // hkv, :].reshape(*lead, hq, d)
        return q, qkv[..., hq // hkv, :], qkv[..., hq // hkv + 1, :]
    q, k, v = torch.split(qkv, [hq * d, hkv * d, hkv * d], dim=-1)
    return q.reshape(*lead, hq, d), k.reshape(*lead, hkv, d), v.reshape(*lead, hkv, d)


def _helper(b, seq, hq, hkv, d, n, qkv_format):
    from primus_turbo.pytorch.ops.attention.usp.attention_a2a_helper import (
        get_attention_cp_a2a_helper,
    )

    return get_attention_cp_a2a_helper(b, seq, hq, hkv, d, d, 0 if qkv_format == "sbhd" else 1, n)


def _a2a(t, group):
    """all_to_all_single with autograd: the reference backward is the mirrored all-to-all."""
    from torch.distributed.nn.functional import all_to_all_single

    return all_to_all_single(torch.empty_like(t), t.contiguous(), group=group)


def reference_qkv_gemm_a2a(x, w_qkv, hq, hkv, d, group, qkv_format, weight_layout):
    n = group.size()
    s_local, b = x.shape[:2] if qkv_format == "sbhd" else x.shape[1::-1]
    helper = _helper(b, s_local * n, hq, hkv, d, n, qkv_format)
    qkv = F.linear(x, w_qkv)
    q, k, v = _split_qkv_reference(qkv, hq, hkv, d, weight_layout)
    return helper.splits_qkv_after_a2a(_a2a(helper.combine_qkv_before_a2a(q, k, v), group))


def reference_a2a_o_gemm(o, w_o, residual, group, qkv_format):
    n = group.size()
    if qkv_format == "sbhd":
        seq, b, heads, d = o.shape
    else:
        b, seq, heads, d = o.shape
    helper = _helper(b, seq, heads * n, heads * n, d, n, qkv_format)
    o_gathered = helper.reshape_o_after_a2a(_a2a(helper.reshape_o_before_a2a(o), group))
    y = F.linear(o_gathered.reshape(*o_gathered.shape[:2], -1), w_o)
    return y if residual is None else y + residual


# (case tag, tensor) -> max abs error seen on this rank
_MAX_ERR = {}
# relative L2 bound of the chained-layer checks: bf16 rounding of the output is ~2e-3
_REL_L2 = 2e-2


def _close(name, out, ref, failures, tag, scale=None, rel_l2=None):
    """bf16 allclose; ``scale`` (default ``|ref|``) is what ``rtol`` is relative to, e.g. the summed
    magnitudes when ``ref`` is a sum of terms that cancel. ``rel_l2``: also require
    ``||out - ref|| / ||ref|| <= rel_l2``, which a stale or misplaced block raises to about the square
    root of its share of the tensor while accumulation order leaves it at bf16 rounding."""
    from tests.pytorch.test_utils import get_tolerances

    tol = get_tolerances(torch.bfloat16)
    if out.shape != ref.shape:
        failures.append(f"{tag} {name}: shape {tuple(out.shape)} != {tuple(ref.shape)}")
        return
    scale = ref.float().abs() if scale is None else scale
    diff = (out.float() - ref.float()).abs()
    key = (tag.split(" call ")[0], name)
    _MAX_ERR[key] = max(_MAX_ERR.get(key, 0.0), diff.max().item())
    if rel_l2 is not None:
        # margin of the per-element bound (1 = on the bound) and the relative L2 error
        ratio = (diff / (tol["atol"] + tol["rtol"] * scale)).max().item()
        key_r = (key[0], f"{name} tol_ratio")
        _MAX_ERR[key_r] = max(_MAX_ERR.get(key_r, 0.0), ratio)
        err = (diff.norm() / ref.float().norm().clamp_min(1e-30)).item()
        key_l = (key[0], f"{name} rel_l2")
        _MAX_ERR[key_l] = max(_MAX_ERR.get(key_l, 0.0), err)
        if err > rel_l2:
            failures.append(f"{tag} {name}: relative L2 error {err:.3g} > {rel_l2}")
    excess = diff - tol["atol"] - tol["rtol"] * scale
    if (excess > 0).any():
        i = excess.argmax().item()
        failures.append(
            f"{tag} {name}: max abs err {diff.max().item():.4g}, {(excess > 0).sum().item()} elements out of "
            f"tolerance, worst got {out.flatten()[i].item():.5g} expected {ref.flatten()[i].item():.5g}"
        )


def _randn(*shape, seed, scale=1.0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=gen).mul_(scale).bfloat16()


def _fp32_leaf(t):
    return t.detach().float().requires_grad_()


def _abs_leaf(t):
    return t.detach().float().abs().requires_grad_()


def _rewrite_in_place(w, seed):
    """New values written through another tensor over ``w``'s storage, as an optimizer updating its
    parameter buffer does: ``w._version`` does not move, so no cache may key on it."""
    version = w._version
    alias = torch.empty(0, dtype=w.dtype, device=w.device)
    alias.set_(w.untyped_storage(), w.storage_offset(), w.shape, w.stride())
    alias.copy_(_randn(*w.shape, seed=seed, scale=0.02))
    assert w._version == version


def _flydsl_twin(t):
    """A bf16 leaf with ``t``'s values for the FLYDSL run of a HIPBLASLT case."""
    return t.detach().clone().requires_grad_(t.requires_grad)


def check_qkv(
    group, hq, hkv, d, b, s_local, hidden, qkv_format, weight_layout, repeats, failures, backend=None
):
    from primus_turbo.pytorch.ops.attention.ulysses_fused_a2a import ulysses_qkv_gemm_a2a

    rank = group.rank()
    hblt = backend is BackendType.HIPBLASLT
    w_qkv = _randn((hq + 2 * hkv) * d, hidden, seed=1234, scale=0.02).requires_grad_()
    tag = f"[qkv hq={hq} hkv={hkv} d={d} b={b} s/n={s_local} {qkv_format} {weight_layout}]"
    for it in range(repeats):
        shape = (s_local, b, hidden) if qkv_format == "sbhd" else (b, s_local, hidden)
        x = _randn(*shape, seed=100 * it + rank).requires_grad_()
        if it:
            _rewrite_in_place(w_qkv, seed=1234 + it)
        w_qkv.grad = None
        args = (hq, hkv, d, group, qkv_format, weight_layout)
        outs = ulysses_qkv_gemm_a2a(x, w_qkv, *args, backend=backend)
        x_ref, w_ref = _fp32_leaf(x), _fp32_leaf(w_qkv)
        refs = reference_qkv_gemm_a2a(x_ref, w_ref, hq, hkv, d, group, qkv_format, weight_layout)
        grads = [_randn(*r.shape, seed=7 * it + 31 * j + rank) for j, r in enumerate(refs)]
        for name, out, ref in zip("qkv", outs, refs):
            _close(name, out, ref, failures, f"{tag} call {it}")
        torch.autograd.backward(outs, grads)
        torch.autograd.backward(refs, [g.float() for g in grads])
        _close("dx", x.grad, x_ref.grad, failures, f"{tag} call {it}")
        _close("dw_qkv", w_qkv.grad, w_ref.grad, failures, f"{tag} call {it}")
        if hblt:
            x_f, w_f = _flydsl_twin(x), _flydsl_twin(w_qkv)
            outs_f = ulysses_qkv_gemm_a2a(x_f, w_f, *args)
            for name, out, ref in zip("qkv", outs, outs_f):
                _close(f"{name} vs flydsl", out, ref, failures, f"{tag} call {it}")
            torch.autograd.backward(outs_f, grads)
            _close("dx vs flydsl", x.grad, x_f.grad, failures, f"{tag} call {it}")
            _close("dw_qkv vs flydsl", w_qkv.grad, w_f.grad, failures, f"{tag} call {it}")


def check_o_gemm(
    group,
    hq,
    d,
    b,
    s_local,
    hidden,
    qkv_format,
    with_residual,
    repeats,
    failures,
    backend=None,
    o_wgrad="concurrent",
    save_o=True,
):
    """``save_o=False``: w_o needs no grad (the forward keeps no o_gathered)."""
    from primus_turbo.pytorch.ops.attention.ulysses_fused_a2a import ulysses_a2a_o_gemm

    n, rank = group.size(), group.rank()
    hblt = backend is BackendType.HIPBLASLT
    w_o = _randn(hidden, hq * d, seed=4321, scale=0.02).requires_grad_(save_o)
    tag = f"[o_proj hq={hq} d={d} b={b} s/n={s_local} {qkv_format} residual={with_residual}"
    tag += f" save_o={save_o} o_wgrad={o_wgrad}]" if hblt else "]"
    seq = s_local * n
    for it in range(repeats):
        o_shape = (seq, b, hq // n, d) if qkv_format == "sbhd" else (b, seq, hq // n, d)
        y_shape = (s_local, b, hidden) if qkv_format == "sbhd" else (b, s_local, hidden)
        o = _randn(*o_shape, seed=200 * it + rank).requires_grad_()
        res = _randn(*y_shape, seed=300 * it + rank).requires_grad_() if with_residual else None
        w_o.grad = None
        kw = dict(backend=backend, o_wgrad=o_wgrad) if hblt else {}
        y = ulysses_a2a_o_gemm(o, w_o, res, group, qkv_format, **kw)
        o_ref, w_ref = _fp32_leaf(o), _fp32_leaf(w_o)
        res_ref = _fp32_leaf(res) if with_residual else None
        y_ref = reference_a2a_o_gemm(o_ref, w_ref, res_ref, group, qkv_format)
        _close("y", y, y_ref, failures, f"{tag} call {it}")
        dy = _randn(*y_shape, seed=400 * it + rank)
        y.backward(dy)
        # HIPBLASLT sbhd dO is a receive-buffer view that later calls overwrite: keep a copy
        do = o.grad.clone()
        y_ref.backward(dy.float())
        _close("do", do, o_ref.grad, failures, f"{tag} call {it}")
        if save_o:
            _close("dw_o", w_o.grad, w_ref.grad, failures, f"{tag} call {it}")
        if with_residual:
            _close("d_residual", res.grad, res_ref.grad, failures, f"{tag} call {it}")
        if hblt:
            o_f, w_f = _flydsl_twin(o), _flydsl_twin(w_o)
            res_f = _flydsl_twin(res) if with_residual else None
            y_f = ulysses_a2a_o_gemm(o_f, w_f, res_f, group, qkv_format)
            _close("y vs flydsl", y, y_f, failures, f"{tag} call {it}")
            y_f.backward(dy)
            _close("do vs flydsl", do, o_f.grad, failures, f"{tag} call {it}")
            if save_o:
                _close("dw_o vs flydsl", w_o.grad, w_f.grad, failures, f"{tag} call {it}")


class _Layer:
    """QKV projection -> elementwise stand-in for attention (``q + k * v`` per GQA group, so dq, dk
    and dv are all non-zero) -> output projection + residual."""

    def __init__(self, group, hq, hkv, d, hidden, qkv_format, seed, backend=None, fan_in_scale=False):
        self.group, self.hq, self.hkv, self.d, self.qkv_format = group, hq, hkv, d, qkv_format
        self.backend = backend
        # fan_in_scale: weights ~ 1/sqrt(fan in), which bounds the growth through the layers at model
        # widths (q + k * v still squares it) instead of a further sqrt(hidden) * 0.02 per projection
        s_qkv, s_o = (hidden**-0.5, (hq * d) ** -0.5) if fan_in_scale else (0.02, 0.02)
        # the relative L2 bound needs activations that do not explode, so only with fan_in_scale
        self.rel_l2 = _REL_L2 if fan_in_scale else None
        self.w_qkv = _randn((hq + 2 * hkv) * d, hidden, seed=seed, scale=s_qkv).requires_grad_()
        self.w_o = _randn(hidden, hq * d, seed=seed + 1, scale=s_o).requires_grad_()

    def _attn(self, q, k, v):
        return q + (k * v).repeat_interleave(self.hq // self.hkv, dim=2)

    def __call__(self, x):
        from primus_turbo.pytorch.ops.attention.ulysses_fused_a2a import (
            ulysses_a2a_o_gemm,
            ulysses_qkv_gemm_a2a,
        )

        args = (self.hq, self.hkv, self.d, self.group, self.qkv_format, "interleaved")
        self.qkv = ulysses_qkv_gemm_a2a(x, self.w_qkv, *args, backend=self.backend)
        self.o = self._attn(*self.qkv)
        for t in self.qkv:
            t.retain_grad()
        # dO as it arrives (HIPBLASLT sbhd: a receive-buffer view a later backward overwrites)
        self.o.register_hook(lambda g: setattr(self, "do", g.clone()))
        return ulysses_a2a_o_gemm(self.o, self.w_o, x, self.group, self.qkv_format, backend=self.backend)

    def check(self, x, y, failures, tag):
        """Each op of ``y = self(x)`` against the fp32 reference fed the same bf16 inputs and grads.
        ``rtol`` is relative to the summed magnitudes of each output's terms (the same references fed
        ``|inputs|`` and ``|grads|``): elements that are sums of many cancelling terms (deep layers,
        long sequences) differ from fp32 by accumulation order alone by much more than
        ``rtol * |ref|``. That bound is loose for long sums (``dw``: K = all tokens), so with
        ``fan_in_scale`` every tensor also has to meet a relative L2 bound, which a stale or misplaced
        block fails."""
        group, fmt = self.group, self.qkv_format
        args = (self.hq, self.hkv, self.d, group, fmt, "interleaved")
        x_ref, wq_ref, wo_ref = _fp32_leaf(x), _fp32_leaf(self.w_qkv), _fp32_leaf(self.w_o)
        x_abs, wq_abs, wo_abs = _abs_leaf(x), _abs_leaf(self.w_qkv), _abs_leaf(self.w_o)
        refs = reference_qkv_gemm_a2a(x_ref, wq_ref, *args)
        refs_abs = reference_qkv_gemm_a2a(x_abs, wq_abs, *args)
        for name, out, ref, mag in zip("qkv", self.qkv, refs, refs_abs):
            _close(name, out, ref, failures, tag, scale=mag.detach(), rel_l2=self.rel_l2)
        torch.autograd.backward(refs, [t.grad.float() for t in self.qkv])
        torch.autograd.backward(refs_abs, [t.grad.float().abs() for t in self.qkv])
        o_ref, res_ref = _fp32_leaf(self.o), _fp32_leaf(x)
        o_abs, res_abs = _abs_leaf(self.o), _abs_leaf(x)
        y_ref = reference_a2a_o_gemm(o_ref, wo_ref, res_ref, group, fmt)
        y_abs = reference_a2a_o_gemm(o_abs, wo_abs, res_abs, group, fmt)
        _close("y", y, y_ref, failures, tag, scale=y_abs.detach(), rel_l2=self.rel_l2)
        y_ref.backward(y.grad.float())
        y_abs.backward(y.grad.float().abs())
        _close("do", self.do, o_ref.grad, failures, tag, scale=o_abs.grad, rel_l2=self.rel_l2)
        # autograd sums the two dx terms in bf16; they cancel in deep layers, where dy has grown
        dx_ref, dx_mag = x_ref.grad + res_ref.grad, x_abs.grad + res_abs.grad
        _close("dx", x.grad, dx_ref, failures, tag, scale=dx_mag, rel_l2=self.rel_l2)
        _close("dw_qkv", self.w_qkv.grad, wq_ref.grad, failures, tag, scale=wq_abs.grad, rel_l2=self.rel_l2)
        _close("dw_o", self.w_o.grad, wo_ref.grad, failures, tag, scale=wo_abs.grad, rel_l2=self.rel_l2)


def check_scenarios(
    group, failures, hq=32, hkv=8, d=128, b=2, s_local=300, hidden=1024, backend=None, fan_in_scale=False
):
    """Chained layers and a non-default stream."""
    rank = group.rank()
    for qkv_format in ("sbhd", "bshd"):
        shape = (s_local, b, hidden) if qkv_format == "sbhd" else (b, s_local, hidden)
        layers = [
            _Layer(group, hq, hkv, d, hidden, qkv_format, 10 * i, backend, fan_in_scale) for i in range(3)
        ]

        # back to back layers: every op of a layer overlaps the bank / flag reuse of the previous one
        xs = [_randn(*shape, seed=500 + rank).requires_grad_()]
        for layer in layers:
            xs.append(layer(xs[-1]))
            xs[-1].retain_grad()
        xs[-1].backward(_randn(*shape, seed=600 + rank))
        for i, layer in enumerate(layers):
            layer.check(xs[i], xs[i + 1], failures, f"[layers {qkv_format}] layer {i}")

        layer = layers[0]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            layer.w_qkv.grad = layer.w_o.grad = None
            x = _randn(*shape, seed=700 + rank).requires_grad_()
            y = layer(x)
            y.retain_grad()
            y.backward(_randn(*shape, seed=800 + rank))
        torch.cuda.current_stream().wait_stream(side)
        layer.check(x, y, failures, f"[side stream {qkv_format}]")


def _poison_banks(group):
    """Fill both recv banks of every workspace with bf16 NaN: a kernel that reads a recv row before
    its producer wrote it this epoch (or a padding row into a live output) shows up as NaN."""
    from primus_turbo.flydsl.fused_collective_gemm.workspace import (
        _WORKSPACES,
        FLAG_BYTES,
    )

    torch.cuda.synchronize()
    dist.barrier(group=group)
    for ws in _WORKSPACES.values():
        banks = ws.symm_mem.get_buffer(ws.rank, (ws.bank_bytes,), torch.int16, storage_offset=FLAG_BYTES // 2)
        banks.fill_(0x7FC0)
    torch.cuda.synchronize()
    dist.barrier(group=group)


def check_poisoned(group, failures, hq=32, hkv=8, d=128, b=2, s_local=300, hidden=1024):
    """Forward + backward of both ops, the banks poisoned before every call."""
    for qkv_format in ("sbhd", "bshd"):
        for it in range(2):
            # s/n = 512: dw tiles inside the A2AGemm
            for s in (s_local, 512):
                _poison_banks(group)
                check_qkv(group, hq, hkv, d, b, s, hidden, qkv_format, "interleaved", 1, failures)
            # GLM-4.7 widths: the blocks copy the own rows before the dgrad tiles
            _poison_banks(group)
            check_qkv(group, 96, 8, 128, 1, 512, 5120, qkv_format, "interleaved", 1, failures)
            # MiniMax-M2.5 widths: the same with few wgrad tiles, after 128-row dgrad tiles
            _poison_banks(group)
            check_qkv(group, 48, 8, 128, 1, 512, 3072, qkv_format, "interleaved", 1, failures)
            _poison_banks(group)
            check_o_gemm(group, hq, d, b, s_local, hidden, qkv_format, True, 1, failures)


# HIPBLASLT: (hq, hkv, d, hidden) of the model GEMMs the hipBLASLt A2A library has solutions for,
# always 8192 tokens per rank ((s/n, b) below), so every layout runs the same GEMM sizes
HBLT_MODELS = {
    "qwen3_30b_a3b": (32, 4, 128, 2048),
    "llama3_70b": (64, 8, 128, 8192),
}
HBLT_TOKENS = {"sbhd": (8192, 1), "bshd": (4096, 2)}


def _hblt_models(n):
    return {k: v for k, v in HBLT_MODELS.items() if v[0] % n == 0 and v[1] % n == 0}


def _no_solution(e):
    return "no " in str(e) and "solution" in str(e)


def run_hipblaslt_suite(group, failures, notes):
    """HIPBLASLT against the fp32 reference and against FLYDSL on the same inputs."""
    H = BackendType.HIPBLASLT
    for name, (hq, hkv, d, hidden) in _hblt_models(group.size()).items():
        for qkv_format, (s_local, b) in HBLT_TOKENS.items():
            for weight_layout in ("interleaved", "concat"):
                check_qkv(group, hq, hkv, d, b, s_local, hidden, qkv_format, weight_layout, 2, failures, H)
            for with_residual in (True, False):
                for save_o, o_wgrad in ((False, "concurrent"), (True, "serial"), (True, "concurrent")):
                    check_o_gemm(
                        group,
                        hq,
                        d,
                        b,
                        s_local,
                        hidden,
                        qkv_format,
                        with_residual,
                        1,
                        failures,
                        backend=H,
                        o_wgrad=o_wgrad,
                        save_o=save_o,
                    )
    # chained layers and a side stream (channel, receive-slot and handle reuse across call sites)
    hq, hkv, d, hidden = next(iter(_hblt_models(group.size()).values()))
    check_scenarios(group, failures, hq, hkv, d, 1, 8192, hidden, backend=H, fan_in_scale=True)
    # a small shape: whether the library carries a solution is reported, not required
    try:
        n = group.size()
        check_qkv(group, 16 * n, n, 128, 1, 512, 1024, "sbhd", "interleaved", 1, failures, H)
    except RuntimeError as e:
        if not _no_solution(e):
            raise
        notes.append(f"small shape (s/n=512, hidden=1024): {e}")


def _run_layer(layer, x, dy):
    """One forward + backward of ``layer``; the outputs and grads, copied."""
    x = x.detach().clone().requires_grad_()
    layer.w_qkv.grad = layer.w_o.grad = None
    y = layer(x)
    y.backward(dy)
    out = dict(zip("qkv", (t.detach().clone() for t in layer.qkv)))
    out.update(y=y.detach(), dx=x.grad, do=layer.do, dw_qkv=layer.w_qkv.grad, dw_o=layer.w_o.grad)
    return out


def _compare(out, ref, failures, tag, x, dy):
    """HIPBLASLT against FLYDSL. ``y`` (GEMM + residual ``x``) and ``dx`` (autograd's ``dx_qkv + dy``)
    add the residual path to a GEMM term that the two backends round differently (accumulation order;
    where the residual cancels most of it, that rounding is large next to ``|ref|``): ``rtol`` is
    relative to the sum of both terms' magnitudes there, twice over, since each backend's result is
    within the bf16 tolerance of the exact value (``dx``: the GEMM's rounding and autograd's bf16 add
    each give up to one ulp, on both sides)."""
    x, dy = x.float(), dy.float()
    scales = {
        "y": 2 * ((ref["y"].float() - x).abs() + x.abs()),
        "dx": 2 * ((ref["dx"].float() - dy).abs() + dy.abs()),
    }
    for name in ref:
        _close(f"{name} vs flydsl", out[name], ref[name], failures, tag, scale=scales.get(name))


class _LateBWriter:
    """Delays rank ``late``'s B writes (forward o_proj, backward QKV) with a sleep kernel queued just
    before them, so the peers reach the A2AGemm barrier first."""

    def __init__(self, group, late, cycles=50_000_000):
        from primus_turbo.pytorch.ops.attention import _ulysses_hipblaslt as hb

        self.ctx, self.late, self.cycles = hb._context(group), late, cycles
        self.rank = group.rank()

    def __enter__(self):
        orig = self.ctx.b_buffer

        def b_buffer(site, numel):
            if self.rank == self.late:
                torch.cuda._sleep(self.cycles)
            return orig(site, numel)

        self.ctx.b_buffer = b_buffer
        return self

    def __exit__(self, *exc):
        del self.ctx.b_buffer


def run_hipblaslt_robust(group, failures, iters):
    """Long loop (receive slots, channels and B reused, a new staging every call), alternation with
    FLYDSL, and a late B writer on every rank in turn, all against FLYDSL on the same inputs."""
    n, rank = group.size(), group.rank()
    hq, hkv, d, hidden = next(iter(_hblt_models(n).values()))
    s_local, b = HBLT_TOKENS["sbhd"]
    shape = (s_local, b, hidden)
    layer_h = _Layer(group, hq, hkv, d, hidden, "sbhd", 10, BackendType.HIPBLASLT)
    layer_f = _Layer(group, hq, hkv, d, hidden, "sbhd", 10)

    def inputs(seed):
        return _randn(*shape, seed=seed * n + rank), _randn(*shape, seed=(seed + 7919) * n + rank)

    for it in range(iters):
        x, dy = inputs(it)
        out = _run_layer(layer_h, x, dy)
        if it % 100 == 0 or it == iters - 1:
            _compare(out, _run_layer(layer_f, x, dy), failures, f"[loop] call {it}", x, dy)
            if rank == 0:
                print(f"loop {it + 1}/{iters}", flush=True)
    for it in range(100):
        x, dy = inputs(100_000 + it)
        out = _run_layer(layer_h, x, dy)
        _compare(out, _run_layer(layer_f, x, dy), failures, f"[alternate] call {it}", x, dy)
    for late in range(n):
        x, dy = inputs(200_000 + late)
        with _LateBWriter(group, late):
            out = _run_layer(layer_h, x, dy)
        _compare(out, _run_layer(layer_f, x, dy), failures, f"[late B writer rank {late}]", x, dy)


def _report(group, failures, notes, label):
    n, rank = group.size(), group.rank()
    gathered = [None] * n
    dist.all_gather_object(gathered, (failures, notes, _MAX_ERR), group=group)
    if rank == 0:
        merged = {}
        for _, _, errs in gathered:
            for key, v in errs.items():
                merged[key] = max(merged.get(key, 0.0), v)
        for (tag, name), v in sorted(merged.items()):
            print(f"maxerr {tag} {name} {v:.4g}")
        for note in sorted({note for _, ns, _ in gathered for note in ns}):
            print(f"note: {note}")
        all_failures = [f"rank {r}: {f}" for r, (fs, _, _) in enumerate(gathered) for f in fs]
        print("\n".join(all_failures) if all_failures else f"{label}: all cases passed (n={n})")
    return not any(fs for fs, _, _ in gathered)


def run_suite(quick):
    group = dist.group.WORLD
    n = group.size()
    rank = group.rank()
    failures = []
    head_names = ["gqa"] if quick else list(HEAD_CONFIGS)
    dims = [128] if quick else [64, 128]
    batches = [1] if quick else [1, 2]
    formats = ["sbhd"] if quick else ["sbhd", "bshd"]
    layouts = ["interleaved"] if quick else ["interleaved", "concat"]
    # s/n = 300 is not a multiple of any tile (separate wgrad); 512 runs the dw tiles in the A2AGemm
    # where the rank's QKV columns divide by 256
    for head_name, d, b, qkv_format, weight_layout, s_local in itertools.product(
        head_names, dims, batches, formats, layouts, [300, 512]
    ):
        hq, hkv = HEAD_CONFIGS[head_name](n)
        if hq % n or hkv % n:
            continue
        check_qkv(group, hq, hkv, d, b, s_local, 1024, qkv_format, weight_layout, 3, failures)
    for head_name, d, b, qkv_format, with_residual in itertools.product(
        head_names, dims, batches, formats, [True] if quick else [True, False]
    ):
        hq, _ = HEAD_CONFIGS[head_name](n)
        if hq % n:
            continue
        check_o_gemm(group, hq, d, b, 300, 1024, qkv_format, with_residual, 3, failures)
    # GLM-4.7 widths: over two waves of dw tiles (1120 QKV, 960 o_proj) change both launch orders
    check_qkv(group, 96, 8, 128, 1, 512, 5120, "sbhd", "interleaved", 2, failures)
    check_o_gemm(group, 96, 128, 1, 512, 5120, "sbhd", True, 2, failures)
    # Llama-70B widths: more GEMM tiles than CUs, GEMM-bound launch (256-row tiles, K walk in step)
    check_qkv(group, 64, 8, 128, 1, 1024, 8192, "sbhd", "interleaved", 1, failures)
    check_o_gemm(group, 64, 128, 1, 2048, 8192, "bshd", True, 1, failures)
    # long sequence, narrow QKV (M > K): a wave of GEMM tiles after the longer wgrad tiles
    check_qkv(group, 16, 8, 64, 1, 4096, 4096, "sbhd", "interleaved", 2, failures)
    check_scenarios(group, failures)
    check_poisoned(group, failures)

    gathered = [None] * n
    dist.all_gather_object(gathered, failures, group=group)
    if rank == 0:
        all_failures = [f"rank {r}: {f}" for r, fs in enumerate(gathered) for f in fs]
        print("\n".join(all_failures) if all_failures else f"ulysses fused a2a: all cases passed (n={n})")
    return not any(gathered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--backend", choices=("flydsl", "hipblaslt"), default="flydsl")
    parser.add_argument("--robust", action="store_true", help="hipblaslt: loop / alternation / late writer")
    parser.add_argument("--iters", type=int, default=1000, help="--robust loop length")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    if args.backend == "flydsl":
        ok = run_suite(args.quick)
    else:
        group, failures, notes = dist.group.WORLD, [], []
        if args.robust:
            run_hipblaslt_robust(group, failures, args.iters)
        else:
            run_hipblaslt_suite(group, failures, notes)
        ok = _report(group, failures, notes, f"ulysses fused a2a hipblaslt{' robust' if args.robust else ''}")
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if ok else 1)


@pytest.mark.multigpu
@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the Ulysses FlyDSL kernels need gfx950"
)
# A cold FlyDSL cache takes minutes per world size to compile its kernels; allow the subprocess timeout.
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_ulysses_fused_a2a(world_size):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={world_size}",
        __file__,
        "--quick",
    ]
    from tests.pytorch.test_utils import child_process_env

    result = subprocess.run(cmd, cwd=repo_root, env=child_process_env(), timeout=1800)
    assert result.returncode == 0


@pytest.mark.multigpu
@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the hipBLASLt A2A library is built for gfx950"
)
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_ulysses_fused_a2a_hipblaslt(world_size):
    from primus_turbo.pytorch.ops.attention import _ulysses_hipblaslt as hb

    try:
        hb.load_extension()
    except RuntimeError as e:
        pytest.skip(str(e))
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"needs {world_size} GPUs")
    if not _hblt_models(world_size):
        pytest.skip(f"no model shape divides by {world_size}")
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={world_size}",
        __file__,
        "--backend",
        "hipblaslt",
    ]
    result = subprocess.run(cmd, cwd=repo_root, env={**os.environ, "PYTHONPATH": repo_root}, timeout=3600)
    assert result.returncode == 0


class _FakeGroup:
    def size(self):
        return 2

    def rank(self):
        return 0


def test_hipblaslt_backend_without_extension_raises(monkeypatch):
    """Asking for HIPBLASLT without the extension raises at the call; it never falls back."""
    from primus_turbo.pytorch.ops.attention import _ulysses_hipblaslt as hb
    from primus_turbo.pytorch.ops.attention.ulysses_fused_a2a import (
        _resolve_backend,
        ulysses_a2a_o_gemm,
        ulysses_qkv_gemm_a2a,
    )

    monkeypatch.setattr(hb, "_ext", None)
    monkeypatch.setitem(sys.modules, hb._EXT_NAME, None)
    group = _FakeGroup()
    hq, hkv, d, hidden = 8, 2, 64, 64
    x = torch.zeros(4, 1, hidden)
    w_qkv = torch.zeros((hq + 2 * hkv) * d, hidden)
    with pytest.raises(RuntimeError, match="PRIMUS_TURBO_HIPBLASLT_A2A_PREFIX"):
        ulysses_qkv_gemm_a2a(x, w_qkv, hq, hkv, d, group, backend=BackendType.HIPBLASLT)
    o = torch.zeros(8, 1, hq // 2, d)
    w_o = torch.zeros(hidden, hq * d)
    with pytest.raises(RuntimeError, match="PRIMUS_TURBO_HIPBLASLT_A2A_PREFIX"):
        ulysses_a2a_o_gemm(o, w_o, None, group, backend=BackendType.HIPBLASLT)
    assert _resolve_backend(None) is BackendType.FLYDSL
    assert _resolve_backend(BackendType.FLYDSL) is BackendType.FLYDSL
    with pytest.raises(ValueError):
        _resolve_backend(BackendType.TRITON)
    with pytest.raises(ValueError, match="o_wgrad"):
        ulysses_a2a_o_gemm(o, w_o, None, group, o_wgrad="later")


if __name__ == "__main__":
    main()
