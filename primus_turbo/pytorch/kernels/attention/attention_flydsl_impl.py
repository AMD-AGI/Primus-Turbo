###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""FlyDSL flash-attention forward/backward impls (THD varlen and SBHD), gfx950 / MI355X.

Bottom-right causal, GQA, D in {64, 128}, bf16; non-causal (full attention) too, the
backward on dense square SBHD only. The forward bakes softmax_scale to 1/sqrt(D); the
backward takes it explicitly. Mirrors the ``attention_aiter_impl`` /
``attention_triton_impl`` layer -- dispatch and autograd wiring belong to the caller.
"""

import functools
import math
from typing import Optional, Tuple

import torch

from primus_turbo.flydsl.attention.flash_attn_bwd import (
    _noncausal_unsupported,
    flydsl_varlen_backward,
)
from primus_turbo.flydsl.attention.flash_attn_fwd import (
    build_flash_attn_dualwave_swp_module,
)
from primus_turbo.flydsl.attention.sbhd_strides import (
    contiguous_strides,
    flat,
    in_place,
    strided_unsupported,
    strides_of,
)
from primus_turbo.flydsl.utils.attn_helper import (
    SCORE_BOUND_HEAD_DIM_MAX,
    SCORE_BOUND_KV_CHUNKS,
)
from primus_turbo.triton.attention.score_bound import k_sq_norm_max


def _score_bound(k, head_dim):
    """Key half of the Cauchy-Schwarz reference bound, or None where the kernel keeps the exact per-tile maximum and the streaming read of K would be pure overhead."""
    if head_dim > SCORE_BOUND_HEAD_DIM_MAX:
        return None
    return k_sq_norm_max(k, SCORE_BOUND_KV_CHUNKS)


# Custom ops so a compiled caller sees opaque nodes instead of tracing into FlyDSL's JIT
# build (which shells out and takes locks) -- a graph break there is what fullgraph=True
# forbids. cudagraph_unsafe because the kernels keep module-level state a capture would
# strand in the graph pool; without it max-autotune fails on live pool pointers.
_custom_op = functools.partial(torch.library.custom_op, tags=(torch._C.Tag.cudagraph_unsafe,))


def _eager_custom_op(name):
    """Register the kernel as a custom op, and call it directly when nothing is tracing."""

    def register(fn):
        op = _custom_op(name, mutates_args=(), device_types="cuda")(fn)

        @functools.wraps(fn)
        def call(*args):
            if torch.compiler.is_compiling():
                return op(*args)
            if args[0].get_device() != torch.cuda.current_device():
                with torch.cuda.device(args[0].device):
                    return fn(*args)
            return fn(*args)

        call.register_fake = op.register_fake
        return call

    return register


_CURRENT_STREAMS = {}


def _current_stream():
    """``torch.cuda.current_stream()``, without rebuilding the wrapper every launch."""
    device = torch.cuda.current_device()
    key = (device, torch._C._cuda_getCurrentRawStream(device))
    stream = _CURRENT_STREAMS.get(key)
    if stream is None:
        stream = torch.cuda.current_stream(device)
        _CURRENT_STREAMS[key] = stream
    return stream


def _check_bwd(
    q, k, v, softmax_scale, causal, window_size, sink, num_heads_q, head_dim, sbhd=False, deterministic=False
):
    """Shared backward preconditions; returns (softmax_scale, normalized left window)."""
    if not causal:
        assert sbhd, "flydsl flash-attn backward: non-causal is SBHD only"
        assert tuple(int(w) for w in window_size) == (-1, -1), (
            f"flydsl flash-attn backward: non-causal takes no window, got {window_size}"
        )
    if sbhd:
        why = flydsl_sbhd_strided_unsupported(
            q, k, v, causal, window_size, sink, deterministic, backward=True
        )
        assert why is None, (
            f"SBHD tensors must be contiguous, or strided views the non-causal kernels read in place: {why}"
        )
    assert head_dim in (64, 128), f"flydsl flash-attn backward supports D in (64,128), got {head_dim}"
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    wl, wr = window_size
    assert wr in (0, -1), "only left-window (W,0) / full (-1,-1) supported"
    if sink is not None:
        assert sink.dtype == torch.float32 and sink.numel() == num_heads_q, "sink must be fp32 [Hq]"
    return softmax_scale, (wl if wl >= 0 else -1)


def flydsl_sbhd_strided_unsupported(
    q, k, v, causal, window_size=(-1, -1), sink=None, deterministic=False, backward=True
):
    """Why the gfx950 kernels cannot take these SBHD q / k / v ([S, B, H, D]) in place (None: they can).

    Contiguous SBHD: always (every kernel). A strided view (unit-stride head dim, e.g. q / k / v split from one fused
    QKV projection): the non-causal forward and backward read it through its strides, so the call must be
    non-causal and each view must satisfy ``sbhd_strides.strided_unsupported`` (the base's alignment is checked
    again inside the ops, which copy a misaligned view). The causal kernels bake contiguous SBHD."""
    if q.is_contiguous() and k.is_contiguous() and v.is_contiguous():
        return None
    if causal:
        return "strided SBHD: non-causal only"
    for name, t in (("q", q), ("k", k), ("v", v)):
        # base alignment: the ops (eager) check it; this gate also runs while torch.compile traces the op
        why = strided_unsupported(tuple(t.shape), t.stride(), None)
        if why is not None:
            return f"{name}: {why}"
    return None


def flydsl_noncausal_bwd_unsupported(q, k, deterministic=False):
    """Why the non-causal backward cannot take these SBHD tensors ([S, B, H, D]), or None."""
    Sq, B, Hq, D = q.shape
    Skv, _, Hkv, _ = k.shape
    return _noncausal_unsupported(B, Sq, Skv, Hq, Hkv, D, -1, True, bool(deterministic))


def _check_fwd(q, k, v, softmax_scale, causal, window_size, sink, num_heads_q, head_dim, sbhd=False):
    """Shared forward preconditions; returns the normalized left window."""
    if not causal:
        # The left window is a causal-path feature of the kernel; a non-causal build ignores it.
        assert tuple(int(w) for w in window_size) == (-1, -1), (
            f"flydsl flash-attn forward: non-causal takes no window, got {window_size}"
        )
    assert q.dtype == torch.bfloat16, "flydsl flash-attn forward is bf16 only"
    if sbhd:
        why = flydsl_sbhd_strided_unsupported(q, k, v, causal, window_size, sink, backward=False)
        assert why is None, (
            f"SBHD tensors must be contiguous, or strided views the non-causal kernels read in place: {why}"
        )
    assert head_dim in (64, 128), f"flydsl flash-attn forward supports D in (64,128), got {head_dim}"
    if softmax_scale is not None:
        assert abs(softmax_scale - 1.0 / math.sqrt(head_dim)) < 1e-6, (
            "flydsl flash-attn forward bakes softmax_scale=1/sqrt(D)"
        )
    wl, wr = window_size
    assert wr in (0, -1), "only left-window (W,0) / full (-1,-1) supported"
    if sink is not None:
        assert sink.dtype == torch.float32 and sink.numel() == num_heads_q, "sink must be fp32 [Hq]"
    return wl if wl >= 0 else -1


def _uniform_shape(cu_seqlens: "torch.Tensor", max_seqlen, total):
    """(batch, S) iff every segment is exactly ``max_seqlen``, else None -- i.e. whether
    the uniform rect16 fast path applies rather than the ragged one.

    Host-only on purpose: segments are <= max_seqlen and sum to ``total``, so the equality
    forces all of them equal. Reading cu_seqlens instead costs a .item() (device sync) on
    every backward call, ~1.1% of the backward wall at the gpt-oss prefill shape.
    """
    B = cu_seqlens.numel() - 1
    S = int(max_seqlen)
    return (B, S) if B * S == int(total) else None


@functools.lru_cache(maxsize=64)
def _fwd_module(
    Hq, Hkv, D, causal, cross_seqlen, emit_lse, window_left, sbhd=False, has_sink=False, in_strides=None
):
    # D in (64,128): stagger-off lifts MFMA utilization, and the raw 8-wave build default
    # halves occupancy. Other head dims keep the build defaults.
    cfg = {}
    if D in (64, 128):
        cfg = dict(waves_per_eu=2, dualwave_swp_enable_stagger=False, block_m=64 if D == 64 else 128)
    return build_flash_attn_dualwave_swp_module(
        num_heads=Hq,
        head_dim=D,
        causal=causal,
        dtype_str="bf16",
        num_kv_heads=Hkv,
        varlen=not sbhd,
        cross_seqlen=cross_seqlen,
        emit_lse=emit_lse,
        window_left=window_left,
        sbhd=sbhd,
        has_sink=has_sink,
        in_strides=in_strides,
        **cfg,
    )


@_eager_custom_op("primus_turbo::flash_attn_varlen_flydsl_forward")
def _varlen_forward_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    window_left: int,
    return_lse: bool,
    sink: Optional[torch.Tensor],
    causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = cu_seqlens_q.numel() - 1
    # Grid tiles by the max per-segment length; equal-length is max_seqlen == per-seg length.
    Sq, Skv = int(max_seqlen_q), int(max_seqlen_k)
    total_q, Hq, D = q.shape
    Hkv = k.shape[1]
    sink = sink.contiguous() if sink is not None else None

    # cross_seqlen only changes the causal build (the diagonal offset); keep one non-causal module.
    mod = _fwd_module(
        Hq, Hkv, D, causal, causal and Sq != Skv, bool(return_lse), window_left, has_sink=sink is not None
    )
    out = torch.empty_like(q)
    stream = _current_stream()
    kw = dict(
        seq_len_kv=Skv,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_k,
        sink=sink,
        score_bound=_score_bound(k, D),
        stream=stream,
    )
    # LSE flows through the DebugCounts slot, [total_q, Hq] fp32. The op returns a fixed
    # number of tensors, so an unwanted LSE comes back empty rather than absent.
    lse = torch.zeros((total_q, Hq) if return_lse else (0,), device=q.device, dtype=torch.float32)
    if return_lse:
        kw["debug_counts"] = lse
    mod(q, k, v, out, B, Sq, **kw)
    return out, lse


@_varlen_forward_op.register_fake
def _varlen_forward_op_fake(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    window_left,
    return_lse,
    sink,
    causal=True,
):
    lse_shape = (q.shape[0], q.shape[1]) if return_lse else (0,)
    return torch.empty_like(q), q.new_empty(lse_shape, dtype=torch.float32)


def flash_attn_varlen_flydsl_forward_impl(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale=None,
    causal=True,
    window_size=(-1, -1),
    return_lse=False,
    sink=None,
):
    """THD forward: q [total_q,Hq,D], k/v [total_kv,Hkv,D] bf16. Ragged is native -- the
    kernel reads each segment from cu_seqlens and applies bottom-right causal per segment
    (``causal=False``: full attention, no window); uniform seqlens are the special case.
    ``sink`` ([Hq] fp32) folds into the softmax denominator. Returns O (and a sink-inclusive LSE [total_q,Hq] fp32 if ``return_lse``)."""
    Hq, D = q.shape[1], q.shape[2]
    assert cu_seqlens_q.numel() == cu_seqlens_k.numel(), "q/k batch mismatch"
    window_left = _check_fwd(q, k, v, softmax_scale, causal, window_size, sink, Hq, D)
    out, lse = _varlen_forward_op(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        window_left,
        bool(return_lse),
        sink,
        bool(causal),
    )
    return (out, lse) if return_lse else out


def _pad_dsink(grads, like):
    """(dq, dk, dv, dsink) from a backward that returns dsink only when it had a sink."""
    return grads[0], grads[1], grads[2], (grads[3] if len(grads) > 3 else like.new_empty((0,)))


@_eager_custom_op("primus_turbo::flash_attn_varlen_flydsl_backward")
def _varlen_backward_op(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    window_left: int,
    sink: Optional[torch.Tensor],
    deterministic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Hq, D = q.shape[1], q.shape[2]
    Hkv = k.shape[1]
    sink = sink.contiguous() if sink is not None else None

    uq = _uniform_shape(cu_seqlens_q, max_seqlen_q, q.shape[0])
    uk = _uniform_shape(cu_seqlens_k, max_seqlen_k, k.shape[0])
    if uq is not None and uk is not None:
        B, Sq = uq
        Bk, Skv = uk
        assert B == Bk, f"q/k batch mismatch ({B} vs {Bk})"
        # rect16 wants head-major [B,Hq,Sq]; left non-contiguous so the -log2e prescale
        # inside the backward materialises it in one pass instead of copy-then-scale.
        lse_bhsq = lse.reshape(B, Sq, Hq).permute(0, 2, 1)
        grads = flydsl_varlen_backward(
            dout.contiguous(),
            q,
            k,
            v,
            out,
            lse_bhsq,
            B,
            Sq,
            Skv,
            Hq,
            Hkv,
            D,
            softmax_scale,
            window_left=window_left,
            sink=sink,
            deterministic=deterministic,
        )
        return _pad_dsink(grads, lse)

    # Sparse block-diagonal (CP): empty q-segs give zero dk/dv but still launch early-exit
    # WGs; when non-empty segs are sparse (~<=1/8), run only those as rect16 sub-problems.
    cq = cu_seqlens_q.cpu().tolist()
    n_seg = len(cq) - 1
    nonempty = [s for s in range(n_seg) if cq[s + 1] > cq[s]]
    n_ne = len(nonempty)
    if sink is None and n_ne * 8 <= n_seg and (n_seg - n_ne) >= 8:
        ck = cu_seqlens_k.cpu().tolist()
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        for s in nonempty:
            q0, q1 = cq[s], cq[s + 1]
            k0, k1 = ck[s], ck[s + 1]
            lq, lk = q1 - q0, k1 - k0
            # lse is packed [total_q,Hq]; rect16 wants head-major [B=1,Hq,Sq].
            lse_bhsq = lse[q0:q1].reshape(1, lq, Hq).permute(0, 2, 1)
            dqs, dks, dvs = flydsl_varlen_backward(
                dout[q0:q1].contiguous(),
                q[q0:q1],
                k[k0:k1],
                v[k0:k1],
                out[q0:q1],
                lse_bhsq,
                1,
                lq,
                lk,
                Hq,
                Hkv,
                D,
                softmax_scale,
                window_left=window_left,
                deterministic=deterministic,
            )
            dq[q0:q1] = dqs
            dk[k0:k1] = dks
            dv[k0:k1] = dvs
        return dq, dk, dv, lse.new_empty((0,))

    # Ragged / block-causal: per-segment [tok_base,tok_end) from cu_seqlens.
    B = cu_seqlens_q.numel() - 1
    Bk = cu_seqlens_k.numel() - 1
    assert B == Bk, f"q/k batch mismatch ({B} vs {Bk})"
    max_sq, max_skv = int(max_seqlen_q), int(max_seqlen_k)
    grads = flydsl_varlen_backward(
        dout.contiguous(),
        q,
        k,
        v,
        out,
        lse,
        B,
        max_sq,
        max_skv,
        Hq,
        Hkv,
        D,
        softmax_scale,
        window_left=window_left,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_k,
        max_seqlen_q=max_sq,
        max_seqlen_kv=max_skv,
        deterministic=deterministic,
    )
    return _pad_dsink(grads, lse)


@_varlen_backward_op.register_fake
def _varlen_backward_op_fake(
    dout,
    q,
    k,
    v,
    out,
    lse,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale,
    window_left,
    sink,
    deterministic,
):
    dsink_shape = (q.shape[1],) if sink is not None else (0,)
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        lse.new_empty(dsink_shape, dtype=torch.float32),
    )


def flash_attn_varlen_flydsl_backward_impl(
    dout,
    q,
    k,
    v,
    out,
    lse,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale=None,
    causal=True,
    window_size=(-1, -1),
    sink=None,
    deterministic=False,
):
    """Deterministic 16x16x32 THD backward. ``lse`` is packed [total_q,Hq] fp32 as the
    forward emits it. Returns dQ, dK/dV (and dsink [Hq] fp32 with a ``sink``, uniform path
    only -- dQ/dK/dV are sink-agnostic since the saved LSE already includes it)."""
    Hq, D = q.shape[1], q.shape[2]
    softmax_scale, window_left = _check_bwd(q, k, v, softmax_scale, causal, window_size, sink, Hq, D)
    dq, dk, dv, dsink = _varlen_backward_op(
        dout,
        q,
        k,
        v,
        out,
        lse,
        cu_seqlens_q,
        cu_seqlens_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        softmax_scale,
        window_left,
        sink,
        bool(deterministic),
    )
    return (dq, dk, dv, dsink) if dsink.numel() else (dq, dk, dv)


@_eager_custom_op("primus_turbo::flash_attn_sbhd_flydsl_forward")
def _sbhd_forward_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_left: int,
    return_lse: bool,
    sink: Optional[torch.Tensor],
    causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    Sq, B, Hq, D = q.shape
    Skv, _, Hkv, _ = k.shape
    sink = sink.contiguous() if sink is not None else None
    # strided q / k / v (non-causal): read in place through their strides; a view the kernel cannot address
    # (e.g. a misaligned base, which the dispatch gate cannot see) is copied
    in_strides = None
    if causal:
        q, k, v = (t.contiguous() for t in (q, k, v))
    else:
        q, k, v = (in_place(t) for t in (q, k, v))
    score_bound = _score_bound(k, D)  # from the [S, B, H, D] view (D 64 only; copies a strided K)
    if not causal:
        sts = tuple(strides_of(t) for t in (q, k, v))
        if any(x is not None for x in sts):
            in_strides = tuple(
                x if x is not None else contiguous_strides(B, h, D) for x, h in zip(sts, (Hq, Hkv, Hkv))
            )
            q, k, v = (flat(t) for t in (q, k, v))

    mod = _fwd_module(
        Hq,
        Hkv,
        D,
        causal,
        causal and Sq != Skv,
        bool(return_lse),
        window_left,
        sbhd=True,
        has_sink=sink is not None,
        in_strides=in_strides,
    )
    out = torch.empty((Sq, B, Hq, D), dtype=q.dtype, device=q.device)  # contiguous SBHD whatever q's strides
    stream = _current_stream()
    # SBHD seq-step strides live in the runtime stride args; the SBHD trait fixes the
    # per-batch base to H*D (strided q / k / v: their strides are the build's, O keeps these).
    kw = dict(
        seq_len_kv=Skv,
        stride_q_n=B * Hq * D,
        stride_kv_n=B * Hkv * D,
        sink=sink,
        score_bound=score_bound,
        stream=stream,
    )
    lse = torch.empty((B * Sq, Hq) if return_lse else (0,), device=q.device, dtype=torch.float32)
    if return_lse:
        kw["debug_counts"] = lse
    mod(q, k, v, out, B, Sq, **kw)
    return out, lse


@_sbhd_forward_op.register_fake
def _sbhd_forward_op_fake(q, k, v, window_left, return_lse, sink, causal=True):
    Sq, B, Hq, _ = q.shape
    lse_shape = (B * Sq, Hq) if return_lse else (0,)
    # contiguous SBHD whatever q's strides (a strided view's empty_like need not be)
    return q.new_empty(q.shape), q.new_empty(lse_shape, dtype=torch.float32)


def flash_attn_sbhd_flydsl_forward_impl(
    q,
    k,
    v,
    softmax_scale=None,
    causal=True,
    window_size=(-1, -1),
    return_lse=False,
    sink=None,
):
    """SBHD forward: q [Sq,B,Hq,D], k/v [Skv,B,Hkv,D] bf16. No permute/copy -- the kernel
    addresses SBHD via a compile-time trait plus a runtime seq-step stride. Returns O (and
    LSE [B*Sq,Hq] fp32 when ``return_lse``)."""
    Hq, D = q.shape[2], q.shape[3]
    window_left = _check_fwd(q, k, v, softmax_scale, causal, window_size, sink, Hq, D, sbhd=True)
    out, lse = _sbhd_forward_op(q, k, v, window_left, bool(return_lse), sink, bool(causal))
    return (out, lse) if return_lse else out


@_eager_custom_op("primus_turbo::flash_attn_sbhd_flydsl_backward")
def _sbhd_backward_op(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    window_left: int,
    sink: Optional[torch.Tensor],
    deterministic: bool,
    causal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Sq, B, Hq, D = q.shape
    Skv, _, Hkv, _ = k.shape
    sink = sink.contiguous() if sink is not None else None

    grads = flydsl_varlen_backward(
        dout,
        q,
        k,
        v,
        out,
        lse,
        B,
        Sq,
        Skv,
        Hq,
        Hkv,
        D,
        softmax_scale,
        window_left=window_left,
        sbhd=True,
        sink=sink,
        deterministic=deterministic,
        causal=causal,
    )
    dsink = grads[3] if len(grads) > 3 else lse.new_empty((0,))
    return grads[0], grads[1], grads[2], dsink


@_sbhd_backward_op.register_fake
def _sbhd_backward_op_fake(
    dout, q, k, v, out, lse, softmax_scale, window_left, sink, deterministic, causal=True
):
    dsink_shape = (q.shape[2],) if sink is not None else (0,)
    return (
        q.new_empty(q.shape),
        k.new_empty(k.shape),
        v.new_empty(v.shape),
        lse.new_empty(dsink_shape, dtype=torch.float32),
    )


def flash_attn_sbhd_flydsl_backward_impl(
    dout,
    q,
    k,
    v,
    out,
    lse,
    softmax_scale=None,
    causal=True,
    window_size=(-1, -1),
    sink=None,
    deterministic=False,
):
    """SBHD 16x16x32 backward; ``lse`` is [B,Hq,Sq] fp32 natural-log. SBHD is addressed natively,
    with no permute or copy. ``deterministic`` puts dQ on the reproducible split-K path instead of
    the atomic image (causal only: ``causal=False`` always accumulates dQ by atomics, see
    ``flydsl_noncausal_bwd_unsupported``). Returns dQ, dK/dV (and dsink [Hq] fp32 with a ``sink``).

    Non-causal: q / k / v / dout may be strided [S, B, H, D] views (``flydsl_sbhd_strided_unsupported``), read in
    place; dQ / dK / dV are contiguous SBHD."""
    Hq, D = q.shape[2], q.shape[3]
    softmax_scale, window_left = _check_bwd(
        q, k, v, softmax_scale, causal, window_size, sink, Hq, D, sbhd=True, deterministic=deterministic
    )
    if not causal:
        why = flydsl_noncausal_bwd_unsupported(q, k, deterministic)
        assert why is None, f"flydsl flash-attn backward, non-causal: {why}"
    dq, dk, dv, dsink = _sbhd_backward_op(
        dout if not causal else dout.contiguous(),  # the non-causal backward reads a strided dO in place
        q,
        k,
        v,
        out,
        lse,
        softmax_scale,
        window_left,
        sink,
        bool(deterministic),
        bool(causal),
    )
    return (dq, dk, dv, dsink) if sink is not None else (dq, dk, dv)
