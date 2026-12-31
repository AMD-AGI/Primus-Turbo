###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Bottom-right causal flash attention on packed THD tensors of equal-length sequences, FlyDSL, gfx950: the
entries ``fwd`` and ``bwd``.

The host side of ``flash_attn_varlen_flydsl_{forward,backward}_impl`` of main's
``primus_turbo/pytorch/kernels/attention/attention_flydsl_impl.py`` (see ``provenance`` in the manifest) for the
calls main's backend gate (``VarlenAttnFwdFlydslBackend.can_handle``) takes: every sequence of q, and every one
of k, of one length. What that gate and the impl check is turned into ValueError raised before anything is
launched; the backward takes main's uniform path (its ragged and sparse-CP paths are for calls the gate
refuses). The custom-op registration and autograd stay in the front end. The kernels (``flash_attn_fwd.py``,
``flash_attn_bwd.py``) and their helpers are this Cell's own copies.

The two entries are one Cell because ``bwd`` consumes what ``fwd`` saved: the output and its LSE, packed
``[total_q, Hq]`` float32, natural log and sink-inclusive.
"""

import contextlib
import functools
import math

import torch

from .attn_helper import SCORE_BOUND_HEAD_DIM_MAX, SCORE_BOUND_KV_CHUNKS
from .flash_attn_bwd import flydsl_varlen_backward
from .flash_attn_fwd import build_flash_attn_dualwave_swp_module
from .score_bound import k_sq_norm_max

HEAD_DIMS = (64, 128)
# Narrowest left window the backward is correct on (main's _MIN_FLYDSL_WINDOW): below one 64-row q block a
# band is narrower than the block and the dQ reduce sums workspace the body never wrote.
MIN_WINDOW = 64
# main's windowed backward returns a NaN or irreproducible dQ when the causal offset sk - sq is off the 64-row
# grid (measured on gfx950 at offsets 1, 2, 66 and 500; main's own test notes it as a known issue). A window
# is taken only on that grid, unless it covers every key (then the backward runs as full causal).
WINDOW_OFFSET_MULTIPLE = 64
# The claimed ranges (manifest ``shapes``); the entry refuses calls outside them.
MAX_BATCH = 16
MAX_SEQ = 16384
MAX_HEADS = 128
MAX_GROUP = 256
# q and k each under 2 GiB. main's SBHD kernels pass a byte count as a 32-bit argument and raise struct.error
# from 2**31 bytes on (measured on gfx950: right at 0.49 * 2**32, raising at 0.51, 0.98, 1.0 and 1.02 * 2**32); the
# THD backward's dQ workspace (one |dQ| per 128- or 256-key band, kept per shape) no longer fits a 288 GB GPU there.
MAX_TENSOR_BYTES = 1 << 31  # exclusive


def _gqa_ok(hq, hk, d):
    """main's _gqa_group_ok: Hq / Hkv a power of two in [1, 256], and Hq * D a multiple of 128 (the fused dQ
    reduce of the backward tiles 2 * Hq * D)."""
    if hk <= 0 or hq % hk:
        return False
    g = hq // hk
    return 1 <= g <= MAX_GROUP and g & (g - 1) == 0 and (hq * d) % 128 == 0


def _window_left(window_size):
    """The normalized left window (-1: none) of ``window_size``; ValueError for what the kernels lack."""
    try:
        wl, wr = (int(w) for w in window_size)
    except (TypeError, ValueError):
        raise ValueError(f"window_size must be a pair of ints, got {window_size!r}") from None
    if wr not in (0, -1):
        raise ValueError(f"only a left window (W, 0) or none (-1, -1) / (-1, 0), got {window_size!r}")
    if 0 <= wl < MIN_WINDOW:
        raise ValueError(f"a left window must be at least {MIN_WINDOW} keys wide, got {wl}")
    return wl if wl >= 0 else -1


def _check_window_offset(window_left, sq, skv):
    """ValueError for a left window that the backward computes wrong: see WINDOW_OFFSET_MULTIPLE."""
    if 0 <= window_left < skv - 1 and (skv - sq) % WINDOW_OFFSET_MULTIPLE:
        raise ValueError(
            f"a left window needs sk - sq to be a multiple of {WINDOW_OFFSET_MULTIPLE} (got sq={sq}, sk={skv}): "
            "the backward's dQ is wrong off that grid"
        )


def _check_scale(softmax_scale, d):
    """The kernels bake softmax_scale = 1/sqrt(D); None or that value only. Returns it."""
    scale = 1.0 / math.sqrt(d)
    if softmax_scale is not None:
        if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)):
            raise ValueError(f"softmax_scale must be a number or None, got {softmax_scale!r}")
        if abs(float(softmax_scale) - scale) >= 1e-6:
            raise ValueError(
                f"softmax_scale must be 1/sqrt(D) = {scale} (baked into the kernels), got {softmax_scale}"
            )
    return scale


def _check_sink(sink, hq, device):
    if sink is None:
        return None
    if (
        not isinstance(sink, torch.Tensor)
        or sink.dtype != torch.float32
        or sink.numel() != hq
        or sink.ndim != 1
    ):
        raise ValueError(f"sink must be a float32 tensor [Hq] = [{hq}]")
    if sink.device != device:
        raise ValueError(f"sink must be on {device}, not {sink.device}")
    return sink.contiguous()


def _check_call(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
    """(B, Sq, Skv, Hq, Hkv, D) of packed q [B * Sq, Hq, D], k / v [B * Skv, Hkv, D]; ValueError otherwise."""
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor) or t.ndim != 3:
            raise ValueError(f"{name} must be a 3-D torch tensor [tokens, heads, head dim]")
        if not t.is_cuda or t.device != q.device:
            raise ValueError(f"{name} must be on the GPU of q ({q.device}), not {t.device}")
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be bfloat16, not {t.dtype}")
        # The kernels address rows at a stride of heads * head dim: a strided view would be read wrongly.
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous (packed rows)")
    for name, cu in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if not isinstance(cu, torch.Tensor) or cu.ndim != 1 or cu.dtype != torch.int32:
            raise ValueError(f"{name} must be a 1-D int32 tensor [B + 1]")
        if cu.device != q.device or not cu.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {q.device}")
    total_q, hq, d = q.shape
    total_k, hk, dk = k.shape
    if dk != d or tuple(v.shape) != tuple(k.shape):
        raise ValueError(
            f"shapes must be q [total_q, Hq, D], k and v [total_k, Hkv, D]; got q {tuple(q.shape)}, "
            f"k {tuple(k.shape)}, v {tuple(v.shape)}"
        )
    b = cu_seqlens_q.numel() - 1
    if b < 1 or cu_seqlens_k.numel() - 1 != b:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must describe the same number (>= 1) of sequences")
    try:
        sq, skv = int(max_seqlen_q), int(max_seqlen_k)
    except (TypeError, ValueError):
        raise ValueError("max_seqlen_q and max_seqlen_k must be ints") from None
    # Sequences are no longer than max_seqlen and sum to the total, so these equalities say that every one of
    # them has that length: the calls main's gate takes, which the uniform backward computes. Host only.
    if b * sq != total_q or b * skv != total_k:
        raise ValueError(
            "every sequence of q must be max_seqlen_q long and every one of k max_seqlen_k long (total = B * max); "
            f"got B={b}, total_q={total_q}, max_seqlen_q={sq}, total_k={total_k}, max_seqlen_k={skv}"
        )
    if d not in HEAD_DIMS:
        raise ValueError(f"head dim must be one of {HEAD_DIMS} (and the same for q, k and v), got {d}")
    if not (1 <= b <= MAX_BATCH and 1 <= sq <= MAX_SEQ and 1 <= skv <= MAX_SEQ and hq <= MAX_HEADS):
        raise ValueError(
            f"b in [1, {MAX_BATCH}], sq and sk in [1, {MAX_SEQ}], hq in [1, {MAX_HEADS}]; got b={b}, sq={sq}, "
            f"sk={skv}, hq={hq}"
        )
    if max(q.numel(), k.numel()) * 2 >= MAX_TENSOR_BYTES:
        raise ValueError(
            f"q and k must each be under {MAX_TENSOR_BYTES} bytes; got q {q.numel() * 2}, k {k.numel() * 2}"
        )
    if sq > skv:
        raise ValueError(
            f"sq must not exceed sk (bottom-right causal leaves rows {skv}..{sq - 1} with no key)"
        )
    if not _gqa_ok(hq, hk, d):
        raise ValueError(
            f"Hq / Hkv must be a power of two in [1, {MAX_GROUP}] and Hq * D a multiple of 128; got Hq={hq}, "
            f"Hkv={hk}, D={d}"
        )
    return b, sq, skv, hq, hk, d


def _score_bound(k, head_dim):
    """Key half of the Cauchy-Schwarz reference bound, or None where the kernel keeps the exact per-tile maximum
    and the streaming read of K would be pure overhead."""
    if head_dim > SCORE_BOUND_HEAD_DIM_MAX:
        return None
    return k_sq_norm_max(k, SCORE_BOUND_KV_CHUNKS)


@functools.lru_cache(maxsize=64)
def _fwd_module(Hq, Hkv, D, causal, cross_seqlen, emit_lse, window_left, sbhd=False, has_sink=False):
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
        **cfg,
    )


# The GPU of this process's compiled kernels. The launchers here and FlyDSL's own JIT cache key compiled code
# by shape, not by device, and a kernel loaded on one GPU does not launch on another: in main a forward compiled on
# one GPU and then called on a second fails to launch there (FlyDSL prints hipErrorInvalidDevice, the call returns
# an unwritten output, and the next torch call raises). So every call of a process runs on the GPU of its first.
_PROCESS_GPU = None


def _on_gpu(device):
    """The context to launch on ``device`` in: ValueError when it is not the GPU of the process's first call
    (recorded on the first); the device made current only when it is not (as main's custom-op wrapper does)."""
    global _PROCESS_GPU
    index = device.index if device.index is not None else torch.cuda.current_device()
    if _PROCESS_GPU is None:
        _PROCESS_GPU = index
    elif index != _PROCESS_GPU:
        raise ValueError(
            f"this process runs these kernels on cuda:{_PROCESS_GPU} (its first call); a call on cuda:{index} "
            "cannot launch the code compiled there: one GPU per process"
        )
    return contextlib.nullcontext() if index == torch.cuda.current_device() else torch.cuda.device(index)


_CURRENT_STREAMS = {}


def _current_stream(device):
    """``torch.cuda.current_stream(device)``, without rebuilding the wrapper every launch."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, torch._C._cuda_getCurrentRawStream(index))
    stream = _CURRENT_STREAMS.get(key)
    if stream is None:
        stream = torch.cuda.current_stream(index)
        _CURRENT_STREAMS[key] = stream
    return stream


def fwd(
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
    """Forward: q [B * Sq, Hq, D], k / v [B * Skv, Hkv, D], contiguous bfloat16 on one gfx950 GPU, B sequences of
    Sq (q) and Skv (k) tokens each, cu_seqlens_q = [0, Sq, 2 Sq, ...], cu_seqlens_k likewise (int32).

    Returns ``out`` [B * Sq, Hq, D] (new, contiguous), and with ``return_lse`` also ``(out, lse)``, lse
    [B * Sq, Hq] float32, natural log, sink-inclusive. Enqueued on torch's current stream of q's GPU. Raises
    ValueError, launching nothing, for every call outside the manifest's ``contract``."""
    b, sq, skv, hq, hk, d = _check_call(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    if causal is not True:
        raise ValueError("only bottom-right causal attention (causal=True)")
    window_left = _window_left(window_size)
    _check_window_offset(window_left, sq, skv)
    _check_scale(softmax_scale, d)
    sink = _check_sink(sink, hq, q.device)
    with _on_gpu(q.device):
        # Grid tiles by the max per-segment length; equal-length is max_seqlen == per-seg length.
        mod = _fwd_module(
            hq, hk, d, True, sq != skv, bool(return_lse), window_left, has_sink=sink is not None
        )
        out = torch.empty_like(q)
        kw = dict(
            seq_len_kv=skv,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_k,
            sink=sink,
            score_bound=_score_bound(k, d),
            stream=_current_stream(q.device),
        )
        lse = None
        if return_lse:
            # zero-filled as main's (torch.zeros); the kernel writes every row of an equal-length batch.
            lse = torch.zeros((b * sq, hq), device=q.device, dtype=torch.float32)
            kw["debug_counts"] = lse  # LSE flows through the DebugCounts slot
        mod(q, k, v, out, b, sq, **kw)
    return (out, lse) if return_lse else out


def bwd(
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
    """Backward of ``fwd``: q, k, v, out, lse as ``fwd`` saw and returned them (lse packed [B * Sq, Hq] float32),
    dout [B * Sq, Hq, D] bfloat16 (any strides; made contiguous), and the same cu_seqlens, max_seqlen,
    softmax_scale, window_size and sink as ``fwd``.

    Returns (dq, dk, dv), contiguous and packed like q, k and v, and with a ``sink`` also dsink [Hq] float32.
    ``deterministic`` takes the split-K dQ path, reproducible bit for bit; otherwise dQ may be summed with fp32
    atomics. Enqueued on torch's current stream of q's GPU (some shapes also use a side stream of its own,
    joined before returning). Raises ValueError, launching nothing, for every call outside the ``contract``."""
    b, sq, skv, hq, hk, d = _check_call(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)
    if causal is not True:
        raise ValueError("only bottom-right causal attention (causal=True)")
    window_left = _window_left(window_size)
    _check_window_offset(window_left, sq, skv)
    scale = _check_scale(softmax_scale, d)
    sink = _check_sink(sink, hq, q.device)
    for name, t in (("dout", dout), ("out", out)):
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(q.shape) or t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be bfloat16 of q's shape {tuple(q.shape)}")
        if t.device != q.device:
            raise ValueError(f"{name} must be on {q.device}, not {t.device}")
    if not out.is_contiguous():
        raise ValueError("out must be contiguous, as fwd returned it")
    if (
        not isinstance(lse, torch.Tensor)
        or lse.dtype != torch.float32
        or tuple(lse.shape) != (b * sq, hq)
        or lse.device != q.device
        or not lse.is_contiguous()
    ):
        raise ValueError(f"lse must be contiguous float32 [B * Sq, Hq] = [{b * sq}, {hq}] on {q.device}")
    with _on_gpu(q.device):
        # rect16 wants head-major [B,Hq,Sq]; left non-contiguous so the -log2e prescale
        # inside the backward materialises it in one pass instead of copy-then-scale.
        lse_bhsq = lse.reshape(b, sq, hq).permute(0, 2, 1)
        grads = flydsl_varlen_backward(
            dout.contiguous(),
            q,
            k,
            v,
            out,
            lse_bhsq,
            b,
            sq,
            skv,
            hq,
            hk,
            d,
            scale,
            window_left=window_left,
            sink=sink,
            deterministic=bool(deterministic),
        )
    return tuple(grads) if sink is not None else tuple(grads[:3])
