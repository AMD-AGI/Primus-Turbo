###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)``: ``bwd(dout, q, k, v, out, lse, *, softmax_scale=None)``, the entry of this Cell, for
``hk_mla_bwd`` of ``launch.cpp``::

    int32_t hk_mla_bwd(const void *q, const void *k, const void *v, const void *o, const void *dout,
                       const void *lse, void *nl, void *nd, void *ds, void *dq, void *dk, void *dv,
                       int64_t b, int64_t sq, int64_t skv, int64_t hq, int64_t hkv, float scale,
                       void *stream, char *error, int64_t error_size);

It returns 0 after enqueueing the three kernels on ``stream`` (of the calling thread's current device), or, with a
message in ``error``: 1 for a null buffer and 2 for a problem outside the kernels' rules (both ValueError, as a
Python entry raises), any other value for a HIP failure (RuntimeError).

The binding does what a C function cannot ask a framework, as main's ``attention_hipkittens_gfx1250_mla_impl.py``
and the impl layer of the FlyDSL MLA forward did: it checks the tensors (ValueError, nothing launched), takes the
kernel layout of sbhd storage at b > 1 ([1, s, b*h, d], the same bytes), allocates the dS scratch, NL / ND and the
gradients from torch's caching allocator on the current stream and passes their addresses and that stream.
"""

import contextlib
import ctypes
import math

import torch

KERNEL = "attention/gfx1250/bf16_mla_causal_bwd_hipkittens"
BAD_ARGUMENT, OUT_OF_CONTRACT = 1, 2
ERROR_SIZE = 512
D_QK, D_V = 192, 128
DQ_ROWS, DQ_HEAD_ROWS = 384, 256  # k_dqds_c queries per workgroup, and of its merged head tile
MAX_BHS = 512 * 4096  # largest batch * heads * seqlen_kv the kernels' index arithmetic is verified for
ROWS_B = 192  # (the FlyDSL forward's gate, which main applied before this backward: k_dkdv's kv block)
_BF16, _F32 = torch.bfloat16, torch.float32


def unsupported_reason(b, sq, sk, hq, hk, dqk, dv):
    """Why this backward cannot take the problem, or None: the gate of the gfx1250 FlyDSL MLA attention (main ran
    this backward only on calls that passed it) and main's ``_mla_shape_reason`` of the HipKittens kernels, on
    b * h (sbhd storage at b > 1 reaches the kernels folded)."""
    if (dqk, dv) != (D_QK, D_V):
        return f"head dims must be qk {D_QK} / v {D_V}, not {dqk} / {dv}"
    if hq != hk:
        return f"MHA only (heads_q == heads_kv), got {hq} / {hk}"
    if min(b, hq) < 1:
        return "empty problem"
    if b * hq >= 1 << 16:
        return "batch * heads must be under 65536 (a 16-bit dimension of the launch grids)"
    if sq < 1 or sk < 1 or sq % 64 or sk % 64:
        return f"seqlen_q and seqlen_kv must be positive multiples of 64, not {sq} / {sk}"
    if sq > sk:
        return f"bottom-right causal needs seqlen_q <= seqlen_kv, got {sq} > {sk}"
    if b * hq * sk * D_QK * 2 >= 1 << 31 or b * hq * (-(-sk // ROWS_B) * ROWS_B) * D_QK * 2 >= 1 << 32:
        return "k must be under 2 GiB (the forward's 32-bit byte offsets)"
    if sq % DQ_ROWS not in (0, DQ_HEAD_ROWS):
        return f"seqlen_q % {DQ_ROWS} must be 0 or {DQ_HEAD_ROWS}, not {sq % DQ_ROWS}"
    if b * hq * sk > MAX_BHS:
        return f"batch * heads * seqlen_kv must be at most the verified {MAX_BHS}"
    return None


def ds_bytes(b, sq, skv, h):
    """Size of the dS^T layout (src/hk/include/dslayout.h): b * h regions of 1 KiB blocks of 16 kv rows x 32 queries,
    without the blocks the bottom-right causal mask leaves empty (main's ``_mla_ds_bytes``)."""
    nqp, nkt, m = sq // 32, skv // 16, (skv - sq) // 32
    r = max(nkt - 2 * m, 0)
    skip = (r // 2) * (r // 2 - 1) + (r % 2) * (r // 2)
    return b * h * (nkt * nqp - skip) * 1024


def _scale(softmax_scale):
    if softmax_scale is None:
        return D_QK**-0.5
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)):
        raise ValueError(f"softmax_scale must be a number or None, not {softmax_scale!r}")
    scale = float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"softmax_scale must be finite and positive, not {scale}")
    return scale


def _order(tensors):
    if all(t.is_contiguous() for t in tensors):
        return "bshd"
    if all(t.transpose(0, 1).is_contiguous() for t in tensors):
        return "sbhd"
    raise ValueError(
        "q, k and v must all be contiguous (bshd bytes) or all have contiguous [s, b, h, d] views (sbhd bytes); "
        f"got strides {[tuple(t.stride()) for t in tensors]}"
    )


def _check(dout, q, k, v, out, lse):
    """(b, sq, hq, fold) of a call; ValueError for one outside the contract."""
    try:
        b, sq, hq, dqk = q.shape
        bk, sk, hk, dk = k.shape
        bv, sv, hv, dv = v.shape
        shapes = (dout.shape, out.shape, lse.shape)
        dtypes = (q.dtype, k.dtype, v.dtype, dout.dtype, out.dtype, lse.dtype)
        devices = {t.device for t in (q, k, v, dout, out, lse)}
    except (AttributeError, TypeError, ValueError):
        raise ValueError(f"{KERNEL}: dout, q, k, v, out, lse must be torch tensors; q, k, v 4-D") from None
    if dtypes != (_BF16,) * 5 + (_F32,):
        raise ValueError(f"{KERNEL}: dout, q, k, v, out must be bfloat16 and lse fp32, not {dtypes}")
    if len(devices) != 1 or q.device.type != "cuda":
        raise ValueError(f"{KERNEL}: the tensors must be on one GPU, not {sorted(map(str, devices))}")
    if dk != dqk or (bk, bv, sv, hv) != (b, b, sk, hk):
        raise ValueError(f"{KERNEL}: k {tuple(k.shape)} / v {tuple(v.shape)} must match each other and q")
    reason = unsupported_reason(b, sq, sk, hq, hk, dqk, dv)
    if reason is not None:
        raise ValueError(f"{KERNEL}: {reason}")
    if shapes != ((b, sq, hq, D_V), (b, sq, hq, D_V), (b, hq, sq)):
        raise ValueError(f"{KERNEL}: dout and out must be [b, s, h, {D_V}] and lse [b, h, s], not {shapes}")
    fold = b > 1 and _order((q, k, v)) == "sbhd"
    if not (out.transpose(0, 1).is_contiguous() if fold else out.is_contiguous()):
        raise ValueError(f"{KERNEL}: out must be in the byte order of q, as the forward returned it")
    if not lse.is_contiguous():
        raise ValueError(f"{KERNEL}: lse must be the contiguous [b, h, s] tensor the forward returned")
    return b, sq, hq, fold


def _to_kernel(t, fold):
    """[b, s, h, d] in bshd bytes -> itself; in sbhd bytes with fold -> [1, s, b*h, d], the same bytes. Copies only
    ``dout`` (the one tensor taken in any byte order)."""
    if fold:
        b, s, h, d = t.shape
        return t.transpose(0, 1).contiguous().view(1, s, b * h, d)
    return t.contiguous()


def _from_kernel(x, batch):
    if x.shape[0] == batch:
        return x
    _, s, bh, d = x.shape
    return x.view(s, batch, bh // batch, d).transpose(0, 1)


def bind(function, name):
    function.restype = ctypes.c_int32
    function.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int64] * 5 + [ctypes.c_float, ctypes.c_void_p]
    function.argtypes += [ctypes.c_char_p, ctypes.c_int64]
    current_device, current_stream = torch.cuda.current_device, torch.cuda.current_stream

    def call(device, *arguments):
        error = ctypes.create_string_buffer(ERROR_SIZE)
        status = function(*arguments, current_stream(device).cuda_stream, error, ERROR_SIZE)
        if status:
            message = f"{KERNEL}: status {status}: {error.value.decode(errors='replace')}"
            raise ValueError(message) if status in (BAD_ARGUMENT, OUT_OF_CONTRACT) else RuntimeError(message)

    def bwd(dout, q, k, v, out, lse, *, softmax_scale=None):
        """(dq, dk, dv) in the order of q, k, v: the backward of attention/gfx1250/bf16_mla_causal_flydsl's forward
        from its out and lse. See ``contract`` in the manifest."""
        scale = _scale(softmax_scale)
        b, sq, hq, fold = _check(dout, q, k, v, out, lse)
        qk, kk, vk, ok, dok = (_to_kernel(t, fold) for t in (q, k, v, out, dout))
        lsek = lse.view(1, b * hq, sq) if fold else lse
        kb, _, kh, _ = qk.shape  # the kernels' batch and heads
        skv = kk.shape[1]
        device = q.device
        on_device = (
            contextlib.nullcontext() if device.index == current_device() else torch.cuda.device(device)
        )
        with on_device:
            nbytes = ds_bytes(kb, sq, skv, kh)
            try:
                ds = torch.empty((nbytes // 2,), device=device, dtype=_BF16)  # first: the largest
                nl, nd = (torch.empty((kb, kh, sq), device=device, dtype=_F32) for _ in range(2))
                grads = torch.empty_like(qk), torch.empty_like(kk), torch.empty_like(vk)
            except torch.OutOfMemoryError as e:
                raise torch.OutOfMemoryError(
                    f"{KERNEL}: no memory for a {nbytes}-byte dS scratch (about batch * heads * seqlen_q * seqlen_kv)"
                    f" and the gradients; this Cell has no smaller plan. {e}"
                ) from e
            pointers = [t.data_ptr() for t in (qk, kk, vk, ok, dok, lsek, nl, nd, ds, *grads)]
            call(device, *pointers, kb, sq, skv, kh, kh, scale)
        return tuple(_from_kernel(g, b) for g in grads)

    bwd.__name__ = "hk_mla_bwd"
    return bwd
