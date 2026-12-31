###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``bind(function, name)``: the PyTorch entries ``fwd`` and ``bwd`` of the Cell, for the C functions of ``hk_attn.cu``::

    int32_t hk_attn_fwd(int64_t *plan, const void *q, const void *k, const void *v, void *o, void *lse,
                        int64_t sq, int64_t skv, int64_t b, int64_t hq, int64_t hkv, int64_t d, int64_t window_left,
                        double softmax_scale, int32_t query, void *stream, char *error, int64_t error_size);
    int32_t hk_attn_bwd(int64_t *plan, const void *q, const void *k, const void *v, const void *o,
                        const void *dout, void *dq, void *dk, void *dv, const void *lse, void *delta, void *lneg,
                        void *wsk, void *wsv, int64_t sq, int64_t skv, int64_t b, int64_t hq, int64_t hkv, int64_t d,
                        int64_t window_left, double softmax_scale, int64_t n_split, int32_t query, void *stream,
                        char *error, int64_t error_size);

The entries::

    fwd(q, k, v, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None) -> (out, lse)
    bwd(dout, q, k, v, out, lse, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None)
        -> (dq, dk, dv, None)

``q`` [b, sq, hq, d], ``k`` and ``v`` [b, sk, hk, d] are bf16 tensors of that logical shape stored in sbhd order
(``t.transpose(0, 1)`` is contiguous; at b == 1 a contiguous bshd tensor is that too). ``out`` and the gradients come
back in the same logical shape and order; ``lse`` is fp32 [b, hq, sq], natural log. The binding does what the C
functions cannot: it checks the tensors and the options (``ValueError``, nothing launched), asks the library for the
padded lengths and the dK/dV split of a shape (once per shape), zero-pads the sequences, allocates every output and
workspace with torch, and launches on torch's current stream of the tensors' GPU.
"""

import ctypes
import functools
import math
from numbers import Real

import torch

KERNEL = "attention/gfx950/bf16_sbhd_causal_hipkittens"
BAD_ARGUMENT, OUT_OF_CONTRACT = 1, 2
ERROR_SIZE = 512
HEAD_DIMS = (64, 128)

_P = ctypes.c_void_p
_I = ctypes.c_int64
_FWD_ARGS = [ctypes.POINTER(ctypes.c_int64)] + [_P] * 5 + [_I] * 7 + [ctypes.c_double, ctypes.c_int32, _P]
_FWD_ARGS += [ctypes.c_char_p, _I]
_BWD_ARGS = (
    [ctypes.POINTER(ctypes.c_int64)] + [_P] * 13 + [_I] * 7 + [ctypes.c_double, _I, ctypes.c_int32, _P]
)
_BWD_ARGS += [ctypes.c_char_p, _I]


def _raise(label, status, error):
    message = f"{label}: status {status}: {error.value.decode(errors='replace')}"
    raise ValueError(message) if status in (BAD_ARGUMENT, OUT_OF_CONTRACT) else RuntimeError(message)


@functools.lru_cache(maxsize=None)
def _is_gfx950(index):
    return torch.cuda.get_device_properties(index).gcnArchName.split(":", 1)[0] == "gfx950"


def _options(label, causal, softmax_scale, window, sink, head_dim):
    """``(window_left, scale)`` of a call, or ValueError for an option this Cell does not implement."""
    if causal is not True:
        raise ValueError(f"{label}: implements causal attention only (causal=True), not causal={causal!r}")
    if sink is not None:
        raise ValueError(f"{label}: implements no attention sink")
    try:
        left, right = (int(w) for w in window)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: window is a pair of ints (left, right), not {window!r}") from None
    if right not in (0, -1):
        raise ValueError(f"{label}: has no window to the right of the causal diagonal, window={window!r}")
    if softmax_scale is None:
        scale = head_dim**-0.5
    elif (
        isinstance(softmax_scale, Real)
        and not isinstance(softmax_scale, bool)
        and math.isfinite(softmax_scale)
    ):
        scale = float(softmax_scale)
    else:
        raise ValueError(f"{label}: softmax_scale is None or a finite number, not {softmax_scale!r}")
    return (-1 if left < 0 else left), scale


def _check_sbhd(label, name, t):
    """ValueError unless ``t`` is a bf16 [b, s, h, d] tensor stored in sbhd order (its [s, b, h, d] view, which the
    kernels read, is contiguous). Read from the strides, without making the view."""
    if not isinstance(t, torch.Tensor) or t.dim() != 4:
        raise ValueError(f"{label}: {name} is a 4-D torch tensor [b, s, h, d]")
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{label}: {name} is bfloat16, not {t.dtype}")
    if not _in_sbhd(t):
        raise ValueError(f"{label}: {name} is stored in sbhd order (its transpose(0, 1) is contiguous)")


def _in_sbhd(t):
    b, s, h, d = t.shape
    sb, ss, sh, sd = t.stride()
    return (
        (d == 1 or sd == 1)
        and (h == 1 or sh == d)
        and (b == 1 or sb == h * d)
        and (s == 1 or ss == b * h * d)
    )


def _shapes(label, q, k, v):
    """``(b, sq, sk, hq, hk, d)`` of q, k and v, or ValueError."""
    tensors = (q, k, v)
    if not all(isinstance(t, torch.Tensor) and t.dim() == 4 for t in tensors):
        raise ValueError(f"{label}: q, k and v are 4-D torch tensors [b, s, h, d]")
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        raise ValueError(f"{label}: q, k and v are on one GPU")
    if not _is_gfx950(q.device.index):
        raise ValueError(f"{label}: runs on gfx950 only")
    b, sq, hq, d = q.shape
    bk, sk, hk, dk = k.shape
    if (bk, dk) != (b, d) or v.shape != k.shape:
        raise ValueError(
            f"{label}: q [b, sq, hq, d], k and v [b, sk, hk, d], not {tuple(q.shape)}, {tuple(k.shape)}, "
            f"{tuple(v.shape)}"
        )
    if d not in HEAD_DIMS:
        raise ValueError(f"{label}: the head dim is one of {HEAD_DIMS}, not {d}")
    if min(b, sq, sk, hq, hk) < 1 or hq % hk:
        raise ValueError(f"{label}: positive sizes, and hq a multiple of hk (hq={hq}, hk={hk})")
    if sq > sk:
        raise ValueError(f"{label}: sq is at most sk (sq={sq}, sk={sk})")
    return b, sq, sk, hq, hk, d


def _padded(t, rows):
    """The [s, b, h, d] buffer of a [b, s, h, d] tensor stored in sbhd order, zero-padded to ``rows`` rows: the tensor
    itself when it has them (its first element is the buffer's), else a copy."""
    if t.shape[1] == rows:
        return t
    view = t.transpose(0, 1)
    out = view.new_zeros((rows, *view.shape[1:]))
    out[: view.shape[0]] = view
    return out


def _unpadded(buffer, rows):
    """The [b, rows, h, d] view of the first ``rows`` rows of an [s, b, h, d] buffer."""
    return (buffer if buffer.shape[0] == rows else buffer[:rows]).transpose(0, 1)


def bind(function, name):
    if name not in ("fwd", "bwd"):
        raise ValueError(f"{KERNEL}: no entry {name!r}")
    function.restype = ctypes.c_int32
    function.argtypes = _FWD_ARGS if name == "fwd" else _BWD_ARGS
    label = f"{KERNEL} ({name})"
    raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)

    def stream_of(index):
        """torch's current stream of a GPU, as the hipStream_t the C function takes."""
        if raw_stream is not None:
            return raw_stream(index)
        return torch.cuda.current_stream(index).cuda_stream

    def call(device, *arguments):
        """The C function with these arguments, torch's current stream of ``device`` and an error buffer, with
        ``device`` the current one (the C function launches on the calling thread's current device)."""
        error = ctypes.create_string_buffer(ERROR_SIZE)
        if torch.cuda.current_device() == device.index:
            status = function(*arguments, stream_of(device.index), error, ERROR_SIZE)
        else:
            with torch.cuda.device(device):
                status = function(*arguments, stream_of(device.index), error, ERROR_SIZE)
        if status:
            _raise(label, status, error)

    @functools.lru_cache(maxsize=1024)
    def plan(*shape):
        """The library's plan of a shape (sq, sk, b, hq, hk, d, window_left): (sq_pad, skv_pad) for the forward,
        (sq_pad, skv_pad, n_split) for the backward. Raises ValueError for a shape outside the contract."""
        out = (ctypes.c_int64 * 3)()
        error = ctypes.create_string_buffer(ERROR_SIZE)
        if name == "fwd":
            status = function(out, *([None] * 5), *shape, 1.0, 1, None, error, ERROR_SIZE)
        else:
            status = function(out, *([None] * 13), *shape, 1.0, 0, 1, None, error, ERROR_SIZE)
        if status:
            _raise(label, status, error)
        return tuple(out[: 2 if name == "fwd" else 3])

    def fwd(q, k, v, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
        b, sq, sk, hq, hk, d = _shapes(label, q, k, v)
        left, scale = _options(label, causal, softmax_scale, window, sink, d)
        for n, t in (("q", q), ("k", k), ("v", v)):
            _check_sbhd(label, n, t)
        sq_pad, sk_pad = plan(sq, sk, b, hq, hk, d, left)
        # The kernels read a ragged tail tile as it is in memory, and the MFMA turns garbage into NaN even where the
        # mask zeroes P: the tails are zero rows (the true lengths go to the kernels, so the mask still excludes them).
        q_k, k_k, v_k = _padded(q, sq_pad), _padded(k, sk_pad), _padded(v, sk_pad)
        out = torch.empty((sq_pad, b, hq, d), device=q.device, dtype=torch.bfloat16)
        lse = torch.empty(
            (b, hq, sq_pad), device=q.device, dtype=torch.float32
        )  # the kernels' [b, hq, 1, sq_pad]
        pointers = (q_k.data_ptr(), k_k.data_ptr(), v_k.data_ptr(), out.data_ptr(), lse.data_ptr())
        call(q.device, None, *pointers, sq, sk, b, hq, hk, d, left, scale, 0)
        return _unpadded(out, sq), (lse if sq == sq_pad else lse[..., :sq])

    def bwd(dout, q, k, v, out, lse, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
        b, sq, sk, hq, hk, d = _shapes(label, q, k, v)
        left, scale = _options(label, causal, softmax_scale, window, sink, d)
        for n, t in (("q", q), ("k", k), ("v", v)):
            _check_sbhd(label, n, t)
        if not isinstance(out, torch.Tensor) or out.shape != q.shape or out.device != q.device:
            raise ValueError(f"{label}: out is the tensor fwd returned, of the shape of q {tuple(q.shape)}")
        _check_sbhd(label, "out", out)
        if not isinstance(dout, torch.Tensor) or dout.dtype != torch.bfloat16 or dout.device != q.device:
            raise ValueError(f"{label}: dout is a bfloat16 tensor on the GPU of q")
        if dout.shape != q.shape:
            raise ValueError(f"{label}: dout has the shape of q {tuple(q.shape)}, not {tuple(dout.shape)}")
        # dout may come in any order (autograd hands back what it has): it is read in sbhd order.
        if not _in_sbhd(dout):
            dout = dout.transpose(0, 1).contiguous().transpose(0, 1)
        if not isinstance(lse, torch.Tensor) or lse.dtype != torch.float32 or lse.device != q.device:
            raise ValueError(f"{label}: lse is the fp32 tensor fwd returned, on the GPU of q")
        if tuple(lse.shape) not in ((b, hq, sq), (b, hq, 1, sq)):
            raise ValueError(f"{label}: lse is [b, hq, sq] = [{b}, {hq}, {sq}], not {tuple(lse.shape)}")
        sq_pad, sk_pad, n_split = plan(sq, sk, b, hq, hk, d, left)
        q_k, k_k, v_k = _padded(q, sq_pad), _padded(k, sk_pad), _padded(v, sk_pad)
        o_k, do_k = _padded(out, sq_pad), _padded(dout, sq_pad)
        lse_k = torch.zeros(
            (b, hq, sq_pad), device=q.device, dtype=torch.float32
        )  # the kernels' [b, hq, 1, sq_pad]
        lse_k[..., :sq] = lse.reshape(b, hq, sq)
        dq = torch.empty((sq_pad, b, hq, d), device=q.device, dtype=torch.bfloat16)
        dk = torch.empty((sk_pad, b, hk, d), device=q.device, dtype=torch.bfloat16)
        dv = torch.empty_like(dk)
        # The first kernel writes delta and lneg over the whole padded length; a padded row has delta = 0 and
        # lse = 0 and adds exactly zero to dK and dV.
        delta = torch.empty((b, hq, sq_pad), device=q.device, dtype=torch.float32)
        lneg = torch.empty_like(delta)
        wsk = wsv = None
        if n_split > 1:
            wsk = torch.empty((n_split * sk_pad, b, hk, d), device=q.device, dtype=torch.bfloat16)
            wsv = torch.empty_like(wsk)
        tensors = (q_k, k_k, v_k, o_k, do_k, dq, dk, dv, lse_k, delta, lneg)
        pointers = [t.data_ptr() for t in tensors] + [None if t is None else t.data_ptr() for t in (wsk, wsv)]
        call(q.device, None, *pointers, sq, sk, b, hq, hk, d, left, scale, n_split, 0)
        return _unpadded(dq, sq), _unpadded(dk, sk), _unpadded(dv, sk), None

    entry = fwd if name == "fwd" else bwd
    entry.__name__ = name
    return entry
