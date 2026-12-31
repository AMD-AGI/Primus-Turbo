###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of attention/gfx950/bf16_fwd_gluon, ``fwd``: check the call against the contract, then launch the Gluon
forward kernel of ``f16_fa_rotated_4cluster.py`` on torch's current stream.

The host side is the forward eager path of main's ``attention_gluon_impl.py`` (cacd0a7a) and the gate of its
``DenseAttnFwdGluonBackend.can_handle``; no torch custom op is registered here (that is the operator's, for tracing).
Importing this module imports neither Triton nor the kernel: the first call does.
"""

import math
import sys
from importlib import import_module
from importlib import metadata
from numbers import Real

import torch

_KERNEL_MODULE = __name__.rsplit(".", 1)[0] + ".f16_fa_rotated_4cluster"
DTYPES = (torch.float16, torch.bfloat16)
MAX_HEAD_DIM = 256
ARCH = "gfx950"
_ARCH_OF_DEVICE = {}


def _installed_triton_version():
    loaded = sys.modules.get("triton")
    version = getattr(loaded, "__version__", None)
    if version is not None:
        return str(version)
    for distribution in ("triton", "pytorch-triton-rocm"):
        try:
            return metadata.version(distribution)
        except metadata.PackageNotFoundError:
            pass
    return "unknown"


def _is_capability_import_error(exc):
    missing = getattr(exc, "name", None)
    if isinstance(exc, ModuleNotFoundError) and missing is not None:
        if missing == _KERNEL_MODULE or _KERNEL_MODULE.startswith(f"{missing}."):
            return True
    if missing is not None:
        return missing == "triton" or missing.startswith("triton.")
    message = str(exc).lower()
    return "triton" in message or "cdna4" in message or "gluon compiler" in message


def _load_raw():
    """``flash_attn_gluon_raw`` of the kernel module; RuntimeError when the installed Triton has no Gluon CDNA4."""
    try:
        module = import_module(_KERNEL_MODULE)
    except ImportError as exc:
        if not _is_capability_import_error(exc):
            raise
        raise RuntimeError(
            "Gluon flash attention is unavailable: "
            f"Triton {_installed_triton_version()} does not provide the required "
            "triton.experimental.gluon CDNA4 compiler support. "
            "Install a compatible AMD Triton build with Gluon CDNA4 support."
        ) from exc
    return module.flash_attn_gluon_raw


def _arch(device):
    arch = _ARCH_OF_DEVICE.get(device)
    if arch is None:
        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":", 1)[0]
        _ARCH_OF_DEVICE[device] = arch
    return arch


def _storage(q, k, v):
    """'bshd' when q, k and v are dense in [b, s, h, d] order, 'bhsd' when their [b, h, s, d] transposes are, else
    None. A shape whose two orders hold the same bytes (b == 1 and s == 1, say) is bshd."""
    for name, dense in (("bshd", lambda t: t.is_contiguous()), ("bhsd", lambda t: t.transpose(1, 2).is_contiguous())):
        if all(t.stride(-1) == 1 and dense(t) for t in (q, k, v)):
            return name
    return None


def check(q, k, v, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
    """The storage order ('bshd' or 'bhsd') of a call this Cell computes; ValueError for any other call."""
    if sink is not None:
        raise ValueError("bf16_fwd_gluon implements no attention sink")
    if not isinstance(window, (tuple, list)) or len(window) != 2 or tuple(window) != (-1, -1):
        raise ValueError(f"bf16_fwd_gluon implements no sliding window: window must be (-1, -1), not {window!r}")
    if not isinstance(causal, bool):
        raise ValueError(f"causal must be a bool, not {causal!r}")
    if softmax_scale is not None and (
        not isinstance(softmax_scale, Real) or isinstance(softmax_scale, bool) or not math.isfinite(softmax_scale)
    ):
        raise ValueError(f"softmax_scale must be None or a finite number, not {softmax_scale!r}")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor) or t.ndim != 4:
            raise ValueError(f"{name} must be a 4-D torch tensor shaped [b, s, h, d]")
    if not q.is_cuda or k.device != q.device or v.device != q.device:
        raise ValueError(f"q, k and v must be on one GPU, not on {q.device}, {k.device} and {v.device}")
    if _arch(q.device) != ARCH:
        raise ValueError(f"bf16_fwd_gluon runs on {ARCH} only, not on {_arch(q.device) or q.device}")
    if q.dtype not in DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"q, k and v must all be bfloat16 or all float16, not {q.dtype}, {k.dtype}, {v.dtype}")
    b, sq, hq, dqk = q.shape
    bk, sk, hk, dk = k.shape
    if bk != b or dk != dqk or v.shape[:-1] != k.shape[:-1]:
        raise ValueError(
            f"shapes must be q [b, sq, hq, dqk], k [b, sk, hk, dqk], v [b, sk, hk, dv]; got q {tuple(q.shape)}, "
            f"k {tuple(k.shape)}, v {tuple(v.shape)}"
        )
    dv = v.shape[-1]
    if min(b, sq, hq, dqk, sk, hk, dv) < 1:
        raise ValueError("every dimension of q, k and v must be positive")
    if dqk > MAX_HEAD_DIM or dv > dqk:
        raise ValueError(f"head dims must satisfy 0 < dv <= dqk <= {MAX_HEAD_DIM}; got dqk={dqk}, dv={dv}")
    if hq % hk:
        raise ValueError(f"query heads ({hq}) must be a multiple of key/value heads ({hk})")
    if causal and sq > sk:
        raise ValueError(f"causal attention needs sq <= sk, got sq={sq}, sk={sk}")
    storage = _storage(q, k, v)
    if storage is None:
        raise ValueError(
            "q, k and v must all be dense bshd storage (contiguous) or all dense bhsd storage (the transpose of a "
            "contiguous [b, h, s, d] tensor), with unit stride in the head dimension"
        )
    return storage


def _aligned(tensor):
    """The kernel loads q, k and v in 16-byte rows: an operand that does not start on 16 bytes is copied (same
    strides). Main launches it as it is, and the compiler fails (PassManager::run failed) for k or v, and for q at
    head dim 128."""
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


def fwd(q, k, v, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
    """``(out, lse)`` of softmax(q k^T * scale) v with a bottom-right-aligned causal mask if ``causal``; see the
    manifest's ``contract``. ``out`` is [b, sq, hq, dv] in the storage order of q, ``lse`` fp32 [b, hq, sq], natural
    log, contiguous. Raises ValueError, launching nothing, for a call outside the contract."""
    storage = check(q, k, v, causal, softmax_scale, window, sink)
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
    with torch.cuda.device(q.device):
        # The kernel has no stream argument: Triton reads torch's current stream of the selected device, which is
        # resolved here, after selecting q's device, and kept alive across the import, the compile and the launch.
        _caller_stream = torch.cuda.current_stream(q.device)  # noqa: F841
        raw = _load_raw()
        q, k, v = _aligned(q), _aligned(k), _aligned(v)
        if storage == "bshd":
            raw_q, raw_k, raw_v = q, k, v
        else:
            raw_q, raw_k, raw_v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        raw_out, lse = raw(raw_q, raw_k, raw_v, softmax_scale=scale, causal=causal, qkv_format=storage)
        out = raw_out if storage == "bshd" else raw_out.transpose(1, 2)
    return out, lse
