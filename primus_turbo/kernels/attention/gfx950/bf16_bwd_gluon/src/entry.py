###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The entry of attention/gfx950/bf16_bwd_gluon, ``bwd``: check the call against the contract, then run the Gluon
backward of ``flash_attn_bwd_qk192_v128.py`` (QK 192, V 128), through the raw entry of ``flash_attn_bwd.py``, on
torch's current stream. The head-dim-128 kernel of ``flash_attn_bwd.py`` is refused until validated.

The host side is the backward eager path of main's ``attention_gluon_impl.py`` (cacd0a7a) and its
``flash_attn_gluon_backward_unsupported_reason``; no torch custom op is registered here (that is the operator's, for
tracing). Importing this module imports neither Triton nor the kernels: the first call does.
"""

import functools
import sys
from importlib import import_module
from importlib import metadata
from numbers import Real

import torch

_PACKAGE = __name__.rsplit(".", 1)[0]
_KERNEL_MODULE = _PACKAGE + ".flash_attn_bwd"
DTYPES = (torch.float16, torch.bfloat16)
# (QK head dim, V head dim) pairs this Cell takes: the QK 192 / V 128 kernels. The head-dim-128 kernel of
# flash_attn_bwd.py (head dims (128, 128) in main) is kept as source but refused: it needs a Triton with per-kernel
# llvm_cl_opts, which the environment it was migrated in lacks, so it was never run here.
HEAD_DIMS = ((192, 128),)
UNVALIDATED_HEAD_DIMS = ((128, 128),)
SEQ_MULTIPLE = 256
# The kernels address each tensor with signed 32-bit byte offsets from one batch entry.
MAX_BATCH_ENTRY_BYTES = 2**31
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


def _load_module():
    try:
        return import_module(_KERNEL_MODULE)
    except ImportError as exc:
        if not _is_capability_import_error(exc):
            raise
        raise RuntimeError(
            "Gluon flash attention backward is unavailable: "
            f"Triton {_installed_triton_version()} does not provide the required "
            "triton.experimental.gluon CDNA4 compiler support. "
            "Install a compatible AMD Triton build with Gluon CDNA4 support."
        ) from exc


@functools.lru_cache(maxsize=None)
def _compiler_unsupported_reason():
    """Why the installed Triton cannot build the QK 192 / V 128 kernels, or None. Asked once.

    They are compiled with per-kernel ``llvm_fn_attrs``. Main asks instead whether the Triton has the per-kernel
    ``llvm_cl_opts`` of the head-dim-128 kernel, which refuses this backward on a Triton that builds it (3.9.0 has
    ``llvm_fn_attrs`` but not ``llvm_cl_opts``) and does not ask about ``llvm_fn_attrs``."""
    try:
        _load_module()
    except RuntimeError as exc:
        return str(exc)
    try:
        from triton.backends.amd.compiler import HIPOptions
    except ImportError as exc:
        return f"Triton has no AMD backend ({exc})"
    if "llvm_fn_attrs" not in HIPOptions.__dataclass_fields__:
        return "Triton's AMD backend has no per-kernel llvm_fn_attrs"
    return None


def _arch(device):
    arch = _ARCH_OF_DEVICE.get(device)
    if arch is None:
        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":", 1)[0]
        _ARCH_OF_DEVICE[device] = arch
    return arch


def check(dout, q, k, v, out, lse, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
    """None for a call this Cell computes; ValueError for any other call."""
    if sink is not None:
        raise ValueError("bf16_bwd_gluon implements no attention sink")
    if not isinstance(window, (tuple, list)) or len(window) != 2 or tuple(window) != (-1, -1):
        raise ValueError(f"bf16_bwd_gluon implements no sliding window: window must be (-1, -1), not {window!r}")
    if not isinstance(causal, bool):
        raise ValueError(f"causal must be a bool, not {causal!r}")
    for name, t in (("dout", dout), ("q", q), ("k", k), ("v", v), ("out", out)):
        if not isinstance(t, torch.Tensor) or t.ndim != 4:
            raise ValueError(f"{name} must be a 4-D torch tensor shaped [b, s, h, d]")
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must have unit stride in the head dimension")
    if not isinstance(lse, torch.Tensor) or lse.ndim != 3:
        raise ValueError("lse must be a 3-D torch tensor [b, hq, sq]")
    device = q.device
    if not q.is_cuda or any(t.device != device for t in (dout, k, v, out, lse)):
        raise ValueError("dout, q, k, v, out and lse must be on one GPU")
    if _arch(device) != ARCH:
        raise ValueError(f"bf16_bwd_gluon runs on {ARCH} only, not on {_arch(device) or device}")
    if q.dtype not in DTYPES or any(t.dtype != q.dtype for t in (dout, k, v, out)):
        raise ValueError("dout, q, k, v and out must all be bfloat16 or all float16")
    if lse.dtype != torch.float32:
        raise ValueError(f"lse must be float32, not {lse.dtype}")
    b, sq, hq, dqk = q.shape
    _, sk, hk, _ = k.shape
    dv = v.shape[-1]
    if k.shape[0] != b or k.shape[-1] != dqk or v.shape[:-1] != k.shape[:-1]:
        raise ValueError(
            f"shapes must be q [b, sq, hq, dqk], k [b, sk, hk, dqk], v [b, sk, hk, dv]; got q {tuple(q.shape)}, "
            f"k {tuple(k.shape)}, v {tuple(v.shape)}"
        )
    if out.shape != (b, sq, hq, dv) or dout.shape != out.shape:
        raise ValueError(f"out and dout must be [b, sq, hq, dv] = {(b, sq, hq, dv)}")
    if lse.shape != (b, hq, sq):
        raise ValueError(f"lse must be [b, hq, sq] = {(b, hq, sq)}, not {tuple(lse.shape)}")
    if (dqk, dv) in UNVALIDATED_HEAD_DIMS:
        raise ValueError(
            f"head dims ({dqk}, {dv}) are refused until validated: their kernel needs a Triton with per-kernel "
            "llvm_cl_opts and was not run in this Cell's environment"
        )
    if (dqk, dv) not in HEAD_DIMS:
        raise ValueError(f"head dims (dqk, dv) must be one of {HEAD_DIMS}, got ({dqk}, {dv})")
    if sk != sq:
        raise ValueError(f"query and key sequence lengths must match, got {sq} and {sk}")
    if sq < SEQ_MULTIPLE or sq % SEQ_MULTIPLE:
        raise ValueError(f"the sequence length must be a positive multiple of {SEQ_MULTIPLE}, got {sq}")
    if min(b, hq, hk) < 1 or hq % hk:
        raise ValueError(f"query heads ({hq}) must be a multiple of key/value heads ({hk})")
    if dqk == 192 and hq != hk:
        raise ValueError(f"QK head dim 192 needs as many query heads as key/value heads, got {hq} and {hk}")
    if softmax_scale is not None:
        if not isinstance(softmax_scale, Real) or isinstance(softmax_scale, bool):
            raise ValueError(f"softmax_scale must be None or a number, not {softmax_scale!r}")
        default = dqk**-0.5
        # Written so that a NaN scale is refused too.
        if not abs(float(softmax_scale) - default) <= 1e-6 * default:
            raise ValueError(f"softmax_scale must be the default dqk ** -0.5, got {softmax_scale}")
    entry_bytes = sq * hq * dqk * q.element_size()
    if entry_bytes > MAX_BATCH_ENTRY_BYTES:
        raise ValueError(f"one batch entry of q spans {entry_bytes} bytes; at most 2 GiB is supported")


def _aligned(tensor):
    """The backward reads q, k, v and dout in 16-byte rows: one that does not start on 16 bytes is copied (same
    strides). Main copies q, k and dout but not v, for which the QK 192 kernels then fail to compile
    (PassManager::run failed)."""
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


def _kernel_can_read(tensor):
    """Whether the backward kernel can take this [B, H, S, D] view as it is: unit stride along the head dim, every
    other dimension stepping by whole 16-element rows without overlap, and one batch entry within the kernel's signed
    32-bit byte offsets."""
    if tensor.stride(-1) != 1:
        return False
    if not all(st > 0 and st % 16 == 0 for size, st in zip(tensor.shape[:-1], tensor.stride()[:-1]) if size > 1):
        return False
    span = 1 + sum((size - 1) * st for size, st in zip(tensor.shape[1:], tensor.stride()[1:]))
    return span * tensor.element_size() <= MAX_BATCH_ENTRY_BYTES


def bwd(dout, q, k, v, out, lse, *, causal=False, softmax_scale=None, window=(-1, -1), sink=None):
    """``(dq, dk, dv, None)``: the gradients of softmax(q k^T / sqrt(dqk)) v given ``out``, its gradient ``dout`` and
    the forward's natural-log ``lse`` [b, hq, sq] (from any forward); see the manifest's ``contract``. The gradients
    have the strides of q, k and v where those are dense. Raises ValueError, launching nothing, for a call outside the
    contract, and RuntimeError where the installed Triton cannot build the kernels."""
    check(dout, q, k, v, out, lse, causal, softmax_scale, window, sink)
    reason = _compiler_unsupported_reason()
    if reason is not None:
        raise RuntimeError(f"Gluon flash attention backward is unavailable: {reason}")
    with torch.cuda.device(q.device):
        # As in the forward: Triton reads torch's current stream of the selected device.
        _caller_stream = torch.cuda.current_stream(q.device)  # noqa: F841
        raw_backward = _load_module().flash_attn_gluon_backward_raw
        # The kernels take [B, H, S, D]-shaped tensors with any batch/head/sequence strides, so both storage orders
        # are this one view and neither is copied.
        raw_q, raw_k, raw_v, raw_out, raw_dout = (t.transpose(1, 2) for t in (q, k, v, out, dout))
        if not _kernel_can_read(raw_dout):
            raw_dout = raw_dout.contiguous()
        dq, dk, dv = raw_backward(
            _aligned(raw_q), _aligned(raw_k), _aligned(raw_v), raw_out, _aligned(raw_dout), lse, causal=causal
        )
        return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2), None
