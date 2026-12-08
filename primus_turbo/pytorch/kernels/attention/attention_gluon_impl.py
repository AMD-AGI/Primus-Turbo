###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Opaque PyTorch custom-op boundaries for the gfx950 Gluon attention kernels."""

import functools
import sys
from importlib import import_module as _import_module
from importlib import metadata
from numbers import Real
from typing import Optional, Tuple

import torch
from torch._C._functorch import peek_interpreter_stack as _functorch_interpreter_stack
from torch.utils._python_dispatch import _len_torch_dispatch_stack

_RAW_MODULE = "primus_turbo.gluon.attention.f16_fa_gfx950_rotated_4cluster"
_RAW_BACKWARD_MODULE = "primus_turbo.gluon.attention.flash_attn_bwd_gfx950"
# (QK head dim, V head dim) pairs the backward kernels cover.
_BACKWARD_HEAD_DIMS = ((128, 128), (192, 128))
_BACKWARD_SEQ_MULTIPLE = 256
# The backward kernels address each tensor with signed 32-bit byte offsets from one batch entry.
_BACKWARD_MAX_BATCH_ENTRY_BYTES = 2**31

_custom_op = functools.partial(
    torch.library.custom_op,
    tags=(torch._C.Tag.cudagraph_unsafe,),
)


def _installed_triton_version() -> str:
    loaded_triton = sys.modules.get("triton")
    module_version = getattr(loaded_triton, "__version__", None)
    if module_version is not None:
        return str(module_version)

    for distribution in ("triton", "pytorch-triton-rocm"):
        try:
            return metadata.version(distribution)
        except metadata.PackageNotFoundError:
            pass
    return "unknown"


def _is_gluon_capability_import_error(exc: ImportError, raw_module: str = _RAW_MODULE) -> bool:
    missing_name = getattr(exc, "name", None)
    if isinstance(exc, ModuleNotFoundError) and missing_name is not None:
        if missing_name == raw_module or raw_module.startswith(f"{missing_name}."):
            return True
    if missing_name is not None:
        return missing_name == "triton" or missing_name.startswith("triton.")

    message = str(exc).lower()
    return "triton" in message or "cdna4" in message or "gluon compiler" in message


def _load_flash_attn_gluon_raw():
    try:
        raw_module = _import_module(_RAW_MODULE)
    except ImportError as exc:
        if not _is_gluon_capability_import_error(exc):
            raise
        triton_version = _installed_triton_version()
        raise RuntimeError(
            "Gluon flash attention is unavailable: "
            f"Triton {triton_version} does not provide the required "
            "triton.experimental.gluon CDNA4 compiler support. "
            "Install a compatible AMD Triton build with Gluon CDNA4 support."
        ) from exc
    return raw_module.flash_attn_gluon_raw


def _load_flash_attn_gluon_backward_module():
    try:
        return _import_module(_RAW_BACKWARD_MODULE)
    except ImportError as exc:
        if not _is_gluon_capability_import_error(exc, _RAW_BACKWARD_MODULE):
            raise
        triton_version = _installed_triton_version()
        raise RuntimeError(
            "Gluon flash attention backward is unavailable: "
            f"Triton {triton_version} does not provide the required "
            "triton.experimental.gluon CDNA4 compiler support. "
            "Install a compatible AMD Triton build with Gluon CDNA4 support."
        ) from exc


@functools.lru_cache(maxsize=None)
def _gluon_backward_compiler_unsupported_reason() -> Optional[str]:
    """Why the installed Triton cannot build the backward kernel, or None. Asked once."""
    try:
        return _load_flash_attn_gluon_backward_module().compiler_unsupported_reason()
    except RuntimeError as exc:
        return str(exc)


def flash_attn_gluon_backward_unsupported_reason(
    q, k, v, softmax_scale=None, causal=False, deterministic=False
) -> Optional[str]:
    """Why a forward on these ``[b, s, h, d]``-shaped tensors cannot be followed by the Gluon
    backward, or None. The forward kernel covers more than the backward ones do: the backward
    is head dim 128, or QK head dim 192 with V head dim 128 (as many query heads as KV heads),
    self-attention lengths in multiples of 256, and the default scale."""
    head_dim = q.shape[-1]
    if k.shape[-1] != head_dim or (head_dim, v.shape[-1]) not in _BACKWARD_HEAD_DIMS:
        return (
            f"head dims (QK, V) must be one of {_BACKWARD_HEAD_DIMS}, "
            f"got ({head_dim}, {k.shape[-1]}, {v.shape[-1]})"
        )
    seqlen = q.shape[1]
    if k.shape[1] != seqlen:
        return f"query and key sequence lengths must match, got {seqlen} and {k.shape[1]}"
    if seqlen < _BACKWARD_SEQ_MULTIPLE or seqlen % _BACKWARD_SEQ_MULTIPLE:
        return f"sequence length must be a positive multiple of {_BACKWARD_SEQ_MULTIPLE}, got {seqlen}"
    if q.shape[2] % k.shape[2]:
        return f"query heads ({q.shape[2]}) must be a multiple of KV heads ({k.shape[2]})"
    if head_dim == 192 and q.shape[2] != k.shape[2]:
        return f"QK head dim 192 needs as many query heads as KV heads, got {q.shape[2]} and {k.shape[2]}"
    if softmax_scale is not None:
        if not isinstance(softmax_scale, Real) or isinstance(softmax_scale, bool):
            return f"softmax_scale must be a number, got {softmax_scale!r}"
        default_scale = head_dim**-0.5
        # Written so that a NaN scale is refused too.
        if not abs(float(softmax_scale) - default_scale) <= 1e-6 * default_scale:
            return f"softmax_scale must be the default head_dim ** -0.5, got {softmax_scale}"
    entry_bytes = seqlen * q.shape[2] * head_dim * 2
    if entry_bytes > _BACKWARD_MAX_BATCH_ENTRY_BYTES:
        return f"one batch entry of q spans {entry_bytes} bytes; at most 2 GiB is supported"
    if deterministic:
        # dQ is accumulated across key tiles with atomics: its last bits depend on their order.
        return "the backward has no deterministic dQ path"
    return _gluon_backward_compiler_unsupported_reason()


def _validate_gluon_inputs(q, k, v, qkv_format):
    if qkv_format not in ("bshd", "bhsd"):
        raise ValueError(f"qkv_format must be 'bshd' or 'bhsd', got {qkv_format!r}")

    tensors = (q, k, v)
    if any(tensor.stride(-1) != 1 for tensor in tensors):
        raise ValueError("q, k, and v must have unit stride in the head dimension")
    if qkv_format == "bshd":
        layout_is_valid = all(tensor.is_contiguous() for tensor in tensors)
    else:
        layout_is_valid = all(tensor.transpose(1, 2).is_contiguous() for tensor in tensors)
    if not layout_is_valid:
        raise ValueError(f"q, k, and v storage does not match public qkv_format={qkv_format!r}")


def _eager(*tensors) -> bool:
    """Whether a kernel can be launched on these tensors directly, skipping the custom op.

    The op exists so that tracing sees one opaque node: torch.compile and export, fake
    tensors, dispatch modes (make_fx) and functorch transforms all need it.  A plain eager
    call needs none of that, and the op's dispatch costs 17-28 us, which is a tenth of a
    small backward.
    """
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return False
    if _len_torch_dispatch_stack() != 0 or _functorch_interpreter_stack() is not None:
        return False
    return all(type(t) is torch.Tensor for t in tensors)


def _flash_attn_gluon_forward_eager(q, k, v, softmax_scale, causal, qkv_format):
    with torch.cuda.device(q.device):
        # The raw API has no stream argument: Triton reads PyTorch's implicit current
        # stream. Resolve it after selecting q's device and keep it live across import/JIT
        # and launch.
        _caller_stream = torch.cuda.current_stream(q.device)
        flash_attn_gluon_raw = _load_flash_attn_gluon_raw()

        if qkv_format == "bshd":
            raw_q, raw_k, raw_v = q, k, v
        else:
            raw_q = q.transpose(1, 2)
            raw_k = k.transpose(1, 2)
            raw_v = v.transpose(1, 2)

        raw_out, lse = flash_attn_gluon_raw(
            raw_q,
            raw_k,
            raw_v,
            softmax_scale=softmax_scale,
            causal=causal,
            qkv_format=qkv_format,
        )
        out = raw_out if qkv_format == "bshd" else raw_out.transpose(1, 2)
        return out, lse


@_custom_op(
    "primus_turbo::flash_attn_gluon_forward",
    mutates_args=(),
    device_types="cuda",
)
def _flash_attn_gluon_forward_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    qkv_format: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _flash_attn_gluon_forward_eager(q, k, v, softmax_scale, causal, qkv_format)


@_flash_attn_gluon_forward_op.register_fake
def _flash_attn_gluon_forward_op_fake(q, k, v, softmax_scale, causal, qkv_format):
    raw_q = q if qkv_format == "bshd" else q.transpose(1, 2)
    if v.shape[-1] == q.shape[-1]:
        raw_out = torch.empty_strided(
            raw_q.shape,
            raw_q.stride(),
            dtype=raw_q.dtype,
            device=raw_q.device,
        )
    else:
        # V narrower than Q/K: the output has V's head dim and is contiguous in the raw layout.
        raw_out = raw_q.new_empty((*raw_q.shape[:-1], v.shape[-1]))
    out = raw_out if qkv_format == "bshd" else raw_out.transpose(1, 2)
    lse = q.new_empty((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32)
    return out, lse


def flash_attn_gluon_forward_impl(
    q,
    k,
    v,
    softmax_scale=None,
    causal=False,
    qkv_format="bshd",
):
    _validate_gluon_inputs(q, k, v, qkv_format)
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
    if _eager(q, k, v):
        return _flash_attn_gluon_forward_eager(q, k, v, scale, bool(causal), qkv_format)
    return _flash_attn_gluon_forward_op(q, k, v, scale, bool(causal), qkv_format)


def _aligned(tensor):
    """The backward reads q, k and dout straight into LDS in 16-byte rows."""
    return tensor if tensor.data_ptr() % 16 == 0 else tensor.clone()


def _kernel_can_read(tensor):
    """Whether the backward kernel can take this [B, H, S, D] view as it is: unit stride along the
    head dim, every other dimension stepping by whole 16-element rows without overlap, and one
    batch entry within the kernel's signed 32-bit byte offsets."""
    if tensor.stride(-1) != 1:
        return False
    if not all(
        st > 0 and st % 16 == 0 for size, st in zip(tensor.shape[:-1], tensor.stride()[:-1]) if size > 1
    ):
        return False
    span = 1 + sum((size - 1) * st for size, st in zip(tensor.shape[1:], tensor.stride()[1:]))
    return span * tensor.element_size() <= _BACKWARD_MAX_BATCH_ENTRY_BYTES


def _flash_attn_gluon_backward_eager(dout, q, k, v, out, lse, causal):
    with torch.cuda.device(q.device):
        # As in the forward: Triton reads PyTorch's implicit current stream.
        _caller_stream = torch.cuda.current_stream(q.device)
        raw_backward = _load_flash_attn_gluon_backward_module().flash_attn_gluon_backward_raw

        # The raw kernel takes [B, H, S, D]-shaped tensors with any batch/head/sequence strides,
        # so both public storage orders are this one view and neither is copied.
        raw_q, raw_k, raw_v, raw_out, raw_dout = (t.transpose(1, 2) for t in (q, k, v, out, dout))
        if not _kernel_can_read(raw_dout):
            # autograd may hand back a gradient in any layout (an expanded one, for instance).
            # One in the other storage order than out is read in place: dO has its own strides.
            raw_dout = raw_dout.contiguous()
        dq, dk, dv = raw_backward(
            _aligned(raw_q), _aligned(raw_k), raw_v, raw_out, _aligned(raw_dout), lse, causal=causal
        )
        # The gradients carry the strides of q, k and v: back in the caller's storage order.
        return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)


@_custom_op(
    "primus_turbo::flash_attn_gluon_backward",
    mutates_args=(),
    device_types="cuda",
)
def _flash_attn_gluon_backward_op(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    causal: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _flash_attn_gluon_backward_eager(dout, q, k, v, out, lse, causal)


@_flash_attn_gluon_backward_op.register_fake
def _flash_attn_gluon_backward_op_fake(dout, q, k, v, out, lse, causal):
    return tuple(torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device) for t in (q, k, v))


def flash_attn_gluon_backward_impl(dout, q, k, v, out, lse, causal=False):
    """(dq, dk, dv) for the q/k/v/out/lse of one ``flash_attn_gluon_forward_impl`` call."""
    if _eager(dout, q, k, v, out, lse):
        return _flash_attn_gluon_backward_eager(dout, q, k, v, out, lse, bool(causal))
    return _flash_attn_gluon_backward_op(dout, q, k, v, out, lse, bool(causal))
