###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unified multi-backend selection for dense flash-attention (bf16).

Mirrors the GEMM convention (``kernels/gemm/gemm_impl.py``): ``KernelBackend`` subclasses
registered in an ``AutoKernelDispatcher``, selected by ``GlobalBackendManager`` /
``PRIMUS_TURBO_ATTN_BACKEND`` / autotune.

Unlike GEMM, a forward+backward pair must run on the *same* backend (saved-tensor and LSE
conventions differ), so the op layer resolves once per call and carries the enum on ctx.
``execute`` here runs the forward only; it exists so autotune can time each backend.
FP8 (triton) stays on its own ``flash_attn_fp8_func`` path.
"""

import math
from numbers import Real
from typing import Optional

import torch

from primus_turbo.pytorch.core.backend import (
    AutoKernelDispatcher,
    BackendEntry,
    BackendType,
    KernelBackend,
    TuneCache,
)
from primus_turbo.pytorch.core.utils import get_device_compute_capability, is_gfx1250
from primus_turbo.pytorch.kernels.attention.attention_aiter_impl import (
    attention_aiter_forward_impl,
    attention_aiter_varlen_forward_impl,
)
from primus_turbo.pytorch.kernels.attention.attention_flydsl_gfx950_mla_impl import (
    flash_attn_flydsl_gfx950_mla_forward_bshd_impl,
    flash_attn_flydsl_gfx950_mla_forward_impl,
    flydsl_gfx950_mla_unsupported_reason,
    mla_bshd_native,
)
from primus_turbo.pytorch.kernels.attention.attention_flydsl_gfx1250_impl import (
    flash_attn_flydsl_gfx1250_forward_impl,
    flydsl_gfx1250_unsupported_reason,
)
from primus_turbo.pytorch.kernels.attention.attention_flydsl_gfx1250_mla_impl import (
    flash_attn_flydsl_gfx1250_mla_forward_impl,
    flydsl_gfx1250_mla_unsupported_reason,
    is_mla_head_dims,
)
from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import (
    flash_attn_sbhd_flydsl_forward_impl,
    flash_attn_varlen_flydsl_forward_impl,
    flydsl_noncausal_bwd_unsupported,
    flydsl_sbhd_strided_unsupported,
)
from primus_turbo.pytorch.kernels.attention.attention_hipkittens_impl import (
    flash_attn_sbhd_hipkittens_forward_impl,
    hipkittens_attn_supported_impl,
)
from primus_turbo.pytorch.kernels.attention.attention_triton_impl import (
    dense_forward as _triton_dense_forward,
)

_GFX950 = (9, 5)
# Narrowest left window the FlyDSL backward is correct on. The kv band comes from the window
# rounded down to a power of two, and the dQ reduce takes the low edge of a whole q BLOCK's
# band range. Below BLOCK_Q=64 a band is narrower than the block, so odd bands start mid-block
# and the reduce sums workspace the body never wrote (NaN). Narrower windows go to aiter.
_MIN_FLYDSL_WINDOW = 64


def _scale_ok(softmax_scale: Optional[float], head_dim: int) -> bool:
    """FlyDSL bakes softmax_scale = 1/sqrt(D); accept only None or that value."""
    return softmax_scale is None or abs(softmax_scale - 1.0 / math.sqrt(head_dim)) < 1e-6


def _sink_ok(sink: Optional[torch.Tensor], num_heads_q: int) -> bool:
    """A sink must be fp32 [Hq] for FlyDSL to fold it into the softmax denominator; None
    (no sink) is fine, anything else falls back to aiter."""
    return sink is None or (sink.dtype == torch.float32 and sink.numel() == num_heads_q)


def _triton_sink_ok(sink: Optional[torch.Tensor], num_heads_q: int) -> bool:
    """Same per-head-scalar rule as _sink_ok, but any float dtype.

    The fp32 requirement there is FlyDSL's. attention_triton_impl.dense_forward casts the
    sink itself (``sink.contiguous().float()``), so demanding fp32 here would send a bf16
    sink -- what gpt-oss trains with -- to aiter, and on gfx1250 that means the CK path
    this backend exists to keep clear of.
    """
    return sink is None or (sink.is_floating_point() and sink.numel() == num_heads_q)


def _gqa_group_ok(num_heads_q: int, num_heads_kv: int, head_dim: int) -> bool:
    """G = Hq // Hkv must be a power of two in [1, 256], so it divides BLOCK_SIZE for the
    dkdv backward's cooperative (delta, lse) stage. Hq*D must also be a multiple of 128:
    the backward's fused dQ reduce tiles 2*Hq*D and asserts on it (_assert_fusable), so a
    shape that fails it has to be refused here rather than reaching the kernel builder.
    Anything else falls back to aiter."""
    if num_heads_kv <= 0 or num_heads_q % num_heads_kv != 0:
        return False
    g = num_heads_q // num_heads_kv
    return 1 <= g <= 256 and (g & (g - 1)) == 0 and (num_heads_q * head_dim) % 128 == 0


def _flydsl_common_ok(
    q: torch.Tensor,
    causal: bool,
    window_size,
    softmax_scale: Optional[float],
    dropout_p: float,
    bias: Optional[torch.Tensor],
    alibi_slopes: Optional[torch.Tensor],
    allow_noncausal: bool = False,
) -> bool:
    """Shared FlyDSL eligibility gate (gfx950, causal, D in {64,128}, bf16, ...).

    ``allow_noncausal``: the caller has already checked the non-causal shape (dense only).

    ``sink`` and the GQA group are checked separately, where Hq is known. The arch test is an
    equality: gfx1250 compares greater than gfx950 and has its own kernels, gated by
    _flydsl_gfx1250_ok.
    """
    head_dim = q.shape[-1]
    return (
        get_device_compute_capability() == _GFX950
        and (bool(causal) or allow_noncausal)
        and q.dtype == torch.bfloat16
        and head_dim in (64, 128)
        and int(window_size[1]) in (0, -1)
        and (int(window_size[0]) < 0 or int(window_size[0]) >= _MIN_FLYDSL_WINDOW)
        and _scale_ok(softmax_scale, head_dim)
        and dropout_p == 0.0
        and bias is None
        and alibi_slopes is None
    )


# =============================================================================
# Dense (bshd / sbhd / bhsd) forward backends
# =============================================================================


class DenseAttnFwdAiterBackend(KernelBackend):
    @staticmethod
    def can_handle(q: torch.Tensor, **kwargs) -> bool:
        return q.dtype in (torch.float16, torch.bfloat16) and q.ndim == 4

    @staticmethod
    def execute(
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        sink,
        qkv_format,
        **kwargs,
    ):
        return attention_aiter_forward_impl(
            q=q,
            k=k,
            v=v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size_left=int(window_size[0]),
            window_size_right=int(window_size[1]),
            bias=bias,
            alibi_slopes=alibi_slopes,
            return_lse=True,
            return_softmax=False,
            max_seqlen_q=q.size(1),
            max_seqlen_k=k.size(1),
            sink=sink,
            qkv_format=qkv_format,
        )


def _sbhd_layout(q: torch.Tensor, qkv_format: str) -> bool:
    """Whether q's bytes are in sbhd order, the one the gfx950 FlyDSL kernels address.

    A batch of one is sbhd and bshd at once -- the same bytes, and strides that cannot name
    one -- so _infer_qkv_format has to break the tie and breaks it toward bshd. Reading only
    its answer would send every b == 1 shape to aiter, which for a prefill batch of one is
    most of them. bhsd is a different order at any batch and is not covered by this.
    """
    return qkv_format == "sbhd" or (qkv_format == "bshd" and q.shape[0] == 1)


_GFX950_DEVICE_CACHE: dict[torch.device, bool] = {}


def _is_gfx950_device(device: torch.device) -> bool:
    cached = _GFX950_DEVICE_CACHE.get(device)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(device)
    is_gfx950 = getattr(props, "gcnArchName", "").split(":", 1)[0] == "gfx950"
    _GFX950_DEVICE_CACHE[device] = is_gfx950
    return is_gfx950


def _is_gfx950_tensor(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and _is_gfx950_device(tensor.device)


def _gluon_layout_ok(tensor: torch.Tensor, qkv_format: str) -> bool:
    if tensor.stride(-1) != 1:
        return False
    if qkv_format == "bshd":
        return tensor.is_contiguous()
    if qkv_format == "bhsd":
        return tensor.transpose(1, 2).is_contiguous()
    return False


def _flydsl_gfx1250_ok(
    q,
    k,
    v,
    dropout_p,
    softmax_scale,
    causal,
    window_size,
    bias,
    alibi_slopes,
    sink,
    return_softmax,
) -> bool:
    """Eligibility for FlyDSL's gfx1250 kernels, two families told apart by head dims: the
    DeepSeek-V3 MLA kernels (primus_turbo/flydsl/attention/gfx1250_mla, qk 192 / v 128) and the
    head-dim-64/128 GQA kernels (primus_turbo/flydsl/attention/gfx1250).

    Both take bf16 in any byte order (the tensors are [b, s, h, d]-shaped) and no dropout, bias,
    ALiBi, sink or returned softmax; the GQA kernels also take a causal sliding window
    (window_size (left, 0), or (left, -1) with causal, whose right bound causal makes 0), the
    MLA kernels none. The shape rules (sequence multiples, sizes, sq <= skv when causal) and the
    flydsl release are each family's own, asked rather than restated.
    """
    if k is None or v is None or any(t.ndim != 4 for t in (q, k, v)):
        return False
    if dropout_p != 0.0 or return_softmax or bias is not None or alibi_slopes is not None:
        return False
    if sink is not None:
        return False
    # No window on the right: full attention, plain causal (which may arrive as (-1, 0)), or a
    # causal sliding window (left, 0).
    wl, wr = int(window_size[0]), int(window_size[1])
    if wr > 0:
        return False
    if softmax_scale is not None and (not isinstance(softmax_scale, Real) or isinstance(softmax_scale, bool)):
        return False
    if is_mla_head_dims(q, k, v):
        return wl < 0 and flydsl_gfx1250_mla_unsupported_reason(q, k, v, bool(causal)) is None
    # A right bound of 0 is a causal mask, so it needs causal=True.
    if wr == 0 and not causal:
        return False
    if not all(t.device == q.device and t.dtype == q.dtype for t in (k, v)):
        return False
    return flydsl_gfx1250_unsupported_reason(q, k, v, bool(causal), wl) is None


class DenseAttnFwdFlydslBackend(KernelBackend):
    """FlyDSL dense attention: the gfx950 kernels (sbhd storage, head dim 64/128) on MI355X; on
    MI455X (gfx1250) the DeepSeek-V3 MLA kernels (qk 192 / v 128) and the head-dim-64/128 GQA
    kernels (with the causal sliding window), both in any byte order."""

    @staticmethod
    def can_handle(
        q,
        k=None,
        v=None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=True,
        window_size=(-1, -1),
        bias=None,
        alibi_slopes=None,
        sink=None,
        qkv_format="bshd",
        return_softmax=False,
        **kwargs,
    ) -> bool:
        if is_gfx1250():
            return _flydsl_gfx1250_ok(
                q,
                k,
                v,
                dropout_p,
                softmax_scale,
                causal,
                window_size,
                bias,
                alibi_slopes,
                sink,
                return_softmax,
            )
        # These kernels never materialise the dropout softmax matrix, so a caller that asked
        # for it has to go to aiter, which does.
        if k is None or v is None or return_softmax:
            return False
        if is_mla_head_dims(q, k, v):
            # The DeepSeek-V3 MLA head dims (qk 192 / v 128) have their own kernels, compiled for
            # contiguous bshd and for contiguous sbhd; the op layer copies any other byte order.
            return (
                get_device_compute_capability() == _GFX950
                and dropout_p == 0.0
                and bias is None
                and alibi_slopes is None
                and sink is None
                and flydsl_gfx950_mla_unsupported_reason(
                    q, k, v, causal, window_size, softmax_scale, kwargs.get("deterministic", False)
                )
                is None
            )
        # The other gfx950 kernels are sbhd only: they are compiled to address that order and take
        # the [s,b,h,d] view of these [b,s,h,d]-shaped tensors with no copy. Everything else goes
        # to aiter.
        if not _sbhd_layout(q, qkv_format):
            return False
        # Contiguous sbhd q / k / v reach every kernel; strided sbhd views only where
        # flydsl_sbhd_strided_unsupported says the kernels read them in place. Other strided sbhd goes to aiter.
        if (
            flydsl_sbhd_strided_unsupported(
                *(t.permute(1, 0, 2, 3) for t in (q, k, v)),
                causal,
                window_size,
                sink,
                deterministic=kwargs.get("deterministic", False),
                backward=kwargs.get("needs_backward", True),
            )
            is not None
        ):
            return False
        if not _gqa_group_ok(q.shape[2], k.shape[2], q.shape[3]) or not _sink_ok(sink, q.shape[2]):
            return False
        if not causal:
            # Full attention: the forward takes any shape the causal one does, but the backward
            # only the a16 body's, so gate on that one -- a forward must never be handed out
            # without the backward its autograd node will ask for.
            if int(window_size[0]) >= 0 or int(window_size[1]) >= 0:
                return False
            why = flydsl_noncausal_bwd_unsupported(
                q.permute(1, 0, 2, 3), k.permute(1, 0, 2, 3), kwargs.get("deterministic", False)
            )
            if why is not None:
                return False
        return _flydsl_common_ok(
            q, causal, window_size, softmax_scale, dropout_p, bias, alibi_slopes, allow_noncausal=True
        )

    @staticmethod
    def execute(q, k, v, softmax_scale, causal, window_size, return_lse=True, **kwargs):
        if is_gfx1250():
            if is_mla_head_dims(q, k, v):
                out, lse, _ = flash_attn_flydsl_gfx1250_mla_forward_impl(q, k, v, softmax_scale, causal)
            else:
                out, lse = flash_attn_flydsl_gfx1250_forward_impl(
                    q, k, v, softmax_scale, causal, int(window_size[0])
                )
            return (out, lse) if return_lse else out
        if is_mla_head_dims(q, k, v) and mla_bshd_native(q, k, v):
            out, lse = flash_attn_flydsl_gfx950_mla_forward_bshd_impl(q, k, v, softmax_scale)
            return (out, lse) if return_lse else out
        # Under autotune, off the op layer's path, so the sbhd view is taken here too.
        q, k, v = (t.permute(1, 0, 2, 3) for t in (q, k, v))
        if is_mla_head_dims(q, k, v):
            out, lse = flash_attn_flydsl_gfx950_mla_forward_impl(q, k, v, softmax_scale)
            return (out, lse) if return_lse else out
        return flash_attn_sbhd_flydsl_forward_impl(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            return_lse=return_lse,
        )


class DenseAttnFwdHipkittensBackend(KernelBackend):
    """HipKittens attention, gfx950 only.

    A narrow backend by construction: bf16, causal, sbhd, head dim 64 or 128, Sq <= Skv, no
    sink and no varlen. Everything outside that is refused here rather than computed wrongly
    -- these kernels read out of bounds or leave output unwritten instead of failing -- so a
    shape that does not qualify falls back to whichever backend does.
    """

    @staticmethod
    def can_handle(
        q,
        k=None,
        v=None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=True,
        window_size=(-1, -1),
        bias=None,
        alibi_slopes=None,
        sink=None,
        qkv_format="bshd",
        return_softmax=False,
        **kwargs,
    ) -> bool:
        # Same layout gate as FlyDSL: the kernels address sbhd and take the [s,b,h,d] view of
        # these [b,s,h,d]-shaped tensors with no copy, so the bytes have to already be in that
        # order. _sbhd_layout is what decides that, rather than a stride test, because at
        # b == 1 the two orders are indistinguishable.
        if k is None or v is None or not _sbhd_layout(q, qkv_format):
            return False
        # No dropout softmax matrix here either, for the same reason as FlyDSL above.
        if return_softmax:
            return False
        # Ask the backend rather than restating its rules here, so the two cannot drift. It
        # answers on the sbhd view, which is what it will be handed.
        qs, ks, vs = (t.permute(1, 0, 2, 3) for t in (q, k, v))
        ok, _ = hipkittens_attn_supported_impl(
            qs,
            ks,
            vs,
            causal=causal,
            window_size=window_size,
            sink=sink,
            dropout_p=dropout_p,
            bias=bias,
            alibi_slopes=alibi_slopes,
        )
        return ok

    @staticmethod
    def execute(q, k, v, softmax_scale, causal, window_size, return_lse=True, **kwargs):
        # Under autotune, off the op layer's path, so the sbhd view is taken here too.
        q, k, v = (t.permute(1, 0, 2, 3) for t in (q, k, v))
        res = flash_attn_sbhd_hipkittens_forward_impl(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            return_lse=return_lse,
        )
        # Back to the [b, s, h, d] view the caller handed us.
        if return_lse:
            out, lse = res
            return out.permute(1, 0, 2, 3), lse
        return res.permute(1, 0, 2, 3)


class DenseAttnFwdTritonBackend(KernelBackend):
    """Portable Triton attention: no CK, no aiter, no arch-specific extension.

    The general dense backend on gfx1250 -- FlyDSL there covers only the DeepSeek-V3 MLA head
    dims and bf16 head_dim 64/128 without sink (q and k each at most 1 GiB), HipKittens
    targets another arch, and the aiter path reaches CK, whose fmha backward rejects the call at
    runtime after the forward has succeeded. Its gate is narrow by construction, matching what
    the kernel asserts.
    """

    @staticmethod
    def can_handle(
        q,
        k=None,
        v=None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=True,
        window_size=(-1, -1),
        bias=None,
        alibi_slopes=None,
        sink=None,
        qkv_format="bshd",
        return_softmax=False,
        **kwargs,
    ) -> bool:
        # Validated on gfx1250 only; widen once another arch has numbers.
        if not is_gfx1250():
            return False
        # Any layout is fine: the tensors are always shaped [b, s, h, d] and qkv_format only
        # names the byte order, which the adapter normalises with .contiguous(). Gating on
        # "bshd" looked safe but only ever passed by accident -- _infer_qkv_format cannot tell
        # sbhd from bshd at b == 1, so a batch of one slipped through and any larger batch was
        # refused.
        if k is None or v is None:
            return False
        # No kernel support for these; returning True would compute a wrong answer silently.
        if bias is not None or alibi_slopes is not None:
            return False
        # A sink is one extra softmax term per head, so it must be a per-head scalar.
        if not _triton_sink_ok(sink, q.shape[2]):
            return False
        if dropout_p != 0.0 or return_softmax:
            return False
        return q.dtype in (torch.bfloat16, torch.float16)

    @staticmethod
    def execute(q, k, v, softmax_scale, causal, window_size, return_lse=True, sink=None, **kwargs):
        out, lse = _triton_dense_forward(
            q, k, v, softmax_scale=softmax_scale, causal=causal, sink=sink, window_size=window_size
        )
        return (out, lse) if return_lse else out


class DenseAttnFwdGluonBackend(KernelBackend):
    @staticmethod
    def can_handle(
        q,
        k=None,
        v=None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        bias=None,
        alibi_slopes=None,
        sink=None,
        qkv_format="bshd",
        return_softmax=False,
        needs_backward=False,
        **kwargs,
    ) -> bool:
        if k is None or v is None:
            return False
        if any(t.ndim != 4 for t in (q, k, v)):
            return False
        if not all(t.is_cuda for t in (q, k, v)) or not _is_gfx950_tensor(q):
            return False
        if q.device != k.device or q.device != v.device:
            return False
        if q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != k.dtype or q.dtype != v.dtype:
            return False
        if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
            return False

        batch, seqlen_q, num_heads_q, head_dim = q.shape
        _, seqlen_kv, num_heads_kv, _ = k.shape
        if (
            min(batch, seqlen_q, seqlen_kv, num_heads_q, num_heads_kv, head_dim) <= 0
            or head_dim > 256
            or num_heads_q % num_heads_kv != 0
        ):
            return False
        if not all(_gluon_layout_ok(t, qkv_format) for t in (q, k, v)):
            return False
        if needs_backward:
            # The backward kernel covers a subset of the forward's inputs, and the pair must
            # run on one backend: a forward that will need gradients is taken only inside it.
            from .attention_gluon_impl import (
                flash_attn_gluon_backward_unsupported_reason,
            )

            reason = flash_attn_gluon_backward_unsupported_reason(
                q, k, v, softmax_scale, causal, kwargs.get("deterministic", False)
            )
            if reason is not None:
                return False
        return (
            dropout_p == 0.0
            and (
                softmax_scale is None
                or (isinstance(softmax_scale, Real) and not isinstance(softmax_scale, bool))
            )
            and bias is None
            and alibi_slopes is None
            and sink is None
            and window_size == (-1, -1)
            and not return_softmax
            and (not causal or seqlen_q <= seqlen_kv)
        )

    @staticmethod
    def execute(q, k, v, softmax_scale, causal, qkv_format, **kwargs):
        from .attention_gluon_impl import flash_attn_gluon_forward_impl

        return flash_attn_gluon_forward_impl(
            q, k, v, softmax_scale=softmax_scale, causal=causal, qkv_format=qkv_format
        )


_DENSE_FWD_BACKENDS = {
    BackendType.FLYDSL: BackendEntry(DenseAttnFwdFlydslBackend),
    BackendType.AITER: BackendEntry(DenseAttnFwdAiterBackend),
    BackendType.HIPKITTENS: BackendEntry(DenseAttnFwdHipkittensBackend),
    BackendType.GLUON: BackendEntry(DenseAttnFwdGluonBackend, autotune=False),
    BackendType.TRITON: BackendEntry(DenseAttnFwdTritonBackend),
}


class FlashAttnDenseDispatcher(AutoKernelDispatcher):
    _backends = _DENSE_FWD_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(
        cls,
        q,
        k,
        v,
        causal=True,
        window_size=(-1, -1),
        qkv_format="bshd",
        sink=None,
        return_softmax=False,
        dropout_p=0.0,
        bias=None,
        alibi_slopes=None,
        **kwargs,
    ):
        b, s, hq, d = q.shape
        skv, hkv = k.shape[1], k.shape[2]
        # return_softmax belongs in the key because it decides eligibility, not just output:
        # only aiter can produce the dropout matrix, so a tuned entry cached without it would
        # hand a return_softmax call to a backend that silently drops it.
        return (
            b,
            s,
            skv,
            hq,
            hkv,
            d,
            v.shape[-1],
            q.dtype,
            bool(causal),
            tuple(window_size),
            qkv_format,
            sink is not None,
            bool(return_softmax),
            # These, seqlen_kv and v's head dim decide eligibility too (FlyDSL on gfx1250), and a
            # cache hit replays the tuned backend without asking can_handle again.
            dropout_p != 0.0,
            bias is not None,
            alibi_slopes is not None,
            # the strides decide eligibility too (FlyDSL gfx950, see flydsl_sbhd_strided_unsupported)
            q.stride(),
            k.stride(),
            v.stride(),
            # and so do these: FlyDSL's non-causal and strided gates depend on the backward that will follow,
            # and the gfx950 MLA kernels have no deterministic path
            bool(kwargs.get("deterministic", False)),
            bool(kwargs.get("needs_backward", True)),
        )


# =============================================================================
# Varlen (thd) forward backends
# =============================================================================


def _uniform_cu_seqlens(cu_seqlens_q, cu_seqlens_k) -> bool:
    """True when every per-batch segment length is equal (FlyDSL varlen needs it)."""
    for cu in (cu_seqlens_q, cu_seqlens_k):
        seg = cu[1:] - cu[:-1]
        if seg.numel() == 0 or not bool((seg == seg[0]).all().item()):
            return False
    return True


class VarlenAttnFwdAiterBackend(KernelBackend):
    @staticmethod
    def can_handle(q: torch.Tensor, sink=None, **kwargs) -> bool:
        # No sink: the aiter varlen kernels take none, and the dense ones do, so saying so
        # here is what keeps a varlen sink from being dropped on the floor.
        return q.dtype in (torch.float16, torch.bfloat16) and q.ndim == 3 and sink is None

    @staticmethod
    def execute(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        **kwargs,
    ):
        return attention_aiter_varlen_forward_impl(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size_left=int(window_size[0]),
            window_size_right=int(window_size[1]),
            bias=bias,
            alibi_slopes=alibi_slopes,
            return_lse=True,
            return_softmax=False,
        )


class VarlenAttnFwdFlydslBackend(KernelBackend):
    @staticmethod
    def can_handle(
        q,
        k=None,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=True,
        window_size=(-1, -1),
        bias=None,
        alibi_slopes=None,
        sink=None,
        **kwargs,
    ) -> bool:
        # varlen THD: q [total, Hq, D], k [total, Hkv, D].
        if (
            k is None
            or not _gqa_group_ok(q.shape[1], k.shape[1], q.shape[2])
            or not _sink_ok(sink, q.shape[1])
        ):
            return False
        if not _flydsl_common_ok(q, causal, window_size, softmax_scale, dropout_p, bias, alibi_slopes):
            return False
        return _uniform_cu_seqlens(cu_seqlens_q, cu_seqlens_k)

    @staticmethod
    def execute(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        return_lse=True,
        **kwargs,
    ):
        return flash_attn_varlen_flydsl_forward_impl(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            return_lse=return_lse,
        )


_VARLEN_FWD_BACKENDS = {
    BackendType.FLYDSL: BackendEntry(VarlenAttnFwdFlydslBackend),
    BackendType.AITER: BackendEntry(VarlenAttnFwdAiterBackend),
}


class FlashAttnVarlenDispatcher(AutoKernelDispatcher):
    _backends = _VARLEN_FWD_BACKENDS
    _cache = TuneCache(1024)

    @classmethod
    def make_key(
        cls, q, k, causal=True, window_size=(-1, -1), max_seqlen_q=0, max_seqlen_k=0, sink=None, **kwargs
    ):
        total_q, hq, d = q.shape
        total_k, hkv, _ = k.shape
        return (
            total_q,
            total_k,
            hq,
            hkv,
            d,
            q.dtype,
            bool(causal),
            tuple(window_size),
            int(max_seqlen_q),
            int(max_seqlen_k),
            sink is not None,
        )


# =============================================================================
# Backend resolution (used by the op layer to pick fwd == bwd backend)
# =============================================================================


# Dense non-causal attention on gfx950 is opt-in for FlyDSL: it never wins the default. The FlyDSL backward's dQ is
# accumulated with bf16 atomics, and its dV (and on some layers dK) rounds sm * P and sm * dS to bf16 and takes the LSE
# from a bf16-rounded P, so under sharp attention the gradients are further from fp64 than aiter's (on real Flux 12B
# activations dV is 10-39 % above aiter's in 19 of 57 layers). A caller that accepts that, for the speed, selects
# FLYDSL (PRIMUS_TURBO_ATTN_BACKEND, GlobalBackendManager.set_attn_backend or the autotuner).
def resolve_flash_attn_backend(varlen: bool, user_backend: Optional[BackendType], **kwargs) -> BackendType:
    """Resolve the dense/varlen flash-attn backend enum (default FLYDSL, else AITER; dense non-causal attention
    defaults to AITER on every device but gfx1250, FlyDSL taking it only when selected)."""
    dispatcher = FlashAttnVarlenDispatcher if varlen else FlashAttnDenseDispatcher
    default = BackendType.FLYDSL
    if not varlen and not kwargs.get("causal", True) and not is_gfx1250():
        default = BackendType.AITER
    return dispatcher.resolve(default, user_backend, **kwargs)
