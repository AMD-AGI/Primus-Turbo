###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unified Aiter kernel dispatch for attention forward/backward.

Dispatch policy:
- Forward: use csrc when sink is None; use triton when sink is not None
- Backward: use csrc when sink is None; use triton when sink is not None
"""

import hashlib
import os
from typing import Any, Optional, Tuple

import torch

import primus_turbo.common.envs as envs
from primus_turbo.common.aiter_utils import (
    check_aiter_version_once,
    raise_aiter_missing,
)
from primus_turbo.common.logger import logger
from primus_turbo.pytorch.core.attention_config import get_attention_config
from primus_turbo.pytorch.core.backend import KernelBackend, _format_kwargs
from primus_turbo.pytorch.core.utils import _get_device_compute_capability, is_gfx942

_AITER_ATTN_KERNELS = None


def _get_aiter_attn_kernels():
    """Lazily import and cache the aiter attention kernels (see aiter_utils)."""
    global _AITER_ATTN_KERNELS
    if _AITER_ATTN_KERNELS is None:
        try:
            from aiter.ops.mha import (
                _flash_attn_backward,
                _flash_attn_forward,
                _flash_attn_varlen_backward,
                _flash_attn_varlen_forward,
            )
            from aiter.ops.triton.attention.mha import (
                _flash_attn_forward as _triton_flash_attn_forward,
            )
            from aiter.ops.triton.attention.mha_onekernel_bwd import (
                flash_attn_onekernel_backward as _triton_flash_attn_onekernel_backward,
            )
        except ImportError as exc:
            raise_aiter_missing(exc)
        check_aiter_version_once()
        _AITER_ATTN_KERNELS = {
            "flash_attn_forward": _flash_attn_forward,
            "flash_attn_backward": _flash_attn_backward,
            "flash_attn_varlen_forward": _flash_attn_varlen_forward,
            "flash_attn_varlen_backward": _flash_attn_varlen_backward,
            "triton_flash_attn_forward": _triton_flash_attn_forward,
            "triton_flash_attn_onekernel_backward": _triton_flash_attn_onekernel_backward,
        }
    return _AITER_ATTN_KERNELS


_torch_custom_op_wrapper = torch.library.custom_op


def _is_power_of_2(n: int) -> bool:
    """Check if n is a power of 2."""
    return n > 0 and (n & (n - 1)) == 0


def _normalize_sink_window(causal: bool, window_size_left: int, window_size_right: int) -> Tuple[int, int]:
    """Map GPT-OSS style causal window_size=(left, 0) to the aiter Triton sentinel."""
    if causal and window_size_right == 0:
        return window_size_left, -1
    return window_size_left, window_size_right


# =============================================================================
# Forward Backend
# =============================================================================


_SUPPORTED_QKV_FORMATS = ["sbhd", "bshd", "bhsd"]


def _v4_gate_enabled():
    return get_attention_config().v4_bf16_fwd


# The v4 forward runs the code object ``fwd_hd128_bf16.co`` of the installed aiter. Whether that object is correct cannot be
# seen from its behaviour (a race corrupts a few rows now and then, and a short self-test does not hit it), so the gate runs
# only objects whose sha1 is known to be good. The list does not depend on aiter's version: aiter v0.1.24.post1 to v0.1.27 ship
# the racy object, so with Turbo's current aiter pin the gate refuses and the v3 forward is used (by design); v0.1.28 and later
# ship the race-free one (v0.1.30 too). A new aiter object is added here only after it has been checked (race-free, out / LSE against v3).
_V4_OBJECT_SHA1_GOOD = frozenset({"d5477fe7829620ab364f4bf0ec39299e376f13bc"})  # aiter v0.1.28 to v0.1.30
_V4_OBJECT_SHA1_RACY = frozenset(
    {"c527bf4fb6a578e86bed5c71d56d64abdae16487"}
)  # aiter v0.1.24.post1 .. v0.1.27
_V4_OBJECT_RELPATH = os.path.join("gfx950", "fmha_v4_fwd", "fwd_hd128_bf16.co")
_MHA_V4_OBJECT = {}  # object path -> (allowed, reason): the sha1 of a file is computed once per process


def _v4_object_path():
    """Path of the object aiter loads for the v4 bf16 forward: aiter's own asm directory (``AITER_META_DIR`` of the
    process is already folded into it when aiter is imported; the launcher reads the same directory)."""
    from aiter.jit import core as aiter_core

    return os.path.join(aiter_core.AITER_ASM_DIR, _V4_OBJECT_RELPATH)


def _v4_object_sha1_verdict(sha1):
    """(allowed, reason) for the sha1 of aiter's ``fwd_hd128_bf16.co``."""
    if sha1 in _V4_OBJECT_SHA1_GOOD:
        return True, ""
    if sha1 in _V4_OBJECT_SHA1_RACY:
        return (
            False,
            f"aiter's fwd_hd128_bf16.co ({sha1[:8]}) has a known race; aiter >= v0.1.28 ships a fixed one",
        )
    return False, f"aiter's fwd_hd128_bf16.co ({sha1[:8]}) is not on the list of known-good objects"


def _mha_v4_object_ok():
    """Whether the installed v4 bf16 forward object is on the allow-list; logs one warning when it is not. Never raises."""
    try:
        path = _v4_object_path()
    except Exception as e:  # noqa: BLE001 - aiter missing or without the expected layout: nothing to verify
        path, verdict = None, (False, f"cannot locate aiter's fwd_hd128_bf16.co ({type(e).__name__}: {e})")
    else:
        verdict = _MHA_V4_OBJECT.get(path)
        if verdict is None:
            try:
                with open(path, "rb") as f:
                    verdict = _v4_object_sha1_verdict(hashlib.sha1(f.read()).hexdigest())
            except OSError as e:
                verdict = False, f"cannot read aiter's fwd_hd128_bf16.co at {path} ({e})"
    if path not in _MHA_V4_OBJECT:
        _MHA_V4_OBJECT[path] = verdict
        if not verdict[0]:
            logger.warning(f"MHA v4 bf16 forward disabled, using v3: {verdict[1]}", once=True)
    return verdict[0]


_MHA_V4_BF16 = None
_MHA_V4_SELFTEST = None  # None: not run yet, True / False: result of the one-time self-test
_U32_MAX = 2**32 - 1
_V4_TS_QO = 256  # upper bound of the v4 Q tile rows (launcher: tile stride = ts_qo * q.stride(1) * 2 B)


def _mha_v4_bf16_forward(q, k, v, softmax_scale, out):
    """AITER MHA v4, bf16 Q / K / V, non-causal hd128 BSHD: (out [B, S_q, H, 128], lse fp32 [B, H, S_q]).

    Goes through ``mha_v4_packed`` (the raw ``mha_v4`` entry insists on contiguous K / V): the kernel reads
    K / V through their strides, so a column view of a packed qkv / kv buffer is used in place (no copy).

    Dependencies on aiter (``mha_v4.py`` is identical across the aiter versions that ship it, so the
    version number is not the discriminator): the private ``_resolve_raw_recipe``, the shipped
    ``fmha_v4_fwd`` code object (gfx950; its sha1 must be on the allow-list, see ``_mha_v4_object_ok``), and an LSE
    epilogue with the frozen-max fix. The first use runs ``_mha_v4_selftest`` to check the recipe and the epilogue."""
    global _MHA_V4_BF16
    if _MHA_V4_BF16 is None:
        from aiter.ops import mha_v4 as m4

        fmt = m4.AttentionFormat.BF16
        plan = m4._resolve_raw_recipe(fmt, fmt, fmt, None, None, None, sparse=False)
        _MHA_V4_BF16 = (m4.mha_v4_packed, fmt, plan.scale_modes, plan.v_pack)
    packed, fmt, modes, v_pack = _MHA_V4_BF16
    return packed(
        q,
        k,
        v,
        q,
        k,
        v,
        fmt,
        fmt,
        fmt,
        *modes,
        softmax_scale=softmax_scale,
        out=out,
        return_lse=True,
        v_pack=v_pack,
    )


def _mha_v4_selftest(device):
    """Tiny forward on v4 vs v3 (strided v, S = 1000 so a partial tile is covered): out and LSE must agree."""
    B, S, H, D = 1, 1000, 2, 128
    gen = torch.Generator(device=device).manual_seed(0)
    q = torch.randn((B, S, H, D), dtype=torch.bfloat16, device=device, generator=gen)
    kv = torch.randn((B, S, 2, H, D), dtype=torch.bfloat16, device=device, generator=gen)
    k, v = kv[:, :, 0], kv[:, :, 1]
    scale = D**-0.5
    out4 = torch.empty_like(q)
    out4, lse4 = _mha_v4_bf16_forward(q, k, v, scale, out4)
    out3 = torch.empty_like(q)
    _, lse3, _, _ = _get_aiter_attn_kernels()["flash_attn_forward"](
        q, k, v, 0.0, scale, False, -1, -1, 0, None, None, None, None, None, True, False, out=out3
    )
    if lse4.shape != lse3.shape or lse4.dtype != torch.float32:
        return False, f"LSE metadata {tuple(lse4.shape)} {lse4.dtype} vs {tuple(lse3.shape)}"
    d_lse = (lse4 - lse3).abs().max().item()
    d_out = (out4.float() - out3.float()).abs().max().item()
    if not (d_lse < 0.05 and d_out < 0.02):  # observed: ~4e-3 / ~4e-3; NaN fails
        return False, f"max|dLSE|={d_lse:.4g} max|dout|={d_out:.4g} vs v3"
    return True, ""


def _mha_v4_ready(device):
    """One-time (per process) self-test of the v4 path; a failure disables the gate and logs once."""
    global _MHA_V4_SELFTEST
    if _MHA_V4_SELFTEST is None:
        if torch.cuda.is_current_stream_capturing():
            return False  # cannot sync during capture; use v3 for this call and test on the next eager one
        try:
            ok, why = _mha_v4_selftest(device)
        except Exception as e:  # noqa: BLE001 - any failure (import, recipe, launch) means "use v3"
            ok, why = False, f"{type(e).__name__}: {e}"
        _MHA_V4_SELFTEST = ok
        if not ok:
            logger.warning(f"MHA v4 bf16 forward disabled, using v3: self-test failed ({why})", once=True)
    return _MHA_V4_SELFTEST


def _v4_tensor_ok(t):
    """Kernel ABI: batch / seq / head byte strides fit a 32-bit kernarg; dwordx4 loads need 16 B alignment."""
    if t.data_ptr() % 16 != 0:
        return False
    for d in (0, 1, 2):
        if t.shape[d] > 1 and (t.stride(d) % 8 != 0 or t.stride(d) * 2 > _U32_MAX):
            return False
    return True


def _mha_v4_reject_reason(
    q, k, v, dropout_p, causal, window_size_left, window_size_right, bias, alibi_slopes, return_lse,
    return_softmax, sink, qkv_format, out,
):  # fmt: skip
    """None if v4 bf16 forward can take this call, else the reason it cannot (for the one-time log)."""
    if sink is not None or bias is not None or alibi_slopes is not None:
        return "sink / bias / alibi"
    if dropout_p != 0.0 or return_softmax:
        return "dropout / return_softmax"
    if not return_lse:
        return "return_lse=False"
    if causal or qkv_format != "bshd":
        return "causal or non-bshd"
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        return "rank"
    sk = k.size(1)
    if (0 <= window_size_left < sk) or (0 <= window_size_right < sk):
        return "sliding window"
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        return "dtype"
    if not (q.size(-1) == k.size(-1) == v.size(-1) == 128):
        return "head_dim != 128"
    if q.size(2) != k.size(2) or k.shape != v.shape or q.size(0) != k.size(0):
        return "GQA / shape mismatch"
    if q.numel() == 0 or k.numel() == 0:
        return "empty"
    if sk < get_attention_config().v4_min_seq_kv:
        return "cross-attention Skv < v4_min_seq_kv"
    if not (q.stride(-1) == k.stride(-1) == v.stride(-1) == 1 and q.is_contiguous() and out.is_contiguous()):
        return "layout"
    if not (_v4_tensor_ok(q) and _v4_tensor_ok(k) and _v4_tensor_ok(v) and _v4_tensor_ok(out)):
        return "alignment / byte stride >= 4 GiB"
    if _V4_TS_QO * q.stride(1) * 2 > _U32_MAX:
        return "Q tile stride >= 4 GiB"
    return None


def _mha_v4_arch_ok(device):
    # mha_v4 raises off gfx950 (_check_lse_capable); decide here so other archs silently use v3.
    return _get_device_compute_capability(device) == (9, 5)


def _can_use_mha_v4_bf16(
    q, k, v, dropout_p, causal, window_size_left, window_size_right, bias, alibi_slopes, return_lse,
    return_softmax, sink, qkv_format, out,
):  # fmt: skip
    """Gate for the v4 forward; never raises. Logs once which backend a call went to (v3 and v4 share one
    kernel symbol in profiler traces)."""
    if not _v4_gate_enabled():
        return False  # the default path is silent
    try:
        if not q.is_cuda:
            return False
        if not _mha_v4_arch_ok(q.device):
            why = "not gfx950"
        elif not _mha_v4_object_ok():
            why = "aiter's fwd_hd128_bf16.co is not allow-listed"
        elif _MHA_V4_SELFTEST is False:
            why = "self-test failed"
        else:
            why = _mha_v4_reject_reason(
                q, k, v, dropout_p, causal, window_size_left, window_size_right, bias, alibi_slopes,
                return_lse, return_softmax, sink, qkv_format, out,
            )  # fmt: skip
        if why is None and not _mha_v4_ready(q.device):
            why = "self-test failed" if _MHA_V4_SELFTEST is False else "stream capture before self-test"
    except Exception as e:  # noqa: BLE001 - the gate must never break the v3 path
        why = f"gate error {type(e).__name__}: {e}"
    if why is not None:
        logger.info(f"attention fwd backend: aiter v3 (v4 gate on, not taken: {why})", once=True)
        return False
    logger.info("attention fwd backend: aiter MHA v4 bf16 (attention config v4_bf16_fwd)", once=True)
    return True


class AttnFwdAiterBackend(KernelBackend):
    @staticmethod
    def can_handle(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dropout_p: float,
        softmax_scale: float,
        causal: bool,
        window_size_left: int,
        window_size_right: int,
        bias: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        return_lse: bool,
        return_softmax: bool,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
        sink: Optional[torch.Tensor] = None,
        qkv_format: Optional[str] = "bshd",
    ) -> bool:

        if sink is not None:
            head_dim_qk = q.size(-1)
            head_dim_v = v.size(-1)
            if head_dim_qk != head_dim_v or not _is_power_of_2(head_dim_qk):
                return False

        supported = qkv_format in _SUPPORTED_QKV_FORMATS

        return supported

    @staticmethod
    def execute(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        dropout_p: float,
        softmax_scale: float,
        causal: bool,
        window_size_left: int,
        window_size_right: int,
        bias: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        return_lse: bool,
        return_softmax: bool,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
        sink: Optional[torch.Tensor] = None,
        qkv_format: Optional[str] = "sbhd",
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Any]:
        batch_size, seq_len, num_heads_qk, _ = q.size()
        _, _, _, head_dim_v = v.size()

        if qkv_format == "sbhd":
            out = torch.empty(
                (seq_len, batch_size, num_heads_qk, head_dim_v), dtype=q.dtype, device=q.device
            ).permute(1, 0, 2, 3)
        elif qkv_format == "bhsd":
            out = torch.empty(
                (batch_size, num_heads_qk, seq_len, head_dim_v), dtype=q.dtype, device=q.device
            ).permute(0, 2, 1, 3)
        else:
            out = torch.empty((batch_size, seq_len, num_heads_qk, head_dim_v), dtype=q.dtype, device=q.device)

        if _can_use_mha_v4_bf16(
            q, k, v, dropout_p, causal, window_size_left, window_size_right, bias, alibi_slopes, return_lse,
            return_softmax, sink, qkv_format, out,
        ):  # fmt: skip
            out, softmax_lse = _mha_v4_bf16_forward(q, k, v, softmax_scale, out)
            S_dmask = torch.empty((0,), dtype=q.dtype, device=q.device)
            return out, softmax_lse, S_dmask, torch.zeros((2,), dtype=torch.int64, device=q.device)
        if sink is None:
            _, softmax_lse, S_dmask, rng_state = _get_aiter_attn_kernels()["flash_attn_forward"](
                q,
                k,
                v,
                dropout_p,
                softmax_scale,
                causal,
                window_size_left,
                window_size_right,
                0,  # sink_size
                bias,
                alibi_slopes,
                None,  # q_descale
                None,  # k_descale
                None,  # v_descale
                return_lse,
                return_softmax,
                out=out,
            )
        else:
            if max_seqlen_q is None:
                max_seqlen_q = q.size(1)
            if max_seqlen_k is None:
                max_seqlen_k = k.size(1)

            window_size_left, window_size_right = _normalize_sink_window(
                causal, window_size_left, window_size_right
            )

            out, softmax_lse, S_dmask, philox_seed, philox_offset, *aiter_extra = _get_aiter_attn_kernels()[
                "triton_flash_attn_forward"
            ](
                q,
                k,
                v,
                dropout_p,
                softmax_scale,
                causal,
                window_size_left,
                window_size_right,
                bias,
                alibi_slopes,
                return_lse,
                return_softmax,
                max_seqlen_q,
                max_seqlen_k,
                sink=sink,
            )
            # Older aiter returns the five values above; aiter >= v0.1.30 appends rng_state, which is
            # None for the default MHA implementation. Anything else is an unreviewed aiter change.
            assert aiter_extra in ([], [None]), (
                "Unexpected return from aiter's Triton flash-attention forward; "
                "update this unpacking for the installed aiter version."
            )
            rng_state = torch.tensor([philox_seed, philox_offset], dtype=torch.int64, device="cpu")

        return out, softmax_lse, S_dmask, rng_state


def _gfx942_gqa_hd64_bf16_atomic_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: Optional[torch.Tensor],
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    is_v3_atomic_fp32: bool,
) -> bool:
    """Whether a backward with bf16 atomics (``is_v3_atomic_fp32=False``) is a gfx942 GQA problem with head dim 64,
    which aiter's assembly kernels run but its Python entry point sends to CK.

    ``_flash_attn_backward`` admits the head-dim-64 bf16-atomic assembly kernels only when ``dk``'s batch stride
    over ``k``'s equals ``nhead_q / nhead_k``, which a GQA ``dk`` (shaped like ``k``) never meets, so on gfx942 the
    backward of every GQA model with head dim 64 runs the slower CK pipeline. ``fmha_v3_bwd`` itself expands dk/dv
    for GQA and falls back to CK when no assembly kernel fits."""
    return (
        not is_v3_atomic_fp32
        and is_gfx942()
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.size(-1) == k.size(-1) == v.size(-1) == 64
        and q.size(2) != k.size(2)
        and q.size(1) == k.size(1)
        and q.size(1) % 64 == 0
        and dropout_p == 0.0
        and bias is None
        and alibi_slopes is None
        and not deterministic
        and window_size_left == -1
        and window_size_right in ((0, -1) if causal else (-1,))
    )


def _gfx942_gqa_hd64_strided_call_fits(
    dout: torch.Tensor,
    q: torch.Tensor,
    out: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
) -> bool:
    """Whether ``fmha_v3_bwd`` can take q, out, dout and dq as they are (one shared layout with a unit
    last stride) and dk, dv as they are (one shared layout with a unit last stride).

    Megatron hands Primus-Turbo sbhd tensors as strided bshd views; q, out, dout and dq then share
    one layout, and dk and dv share another. dq is zeroed before the kernel reads q, out and dout and
    the gradients are written in place, so dq, dk and dv must own their memory: no zero stride
    (an expanded tensor) and no storage shared with an input or with each other."""
    if not (
        q.stride(-1) == 1
        and dk.stride(-1) == 1
        and q.stride() == out.stride() == dout.stride() == dq.stride()
        and dk.stride() == dv.stride()
        and 0 not in dq.stride()
        and 0 not in dk.stride()
    ):
        return False
    storages = [t.untyped_storage().data_ptr() for t in (dq, dk, dv)]
    inputs = {t.untyped_storage().data_ptr() for t in (q, out, dout)}
    return len(set(storages)) == 3 and inputs.isdisjoint(storages)


def _gfx942_gqa_hd64_bf16_atomic_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    how_v3_bf16_cvt: int,
    rng_state: Optional[torch.Tensor],
) -> None:
    """The backward of :func:`_gfx942_gqa_hd64_bf16_atomic_bwd`'s problems on ``fmha_v3_bwd``, written into dq/dk/dv.
    dq starts at zero, since the kernel accumulates into it.

    By default the kernel reads and writes contiguous bshd copies. With
    ``PRIMUS_TURBO_ATTN_GFX942_GQA_BWD_STRIDED=1`` and strides that fit
    (:func:`_gfx942_gqa_hd64_strided_call_fits`), it reads q, out and dout and writes dq, dk and dv in
    place; only k and v are still made contiguous (an eighth of q's size with GPT-OSS's 64 query and 8
    key/value heads). The same kernels run the same arithmetic: with the aiter this was measured
    with, dk and dv are bitwise equal, and dq differs only in the order of its bf16 atomic adds, which
    already varies from run to run (``test_attention_gfx942_gqa_hd64_bwd.py`` checks both on gfx942)."""
    from aiter.ops.mha import fmha_v3_bwd

    strided = envs.PRIMUS_TURBO_ATTN_GFX942_GQA_BWD_STRIDED and _gfx942_gqa_hd64_strided_call_fits(
        dout, q, out, dq, dk, dv
    )
    # The tensors handed to the kernel, and the buffers it writes.
    if strided:
        q_in, out_in, dout_in = q, out, dout
        # k and v stay contiguous: the layout the strided call was measured and checked with (only
        # q, out, dout and the gradients were taken off their copies).
        k_in, v_in = k.contiguous(), v.contiguous()
        dq_buf, dk_buf, dv_buf = dq.zero_(), dk, dv
    else:
        q_in, k_in, v_in, out_in, dout_in = (t.contiguous() for t in (q, k, v, out, dout))
        dq_buf = torch.zeros_like(q_in)
        dk_buf = dk if dk.is_contiguous() else torch.empty_like(k_in)
        dv_buf = dv if dv.is_contiguous() else torch.empty_like(v_in)
    fmha_v3_bwd(
        dout_in,
        q_in,
        k_in,
        v_in,
        out_in,
        softmax_lse,
        0.0,
        softmax_scale,
        causal,
        -1,
        0 if causal else -1,
        False,
        False,
        how_v3_bf16_cvt,
        dq_buf,
        dk_buf,
        dv_buf,
        None,
        rng_state,
        None,
    )
    if dq_buf is not dq:
        dq.copy_(dq_buf)
    if dk_buf is not dk:
        dk.copy_(dk_buf)
    if dv_buf is not dv:
        dv.copy_(dv_buf)


class AttnBwdAiterBackend(KernelBackend):
    @staticmethod
    def can_handle(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        softmax_lse: torch.Tensor,
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        dbias: Optional[torch.Tensor],
        dropout_p: float,
        softmax_scale: float,
        causal: bool,
        window_size_left: int,
        window_size_right: int,
        bias: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        deterministic: bool,
        rng_state: Optional[torch.Tensor],
        is_v3_atomic_fp32: bool,
        how_v3_bf16_cvt: int,
        sink: Optional[torch.Tensor] = None,
        dsink: Optional[torch.Tensor] = None,
        qkv_format: Optional[str] = "bshd",
    ) -> bool:
        if sink is not None:
            head_dim_qk = q.size(-1)
            head_dim_v = v.size(-1)
            if head_dim_qk != head_dim_v or not _is_power_of_2(head_dim_qk):
                return False

        supported = qkv_format in _SUPPORTED_QKV_FORMATS

        return supported

    @staticmethod
    def execute(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        softmax_lse: torch.Tensor,
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        dbias: Optional[torch.Tensor],
        dropout_p: float,
        softmax_scale: float,
        causal: bool,
        window_size_left: int,
        window_size_right: int,
        bias: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        deterministic: bool,
        rng_state: Optional[torch.Tensor],
        is_v3_atomic_fp32: bool,
        how_v3_bf16_cvt: int,
        sink: Optional[torch.Tensor] = None,
        dsink: Optional[torch.Tensor] = None,
        qkv_format: Optional[str] = "bshd",
    ):
        if sink is None and _gfx942_gqa_hd64_bf16_atomic_bwd(
            q,
            k,
            v,
            dropout_p,
            causal,
            window_size_left,
            window_size_right,
            bias,
            alibi_slopes,
            deterministic,
            is_v3_atomic_fp32,
        ):
            _gfx942_gqa_hd64_bf16_atomic_backward(
                dout, q, k, v, out, softmax_lse, dq, dk, dv, softmax_scale, causal, how_v3_bf16_cvt, rng_state
            )
            result = None
        elif sink is None:
            result = _get_aiter_attn_kernels()["flash_attn_backward"](
                dout,
                q,
                k,
                v,
                out,
                softmax_lse,
                dq,
                dk,
                dv,
                dbias,
                dropout_p,
                softmax_scale,
                causal,
                window_size_left,
                window_size_right,
                bias,
                alibi_slopes,
                deterministic,
                rng_state,
                is_v3_atomic_fp32,
                how_v3_bf16_cvt,
            )
        else:
            assert (
                isinstance(rng_state, torch.Tensor)
                and rng_state.device.type == "cpu"
                and rng_state.dtype == torch.int64
                and rng_state.numel() == 2
            ), "Triton backward requires rng_state to be a CPU int64 tensor of shape [2]"
            philox_seed = int(rng_state[0].item())
            philox_offset = int(rng_state[1].item())

            # With a causal mask and more queries than keys, the first seqlen_q - seqlen_k query rows
            # see no key, so their dq is zero; aiter's Triton backward skips the query tiles that lie
            # wholly inside those rows and never writes their dq. The caller does not fill dq.
            rows_without_keys = q.size(1) - k.size(1)
            if causal and rows_without_keys > 0:
                dq[:, :rows_without_keys].zero_()

            result = _get_aiter_attn_kernels()["triton_flash_attn_onekernel_backward"](
                dout,
                q,
                k,
                v,
                out,
                softmax_lse,
                dq,
                dk,
                dv,
                dbias,
                softmax_scale,
                alibi_slopes,
                causal,
                None,  # cu_seqlens_q
                None,  # cu_seqlens_k
                q.size(1),  # max_seqlen_q
                k.size(1),  # max_seqlen_k
                dropout_p,
                philox_seed,
                philox_offset,
                USE_INT64_STRIDES=True,
                sink=sink,
                dsink=dsink,
                sliding_window=window_size_left if window_size_left >= 0 else 0,
            )

        return (
            result,
            dq,
            dk,
            dv,
            dbias,
            dsink,
        )


@_torch_custom_op_wrapper("primus_turbo::attention_aiter_forward_impl", mutates_args=(), device_types="cuda")
def attention_aiter_forward_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: Optional[torch.Tensor],
    alibi_slopes: Optional[torch.Tensor],
    return_lse: bool,
    return_softmax: bool,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    sink: Optional[torch.Tensor] = None,
    qkv_format: Optional[str] = "bshd",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "dropout_p": dropout_p,
        "softmax_scale": softmax_scale,
        "causal": causal,
        "window_size_left": window_size_left,
        "window_size_right": window_size_right,
        "bias": bias,
        "alibi_slopes": alibi_slopes,
        "return_lse": return_lse,
        "return_softmax": return_softmax,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
        "sink": sink,
        "qkv_format": qkv_format,
    }
    # TODO(ruibin): Add unified attention kernel dispatcher
    if not AttnFwdAiterBackend.can_handle(**kwargs):
        raise ValueError(
            f"AttnFwdAiterBackend cannot handle the given inputs: {_format_kwargs(kwargs)}. "
            f"Please check input constraints or choose a different backend."
        )

    return AttnFwdAiterBackend.execute(**kwargs)


@attention_aiter_forward_impl.register_fake
def _attention_aiter_forward_impl_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: Optional[torch.Tensor],
    alibi_slopes: Optional[torch.Tensor],
    return_lse: bool,
    return_softmax: bool,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    sink: Optional[torch.Tensor] = None,
    qkv_format: Optional[str] = "bshd",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, seq_len_q, num_heads_q, _ = q.shape
    _, _, _, head_dim_v = v.shape
    if qkv_format == "sbhd":
        out = torch.empty(
            (seq_len_q, batch_size, num_heads_q, head_dim_v), dtype=q.dtype, device=q.device
        ).permute(1, 0, 2, 3)
    elif qkv_format == "bhsd":
        out = torch.empty(
            (batch_size, num_heads_q, seq_len_q, head_dim_v), dtype=q.dtype, device=q.device
        ).permute(0, 2, 1, 3)
    else:
        out = torch.empty((batch_size, seq_len_q, num_heads_q, head_dim_v), dtype=q.dtype, device=q.device)
    softmax_lse = torch.empty((batch_size, num_heads_q, seq_len_q), dtype=torch.float32, device=q.device)
    S_dmask = torch.empty((0,), dtype=q.dtype, device=q.device)
    rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    return out, softmax_lse, S_dmask, rng_state


@_torch_custom_op_wrapper(
    "primus_turbo::attention_aiter_backward_impl",
    mutates_args=("dq", "dk", "dv"),
    device_types="cuda",
)
def attention_aiter_backward_impl(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: Optional[torch.Tensor],
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor],
    is_v3_atomic_fp32: bool,
    how_v3_bf16_cvt: int,
    dbias: Optional[torch.Tensor] = None,
    dsink: Optional[torch.Tensor] = None,
    sink: Optional[torch.Tensor] = None,
    qkv_format: Optional[str] = "bshd",
) -> None:
    kwargs = {
        "dout": dout,
        "q": q,
        "k": k,
        "v": v,
        "out": out,
        "softmax_lse": softmax_lse,
        "dq": dq,
        "dk": dk,
        "dv": dv,
        "dropout_p": dropout_p,
        "softmax_scale": softmax_scale,
        "causal": causal,
        "window_size_left": window_size_left,
        "window_size_right": window_size_right,
        "bias": bias,
        "alibi_slopes": alibi_slopes,
        "deterministic": deterministic,
        "rng_state": rng_state,
        "is_v3_atomic_fp32": is_v3_atomic_fp32,
        "how_v3_bf16_cvt": how_v3_bf16_cvt,
        "dbias": dbias,
        "dsink": dsink,
        "sink": sink,
        "qkv_format": qkv_format,
    }

    # TODO(ruibin): Add unified attention kernel dispatcher
    if not AttnBwdAiterBackend.can_handle(**kwargs):
        raise ValueError(
            f"AttnBwdAiterBackend cannot handle the given inputs: {_format_kwargs(kwargs)}. "
            f"Please check input constraints or choose a different backend."
        )

    AttnBwdAiterBackend.execute(**kwargs)


@attention_aiter_backward_impl.register_fake
def _attention_aiter_backward_impl_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: Optional[torch.Tensor],
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor],
    is_v3_atomic_fp32: bool,
    how_v3_bf16_cvt: int,
    dbias: Optional[torch.Tensor] = None,
    dsink: Optional[torch.Tensor] = None,
    sink: Optional[torch.Tensor] = None,
    qkv_format: Optional[str] = "bshd",
) -> None:
    return None


# =============================================================================
# Varlen Forward Backend
# =============================================================================


class AttnFwdAiterVarlenBackend(KernelBackend):
    @staticmethod
    def can_handle(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        dropout_p: float,
        softmax_scale: float,
        causal: bool,
        window_size_left: int,
        window_size_right: int,
        bias: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        return_lse: bool,
        return_softmax: bool,
    ) -> bool:
        if q.dtype not in (torch.bfloat16, torch.float16):
            return False
        if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
            return False
        if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
            return False
        return True

    @staticmethod
    def execute(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        dropout_p: float,
        softmax_scale: float,
        causal: bool,
        window_size_left: int,
        window_size_right: int,
        bias: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        return_lse: bool,
        return_softmax: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out, softmax_lse, S_dmask, rng_state = _get_aiter_attn_kernels()["flash_attn_varlen_forward"](
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            None,  # cu_seqlens_q_padded
            None,  # cu_seqlens_k_padded
            max_seqlen_q,
            max_seqlen_k,
            0,  # min_seqlen_q
            dropout_p,
            softmax_scale,
            causal=causal,
            logits_soft_cap=0.0,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
            sink_size=0,
            bias=bias,
            alibi_slopes=alibi_slopes,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            return_lse=return_lse,
            return_softmax=return_softmax,
            how_v3_bf16_cvt=1,
            block_table=None,
            out=None,
        )
        return out, softmax_lse, S_dmask, rng_state


# =============================================================================
# Varlen Backward Backend
# =============================================================================


class AttnBwdAiterVarlenBackend(KernelBackend):
    @staticmethod
    def can_handle(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        softmax_lse: torch.Tensor,
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        dropout_p: float,
        softmax_scale: float,
        causal: bool,
        window_size_left: int,
        window_size_right: int,
        alibi_slopes: Optional[torch.Tensor],
        deterministic: bool,
        rng_state: Optional[torch.Tensor],
        is_v3_atomic_fp32: bool,
        how_v3_bf16_cvt: int,
    ) -> bool:
        if q.dtype not in (torch.bfloat16, torch.float16):
            return False
        if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
            return False
        return True

    @staticmethod
    def execute(
        dout: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
        softmax_lse: torch.Tensor,
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        dropout_p: float,
        softmax_scale: float,
        causal: bool,
        window_size_left: int,
        window_size_right: int,
        alibi_slopes: Optional[torch.Tensor],
        deterministic: bool,
        rng_state: Optional[torch.Tensor],
        is_v3_atomic_fp32: bool,
        how_v3_bf16_cvt: int,
    ):
        _get_aiter_attn_kernels()["flash_attn_varlen_backward"](
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            alibi_slopes,
            deterministic,
            rng_state=rng_state,
            is_v3_atomic_fp32=is_v3_atomic_fp32,
            how_v3_bf16_cvt=how_v3_bf16_cvt,
            cu_seqlens_q_padded=None,
            cu_seqlens_k_padded=None,
        )


@_torch_custom_op_wrapper(
    "primus_turbo::attention_aiter_varlen_forward_impl", mutates_args=(), device_types="cuda"
)
def attention_aiter_varlen_forward_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: Optional[torch.Tensor],
    alibi_slopes: Optional[torch.Tensor],
    return_lse: bool,
    return_softmax: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
        "dropout_p": dropout_p,
        "softmax_scale": softmax_scale,
        "causal": causal,
        "window_size_left": window_size_left,
        "window_size_right": window_size_right,
        "bias": bias,
        "alibi_slopes": alibi_slopes,
        "return_lse": return_lse,
        "return_softmax": return_softmax,
    }
    if not AttnFwdAiterVarlenBackend.can_handle(**kwargs):
        raise ValueError(
            f"AttnFwdAiterVarlenBackend cannot handle the given inputs: {_format_kwargs(kwargs)}. "
            f"Varlen requires bf16/fp16, 3-D q/k/v in thd layout, and int32 cu_seqlens."
        )
    return AttnFwdAiterVarlenBackend.execute(**kwargs)


@attention_aiter_varlen_forward_impl.register_fake
def _attention_aiter_varlen_forward_impl_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    bias: Optional[torch.Tensor],
    alibi_slopes: Optional[torch.Tensor],
    return_lse: bool,
    return_softmax: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    total_q, nheads_q, _ = q.shape
    head_dim_v = v.shape[-1]
    out = torch.empty((total_q, nheads_q, head_dim_v), dtype=q.dtype, device=q.device)
    softmax_lse = torch.empty((nheads_q, total_q), dtype=torch.float32, device=q.device)
    S_dmask = torch.empty((0,), dtype=q.dtype, device=q.device)
    rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    return out, softmax_lse, S_dmask, rng_state


@_torch_custom_op_wrapper(
    "primus_turbo::attention_aiter_varlen_backward_impl",
    mutates_args=("dq", "dk", "dv"),
    device_types="cuda",
)
def attention_aiter_varlen_backward_impl(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor],
    is_v3_atomic_fp32: bool,
    how_v3_bf16_cvt: int,
) -> None:
    kwargs = {
        "dout": dout,
        "q": q,
        "k": k,
        "v": v,
        "out": out,
        "softmax_lse": softmax_lse,
        "dq": dq,
        "dk": dk,
        "dv": dv,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
        "dropout_p": dropout_p,
        "softmax_scale": softmax_scale,
        "causal": causal,
        "window_size_left": window_size_left,
        "window_size_right": window_size_right,
        "alibi_slopes": alibi_slopes,
        "deterministic": deterministic,
        "rng_state": rng_state,
        "is_v3_atomic_fp32": is_v3_atomic_fp32,
        "how_v3_bf16_cvt": how_v3_bf16_cvt,
    }
    if not AttnBwdAiterVarlenBackend.can_handle(**kwargs):
        raise ValueError(
            f"AttnBwdAiterVarlenBackend cannot handle the given inputs: {_format_kwargs(kwargs)}."
        )
    AttnBwdAiterVarlenBackend.execute(**kwargs)


@attention_aiter_varlen_backward_impl.register_fake
def _attention_aiter_varlen_backward_impl_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor],
    is_v3_atomic_fp32: bool,
    how_v3_bf16_cvt: int,
) -> None:
    return None
