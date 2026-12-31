###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional

import torch
import torch.distributed as dist

from primus_turbo.common.logger import logger
from primus_turbo.pytorch.core.attention_config import get_attention_config
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
)
from primus_turbo.pytorch.core.utils import get_device_compute_capability
from primus_turbo.pytorch.kernels.attention.attention_aiter_impl import (
    attention_aiter_backward_impl,
    attention_aiter_forward_impl,
    attention_aiter_varlen_backward_impl,
    attention_aiter_varlen_forward_impl,
)
from primus_turbo.pytorch.kernels.attention.attention_triton_impl import (
    attention_triton_backward_impl,
    attention_triton_forward_impl,
)
from primus_turbo.pytorch.ops.attention.attention_utils import (
    _infer_qkv_format,
    _resolve_is_v3_atomic_fp32_from_env,
    _restore_qkv_storage,
    block_scaling_node,
    get_p_scale,
)

from .usp.attention_a2a_helper import (
    get_attention_cp_a2a_helper,
    get_attention_varlen_cp_a2a_helper,
)
from .usp.attention_ring import ring_attn_bwd, ring_attn_fwd
from .usp.relay_a2a import relay_applies, relayed_all_to_all

# The functional all-to-all and the selective-checkpoint dispatch modes are private PyTorch APIs, checked on
# torch 2.16.0a0 (ROCm builds). Look them up once and fall back to the in-place collective when they are
# missing.
_HAS_FUNCTIONAL_ALL_TO_ALL = hasattr(torch.ops._c10d_functional, "all_to_all_single") and hasattr(
    torch.ops._c10d_functional, "wait_tensor"
)
try:
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    from torch.utils.checkpoint import (
        _CachedTorchDispatchMode,
        _CachingTorchDispatchMode,
    )

    _SELECTIVE_CHECKPOINT_MODES = (_CachingTorchDispatchMode, _CachedTorchDispatchMode)
except ImportError:
    _SELECTIVE_CHECKPOINT_MODES = ()


def _in_selective_checkpoint() -> bool:
    """Whether the call runs under a selective activation checkpoint, in its forward or its recompute."""
    return bool(_SELECTIVE_CHECKPOINT_MODES) and any(
        isinstance(mode, _SELECTIVE_CHECKPOINT_MODES) for mode in _get_current_dispatch_mode_stack()
    )


def _has_functional_all_to_all(group: dist.ProcessGroup) -> bool:
    """Whether the functional all-to-all can run on ``group``."""
    return _HAS_FUNCTIONAL_ALL_TO_ALL and bool(getattr(group, "group_name", None))


def _all_to_all_forward(
    input: torch.Tensor,
    group: dist.ProcessGroup,
    relay_group: Optional[dist.ProcessGroup] = None,
    relay_chunk_bytes: Optional[int] = None,
) -> torch.Tensor:
    """Equal-split all-to-all along dim 0, for the forward passes.

    Under a selective activation checkpoint, goes through the functional collective so that the
    checkpoint can keep its output: policies that save ``_c10d_functional.all_to_all_single`` then
    reuse it when they recompute the forward. ``dist.all_to_all_single`` fills a preallocated buffer
    and returns only a work handle, so a recompute has to exchange the data again. The functional op
    costs more per call than the in-place one, which shows on small exchanges, so other calls keep the
    in-place exchange. Under ``torch.compile`` the in-place call is kept as well: Dynamo traces it into
    the functional op.

    With ``relay_group``, a pair's exchange is relayed through it (``usp.relay_a2a``) when possible, in chunks of
    at most ``relay_chunk_bytes``. Eagerly, the relay's calls follow the same rule: functional under a selective
    activation checkpoint, in place otherwise. Under ``torch.compile`` they stay functional, as they were
    traced before: Dynamo would trace an in-place call into the functional op followed by a copy into its
    preallocated buffer.
    """
    n = group.size()
    assert input.shape[0] % n == 0, (
        f"all-to-all dim 0 ({input.shape[0]}) is not divisible by the group size ({n})"
    )
    if relay_group is not None and relay_applies(input, group, relay_group):
        functional = _has_functional_all_to_all(relay_group) and (
            torch.compiler.is_compiling() or _in_selective_checkpoint()
        )
        return relayed_all_to_all(input, relay_group, functional=functional, chunk_bytes=relay_chunk_bytes)
    if not torch.compiler.is_compiling() and _has_functional_all_to_all(group) and _in_selective_checkpoint():
        splits = [input.shape[0] // n] * n
        out = torch.ops._c10d_functional.all_to_all_single(input, splits, splits, group.group_name)
        return torch.ops._c10d_functional.wait_tensor(out)
    out = torch.empty_like(input)
    dist.all_to_all_single(out, input, group=group)
    return out


def _all_to_all_backward(
    input: torch.Tensor,
    group: dist.ProcessGroup,
    relay_group: Optional[dist.ProcessGroup] = None,
    relay_chunk_bytes: Optional[int] = None,
) -> torch.Tensor:
    """Equal-split all-to-all along dim 0, for the backward passes; relayed like ``_all_to_all_forward``."""
    if relay_group is not None and relay_applies(input, group, relay_group):
        return relayed_all_to_all(input, relay_group, functional=False, chunk_bytes=relay_chunk_bytes)
    out = torch.empty_like(input)
    dist.all_to_all_single(out, input, group=group)
    return out


class AttentionCKFunctionCPA2A(torch.autograd.Function):
    """
    QKV split by attention heads and a2a
    Refer the paper `DeepSpeed Ulysses <https://arxiv.org/abs/2309.14509>` for detail.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse,
        return_softmax,
        is_grad_enabled,
        ulysses_group,
        ring_group,
        how_v3_bf16_cvt: Optional[int] = 1,
        qkv_format: Optional[str] = "bshd",
        ulysses_relay_group: Optional[dist.ProcessGroup] = None,
        ulysses_relay_chunk_bytes: Optional[int] = None,
    ):
        # MI355 (gfx950): better perf when is_v3_atomic_fp32=False
        # Controlled by env var PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32
        is_v3_atomic_fp32 = _resolve_is_v3_atomic_fp32_from_env()

        # Avoid aiter print warning when how_v3_bf16_cvt!=0 in gfx950.
        if get_device_compute_capability() >= (9, 5):
            how_v3_bf16_cvt = 0

        assert bias is None
        is_grad = is_grad_enabled and any(x.requires_grad for x in [q, k, v])
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        n = ulysses_group.size()
        b, s, h_q, d_qk = q.shape
        _, _, h_kv, d_v = v.shape
        # Shape is always [b, s, h, d];
        if qkv_format == "sbhd":
            # sbhd is encoded in strides.
            # transpose(0,1) yields a contiguous [s, b, h, d] view for A2A.
            q = q.transpose(0, 1)
            k = k.transpose(0, 1)
            v = v.transpose(0, 1)
            seq_dim = 0  # A2A
        elif qkv_format == "bhsd":
            # bhsd is encoded in strides.
            # transpose(1, 2) yields a contiguous [b, h, s, d] view for A2A.
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            seq_dim = 2
        else:
            # bshd
            seq_dim = 1

        s = s * n
        assert h_q % n == 0
        assert h_kv % n == 0
        attn_helper = get_attention_cp_a2a_helper(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n)

        qkv = attn_helper.combine_qkv_before_a2a(q, k, v)
        qkv_out = _all_to_all_forward(qkv, ulysses_group, ulysses_relay_group, ulysses_relay_chunk_bytes)
        q_local_heads, k_local_heads, v_local_heads = attn_helper.splits_qkv_after_a2a(qkv_out)

        if d_qk % 8 != 0:
            q_local_heads = torch.nn.functional.pad(q_local_heads, [0, 8 - d_qk % 8])
            k_local_heads = torch.nn.functional.pad(k_local_heads, [0, 8 - d_qk % 8])
        if d_v % 8 != 0:
            v_local_heads = torch.nn.functional.pad(v_local_heads, [0, 8 - d_v % 8])

        # Ring attention kernel expects shape [b, s, h, d].
        if qkv_format == "sbhd":
            q_local_heads = q_local_heads.transpose(0, 1)
            k_local_heads = k_local_heads.transpose(0, 1)
            v_local_heads = v_local_heads.transpose(0, 1)
        elif qkv_format == "bhsd":
            q_local_heads = q_local_heads.transpose(1, 2)
            k_local_heads = k_local_heads.transpose(1, 2)
            v_local_heads = v_local_heads.transpose(1, 2)

        assert not return_softmax
        assert dropout_p == 0.0
        out_padded, softmax_lse, S_dmask, rng_state = ring_attn_fwd(
            ring_group,
            attention_aiter_forward_impl,
            q_local_heads,
            k_local_heads,
            v_local_heads,
            softmax_scale=softmax_scale,
            dropout_p=dropout_p,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            bias=bias,
            alibi_slopes=alibi_slopes,
            return_lse=True,
            return_softmax=return_softmax and dropout_p > 0,
            qkv_format=qkv_format,
        )

        if is_grad:
            ctx.save_for_backward(
                q_local_heads, k_local_heads, v_local_heads, out_padded, softmax_lse, rng_state
            )
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.bias = bias
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
            ctx.d_qk = d_qk
            ctx.is_v3_atomic_fp32 = is_v3_atomic_fp32
            ctx.how_v3_bf16_cvt = how_v3_bf16_cvt
            ctx.attn_helper = attn_helper
            ctx.ulysses_group = ulysses_group
            ctx.ulysses_relay_group = ulysses_relay_group
            ctx.ulysses_relay_chunk_bytes = ulysses_relay_chunk_bytes
            ctx.ring_group = ring_group
            ctx.seq_dim = seq_dim
            ctx.qkv_format = qkv_format

        output_local_heads = out_padded[..., :d_v]

        if qkv_format == "sbhd":
            # Transpose ring-attn output back to A2A layout [s, b, h, d].
            output_local_heads = output_local_heads.transpose(0, 1)
        elif qkv_format == "bhsd":
            # Transpose ring-attn output back to A2A layout [b, h, s, d].
            output_local_heads = output_local_heads.transpose(1, 2)

        output_local_heads = attn_helper.reshape_o_before_a2a(output_local_heads)
        output_local_tokens = _all_to_all_forward(
            output_local_heads, ulysses_group, ulysses_relay_group, ulysses_relay_chunk_bytes
        )
        output_local_tokens = attn_helper.reshape_o_after_a2a(output_local_tokens)

        if qkv_format == "sbhd":
            output_local_tokens = output_local_tokens.transpose(0, 1)
        elif qkv_format == "bhsd":
            output_local_tokens = output_local_tokens.transpose(1, 2)

        result = [output_local_tokens]
        if return_lse:
            result.append(softmax_lse)
        if return_softmax:
            result.append(S_dmask)

        return result[0] if len(result) == 1 else tuple(result)

    @staticmethod
    def backward(ctx, dout, *args):
        (
            q_local_heads,
            k_local_heads,
            v_local_heads,
            output_padded,
            softmax_lse,
            rng_state,
        ) = ctx.saved_tensors
        attn_helper = ctx.attn_helper

        # dout carries sbhd strides; transpose to contiguous for A2A view ops.
        if ctx.qkv_format == "sbhd":
            dout = dout.transpose(0, 1)
        elif ctx.qkv_format == "bhsd":
            dout = dout.transpose(1, 2)

        dout = attn_helper.reshape_do_before_a2a(dout)

        dout_local_heads = _all_to_all_backward(
            dout, ctx.ulysses_group, ctx.ulysses_relay_group, ctx.ulysses_relay_chunk_bytes
        )

        dout_local_heads = attn_helper.reshape_do_after_a2a(dout_local_heads)

        dbias = None

        d_qk = ctx.d_qk
        d_v = dout_local_heads.size(3)
        dout_padded = dout_local_heads
        if d_v % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout_local_heads, [0, 8 - d_v % 8])
        if d_qk != d_v:
            v_local_heads = torch.nn.functional.pad(v_local_heads, [0, d_qk - d_v])
            output_padded = torch.nn.functional.pad(output_padded, [0, d_qk - d_v])
            dout_padded = torch.nn.functional.pad(dout_local_heads, [0, d_qk - d_v])

        if ctx.qkv_format == "sbhd":
            # Transpose dout_padded back to [b, s, h, d] for ring attention kernel.
            dout_padded = dout_padded.transpose(0, 1)
        elif ctx.qkv_format == "bhsd":
            # Transpose dout_padded back to [b, h, s, d] for ring attention kernel.
            dout_padded = dout_padded.transpose(1, 2)

        dq, dk, dv = ring_attn_bwd(
            ctx.ring_group,
            attention_aiter_backward_impl,
            dout_padded,
            q_local_heads,
            k_local_heads,
            v_local_heads,
            output_padded,
            softmax_lse,
            dbias=dbias,
            dropout_p=ctx.dropout_p,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_size_left=ctx.window_size[0],
            window_size_right=ctx.window_size[1],
            bias=ctx.bias,
            alibi_slopes=ctx.alibi_slopes,
            deterministic=ctx.deterministic,
            rng_state=rng_state,
            is_v3_atomic_fp32=ctx.is_v3_atomic_fp32,
            how_v3_bf16_cvt=ctx.how_v3_bf16_cvt,
            qkv_format=ctx.qkv_format,
        )

        dq = dq[..., :d_qk]  # We could have padded the head dimension
        dk = dk[..., :d_qk]
        dv = dv[..., :d_v]

        # Transpose back to A2A layout for gradient all-to-all.
        if ctx.qkv_format == "sbhd":
            dq = dq.transpose(0, 1)
            dk = dk.transpose(0, 1)
            dv = dv.transpose(0, 1)
        elif ctx.qkv_format == "bhsd":
            dq = dq.transpose(1, 2)
            dk = dk.transpose(1, 2)
            dv = dv.transpose(1, 2)

        dqkv = attn_helper.combine_dqkv_before_a2a(dq, dk, dv)
        dqkv_out = _all_to_all_backward(
            dqkv, ctx.ulysses_group, ctx.ulysses_relay_group, ctx.ulysses_relay_chunk_bytes
        )
        dq_local_tokens, dk_local_tokens, dv_local_tokens = attn_helper.split_dqkv_after_a2a(dqkv_out)

        if ctx.qkv_format == "sbhd":
            dq_local_tokens = dq_local_tokens.transpose(0, 1)
            dk_local_tokens = dk_local_tokens.transpose(0, 1)
            dv_local_tokens = dv_local_tokens.transpose(0, 1)
        elif ctx.qkv_format == "bhsd":
            dq_local_tokens = dq_local_tokens.transpose(1, 2)
            dk_local_tokens = dk_local_tokens.transpose(1, 2)
            dv_local_tokens = dv_local_tokens.transpose(1, 2)

        return (
            dq_local_tokens,
            dk_local_tokens,
            dv_local_tokens,
            None,
            None,
            None,
            None,
            dbias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,  # ulysses_relay_group
            None,  # ulysses_relay_chunk_bytes
        )


def _pack_head_blocks(x: torch.Tensor, n: int) -> torch.Tensor:
    """Local tokens [b, s / n, h, d] (any layout) -> contiguous send buffer [n, s / n, b, h / n, d] whose block
    r is head block r: one copy."""
    b, s_local, h, d = x.shape
    return x.unflatten(2, (n, h // n)).permute(2, 1, 0, 3, 4).contiguous()


def _as_sbhd(buf: torch.Tensor) -> torch.Tensor:
    """[n, s / n, b, h / n, d] whose block r is sequence chunk r, i.e. [s, b, h / n, d] in memory -> a
    [b, s, h / n, d] view with SBHD strides: no copy."""
    n, s_local, b, h_local, d = buf.shape
    return buf.view(n * s_local, b, h_local, d).transpose(0, 1)


def _unpack_head_blocks(buf: torch.Tensor, qkv_format: str) -> torch.Tensor:
    """Received [n, s / n, b, h / n, d] whose block r is head block r -> local tokens [b, s / n, h, d] laid out
    as ``qkv_format`` (layout in strides, like the inputs): one copy."""
    n, s_local, b, h_local, d = buf.shape
    if qkv_format == "sbhd":
        return buf.permute(1, 2, 0, 3, 4).contiguous().view(s_local, b, n * h_local, d).transpose(0, 1)
    if qkv_format == "bhsd":
        return buf.permute(2, 0, 3, 1, 4).contiguous().view(b, n * h_local, s_local, d).transpose(1, 2)
    return buf.permute(2, 1, 0, 3, 4).contiguous().view(b, s_local, n * h_local, d)


@torch.compiler.assume_constant_result  # a trace keeps the attention config it is traced with (attention_config)
def _v4_forward_enabled() -> bool:
    return get_attention_config().v4_bf16_fwd


@torch.compiler.assume_constant_result  # runs while torch.compile traces, which cannot trace a logger call
def _log_copy_light_unused(why: str) -> bool:
    logger.warning(f"ulysses_copy_light is not used, the call takes the default exchange: {why}", once=True)
    return True


def _copy_light_applies(
    q, v, causal, dropout_p, bias, alibi_slopes, return_attn_probs, ring_group, qkv_format
) -> bool:
    """Whether ``AttentionCKFunctionCPA2ACopyLight`` handles the call: Ulysses only (a ring group of one
    rank), no dropout, bias or ALiBi, no attention probabilities returned, equal q / k and v head sizes
    that need no padding, and not a call the default exchange may run on the v4 forward: that kernel reads
    BSHD only, and copy-light hands the kernels SBHD. Every other call takes ``AttentionCKFunctionCPA2A``,
    logged once per reason."""
    d_qk, d_v = q.shape[-1], v.shape[-1]
    if dist.get_world_size(ring_group) != 1:
        why = "the ring group has more than one rank"
    elif dropout_p != 0.0 or bias is not None or alibi_slopes is not None or return_attn_probs:
        why = "dropout, bias, ALiBi or returned attention probabilities"
    elif d_qk != d_v or d_qk % 8 != 0:
        why = "the q / k and v head sizes differ or are not a multiple of 8"
    elif qkv_format == "bshd" and not causal and _v4_forward_enabled():
        why = "the v4 forward is on (AttentionConfig.v4_bf16_fwd) and reads BSHD only"
    else:
        return True
    _log_copy_light_unused(why)
    return False


class AttentionCKFunctionCPA2ACopyLight(torch.autograd.Function):
    """Ulysses attention with one all-to-all per tensor, in layouts the attention kernels read and write
    in place (``flash_attn_usp_func(..., ulysses_copy_light=True)``).

    ``AttentionCKFunctionCPA2A`` concatenates q, k and v into one buffer and moves every tensor into and out
    of the exchange layout with a copy on each side of the all-to-all. Here each rank holds local tokens
    [b, s / n, h, d] of q, k and v (BSHD, SBHD or BHSD in strides) and:
      - q, k, v: one copy each into a send buffer [n, s / n, b, h / n, d] whose block r is head block r.
        Block r of the received buffer is then sequence chunk r: the buffer is the full sequence of this
        rank's heads in SBHD order, and the kernel reads it as it is (``qkv_format="sbhd"``).
      - out: the kernel writes it in SBHD, which is already its send layout (block r = sequence chunk r);
        one copy puts the received head blocks into the inputs' layout.
      - backward: dout is packed like q; the kernel writes dq, dk and dv in SBHD straight into their send
        buffers; one copy each puts the received head blocks into the inputs' layout.
    That is four exchanges per direction instead of two, each of one tensor, with one copy per tensor.
    The attention kernels are those of ``AttentionCKFunctionCPA2A`` with a ring group of one rank, always
    called with ``qkv_format="sbhd"``, where that function passes the inputs' format.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        softmax_scale,
        causal,
        window_size,
        deterministic,
        return_lse,
        is_grad_enabled,
        ulysses_group,
        how_v3_bf16_cvt: Optional[int] = 1,
        qkv_format: Optional[str] = "bshd",
        ulysses_relay_group: Optional[dist.ProcessGroup] = None,
        ulysses_relay_chunk_bytes: Optional[int] = None,
    ):
        # As in AttentionCKFunctionCPA2A.
        is_v3_atomic_fp32 = _resolve_is_v3_atomic_fp32_from_env()
        if get_device_compute_capability() >= (9, 5):
            how_v3_bf16_cvt = 0

        is_grad = is_grad_enabled and any(x.requires_grad for x in [q, k, v])
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        n = ulysses_group.size()
        assert q.shape[2] % n == 0
        assert k.shape[2] % n == 0

        def exchange(x):
            return _all_to_all_forward(x, ulysses_group, ulysses_relay_group, ulysses_relay_chunk_bytes)

        q_local_heads, k_local_heads, v_local_heads = (
            _as_sbhd(exchange(_pack_head_blocks(x, n))) for x in (q, k, v)
        )
        out, softmax_lse, _, rng_state = attention_aiter_forward_impl(
            q_local_heads,
            k_local_heads,
            v_local_heads,
            softmax_scale=softmax_scale,
            dropout_p=0.0,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            bias=None,
            alibi_slopes=None,
            return_lse=True,
            return_softmax=False,
            qkv_format="sbhd",
        )

        if is_grad:
            ctx.save_for_backward(q_local_heads, k_local_heads, v_local_heads, out, softmax_lse, rng_state)
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.deterministic = deterministic
            ctx.is_v3_atomic_fp32 = is_v3_atomic_fp32
            ctx.how_v3_bf16_cvt = how_v3_bf16_cvt
            ctx.ulysses_group = ulysses_group
            ctx.ulysses_relay_group = ulysses_relay_group
            ctx.ulysses_relay_chunk_bytes = ulysses_relay_chunk_bytes
            ctx.qkv_format = qkv_format

        # out is [b, s, h / n, d] over [s, b, h / n, d] memory: its transpose is the send buffer.
        b, s, h_local, d_v = out.shape
        out_send = out.transpose(0, 1).contiguous().view(n, s // n, b, h_local, d_v)
        output = _unpack_head_blocks(exchange(out_send), qkv_format)

        if return_lse:
            return output, softmax_lse
        return output

    @staticmethod
    def backward(ctx, dout, *args):
        q_local_heads, k_local_heads, v_local_heads, out, softmax_lse, rng_state = ctx.saved_tensors
        n = ctx.ulysses_group.size()

        def exchange(x):
            return _all_to_all_backward(
                x, ctx.ulysses_group, ctx.ulysses_relay_group, ctx.ulysses_relay_chunk_bytes
            )

        dout_local_heads = _as_sbhd(exchange(_pack_head_blocks(dout, n)))
        # Send buffers [n, s / n, b, h / n, d] (block r = sequence chunk r); the kernel writes their SBHD views.
        grad_sends = []
        for x in (q_local_heads, k_local_heads, v_local_heads):
            b, s, h_local, d = x.shape
            grad_sends.append(torch.empty((n, s // n, b, h_local, d), dtype=x.dtype, device=x.device))
        dq, dk, dv = (_as_sbhd(g) for g in grad_sends)

        attention_aiter_backward_impl(
            dout_local_heads,
            q_local_heads,
            k_local_heads,
            v_local_heads,
            out,
            softmax_lse,
            dq=dq,
            dk=dk,
            dv=dv,
            dropout_p=0.0,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_size_left=ctx.window_size[0],
            window_size_right=ctx.window_size[1],
            bias=None,
            alibi_slopes=None,
            deterministic=ctx.deterministic,
            rng_state=rng_state,
            is_v3_atomic_fp32=ctx.is_v3_atomic_fp32,
            how_v3_bf16_cvt=ctx.how_v3_bf16_cvt,
            qkv_format="sbhd",
        )

        dq, dk, dv = (_unpack_head_blocks(exchange(g), ctx.qkv_format) for g in grad_sends)
        return (
            dq,
            dk,
            dv,
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            None,  # deterministic
            None,  # return_lse
            None,  # is_grad_enabled
            None,  # ulysses_group
            None,  # how_v3_bf16_cvt
            None,  # qkv_format
            None,  # ulysses_relay_group
            None,  # ulysses_relay_chunk_bytes
        )


class AttentionTritonFunctionCPA2A(torch.autograd.Function):
    """
    QKV split by attention heads and a2a
    Refer the paper `DeepSpeed Ulysses <https://arxiv.org/abs/2309.14509>` for detail.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        return_lse,
        return_softmax,
        is_grad,
        use_fp8,
        ulysses_group,
        ring_group,
        ulysses_relay_group=None,
        ulysses_relay_chunk_bytes=None,
    ):
        assert bias is None
        assert dist.get_world_size(ring_group) == 1, (
            "currently ring attention not supported for fp8, since triton implementation does not use the standard flash attention interface"
        )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        n = ulysses_group.size()
        b, s, h_q, d_qk = q.shape
        _, _, h_kv, d_v = v.shape
        s = s * n
        assert h_q % n == 0
        assert h_kv % n == 0
        # bshd only
        seq_dim = 1
        attn_helper = get_attention_cp_a2a_helper(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n)

        qkv = attn_helper.combine_qkv_before_a2a(q, k, v)
        qkv_out = _all_to_all_forward(qkv, ulysses_group, ulysses_relay_group, ulysses_relay_chunk_bytes)
        q_local_heads, k_local_heads, v_local_heads = attn_helper.splits_qkv_after_a2a(qkv_out)

        q_local_heads, q_descale = block_scaling_node(q_local_heads, use_fp8=use_fp8)
        k_local_heads, k_descale = block_scaling_node(k_local_heads, use_fp8=use_fp8)
        v_local_heads, v_descale = block_scaling_node(v_local_heads, use_fp8=use_fp8)
        p_scale = get_p_scale(use_fp8)

        output_local_heads, softmax_lse, exp_scores = attention_triton_forward_impl(
            q_local_heads,
            k_local_heads,
            v_local_heads,
            p_scale,
            q_descale,
            k_descale,
            v_descale,
            dropout_p,
            softmax_scale,
            causal,
            window_size[0],
            window_size[1],
            bias,
            alibi_slopes,
            return_softmax,
            use_fp8,
        )

        # save_ctx for backward
        if is_grad:
            # q, k, v should be fp8 when set use_fp8 to True
            ctx.save_for_backward(
                q_local_heads,
                k_local_heads,
                v_local_heads,
                output_local_heads,
                softmax_lse,
                alibi_slopes,
                bias,
                q_descale,
                k_descale,
                v_descale,
            )
            ctx.sm_scale = softmax_scale
            ctx.p_scale = p_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.use_fp8 = use_fp8
            ctx.cu_seqlens_q = None
            ctx.cu_seqlens_k = None
            ctx.max_seqlens_q = q_local_heads.shape[1]
            ctx.max_seqlens_k = k_local_heads.shape[1]
            ctx.attn_helper = attn_helper
            ctx.seq_dim = seq_dim
            ctx.ulysses_group = ulysses_group
            ctx.ulysses_relay_group = ulysses_relay_group
            ctx.ulysses_relay_chunk_bytes = ulysses_relay_chunk_bytes

        output_local_heads = attn_helper.reshape_o_before_a2a(output_local_heads)
        output_local_tokens = _all_to_all_forward(
            output_local_heads, ulysses_group, ulysses_relay_group, ulysses_relay_chunk_bytes
        )
        output_local_tokens = attn_helper.reshape_o_after_a2a(output_local_tokens)

        result = [output_local_tokens]
        if return_lse:
            result.append(softmax_lse)
        if return_softmax:
            result.append(exp_scores)
        return result[0] if len(result) == 1 else tuple(result)

    @staticmethod
    def backward(ctx, dout, *args):
        (
            q_local_heads,
            k_local_heads,
            v_local_heads,
            output_local_heads,
            softmax_lse,
            alibi_slopes,
            bias,
            q_descale,
            k_descale,
            v_descale,
        ) = ctx.saved_tensors
        assert bias is None, "Currently bias is not supported by fa backward function."
        assert dout.dtype is torch.bfloat16, f"dout should be bfloat16 but get {dout.dtype}"
        attn_helper = ctx.attn_helper

        dout = attn_helper.reshape_do_before_a2a(dout)
        dout_local_heads = _all_to_all_backward(
            dout, ctx.ulysses_group, ctx.ulysses_relay_group, ctx.ulysses_relay_chunk_bytes
        )
        dout_local_heads = attn_helper.reshape_do_after_a2a(dout_local_heads)

        dq_local_heads, dk_local_heads, dv_local_heads = attention_triton_backward_impl(
            dout_local_heads,
            q_local_heads,
            k_local_heads,
            v_local_heads,
            output_local_heads,
            q_descale,
            k_descale,
            v_descale,
            ctx.p_scale,
            softmax_lse,
            None,
            None,
            None,
            ctx.cu_seqlens_q,
            ctx.cu_seqlens_k,
            ctx.max_seqlens_q,
            ctx.max_seqlens_k,
            ctx.sm_scale,
            ctx.causal,
            int(ctx.window_size[0]),
            int(ctx.window_size[1]),
            alibi_slopes,
            ctx.use_fp8,
        )

        dqkv = attn_helper.combine_dqkv_before_a2a(dq_local_heads, dk_local_heads, dv_local_heads)
        dqkv_out = _all_to_all_backward(
            dqkv, ctx.ulysses_group, ctx.ulysses_relay_group, ctx.ulysses_relay_chunk_bytes
        )
        dq_local_tokens, dk_local_tokens, dv_local_tokens = attn_helper.split_dqkv_after_a2a(dqkv_out)

        return (
            dq_local_tokens,
            dk_local_tokens,
            dv_local_tokens,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,  # ulysses_relay_group
            None,  # ulysses_relay_chunk_bytes
        )


class AttentionVarlenCKFunctionCPA2A(torch.autograd.Function):
    """Variable-length (THD / cu_seqlens) Ulysses A2A context-parallel attention.

    Packed inputs are [t_local, h, d] (no batch dim); A2A redistributes so each
    rank attends over the full packed sequence with a head shard, then scatters
    the output back.

    The caller passes the GLOBAL cu_seqlens for the full t = t_local * n sequence.
    The shard is contiguous-by-rank and splits_qkv_after_a2a reassembles the n
    source-rank slices in rank order, so post-A2A tokens are in global order and
    the global cu_seqlens / max_seqlen apply unchanged (no per-shard offset).
    """

    @staticmethod
    def forward(
        ctx,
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
        deterministic,
        return_lse,
        return_softmax,
        is_grad,
        ulysses_group,
        ring_group,
    ):
        assert bias is None
        if ring_group is not None and dist.get_world_size(ring_group) > 1:
            raise NotImplementedError("varlen USP supports Ulysses A2A only; ring is not supported")
        assert dropout_p == 0.0, "varlen USP does not support dropout"
        assert q.dim() == 3 and k.dim() == 3, "varlen USP expects packed [t, h, d] (thd) inputs"
        assert q.dtype is torch.bfloat16 and k.dtype is torch.bfloat16 and v.dtype is torch.bfloat16, (
            "varlen USP (aiter) only supports bfloat16 q/k/v"
        )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)

        is_v3_atomic_fp32 = _resolve_is_v3_atomic_fp32_from_env()
        # Avoid aiter print warning when how_v3_bf16_cvt!=0 in gfx950.
        how_v3_bf16_cvt = 0 if get_device_compute_capability() >= (9, 5) else 1

        n = ulysses_group.size()
        t_local, h_q, d_qk = q.shape
        _, h_kv, d_v = v.shape
        # Ulysses shards the head dim across the CP group, so head counts must divide n.
        assert h_q % n == 0, f"num query heads {h_q} must be divisible by ulysses degree {n}"
        assert h_kv % n == 0, f"num kv heads {h_kv} must be divisible by ulysses degree {n}"
        t = t_local * n
        attn_helper = get_attention_varlen_cp_a2a_helper(t, h_q, h_kv, d_qk, d_v, n)

        qkv = attn_helper.combine_qkv_before_a2a(q, k, v)
        qkv_out = _all_to_all_forward(qkv, ulysses_group)
        q_local_heads, k_local_heads, v_local_heads = attn_helper.splits_qkv_after_a2a(qkv_out)

        # Post-A2A each rank holds the full packed sequence [t, h//n, d] in GLOBAL
        # token order, so the GLOBAL cu_seqlens / max_seqlen apply directly.
        head_size_q_og = q_local_heads.size(-1)
        head_size_v_og = v_local_heads.size(-1)
        if head_size_q_og % 8 != 0:
            q_local_heads = torch.nn.functional.pad(q_local_heads, [0, 8 - head_size_q_og % 8])
            k_local_heads = torch.nn.functional.pad(k_local_heads, [0, 8 - head_size_q_og % 8])
        if head_size_v_og % 8 != 0:
            v_local_heads = torch.nn.functional.pad(v_local_heads, [0, 8 - head_size_v_og % 8])

        out_padded, softmax_lse, S_dmask, rng_state = attention_aiter_varlen_forward_impl(
            q=q_local_heads,
            k=k_local_heads,
            v=v_local_heads,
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
            return_softmax=return_softmax and dropout_p > 0,
        )

        if is_grad:
            ctx.save_for_backward(
                q_local_heads,
                k_local_heads,
                v_local_heads,
                out_padded,
                softmax_lse,
                cu_seqlens_q,
                cu_seqlens_k,
                rng_state,
            )
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
            ctx.dropout_p = dropout_p
            ctx.max_seqlen_q = max_seqlen_q
            ctx.max_seqlen_k = max_seqlen_k
            ctx.head_size_q_og = head_size_q_og
            ctx.head_size_v_og = head_size_v_og
            ctx.is_v3_atomic_fp32 = is_v3_atomic_fp32
            ctx.how_v3_bf16_cvt = how_v3_bf16_cvt
            ctx.attn_helper = attn_helper
            ctx.ulysses_group = ulysses_group

        # Strip head-dim padding before the output A2A. Slicing the last dim can
        # make the tensor non-contiguous, so force contiguous before the view.
        output_local_heads = out_padded[..., :head_size_v_og].contiguous()
        output_local_heads = attn_helper.reshape_o_before_a2a(output_local_heads)
        output_local_tokens = _all_to_all_forward(output_local_heads, ulysses_group)
        output_local_tokens = attn_helper.reshape_o_after_a2a(output_local_tokens)

        result = [output_local_tokens]
        if return_lse:
            result.append(softmax_lse)
        if return_softmax:
            result.append(S_dmask)
        return result[0] if len(result) == 1 else tuple(result)

    @staticmethod
    def backward(ctx, dout, *args):
        (
            q_local_heads,
            k_local_heads,
            v_local_heads,
            out_padded,
            softmax_lse,
            cu_seqlens_q,
            cu_seqlens_k,
            rng_state,
        ) = ctx.saved_tensors
        assert dout.dtype is torch.bfloat16, f"dout should be bfloat16 but get {dout.dtype}"
        attn_helper = ctx.attn_helper
        head_size_q_og = ctx.head_size_q_og
        head_size_v_og = ctx.head_size_v_og

        # Output-grad A2A: per-rank token shard [t//n, h, d] -> full-seq head shard
        # [t, h//n, d] in GLOBAL token order (matches the saved q/k/v/out layout).
        dout = attn_helper.reshape_do_before_a2a(dout)
        dout_local_heads = torch.empty_like(dout)
        torch.distributed.all_to_all_single(dout_local_heads, dout, group=ctx.ulysses_group)
        dout_local_heads = attn_helper.reshape_do_after_a2a(dout_local_heads)

        # Pad head dim to match the (possibly padded) saved q/k/v/out.
        dout_padded = dout_local_heads
        if head_size_v_og % 8 != 0:
            dout_padded = torch.nn.functional.pad(dout_local_heads, [0, 8 - head_size_v_og % 8])

        dq_local_heads = torch.empty_like(q_local_heads)
        dk_local_heads = torch.empty_like(k_local_heads)
        dv_local_heads = torch.empty_like(v_local_heads)

        attention_aiter_varlen_backward_impl(
            dout=dout_padded,
            q=q_local_heads,
            k=k_local_heads,
            v=v_local_heads,
            out=out_padded,
            softmax_lse=softmax_lse,
            dq=dq_local_heads,
            dk=dk_local_heads,
            dv=dv_local_heads,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=ctx.max_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            dropout_p=ctx.dropout_p,
            softmax_scale=ctx.softmax_scale,
            causal=ctx.causal,
            window_size_left=int(ctx.window_size[0]),
            window_size_right=int(ctx.window_size[1]),
            alibi_slopes=ctx.alibi_slopes,
            deterministic=ctx.deterministic,
            rng_state=rng_state,
            is_v3_atomic_fp32=ctx.is_v3_atomic_fp32,
            how_v3_bf16_cvt=ctx.how_v3_bf16_cvt,
        )

        # Strip head-dim padding before the gradient A2A. Slicing the last dim can
        # make the tensor non-contiguous, so force contiguous before the view.
        dq_local_heads = dq_local_heads[..., :head_size_q_og].contiguous()
        dk_local_heads = dk_local_heads[..., :head_size_q_og].contiguous()
        dv_local_heads = dv_local_heads[..., :head_size_v_og].contiguous()

        dqkv = attn_helper.combine_dqkv_before_a2a(dq_local_heads, dk_local_heads, dv_local_heads)
        dqkv_out = torch.empty_like(dqkv)
        torch.distributed.all_to_all_single(dqkv_out, dqkv, group=ctx.ulysses_group)
        dq_local_tokens, dk_local_tokens, dv_local_tokens = attn_helper.split_dqkv_after_a2a(dqkv_out)

        return (
            dq_local_tokens,
            dk_local_tokens,
            dv_local_tokens,
            None,  # cu_seqlens_q
            None,  # cu_seqlens_k
            None,  # max_seqlen_q
            None,  # max_seqlen_k
            None,  # dropout_p
            None,  # softmax_scale
            None,  # causal
            None,  # window_size
            None,  # bias
            None,  # alibi_slopes
            None,  # deterministic
            None,  # return_lse
            None,  # return_softmax
            None,  # is_grad
            None,  # ulysses_group
            None,  # ring_group
        )


def flash_attn_usp_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    bias=None,
    alibi_slopes=None,
    deterministic=False,
    return_lse=False,
    return_attn_probs=False,
    ulysses_group=None,
    ring_group=None,
    qkv_format: Optional[str] = None,
    ulysses_relay_group: Optional[dist.ProcessGroup] = None,
    ulysses_relay_chunk_bytes: Optional[int] = None,
    ulysses_copy_light: bool = False,
):
    """Ulysses (and ring) context-parallel attention.

    ``ulysses_relay_group``: optional group of all ranks of the node, in which every Ulysses pair is two
    consecutive ranks (2i, 2i + 1). With a ``ulysses_group`` of two ranks, the all-to-alls of at least
    ``usp.relay_a2a.MIN_RELAY_BYTES`` then go over all the node's links instead of the pair's one;
    otherwise it has no effect.
    ``ulysses_relay_chunk_bytes``: the relay moves each exchange in chunks of at most this many bytes, which
    bounds its temporary memory (``None``: ``usp.relay_a2a.RELAY_CHUNK_BYTES``; 0 or negative: one chunk). How to
    choose it is described next to ``RELAY_CHUNK_BYTES``.
    Every rank of the relay group must make the same calls in the same order with the same shapes, or a call
    can hang or return wrong data without an error: with data-parallel replicas on the node, all their batches
    need the same shape.
    ``ulysses_copy_light``: exchange q, k, v and the output one tensor at a time, in layouts the attention
    kernels read and write in place (``AttentionCKFunctionCPA2ACopyLight``): fewer layout copies around the
    exchanges, for twice as many all-to-all calls. In our training runs it paid off with two-rank Ulysses
    groups, most together with the relay, and not with eight-rank groups at long sequences. It applies to
    Ulysses-only calls (a ring group of one rank) without dropout, bias or ALiBi and with equal q / k and v
    head sizes that are multiples of 8. With the v4 forward on (``AttentionConfig(v4_bf16_fwd=True)``),
    non-causal BSHD calls are excluded too, since that kernel does not read the SBHD that copy-light gives
    it. Other calls take the default exchange, which is logged once. The relay applies to each exchange of at
    least ``MIN_RELAY_BYTES``: with grouped-query attention, those of k and v can be below it while those of
    q and the output are relayed.
    """
    if qkv_format is None:
        qkv_format = _infer_qkv_format(q, k, v)

    if ulysses_copy_light and _copy_light_applies(
        q, v, causal, dropout_p, bias, alibi_slopes, return_attn_probs, ring_group, qkv_format
    ):
        return AttentionCKFunctionCPA2ACopyLight.apply(
            q,
            k,
            v,
            softmax_scale,
            causal,
            window_size,
            deterministic,
            return_lse,
            torch.is_grad_enabled(),
            ulysses_group,
            1,
            qkv_format,
            ulysses_relay_group,
            ulysses_relay_chunk_bytes,
        )

    return AttentionCKFunctionCPA2A.apply(
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        deterministic,
        return_lse,
        return_attn_probs,
        torch.is_grad_enabled(),
        ulysses_group,
        ring_group,
        1,
        qkv_format,
        ulysses_relay_group,
        ulysses_relay_chunk_bytes,
    )


def flash_attn_varlen_usp_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    bias=None,
    alibi_slopes=None,
    deterministic=False,
    return_lse=False,
    return_attn_probs=False,
    ulysses_group=None,
    ring_group=None,
):
    """Variable-length (THD / cu_seqlens) Ulysses A2A context-parallel attention.

    Mirrors ``flash_attn_varlen_func`` but runs under a context-parallel group.
    Packs sequences back-to-back along dim 0; each rank passes its local token
    shard q/k/v of shape (t_local, nheads, headdim) together with the GLOBAL
    cu_seqlens / max_seqlen describing the full t = t_local * cp_size sequence.

    Ulysses A2A only -- ``ring_group`` must be unset or size 1.
    """
    return AttentionVarlenCKFunctionCPA2A.apply(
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
        deterministic,
        return_lse,
        return_attn_probs,
        torch.is_grad_enabled(),
        ulysses_group,
        ring_group,
    )


def flash_attn_fp8_usp_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    bias=None,
    alibi_slopes=None,
    deterministic=False,
    return_lse=False,
    return_attn_probs=False,
    fp8_config: Optional[Float8QuantConfig] = None,
    ulysses_group=None,
    ring_group=None,
    ulysses_relay_group: Optional[dist.ProcessGroup] = None,
    ulysses_relay_chunk_bytes: Optional[int] = None,
):
    """FP8 Ulysses context-parallel attention; ``ulysses_relay_group`` and ``ulysses_relay_chunk_bytes`` as in
    ``flash_attn_usp_func``."""
    # q/k/v are logically [b, s, h, d] in every layout; only their storage differs.
    # The A2A packing (combine_qkv_before_a2a) copies any storage into contiguous buffers.
    qkv_format = _infer_qkv_format(q, k, v)

    # Default config: blockwise with block_size=64
    if fp8_config is None:
        fp8_config = Float8QuantConfig(
            granularity=ScalingGranularity.BLOCKWISE,
            block_size=64,
        )

    # Check if config is supported
    if fp8_config.granularity != ScalingGranularity.BLOCKWISE:
        raise ValueError(
            f"flash_attn_fp8_func only supports BLOCKWISE granularity, but got {fp8_config.granularity}"
        )
    if fp8_config.block_size != 64:
        raise ValueError(
            f"flash_attn_fp8_func only supports block_size=64, but got block_size={fp8_config.block_size}"
        )

    o = AttentionTritonFunctionCPA2A.apply(
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        bias,
        alibi_slopes,
        return_lse,
        return_attn_probs,
        torch.is_grad_enabled(),
        True,
        ulysses_group,
        ring_group,
        ulysses_relay_group,
        ulysses_relay_chunk_bytes,
    )

    return _restore_qkv_storage(o, qkv_format)
