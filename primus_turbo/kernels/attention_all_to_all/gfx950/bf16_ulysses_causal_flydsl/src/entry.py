###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ulysses causal attention with its all-to-alls inside: main's fused FlyDSL forward (pull q / k / v,
attention, push O) and fused backward (pull dO, the SBHD backward on this rank's heads, push dq / dk / dv
to the token owners), single node, batch 1.

Every rank holds its ``M`` tokens with every head; the call returns the attention output for those
tokens with every head, the attention running over the whole sequence ``S = n * M`` of the group on
this rank's ``hq / n`` query heads. Sequence split: with ``seq_chunk`` cs, global chunk ``c`` (cs tokens)
lives on rank ``c % n``; ``seq_chunk = 0`` is the contiguous split.

Entries (every rank of the group calls each one, in the same order, on one stream):

    create_context(group, bank_bytes) -> MegaAttnContext   collective: the symmetric workspace
    context_bytes(ranks, m, hq, hk, dqk, dv) -> int        the bank a call of that shape needs
    forward(q, k, v, *, ctx, seq_chunk=0, num_pull=32, softmax_scale=None) -> (out, saved)
    backward(dout, *saved, *, ctx, seq_chunk=0, softmax_scale=None) -> (dq, dk, dv)
    MegaAttnContext.destroy()                              collective: releases it

q ``[M, Hq, D]``, k ``[M, Hk, D]``, v ``[M, Hk, Dv]`` bfloat16 contiguous; out ``[M, Hq, Dv]``; saved =
``(q_h, k_h, v_h, o_h, lse)``, this rank's heads over the sequence ``[S, h_r, d]`` and the natural-log
lse ``[S, hq_r]`` fp32. ``Dv != D`` only for the MLA head dims (192 / 128, ``Hq == Hk``), whose
``softmax_scale`` may be given (default ``D ** -0.5``, the only scale of the other head dims).

The kernels spin on flags the peers' kernels set: a peer must not be queued behind a kernel that waits
on this rank (``GPU_MAX_HW_QUEUES`` unset or >= 4 beside overlapped collectives).
"""

import torch
import torch.distributed as dist

WORLD_SIZES = (2, 4)
# (heads of q per rank, heads of k per rank, dqk, dv) the tests cover
LOCAL_HEADS = ((16, 2, 128, 128), (8, 1, 128, 128), (8, 2, 128, 128), (8, 8, 192, 128), (16, 16, 192, 128))
TOKENS = (1024, 4096)  # tokens per rank, M, the tests cover (bounds included)


def _fail(message):
    raise ValueError(f"attention_all_to_all/gfx950/bf16_ulysses_causal_flydsl: {message}")


def _kernels():
    from . import a2a_attn_bwd_kernel, a2a_attn_kernel, workspace

    return a2a_attn_kernel, a2a_attn_bwd_kernel, workspace


def context_bytes(ranks, m, hq, hk, dqk, dv):
    """Bytes of one bank of the workspace for calls of this shape (forward and backward)."""
    fwd, bwd, _ = _kernels()
    hq_r, hk_r = hq // ranks, hk // ranks
    return max(
        fwd.a2a_attn_fwd_bank_bytes(m, ranks, hq_r, hk_r, dqk, dv),
        bwd.a2a_attn_bwd_bank_bytes(m, ranks, hq_r, hk_r, dqk, dv),
    )


class MegaAttnContext:
    """The group's symmetric workspace (main's ``CollectiveGemmWorkspace`` named ``mega_attn``): flag
    regions, the epoch state and two banks. Calls of the forward and the backward share it."""

    def __init__(self, group, bank_bytes):
        self.workspace = _kernels()[2].CollectiveGemmWorkspace(group, bank_bytes)
        self.group = group
        self.device = torch.device("cuda", torch.cuda.current_device())

    @property
    def bank_bytes(self):
        return self.workspace.bank_bytes

    def destroy(self):
        """Collective: wait until every rank is past its last call, then free the workspace."""
        if self.workspace is not None:
            self.workspace.destroy()
        self.workspace = None


def create_context(group, bank_bytes):
    """Collective over ``group``: a workspace whose banks hold ``bank_bytes`` (at least ``context_bytes``
    of the largest call it runs)."""
    if not dist.is_initialized() or group is None:
        _fail("needs an initialized torch.distributed process group")
    if group.size() not in WORLD_SIZES:
        _fail(f"a group of {group.size()} ranks is outside the claim {WORLD_SIZES}")
    if isinstance(bank_bytes, bool) or not isinstance(bank_bytes, int) or bank_bytes <= 0:
        _fail(f"bank_bytes must be a positive int, got {bank_bytes!r}")
    if torch.cuda.is_current_stream_capturing():
        _fail("a context cannot be created during graph capture")
    return MegaAttnContext(group, bank_bytes)


def _check_ctx(ctx):
    if not isinstance(ctx, MegaAttnContext) or getattr(ctx, "workspace", None) is None:
        _fail("ctx must be a live MegaAttnContext from create_context")
    if ctx.device.index != torch.cuda.current_device():
        _fail("the context belongs to another GPU")


def _check_bf16(name, t, dims, device):
    if not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16:
        _fail(f"{name} must be a bfloat16 tensor")
    if t.device != device or t.dim() != dims or not t.is_contiguous():
        _fail(f"{name} must be a contiguous {dims}-D tensor on {device}")


def _scale(softmax_scale, d, dv):
    """main's ulysses_mega_attn: the default scale given explicitly is the default."""
    if softmax_scale is None:
        return None
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)) or not softmax_scale > 0:
        _fail(f"softmax_scale must be a positive number, got {softmax_scale!r}")
    if abs(softmax_scale * d**0.5 - 1.0) <= 1e-12:
        return None
    if (d, dv) != (192, 128):
        _fail("softmax_scale other than d ** -0.5: MLA head dims (192 / 128) only")
    return float(softmax_scale)


def _shape(m, n, hq, hk, d, dv, seq_chunk):
    if hq % n or hk % n:
        _fail(f"the heads ({hq}, {hk}) must divide by the {n} ranks")
    if (hq // n, hk // n, d, dv) not in LOCAL_HEADS:
        _fail(f"local heads and dims {(hq // n, hk // n, d, dv)} are outside the claim {LOCAL_HEADS}")
    if not TOKENS[0] <= m <= TOKENS[1] or m % 128:
        _fail(f"{m} tokens per rank: a multiple of 128 in [{TOKENS[0]}, {TOKENS[1]}]")
    if isinstance(seq_chunk, bool) or not isinstance(seq_chunk, int) or seq_chunk < 0:
        _fail(f"seq_chunk must be an int >= 0, got {seq_chunk!r}")
    cs = seq_chunk or m
    if m % cs or cs % (256 if d != dv else 128):
        _fail(f"seq_chunk {seq_chunk}: it divides M and is a multiple of {256 if d != dv else 128}")
    return hq // n, hk // n


def forward(q, k, v, *, ctx, seq_chunk=0, num_pull=32, softmax_scale=None):
    """``(out, saved)``: the causal attention output for this rank's tokens with every head, and what
    the backward takes, ``(q_h, k_h, v_h, o_h, lse)``."""
    _check_ctx(ctx)
    for name, t in (("q", q), ("k", k), ("v", v)):
        _check_bf16(name, t, 3, ctx.device)
    M, hq, d = q.shape
    hk, dv = k.shape[1], v.shape[-1]
    if k.shape != (M, hk, d) or v.shape[:2] != (M, hk):
        _fail(f"q {tuple(q.shape)}, k {tuple(k.shape)} and v {tuple(v.shape)} do not agree")
    n = ctx.workspace.num_ranks
    hq_r, hk_r = _shape(M, n, hq, hk, d, dv, seq_chunk)
    scale = _scale(softmax_scale, d, dv)
    if isinstance(num_pull, bool) or not isinstance(num_pull, int) or not 1 <= num_pull <= 256:
        _fail(f"num_pull must be an int in [1, 256], got {num_pull!r}")
    fwd, bwd, _ = _kernels()
    reason = fwd.a2a_attn_fwd_unsupported(M, n, hq_r, hk_r, d, dv, seq_chunk, scale)
    if reason is None:
        reason = bwd.a2a_attn_bwd_unsupported(M, n, hq_r, hk_r, d, dv, seq_chunk, scale)
    if reason is not None:
        _fail(f"the fused kernels do not run this shape: {reason}")
    if context_bytes(n, M, hq, hk, d, dv) > ctx.bank_bytes:
        _fail(f"the context's banks hold {ctx.bank_bytes} bytes, this call needs {context_bytes(n, M, hq, hk, d, dv)}")
    # ulysses_mega_attn.UlyssesMegaAttnFunction.forward of main, fused path
    S = M * n
    q_h = q.new_empty(S, hq_r, d)
    k_h = q.new_empty(S, hk_r, d)
    v_h = q.new_empty(S, hk_r, dv)
    out = q.new_empty(M, hq, dv)
    o_h = q.new_empty(S, hq_r, dv)
    lse = q.new_empty(S, hq_r, dtype=torch.float32)
    fwd.ulysses_a2a_attn_fwd(
        q, k, v, q_h, k_h, v_h, o_h, lse, out, ctx.workspace,
        seq_chunk=seq_chunk, num_pull=num_pull, softmax_scale=scale,
    )  # fmt: skip
    return out, (q_h, k_h, v_h, o_h, lse)


def backward(dout, q_h, k_h, v_h, o_h, lse, *, ctx, seq_chunk=0, softmax_scale=None):
    """``(dq, dk, dv)`` for this rank's tokens with every head, from ``dout`` ``[M, Hq, Dv]`` and the
    ``saved`` tensors of the forward of the same call."""
    _check_ctx(ctx)
    for name, t in (("dout", dout), ("q_h", q_h), ("k_h", k_h), ("v_h", v_h), ("o_h", o_h)):
        _check_bf16(name, t, 3, ctx.device)
    n = ctx.workspace.num_ranks
    S, hq_r, d = q_h.shape
    hk_r, dv = k_h.shape[1], v_h.shape[-1]
    if S % n:
        _fail("q_h must be what forward returned (the sequence of the group)")
    M = S // n
    if dout.shape != (M, n * hq_r, dv) or k_h.shape != (S, hk_r, d) or v_h.shape != (S, hk_r, dv):
        _fail("dout and the saved tensors do not agree")
    if o_h.shape != (S, hq_r, dv):
        _fail("o_h must be what forward returned")
    if not isinstance(lse, torch.Tensor) or lse.dtype != torch.float32 or lse.shape != (S, hq_r):
        _fail(f"lse must be the float32 [{S}, {hq_r}] tensor forward returned")
    if not lse.is_contiguous() or lse.device != ctx.device:
        _fail("lse must be contiguous and on the device of the context")
    _shape(M, n, n * hq_r, n * hk_r, d, dv, seq_chunk)
    scale = _scale(softmax_scale, d, dv)
    _, bwd, _ = _kernels()
    reason = bwd.a2a_attn_bwd_unsupported(M, n, hq_r, hk_r, d, dv, seq_chunk, scale)
    if reason is not None:
        _fail(f"the fused backward does not run this shape: {reason}")
    if context_bytes(n, M, n * hq_r, n * hk_r, d, dv) > ctx.bank_bytes:
        _fail("the context's banks are smaller than this call needs")
    # ulysses_mega_attn.UlyssesMegaAttnFunction.backward of main, fused path
    dq = q_h.new_empty(M, n * hq_r, d)
    dk = q_h.new_empty(M, n * hk_r, d)
    dv_ = q_h.new_empty(M, n * hk_r, dv)
    bwd.ulysses_a2a_attn_bwd(
        dout, q_h, k_h, v_h, o_h, lse, dq, dk, dv_, ctx.workspace, seq_chunk=seq_chunk, softmax_scale=scale
    )
    return dq, dk, dv_
