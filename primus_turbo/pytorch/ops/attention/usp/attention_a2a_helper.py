###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from functools import lru_cache
from typing import Tuple

import torch


def check_usp_qkv_shapes(q, k, v, ulysses_group):
    """Validate logical [b, s, h, d] q/k/v for Ulysses attention.

    q and kv may have different sequence lengths (e.g. joint text + image keys),
    but k and v must agree with each other, and batch / head-dim must match q.
    """
    if ulysses_group is None:
        raise ValueError("flash_attn_usp: ulysses_group must be a process group, got None")
    for name, x in (("q", q), ("k", k), ("v", v)):
        if x.dim() != 4:
            raise ValueError(f"flash_attn_usp: {name} must be 4-D [b, s, h, d], got shape {tuple(x.shape)}")
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"flash_attn_usp: q, k, v must share a dtype, got {q.dtype}, {k.dtype}, {v.dtype}")
    if not (q.device == k.device == v.device):
        raise ValueError(
            f"flash_attn_usp: q, k, v must be on one device, got {q.device}, {k.device}, {v.device}"
        )
    if k.shape[:3] != v.shape[:3]:
        raise ValueError(
            f"flash_attn_usp: k and v must share batch, sequence and heads, got {tuple(k.shape)} and {tuple(v.shape)}"
        )
    if q.shape[0] != k.shape[0]:
        raise ValueError(f"flash_attn_usp: q and k batch differ: {q.shape[0]} vs {k.shape[0]}")
    if q.shape[3] != k.shape[3]:
        raise ValueError(f"flash_attn_usp: q and k head dim differ: {q.shape[3]} vs {k.shape[3]}")
    if q.shape[2] % k.shape[2] != 0:
        raise ValueError(f"flash_attn_usp: q heads {q.shape[2]} not a multiple of kv heads {k.shape[2]}")


def check_usp_causal_lengths(causal, s, s_kv, who):
    """Refuse causal attention whose global q is longer than its global kv, before any communication.

    The causal mask is aligned to the bottom right, so the first ``s - s_kv`` query rows would have no key at all and
    their output would be undefined (the kernels leave them unspecified). ``s`` and ``s_kv`` are the global lengths
    (the local lengths times the Ulysses size).
    """
    if causal and s > s_kv:
        raise ValueError(
            f"{who}: causal attention with q longer than kv is not supported (the first {s - s_kv} query rows "
            f"would have no key), got global q={s} kv={s_kv}"
        )


def check_usp_varlen_lengths(q, k, v, causal, cu_seqlens_q, cu_seqlens_k, who):
    """Validate the lengths of packed (THD) Ulysses attention, before any communication.

    ``q``, ``k`` and ``v`` are the local token shards ``[t_local, h, d]``. They go through one all-to-all, so they must
    carry the same number of tokens. ``cu_seqlens_q`` and ``cu_seqlens_k`` are the global cumulative lengths, as the op
    takes them; they must describe the same number of sequences.

    With ``causal``, a sequence whose q is longer than its kv is refused, for the reason of
    :func:`check_usp_causal_lengths`: the mask is aligned to the bottom right, so the first ``q_len - kv_len``
    query rows of that sequence would have no key at all and their output would be undefined. That comparison
    reads the ``cu_seqlens`` values on the host, which synchronizes the stream once per causal forward, so it is
    skipped when the two arguments are the same tensor (self-attention: the lengths are equal) and while a CUDA graph
    is being captured.
    """
    if not (q.shape[0] == k.shape[0] == v.shape[0]):
        raise ValueError(
            f"{who}: q, k and v must carry the same number of local tokens, got {q.shape[0]}, {k.shape[0]} "
            f"and {v.shape[0]}"
        )
    if cu_seqlens_q is cu_seqlens_k:
        return
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError(
            f"{who}: cu_seqlens_q and cu_seqlens_k must describe the same number of sequences, got "
            f"{cu_seqlens_q.numel() - 1} and {cu_seqlens_k.numel() - 1}"
        )
    if not causal or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        return
    lens_q = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
    lens_k = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
    longer = torch.nonzero(lens_q > lens_k).flatten().tolist()
    if longer:
        i = longer[0]
        raise ValueError(
            f"{who}: causal attention with q longer than kv is not supported (sequence {i} has q={int(lens_q[i])} "
            f"and kv={int(lens_k[i])}, so its first {int(lens_q[i] - lens_k[i])} query rows would have no key; "
            f"{len(longer)} of {lens_q.numel()} sequences have q longer than kv)"
        )


def check_usp_fp8_seqlens(s, s_kv, block_size):
    """Validate the global q / kv sequence lengths of the FP8 Ulysses path.

    FP8 attention scales q, k and v per block of ``block_size`` tokens after the all-to-all, where
    every rank holds the full sequence, so each global length (local length times the Ulysses
    size) must be a multiple of ``block_size``. Raises before any communication.
    """
    for name, val in (("q", s), ("kv", s_kv)):
        if val % block_size != 0:
            raise ValueError(
                f"flash_attn_fp8_usp: global {name} sequence length {val} (local length times the "
                f"Ulysses size) is not divisible by the FP8 block size {block_size}"
            )


class AttentionCPA2AHelper:
    """AttentionCPA2AHelper: a helper to transpose tensor for CP A2A"""

    def __init__(self, b, s, h_q, h_kv, d_qk, d_v, seq_dim, n, s_kv=None):
        # ``s`` is the global query sequence length; ``s_kv`` the global key/value
        # sequence length (defaults to ``s``). Both are the sums of the per-rank
        # shards, so each must be divisible by ``n``.
        # seq_dim semantics:
        #   0 -> sbhd (input local layout [s/n, b, h, d])
        #   1 -> bshd (input local layout [b, s/n, h, d])
        #   2 -> bhsd (input local layout [b, h, s/n, d])
        assert seq_dim in (0, 1, 2), f"unsupported seq_dim: {seq_dim}"
        if s_kv is None:
            s_kv = s
        for name, val in (("q sequence length", s), ("kv sequence length", s_kv)):
            if val % n != 0:
                raise ValueError(f"Ulysses all-to-all: {name} {val} is not divisible by the group size {n}")
        for name, val in (("q heads", h_q), ("kv heads", h_kv)):
            if val % n != 0:
                raise ValueError(
                    f"Ulysses all-to-all: number of {name} {val} is not divisible by the group size {n}"
                )
        self.seq_dim = seq_dim
        self.s_q = s
        self.s_kv = s_kv

        self.qkv_shape_traits = ((n, b, s, h_q, d_qk), (n, b, s_kv, h_kv, d_qk), (n, b, s_kv, h_kv, d_v))

        self.o_shape_traits = (n, b, s, h_q, d_v)

        self.combine_splits = (
            b * s * h_q * d_qk // n // n,
            b * s_kv * h_kv * d_qk // n // n,
            b * s_kv * h_kv * d_v // n // n,
        )

    def combine_qkv_before_a2a(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Combine and reshape qkv before all2all

        Args:
            q (torch.Tensor): query tensor of local seq with full heads
                seq_dim==1: (b, s // n, h_q,    d_qk)
                seq_dim==0: (s // n, b, h_q,    d_qk)
                seq_dim==2: (b, h_q,    s // n, d_qk)
            k (torch.Tensor): key tensor with the analogous layout
            v (torch.Tensor): value tensor with the analogous layout

        Returns:
            qkv (torch.Tensor): qkv combined tensor (n, -1)
        """
        if self.seq_dim == 1:
            # [b, s // n, h, d] -> [b, s // n, n, h // n, d] -> [n, b, s // n, h // n, d] -> [n, -1]
            q, k, v = (
                x.view(b, s // n, n, h // n, d).movedim(-3, 0).contiguous().view(n, -1)
                for x, (n, b, s, h, d) in zip((q, k, v), self.qkv_shape_traits)
            )
        elif self.seq_dim == 2:
            # [b, h, s // n, d] -> [b, n, h // n, s // n, d] -> [n, b, h // n, s // n, d] -> [n, -1]
            q, k, v = (
                x.view(b, n, h // n, s // n, d).movedim(1, 0).contiguous().view(n, -1)
                for x, (n, b, s, h, d) in zip((q, k, v), self.qkv_shape_traits)
            )
        else:
            # [s // n, b, h, d] -> [s // n, b, n, h // n, d] -> [n, s // n, b, h // n, d] -> [n, -1]
            q, k, v = (
                x.view(s // n, b, n, h // n, d).movedim(-3, 0).contiguous().view(n, -1)
                for x, (n, b, s, h, d) in zip((q, k, v), self.qkv_shape_traits)
            )

        qkv = torch.cat((q, k, v), dim=1).contiguous()
        return qkv

    def splits_qkv_after_a2a(self, qkv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split and reshape qkv after all2all

        Args:
            qkv (torch.Tensor): qkv tensor of local heads (n, -1)

        Returns:
            q_local_heads, k_local_heads, v_local_heads (Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
                seq_dim==1: (b, s,     h // n, d)
                seq_dim==0: (s, b,     h // n, d)
                seq_dim==2: (b, h // n, s,     d)
        """
        q, k, v = torch.split(qkv, self.combine_splits, dim=1)
        if self.seq_dim == 1:
            # [n, b, s // n, h // n, d] -> [b, n, s // n, h // n, d] -> [b, s, h // n, d]
            q, k, v = (
                x.view(n, b, s // n, h // n, d).movedim(0, 1).contiguous().view(b, s, h // n, d)
                for x, (n, b, s, h, d) in zip((q, k, v), self.qkv_shape_traits)
            )
        elif self.seq_dim == 2:
            # [n, b, h // n, s // n, d] -> [b, h // n, n, s // n, d] -> [b, h // n, s, d]
            q, k, v = (
                x.view(n, b, h // n, s // n, d).movedim(0, 2).contiguous().view(b, h // n, s, d)
                for x, (n, b, s, h, d) in zip((q, k, v), self.qkv_shape_traits)
            )
        else:
            # [n, s // n, b, h // n, d] -> [s, b, h // n, d]
            q, k, v = (
                x.view(n, s // n, b, h // n, d).contiguous().view(s, b, h // n, d)
                for x, (n, b, s, h, d) in zip((q, k, v), self.qkv_shape_traits)
            )
        return q, k, v

    def reshape_o_before_a2a(self, o: torch.Tensor) -> torch.Tensor:
        """Reshape output before all2all

        Args:
            o (torch.Tensor): output of local heads
                seq_dim==1: (b, s,     h // n, d)
                seq_dim==0: (s, b,     h // n, d)
                seq_dim==2: (b, h // n, s,     d)

        Returns:
            o_reshaped (torch.Tensor): (n, b, ..., ..., d) ready for all_to_all_single
        """

        n, b, s, h, d = self.o_shape_traits
        if self.seq_dim == 1:
            # [b, s, h // n, d] -> [b, n, s // n, h // n, d] -> [n, b, s // n, h // n, d]
            o = o.view(b, n, s // n, h // n, d).movedim(1, 0).contiguous()
        elif self.seq_dim == 2:
            # [b, h // n, s, d] -> [b, h // n, n, s // n, d] -> [n, b, h // n, s // n, d]
            # Use reshape (not view) because when d_v < d_qk, input may be non-contiguous
            # along the s/d boundary after `out_padded[..., :d_v].transpose(1, 2)`.
            o = o.reshape(b, h // n, n, s // n, d).movedim(2, 0).contiguous()
        else:
            # [s, b, h // n, d] -> [n, s // n, b, h // n, d]
            o = o.view(n, s // n, b, h // n, d).contiguous()
        return o

    def reshape_o_after_a2a(self, o: torch.Tensor) -> torch.Tensor:
        """Reshape output after all2all

        Args:
            o (torch.Tensor): output of local seq (n, b, ..., ..., d)

        Returns:
            o_reshaped (torch.Tensor):
                seq_dim==1: (b, s // n, h,     d)
                seq_dim==0: (s // n, b, h,     d)
                seq_dim==2: (b, h,     s // n, d)
        """
        n, b, s, h, d = self.o_shape_traits
        if self.seq_dim == 1:
            # [n, b, s // n, h // n, d] -> [b, s // n, n, h // n, d] -> [b, s // n, h, d]
            o = o.movedim(0, -3).contiguous().view(b, s // n, h, d)
        elif self.seq_dim == 2:
            # [n, b, h // n, s // n, d] -> [b, n, h // n, s // n, d] -> [b, h, s // n, d]
            o = o.movedim(0, 1).contiguous().view(b, h, s // n, d)
        else:
            # [n, s // n, b, h // n, d] -> [s // n, b, n, h // n, d] -> [s // n, b, h, d]
            o = o.movedim(0, 2).contiguous().view(s // n, b, h, d)

        return o

    def reshape_do_before_a2a(self, d_o: torch.Tensor) -> torch.Tensor:
        """Reshape output grad before all2all

        Args:
            d_o (torch.Tensor): output grad of local seq
                seq_dim==1: (b, s // n, h,     d)
                seq_dim==0: (s // n, b, h,     d)
                seq_dim==2: (b, h,     s // n, d)

        Returns:
            d_o_reshaped torch.Tensor: (n, b, ..., ..., d) ready for all_to_all_single
        """
        n, b, s, h, d = self.o_shape_traits
        if self.seq_dim == 1:
            # [b, s // n, h, d] -> [b, s // n, n , h // n, d] -> [n, b, s // n, h // n, d]
            d_o = d_o.view(b, s // n, n, h // n, d).movedim(-3, 0).contiguous()
        elif self.seq_dim == 2:
            # [b, h, s // n, d] -> [b, n, h // n, s // n, d] -> [n, b, h // n, s // n, d]
            d_o = d_o.view(b, n, h // n, s // n, d).movedim(1, 0).contiguous()
        else:
            # [s // n, b, h, d] -> [s // n, b, n, h // n, d] -> [n, s // n, b, h // n, d]
            d_o = d_o.view(s // n, b, n, h // n, d).movedim(-3, 0).contiguous()
        return d_o

    def reshape_do_after_a2a(self, d_o: torch.Tensor) -> torch.Tensor:
        """Reshape output grad after all2all

        Args:
            d_o (torch.Tensor): output grad of local head (n, b, ..., ..., d)

        Returns:
            d_o_reshaped torch.Tensor:
                seq_dim==1: (b, s,     h // n, d)
                seq_dim==0: (s, b,     h // n, d)
                seq_dim==2: (b, h // n, s,     d)
        """
        n, b, s, h, d = self.o_shape_traits
        if self.seq_dim == 1:
            # [n, b, s // n, h // n, d] -> [b, n, s // n, h // n, d] -> [b, s, h // n, d]
            d_o = d_o.movedim(0, 1).contiguous().view(b, s, h // n, d)
        elif self.seq_dim == 2:
            # [n, b, h // n, s // n, d] -> [b, h // n, n, s // n, d] -> [b, h // n, s, d]
            d_o = d_o.movedim(0, 2).contiguous().view(b, h // n, s, d)
        else:
            # [n, s // n, b, h // n, d] -> [s, b, h // n, d]
            d_o = d_o.contiguous().view(s, b, h // n, d)
        return d_o

    def combine_dqkv_before_a2a(self, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor) -> torch.Tensor:
        """Combine qkv tensor of local heads before a2a

        Args:
            dq (torch.Tensor): dq local heads
            dk (torch.Tensor): dk local heads
            dv (torch.Tensor): dv local heads
                seq_dim==1: (b, s,     h // n, d)
                seq_dim==0: (s, b,     h // n, d)
                seq_dim==2: (b, h // n, s,     d)

        Returns:
            d_qkv torch.Tensor: dqkv of local heads (n, -1)
        """

        if self.seq_dim == 1:
            # [b, s, h // n, d] -> [b, n, s // n, h // n, d] -> [n, b, s // n, h // n, d] -> [n, -1]
            dq, dk, dv = (
                x.view(b, n, s // n, h // n, d).movedim(1, 0).contiguous().view(n, -1)
                for x, (n, b, s, h, d) in zip((dq, dk, dv), self.qkv_shape_traits)
            )
        elif self.seq_dim == 2:
            # [b, h // n, s, d] -> [b, h // n, n, s // n, d] -> [n, b, h // n, s // n, d] -> [n, -1]
            # Use reshape (not view) for the first step because when d_v < d_qk, dv may be
            # non-contiguous along the s/d boundary after `dv[..., :d_v].transpose(1, 2)`.
            dq, dk, dv = (
                x.reshape(b, h // n, n, s // n, d).movedim(2, 0).contiguous().view(n, -1)
                for x, (n, b, s, h, d) in zip((dq, dk, dv), self.qkv_shape_traits)
            )
        else:
            # [s, b, h // n, d] -> [n, s // n, b, h // n, d] -> [n, -1]
            dq, dk, dv = (
                x.view(n, s // n, b, h // n, d).contiguous().view(n, -1)
                for x, (n, b, s, h, d) in zip((dq, dk, dv), self.qkv_shape_traits)
            )
        dqkv = torch.cat((dq, dk, dv), dim=1).contiguous()

        return dqkv

    def split_dqkv_after_a2a(self, dqkv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split qkv tensor of local seq after a2a

        Args:
            dqkv (torch.Tensor): dqkv of local seq (n, -1)

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: dq, dk, dv of local seq
                seq_dim==1: (b, s // n, h,     d)
                seq_dim==0: (s // n, b, h,     d)
                seq_dim==2: (b, h,     s // n, d)
        """
        dq, dk, dv = torch.split(dqkv, self.combine_splits, dim=1)
        if self.seq_dim == 1:
            # [n, b, s // n, h // n, d] -> [b, s // n, n, h // n, d] -> [b, s // n, h, d]
            dq, dk, dv = (
                x.view(n, b, s // n, h // n, d).movedim(0, -3).contiguous().view(b, s // n, h, d)
                for x, (n, b, s, h, d) in zip((dq, dk, dv), self.qkv_shape_traits)
            )
        elif self.seq_dim == 2:
            # [n, b, h // n, s // n, d] -> [b, n, h // n, s // n, d] -> [b, h, s // n, d]
            dq, dk, dv = (
                x.view(n, b, h // n, s // n, d).movedim(0, 1).contiguous().view(b, h, s // n, d)
                for x, (n, b, s, h, d) in zip((dq, dk, dv), self.qkv_shape_traits)
            )
        else:
            # [n, s // n, b, h // n, d] -> [s // n, b, n, h // n, d] -> [s // n, b, h, d]
            dq, dk, dv = (
                x.view(n, s // n, b, h // n, d).movedim(0, 2).contiguous().view(s // n, b, h, d)
                for x, (n, b, s, h, d) in zip((dq, dk, dv), self.qkv_shape_traits)
            )
        return dq, dk, dv


@lru_cache
def get_attention_cp_a2a_helper(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n, s_kv=None):
    attn_helper = AttentionCPA2AHelper(b, s, h_q, h_kv, d_qk, d_v, seq_dim, n, s_kv)
    return attn_helper


class AttentionVarlenCPA2AHelper:
    """Ulysses A2A reshape helper for packed (THD) sequences.

    Tensors are [t_local, h, d] (no batch dim), where ``t_local = t // n`` is the
    per-rank token shard and ``t`` is the total packed length across the CP group.
    Before A2A each rank holds [t//n, h, d] (its token shard, all heads); after A2A
    each rank holds [t, h//n, d] (the full packed sequence, its head shard).
    """

    def __init__(self, t, h_q, h_kv, d_qk, d_v, n):
        assert t % n == 0, f"total packed tokens {t} must be divisible by cp size {n}"
        assert h_q % n == 0 and h_kv % n == 0
        self.n = n
        self.t = t
        # (t, h, d) traits per tensor for q / k / v.
        self.qkv_traits = ((h_q, d_qk), (h_kv, d_qk), (h_kv, d_v))
        self.o_traits = (h_q, d_v)
        self.combine_splits = (
            t * h_q * d_qk // n // n,
            t * h_kv * d_qk // n // n,
            t * h_kv * d_v // n // n,
        )

    def _combine_before_a2a(self, tensors, traits_iter):
        n, t = self.n, self.t
        outs = []
        for x, (h, d) in zip(tensors, traits_iter):
            # [t//n, h, d] -> [t//n, n, h//n, d] -> [n, t//n, h//n, d] -> [n, -1]
            outs.append(x.view(t // n, n, h // n, d).movedim(1, 0).contiguous().view(n, -1))
        return torch.cat(outs, dim=1).contiguous()

    def combine_qkv_before_a2a(self, q, k, v):
        return self._combine_before_a2a((q, k, v), self.qkv_traits)

    def splits_qkv_after_a2a(self, qkv):
        n, t = self.n, self.t
        q, k, v = torch.split(qkv, self.combine_splits, dim=1)
        outs = []
        for x, (h, d) in zip((q, k, v), self.qkv_traits):
            # [n, t//n, h//n, d] -> [t, h//n, d]  (seq reassembled in global order)
            outs.append(x.view(n, t // n, h // n, d).contiguous().view(t, h // n, d))
        return outs[0], outs[1], outs[2]

    def reshape_o_before_a2a(self, o):
        n, t = self.n, self.t
        h, d = self.o_traits
        # [t, h//n, d] -> [n, t//n, h//n, d]
        return o.view(n, t // n, h // n, d).contiguous()

    def reshape_o_after_a2a(self, o):
        n, t = self.n, self.t
        h, d = self.o_traits
        # [n, t//n, h//n, d] -> [t//n, n, h//n, d] -> [t//n, h, d]
        return o.movedim(0, 1).contiguous().view(t // n, h, d)

    def reshape_do_before_a2a(self, d_o):
        n, t = self.n, self.t
        h, d = self.o_traits
        # [t//n, h, d] -> [t//n, n, h//n, d] -> [n, t//n, h//n, d]
        return d_o.view(t // n, n, h // n, d).movedim(1, 0).contiguous()

    def reshape_do_after_a2a(self, d_o):
        n, t = self.n, self.t
        h, d = self.o_traits
        # [n, t//n, h//n, d] -> [t, h//n, d]
        return d_o.view(n, t // n, h // n, d).contiguous().view(t, h // n, d)

    def combine_dqkv_before_a2a(self, dq, dk, dv):
        # dq/dk/dv arrive as [t, h//n, d] in global token order (unlike q/k/v
        # before fwd a2a which are [t//n, h, d]). Split the token dim by rank
        # (n outer, t//n inner) so row r holds rank r's token shard.
        n, t = self.n, self.t
        outs = []
        for x, (h, d) in zip((dq, dk, dv), self.qkv_traits):
            # [t, h//n, d] -> [n, t//n, h//n, d] -> [n, -1]
            outs.append(x.view(n, t // n, h // n, d).contiguous().view(n, -1))
        return torch.cat(outs, dim=1).contiguous()

    def split_dqkv_after_a2a(self, dqkv):
        n, t = self.n, self.t
        dq, dk, dv = torch.split(dqkv, self.combine_splits, dim=1)
        outs = []
        for x, (h, d) in zip((dq, dk, dv), self.qkv_traits):
            # [n, t//n, h//n, d] -> [t//n, n, h//n, d] -> [t//n, h, d]
            outs.append(x.view(n, t // n, h // n, d).movedim(0, 1).contiguous().view(t // n, h, d))
        return outs[0], outs[1], outs[2]


@lru_cache
def get_attention_varlen_cp_a2a_helper(t, h_q, h_kv, d_qk, d_v, n):
    return AttentionVarlenCPA2AHelper(t, h_q, h_kv, d_qk, d_v, n)
