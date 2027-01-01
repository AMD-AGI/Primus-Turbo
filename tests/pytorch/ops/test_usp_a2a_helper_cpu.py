###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU-only checks of the Ulysses all-to-all packing with different q and kv sequence lengths.

The all-to-all is emulated in-process: row ``j`` of rank ``i``'s send buffer becomes row ``i``
of rank ``j``'s receive buffer, which is what ``all_to_all_single`` does with equal splits.
"""

import inspect

import pytest
import torch

from primus_turbo.pytorch.ops.attention.usp.attention_a2a_helper import (
    AttentionCPA2AHelper,
    check_usp_causal_lengths,
    check_usp_fp8_seqlens,
    check_usp_qkv_shapes,
    check_usp_varlen_lengths,
    get_attention_cp_a2a_helper,
)

SEQ_DIM_OF = {"sbhd": 0, "bshd": 1, "bhsd": 2}


def test_the_key_value_length_parameter_is_named_s_kv():
    """Primus reads these two signatures (``usp_accepts_kv_length``) to learn that this Primus-Turbo takes keys of another
    length than the queries: Turbo exports no capability flag. Renaming the parameter fails no other test and would turn
    that path off in Primus, which then falls back to its own attention without an error."""
    for fn in (AttentionCPA2AHelper, get_attention_cp_a2a_helper):
        assert "s_kv" in inspect.signature(fn).parameters, fn


def _a2a(bufs):
    n = len(bufs)
    return [torch.stack([bufs[i][j] for i in range(n)]) for j in range(n)]


def _to_layout(x, fmt):
    """[b, s, h, d] -> contiguous storage of ``fmt``."""
    perm = {"bshd": (0, 1, 2, 3), "sbhd": (1, 0, 2, 3), "bhsd": (0, 2, 1, 3)}[fmt]
    return x.permute(*perm).contiguous()


def _from_layout(x, fmt):
    perm = {"bshd": (0, 1, 2, 3), "sbhd": (1, 0, 2, 3), "bhsd": (0, 2, 1, 3)}[fmt]
    return x.permute(*perm)  # the permutations are self-inverse


@pytest.mark.parametrize("fmt", ["bshd", "sbhd", "bhsd"])
@pytest.mark.parametrize("n", [1, 2, 4, 8])
@pytest.mark.parametrize("s_q,s_kv", [(24, 40), (40, 24), (32, 32)])
@pytest.mark.parametrize("h_q,h_kv", [(16, 16), (16, 8)])
def test_qkv_o_roundtrip_q_ne_kv(fmt, n, s_q, s_kv, h_q, h_kv):
    _roundtrip(fmt, n, s_q, s_kv, h_q, h_kv)


@pytest.mark.parametrize("fmt", ["bshd", "sbhd", "bhsd"])
def test_qkv_o_roundtrip_nucleus_ratio(fmt):
    # Nucleus-Image context parallel at n = 8: global q 32760 tokens (4095 per rank),
    # global kv 33272 (4095 image + 64 text per rank).
    _roundtrip(fmt, 8, 32760, 33272, 8, 8, b=1, d_qk=8, d_v=8)


def _roundtrip(fmt, n, s_q, s_kv, h_q, h_kv, b=2, d_qk=16, d_v=8):
    g = torch.Generator().manual_seed(0)
    q = torch.randn(b, s_q, h_q, d_qk, generator=g)
    k = torch.randn(b, s_kv, h_kv, d_qk, generator=g)
    v = torch.randn(b, s_kv, h_kv, d_v, generator=g)
    helper = get_attention_cp_a2a_helper(b, s_q, h_q, h_kv, d_qk, d_v, SEQ_DIM_OF[fmt], n, s_kv)

    def shard(x, r):  # token shard r of [b, s, h, d] in layout fmt
        return _to_layout(x.chunk(n, 1)[r], fmt)

    # forward: token shards, all heads -> full sequence, head shard
    send = [helper.combine_qkv_before_a2a(shard(q, r), shard(k, r), shard(v, r)) for r in range(n)]
    recv = _a2a(send)
    for r in range(n):
        ql, kl, vl = (_from_layout(x, fmt) for x in helper.splits_qkv_after_a2a(recv[r]))
        assert ql.shape == (b, s_q, h_q // n, d_qk)
        assert kl.shape == (b, s_kv, h_kv // n, d_qk)
        assert vl.shape == (b, s_kv, h_kv // n, d_v)
        torch.testing.assert_close(ql, q[:, :, r * h_q // n : (r + 1) * h_q // n])
        torch.testing.assert_close(kl, k[:, :, r * h_kv // n : (r + 1) * h_kv // n])
        torch.testing.assert_close(vl, v[:, :, r * h_kv // n : (r + 1) * h_kv // n])

    # output (d_v, q length): head shard, full sequence -> token shard, all heads
    o = torch.randn(b, s_q, h_q, d_v, generator=g)
    send = [
        helper.reshape_o_before_a2a(_to_layout(o[:, :, r * h_q // n : (r + 1) * h_q // n], fmt))
        for r in range(n)
    ]
    recv = _a2a(send)
    for r in range(n):
        got = _from_layout(helper.reshape_o_after_a2a(recv[r]), fmt)
        torch.testing.assert_close(got, o.chunk(n, 1)[r])

    # output grad: token shard, all heads -> head shard, full sequence
    send = [helper.reshape_do_before_a2a(shard(o, r)) for r in range(n)]
    recv = _a2a(send)
    for r in range(n):
        got = _from_layout(helper.reshape_do_after_a2a(recv[r]), fmt)
        torch.testing.assert_close(got, o[:, :, r * h_q // n : (r + 1) * h_q // n])

    # dq/dk/dv: head shard, full sequence -> token shard, all heads
    def hshard(x, r):
        h = x.shape[2]
        return _to_layout(x[:, :, r * h // n : (r + 1) * h // n], fmt)

    send = [helper.combine_dqkv_before_a2a(hshard(q, r), hshard(k, r), hshard(v, r)) for r in range(n)]
    recv = _a2a(send)
    for r in range(n):
        dq, dk, dv = (_from_layout(x, fmt) for x in helper.split_dqkv_after_a2a(recv[r]))
        torch.testing.assert_close(dq, q.chunk(n, 1)[r])
        torch.testing.assert_close(dk, k.chunk(n, 1)[r])
        torch.testing.assert_close(dv, v.chunk(n, 1)[r])


def test_default_s_kv_matches_explicit():
    a = get_attention_cp_a2a_helper(2, 32, 8, 8, 16, 16, 1, 4)
    b = get_attention_cp_a2a_helper(2, 32, 8, 8, 16, 16, 1, 4, 32)
    assert a.qkv_shape_traits == b.qkv_shape_traits
    assert a.combine_splits == b.combine_splits


@pytest.mark.parametrize(
    "s_q,s_kv,h_q,h_kv,n",
    [(30, 32, 8, 8, 4), (32, 30, 8, 8, 4), (32, 32, 6, 6, 4), (32, 32, 8, 2, 4)],
)
def test_non_divisible_raises_value_error(s_q, s_kv, h_q, h_kv, n):
    with pytest.raises(ValueError, match="not divisible"):
        get_attention_cp_a2a_helper(1, s_q, h_q, h_kv, 16, 16, 1, n, s_kv)


def _qkv(b=1, s_q=8, s_kv=12, h_q=4, h_kv=2, d_qk=16, d_v=16, dtype=torch.bfloat16):
    return (
        torch.zeros(b, s_q, h_q, d_qk, dtype=dtype, device="meta"),
        torch.zeros(b, s_kv, h_kv, d_qk, dtype=dtype, device="meta"),
        torch.zeros(b, s_kv, h_kv, d_v, dtype=dtype, device="meta"),
    )


def test_shape_check_accepts_q_ne_kv():
    check_usp_qkv_shapes(*_qkv(), object())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda q, k, v: (q, k, v[:, :-1]),  # k/v sequence mismatch
        lambda q, k, v: (q[0], k, v),  # not 4-D
        lambda q, k, v: (q.expand(2, -1, -1, -1), k, v),  # batch mismatch
        lambda q, k, v: (q[..., :8], k, v),  # q/k head dim mismatch
        lambda q, k, v: (q[:, :, :3], k, v),  # q heads not a multiple of kv heads
        lambda q, k, v: (q.float(), k, v),  # dtype mismatch
        lambda q, k, v: (q, k, torch.zeros_like(v, device="cpu")),  # device mismatch (meta vs cpu)
    ],
)
def test_shape_check_rejects(mutate):
    with pytest.raises(ValueError):
        check_usp_qkv_shapes(*mutate(*_qkv()), object())


def test_shape_check_rejects_missing_group():
    with pytest.raises(ValueError, match="ulysses_group"):
        check_usp_qkv_shapes(*_qkv(), None)


@pytest.mark.parametrize("s_q,s_kv", [(64, 64), (1024, 2048), (2048, 1024)])
def test_fp8_seqlen_check_accepts_aligned(s_q, s_kv):
    check_usp_fp8_seqlens(s_q, s_kv, 64)


@pytest.mark.parametrize(
    "s_q,s_kv,bad",
    [(2040, 2048, "q"), (2048, 2072, "kv"), (32760, 33272, "q"), (100, 100, "q")],
)
def test_fp8_seqlen_check_rejects_unaligned(s_q, s_kv, bad):
    with pytest.raises(ValueError, match=rf"global {bad} sequence length .* FP8 block size 64"):
        check_usp_fp8_seqlens(s_q, s_kv, 64)


@pytest.mark.parametrize("causal,s_q,s_kv", [(True, 64, 64), (True, 1024, 2048), (False, 2048, 1024)])
def test_causal_length_check_accepts(causal, s_q, s_kv):
    check_usp_causal_lengths(causal, s_q, s_kv, "flash_attn_usp")


@pytest.mark.parametrize("s_q,s_kv", [(2048, 1024), (65, 64)])
def test_causal_length_check_rejects_q_longer_than_kv(s_q, s_kv):
    with pytest.raises(
        ValueError, match=rf"flash_attn_usp: causal attention with q longer than kv .* q={s_q} kv={s_kv}"
    ):
        check_usp_causal_lengths(True, s_q, s_kv, "flash_attn_usp")


class _Group:
    """Stands in for a Ulysses group of 2 ranks; any communication on it would fail."""

    def size(self):
        return 2


def test_fp8_usp_func_rejects_unaligned_global_length_before_communication():
    import torch.distributed as dist

    import primus_turbo.pytorch as pt

    owns_group = not dist.is_initialized()
    if owns_group:  # the ring group (None = default world) only needs a size of 1
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        # local 1020 tokens x 2 ranks = 2040 global (not a multiple of 64); kv 1056 x 2 = 2112 (aligned)
        q, k, v = _qkv(b=1, s_q=1020, s_kv=1056, h_q=4, h_kv=4)
        with pytest.raises(ValueError, match="global q sequence length 2040"):
            pt.ops.flash_attn_fp8_usp_func(q, k, v, ulysses_group=_Group())
    finally:
        if owns_group:
            dist.destroy_process_group()


def test_fp8_usp_func_rejects_causal_q_longer_than_kv_before_communication():
    import torch.distributed as dist

    import primus_turbo.pytorch as pt

    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        # local q 128 x 2 ranks = 256 global, kv 64 x 2 = 128: both aligned to the FP8 block, q longer than kv
        q, k, v = _qkv(b=1, s_q=128, s_kv=64, h_q=4, h_kv=4)
        with pytest.raises(ValueError, match="causal attention with q longer than kv"):
            pt.ops.flash_attn_fp8_usp_func(q, k, v, causal=True, ulysses_group=_Group())
    finally:
        if owns_group:
            dist.destroy_process_group()


def _cu(*lens):
    return torch.tensor([0, *lens], dtype=torch.int32).cumsum(0).to(torch.int32)


def _thd(t_q, t_k=None, t_v=None, h=4, d=8):
    t_k = t_q if t_k is None else t_k
    t_v = t_q if t_v is None else t_v
    return torch.zeros(t_q, h, d), torch.zeros(t_k, h, d), torch.zeros(t_v, h, d)


@pytest.mark.parametrize(
    "causal,lens_q,lens_k",
    [
        (True, (64, 64), (64, 64)),  # equal lengths
        (True, (32, 96), (64, 96)),  # q shorter than kv in one sequence, equal in the other
        (False, (96, 32), (32, 96)),  # q longer than kv is fine without a causal mask
        (True, (0, 64), (16, 64)),  # an empty q sequence
    ],
)
def test_varlen_length_check_accepts(causal, lens_q, lens_k):
    check_usp_varlen_lengths(*_thd(sum(lens_q)), causal, _cu(*lens_q), _cu(*lens_k), "flash_attn_varlen_usp")


def test_varlen_length_check_does_not_read_the_lengths_of_one_tensor():
    """Self-attention passes one tensor for both: equal by construction, so nothing is read (no host copy)."""

    class Sentinel:
        def numel(self):
            raise AssertionError("the lengths of a shared cu_seqlens must not be read")

        def __getitem__(self, _):
            raise AssertionError("the lengths of a shared cu_seqlens must not be read")

    cu = Sentinel()
    check_usp_varlen_lengths(*_thd(64), True, cu, cu, "flash_attn_varlen_usp")


@pytest.mark.parametrize(
    "lens_q,lens_k,first,count", [((192, 64), (64, 64), 0, 1), ((64, 96, 64), (64, 32, 16), 1, 2)]
)
def test_varlen_length_check_rejects_causal_q_longer_than_kv(lens_q, lens_k, first, count):
    match = (
        rf"flash_attn_varlen_usp: causal attention with q longer than kv .*sequence {first} has "
        rf"q={lens_q[first]} and kv={lens_k[first]}.*first {lens_q[first] - lens_k[first]} query rows.*"
        rf"{count} of {len(lens_q)} sequences"
    )
    with pytest.raises(ValueError, match=match):
        check_usp_varlen_lengths(
            *_thd(sum(lens_q)), True, _cu(*lens_q), _cu(*lens_k), "flash_attn_varlen_usp"
        )


def test_varlen_length_check_rejects_different_numbers_of_sequences():
    with pytest.raises(ValueError, match="same number of sequences, got 2 and 3"):
        check_usp_varlen_lengths(*_thd(64), False, _cu(32, 32), _cu(32, 16, 16), "flash_attn_varlen_usp")


@pytest.mark.parametrize("t_k,t_v", [(36, 32), (28, 32), (32, 36)])
def test_varlen_length_check_rejects_qkv_with_different_token_counts(t_k, t_v):
    with pytest.raises(ValueError, match=rf"same number of local tokens, got 32, {t_k} and {t_v}"):
        cu = _cu(64)
        check_usp_varlen_lengths(*_thd(32, t_k, t_v), False, cu, cu, "flash_attn_varlen_usp")


def _varlen_usp(q, k, v, cu_q, cu_k, **kwargs):
    import torch.distributed as dist

    import primus_turbo.pytorch as pt

    owns_group = not dist.is_initialized()
    if owns_group:  # the ring group (None = default world) only needs a size of 1
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        return pt.ops.flash_attn_varlen_usp_func(
            q, k, v, cu_q, cu_k, 192, 192, ulysses_group=_Group(), **kwargs
        )
    finally:
        if owns_group:
            dist.destroy_process_group()


def test_varlen_usp_func_rejects_causal_q_longer_than_kv_before_communication():
    # global 256 tokens (128 local x 2 ranks): sequence 0 has q=192 and kv=64
    q, k, v = (x.to(torch.bfloat16) for x in _thd(128))
    with pytest.raises(
        ValueError, match="causal attention with q longer than kv .*sequence 0 has q=192 and kv=64"
    ):
        _varlen_usp(q, k, v, _cu(192, 64), _cu(64, 192), causal=True)


def test_varlen_usp_func_rejects_qkv_with_different_token_counts_before_communication():
    q, k, v = (x.to(torch.bfloat16) for x in _thd(128, 136))
    cu = _cu(128, 128)
    with pytest.raises(ValueError, match="same number of local tokens, got 128, 136 and 128"):
        _varlen_usp(q, k, v, cu, cu)
