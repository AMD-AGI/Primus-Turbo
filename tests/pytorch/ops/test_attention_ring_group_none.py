###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``ring_group=None`` of the USP attention means no ring.

``flash_attn_usp_func`` hands ``ring_group`` to ``ring_attn_fwd`` / ``ring_attn_bwd``. After the Ulysses
all-to-all every rank holds other heads, so a ring over the default group (what ``dist.get_world_size(None)``
describes) merges the keys and values of ranks that own other heads into the softmax. ``None`` has to run the
attention once on the local shard, as a size-1 ring group does.

``flash_attn_fp8_usp_func`` takes no ring at all and refuses a ring group of more than one rank; ``None`` is no
ring there as well, so it must not be refused on a multi-rank default group.

CPU only: two gloo ranks and a pure-torch attention in place of the CK and Triton kernels. The check of
``flash_attn_usp_func`` is on the ring functions, which is where ``None`` used to turn into the default group;
each rank gets different q, k and v, as it has after the all-to-all.
"""

from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from primus_turbo.pytorch.ops.attention import flash_attn_usp_interface
from primus_turbo.pytorch.ops.attention.usp.attention_ring import (
    ring_attn_bwd,
    ring_attn_fwd,
)

WORLD = 2
B, S, H, D = 1, 6, 2, 8


def _attn(q, k, v, causal=False, **_):
    """Non-causal attention on [b, s, h, d]; returns what the CK kernel wrapper returns: (out, lse, ...)."""
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * q.shape[-1] ** -0.5
    lse = torch.logsumexp(scores, dim=-1)  # [b, h, q]
    out = torch.einsum("bhqk,bkhd->bqhd", torch.exp(scores - lse.unsqueeze(-1)), v)
    return out, lse, None, None


def _attn_bwd(dout, q, k, v, out, lse, dq, dk, dv, causal=False, **_):
    """The flash-attention backward of one key/value block, given the final (merged) ``out`` and ``lse``."""
    scale = q.shape[-1] ** -0.5
    p = torch.exp(torch.einsum("bqhd,bkhd->bhqk", q, k) * scale - lse.unsqueeze(-1))
    dp = torch.einsum("bqhd,bkhd->bhqk", dout, v)
    delta = (dout * out).sum(-1).permute(0, 2, 1)  # [b, h, q]
    ds = p * (dp - delta.unsqueeze(-1))
    dq.copy_(torch.einsum("bhqk,bkhd->bqhd", ds, k) * scale)
    dk.copy_(torch.einsum("bhqk,bqhd->bkhd", ds, q) * scale)
    dv.copy_(torch.einsum("bhqk,bqhd->bkhd", p, dout))


def _shard(rank, seed, s=S):
    g = torch.Generator().manual_seed(1000 * seed + rank)
    # float64: the ring's backward aliases its fp32 buffers when the inputs are fp32, which the bf16 kernels never hit
    return [torch.randn(B, s, H, D, generator=g, dtype=torch.float64) for _ in range(4)]  # q, k, v, dout


def _gather(x):
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x.contiguous())
    return parts


def _local_reference(q, k, v, dout):
    """Attention and its gradients on this rank's own q, k, v, by autograd."""
    q, k, v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    out, lse, _, _ = _attn(q, k, v)
    out.backward(dout)
    return out.detach(), lse.detach(), q.grad, k.grad, v.grad


def _fp8_none_is_no_ring(rank, q, k, v):
    """``flash_attn_fp8_usp_func`` with ``ring_group=None`` or a size-1 group runs on the local shard; a group of both
    ranks is refused. The Triton kernel and the block quantisation are replaced by the pure-torch attention."""

    def fake_forward(q, k, v, *args, **kwargs):
        out, lse, _, _ = _attn(q, k, v)
        return out, lse, None

    # every rank creates every group, in the same order, and keeps its own
    alone = [dist.new_group([r]) for r in range(WORLD)][rank]
    with (
        mock.patch.object(flash_attn_usp_interface, "attention_triton_forward_impl", fake_forward),
        mock.patch.object(flash_attn_usp_interface, "block_scaling_node", lambda t, use_fp8: (t, None)),
        mock.patch.object(flash_attn_usp_interface, "get_p_scale", lambda use_fp8: 1.0),
        torch.no_grad(),
    ):
        q, k, v = (t.float() for t in (q, k, v))
        want = _attn(q, k, v)[0]
        for ring_group in (None, alone):
            out = flash_attn_usp_interface.flash_attn_fp8_usp_func(
                q, k, v, ulysses_group=alone, ring_group=ring_group
            )
            torch.testing.assert_close(out, want)
        with pytest.raises(AssertionError, match="ring attention not supported for fp8"):
            flash_attn_usp_interface.flash_attn_fp8_usp_func(
                q, k, v, ulysses_group=alone, ring_group=dist.group.WORLD
            )


def _worker(rank, init_file, case):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        # the FP8 function refuses a global length that is not a multiple of its block size
        block = flash_attn_usp_interface.FIXED_BLOCK_M if case == "fp8_none_is_no_ring" else S
        q, k, v, dout = _shard(rank, seed=1, s=block)
        if case == "none_is_local":
            out, lse, *_ = ring_attn_fwd(None, _attn, q, k, v)
            want_out, want_lse, want_dq, want_dk, want_dv = _local_reference(q, k, v, dout)
            torch.testing.assert_close(out, want_out)
            torch.testing.assert_close(lse, want_lse)
            dq, dk, dv = ring_attn_bwd(None, _attn_bwd, dout, q, k, v, out, lse)
            torch.testing.assert_close(dq, want_dq)
            torch.testing.assert_close(dk, want_dk)
            torch.testing.assert_close(dv, want_dv)
        elif case == "world_group_rings":
            # control: an explicit group of both ranks runs the ring, so this rank's queries see every rank's keys
            ks, vs, qs, douts = _gather(k), _gather(v), _gather(q), _gather(dout)
            out, lse, *_ = ring_attn_fwd(dist.group.WORLD, _attn, q, k, v)
            want_out, want_lse, _, _ = _attn(q, torch.cat(ks, dim=1), torch.cat(vs, dim=1))
            torch.testing.assert_close(out, want_out, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(lse, want_lse, atol=1e-5, rtol=1e-5)
            dq, dk, dv = ring_attn_bwd(dist.group.WORLD, _attn_bwd, dout, q, k, v, out, lse)
            k_all = torch.cat(ks, dim=1).requires_grad_(True)
            v_all = torch.cat(vs, dim=1).requires_grad_(True)
            q_all = [t.clone().requires_grad_(True) for t in qs]
            loss = sum((_attn(q_all[r], k_all, v_all)[0] * douts[r]).sum() for r in range(WORLD))
            loss.backward()
            torch.testing.assert_close(dq, q_all[rank].grad, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(dk, k_all.grad.chunk(WORLD, dim=1)[rank], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(dv, v_all.grad.chunk(WORLD, dim=1)[rank], atol=1e-5, rtol=1e-5)
        elif case == "fp8_none_is_no_ring":
            _fp8_none_is_no_ring(rank, q, k, v)
        else:
            raise AssertionError(case)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("case", ["none_is_local", "world_group_rings", "fp8_none_is_no_ring"])
def test_ring_group(tmp_path, case):
    mp.spawn(_worker, args=(str(tmp_path / "store"), case), nprocs=WORLD, join=True)
