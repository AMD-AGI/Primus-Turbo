###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# Portions of this file are derived from feifeibear/long-context-attention
# (https://github.com/feifeibear/long-context-attention),
# licensed under the Apache License, Version 2.0 (see LICENSE-APACHE).
# Original author: feifeibear (Jiarui Fang), Copyright 2024.
# Modifications to the imported portions have been made by Li, Mou.
#
# Those portions remain under Apache-2.0, not the MIT license that covers the
# rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Ring attention for context parallelism: the ring communication, the merge of each ring block into the running
output, and the forward and backward loops over the ring.

The merge (``update_out_and_lse``) is one fused Triton kernel (``primus_turbo.triton.attention.ring_merge``). It gives
the same bits on every call, the first call of a process included, so it adds no difference between a restarted run
and one that did not stop, and it needs no warm-up. (The attention backward kernels repeat their bits only with
``deterministic=True``.)
"""

from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from primus_turbo.triton.attention.ring_merge import ring_merge_

# dtypes the merge kernel reads (``out`` and ``lse`` are fp32); anything else takes the eager path
_KERNEL_BLOCK_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


class RingComm:
    def __init__(self, process_group: dist.ProcessGroup):
        self._process_group = process_group
        self._ops = []
        self.rank = dist.get_rank(self._process_group)
        self.world_size = dist.get_world_size(self._process_group)
        self._reqs = None

        self.send_rank = (self.rank + 1) % self.world_size
        self.recv_rank = (self.rank - 1) % self.world_size

        if process_group is not None:
            self.send_rank = dist.get_global_rank(self._process_group, self.send_rank)
            self.recv_rank = dist.get_global_rank(self._process_group, self.recv_rank)

    def send_recv(self, to_send: torch.Tensor, recv_tensor: Optional[torch.Tensor] = None) -> torch.Tensor:
        if recv_tensor is None:
            res = torch.empty_like(to_send)
        else:
            res = recv_tensor

        send_op = dist.P2POp(dist.isend, to_send, self.send_rank, group=self._process_group)
        recv_op = dist.P2POp(dist.irecv, res, self.recv_rank, group=self._process_group)
        self._ops.append(send_op)
        self._ops.append(recv_op)
        return res

    def commit(self):
        if self._reqs is not None:
            raise RuntimeError("commit called twice")
        self._reqs = dist.batch_isend_irecv(self._ops)

    def wait(self):
        if self._reqs is None:
            raise RuntimeError("wait called before commit")
        for req in self._reqs:
            req.wait()
        self._reqs = None
        self._ops = []


def _merge_eager_(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> None:
    """The merge in torch operations, in place: the path of CPU tensors (and of any other layout than 4-D)."""
    block_out = block_out.to(torch.float32)
    block_lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)

    # new_lse = lse + torch.log(1 + torch.exp(block_lse - lse))
    # torch.exp(lse - new_lse) * out + torch.exp(block_lse - new_lse) * block_out
    # For additional context and discussion, please refer to:
    # https://github.com/zhuzilin/ring-flash-attention/pull/34#issuecomment-2076126795
    new_out = out - F.sigmoid(block_lse - lse) * (out - block_out)
    new_lse = lse - F.logsigmoid(lse - block_lse)
    # an lse of -inf adds nothing: the merged lse and out are the other one's (the formula gives -inf + inf = NaN there, and
    # the NaN weight would feed the next merge). A block -inf keeps the running row, whatever it holds; a running -inf
    # takes the block.
    neg_inf = float("-inf")
    new_out = torch.where(block_lse == neg_inf, out, torch.where(lse == neg_inf, block_out, new_out))
    new_lse = torch.where(lse == neg_inf, block_lse, torch.where(block_lse == neg_inf, lse, new_lse))
    out.copy_(new_out)
    lse.copy_(new_lse)


def _merge_(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> None:
    """Merge one block into the running ``out`` / ``lse`` in place: the fused Triton kernel on CUDA tensors of the dtypes
    the attention kernels return, the eager torch operations on anything else.

    The kernel gives the same bits on every call, the first one in a process included. (The TorchScript function that
    this replaced ran the first call of each input signature unfused and the later calls fused, and the two round
    differently.)
    """
    if (
        out.is_cuda
        and out.dim() == 4
        and out.dtype == lse.dtype == torch.float32
        and block_out.dtype in _KERNEL_BLOCK_DTYPES
        and block_lse.dtype in _KERNEL_BLOCK_DTYPES
    ):
        ring_merge_(out, lse, block_out, block_lse)
    else:
        _merge_eager_(out, lse, block_out, block_lse)


def update_out_and_lse(
    out: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
    slice_=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Merge the block ``(block_out, block_lse)`` of a ring step into the running ``(out, lse)``.

    ``out`` is fp32 ``[B, S, H, D]`` and ``lse`` is fp32 ``[B, S, H, 1]`` (a transposed view of an ``[B, H, S]`` buffer);
    ``block_out`` is ``[B, S, H, D]`` and ``block_lse`` is ``[B, H, S]``, as the attention kernels return them. The
    first call (``out is None``) starts the running state from the block, in new tensors. Every later call updates
    ``out`` and ``lse`` in place, and returns them; with ``slice_`` only that part of them (a view: the merge writes
    through it).
    """
    if out is None:
        if slice_ is not None:
            raise RuntimeError("first update_out_and_lse should not pass slice_ args")

        # copies: the running state is updated in place, so it must not alias a block of the attention kernel
        out = block_out.to(torch.float32, copy=True)
        # (fp16 / bf16 are widened to fp32; an fp32 or fp64 lse keeps its dtype)
        lse = block_lse.to(torch.promote_types(block_lse.dtype, torch.float32), copy=True)
        lse = lse.transpose(-2, -1).unsqueeze(dim=-1)
    elif slice_ is not None:
        slice_out, slice_lse = out[slice_], lse[slice_]
        _merge_(slice_out, slice_lse, block_out, block_lse)
        if slice_out._base is None:
            # an advanced index gave copies, not views: write them back
            out[slice_], lse[slice_] = slice_out, slice_lse
    else:
        _merge_(out, lse, block_out, block_lse)
    return out, lse


def _ring_size(process_group) -> int:
    """Number of ranks in the ring. ``None`` is no ring: USP callers pass ``ring_group=None`` for Ulysses-only
    attention, and ``dist.get_world_size(None)`` would be the size of the default group, so a ring would run over
    ranks that hold other heads."""
    return 1 if process_group is None else dist.get_world_size(process_group)


def ring_attn_fwd(
    process_group,
    attn_func,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    **kwargs,
):
    if _ring_size(process_group) == 1:
        return attn_func(q, k, v, **kwargs)

    arg_causal = kwargs.pop("causal", False)
    qkv_format = kwargs.get("qkv_format", "bshd")
    if qkv_format not in ("bshd", "sbhd", "bhsd"):
        raise ValueError(f"Unsupported qkv format: {qkv_format}")
    comm = RingComm(process_group)

    out = None
    lse = None

    next_k, next_v = None, None

    for step in range(comm.world_size):
        if step + 1 != comm.world_size:
            next_k: torch.Tensor = comm.send_recv(k)
            next_v: torch.Tensor = comm.send_recv(v)
            comm.commit()

        if not arg_causal or step <= comm.rank:
            block_out, block_lse, *results = attn_func(
                q,
                k,
                v,
                causal=arg_causal and step == 0,
                **kwargs,
            )
            output_dtype = block_out.dtype
            out, lse = update_out_and_lse(out, lse, block_out, block_lse)

        if step + 1 != comm.world_size:
            comm.wait()
            k = next_k
            v = next_v

    out = out.to(output_dtype)
    lse = lse.squeeze(dim=-1).transpose(1, 2)
    return out, lse, *results


def ring_attn_bwd(
    process_group,
    attn_func,
    dout,
    q,
    k,
    v,
    out,
    softmax_lse,
    **kwargs,
):
    qkv_format = kwargs.get("qkv_format", "bshd")
    if qkv_format not in ("bshd", "sbhd", "bhsd"):
        raise ValueError(f"Unsupported qkv format: {qkv_format}")

    block_dq_buffer = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    block_dk_buffer = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    block_dv_buffer = torch.empty(v.shape, dtype=v.dtype, device=v.device)

    if _ring_size(process_group) == 1:
        attn_func(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq=block_dq_buffer,
            dk=block_dk_buffer,
            dv=block_dv_buffer,
            **kwargs,
        )
        return block_dq_buffer.to(dout.dtype), block_dk_buffer.to(dout.dtype), block_dv_buffer.to(dout.dtype)

    arg_causal = kwargs.pop("causal", False)
    kv_comm = RingComm(process_group)
    d_kv_comm = RingComm(process_group)
    dq, dk, dv = None, None, None
    next_dk, next_dv = None, None

    next_k, next_v = None, None

    for step in range(kv_comm.world_size):
        if step + 1 != kv_comm.world_size:
            next_k = kv_comm.send_recv(k)
            next_v = kv_comm.send_recv(v)
            kv_comm.commit()
        if step <= kv_comm.rank or not arg_causal:
            bwd_causal = arg_causal and step == 0

            attn_func(
                dout,
                q,
                k,
                v,
                out,
                softmax_lse,
                dq=block_dq_buffer,
                dk=block_dk_buffer,
                dv=block_dv_buffer,
                causal=bwd_causal,
                **kwargs,
            )

            if dq is None:
                dq = block_dq_buffer.to(torch.float32)
                dk = block_dk_buffer.to(torch.float32)
                dv = block_dv_buffer.to(torch.float32)
            else:
                dq += block_dq_buffer
                d_kv_comm.wait()
                dk = block_dk_buffer + next_dk
                dv = block_dv_buffer + next_dv
        elif step != 0:
            d_kv_comm.wait()
            dk = next_dk
            dv = next_dv

        if step + 1 != kv_comm.world_size:
            kv_comm.wait()
            k = next_k
            v = next_v

        next_dk = d_kv_comm.send_recv(dk)
        next_dv = d_kv_comm.send_recv(dv)
        d_kv_comm.commit()

    d_kv_comm.wait()

    return dq.to(dout.dtype), next_dk.to(dout.dtype), next_dv.to(dout.dtype)
