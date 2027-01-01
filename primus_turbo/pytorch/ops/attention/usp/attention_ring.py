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

from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

# Re: https://github.com/pytorch/pytorch/pull/203621
# This handles compatibility for torch.jit.script across different PyTorch versions.
try:
    _script = torch.jit.script
except AttributeError:
    from torch.jit._script import script as _script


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


# TorchScript: the first call of each input shape and dtype in a process runs through the profiling executor,
# unfused, and the later calls fused. The two round differently (the last fp32 bit of many elements), so the first
# ring merge of a shape and dtype differs from the later ones; the calls after it agree with each other.
# ``PYTORCH_JIT=0`` removes the difference. Documented at ``flash_attn_usp_func``; the function is kept as it is.
@_script
def _update_out_and_lse(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:

    block_out = block_out.to(torch.float32)
    block_lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)

    # new_lse = lse + torch.log(1 + torch.exp(block_lse - lse))
    # torch.exp(lse - new_lse) * out + torch.exp(block_lse - new_lse) * block_out
    # For additional context and discussion, please refer to:
    # https://github.com/zhuzilin/ring-flash-attention/pull/34#issuecomment-2076126795
    out = out - F.sigmoid(block_lse - lse) * (out - block_out)
    lse = lse - F.logsigmoid(lse - block_lse)
    return out, lse


def update_out_and_lse(
    out: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
    slice_=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if out is None:
        if slice_ is not None:
            raise RuntimeError("first update_out_and_lse should not pass slice_ args")

        out = block_out.to(torch.float32)
        lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)
    elif slice_ is not None:
        slice_out, slice_lse = out[slice_], lse[slice_]
        slice_out, slice_lse = _update_out_and_lse(slice_out, slice_lse, block_out, block_lse)
        out[slice_], lse[slice_] = slice_out, slice_lse
    else:
        out, lse = _update_out_and_lse(out, lse, block_out, block_lse)
    return out, lse


def ring_attn_fwd(
    process_group,
    attn_func,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    **kwargs,
):
    if dist.get_world_size(process_group) == 1:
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

    if dist.get_world_size(process_group) == 1:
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
