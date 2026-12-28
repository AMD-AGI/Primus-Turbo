###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import mori.cco as cco
import torch
import torch.distributed as dist
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp

import primus_turbo.pytorch as pt
from primus_turbo.pytorch.core.backend import BackendType


def connect():
    rank = dist.get_rank()
    uid = [cco.Communicator.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    return cco.Communicator.init(dist.get_world_size(), rank, uid[0], 4 << 30)


class Mori:
    def __init__(self, comm, tokens, blocks=None):
        self.tokens = tokens
        n = dist.get_world_size()
        self.local = 256 // n
        self.offset = dist.get_rank() * self.local
        geom = {}
        if blocks:
            dims = [int(v) for v in blocks.split("x")]
            if len(dims) == 1:
                dims = [dims[0], 16, dims[0], 4]
            db, dw, cb, cw = dims
            if not (
                db in (64, 128, 192, 224, 256)
                and cb in (64, 128, 192, 224, 256)
                and dw in (8, 16)
                and cw in (4, 8, 16)
            ):
                raise ValueError("Unsupported MORI benchmark geometry")
            geom = dict(
                dispatch_block_num=db,
                warp_num_per_block=dw,
                combine_block_num=cb,
                combine_warp_num_per_block=cw,
            )
        cfg = EpDispatchCombineConfig(
            rank=dist.get_rank(),
            world_size=n,
            hidden_dim=7168,
            max_num_inp_token_per_rank=tokens,
            num_experts_per_rank=self.local,
            num_experts_per_token=8,
            data_type=torch.bfloat16,
            kernel_backend="hip",
            quant_type="none",
            combine_mode="gather",
            low_latency=False,
            **geom,
        )
        self.op = EpDispatchCombineOp(cfg, comm)
        self.geom = (
            cfg.dispatch_block_num,
            cfg.warp_num_per_block,
            cfg.combine_block_num,
            cfg.combine_warp_num_per_block,
            str(cfg.schedule),
            str(self.op.kernel_config(tokens)),
            str(getattr(self.op, "_bf16_push", None)),
            sorted(self.op.capabilities),
        )

    def raw(self, x, w, idx):
        rows, p, _, ids, count, self.handle = self.op.dispatch(
            x, w, None, idx, return_routing=True, max_num_inp_token_across_ranks=self.tokens
        )
        return rows, p, ids, count

    def expand(self, z):
        rows, p, ids, count = z
        n = int(count.item())
        local = ids[:n].long() - self.offset
        local.masked_fill_((local < 0) | (local >= self.local), -1)
        self.shape = rows[:n].shape
        y, self.mapping, counts, _, _, q = pt.ops.moe_permute(
            rows[:n].contiguous(),
            topk_indices=local,
            num_local_experts=self.local,
            num_topk=8,
            pad_multiple=0,
            num_permuted_tokens=n * 8,
            probs=p[:n].contiguous(),
            probs_layout="topk",
            backend=BackendType.TURBO,
        )
        # Reuse the permutation counts. Allocate for the worst case but only
        # expose (and apply the expert function to) the actual rows.
        c = counts.cpu().long()
        live = int(c.sum())
        return y[:live], c, q[:live]

    def token_dispatch(self, x, probs, *, indices):
        return self.expand(self.raw(x, probs.gather(1, indices), indices.int()))

    def pack(self, y):
        return pt.ops.moe_unpermute(
            y,
            self.mapping,
            None,
            restore_shape=self.shape,
            num_local_experts=self.local,
            pad_multiple=0,
            backend=BackendType.TURBO,
        )[0]

    def send(self, packed):
        return self.op.combine(packed, routing=self.handle)[0][: self.tokens]

    def token_combine(self, y):
        return self.send(self.pack(y))
