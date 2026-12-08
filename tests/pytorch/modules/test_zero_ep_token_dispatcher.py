###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest
import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

from primus_turbo.pytorch.modules import ZeroEPTokenDispatcher
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import zero_ep_available

# On gfx1250 (MI455X) too: the token dispatcher module over the ZeroEP dispatch, forward and backward
# through two layers.
pytestmark = pytest.mark.gfx1250

NUM_EXPERTS, TOPK, HIDDEN, MAX_TOKENS = 64, 8, 2048, 512


def _routing(mode, num_tokens, gen, device):
    """Router-like inputs: probs [T, E] (zero off the chosen experts) plus routing_map or
    token_indices for the modes that pass them."""
    scores = torch.rand(num_tokens, NUM_EXPERTS, generator=gen)
    if mode == "token_indices":
        # Megatron's "even" balancing: consecutive experts per token.
        idx = torch.arange(num_tokens * TOPK).view(num_tokens, TOPK) % NUM_EXPERTS
    else:
        idx = scores.topk(TOPK, dim=1).indices
    probs = torch.zeros(num_tokens, NUM_EXPERTS).scatter(1, idx, torch.rand(num_tokens, TOPK, generator=gen))
    routing_map = probs > 0
    if mode == "routing_map" and num_tokens > 1:
        # A token with fewer experts than topk.
        routing_map[1, idx[1, : TOPK // 2]] = False
        probs[1, idx[1, : TOPK // 2]] = 0
    kw = {}
    if mode == "routing_map":
        kw["routing_map"] = routing_map.to(device)
    elif mode == "token_indices":
        kw["token_indices"] = idx.to(device)
    return probs.to(device), routing_map.to(device), kw


@instantiate_parametrized_tests
class ZeroEPTokenDispatcherTestCase(MultiProcessTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return torch.cuda.device_count()

    @skip_if_lt_x_gpu(2)
    @parametrize("mode", ["topk", "routing_map", "token_indices"])
    @parametrize("shared", ["none", "dispatch", "split"])
    def test_two_layers_forward_backward(self, mode, shared):
        if not zero_ep_available():
            self.skipTest("ZeroEP not built (gfx1250 only)")
        torch.cuda.set_device(self.rank)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        dev = torch.device("cuda", self.rank)
        layers = [
            ZeroEPTokenDispatcher(NUM_EXPERTS, TOPK, dist.group.WORLD, HIDDEN, MAX_TOKENS, num_queues=8)
            for _ in range(2)
        ]
        num_local = NUM_EXPERTS // self.world_size
        scale = torch.arange(self.rank * num_local + 1, (self.rank + 1) * num_local + 1, device=dev) * 0.01

        def experts(x, tokens_per_expert, permuted_probs):
            # Megatron's contract: rows grouped by tokens_per_expert, probs applied by the expert,
            # trailing rows ignored.
            offs = torch.cumsum(tokens_per_expert, 0)
            e = torch.searchsorted(offs, torch.arange(x.shape[0], device=dev), right=True)
            w = torch.where(e < num_local, scale[e.clamp(max=num_local - 1)], 0.0)
            return (x.float() * (w * permuted_probs)[:, None]).to(torch.bfloat16)

        # A two-matrix linear "shared expert" per layer, computed while the rows move: both halves
        # while the tokens are dispatched ("dispatch"), or the first then and the second while the
        # partials are combined ("split").
        shared_w = [
            [
                (
                    torch.randn(HIDDEN, HIDDEN, generator=torch.Generator().manual_seed(100 + 2 * i + j))
                    * HIDDEN**-0.5
                )
                .to(dev)
                .requires_grad_()
                for j in range(2)
            ]
            for i in range(len(layers))
        ]

        def moe(i, x, probs, kw):
            layer, (w1, w2) = layers[i], shared_w[i]
            h, p = layer._pre_dispatch(x, probs, **kw)
            layer._exec_dispatch_post(h, p)
            s = h.float() @ w1 if shared != "none" else None
            if shared == "dispatch":
                s = s @ w2
            h, p = layer._exec_dispatch_wait()
            h, tokens_per_expert, p = layer._post_dispatch(h, p)
            y = experts(h, tokens_per_expert, p)
            layer._exec_combine_post(layer._pre_combine(y))
            if shared == "split":
                s = s @ w2
            out = layer._post_combine(layer._exec_combine_final())
            return out if s is None else out + s.to(torch.bfloat16).view_as(out)

        def reference(x, probs, routing_map):
            w = torch.arange(1, NUM_EXPERTS + 1, device=dev) * 0.01
            return x * (probs * routing_map * w).sum(1, keepdim=True)

        for mb in range(3):
            gen = torch.Generator().manual_seed(10 * mb + self.rank)
            n = int(torch.randint(1, MAX_TOKENS + 1, (1,), generator=gen))
            if mb == 1 and self.rank == 0:
                n = 0
            x = torch.randn(n, HIDDEN, generator=gen).to(torch.bfloat16).to(dev).requires_grad_()
            routes = [_routing(mode, n, gen, dev) for _ in layers]
            probs = [r[0].requires_grad_() for r in routes]
            grad = torch.randn(n, HIDDEN, generator=gen).to(torch.bfloat16).to(dev)
            for w in sum(shared_w, []):
                w.grad = None
            out = moe(1, moe(0, x, probs[0], routes[0][2]), probs[1], routes[1][2])
            out.backward(grad)

            rx = x.detach().float().requires_grad_()
            rp = [p.detach().clone().requires_grad_() for p in probs]
            rw = [[w.detach().clone().requires_grad_() for w in ws] for ws in shared_w]
            mid = reference(rx, rp[0], routes[0][1]) + (rx @ rw[0][0] @ rw[0][1] if shared != "none" else 0)
            mid.retain_grad()
            ref = reference(mid, rp[1], routes[1][1]) + (mid @ rw[1][0] @ rw[1][1] if shared != "none" else 0)
            ref.backward(grad.float())
            checks = [("forward", out, ref.detach()), ("grad hidden", x.grad, rx.grad)]
            if shared != "none" and n:
                checks += [
                    (f"grad shared w{j + 1} {i}", shared_w[i][j].grad, rw[i][j].grad)
                    for i in range(len(layers))
                    for j in range(2)
                ]
            for name, got, want in checks:
                err, norm = float((got.float() - want).norm()), float(want.norm())
                self.assertLessEqual(err, 1e-2 * norm + 1e-6, f"mb {mb} {name}: |err| {err} vs {norm}")
            w = torch.arange(1, NUM_EXPERTS + 1, device=dev) * 0.01
            for layer, inp, gout in ((0, rx, mid.grad), (1, mid, grad.float())):
                # Each prob gradient is an H-term dot product: bound its error by sum |g x| rather
                # than by its (cancelling) value.
                bound = w * routes[layer][1] * (gout.abs() * inp.detach().abs()).sum(1, keepdim=True)
                bad = (probs[layer].grad - rp[layer].grad).abs() > 4 * 2**-8 * bound + 1e-6
                self.assertFalse(bool(bad.any()), f"mb {mb} grad probs {layer}: {int(bad.sum())} entries off")
        for layer in layers:
            self.assertFalse(layer.dispatcher.overflowed())
            layer.dispatcher.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    run_tests()
