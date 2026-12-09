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

from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import (
    ZeroEPDispatcher,
    zero_ep_available,
    zero_ep_combine,
    zero_ep_dispatch,
)

# On gfx1250 (MI455X) too: ZeroEP's MoE dispatch over user-mode SDMA queues (csrc/kernels/moe/zero_ep),
# across every visible GPU.
pytestmark = pytest.mark.gfx1250


def _tokens(rank, epoch, num_tokens, hidden, num_experts, num_topk, device):
    """x rows start with (rank, epoch, token // 128, token % 128): small integers, exact in bf16."""
    g = torch.Generator(device="cpu").manual_seed(1000 * epoch + rank)
    x = torch.randn(num_tokens, hidden, generator=g).to(torch.bfloat16)
    t = torch.arange(num_tokens)
    x[:, 0], x[:, 1], x[:, 2], x[:, 3] = rank, epoch, t // 128, t % 128
    scores = torch.rand(num_tokens, num_experts, generator=g)
    topk = scores.topk(num_topk, dim=1).indices
    topk[torch.rand(num_tokens, num_topk, generator=g) < 0.05] = -1
    return x.to(device), topk.to(device)


def _key(rows):
    r = rows[:, :4].float().long()
    return ((r[:, 0] * 1024 + r[:, 1]) * 128 + r[:, 2]) * 128 + r[:, 3]


@instantiate_parametrized_tests
class ZeroEPDispatchTestCase(MultiProcessTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return torch.cuda.device_count()

    def _init(self):
        torch.cuda.set_device(self.rank)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)

    def _check(self, recv, xs, topks, num_local):
        lens = recv.group_lens.cpu()
        offs = recv.group_offs.cpu()
        got = recv.x[: int(offs[-1])].cpu()
        lo = self.rank * num_local
        for xl in range(num_local):
            want = []
            for x, topk in zip(xs, topks):
                hit = (topk == lo + xl).any(dim=1)
                want.append(x[hit])
            want = torch.cat(want)
            self.assertEqual(int(lens[xl]), want.shape[0])
            block = got[int(offs[xl]) : int(offs[xl + 1])]
            # Sources are stacked in rank order inside an expert; the order within a source is free.
            self.assertTrue(torch.equal(block[:, 0], torch.sort(block[:, 0]).values))
            ga = block[torch.argsort(_key(block))]
            wa = want[torch.argsort(_key(want))]
            self.assertTrue(torch.equal(ga, wa), f"expert {lo + xl}: rows differ")

    @skip_if_lt_x_gpu(2)
    @parametrize("num_experts,num_topk,hidden", [(64, 8, 2048), (256, 8, 7168), (32, 4, 1000)])
    def test_dispatch_pipelined(self, num_experts, num_topk, hidden):
        if not zero_ep_available():
            self.skipTest("ZeroEP not built (gfx1250 only)")
        self._init()
        dev = torch.device("cuda", self.rank)
        max_tokens, epochs = 1024, 6
        d = ZeroEPDispatcher(dist.group.WORLD, num_experts, num_topk, hidden, max_tokens, num_queues=8)
        num_local = num_experts // self.world_size

        def inputs(e):
            n = [
                int(
                    torch.randint(0, max_tokens + 1, (1,), generator=torch.Generator().manual_seed(e * 7 + r))
                )
                for r in range(self.world_size)
            ]
            n[e % self.world_size] = max_tokens
            if e == 3:
                n[0] = 0
            return [_tokens(r, e, n[r], hidden, num_experts, num_topk, dev) for r in range(self.world_size)]

        all_in = {1: inputs(1)}
        x, topk = all_in[1][self.rank]
        d.dispatch(x, topk)
        for e in range(1, epochs + 1):
            if e < epochs:
                all_in[e + 1] = inputs(e + 1)
                x, topk = all_in[e + 1][self.rank]
                d.dispatch(x, topk)
            recv = d.wait()
            self.assertEqual(recv.epoch, e)
            torch.cuda.synchronize()
            xs = [xi.cpu() for xi, _ in all_in[e]]
            ts = [ti.cpu() for _, ti in all_in[e]]
            self._check(recv, xs, ts, num_local)
            d.consumed(e)
            del all_in[e]
        self.assertFalse(d.overflowed())
        d.destroy()
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    @parametrize("num_experts,num_topk,hidden", [(64, 8, 2048), (256, 8, 7168), (32, 4, 1000)])
    def test_combine_pipelined(self, num_experts, num_topk, hidden):
        if not zero_ep_available():
            self.skipTest("ZeroEP not built (gfx1250 only)")
        self._init()
        dev = torch.device("cuda", self.rank)
        max_tokens, epochs = 1024, 6
        d = ZeroEPDispatcher(
            dist.group.WORLD, num_experts, num_topk, hidden, max_tokens, num_queues=8, combine=True
        )
        num_local = num_experts // self.world_size
        lo = self.rank * num_local

        def inputs(e):
            n = int(
                torch.randint(
                    0, max_tokens + 1, (1,), generator=torch.Generator().manual_seed(e * 7 + self.rank)
                )
            )
            if e % self.world_size == self.rank:
                n = max_tokens
            if e == 3 and self.rank == 0:
                n = 0
            x, topk = _tokens(self.rank, e, n, hidden, num_experts, num_topk, dev)
            probs = torch.rand(n, num_topk, generator=torch.Generator().manual_seed(e * 13 + self.rank)).to(
                dev
            )
            return x, topk, probs

        def reference(x, topk, probs):
            # Expert e's output is (1 + e) * x, rounded to bf16 as the expert would store it.
            scale = (topk + 1).clamp(min=0).float()
            y = (x.float()[:, None, :] * scale[:, :, None]).to(torch.bfloat16).float()
            w = torch.where(topk >= 0, probs, torch.zeros_like(probs))
            ref = (w[:, :, None] * y).sum(1)
            bound = (w[:, :, None] * y).abs().sum(1)
            return ref, bound

        ins = {1: inputs(1)}
        d.dispatch(*ins[1])
        for e in range(1, epochs + 1):
            if e < epochs:
                ins[e + 1] = inputs(e + 1)
                d.dispatch(*ins[e + 1])
            recv = d.wait()
            rows = int(recv.group_offs[-1])
            scale = torch.repeat_interleave(
                torch.arange(lo + 1, lo + num_local + 1, device=dev, dtype=torch.float32), recv.group_lens
            )
            y = (recv.x[:rows].float() * scale[:, None]).to(torch.bfloat16)
            out = d.combine(y, e)
            d.consumed(e)
            x, topk, probs = ins.pop(e)
            ref, bound = reference(x, topk, probs)
            self.assertEqual(tuple(out.shape), (x.shape[0], hidden))
            err = (out.float() - ref).abs()
            # Two bf16 roundings of partial sums (per rank, then the total).
            bad = err > 2.1 * 2**-8 * bound + 1e-5
            if bad.any():
                self.fail(f"epoch {e}: {int(bad.sum())} elements off, max err {float(err.max())}")
            none = (topk < 0).all(dim=1)
            self.assertTrue(bool((out[none] == 0).all()))
        self.assertFalse(d.overflowed())
        d.destroy()
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    @parametrize("num_experts,num_topk,hidden", [(64, 8, 2048), (256, 8, 7168), (32, 4, 1000)])
    def test_autograd_two_layers(self, num_experts, num_topk, hidden):
        if not zero_ep_available():
            self.skipTest("ZeroEP not built (gfx1250 only)")
        self._init()
        dev = torch.device("cuda", self.rank)
        max_tokens = 512
        layers = [
            ZeroEPDispatcher(
                dist.group.WORLD, num_experts, num_topk, hidden, max_tokens, num_queues=8, combine=True
            )
            for _ in range(2)
        ]
        num_local = num_experts // self.world_size
        lo = self.rank * num_local
        scale = torch.arange(lo + 1, lo + num_local + 1, device=dev, dtype=torch.float32) * 0.01

        def expert(recv_x, permuted_probs, group_lens):
            # Expert e multiplies by (1 + e) / 100 and applies the prob, as Megatron's experts do.
            rows = int(group_lens.sum())
            w = torch.zeros_like(permuted_probs)
            w[:rows] = torch.repeat_interleave(scale, group_lens)
            return (recv_x.float() * (w * permuted_probs)[:, None]).to(torch.bfloat16)

        def layer(d, x, topk, probs):
            recv_x, pp, lens, _, handle = zero_ep_dispatch(d, x, topk, probs)
            return zero_ep_combine(expert(recv_x, pp, lens), handle)

        def reference_layer(x, topk, probs):
            c = torch.where(topk >= 0, (topk + 1).float() * 0.01, torch.zeros_like(probs))
            return x * (probs * c).sum(1, keepdim=True)

        def close(name, got, want):
            err = float((got.float() - want).norm())
            ref = float(want.norm())
            self.assertLessEqual(err, 1e-2 * ref + 1e-6, f"{name}: |err| {err} vs |ref| {ref}")

        for mb in range(4):
            g = torch.Generator().manual_seed(100 * mb + self.rank)
            n = int(torch.randint(0, max_tokens + 1, (1,), generator=g))
            if mb == 1 and self.rank == 0:
                n = 0
            x, topk1 = _tokens(self.rank, mb, n, hidden, num_experts, num_topk, dev)
            _, topk2 = _tokens(self.rank, mb + 50, n, hidden, num_experts, num_topk, dev)
            p1 = torch.rand(n, num_topk, generator=g).to(dev)
            p2 = torch.rand(n, num_topk, generator=g).to(dev)
            grad = torch.randn(n, hidden, generator=g).to(torch.bfloat16).to(dev)
            if mb == 2:
                with torch.no_grad():
                    out = layer(layers[1], layer(layers[0], x, topk1, p1), topk2, p2)
                close(
                    "no-grad forward", out, reference_layer(reference_layer(x.float(), topk1, p1), topk2, p2)
                )
                continue
            x.requires_grad_(), p1.requires_grad_(), p2.requires_grad_()
            out = layer(layers[1], layer(layers[0], x, topk1, p1), topk2, p2)
            out.backward(grad)
            rx, rp1, rp2 = (t.detach().float().requires_grad_() for t in (x, p1, p2))
            mid = reference_layer(rx, topk1, rp1)
            mid.retain_grad()
            ref = reference_layer(mid, topk2, rp2)
            ref.backward(grad.float())
            close("forward", out, ref.detach())
            close("grad x", x.grad, rx.grad)
            for name, p, rp, topk, inp, gout in (
                ("grad probs 1", p1, rp1, topk1, rx, mid.grad),
                ("grad probs 2", p2, rp2, topk2, mid, grad.float()),
            ):
                # An H-term dot product: bound its error by c_k * sum |g * x| rather than by its value.
                c = torch.where(topk >= 0, (topk + 1).float() * 0.01, torch.zeros_like(rp))
                bound = c * (gout.abs() * inp.detach().abs()).sum(1, keepdim=True)
                bad = (p.grad - rp.grad).abs() > 4 * 2**-8 * bound + 1e-6
                if bad.any():
                    self.fail(f"{name}: {int(bad.sum())} entries off")
            self.assertTrue(bool((p1.grad[topk1 < 0] == 0).all()))
        for d in layers:
            self.assertFalse(d.overflowed())
            d.destroy()
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_overflow_then_recreate(self):
        if not zero_ep_available():
            self.skipTest("ZeroEP not built (gfx1250 only)")
        self._init()
        dev = torch.device("cuda", self.rank)
        d = ZeroEPDispatcher(dist.group.WORLD, 16, 4, 256, 512, num_queues=4, recv_rows=64)
        x, topk = _tokens(self.rank, 1, 512, 256, 16, 4, dev)
        d.dispatch(x, topk)
        d.wait()
        torch.cuda.synchronize()
        self.assertTrue(d.overflowed())
        d.consumed(1)
        d.destroy()
        # A second dispatcher in the same process gets fresh queues and a fresh epoch count.
        d = ZeroEPDispatcher(dist.group.WORLD, 16, 4, 256, 512, num_queues=4)
        d.dispatch(x, topk)
        recv = d.wait()
        torch.cuda.synchronize()
        self.assertEqual(int(recv.group_offs[-1]), int(recv.group_lens.sum()))
        self.assertFalse(d.overflowed())
        d.consumed(1)
        d.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    run_tests()
