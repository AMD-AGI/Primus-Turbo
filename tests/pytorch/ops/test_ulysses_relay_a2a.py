###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import itertools
import random

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal import common_distributed
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

import primus_turbo.pytorch as pt
from primus_turbo.pytorch.ops.attention.usp import relay_a2a
from primus_turbo.pytorch.ops.attention.usp.relay_a2a import (
    relay_applies,
    relay_plan,
    relayed_all_to_all,
)

common_distributed.TIMEOUT_DEFAULT = 600


def _take(bufs, segments):
    return [v for b, o, k in segments for v in bufs[b][o : o + k]]


def _all_to_all(sends, sizes):
    n = len(sends)
    recv = []
    for r in range(n):
        out = []
        for k in range(n):
            assert sizes[k][r] == sizes[r][k], "asymmetric sizes"
            off = sum(sizes[k][:r])
            out += sends[k][off : off + sizes[k][r]]
        recv.append(out)
    return recv


def _simulate(plans, e):
    """Runs the relay element by element; True if every rank gets what the pair's all-to-all gives it."""
    n = len(plans)
    xs = [[(r, b, i) for b in range(2) for i in range(e)] for r in range(n)]
    want = []
    for r in range(n):
        mine = slice((r & 1) * e, (r & 1) * e + e)
        want.append(xs[r // 2 * 2][mine] + xs[r // 2 * 2 + 1][mine])
    r1 = _all_to_all([_take({"x": xs[r]}, plans[r][1]) for r in range(n)], [p[0] for p in plans])
    r2 = _all_to_all([_take({"x": xs[r], "r1": r1[r]}, plans[r][3]) for r in range(n)], [p[2] for p in plans])
    got = [_take({"x": xs[r], "r1": r1[r], "r2": r2[r]}, plans[r][4]) for r in range(n)]
    return got == want


@pytest.mark.parametrize("n", [4, 6, 8, 16])
def test_relay_plan_matches_pair_all_to_all(n):
    random.seed(n)
    for e in [1, 2, 63, 64, 65, 383, 384, 1000, 4097] + [random.randrange(1, 20_000) for _ in range(4)]:
        plans = [relay_plan(me, n, e) for me in range(n)]
        assert _simulate(plans, e), (n, e)
        for sizes1, send1, sizes2, send2, out in plans:
            assert sum(k for _, _, k in out) == 2 * e
            # everything but D2 (the rest of the block) is a multiple of 64 elements
            assert all(k % 64 == 0 for _, _, k in send1)
            assert all(k % 64 == 0 for b, _, k in send2 if b == "r1")
        mutated = [list(p) for p in plans]
        mutated[1][4] = list(mutated[1][4])
        mutated[1][4][0], mutated[1][4][-1] = mutated[1][4][-1], mutated[1][4][0]
        assert not _simulate(mutated, e), ("mutated plan passed", n, e)


@instantiate_parametrized_tests
class UlyssesRelayA2ATestCase(MultiProcessTestCase):
    """CP 2 pairs (2i, 2i + 1) of the world, relayed through a group of all ranks."""

    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    @property
    def world_size(self) -> int:
        return torch.cuda.device_count()

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _init_process(self):
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        # different data on every rank, so a block delivered to the wrong rank shows
        torch.manual_seed(1000 + self.rank)
        # the shapes here are small; test_relay_falls_back_to_the_plain_exchange checks the threshold
        self.min_relay_bytes = relay_a2a.MIN_RELAY_BYTES
        relay_a2a.MIN_RELAY_BYTES = 0

    def _groups(self, ulysses_degree=2):
        mesh = init_device_mesh(
            "cuda",
            (self.world_size // ulysses_degree, 1, ulysses_degree),
            mesh_dim_names=("dp", "ring", "ulysses"),
        )
        relay_group = dist.new_group(ranks=list(range(self.world_size)))
        return mesh["ulysses"].get_group(), mesh["ring"].get_group(), relay_group

    @skip_if_lt_x_gpu(4)
    def test_relayed_exchange_equals_pair_all_to_all(self):
        self._init_process()
        pair, _, relay_group = self._groups()
        n = self.world_size
        for numel, dtype in itertools.product(
            [1, 63, 64, 64 * n + 1, 1000, 12345, (1 << 20) + 6], [torch.bfloat16, torch.float32]
        ):
            x = torch.randn(2, numel, device=self.device).to(dtype)
            assert relay_applies(x, pair, relay_group)
            ref = torch.empty_like(x)
            dist.all_to_all_single(ref, x, group=pair)
            for functional in (True, False):
                before = relay_group._get_sequence_number_for_group()
                got = relayed_all_to_all(x, relay_group, functional)
                assert relay_group._get_sequence_number_for_group() - before == 2
                assert got.shape == x.shape and got.dtype == x.dtype
                assert torch.equal(got, ref), (numel, dtype, functional)
        dist.destroy_process_group()

    def _attn(self, fp8, q, k, v, causal, ulysses_group, ring_group, relay_group):
        kwargs = dict(
            dropout_p=0.0,
            softmax_scale=q.shape[-1] ** (-0.5),
            causal=causal,
            window_size=(-1, -1),
            bias=None,
            alibi_slopes=None,
            deterministic=True,
            return_lse=False,
            return_attn_probs=False,
            ulysses_group=ulysses_group,
            ring_group=ring_group,
            ulysses_relay_group=relay_group,
        )
        if fp8:
            return pt.ops.flash_attn_fp8_usp_func(q, k, v, **kwargs)
        return pt.ops.flash_attn_usp_func(q, k, v, **kwargs)

    def _inputs(self, qkv_format, b=2, s=512, h_q=16, h_kv=8, d=128):
        """Local q / k / v in [b, s, h, d] with the layout encoded in strides, and the output gradient."""
        perm = {"bshd": (0, 1, 2, 3), "sbhd": (1, 0, 2, 3), "bhsd": (0, 2, 1, 3)}[qkv_format]
        tensors = []
        for h in (h_q, h_kv, h_kv, h_q):
            shape = [(b, s, h, d)[i] for i in perm]
            tensors.append(torch.randn(shape, device=self.device, dtype=torch.bfloat16).permute(perm))
        return tensors[:3], tensors[3]

    def _forward_backward(self, fp8, inputs, grad, causal, groups, relay_group):
        leaves = [t.detach().clone().requires_grad_() for t in inputs]
        o = self._attn(fp8, *leaves, causal, *groups, relay_group)
        o.backward(grad)
        return [o.detach()] + [t.grad for t in leaves]

    @skip_if_lt_x_gpu(4)
    def test_attention_with_relay_equals_plain(self):
        """The relay only moves data: outputs and gradients are bitwise equal to the pair's exchange, and
        every exchange goes through the relay group (2 calls each, 2 exchanges in forward and backward)."""
        self._init_process()
        pair, ring, relay_group = self._groups()
        for fp8, qkv_format, causal in itertools.product(
            [False, True], ["bshd", "sbhd", "bhsd"], [False, True]
        ):
            inputs, grad = self._inputs(qkv_format)
            plain = self._forward_backward(fp8, inputs, grad, causal, (pair, ring), None)
            again = self._forward_backward(fp8, inputs, grad, causal, (pair, ring), None)
            relay_before = relay_group._get_sequence_number_for_group()
            pair_before = pair._get_sequence_number_for_group()
            relayed = self._forward_backward(fp8, inputs, grad, causal, (pair, ring), relay_group)
            torch.cuda.synchronize()
            case = (fp8, qkv_format, causal)
            assert relay_group._get_sequence_number_for_group() - relay_before == 8, case
            assert pair._get_sequence_number_for_group() == pair_before, case
            for name, p, a, r in zip(("out", "dq", "dk", "dv"), plain, again, relayed):
                assert torch.equal(p, a), f"{case} {name}: plain call not reproducible"
                assert torch.equal(p, r), f"{case} {name}: relayed differs from plain"
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(4)
    def test_selective_checkpoint_keeps_the_relayed_all_to_alls(self):
        """Under a policy that saves the functional all-to-all, the recompute reuses both relay calls of
        both forward exchanges: 4 collectives on the relay group in the forward, 4 in the backward."""
        self._init_process()
        pair, ring, relay_group = self._groups()
        saved = {torch.ops._c10d_functional.all_to_all_single.default}

        def policy(ctx, func, *args, **kwargs):
            return CheckpointPolicy.MUST_SAVE if func in saved else CheckpointPolicy.PREFER_RECOMPUTE

        for fp8 in (False, True):
            inputs, grad = self._inputs("bshd")
            uncheckpointed = self._forward_backward(fp8, inputs, grad, False, (pair, ring), relay_group)

            leaves = [t.detach().clone().requires_grad_() for t in inputs]
            before = relay_group._get_sequence_number_for_group()
            o = checkpoint(
                lambda q, k, v, fp8=fp8: self._attn(fp8, q, k, v, False, pair, ring, relay_group),
                *leaves,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(policy),
            )
            after_forward = relay_group._get_sequence_number_for_group()
            o.backward(grad)
            torch.cuda.synchronize()
            after_backward = relay_group._get_sequence_number_for_group()

            assert after_forward - before == 4, f"fp8={fp8}: forward ran {after_forward - before}"
            assert after_backward - after_forward == 4, (
                f"fp8={fp8}: backward ran {after_backward - after_forward}"
            )
            got = [o.detach()] + [t.grad for t in leaves]
            for name, ref, g in zip(("out", "dq", "dk", "dv"), uncheckpointed, got):
                assert torch.equal(ref, g), f"fp8={fp8} {name}: checkpointed differs"
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(4)
    def test_relay_falls_back_to_the_plain_exchange(self):
        self._init_process()
        n = self.world_size
        pair, ring, relay_group = self._groups()
        x = torch.randn(2, 4096, device=self.device, dtype=torch.bfloat16)
        assert relay_applies(x, pair, relay_group)
        assert not relay_applies(x[:, ::2], pair, relay_group), "non-contiguous"
        assert not relay_applies(x.view(-1)[:4095], pair, relay_group), "odd number of elements"
        assert not relay_applies(x[:, :0], pair, relay_group), "empty"

        relay_a2a.MIN_RELAY_BYTES = self.min_relay_bytes
        at_threshold = torch.empty(2, self.min_relay_bytes // 4, device=self.device, dtype=torch.bfloat16)
        assert relay_applies(at_threshold, pair, relay_group), "at the threshold"
        assert not relay_applies(at_threshold[:, :-1].contiguous(), pair, relay_group), "below the threshold"
        relay_a2a.MIN_RELAY_BYTES = 0

        # pairs (i, i + n / 2): not consecutive in the relay group
        far = init_device_mesh("cuda", (2, n // 2), mesh_dim_names=("ulysses", "dp"))["ulysses"].get_group()
        assert not relay_applies(x, far, relay_group)

        # relay group with an odd number of ranks (only members ask)
        odd = dist.new_group(ranks=list(range(n - 1)))
        if self.rank < n - 1:
            assert not relay_applies(x, pair, odd)

        # CP 4: the call ignores the relay group (no collective on it) and equals the plain call
        cp4, ring4, _ = self._groups(ulysses_degree=4)
        inputs, grad = self._inputs("bshd")
        plain = self._forward_backward(False, inputs, grad, False, (cp4, ring4), None)
        before = relay_group._get_sequence_number_for_group()
        relayed = self._forward_backward(False, inputs, grad, False, (cp4, ring4), relay_group)
        torch.cuda.synchronize()
        assert relay_group._get_sequence_number_for_group() == before
        for name, p, r in zip(("out", "dq", "dk", "dv"), plain, relayed):
            assert torch.equal(p, r), f"CP 4 {name}"
        dist.destroy_process_group()
