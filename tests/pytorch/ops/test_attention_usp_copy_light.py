###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``flash_attn_usp_func(..., ulysses_copy_light=True)`` against the default Ulysses exchange."""

import itertools

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal import common_distributed
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

import primus_turbo.pytorch as pt
from primus_turbo.pytorch.core.low_precision import Float8QuantConfig
from primus_turbo.pytorch.modules import TurboAttention
from primus_turbo.pytorch.ops.attention.usp import relay_a2a

common_distributed.TIMEOUT_DEFAULT = 600

QKV_FORMATS = ("bshd", "sbhd", "bhsd")


def test_turbo_attention_rejects_copy_light_with_fp8():
    with pytest.raises(ValueError):
        TurboAttention(fp8_config=Float8QuantConfig(), ulysses_copy_light=True)


class UlyssesCopyLightTestCase(MultiProcessTestCase):
    """The copy-light exchange only changes how the data moves: with the deterministic backward, its
    outputs, LSE and gradients are bitwise equal to the default exchange's, in the same layouts."""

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
        # the shapes here are small; the relay's own tests check its threshold
        relay_a2a.MIN_RELAY_BYTES = 0

    def _groups(self, ulysses_degree, ring_degree=1):
        mesh = init_device_mesh(
            "cuda",
            (self.world_size // (ulysses_degree * ring_degree), ring_degree, ulysses_degree),
            mesh_dim_names=("dp", "ring", "ulysses"),
        )
        return mesh["ulysses"].get_group(), mesh["ring"].get_group()

    def _inputs(self, qkv_format, b=2, s=256, h_q=16, h_kv=8, d_qk=128, d_v=128):
        """Local q / k / v in [b, s, h, d] with the layout encoded in strides, and the output gradient."""
        perm = {"bshd": (0, 1, 2, 3), "sbhd": (1, 0, 2, 3), "bhsd": (0, 2, 1, 3)}[qkv_format]
        tensors = []
        for h, d in ((h_q, d_qk), (h_kv, d_qk), (h_kv, d_v), (h_q, d_v)):
            shape = [(b, s, h, d)[i] for i in perm]
            tensors.append(torch.randn(shape, device=self.device, dtype=torch.bfloat16).permute(perm))
        return tensors[:3], tensors[3]

    def _call(self, inputs, grad, groups, copy_light, causal=False, relay_group=None, chunk_bytes=None):
        """Forward and backward of one call: (out, lse, dq, dk, dv)."""
        leaves = [t.detach().clone().requires_grad_() for t in inputs]
        o, lse = pt.ops.flash_attn_usp_func(
            *leaves,
            dropout_p=0.0,
            softmax_scale=inputs[0].shape[-1] ** (-0.5),
            causal=causal,
            window_size=(-1, -1),
            bias=None,
            alibi_slopes=None,
            deterministic=True,
            return_lse=True,
            return_attn_probs=False,
            ulysses_group=groups[0],
            ring_group=groups[1],
            ulysses_relay_group=relay_group,
            ulysses_relay_chunk_bytes=chunk_bytes,
            ulysses_copy_light=copy_light,
        )
        o.backward(grad)
        return [o.detach(), lse] + [t.grad for t in leaves]

    @staticmethod
    def _assert_equal(case, ref, got):
        for name, r, g in zip(("out", "lse", "dq", "dk", "dv"), ref, got):
            assert r.stride() == g.stride(), f"{case} {name}: layout {g.stride()} != {r.stride()}"
            assert torch.equal(r, g), f"{case} {name}: copy-light differs from the default exchange"

    @skip_if_lt_x_gpu(2)
    def test_copy_light_equals_default(self):
        """Every Ulysses size, layout, causal and GQA: bitwise equal to the default exchange, with four
        all-to-alls on the Ulysses group in the forward and four in the backward."""
        self._init_process()
        for ulysses_degree in (2, 4, 8):
            if ulysses_degree > self.world_size or self.world_size % ulysses_degree:
                continue
            groups = self._groups(ulysses_degree)
            for qkv_format, causal, h_kv in itertools.product(QKV_FORMATS, (False, True), (16, 8)):
                case = (ulysses_degree, qkv_format, causal, h_kv)
                inputs, grad = self._inputs(qkv_format, h_kv=h_kv)
                ref = self._call(inputs, grad, groups, False, causal)
                before = groups[0]._get_sequence_number_for_group()
                got = self._call(inputs, grad, groups, True, causal)
                torch.cuda.synchronize()
                ran = groups[0]._get_sequence_number_for_group() - before
                assert ran == 8, f"{case}: {ran} all-to-alls"
                self._assert_equal(case, ref, got)
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(4)
    def test_copy_light_falls_back_to_the_default_exchange(self):
        """Calls the copy-light exchange does not handle (a ring group, different q / k and v head sizes)
        take the default exchange: two all-to-alls per direction and the same results."""
        self._init_process()
        cases = {
            "ring": (self._groups(self.world_size // 2, ring_degree=2), {}),
            "d_qk != d_v": (self._groups(self.world_size), {"d_qk": 192, "d_v": 128}),
        }
        for name, (groups, shape) in cases.items():
            inputs, grad = self._inputs("bshd", **shape)
            # The ring path merges its steps' outputs with a TorchScript function, which is fused after its
            # first calls and then rounds differently in the last bit: warm it up before comparing.
            for _ in range(3):
                self._call(inputs, grad, groups, False)
            ref = self._call(inputs, grad, groups, False)
            before = groups[0]._get_sequence_number_for_group()
            got = self._call(inputs, grad, groups, True)
            torch.cuda.synchronize()
            ran = groups[0]._get_sequence_number_for_group() - before
            assert ran == 4, f"{name}: {ran} all-to-alls"
            self._assert_equal(name, ref, got)
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(4)
    def test_copy_light_with_relay(self):
        """With a relay group, each of the eight exchanges goes through it (two calls each, more with a
        small chunk), none through the pair, and the results are bitwise equal to the pair's exchange."""
        self._init_process()
        groups = self._groups(2)
        relay_group = dist.new_group(ranks=list(range(self.world_size)))
        for qkv_format, chunk_bytes in itertools.product(QKV_FORMATS, (None, 64 << 10)):
            case = (qkv_format, chunk_bytes)
            inputs, grad = self._inputs(qkv_format)
            ref = self._call(inputs, grad, groups, True)
            relay_before = relay_group._get_sequence_number_for_group()
            pair_before = groups[0]._get_sequence_number_for_group()
            got = self._call(inputs, grad, groups, True, relay_group=relay_group, chunk_bytes=chunk_bytes)
            torch.cuda.synchronize()
            relayed = relay_group._get_sequence_number_for_group() - relay_before
            if chunk_bytes is None:
                assert relayed == 16, f"{case}: {relayed} relay calls"
            else:
                assert relayed > 16, f"{case}: {relayed} relay calls"
            assert groups[0]._get_sequence_number_for_group() == pair_before, case
            self._assert_equal(case, ref, got)
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_selective_checkpoint_keeps_the_copy_light_exchanges(self):
        """Under a policy that saves the functional all-to-all, the recompute reuses the four forward
        exchanges: four all-to-alls in the forward, four in the backward, bitwise equal results."""
        self._init_process()
        groups = self._groups(self.world_size)
        saved = {torch.ops._c10d_functional.all_to_all_single.default}

        def policy(ctx, func, *args, **kwargs):
            return CheckpointPolicy.MUST_SAVE if func in saved else CheckpointPolicy.PREFER_RECOMPUTE

        def attn(q, k, v):
            return pt.ops.flash_attn_usp_func(
                q,
                k,
                v,
                deterministic=True,
                ulysses_group=groups[0],
                ring_group=groups[1],
                ulysses_copy_light=True,
            )

        inputs, grad = self._inputs("bshd")
        plain = [t.detach().clone().requires_grad_() for t in inputs]
        o_plain = attn(*plain)
        o_plain.backward(grad)

        leaves = [t.detach().clone().requires_grad_() for t in inputs]
        before = groups[0]._get_sequence_number_for_group()
        o = checkpoint(
            attn,
            *leaves,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(policy),
        )
        after_forward = groups[0]._get_sequence_number_for_group()
        o.backward(grad)
        torch.cuda.synchronize()
        after_backward = groups[0]._get_sequence_number_for_group()

        assert after_forward - before == 4, f"forward ran {after_forward - before}"
        assert after_backward - after_forward == 4, f"backward ran {after_backward - after_forward}"
        assert torch.equal(o_plain, o), "checkpointed output differs"
        for name, ref, got in zip("qkv", plain, leaves):
            assert torch.equal(ref.grad, got.grad), f"checkpointed d{name} differs"
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(4)
    def test_compiled_turbo_attention_copy_light(self):
        """TurboAttention passes ``ulysses_copy_light`` through, and the copy-light call compiles as one
        graph, with and without the relay: bitwise equal to the eager call."""
        self._init_process()
        groups = self._groups(2)
        relay_group = dist.new_group(ranks=list(range(self.world_size)))
        inputs, grad = self._inputs("bshd")
        for relay in (None, relay_group):

            def make(relay=relay):
                return TurboAttention(
                    softmax_scale=inputs[0].shape[-1] ** (-0.5),
                    deterministic=True,
                    ulysses_group=groups[0],
                    ring_group=groups[1],
                    ulysses_relay_group=relay,
                    ulysses_copy_light=True,
                )

            counted = relay_group if relay is not None else groups[0]
            results = []
            for module in (make(), torch.compile(make(), fullgraph=True)):
                leaves = [t.detach().clone().requires_grad_() for t in inputs]
                before = counted._get_sequence_number_for_group()
                o = module(*leaves)
                o.backward(grad)
                torch.cuda.synchronize()
                ran = counted._get_sequence_number_for_group() - before
                assert ran == (8 if relay is None else 16), f"relay={relay is not None}: {ran} calls"
                results.append([o.detach()] + [t.grad for t in leaves])
            for name, e, c in zip(("out", "dq", "dk", "dv"), *results):
                assert torch.equal(e, c), f"relay={relay is not None} {name}: compiled differs from eager"
        dist.destroy_process_group()
