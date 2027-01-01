###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import itertools
from typing import List

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal import common_distributed
from torch.testing._internal.common_distributed import (
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import instantiate_parametrized_tests

import primus_turbo.pytorch as pt
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
)
from tests.pytorch.ref.attention_ref import (
    AttnConfig,
    attention_vanilla_forward_pytorch_ref_impl,
)
from tests.pytorch.test_utils import compute_snr

# loosen timeout for this test to avoid timeout failures
common_distributed.TIMEOUT_DEFAULT = 600

# FP8 attention scales q, k and v per block of 64 tokens after the all-to-all (block_scaling_node), so
# the FP8 path needs every global length to be a multiple of 64.
FP8_BLOCK = 64

# bf16, q != kv: SNR bar (dB) of the sharded run against single-GPU flash_attn_func on the full tensors. The same kernels
# see the same values, so the runs agree to a few bf16 roundings: above 45 dB in the worst layout, bit-equal in most. One
# kv row of dk lost to a wrong split is 27 to 31 dB, and under 40 dB on the rank whose row carries the energy (rank 0
# with a causal mask).
FLASH_REF_SNR = 42

# q != kv (joint text + image keys): both lengths divisible by every Ulysses degree
test_cases_q_ne_kv = [
    AttnConfig(seqlen_q=2040, seqlen_kv=2072, num_head_q=16, num_head_kv=16, head_dim_qk=128, head_dim_v=128),
    AttnConfig(seqlen_q=1024, seqlen_kv=2048, num_head_q=32, num_head_kv=8, head_dim_qk=128, head_dim_v=128),
    AttnConfig(seqlen_q=2048, seqlen_kv=1024, num_head_q=16, num_head_kv=16, head_dim_qk=192, head_dim_v=128),
]

test_cases = [
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=64, num_head_kv=8, head_dim_qk=128, head_dim_v=128),
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=16, num_head_kv=16, head_dim_qk=192, head_dim_v=128),
    AttnConfig(seqlen_q=1024, seqlen_kv=1024, num_head_q=32, num_head_kv=32, head_dim_qk=192, head_dim_v=128),
    AttnConfig(seqlen_q=4096, seqlen_kv=4096, num_head_q=40, num_head_kv=40, head_dim_qk=192, head_dim_v=128),
]


def shard_cp_input(input_tensors: List[torch.Tensor], cp_group, seq_dim=1) -> List[torch.Tensor]:
    cp_size = cp_group.size()
    cp_rank = cp_group.rank()

    output_list = []
    for t in input_tensors:
        output_list.append(t.chunk(cp_size, seq_dim)[cp_rank].contiguous())

    return output_list


def as_bshd_view(t: torch.Tensor, qkv_format: str) -> torch.Tensor:
    """[b, s, h, d] view of a tensor in `qkv_format`; the kernels take the format in the strides."""
    if qkv_format == "sbhd":
        return t.transpose(0, 1)
    if qkv_format == "bhsd":
        return t.transpose(1, 2)
    return t


def single_gpu_flash_attn(query, key, value, grad_out, sm_scale, causal, qkv_format):
    """flash_attn_func on the full tensors of one GPU: output, dq, dk, dv in `qkv_format`.

    Same kernels as the sequence-sharded run, so the difference to it is the sharding and
    the all-to-alls and not the precision of a different reference.
    """
    q, k, v = (t.detach().clone().requires_grad_() for t in (query, key, value))
    o = pt.ops.flash_attn_func(
        as_bshd_view(q, qkv_format),
        as_bshd_view(k, qkv_format),
        as_bshd_view(v, qkv_format),
        softmax_scale=sm_scale,
        causal=causal,
    )
    o.backward(as_bshd_view(grad_out, qkv_format))
    # the transposes are their own inverse: back to `qkv_format`
    return as_bshd_view(o.detach(), qkv_format), q.grad, k.grad, v.grad


def as_layout(t: torch.Tensor, qkv_format: str) -> torch.Tensor:
    """The [b, s, h, d] values of ``t`` stored in ``qkv_format`` and viewed as [b, s, h, d] (the strides the USP functions take)."""
    if qkv_format == "sbhd":
        return t.transpose(0, 1).contiguous().transpose(0, 1)
    if qkv_format == "bhsd":
        return t.transpose(1, 2).contiguous().transpose(1, 2)
    return t


@instantiate_parametrized_tests
class AttentionWithCPTestCase(MultiProcessTestCase):
    """AttentionWithCPTestCase"""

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
        dist.init_process_group(
            backend="nccl",
            world_size=self.world_size,
            rank=self.rank,
            store=store,
        )
        torch.manual_seed(42)

    @skip_if_lt_x_gpu(2)
    def test_attention_with_cp(self):
        self._init_process()
        dtype = torch.bfloat16
        device = torch.device("cuda", self.rank)

        test_params = {
            "batch": [2],
            "config": test_cases,
            "causal": [True, False],
            "fp8": [True, False],
            "qkv_format": ["bshd", "sbhd", "bhsd"],
            "ulysses_degree": [1, 2, 4, 8],
        }

        for batch, config, causal, fp8, qkv_format, ulysses_degree in itertools.product(
            *[test_params[k] for k in test_params]
        ):
            if self.world_size % ulysses_degree != 0:
                continue
            ring_degree = self.world_size // ulysses_degree
            if fp8 and ring_degree != 1:
                # Ring attention is currently not supported for FP8
                continue
            func = pt.ops.flash_attn_fp8_usp_func if fp8 else pt.ops.flash_attn_usp_func
            self.run_attn_with_cp(
                func,
                batch,
                config,
                causal,
                qkv_format,
                ulysses_degree,
                ring_degree,
                device,
                dtype,
            )
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_attention_with_cp_q_ne_kv(self):
        """q and kv sequence lengths differ: Ulysses only (ring group of size 1)."""
        world_size = self.world_size
        # the Ulysses degree is the device count: both lengths and both head counts must divide by it
        configs = [
            c
            for c in test_cases_q_ne_kv
            if all(x % world_size == 0 for x in (c.seqlen_q, c.seqlen_kv, c.num_head_q, c.num_head_kv))
        ]
        if not configs:
            self.skipTest(f"no q != kv config has lengths and head counts divisible by {world_size}")
        self._init_process()
        dtype = torch.bfloat16
        device = torch.device("cuda", self.rank)

        for batch, config, causal, fp8, qkv_format in itertools.product(
            [2], configs, [True, False], [True, False], ["bshd", "sbhd", "bhsd"]
        ):
            if causal and config.seqlen_q > config.seqlen_kv:
                # Bottom-right causal masking leaves the first q - kv query rows with no key, so the call
                # is refused (test_attention_with_cp_causal_q_longer_than_kv_refused).
                continue
            if fp8 and (config.seqlen_q % FP8_BLOCK or config.seqlen_kv % FP8_BLOCK):
                # The 2040 / 2072 (Nucleus-like) config is not a multiple of 64: bf16 only. The same
                # limit holds for the single-GPU flash_attn_fp8_func.
                continue
            func = pt.ops.flash_attn_fp8_usp_func if fp8 else pt.ops.flash_attn_usp_func
            self.run_attn_with_cp(
                func,
                batch,
                config,
                causal,
                qkv_format,
                self.world_size,
                1,
                device,
                dtype,
                flash_ref=not fp8,
            )
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_attention_with_cp_q_ne_kv_ring_refused(self):
        """q != kv with a ring group larger than 1 is refused, not silently wrong."""
        if self.world_size % 2:
            self.skipTest("the (2, world_size // 2) ring x Ulysses mesh needs an even device count")
        self._init_process()
        device = torch.device("cuda", self.rank)
        device_mesh = init_device_mesh("cuda", (2, self.world_size // 2), mesh_dim_names=("ring", "ulysses"))
        q = torch.randn(1, 64, 8, 128, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 128, 8, 128, device=device, dtype=torch.bfloat16)
        with self.assertRaises(NotImplementedError):
            pt.ops.flash_attn_usp_func(
                q,
                k,
                k.clone(),
                ulysses_group=device_mesh["ulysses"].get_group(),
                ring_group=device_mesh["ring"].get_group(),
                qkv_format="bshd",
            )
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_attention_with_cp_causal_q_longer_than_kv_refused(self):
        """Causal attention with a global q longer than kv is refused before any communication, bf16 and FP8 alike.
        The same shapes without the mask run, and so does a causal call with q <= kv."""
        ws = self.world_size
        self._init_process()
        device = torch.device("cuda", self.rank)
        group = init_device_mesh("cuda", (1, ws), mesh_dim_names=("ring", "ulysses"))
        ulysses, ring = group["ulysses"].get_group(), group["ring"].get_group()
        heads = 2 * ws
        # local lengths: global q = 128 * ws and kv = 64 * ws, both multiples of the FP8 block
        q = torch.randn(1, 128, heads, 64, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 64, heads, 64, device=device, dtype=torch.bfloat16)
        for func in (pt.ops.flash_attn_usp_func, pt.ops.flash_attn_fp8_usp_func):
            with self.assertRaisesRegex(ValueError, "causal attention with q longer than kv"):
                func(q, k, k.clone(), causal=True, ulysses_group=ulysses, ring_group=ring)
            out = func(q, k, k.clone(), causal=False, ulysses_group=ulysses, ring_group=ring)
            self.assertEqual(tuple(out.shape), tuple(q.shape))
            out = func(
                k, q, q.clone(), causal=True, ulysses_group=ulysses, ring_group=ring
            )  # q shorter than kv
            self.assertEqual(tuple(out.shape), tuple(k.shape))
        dist.destroy_process_group()

    def _meshes(self):
        """(ring, ulysses) layouts of the device count: Ulysses only, ring only, and 2 x (n / 2) when n >= 4 is even."""
        ws = self.world_size
        out = [(1, ws), (ws, 1)]
        if ws >= 4 and ws % 2 == 0:
            out.append((2, ws // 2))
        return out

    def _usp_once(self, func, mesh, q, k, v, grad, causal, **kwargs):
        """``func`` on this rank's contiguous shards of the full bshd ``q`` / ``k`` / ``v`` with the matching shard of
        ``grad``: returns ``(out, lse or None, dq, dk, dv)``, all local."""
        ws, rank = self.world_size, self.rank
        shards = [t.detach().chunk(ws, 1)[rank].contiguous().requires_grad_() for t in (q, k, v)]
        res = func(
            *shards,
            softmax_scale=q.shape[-1] ** -0.5,
            causal=causal,
            ulysses_group=mesh["ulysses"].get_group(),
            ring_group=mesh["ring"].get_group(),
            **kwargs,
        )
        out, lse = res if isinstance(res, tuple) else (res, None)
        out.backward(grad.chunk(ws, 1)[rank].contiguous())
        return out.detach(), lse, *(t.grad for t in shards)

    def _warm_up(self, func, mesh, q, k, v, grad, causal, **kwargs):
        """Throwaway calls before runs are compared to the bit. The ring merge (``_update_out_and_lse``) is a
        TorchScript function: its first call for each shape and dtype in a process runs the profiling executor (one
        profiled call) and differs from the later, fused calls in the low fp32 bits of many elements, a few elements by
        one bf16 step after the cast; the calls after it are identical, also with ``deterministic=True``, and
        ``PYTORCH_JIT=0`` removes the difference. One call of the op settles every merge shape it makes; the second
        call here is a margin."""
        for _ in range(2):
            self._usp_once(func, mesh, q, k, v, grad, causal, **kwargs)

    def _full_bshd(self, s_q, s_kv, heads_q, heads_kv, head_dim=128, batch=2):
        device = torch.device("cuda", self.rank)
        mk = lambda s, h: torch.randn(batch, s, h, head_dim, device=device, dtype=torch.bfloat16)  # noqa: E731
        q, k, v = mk(s_q, heads_q), mk(s_kv, heads_kv), mk(s_kv, heads_kv)
        return q, k, v, mk(s_q, heads_q)

    @skip_if_lt_x_gpu(2)
    def test_attention_with_cp_return_lse(self):
        """``return_lse=True`` returns ``(out, lse)``. The lse is the one of the rank's local heads and of the query
        segment its ring position holds (the Ulysses all-to-all concatenates the shards of one row of the mesh), and it
        matches the single-GPU ``flash_attn_func`` lse of the same rows; the output is unchanged by asking for it."""
        ws = self.world_size
        self._init_process()
        for (ring_degree, ulysses_degree), causal in itertools.product(self._meshes(), [True, False]):
            mesh = init_device_mesh("cuda", (ring_degree, ulysses_degree), mesh_dim_names=("ring", "ulysses"))
            heads, s = 2 * ws, 256 * ws
            q, k, v, grad = self._full_bshd(s, s, heads, heads)
            ref_out, ref_lse = pt.ops.flash_attn_func(
                q, k, v, softmax_scale=q.shape[-1] ** -0.5, causal=causal, return_lse=True
            )
            row, u = divmod(self.rank, ulysses_degree)
            h_local, s_local = heads // ulysses_degree, s // ring_degree
            want = ref_lse[:, u * h_local : (u + 1) * h_local, row * s_local : (row + 1) * s_local]
            out, lse, *_ = self._usp_once(
                pt.ops.flash_attn_usp_func, mesh, q, k, v, grad, causal, return_lse=True
            )
            where = f"ring={ring_degree} ulysses={ulysses_degree} causal={causal}"
            self.assertEqual(tuple(lse.shape), tuple(want.shape), where)
            self.assertEqual(lse.dtype, torch.float32, where)
            torch.testing.assert_close(
                lse, want, atol=2e-2, rtol=0, msg=lambda m, where=where: f"{where}: {m}"
            )
            self._warm_up(pt.ops.flash_attn_usp_func, mesh, q, k, v, grad, causal)
            out, *_ = self._usp_once(pt.ops.flash_attn_usp_func, mesh, q, k, v, grad, causal, return_lse=True)
            plain, *_ = self._usp_once(pt.ops.flash_attn_usp_func, mesh, q, k, v, grad, causal)
            self.assertTrue(torch.equal(out, plain), f"return_lse changed the output, {where}")
            # q != kv (Ulysses only): the lse covers the global q rows
            if ring_degree == 1:
                s_kv = s + 128 * ws
                q, k, v, grad = self._full_bshd(s, s_kv, heads, heads)
                _, ref_lse = pt.ops.flash_attn_func(
                    q, k, v, softmax_scale=q.shape[-1] ** -0.5, causal=causal, return_lse=True
                )
                _, lse, *_ = self._usp_once(
                    pt.ops.flash_attn_usp_func, mesh, q, k, v, grad, causal, return_lse=True
                )
                want = ref_lse[:, u * h_local : (u + 1) * h_local]
                self.assertEqual(tuple(lse.shape), tuple(want.shape), f"q != kv, {where}")
                torch.testing.assert_close(
                    lse, want, atol=2e-2, rtol=0, msg=lambda m, where=where: f"q != kv, {where}: {m}"
                )
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_attention_with_cp_deterministic(self):
        """``deterministic=True`` through Ulysses and ring: two runs give the same out, dq, dk and dv to the bit, and
        they agree with single-GPU ``flash_attn_func`` at the bar of the other q = kv comparisons."""
        ws = self.world_size
        self._init_process()
        for (ring_degree, ulysses_degree), causal in itertools.product(self._meshes(), [True, False]):
            mesh = init_device_mesh("cuda", (ring_degree, ulysses_degree), mesh_dim_names=("ring", "ulysses"))
            heads, s = 2 * ws, 256 * ws
            q, k, v, grad = self._full_bshd(s, s, heads, heads)
            self._warm_up(pt.ops.flash_attn_usp_func, mesh, q, k, v, grad, causal, deterministic=True)
            first = self._usp_once(
                pt.ops.flash_attn_usp_func, mesh, q, k, v, grad, causal, deterministic=True
            )
            again = self._usp_once(
                pt.ops.flash_attn_usp_func, mesh, q, k, v, grad, causal, deterministic=True
            )
            where = f"ring={ring_degree} ulysses={ulysses_degree} causal={causal}"
            for name, x, y in zip(("out", "lse", "dq", "dk", "dv"), first, again):
                if x is not None:
                    self.assertTrue(
                        torch.equal(x, y), f"deterministic run differs from its repeat: {name}, {where}"
                    )
            ref = single_gpu_flash_attn(q, k, v, grad, q.shape[-1] ** -0.5, causal, "bshd")
            ref = [t.chunk(ws, 1)[self.rank] for t in ref]
            for name, want, got in zip(("out", "dq", "dk", "dv"), ref, (first[0], *first[2:])):
                snr = compute_snr(want, got)
                self.assertGreater(snr, FLASH_REF_SNR, f"{name} snr {snr:.1f} dB, {where}")
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_turbo_attention_module_with_cp(self):
        """``TurboAttention`` with a Ulysses group (and a ring group) runs the USP functions with the module's options:
        the output and the gradients equal a direct call, to the bit, for ``flash_attn_usp_func`` (``return_lse`` and
        ``deterministic`` forwarded) and for the FP8 path (``fp8_config`` set)."""
        ws = self.world_size
        self._init_process()
        heads, s = 2 * ws, 256 * ws
        for (ring_degree, ulysses_degree), causal in itertools.product(self._meshes(), [True, False]):
            mesh = init_device_mesh("cuda", (ring_degree, ulysses_degree), mesh_dim_names=("ring", "ulysses"))
            q, k, v, grad = self._full_bshd(s, s, heads, heads)
            module = pt.modules.TurboAttention(
                softmax_scale=q.shape[-1] ** -0.5,
                causal=causal,
                deterministic=True,
                return_lse=True,
                ulysses_group=mesh["ulysses"].get_group(),
                ring_group=mesh["ring"].get_group(),
            )
            self.assertIs(module.attention_fn, pt.ops.flash_attn_usp_func)
            as_module = lambda *a, module=module, **kw: module(*a)  # noqa: E731
            self._warm_up(as_module, mesh, q, k, v, grad, causal)
            via_module = self._usp_once(as_module, mesh, q, k, v, grad, causal)
            direct = self._usp_once(
                pt.ops.flash_attn_usp_func, mesh, q, k, v, grad, causal, deterministic=True, return_lse=True
            )
            where = f"ring={ring_degree} ulysses={ulysses_degree} causal={causal}"
            for name, x, y in zip(("out", "lse", "dq", "dk", "dv"), via_module, direct):
                self.assertTrue(
                    torch.equal(x, y), f"TurboAttention differs from the direct call: {name}, {where}"
                )
            if ring_degree == 1:  # FP8: Ulysses only
                module = pt.modules.TurboAttention(
                    softmax_scale=q.shape[-1] ** -0.5,
                    causal=causal,
                    fp8_config=Float8QuantConfig(granularity=ScalingGranularity.BLOCKWISE, block_size=64),
                    ulysses_group=mesh["ulysses"].get_group(),
                    ring_group=mesh["ring"].get_group(),
                )
                self.assertIs(module.attention_fn, pt.ops.flash_attn_fp8_usp_func)
                as_module = lambda *a, module=module, **kw: module(*a)  # noqa: E731
                self._warm_up(as_module, mesh, q, k, v, grad, causal)
                via_module = self._usp_once(as_module, mesh, q, k, v, grad, causal)
                direct = self._usp_once(pt.ops.flash_attn_fp8_usp_func, mesh, q, k, v, grad, causal)
                for name, x, y in zip(("out", "lse", "dq", "dk", "dv"), via_module, direct):
                    if x is not None:
                        self.assertTrue(
                            torch.equal(x, y),
                            f"FP8 TurboAttention differs from the direct call: {name}, {where}",
                        )
        dist.destroy_process_group()

    @skip_if_lt_x_gpu(2)
    def test_attention_with_cp_ring_first_call_bitwise(self):
        """The first ring attention call of a process gives the bits of every later call: the output and the gradients,
        on a pure ring and (from 4 GPUs) on a 2 x n/2 ring x Ulysses mesh. Every test method runs in fresh processes, so
        the first call here is the first call of the process. The ring merge used to be a TorchScript function whose
        first calls rounded differently from the later ones. ``deterministic=True``: the attention backward kernels
        repeat their bits only with it."""
        ws = self.world_size
        self._init_process()
        device = torch.device("cuda", self.rank)
        meshes = [(ws, 1)] + ([(2, ws // 2)] if ws >= 4 and ws % 2 == 0 else [])
        for (ring_degree, ulysses_degree), causal, qkv_format in itertools.product(
            meshes, [True, False], ["bshd", "sbhd", "bhsd"]
        ):
            mesh = init_device_mesh("cuda", (ring_degree, ulysses_degree), mesh_dim_names=("ring", "ulysses"))
            heads, seq = 2 * ulysses_degree, 512 * ws
            g = torch.Generator(device=device).manual_seed(7)
            full = [
                torch.randn(1, seq, heads, 128, device=device, dtype=torch.bfloat16, generator=g)
                for _ in range(4)
            ]
            shards = [shard_cp_input([t], dist.group.WORLD, 1)[0] for t in full]

            runs = []
            for _ in range(3):
                q, k, v = (as_layout(t, qkv_format).detach().clone().requires_grad_() for t in shards[:3])
                out = pt.ops.flash_attn_usp_func(
                    q,
                    k,
                    v,
                    softmax_scale=128**-0.5,
                    causal=causal,
                    deterministic=True,
                    ulysses_group=mesh["ulysses"].get_group(),
                    ring_group=mesh["ring"].get_group(),
                    qkv_format=qkv_format,
                )
                out.backward(as_layout(shards[3], qkv_format))
                runs.append([out.detach(), q.grad, k.grad, v.grad])
            where = f"ring={ring_degree} ulysses={ulysses_degree} causal={causal} {qkv_format}"
            for i in (1, 2):
                for name, first, later in zip(("out", "dq", "dk", "dv"), runs[0], runs[i]):
                    assert torch.equal(first, later), (
                        f"the first call differs from call {i + 1} in {name}: {where}"
                    )
        dist.destroy_process_group()

    def run_attn_with_cp(
        self,
        func,
        batch,
        config,
        causal,
        qkv_format,
        ulysses_degree,
        ring_degree,
        device,
        dtype,
        flash_ref=False,
    ):
        """flash_ref: also compare with single-GPU flash_attn_func on the full tensors, at a tight bar"""
        cp_group = dist.group.WORLD
        device_mesh = init_device_mesh(
            "cuda",
            (ring_degree, ulysses_degree),
            mesh_dim_names=("ring", "ulysses"),
        )

        seqlen_q, seqlen_kv, num_head_q, num_head_kv, head_dim_qk, head_dim_v = (
            config.seqlen_q,
            config.seqlen_kv,
            config.num_head_q,
            config.num_head_kv,
            config.head_dim_qk,
            config.head_dim_v,
        )
        if qkv_format == "sbhd":
            q_layout = (seqlen_q, batch, num_head_q, head_dim_qk)
            k_layout = (seqlen_kv, batch, num_head_kv, head_dim_qk)
            v_layout = (seqlen_kv, batch, num_head_kv, head_dim_v)
            seq_dim = 0
        elif qkv_format == "bhsd":
            q_layout = (batch, num_head_q, seqlen_q, head_dim_qk)
            k_layout = (batch, num_head_kv, seqlen_kv, head_dim_qk)
            v_layout = (batch, num_head_kv, seqlen_kv, head_dim_v)
            seq_dim = 2
        else:
            q_layout = (batch, seqlen_q, num_head_q, head_dim_qk)
            k_layout = (batch, seqlen_kv, num_head_kv, head_dim_qk)
            v_layout = (batch, seqlen_kv, num_head_kv, head_dim_v)
            seq_dim = 1

        query = torch.randn(q_layout, device=device, dtype=dtype, requires_grad=True)
        key = torch.randn(k_layout, device=device, dtype=dtype, requires_grad=True)
        value = torch.randn(v_layout, device=device, dtype=dtype, requires_grad=True)
        query_ref = query.clone().detach().requires_grad_()
        key_ref = key.clone().detach().requires_grad_()
        value_ref = value.clone().detach().requires_grad_()

        sm_scale = query.shape[-1] ** (-0.5)
        o_ref = attention_vanilla_forward_pytorch_ref_impl(
            query_ref, key_ref, value_ref, sm_scale, causal, qkv_format
        )

        grad_ref = torch.randn(*o_ref.shape, device=device, dtype=dtype)
        o_ref.backward(grad_ref)
        o_ref, dq_ref, dk_ref, dv_ref = shard_cp_input(
            [o_ref, query_ref.grad, key_ref.grad, value_ref.grad], cp_group, seq_dim
        )

        query_local_token, key_local_token, value_local_token = shard_cp_input(
            [query, key, value], cp_group, seq_dim
        )

        # flash_attn_usp_func expects shape [b, s, h, d] with format encoded
        # in strides.  Transpose sharded inputs to the expected view layout.
        if qkv_format == "sbhd":
            query_local_token = query_local_token.transpose(0, 1)
            key_local_token = key_local_token.transpose(0, 1)
            value_local_token = value_local_token.transpose(0, 1)
        elif qkv_format == "bhsd":
            query_local_token = query_local_token.transpose(1, 2)
            key_local_token = key_local_token.transpose(1, 2)
            value_local_token = value_local_token.transpose(1, 2)

        kwargs = {}
        if func is pt.ops.flash_attn_usp_func:
            kwargs["qkv_format"] = qkv_format

        o = func(
            query_local_token,
            key_local_token,
            value_local_token,
            dropout_p=0.0,
            softmax_scale=sm_scale,
            causal=causal,
            window_size=(-1, -1),
            bias=None,
            alibi_slopes=None,
            deterministic=False,
            return_lse=False,
            return_attn_probs=False,
            ulysses_group=device_mesh["ulysses"].get_group(),
            ring_group=device_mesh["ring"].get_group(),
            **kwargs,
        )
        grad = shard_cp_input([grad_ref], cp_group, seq_dim)[0]
        if qkv_format == "sbhd":
            grad = grad.transpose(0, 1)
        elif qkv_format == "bhsd":
            grad = grad.transpose(1, 2)
        o.backward(grad)

        if qkv_format == "sbhd":
            o = o.transpose(0, 1)
        elif qkv_format == "bhsd":
            o = o.transpose(1, 2)
        dq, dk, dv = shard_cp_input([query.grad, key.grad, value.grad], cp_group, seq_dim)
        out_snr = compute_snr(o_ref, o)
        query_grad_snr = compute_snr(dq_ref, dq)
        key_grad_snr = compute_snr(dk_ref, dk)
        value_grad_snr = compute_snr(dv_ref, dv)

        assert out_snr > 20, "out_snr too low"
        assert query_grad_snr > 15, "query_grad_snr too low"
        assert key_grad_snr > 15, "key_grad_snr too low"
        assert value_grad_snr > 15, "value_grad_snr too low"

        if flash_ref:
            # The bars above are loose enough to pass a gradient with a few wrong rows. Against the same
            # kernel on one GPU the sharded run differs only by the all-to-alls and the shard order.
            ref_out, ref_dq, ref_dk, ref_dv = single_gpu_flash_attn(
                query, key, value, grad_ref, sm_scale, causal, qkv_format
            )
            ref_out, ref_dq, ref_dk, ref_dv = shard_cp_input(
                [ref_out, ref_dq, ref_dk, ref_dv], cp_group, seq_dim
            )
            where = (
                f"seqlen_q={config.seqlen_q} seqlen_kv={config.seqlen_kv} heads_q={config.num_head_q} "
                f"heads_kv={config.num_head_kv} head_dim_qk={config.head_dim_qk} causal={causal} {qkv_format}"
            )
            for name, want, got in (
                ("out", ref_out, o),
                ("dq", ref_dq, dq),
                ("dk", ref_dk, dk),
                ("dv", ref_dv, dv),
            ):
                snr = compute_snr(want, got)
                assert snr > FLASH_REF_SNR, (
                    f"{name} differs from single-GPU flash_attn_func: snr {snr:.1f} dB, {where}"
                )
