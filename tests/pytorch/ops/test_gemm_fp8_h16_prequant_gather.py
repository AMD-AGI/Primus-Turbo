###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The pre-quantized FSDP2 gather of the tensorwise FP8 forward with an MXFP4 H16 backward: the shard packer, the global-amax helper, the weight tensor
over the gathered packs (``FP8H16PrequantizedWeight``) and its route through ``gemm_fp8``.

Host (any machine, no GPU; the packers and GEMMs are stubbed where a body runs): the shard rules (every in-tree weight over 32 ranks), the packer's
operand rules and its refusal of a call without the global amax, the op under the fake mode (functional: no mutated argument), the amax helper (one
process, and two ranks over gloo), the weight of a K-major gather over synthetic bytes (worlds 1 to 32: read in place, the scale owned), ``refill``
(in place, seen through every view, the version counter not moved), flatten and the compile guard, the dispatch (what is served and what raises,
naming the op), ``gemm_fp8`` on the weight with the ops stubbed (one pack, the activation's; the planes the GEMMs read; the weight slot and ready flag
of a delayed state neither read nor written), the same through the fake mode, a trace with ``torch.compile`` (nothing run: one activation pack, the
plane-reading GEMM, the backward) and the hygiene of the new modules (no module-level state, no environment variable, no model name, no kernel
loaded at import).

gfx950 (skipped elsewhere): the packers' own bytes. For every in-tree weight shape and worlds 2, 8 and 32 (first, middle and last rank; both packing
paths: ``ns`` a multiple of 128 takes the fused packer, ``ns = 96`` the cast plus the column packer) the shard's packs are the full weight's packs
bit for bit, an fp32 master shard packs as its bf16 rounding, a shard of zeros, the column payload is item b's A6W4 one; the amax helper; ``gemm_fp8``
on a gathered weight against the bf16 weight through the same ``gemm_fp8`` (output and both gradients, bitwise), the delayed state, the scale of a
re-filled weight (the bug a missing ``refill`` makes), compiled against eager with a new scale not a recompile; and real FSDP2 on 2 GPUs and HSDP 2 x 2
on 4: a weight that gathers the A6W4 packs for two steps and then, after ``reset_fsdp2_gather_layout`` and an amax refresh, these packs for three
steps in which the amax changes, with the one-pass copy-out installed: the gathered bytes (``scale_inv`` included, on the ``out=`` re-fill FSDP2
uses after the first gather) are the unsharded weight's packs with each step's global amax, the forward and the gradients are bitwise the unsharded
model's, the copy-out ran on every gather and never fell back, and compiled blocks equal eager with one recompile at the switch and none after. A control
run that leaves out the ``refill`` shows that these checks see a stale scale.

The bitwise comparisons with the native recipe run outside Turbo CI (the native tree is not importable from here). gfx950 multi-GPU tests carry the
``multigpu`` marker (``pytest --dist-only``).
"""

import ast
import collections
import functools
import importlib
import inspect
import json
import os
import socket
import subprocess
import sys
import textwrap

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils import _pytree as pytree

import primus_turbo.pytorch.kernels.gemm.gemm_fp8_h16_prequant_impl as weight_impl
import primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_prequant as packer_impl
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.delayed_scale_inv import DelayedScalingStateOnUse
from primus_turbo.pytorch.core.low_precision import (
    Float6QuantConfig,
    Float8QuantConfig,
    Format,
    ScalingGranularity,
    ScalingStrategy,
    float8_e4m3,
)
from primus_turbo.pytorch.core.quantized_tensor import QuantizedTensor
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_h16_prequant_impl import (
    FP8H16PrequantizedWeight,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_prequant import (
    FP8H16ShardPacker,
    fp8_h16_shard_unsupported,
    fp8_weight_amax,
    quantize_fp8_h16_weight_shard,
)

# the module, not the function the package re-exports under the same name
fp8_ops = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp8")

try:
    from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
        _default_all_gather_output_fn as TORCH_DEFAULT,  # noqa: F401
    )
    from torch.distributed.fsdp.experimental import AllGatherInput
except ImportError:  # an older torch: the FSDP2 tests skip, the host tests do not need either
    AllGatherInput = None

BF16 = torch.bfloat16
F4 = Format.E2M1_X2
TW = ScalingGranularity.TENSORWISE
H16_DYNAMIC = Float8QuantConfig(dgrad_format=F4, wgrad_format=F4)
H16_DELAYED = Float8QuantConfig(strategy=ScalingStrategy.DELAYED, dgrad_format=F4, wgrad_format=F4)
A6W4 = Float6QuantConfig(fprop_weight_format=F4, dgrad_format=F4, wgrad_format=F4)

GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))
requires_gfx950 = pytest.mark.skipif(not GPU, reason="the FP8 + MXFP4 H16 packers and GEMMs require gfx950")
needs_fsdp2_records = pytest.mark.skipif(
    AllGatherInput is None,
    reason="needs FSDP2's AllGatherInput records (torch.distributed.fsdp.experimental)",
)


def _reset_dynamo():
    """``torch._dynamo.reset()``, retried once when torch's own loop over its backends raises ``dictionary changed size during iteration``.

    ``reset()`` iterates the live ``cached_backends`` dict and calls each backend's ``reset()``. A ``mode="reduce-overhead"`` compile that died
    before it ran (``test_gemm_fp8_fp4_backward.py::test_captures_and_replays_under_cuda_graphs`` on a host without the GPU) leaves a backend whose
    ``reset()`` imports ``torch._inductor.cudagraph_trees`` for the first time, and that import builds a dynamo context without a callback, which
    registers itself in the same dict: the first ``reset()`` after it fails, once, and the second one (the module is imported by then) passes.
    Any other error is raised as it is."""
    try:
        torch._dynamo.reset()
    except RuntimeError as e:
        if "dictionary changed size during iteration" not in str(e):
            raise
        torch._dynamo.reset()


@pytest.fixture
def opaque_config_traces():
    """``gemm_fp8`` branches on ``config.mxfp4_backward()`` inside a compiled function, and the config is an opaque value type: a torch whose
    dynamo cannot call a method of one (2.11: "Member 'mxfp4_backward' is not registered for this opaque object type") cannot trace the route at
    all, with or without the pre-quantized weight. The compile tests need a torch that can."""
    if not _dynamo_traces_config_methods():
        pytest.skip(
            "this torch's dynamo cannot call a method of the opaque Float8QuantConfig (the TF1 route, not the weight)"
        )


@functools.lru_cache(maxsize=None)
def _dynamo_traces_config_methods():
    def branch_on_config(x):
        return x + 1 if H16_DYNAMIC.mxfp4_backward() else x

    _reset_dynamo()
    try:
        torch.compile(branch_on_config, backend="eager", fullgraph=True)(torch.zeros(1))
        return True
    except Exception:
        return False
    finally:
        _reset_dynamo()


# Every linear weight shape of the in-tree transformer, [N, K] (the shapes of test_mxfp6_a6w4_planes.IN_TREE_SHAPES)
IN_TREE_SHAPES = [
    (9216, 3072),
    (3072, 3072),
    (12288, 3072),
    (3072, 12288),
    (3072, 15360),
    (21504, 3072),
]
# and the distinct 256-aligned (N, K) of the checkpoint's linear weights (the 18432 x 3072 weight is the double blocks' modulation)
SAFETENSORS_SHAPES = IN_TREE_SHAPES + [(18432, 3072)]
# the (M, N, K) GEMMs of a full-model step: the double blocks' 8192 tokens per GPU and the single blocks' 16384
STEP_GEMMS = [
    (8192, 9216, 3072),
    (8192, 3072, 3072),
    (8192, 12288, 3072),
    (8192, 3072, 12288),
    (16384, 12288, 3072),
    (16384, 9216, 3072),
    (16384, 3072, 15360),
]


@pytest.fixture
def host_gfx950(monkeypatch):
    """A pretend gfx950 device for the route's check, on CPU tensors."""
    monkeypatch.setattr(fp8_ops, "is_gfx950_device", lambda device: True)


# ---------------------------------------------------------------------------------------------------------------------
# synthetic planes: the model of a gather
# ---------------------------------------------------------------------------------------------------------------------


def _planes(n: int, k: int, seed: int = 0):
    """Random bytes of the three full planes: the FP8 rows (flat), the K-major column codes ``[k, n/2]`` and scales ``[k, n/32]``."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)  # noqa: E731
    return rand(n * k), rand(k, n // 2), rand(k, n // 32)


def _shard_payloads(planes, n: int, k: int, world: int):
    """What each rank contributes (``FP8H16ShardPacker``'s payloads): its rows of the FP8 plane, its column slabs."""
    fp8, cq, cs = planes
    ns = n // world
    return [
        (
            fp8[r * ns * k : (r + 1) * ns * k].clone(),
            cq[:, r * ns // 2 : (r + 1) * ns // 2].contiguous(),
            cs[:, r * ns // 32 : (r + 1) * ns // 32].contiguous(),
        )
        for r in range(world)
    ]


def _gathered(payloads):
    """The gathered tensors as an all-gather leaves them: the rows concatenated, each column slab concatenated along dim 1."""
    return (
        torch.cat([p[0] for p in payloads]),
        torch.cat([p[1] for p in payloads], dim=1),
        torch.cat([p[2] for p in payloads], dim=1),
    )


def _weight(n=1024, k=512, world=2, seed=0, scale=0.5, requires_grad=False, dtype=BF16):
    planes = _planes(n, k, seed)
    g = _gathered(_shard_payloads(planes, n, k, world))
    weight = FP8H16PrequantizedWeight.gather(
        *g, torch.tensor(scale), n, k, world, dtype, requires_grad=requires_grad
    )
    return weight, g, planes


# ---------------------------------------------------------------------------------------------------------------------
# the shard rules and the packer's operand rules
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n,k,world,error",
    [
        (3072, 3072, 1, None),
        (3072, 3072, 2, None),
        (3072, 3072, 8, None),
        (3072, 3072, 32, None),  # 96 rows: the two-kernel path
        (21504, 3072, 8, None),
        (3072, 1280, 2, None),  # K a multiple of 256, not of 1024
        (3072, 3072, 64, "multiple of 32 rows"),  # 48 rows
        (3072, 3072, 5, "equal shards"),
        (3072 + 128, 3072, 1, "multiples of 256"),  # N
        (3072, 3072 + 64, 1, "multiples of 256"),  # K
        (0, 3072, 1, "multiples of 256"),
        (3072, 3072, 0, "world size"),
    ],
)
def test_shard_rules(n, k, world, error):
    got = fp8_h16_shard_unsupported(n, k, world)
    if error is None:
        assert got is None
    else:
        assert got is not None and error in got


@pytest.mark.parametrize("n,k", SAFETENSORS_SHAPES)
@pytest.mark.parametrize("world", [1, 2, 4, 8, 16, 32])
def test_every_in_tree_weight_splits_over_up_to_32_ranks(n, k, world):
    assert fp8_h16_shard_unsupported(n, k, world) is None


def test_the_packer_refuses_what_it_cannot_pack(monkeypatch):
    with pytest.raises(ValueError, match="FP8 pre-quantized gather: .*multiples of 256"):
        FP8H16ShardPacker(3072 + 128, 3072, 1, BF16, "cuda:0")
    with pytest.raises(TypeError, match="bf16 or fp32"):
        FP8H16ShardPacker(3072, 3072, 2, torch.float16, "cuda:0")
    with pytest.raises(RuntimeError, match="gfx950"):  # a CPU device, and a CUDA device that is not gfx950
        FP8H16ShardPacker(3072, 3072, 2, BF16, "cpu")
    monkeypatch.setattr(packer_impl, "is_gfx950_device", lambda device: False)
    with pytest.raises(RuntimeError, match="gfx950"):
        FP8H16ShardPacker(3072, 3072, 2, BF16, "cuda:0")
    monkeypatch.setattr(packer_impl, "is_gfx950_device", lambda device: True)
    packer = FP8H16ShardPacker(3072, 3072, 2, BF16, "cuda:0")
    assert (packer.n, packer.k, packer.world, packer.ns) == (3072, 3072, 2, 1536)
    amax = torch.ones(1)
    for x, amax_, message in [
        (
            torch.zeros(1536, 3072, dtype=BF16),
            amax,
            "this packer is for",
        ),  # right shard, a CPU tensor: not its device
        (torch.zeros(1024, 3072, dtype=BF16), amax, "this packer is for"),
        (torch.zeros(1536, 3072, dtype=torch.float32), amax, "this packer is for"),
    ]:
        with pytest.raises(ValueError, match=message):
            packer(x, amax_)


@pytest.mark.parametrize(
    "amax,message",
    [
        (None, "fp8_weight_amax"),  # the amax is the caller's: a hook cannot run the reduction
        (torch.ones(2), "one-element contiguous float32"),
        (torch.ones(1, dtype=BF16), "one-element contiguous float32"),
        (torch.ones(1, device="meta"), "device"),
    ],
)
def test_a_call_without_the_global_amax_or_with_a_bad_one_raises(amax, message):
    x = torch.zeros(64, 256, dtype=BF16)
    with pytest.raises(ValueError, match=message):
        quantize_fp8_h16_weight_shard(x, amax)


@pytest.mark.parametrize(
    "shape,dtype,message",
    [
        ((64, 256, 1), BF16, "must be 2D"),
        ((64, 256), torch.float16, "bf16 or fp32"),
        ((48, 256), BF16, "multiple of 32"),
        ((64, 192), BF16, "multiple of 32"),
    ],
)
def test_the_shard_operand_rules(shape, dtype, message):
    with pytest.raises((ValueError, TypeError), match=message):
        quantize_fp8_h16_weight_shard(torch.zeros(shape, dtype=dtype), torch.ones(1))


# ---------------------------------------------------------------------------------------------------------------------
# the op and its fake
# ---------------------------------------------------------------------------------------------------------------------


def test_the_packer_op_is_functional_and_its_fake_has_the_payload_shapes():
    op = torch.ops.primus_turbo.quantize_fp8_h16_weight_shard_impl.default
    assert not op._schema.is_mutable and all(a.alias_info is None for a in op._schema.arguments)
    for ns, k in [(96, 3072), (1536, 3072), (64, 256)]:
        with FakeTensorMode():
            x = torch.empty(ns, k, dtype=BF16)
            fp8, col_q, col_s, scale_inv = op(x, torch.empty(1))
            assert (fp8.shape, fp8.dtype) == ((ns, k), torch.uint8)
            assert (col_q.shape, col_q.dtype) == ((k, ns // 2), torch.uint8)
            assert (col_s.shape, col_s.dtype) == ((k, ns // 32), torch.uint8)
            assert (scale_inv.shape, scale_inv.dtype) == ((), torch.float32)
            # an fp32 master shard has the same payloads
            assert op(torch.empty(ns, k), torch.empty(1))[0].shape == (ns, k)
    with FakeTensorMode():
        with pytest.raises(ValueError, match="multiple of 32"):
            op(torch.empty(48, 256, dtype=BF16), torch.empty(1))
        with pytest.raises(ValueError, match="one-element contiguous float32"):
            op(torch.empty(64, 256, dtype=BF16), torch.empty(2))


# ---------------------------------------------------------------------------------------------------------------------
# the amax helper
# ---------------------------------------------------------------------------------------------------------------------


def _shards():
    g = torch.Generator().manual_seed(3)
    return [
        torch.randn(64, 256, generator=g) * 0.02,
        torch.randn(32, 512, generator=g) * 3.7,
        (torch.randn(128, 256, generator=g) * 0.01).to(BF16),
        torch.zeros(32, 256),
    ]


def test_the_amax_is_the_abs_max_of_the_bf16_rounding_one_element_per_weight():
    shards = _shards()
    amax = fp8_weight_amax(shards)
    want = torch.stack([s.to(BF16).abs().amax().float() for s in shards])
    assert amax.dtype == torch.float32 and amax.shape == (4,) and torch.equal(amax, want)
    # the native arithmetic: the inf-norm of the fp32 shard, rounded to bf16 (the rounding is monotonic: bf16(max|w|) = max|bf16(w)|)
    native = torch.stack(torch._foreach_norm(shards, float("inf"))).to(BF16).float()
    assert torch.equal(amax, native)
    assert amax[3].item() == 0.0
    assert all(t.is_contiguous() and t.numel() == 1 for t in (amax[0:1], amax[3:4]))
    assert fp8_weight_amax([]).numel() == 0


def test_the_amax_helper_refuses_what_it_cannot_reduce():
    with pytest.raises(TypeError, match="bf16 or fp32"):
        fp8_weight_amax([torch.zeros(32, 256, dtype=torch.float16)])
    with pytest.raises(ValueError, match="one device"):
        fp8_weight_amax([torch.zeros(32, 256), torch.zeros(32, 256, device="meta")])


_PRELUDE = textwrap.dedent(
    """
    import json, sys, types
    import torch
    if not torch.cuda.is_available():
        torch.cuda.current_device = lambda: 0
        torch.cuda.get_device_properties = lambda d=0: types.SimpleNamespace(
            major=9, minor=5, multi_processor_count=256, name="gfx950-shim")
    """
)


def _env():
    return {k: v for k, v in os.environ.items() if k != "PRIMUS_MXFP4_BIAS_FOLD"}


def _fresh(body: str) -> dict:
    """Run ``body`` in a new interpreter (a gfx950 shim on a CPU host); its last stdout line is JSON."""
    proc = subprocess.run(
        [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
        env=_env(),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_amax_is_reduced_with_max_over_the_given_group_on_two_ranks():
    """Two gloo ranks with different shards: the default group and an explicit one give the max over both ranks, each rank the same vector."""
    port = _free_port()
    body = """
        import os
        import torch.distributed as dist
        from primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_prequant import fp8_weight_amax
        rank = int(os.environ["RANK"])
        dist.init_process_group("gloo", rank=rank, world_size=2)
        g = torch.Generator().manual_seed(11 + rank)
        shards = [torch.randn(64, 256, generator=g) * (1.0 + 2 * rank), torch.randn(32, 256, generator=g) * (4.0 - 3 * rank)]
        default = fp8_weight_amax(shards)
        group = dist.new_group([0, 1])
        explicit = fp8_weight_amax(shards, group)
        local = torch.stack([s.to(torch.bfloat16).abs().amax().float() for s in shards])
        everyone = [torch.zeros_like(local) for _ in range(2)]
        dist.all_gather(everyone, local)
        want = torch.maximum(everyone[0], everyone[1])
        print(json.dumps({"rank": rank, "default": default.tolist(), "explicit": explicit.tolist(), "want": want.tolist(),
                          "local_differs": local.tolist() != want.tolist()}))
        dist.destroy_process_group()
        """
    procs = []
    for rank in range(2):
        env = dict(_env(), RANK=str(rank), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        procs.append(
            subprocess.Popen(
                [sys.executable, "-c", _PRELUDE + textwrap.dedent(body)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    results = []
    for proc in procs:
        out, err = proc.communicate(timeout=600)
        assert proc.returncode == 0, err[-3000:]
        results.append(json.loads(out.strip().splitlines()[-1]))
    for res in results:
        assert res["default"] == res["want"] == res["explicit"]
    assert any(res["local_differs"] for res in results)  # the reduction did something


# ---------------------------------------------------------------------------------------------------------------------
# the gathered weight
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("world", [1, 2, 4, 8, 16, 32])
def test_a_k_major_gather_is_read_in_place_and_the_scale_is_owned(world):
    n, k = 1024, 512
    weight, g, planes = _weight(n, k, world, seed=world, scale=0.25)
    assert type(weight) is FP8H16PrequantizedWeight and weight.plane_format == "fp8h16"
    assert (weight.shape, weight.dtype, weight.stride()) == ((n, k), BF16, (k, 1))
    assert weight._fp8.shape == (n, k) and weight._fp8.dtype == torch.uint8
    assert weight._col_q.shape == (k, n // 2) and weight._col_s.shape == (k, n // 32)
    # the gathered shard payloads concatenated are the full planes, and the weight reads them where they are
    for got, full in zip((weight._fp8.reshape(-1), weight._col_q, weight._col_s), planes):
        assert torch.equal(got, full)
    for got, gathered in zip((weight._fp8, weight._col_q, weight._col_s), g):
        assert got.data_ptr() == gathered.data_ptr()
    assert weight._scale_inv.shape == () and weight._scale_inv.item() == 0.25
    assert weight.owned_buffers == ()
    assert weight._col_pack() == (weight._col_q, weight._col_s)


def test_the_scale_is_a_tensor_of_the_weights_own():
    scale = torch.tensor(0.5)
    weight, _, _ = _weight()
    n, k = weight.shape
    g = _gathered(_shard_payloads(_planes(n, k), n, k, 2))
    weight = FP8H16PrequantizedWeight.gather(*g, scale, n, k, 2)
    assert weight._scale_inv.data_ptr() != scale.data_ptr()
    scale.fill_(9.0)  # the caller's tensor is not the weight's
    assert weight._scale_inv.item() == 0.5
    # a [1]-shaped scale (a slice of a vector) is accepted and becomes 0-d
    weight = FP8H16PrequantizedWeight.gather(*g, torch.tensor([0.75]), n, k, 2)
    assert weight._scale_inv.shape == () and weight._scale_inv.item() == 0.75


def test_a_weight_that_requires_grad_is_a_parameter_that_flows_through_detach_and_view():
    weight, _, _ = _weight(requires_grad=True)
    assert weight.requires_grad
    param = nn.Parameter(weight)
    assert type(param) is FP8H16PrequantizedWeight and param.requires_grad
    assert not _weight()[0].requires_grad


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda g, n, k: dict(col_layout="rank_major"), "col_layout must be 'k_major'"),
        (lambda g, n, k: dict(g_fp8=g[0].view(torch.int8)), "contiguous uint8"),
        (lambda g, n, k: dict(g_fp8=g[0][:-16]), "contiguous uint8"),
        (
            lambda g, n, k: dict(g_col_q=g[1].reshape(-1)),
            "k_major gather must have shape",
        ),  # a flat rank-major buffer
        (
            lambda g, n, k: dict(g_col_s=g[2].reshape(2, k, n // 64)),
            "contiguous uint8|k_major gather must have shape",
        ),
        (
            lambda g, n, k: dict(g_col_q=g[1].t().contiguous().t()),
            "contiguous uint8|k_major gather must have shape",
        ),
        (lambda g, n, k: dict(scale_inv=torch.ones(2)), "scale_inv must be a one-element float32"),
        (
            lambda g, n, k: dict(scale_inv=torch.ones(1, dtype=BF16)),
            "scale_inv must be a one-element float32",
        ),
        (lambda g, n, k: dict(g_fp8="x"), "must be a tensor"),
    ],
)
def test_the_gather_refuses_what_is_not_a_k_major_gather(mutate, message):
    n, k, world = 1024, 512, 2
    g = _gathered(_shard_payloads(_planes(n, k), n, k, world))
    args = dict(g_fp8=g[0], g_col_q=g[1], g_col_s=g[2], scale_inv=torch.tensor(0.5), n=n, k=k, world=world)
    kwargs = {}
    update = mutate(g, n, k)
    kwargs.update({key: update.pop(key) for key in ("col_layout",) if key in update})
    args.update(update)
    with pytest.raises(ValueError, match=message):
        FP8H16PrequantizedWeight.gather(
            args["g_fp8"], args["g_col_q"], args["g_col_s"], args["scale_inv"], n, k, world, **kwargs
        )


def test_the_gather_refuses_a_misaligned_plane_and_a_shape_that_does_not_split():
    n, k, world = 1024, 512, 2
    g = _gathered(_shard_payloads(_planes(n, k), n, k, world))
    buf = torch.zeros(n * k + 16, dtype=torch.uint8)
    misaligned = buf[1 : 1 + n * k]
    assert misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte aligned"):
        FP8H16PrequantizedWeight.gather(misaligned, g[1], g[2], torch.tensor(0.5), n, k, world)
    with pytest.raises(ValueError, match="FP8 pre-quantized gather: .*multiples of 256"):
        FP8H16PrequantizedWeight.gather(g[0], g[1], g[2], torch.tensor(0.5), n + 128, k, world)
    with pytest.raises(ValueError, match="equal shards"):
        FP8H16PrequantizedWeight.gather(g[0], g[1], g[2], torch.tensor(0.5), n, k, 3)


def test_refill_writes_the_scale_in_place_and_every_view_reads_it():
    weight, _, _ = _weight(requires_grad=True)
    param = nn.Parameter(weight)
    views = [weight.detach(), weight.view(*weight.shape), param, param.detach(), weight.to(BF16)]
    ptr, version = weight._scale_inv.data_ptr(), weight._scale_inv._version
    weight.refill(torch.tensor(2.0))
    weight.refill(torch.tensor([3.0]))  # a [1]-shaped slice of an amax vector's scale
    assert weight._scale_inv.item() == 3.0 and weight._scale_inv.data_ptr() == ptr
    assert weight._scale_inv._version == version  # no version bump: autograd saved this weight in forward
    for view in views:
        assert view._scale_inv.data_ptr() == ptr and view._scale_inv.item() == 3.0
        assert view._fp8.data_ptr() == weight._fp8.data_ptr()
    assert weight.owned_buffers == ()


def test_refill_refuses_a_scale_that_is_not_one_float32_on_the_device():
    weight, _, _ = _weight()
    for bad, message in [
        (torch.ones(2), "one-element float32"),
        (torch.ones(1, dtype=BF16), "one-element float32"),
        (torch.ones(1, device="meta"), "one-element float32"),
        (1.0, "one-element float32"),
    ]:
        with pytest.raises(ValueError, match=message):
            weight.refill(bad)
    assert weight._scale_inv.item() == 0.5  # nothing was written


def test_flatten_unflatten_and_the_compile_guard():
    weight, _, _ = _weight(1024, 512, 2)
    names, ctx = weight.__tensor_flatten__()
    assert names == ["_fp8", "_scale_inv", "_col_q", "_col_s"] and ctx == (1024, 512, BF16)
    inner = {name: getattr(weight, name) for name in names}
    clone = FP8H16PrequantizedWeight.__tensor_unflatten__(inner, ctx, weight.shape, weight.stride())
    assert type(clone) is FP8H16PrequantizedWeight and clone.shape == weight.shape and clone.dtype == BF16
    assert all(getattr(clone, name) is getattr(weight, name) for name in names)
    other, _, _ = _weight(2048, 512, 2)
    guard = FP8H16PrequantizedWeight.__metadata_guard__
    assert guard(ctx, ctx) and guard(ctx, weight.__tensor_flatten__()[1])
    assert not guard(ctx, other.__tensor_flatten__()[1])  # n differs
    assert not guard(ctx, (1024, 512, torch.float32))  # dtype differs
    assert not guard(ctx, (1024, 256, BF16))  # k differs
    # a weight with a new scale value is the same guard: the scale is a tensor input of the graph
    weight.refill(torch.tensor(7.0))
    assert guard(ctx, weight.__tensor_flatten__()[1])


# ---------------------------------------------------------------------------------------------------------------------
# the dispatch: what the weight serves and what raises
# ---------------------------------------------------------------------------------------------------------------------


def test_the_weight_serves_detach_alias_view_and_a_same_dtype_copy():
    weight, _, _ = _weight()
    n, k = weight.shape
    for derived in (
        weight.detach(),
        torch.ops.aten.alias.default(weight),
        weight.view(n, k),
        weight.to(BF16),
        weight.to(weight.device),
    ):
        assert type(derived) is FP8H16PrequantizedWeight and derived.shape == (n, k)
        assert derived._fp8.data_ptr() == weight._fp8.data_ptr() and derived._scale_inv is weight._scale_inv


@pytest.mark.parametrize(
    "op,message",
    [
        (lambda w: w + 1, "no bf16 copy"),
        (lambda w: w.float(), "only valid in the dtype"),
        (lambda w: w.to(torch.float32), "only valid in the dtype"),
        (lambda w: w.t(), "no bf16 copy"),
        (lambda w: w.clone(), "no bf16 copy"),
        (lambda w: w.view(-1), "view"),
        (lambda w: w.reshape(-1), "no bf16 copy|view"),
        (lambda w: w[:128], "no bf16 copy"),
        (lambda w: torch.mm(torch.zeros(4, w.shape[1], dtype=BF16), w.t()), "no bf16 copy"),
        (lambda w: w.zero_(), "no bf16 copy"),
    ],
)
def test_anything_else_raises_naming_the_op(op, message):
    weight, _, _ = _weight()
    with pytest.raises(NotImplementedError, match=message):
        op(weight)


def test_the_weight_is_only_the_weight_operand_of_the_two_ops():
    weight, _, _ = _weight()
    other, _, _ = _weight(seed=5)
    ops = torch.ops.primus_turbo
    with pytest.raises(NotImplementedError, match="only served as the weight operand"):
        ops.gemm_fp8_h16_prequant_w_fwd_impl(other, torch.tensor(1.0), weight, 3)
    with pytest.raises(NotImplementedError, match="only served as the weight operand"):
        ops.gemm_mxfp4_h16_bwd_prequant_w_impl(
            other, weight, torch.zeros(0, dtype=torch.uint8), torch.zeros(0, dtype=torch.uint8)
        )


class _Recorder:
    """``gemm_fp8_impl`` and ``gemm_mxfp4_h16_bwd_impl`` of the weight module on CPU: shapes and dtypes of the real ones, every call recorded."""

    def __init__(self, monkeypatch):
        self.calls = []

        def gemm(a, a_si, trans_a, b, b_si, trans_b, out_dtype, trans_c, granularity, default_backend):
            self.calls.append(
                ("gemm", a, a_si, trans_a, b, b_si, trans_b, out_dtype, trans_c, granularity, default_backend)
            )
            return torch.zeros(a.shape[0], b.shape[0], dtype=out_dtype)

        def bwd(grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad):
            self.calls.append(("bwd", grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad))
            k = (w_col if want_dgrad else x_col).shape[0]
            return (
                torch.ones(grad_out.shape[0], k, dtype=BF16) if want_dgrad else torch.zeros(0, dtype=BF16),
                torch.ones(grad_out.shape[1], k, dtype=BF16) if want_wgrad else torch.zeros(0, dtype=BF16),
            )

        monkeypatch.setattr(weight_impl, "gemm_fp8_impl", gemm)
        monkeypatch.setattr(weight_impl, "gemm_mxfp4_h16_bwd_impl", bwd)

    def named(self, name):
        return [c for c in self.calls if c[0] == name]


def test_the_forward_op_reads_the_gathered_fp8_rows_and_the_weights_scale(monkeypatch):
    rec = _Recorder(monkeypatch)
    weight, g, _ = _weight(1024, 512, 2, scale=0.125)
    xq = torch.zeros(256, 512, dtype=torch.uint8).view(float8_e4m3)
    x_si = torch.tensor(1.0)
    for w in (weight, weight.detach(), nn.Parameter(weight)):
        out = torch.ops.primus_turbo.gemm_fp8_h16_prequant_w_fwd_impl(xq, x_si, w, 7)
        assert out.shape == (256, 1024) and out.dtype == BF16
    assert len(rec.named("gemm")) == 3
    for _, a, a_si, trans_a, b, b_si, trans_b, out_dtype, trans_c, granularity, backend in rec.named("gemm"):
        assert a.data_ptr() == xq.data_ptr() and a_si.data_ptr() == x_si.data_ptr()
        assert (trans_a, trans_b, trans_c) == (False, True, False)
        assert b.dtype == float8_e4m3 and b.shape == (1024, 512) and b.data_ptr() == g[0].data_ptr()
        assert b_si is weight._scale_inv and b_si.item() == 0.125
        assert out_dtype == BF16 and granularity == TW.value and backend == 7
    # a refill is read by the next call, through any view
    weight.refill(torch.tensor(4.0))
    torch.ops.primus_turbo.gemm_fp8_h16_prequant_w_fwd_impl(xq, x_si, weight.detach(), 7)
    assert rec.named("gemm")[-1][5].item() == 4.0


@pytest.mark.parametrize("want", [(True, True), (True, False), (False, True)])
def test_the_backward_op_reads_the_gathered_column_planes(monkeypatch, want):
    rec = _Recorder(monkeypatch)
    weight, g, _ = _weight(1024, 512, 2)
    m = 256
    grad_out = torch.zeros(m, 1024, dtype=BF16)
    x_col = torch.zeros(512, m // 2, dtype=torch.uint8)
    x_col_s = torch.zeros(512, m // 32, dtype=torch.uint8)
    dgrad, wgrad = torch.ops.primus_turbo.gemm_mxfp4_h16_bwd_prequant_w_impl(
        grad_out, weight, x_col, x_col_s, *want
    )
    ((_, go, w_col, w_col_s, xc, xcs, wd, ww),) = rec.named("bwd")
    assert (
        go.data_ptr() == grad_out.data_ptr()
        and xc.data_ptr() == x_col.data_ptr()
        and xcs.data_ptr() == x_col_s.data_ptr()
    )
    assert (wd, ww) == want
    assert w_col.data_ptr() == g[1].data_ptr() and w_col_s.data_ptr() == g[2].data_ptr()
    assert dgrad.shape == ((m, 512) if want[0] else (0,)) and wgrad.shape == (
        (1024, 512) if want[1] else (0,)
    )


def test_the_two_ops_are_registered_functionally_with_fakes():
    for name in ("gemm_fp8_h16_prequant_w_fwd_impl", "gemm_mxfp4_h16_bwd_prequant_w_impl"):
        schema = getattr(torch.ops.primus_turbo, name).default._schema
        assert not schema.is_mutable and all(a.alias_info is None for a in schema.arguments), name
    with FakeTensorMode():
        k, n, m = 512, 1024, 256
        w = torch.empty(n, k, dtype=BF16)
        out = torch.ops.primus_turbo.gemm_fp8_h16_prequant_w_fwd_impl(
            torch.empty(m, k, dtype=torch.uint8).view(float8_e4m3), torch.empty(()), w, 3
        )
        assert out.shape == (m, n) and out.dtype == BF16
        xc, xcs = torch.empty(k, m // 2, dtype=torch.uint8), torch.empty(k, m // 32, dtype=torch.uint8)
        gx, gw = torch.ops.primus_turbo.gemm_mxfp4_h16_bwd_prequant_w_impl(
            torch.empty(m, n, dtype=BF16), w, xc, xcs, True, True
        )
        assert gx.shape == (m, k) and gw.shape == (n, k) and gx.dtype == gw.dtype == BF16
        gx, gw = torch.ops.primus_turbo.gemm_mxfp4_h16_bwd_prequant_w_impl(
            torch.empty(m, n, dtype=BF16), w, xc, xcs, False, True
        )
        assert gx.shape == (0,) and gw.shape == (n, k)
        with pytest.raises(ValueError, match="K mismatch"):
            torch.ops.primus_turbo.gemm_fp8_h16_prequant_w_fwd_impl(
                torch.empty(m, k + 256, dtype=torch.uint8).view(float8_e4m3), torch.empty(()), w, 3
            )
        with pytest.raises(ValueError, match="disagree on N"):
            torch.ops.primus_turbo.gemm_mxfp4_h16_bwd_prequant_w_impl(
                torch.empty(m, n + 256, dtype=BF16), w, xc, xcs, True, True
            )


# ---------------------------------------------------------------------------------------------------------------------
# gemm_fp8 on the weight: the autograd function with the packers and GEMMs stubbed
# ---------------------------------------------------------------------------------------------------------------------


class _RouteOps(_Recorder):
    """The activation pack of the function (and the two GEMMs of the weight module), on CPU, every call recorded."""

    def __init__(self, monkeypatch):
        super().__init__(monkeypatch)
        self.next_scale = 0.5

        def dual(x, scale_inv, primed, delayed):
            self.calls.append(
                ("dual", tuple(x.shape), None if scale_inv is None else scale_inv.clone(), primed, delayed)
            )
            r, c = x.shape
            self.next_scale *= 2
            return (
                torch.zeros(r, c, dtype=float8_e4m3),
                torch.tensor(self.next_scale / 2),
                torch.zeros(c, r // 2, dtype=torch.uint8),
                torch.zeros(c, r // 32, dtype=torch.uint8),
                torch.tensor(self.next_scale) if delayed else torch.zeros(0),
            )

        monkeypatch.setattr(fp8_ops, "quantize_fp8_mxfp4_h16_dual_impl", dual)


def test_gemm_fp8_on_the_weight_packs_the_activation_only_and_reads_the_planes(host_gfx950, monkeypatch):
    ops = _RouteOps(monkeypatch)
    m, n, k = 300, 1024, 512
    x = torch.zeros(m, k, dtype=BF16, requires_grad=True)
    weight, g, _ = _weight(n, k, 2, requires_grad=True)
    out = fp8_ops.gemm_fp8(x, weight, trans_b=True, config=H16_DYNAMIC)
    assert out.shape == (m, n) and out.dtype == BF16 and out.requires_grad
    ((_, act_shape, act_si, primed, delayed),) = ops.named(
        "dual"
    )  # one pack: the activation (M padded to 512), never the weight
    assert act_shape == (512, k) and (act_si, primed, delayed) == (None, False, False)
    ((_, a, _, _, b, b_si, trans_b, _, _, granularity, backend),) = ops.named("gemm")
    assert a.shape == (512, k) and b.data_ptr() == g[0].data_ptr() and b_si is weight._scale_inv
    assert (
        trans_b and granularity == TW.value and backend == BackendType.FLYDSL.value
    )  # the recipe's built-in forward GEMM
    out.backward(torch.zeros(m, n, dtype=BF16))
    ((_, _, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad),) = ops.named("bwd")
    assert w_col.data_ptr() == g[1].data_ptr() and w_col_s.data_ptr() == g[2].data_ptr()
    assert want_dgrad and want_wgrad and x_col.numel() == k * 512 // 2
    assert (
        x.grad.shape == (m, k) and weight.grad.shape == (n, k) and weight.grad.dtype == BF16
    )  # a dense bf16 weight gradient
    assert len(ops.named("dual")) == 1


def test_a_frozen_weight_skips_the_wgrad_pack_and_an_input_without_a_gradient_skips_dgrad(
    host_gfx950, monkeypatch
):
    ops = _RouteOps(monkeypatch)
    m, n, k = 256, 1024, 512
    for need_x, need_w in ((True, False), (False, True)):
        ops.calls.clear()
        x = torch.zeros(m, k, dtype=BF16, requires_grad=need_x)
        weight, _, _ = _weight(n, k, 2, requires_grad=need_w)
        fp8_ops.gemm_fp8(x, weight, trans_b=True, config=H16_DYNAMIC).backward(torch.zeros(m, n, dtype=BF16))
        ((_, _, w_col, _, x_col, _, want_dgrad, want_wgrad),) = ops.named("bwd")
        assert (want_dgrad, want_wgrad) == (need_x, need_w)
        assert (x.grad is not None) is need_x and (weight.grad is not None) is need_w
    ops.calls.clear()
    with torch.no_grad():
        out = fp8_ops.gemm_fp8(
            torch.zeros(m, k, dtype=BF16),
            _weight(n, k, 2, requires_grad=True)[0],
            trans_b=True,
            config=H16_DYNAMIC,
        )
    assert not out.requires_grad and ops.named("bwd") == [] and len(ops.named("gemm")) == 1


def test_a_delayed_state_is_used_for_the_activation_and_its_weight_slot_and_flag_are_not_touched(
    host_gfx950, monkeypatch
):
    ops = _RouteOps(monkeypatch)
    m, n, k = 256, 1024, 512
    state = DelayedScalingStateOnUse(H16_DELAYED, "cpu")
    state.scale_inv[1].fill_(7.0)
    ptrs = [t.data_ptr() for t in state.scale_inv]
    ready_at_start = state._ready
    weight, _, _ = _weight(n, k, 2, requires_grad=True)
    x = torch.zeros(m, k, dtype=BF16)
    fp8_ops.gemm_fp8(x, weight, trans_b=True, config=H16_DELAYED, scaling_state=state)
    ((_, _, scale_in, primed, delayed),) = ops.named("dual")
    assert (primed, delayed) == (False, True)  # the activation bootstraps
    assert state._ready == (
        True,
        ready_at_start[1],
        True,
    )  # the activation's flag moves, the weight's does not
    assert (
        state.scale_inv[0].item() == 1.0 and state.scale_inv[1].item() == 7.0
    )  # the weight slot was not written
    assert not state.ready  # the weight slot never became ready
    ops.calls.clear()
    fp8_ops.gemm_fp8(x, weight, trans_b=True, config=H16_DELAYED, scaling_state=state)
    ((_, _, scale_in, primed, delayed),) = ops.named("dual")
    assert (primed, delayed) == (
        True,
        True,
    ) and scale_in.item() == 1.0  # the second call casts with what the first left
    assert state.scale_inv[0].item() == 2.0 and state.scale_inv[1].item() == 7.0
    assert [t.data_ptr() for t in state.scale_inv] == ptrs
    # a state primed by an earlier bf16-weight call (all flags set) keeps all of them
    primed_state = DelayedScalingStateOnUse(H16_DELAYED, "cpu")
    primed_state._ready = (True, True, True)
    ops.calls.clear()
    fp8_ops.gemm_fp8(x, weight, trans_b=True, config=H16_DELAYED, scaling_state=primed_state)
    assert ops.named("dual")[0][3:] == (True, True) and primed_state._ready == (True, True, True)


def test_the_route_still_refuses_what_it_refused(host_gfx950, monkeypatch):
    ops = _RouteOps(monkeypatch)
    m, n, k = 256, 1024, 512
    weight, _, _ = _weight(n, k, 2)
    x = torch.zeros(m, k, dtype=BF16)
    # the weight is the weight operand only
    with pytest.raises(ValueError, match="only the weight operand"):
        fp8_ops.gemm_fp8(_weight(m, k, 2)[0], weight, trans_b=True, config=H16_DYNAMIC)
    # pre-quantized operands of the other kind
    qt = QuantizedTensor(
        torch.zeros(256, 512, dtype=float8_e4m3),
        torch.ones(1),
        shape=torch.Size((256, 512)),
        orig_dtype=BF16,
        dest_dtype=float8_e4m3,
        granularity=TW,
    )
    with pytest.raises(ValueError, match="pre-quantized operands are not supported"):
        fp8_ops.gemm_fp8(qt, weight, trans_b=True, config=H16_DYNAMIC)
    with pytest.raises(ValueError, match="pre-quantized operands are not supported"):
        fp8_ops.gemm_fp8(x, qt, trans_b=True, config=H16_DYNAMIC)
    # a state of a DYNAMIC config, and none for a DELAYED one
    with pytest.raises(ValueError, match="scaling_state"):
        fp8_ops.gemm_fp8(x, weight, trans_b=True, config=H16_DELAYED)
    with pytest.raises(ValueError, match="scaling_state"):
        fp8_ops.gemm_fp8(
            x,
            weight,
            trans_b=True,
            config=H16_DYNAMIC,
            scaling_state=DelayedScalingStateOnUse(H16_DELAYED, "cpu"),
        )
    # an N or K that is not a multiple of 256 (a weight that gather() would not build is also refused by the route)
    with pytest.raises(ValueError, match="K mismatch"):
        fp8_ops.gemm_fp8(torch.zeros(m, k + 256, dtype=BF16), weight, trans_b=True, config=H16_DYNAMIC)
    # the transposes of the A6W4-style call
    with pytest.raises(ValueError, match="trans_b=True"):
        fp8_ops.gemm_fp8(x, weight, trans_b=False, config=H16_DYNAMIC)
    assert ops.named("dual") == [] and ops.named("gemm") == []  # before any pack


def test_a_config_without_the_mxfp4_backward_does_not_take_the_weight(host_gfx950, monkeypatch):
    """The default tensorwise route has no use for a weight that has no bf16 copy: it raises, it does not guess."""
    _RouteOps(monkeypatch)
    weight, _, _ = _weight(1024, 512, 2)

    def plain_quantize(x, fp8_dtype, granularity):
        # the extension's quantize op stands in for a plain activation; anything else reaches the weight's dispatch
        if type(x) is torch.Tensor:
            return torch.zeros(x.shape, dtype=torch.uint8), torch.ones((), dtype=torch.float32)
        return torch.ops.aten.clone.default(x)

    monkeypatch.setattr(fp8_ops, "quantize_fp8", plain_quantize)
    with pytest.raises(NotImplementedError, match="no bf16 copy"):
        fp8_ops.gemm_fp8(torch.zeros(256, 512, dtype=BF16), weight, trans_b=True, config=Float8QuantConfig())


def test_gemm_fp8_on_the_weight_through_the_fakes(host_gfx950):
    """The function on the real ops' fakes: shapes, dtypes, the backward, the state written (in the fake mode its tensors are fakes too)."""
    m, n, k = 300, 1024, 512
    with FakeTensorMode(allow_non_fake_inputs=True):
        x = torch.zeros(m, k, dtype=BF16, requires_grad=True)
        weight = FP8H16PrequantizedWeight.gather(
            torch.zeros(n * k, dtype=torch.uint8),
            torch.zeros(k, n // 2, dtype=torch.uint8),
            torch.zeros(k, n // 32, dtype=torch.uint8),
            torch.tensor(0.5),
            n,
            k,
            2,
            requires_grad=True,
        )
        out = fp8_ops.gemm_fp8(x, weight, trans_b=True, config=H16_DYNAMIC)
        assert out.shape == (m, n) and out.dtype == BF16
        out.backward(torch.zeros(m, n, dtype=BF16))
        assert x.grad.shape == (m, k) and weight.grad.shape == (n, k)
        state = DelayedScalingStateOnUse(H16_DELAYED, "cpu")
        x2 = torch.zeros(m, k, dtype=BF16, requires_grad=True)
        fp8_ops.gemm_fp8(x2, weight, trans_b=True, config=H16_DELAYED, scaling_state=state).backward(
            torch.zeros(m, n, dtype=BF16)
        )
        assert x2.grad.shape == (m, k) and state._ready == (True, False, True)


def _trace(config, states, calls=2):
    """Trace ``gemm_fp8`` on the weight with ``torch.compile`` and a backend that runs nothing (it returns zeros of the traced shapes): the graphs'
    pack ops, and how many graphs ``calls`` calls compile."""
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.aot_autograd import make_boxed_func

    graphs = []

    def compiler(gm, example_inputs):
        graphs.append(gm)
        out = [node for node in gm.graph.nodes if node.op == "output"][0].args[0]
        metas = [o.meta.get("val") if hasattr(o, "meta") else None for o in out]

        def run(*args):
            return [None if m is None else torch.zeros(m.shape, dtype=m.dtype) for m in metas]

        return make_boxed_func(run)

    _reset_dynamo()
    m, n, k = 300, 1024, 512

    def fn(x, w, state=states):
        return fp8_ops.gemm_fp8(x, w, trans_b=True, config=config, scaling_state=state)

    compiled = torch.compile(
        fn, backend=aot_autograd(fw_compiler=compiler, bw_compiler=compiler), fullgraph=True
    )
    for _ in range(calls):
        x = torch.zeros(m, k, dtype=BF16, requires_grad=True)
        weight, _, _ = _weight(n, k, 2, requires_grad=True)
        compiled(x, weight).backward(torch.zeros(m, n, dtype=BF16))
    ops = [[str(node.target) for node in g.graph.nodes if node.op == "call_function"] for g in graphs]
    _reset_dynamo()
    return [[t.split(".")[1] for t in names if t.startswith("primus_turbo.")] for names in ops]


def test_compile_traces_one_activation_pack_the_plane_forward_and_the_backward(
    host_gfx950, opaque_config_traces
):
    ops = _trace(H16_DYNAMIC, None)
    assert ops == [["quantize_fp8_mxfp4_h16_dual_impl", "gemm_fp8_impl"], ["gemm_mxfp4_h16_bwd_impl"]]


def test_compile_with_a_primed_state_compiles_once_and_does_not_see_a_new_scale(
    host_gfx950, opaque_config_traces
):
    state = DelayedScalingStateOnUse(H16_DELAYED, "cpu")
    state._ready = (True, True, True)  # primed by an earlier call: the flags stay, the graph does not change
    ops = _trace(H16_DELAYED, state, calls=3)
    assert len(ops) == 2, ops  # one forward graph and one backward graph for three calls
    assert ops[0] == ["quantize_fp8_mxfp4_h16_dual_impl", "gemm_fp8_impl"]


# ---------------------------------------------------------------------------------------------------------------------
# hygiene of the new modules
# ---------------------------------------------------------------------------------------------------------------------

_CONTAINER_CALLS = {
    "dict",
    "list",
    "set",
    "defaultdict",
    "OrderedDict",
    "WeakKeyDictionary",
    "WeakValueDictionary",
    "deque",
    "Counter",
}
_NEW_MODULES = (packer_impl, weight_impl)


@pytest.mark.parametrize("module", _NEW_MODULES, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_no_module_global_state_no_environment_variable_no_model_name_no_kernel_import(module):
    """The weight and the packer keep no table of the module (the scale lives in the weight, the amax in the caller's vector), no variable of the
    environment selects a kernel, nothing carries a model name, and no FlyDSL kernel is imported at module level."""
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            pytest.fail(f"line {node.lineno}: global {node.names}")
        if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
            pytest.fail(f"line {node.lineno}: environment access")
        if isinstance(node, ast.Name) and node.id in ("environ", "getenv", "envs", "os"):
            pytest.fail(f"line {node.lineno}: {node.id}")
    for node in tree.body:  # module level only
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            assert not any("flux" in n.lower() or "flydsl" in n.lower() for n in names), (node.lineno, names)
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        value = getattr(node, "value", None)
        if not targets or value is None or any(getattr(t, "id", "") == "__all__" for t in targets):
            continue
        mutable = isinstance(value, (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp))
        if isinstance(value, ast.Call):
            callee = (
                value.func.attr if isinstance(value.func, ast.Attribute) else getattr(value.func, "id", "")
            )
            mutable = mutable or callee in _CONTAINER_CALLS
        assert not mutable, f"line {node.lineno}: module-level mutable state"
    assert [n for n in dir(module) if "flux" in n.lower() and not n.startswith("__")] == []
    assert [n for n in getattr(module, "__all__", ()) if "flux" in n.lower()] == []
    assert getattr(module, "__file__", "") and "flux" not in os.path.basename(module.__file__).lower()


def test_the_export_module_names_what_this_change_adds_and_imports_no_kernel():
    got = _fresh(
        """
        import primus_turbo.pytorch.ops.fp8_prequant as e
        mods = ("primus_turbo.flydsl.quantization.mxfp4_h16_quant_kernel", "primus_turbo.flydsl.gemm.gemm_a6w4_kernel_tuned")
        print(json.dumps({"all": sorted(e.__all__), "same": [getattr(e, n) is not None for n in e.__all__],
                          "loaded": [m for m in mods if m in sys.modules],
                          "ops": [hasattr(torch.ops.primus_turbo, n) for n in
                                  ("quantize_fp8_h16_weight_shard_impl", "gemm_fp8_h16_prequant_w_fwd_impl",
                                   "gemm_mxfp4_h16_bwd_prequant_w_impl")]}))
        """
    )
    assert got["all"] == sorted(
        [
            "FP8H16PrequantizedWeight",
            "FP8H16ShardPacker",
            "fp8_h16_shard_unsupported",
            "fp8_weight_amax",
            "quantize_fp8_h16_weight_shard",
        ]
    )
    assert all(got["same"]) and got["loaded"] == [] and got["ops"] == [True, True, True]


# ---------------------------------------------------------------------------------------------------------------------
# GPU (gfx950): the packers' bytes
# ---------------------------------------------------------------------------------------------------------------------


def _h16():
    from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as h16

    return h16


def _master(n, k, seed=0, scale=0.02, dtype=torch.float32):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32, generator=g) * scale
    w[:: max(1, n // 7), :: max(1, k // 5)] *= 6.0  # a few outliers: the amax is not a typical element
    return w.to(dtype)


def _global_amax(w):
    """``max|bf16(w)|`` of the full weight, one element: not the helper's arithmetic."""
    return w.to(BF16).abs().amax().float().reshape(1)


def _full_pack(w, amax):
    """The pack of the unsharded weight: the packer with one rank (the fused packer for every in-tree shape)."""
    return quantize_fp8_h16_weight_shard(w, amax)


def _ranks(world):
    return sorted({0, world // 2, world - 1})  # first, middle, last


def _equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))


@requires_gfx950
@pytest.mark.parametrize("world", [2, 8, 32])
@pytest.mark.parametrize("n,k", IN_TREE_SHAPES)
def test_gpu_a_shards_packs_are_a_slice_of_the_full_weights_packs(n, k, world):
    if fp8_h16_shard_unsupported(n, k, world) is not None:
        pytest.skip("this weight does not split over these ranks")
    ns = n // world
    w32 = _master(n, k, seed=n + world)
    w = w32.to(BF16)
    amax = _global_amax(w32)
    full_fp8, full_cq, full_cs, full_si = _full_pack(w, amax)
    h16 = _h16()
    fused = h16.fp8_dual_eligible(ns, k)
    assert fused == (ns % 128 == 0)
    for rank in _ranks(world):
        rows = slice(rank * ns, (rank + 1) * ns)
        for shard in (
            w[rows],
            w32[rows],
        ):  # a bf16 shard, and an fp32 master shard that packs as its bf16 rounding
            fp8, cq, cs, si = quantize_fp8_h16_weight_shard(shard, amax)
            assert _equal(fp8, full_fp8[rows]), (rank, "fp8", fused)
            assert _equal(cq, full_cq[:, rank * ns // 2 : (rank + 1) * ns // 2]), (rank, "col_q", fused)
            assert _equal(cs, full_cs[:, rank * ns // 32 : (rank + 1) * ns // 32]), (rank, "col_s", fused)
            assert _equal(si, full_si), (rank, "scale_inv", fused)


@requires_gfx950
def test_gpu_both_packing_paths_are_exercised_and_the_scale_is_the_tensor_division():
    h16 = _h16()
    assert h16.fp8_dual_eligible(1536, 3072) and not h16.fp8_dual_eligible(
        96, 3072
    )  # worlds 2 and 32 of a 3072-row weight
    w = _master(3072, 3072, seed=2).to(BF16)
    amax = _global_amax(w)
    for shard in (w[:96], w[:1536]):
        _, _, _, si = quantize_fp8_h16_weight_shard(shard, amax)
        # the cast's arithmetic: a tensor division, then its reciprocal; not 448 * (1 / amax)
        want = 1.0 / (torch.full_like(amax, 448.0) / amax.clamp(min=1e-12))
        assert si.shape == () and si.dtype == torch.float32 and torch.equal(si, want[0])


@requires_gfx950
@pytest.mark.parametrize("ns", [96, 1536])
def test_gpu_a_shard_of_zeros_with_a_zero_amax(ns):
    k = 3072
    zeros = torch.zeros(ns, k, device="cuda", dtype=BF16)
    amax = torch.zeros(1, device="cuda")
    fp8, cq, cs, si = quantize_fp8_h16_weight_shard(zeros, amax)
    full = quantize_fp8_h16_weight_shard(torch.zeros(3072, k, device="cuda", dtype=BF16), amax)
    assert not fp8.any() and not cq.any()
    assert _equal(si, 1.0 / (torch.full_like(amax, 448.0) / amax.clamp(min=1e-12))[0])
    assert (
        _equal(fp8, full[0][:ns]) and _equal(cq, full[1][:, : ns // 2]) and _equal(cs, full[2][:, : ns // 32])
    )
    # a shard that is zero while the weight is not: the global amax decides the scale, the shard's own zeros are zeros
    w = _master(3072, k, seed=4).to(BF16)
    fp8, cq, cs, si = quantize_fp8_h16_weight_shard(zeros, _global_amax(w))
    assert not fp8.any() and _equal(si, quantize_fp8_h16_weight_shard(w[:ns], _global_amax(w))[3])


@requires_gfx950
@pytest.mark.parametrize("world", [2, 8, 32])
@pytest.mark.parametrize("n,k", [(3072, 3072), (12288, 3072), (3072, 12288)])
def test_gpu_the_column_payload_is_the_a6w4_column_payload_of_the_same_shard(n, k, world):
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_prequant import (
        A6W4ShardPacker,
        mxfp6_a6w4_shard_unsupported,
    )

    if mxfp6_a6w4_shard_unsupported(n, k, world, one_pass_copy_out=True) is not None:
        pytest.skip("not an A6W4 shard")
    ns = n // world
    w = _master(n, k, seed=n + k + world).to(BF16)
    amax = _global_amax(w)
    for rank in _ranks(world):
        shard = w[rank * ns : (rank + 1) * ns].contiguous()
        _, _, a_cq, a_cs = A6W4ShardPacker(n, k, world, BF16, shard.device, one_pass_copy_out=True)(shard)
        _, cq, cs, _ = quantize_fp8_h16_weight_shard(shard, amax)
        assert _equal(cq, a_cq.view(torch.uint8)) and _equal(cs, a_cs.view(torch.uint8)), (
            rank,
            "col payload",
        )


@requires_gfx950
def test_gpu_the_packer_object_is_the_op_and_flat_rows():
    n, k, world = 3072, 3072, 2
    w = _master(n, k, seed=9).to(BF16)
    amax = _global_amax(w)
    packer = FP8H16ShardPacker(n, k, world, BF16, "cuda")
    fp8, cq, cs, si = packer(w[:1536], amax)
    ref = quantize_fp8_h16_weight_shard(w[:1536], amax)
    assert fp8.shape == (1536 * k,) and fp8.dtype == torch.uint8 and _equal(fp8, ref[0].reshape(-1))
    assert _equal(cq, ref[1]) and _equal(cs, ref[2]) and _equal(si, ref[3])
    for bad, message in [(w[:1024], "this packer is for"), (w[:1536].float(), "this packer is for")]:
        with pytest.raises(ValueError, match=message):
            packer(bad, amax)
    with pytest.raises(ValueError, match="fp8_weight_amax"):
        packer(w[:1536])


@requires_gfx950
def test_gpu_the_amax_helper_is_the_native_arithmetic_and_the_abs_max_of_the_bf16_weight():
    ws = [_master(n, k, seed=i) for i, (n, k) in enumerate(IN_TREE_SHAPES[:4])] + [
        torch.zeros(256, 256, device="cuda")
    ]
    shards = [w[: max(32, w.shape[0] // 2)] for w in ws]
    amax = fp8_weight_amax(shards)
    native = torch.stack(torch._foreach_norm(shards, float("inf"))).to(BF16).float()
    assert torch.equal(amax, native)
    assert torch.equal(amax, torch.stack([s.to(BF16).abs().amax().float() for s in shards]))
    assert amax.device == shards[0].device and amax.dtype == torch.float32 and amax[4].item() == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# GPU (gfx950): gemm_fp8 on a gathered weight
# ---------------------------------------------------------------------------------------------------------------------


def _gather_real(w, world, amax):
    """Pack every rank's shard of ``w`` and gather the payloads the way an all-gather leaves them; returns the weight and its buffers."""
    n, k = w.shape
    ns = n // world
    pays, scale_inv = [], None
    for rank in range(world):
        fp8, cq, cs, scale_inv = quantize_fp8_h16_weight_shard(
            w[rank * ns : (rank + 1) * ns].contiguous(), amax
        )
        pays.append((fp8.reshape(-1), cq, cs))
    g = _gathered(pays)
    weight = FP8H16PrequantizedWeight.gather(*g, scale_inv, n, k, world, w.dtype, requires_grad=True)
    return weight, g


def _operands(m, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.float32, generator=g)
    x *= torch.exp(0.5 * torch.randn(m, 1, device="cuda", generator=g))
    gout = 1e-2 * torch.randn(m, n, device="cuda", dtype=torch.float32, generator=g)
    return x.to(BF16), gout.to(BF16)


@requires_gfx950
@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("m,n,k", STEP_GEMMS)
def test_gpu_gemm_fp8_on_a_gathered_weight_is_the_bf16_weights_gemm_fp8_bitwise(m, n, k, world):
    w32 = _master(n, k, seed=m + n + k)
    w = w32.to(BF16)
    amax = _global_amax(w32)
    x, gout = _operands(m, n, k, seed=n)
    xa, wa = x.clone().requires_grad_(), w.clone().requires_grad_()
    out_a = fp8_ops.gemm_fp8(xa, wa, trans_b=True, config=H16_DYNAMIC)
    out_a.backward(gout)
    weight, _ = _gather_real(w, world, amax)
    xb = x.clone().requires_grad_()
    out_b = fp8_ops.gemm_fp8(xb, weight, trans_b=True, config=H16_DYNAMIC)
    out_b.backward(gout)
    assert _equal(out_b, out_a) and _equal(xb.grad, xa.grad) and _equal(weight.grad, wa.grad)


@requires_gfx950
def test_gpu_unaligned_m_and_a_frozen_weight():
    n, k = 3072, 3072
    w = _master(n, k, seed=1).to(BF16)
    weight, _ = _gather_real(w, 2, _global_amax(w))
    x, gout = _operands(300, n, k, seed=2)
    xa = x.clone().requires_grad_()
    out_a = fp8_ops.gemm_fp8(xa, w.clone(), trans_b=True, config=H16_DYNAMIC)
    xb = x.clone().requires_grad_()
    frozen = weight.detach()  # no gradient wanted for the weight
    out_b = fp8_ops.gemm_fp8(xb, frozen, trans_b=True, config=H16_DYNAMIC)
    out_a.backward(gout)
    out_b.backward(gout)
    assert _equal(out_b, out_a) and _equal(xb.grad, xa.grad) and not frozen.requires_grad


@requires_gfx950
def test_gpu_a_delayed_state_over_three_steps_leaves_the_weight_slot_alone():
    m, n, k = 1024, 3072, 3072
    states = [DelayedScalingStateOnUse(H16_DELAYED, "cuda") for _ in range(2)]
    sentinel = torch.tensor(5.0, device="cuda")
    states[1].scale_inv[1].copy_(sentinel)
    flags = states[1]._ready
    for step in range(3):
        w32 = _master(n, k, seed=20 + step, scale=0.02 * (1 + 0.5 * step))
        w = w32.to(BF16)
        x, gout = _operands(m, n, k, seed=30 + step)
        x = x * (1.0 + 0.3 * step)
        outs = []
        for state, route in ((states[0], "bf16"), (states[1], "gathered")):
            xi = x.clone().requires_grad_()
            wi = w.clone().requires_grad_() if route == "bf16" else _gather_real(w, 2, _global_amax(w32))[0]
            out = fp8_ops.gemm_fp8(xi, wi, trans_b=True, config=H16_DELAYED, scaling_state=state)
            out.backward(gout)
            outs.append((out, xi.grad, wi.grad))
        # the activation's delayed scale is the same on both routes, the weight's slot is not read and not written
        assert torch.equal(states[0].scale_inv[0], states[1].scale_inv[0]), step
        assert torch.equal(states[1].scale_inv[1], sentinel) and states[1]._ready[1] == flags[1]
        assert states[1]._ready[0] and not states[1].ready
        # the gradients read the column packs and the activation only: bitwise; the output reads the weight's FP8 scale (current amax against the
        # delayed one of the bf16 route), so it is close and not necessarily equal
        assert _equal(outs[1][1], outs[0][1]) and _equal(outs[1][2], outs[0][2]), step
        cos = torch.nn.functional.cosine_similarity(
            outs[1][0].float().flatten(), outs[0][0].float().flatten(), dim=0
        )
        assert cos.item() > 0.999, (step, cos.item())
    assert states[1].scale_inv[0].item() == states[0].scale_inv[0].item()


@requires_gfx950
def test_gpu_a_re_filled_weight_with_a_new_scale_is_the_new_weight_and_a_missing_refill_is_visible():
    """What FSDP2's ``out=`` gather does: the buffers are the same and re-filled, the scale is new. ``refill`` makes the held weight (and its views)
    the new weight; without it the old scale applies to the new bytes (the control that the other checks see)."""
    n, k, world = 3072, 3072, 2
    x, gout = _operands(1024, n, k, seed=3)
    w1, w2 = _master(n, k, seed=5, scale=0.02), _master(n, k, seed=6, scale=0.05)
    a1, a2 = _global_amax(w1), _global_amax(w2)
    held, g = _gather_real(w1.to(BF16), world, a1)
    view = held.detach()
    # a second step: the new payload bytes into the same buffers
    pays = [
        quantize_fp8_h16_weight_shard(w2.to(BF16)[r * 1536 : (r + 1) * 1536].contiguous(), a2)
        for r in range(world)
    ]
    g[0].copy_(torch.cat([p[0].reshape(-1) for p in pays]))
    g[1].copy_(torch.cat([p[1] for p in pays], dim=1))
    g[2].copy_(torch.cat([p[2] for p in pays], dim=1))
    new_scale = pays[0][3]
    fresh = FP8H16PrequantizedWeight.gather(*g, new_scale, n, k, world, BF16)

    def run(weight):
        return fp8_ops.gemm_fp8(x.clone(), weight, trans_b=True, config=H16_DYNAMIC)

    stale = run(view)
    assert not torch.equal(stale, run(fresh))  # the first step's scale on the second step's bytes
    held.refill(new_scale)
    assert _equal(run(held), run(fresh)) and _equal(run(view), run(fresh))


@requires_gfx950
def test_gpu_the_ops_refuse_a_plain_weight():
    x = torch.zeros(256, 256, device="cuda", dtype=torch.uint8).view(float8_e4m3)
    with pytest.raises(NotImplementedError, match="only defined for an FP8H16PrequantizedWeight"):
        torch.ops.primus_turbo.gemm_fp8_h16_prequant_w_fwd_impl(
            x, torch.ones((), device="cuda"), torch.zeros(256, 256, device="cuda", dtype=BF16), 3
        )
    with pytest.raises(NotImplementedError, match="only defined for an FP8H16PrequantizedWeight"):
        torch.ops.primus_turbo.gemm_mxfp4_h16_bwd_prequant_w_impl(
            torch.zeros(256, 256, device="cuda", dtype=BF16),
            torch.zeros(256, 256, device="cuda", dtype=BF16),
            torch.zeros(256, 128, device="cuda", dtype=torch.uint8),
            torch.zeros(256, 8, device="cuda", dtype=torch.uint8),
        )


@requires_gfx950
def test_gpu_compiled_equals_eager_and_a_new_scale_is_not_a_recompile():
    from torch._dynamo.testing import CompileCounterWithBackend

    n, k, world, m = 3072, 3072, 2, 1024
    _reset_dynamo()
    states = [DelayedScalingStateOnUse(H16_DELAYED, "cuda") for _ in range(2)]
    w0 = _master(n, k, seed=1).to(BF16)
    for (
        state
    ) in states:  # primed by an eager call on a bf16 weight (all flags set): the flags do not move again
        with torch.no_grad():
            fp8_ops.gemm_fp8(
                _operands(m, n, k, seed=0)[0], w0, trans_b=True, config=H16_DELAYED, scaling_state=state
            )
        assert state._ready == (True, True, True)
    weight, g = _gather_real(w0, world, _global_amax(w0))
    counter = CompileCounterWithBackend("inductor")

    def fwd(x, w, state):
        return fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=state)

    compiled = torch.compile(fwd, backend=counter, fullgraph=True)
    frames = None
    for step in range(3):
        w32 = _master(n, k, seed=10 + step, scale=0.02 * (1 + 0.4 * step))
        w = w32.to(BF16)
        amax = _global_amax(w32)
        pays = [
            quantize_fp8_h16_weight_shard(w[r * 1536 : (r + 1) * 1536].contiguous(), amax)
            for r in range(world)
        ]
        g[0].copy_(torch.cat([p[0].reshape(-1) for p in pays]))
        g[1].copy_(torch.cat([p[1] for p in pays], dim=1))
        g[2].copy_(torch.cat([p[2] for p in pays], dim=1))
        weight.refill(pays[0][3])
        x, gout = _operands(m, n, k, seed=40 + step)
        results = []
        for fn, state in ((fwd, states[0]), (compiled, states[1])):
            xi = x.clone().requires_grad_()
            out = fn(xi, weight.detach().requires_grad_(), state)
            out.backward(gout)
            results.append((out, xi.grad))
        assert _equal(results[1][0], results[0][0]) and _equal(results[1][1], results[0][1]), step
        assert torch.equal(states[0].scale_inv[0], states[1].scale_inv[0])
        if frames is None:
            frames = counter.frame_count
            assert frames >= 1
    assert counter.frame_count == frames  # a new scale and new bytes in the same buffers are not a recompile
    _reset_dynamo()


# ---------------------------------------------------------------------------------------------------------------------
# GPU (gfx950): real FSDP2 and HSDP; a weight whose gather payloads change from the A6W4 packs to these (the FP8 switch)
# ---------------------------------------------------------------------------------------------------------------------
#
# The model: wrap units of two linears whose weight is a framework's dual-mode shard weight (a tensor subclass; ``fsdp_pre_all_gather`` reads the module's
# ``_mode``, and in FP8 mode the module's ``_amax``, the weight's global amax the caller refreshed after the optimizer step). Steps 0 and 1 gather
# the A6W4 packs (the dim-1 records as ``AllGatherInput``) with the one-pass copy-out installed; then the mode changes, ``reset_fsdp2_gather_layout``
# makes FSDP2 build the new layout, the amax is refreshed, and steps 2 to 4 gather these packs. The masters move every step (their scale and values),
# so the global amax of every weight is different at every step. FSDP2 calls ``fsdp_post_all_gather(out=...)`` on every gather after the first of a
# weight: the buffers are the same, re-filled, and the scale of the step is a new value, which ``refill`` has to write.

M_TOKENS = 1024
WIDTH, HIDDEN = 1024, 2048
N_BLOCKS = 2
STEPS, SWITCH_AT = 5, 2

#: the ops that keep the wrapper (FSDP2 builds the sharded parameter and its flat storage from the full one with them)
_KEEP_WRAPPER = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.copy_.default,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten._pin_memory.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.clone.default,
}


class DualShardWeight(torch.Tensor):
    """The sharded weight of one linear. FSDP2 all-gathers its A6W4 packs or its FP8 packs, as the module's ``_mode`` says."""

    __torch_function__ = torch._C._disabled_torch_function_impl
    #: what the hooks saw, per process
    stats = collections.Counter()
    #: the control: a ``fsdp_post_all_gather(out=...)`` that leaves out the ``refill``
    skip_refill = False

    @staticmethod
    def __new__(cls, tensor):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            requires_grad=tensor.requires_grad,
        )

    def __init__(self, tensor):
        self._tensor = tensor
        self._a6w4_packer = None
        self._fp8_packer = None

    @classmethod
    def __torch_dispatch__(cls, func, types_, args, kwargs=None):
        if func == torch.ops.aten.detach.default:
            return cls(args[0]._tensor)
        args, kwargs = pytree.tree_map_only(cls, lambda t: t._tensor, (args, kwargs or {}))
        out = func(*args, **kwargs)
        return pytree.tree_map_only(torch.Tensor, cls, out) if func in _KEEP_WRAPPER else out

    def __tensor_flatten__(self):
        return ["_tensor"], None

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, ctx, outer_size, outer_stride):
        return cls(inner_tensors["_tensor"])

    def __repr__(self):
        return f"DualShardWeight({self._tensor!r})"

    def fsdp_pre_all_gather(self, mesh, outer_size, outer_stride, module, mp_policy):
        from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_prequant import (
            A6W4ShardPacker,
        )

        n, k = outer_size
        world = mesh.size()
        if module._mode == "a6w4":
            if self._a6w4_packer is None or self._a6w4_packer.world != world:
                self._a6w4_packer = A6W4ShardPacker(
                    n, k, world, self._tensor.dtype, self._tensor.device, one_pass_copy_out=True
                )
            row_q, row_s, col_q, col_s = self._a6w4_packer(self._tensor)
            return [row_q, row_s, AllGatherInput(col_q, dim=1), AllGatherInput(col_s, dim=1)], (
                "a6w4",
                n,
                k,
                world,
            )
        if self._fp8_packer is None or self._fp8_packer.world != world:
            self._fp8_packer = FP8H16ShardPacker(n, k, world, self._tensor.dtype, self._tensor.device)
        # the amax is the caller's: refreshed after the optimizer step, before the forward (a hook cannot run the reduction)
        fp8, col_q, col_s, scale_inv = self._fp8_packer(self._tensor, module._amax)
        return [fp8, AllGatherInput(col_q, dim=1), AllGatherInput(col_s, dim=1)], (
            "fp8",
            n,
            k,
            world,
            scale_inv,
        )

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        from primus_turbo.pytorch.kernels.gemm.gemm_fp6_a6w4_prequant_impl import (
            MXFP6A6W4PrequantizedWeight,
        )

        stats = type(self).stats
        if metadata[0] == "a6w4":
            _, n, k, world = metadata
            if out is not None:
                out.refill(all_gather_outputs[2], all_gather_outputs[3])
                return None
            weight = MXFP6A6W4PrequantizedWeight.gather(
                *all_gather_outputs, n, k, world, param_dtype, col_layout="k_major"
            )
            return weight, tuple(weight.owned_buffers)
        _, n, k, world, scale_inv = metadata
        fp8, col_q, col_s = all_gather_outputs
        stats["fp8_post"] += 1
        if (n, k) == (HIDDEN, WIDTH):  # one weight of each block: the number of gathers of the groups
            stats["fp8_gathers_up"] += 1
        if (
            out is not None
        ):  # FSDP2 allocated the gathered buffers again: the planes are re-filled in place, the scale is new
            stats["fp8_post_out"] += 1
            if not type(self).skip_refill:
                out.refill(scale_inv)
            return None
        weight = FP8H16PrequantizedWeight.gather(fp8, col_q, col_s, scale_inv, n, k, world, param_dtype)
        return weight, tuple(weight.owned_buffers)


def _scenario_master(n, k, step, salt):
    """The fp32 master of a weight at a step: deterministic, a different draw and scale at every step (so the global amax changes)."""
    g = torch.Generator().manual_seed(1000 * salt + 17 * step + n + k)
    return (torch.randn(n, k, generator=g) * (0.02 * (1.0 + 0.07 * step))).cuda()


def _data(step):
    g = torch.Generator(device="cuda").manual_seed(100 + step)
    return torch.randn(M_TOKENS, WIDTH, device="cuda", generator=g).to(BF16)


class Linear(nn.Module):
    def __init__(self, n_in, n_out, salt, bias):
        super().__init__()
        self.n_in, self.n_out, self._salt = n_in, n_out, salt
        self.weight = nn.Parameter(_scenario_master(n_out, n_in, 0, salt))
        self.bias = nn.Parameter(torch.randn(n_out).cuda() * 0.05) if bias else None
        self._mode = "a6w4"
        self._state = DelayedScalingStateOnUse(H16_DELAYED, "cuda")
        self._amax = None

    def forward(self, x):
        if self._mode == "a6w4":
            from primus_turbo.pytorch.ops import gemm_fp6

            out = gemm_fp6(x, self.weight, trans_a=False, trans_b=True, config=A6W4)
        else:
            out = fp8_ops.gemm_fp8(
                x, self.weight, trans_b=True, config=H16_DELAYED, scaling_state=self._state
            )
        return out if self.bias is None else out + self.bias


class Block(nn.Module):
    def __init__(self, index):
        super().__init__()
        # the bias is a bf16 piece of the unit's gather next to the uint8 payloads (a mixed-dtype group, as in the in-tree units); only the up
        # projection has one, so that no elementwise chain of the block rounds twice in eager and once when compiled
        self.up = Linear(WIDTH, HIDDEN, 2 * index + 1, bias=True)
        self.down = Linear(HIDDEN, WIDTH, 2 * index + 2, bias=False)

    def forward(self, x):
        return x + self.down(torch.relu(self.up(x)))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(i) for i in range(N_BLOCKS)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def _linears(net):
    return [
        (f"blocks.{i}.{name}", getattr(block, name))
        for i, block in enumerate(net.blocks)
        for name in ("up", "down")
    ]


def _build(shard):
    torch.manual_seed(0)
    net = Net()
    if shard:
        for _, lin in _linears(net):
            lin.weight = nn.Parameter(DualShardWeight(lin.weight.detach()))
    return net


def _prime(lin):
    """A throwaway eager FP8 call on a bf16 weight: it sets every ready flag of the delayed state, so that the switch is the only recompile."""
    g = torch.Generator(device="cuda").manual_seed(5 + lin._salt)
    x = torch.randn(256, lin.n_in, device="cuda", generator=g).to(BF16)
    w = _scenario_master(lin.n_out, lin.n_in, 0, lin._salt).to(BF16)
    with torch.no_grad():
        fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16_DELAYED, scaling_state=lin._state)
    assert lin._state._ready == (True, True, True)


def _compare(a, b):
    return bool(torch.equal(a.float(), b.float()))


def run_switch(mesh, shard_group, reshard, compiled, *, skip_refill=False):
    """Train ``STEPS`` steps of the model on FSDP2 (or HSDP) next to an unsharded reference; return what the checks compare."""
    import torch.distributed as dist
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    from primus_turbo.pytorch.dist import reset_fsdp2_gather_layout
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_a6w4_copy_out import (
        install_a6w4_copy_out,
    )

    DualShardWeight.stats.clear()
    DualShardWeight.skip_refill = skip_refill
    degree, shard_rank = dist.get_world_size(shard_group), dist.get_rank(shard_group)
    net, ref = _build(True), _build(False)
    mp = MixedPrecisionPolicy(param_dtype=BF16, reduce_dtype=BF16)
    for block in net.blocks:
        fully_shard(block, mesh=mesh, reshard_after_forward=reshard, mp_policy=mp)
    fully_shard(net, mesh=mesh, reshard_after_forward=reshard, mp_policy=mp)
    report = install_a6w4_copy_out(net, lambda w: isinstance(w, DualShardWeight))
    copy_out = report.copy_out
    if compiled:
        _reset_dynamo()
        torch._dynamo.utils.counters.clear()
        for block in net.blocks:
            block.compile(backend="inductor", fullgraph=True, dynamic=False)
    rec = {
        "report": report,
        "copy_out": copy_out,
        "steps": [],
        "graphs": [],
        "amax": [],
        "reshard": reshard,
        "compiled": compiled,
    }
    ref_linears = dict(_linears(ref))
    for step in range(STEPS):
        fp8 = step >= SWITCH_AT
        # the optimizer's update: every master moves (a new draw and scale), the shards in place
        with torch.no_grad():
            for name, lin in _linears(net):
                ns = lin.n_out // degree
                full = _scenario_master(lin.n_out, lin.n_in, step, lin._salt)
                lin.weight.to_local()._tensor.copy_(full[shard_rank * ns : (shard_rank + 1) * ns])
            for name, lin in ref_linears.items():
                lin.weight.copy_(_scenario_master(lin.n_out, lin.n_in, step, lin._salt))
        if step == SWITCH_AT:
            rec["calls_at_switch"] = copy_out.calls
            for lins in (_linears(net), list(ref_linears.items())):
                for _, lin in lins:
                    lin._mode = "fp8"
                    _prime(lin)
            rec["reset_count"] = reset_fsdp2_gather_layout(
                net, lambda module, name: isinstance(module, Linear) and name == "weight"
            )
        want_pack = {}
        if fp8:
            # the amax refresh: one fused norm and one all-reduce for every weight, after the update and before the forward
            amax = fp8_weight_amax([lin.weight.to_local()._tensor for _, lin in _linears(net)], shard_group)
            expected = torch.stack(
                [
                    _scenario_master(lin.n_out, lin.n_in, step, lin._salt).to(BF16).abs().amax().float()
                    for _, lin in _linears(net)
                ]
            )
            rec.setdefault("amax_is_the_full_weights", []).append(bool(torch.equal(amax, expected)))
            rec["amax"].append(amax.clone())
            for i, (_, lin) in enumerate(_linears(net)):
                lin._amax = amax[i : i + 1]
            for i, (name, lin) in enumerate(_linears(net)):
                full = _scenario_master(lin.n_out, lin.n_in, step, lin._salt).to(BF16)
                want_pack[name] = quantize_fp8_h16_weight_shard(full, amax[i : i + 1])
        # the gathered bytes, through an explicit unshard: the all-gather itself, before any compute
        per_weight = {}
        if fp8:
            for bi, block in enumerate(net.blocks):
                block.unshard()
                for which in ("up", "down"):
                    w = getattr(block, which).weight
                    name = f"blocks.{bi}.{which}"
                    fp8_rows, col_q, col_s, scale_inv = want_pack[name]
                    per_weight[name] = {
                        "class": isinstance(w, FP8H16PrequantizedWeight),
                        "fp8": isinstance(w, FP8H16PrequantizedWeight) and _equal(w._fp8, fp8_rows),
                        "col_q": isinstance(w, FP8H16PrequantizedWeight) and _equal(w._col_q, col_q),
                        "col_s": isinstance(w, FP8H16PrequantizedWeight) and _equal(w._col_s, col_s),
                        "scale_inv": isinstance(w, FP8H16PrequantizedWeight)
                        and _equal(w._scale_inv, scale_inv),
                    }
                block.reshard()
        x = _data(step)
        net.zero_grad(set_to_none=True)
        no_recompile = compiled and step not in (0, SWITCH_AT)
        with torch._dynamo.config.patch(error_on_recompile=no_recompile):
            out = net(x)
            out.float().pow(2).mean().backward()
        grads = {n: p.grad.full_tensor().clone() for n, p in net.named_parameters() if p.grad is not None}
        # the unsharded reference: the full weights' packs (these steps) or the bf16 weights (A6W4 steps), the same model
        ref_params = {n: p for n, p in ref.named_parameters()}
        ref.zero_grad(set_to_none=True)
        if fp8:
            weights = {}
            for name, lin in ref_linears.items():
                fp8_rows, col_q, col_s, scale_inv = want_pack[name]
                weights[name + ".weight"] = FP8H16PrequantizedWeight.gather(
                    fp8_rows.reshape(-1),
                    col_q,
                    col_s,
                    scale_inv,
                    lin.n_out,
                    lin.n_in,
                    1,
                    BF16,
                    requires_grad=True,
                )
            params = {n: v.to(BF16) for n, v in ref_params.items() if n not in weights}
            params.update(weights)
        else:
            params = {n: v.to(BF16) for n, v in ref_params.items()}
        out_ref = torch.func.functional_call(ref, params, (x,))
        out_ref.float().pow(2).mean().backward()
        ref_grads = (
            {n: (params[n].grad if n in weights else ref_params[n].grad) for n in ref_params}
            if fp8
            else {n: p.grad for n, p in ref_params.items()}
        )
        mismatched = [n for n, g in grads.items() if not _compare(g, ref_grads[n])]
        rec["steps"].append(
            {
                "step": step,
                "mode": "fp8" if fp8 else "a6w4",
                "bytes": per_weight,
                "out_equal": _compare(out, out_ref),
                "grads_unequal": mismatched,
                "out": out.detach().clone(),
                "grads": grads,
            }
        )
        if compiled:
            rec["graphs"].append(torch._dynamo.utils.counters["stats"]["unique_graphs"])
    torch.cuda.synchronize()
    rec["stats"] = dict(DualShardWeight.stats)
    rec["calls"] = copy_out.calls
    rec["fallback_calls"], rec["last_fallback"] = copy_out.fallback_calls, copy_out.last_fallback
    rec["layouts_checked"], rec["layouts_distrusted"] = copy_out.layouts_checked, copy_out.layouts_distrusted
    DualShardWeight.skip_refill = False
    del net, ref
    torch.cuda.empty_cache()
    return rec


def check_switch(rec, *, replicate_group=None):
    """The assertions of one run (module comment)."""
    reshard, compiled = rec["reshard"], rec["compiled"]
    fp8_steps = [s for s in rec["steps"] if s["mode"] == "fp8"]
    assert len(fp8_steps) == STEPS - SWITCH_AT >= 3
    # the gathered bytes of every weight, scale_inv included, are the unsharded weight's pack with this step's global amax
    for s in fp8_steps:
        assert set(s["bytes"]) == {f"blocks.{i}.{w}" for i in range(N_BLOCKS) for w in ("up", "down")}
        for name, ok in s["bytes"].items():
            assert all(ok.values()), (s["step"], name, ok)
    assert all(rec["amax_is_the_full_weights"]) and len(rec["amax_is_the_full_weights"]) == len(fp8_steps)
    # the amax changed at every step after the switch (a weight that never moved would hide a stale scale)
    history = rec["amax"]
    assert len(history) >= 3 and all(not torch.equal(a, b) for a, b in zip(history[:-1], history[1:]))
    # the forward and the gradients are the unsharded model's, bitwise (a compiled bias gradient is a reduction: close)
    for s in rec["steps"]:
        assert s["out_equal"], (s["step"], s["mode"], "forward")
        unequal = s["grads_unequal"]
        if compiled:
            unequal = [n for n in unequal if not n.endswith("bias")]
        assert not unequal, (s["step"], s["mode"], unequal[:4])
    assert rec["reset_count"] == 2 * N_BLOCKS
    # the one-pass copy-out ran on every gather, took its fast path every time, and its self-check found no difference
    report, copy_out = rec["report"], rec["copy_out"]
    assert report.groups == report.hooked == N_BLOCKS, report
    grown = rec["calls"] - rec["calls_at_switch"]
    per_step = 1 + (
        2 if reshard else 1
    )  # the explicit unshard, the forward's gather, the backward's regather with reshard_after_forward
    assert grown == rec["stats"]["fp8_gathers_up"] == N_BLOCKS * (STEPS - SWITCH_AT) * per_step, (
        grown,
        rec["stats"],
    )
    assert rec["fallback_calls"] == 0, rec["last_fallback"]
    assert rec["layouts_checked"] >= 1 and rec["layouts_distrusted"] == 0
    # FSDP2 re-filled the buffers of the first gather of every weight: the planes in place and the scale by ``refill``
    posts, outs = rec["stats"]["fp8_post"], rec["stats"]["fp8_post_out"]
    assert outs > 0 and posts - outs == 2 * N_BLOCKS, rec["stats"]
    if (
        compiled
    ):  # one recompile per block at the switch, none after it (the warm-up compiled the A6W4 graphs)
        graphs = rec["graphs"]
        assert graphs[0] >= 1 and graphs[1] == graphs[0], graphs  # (blocks of one class may share a graph)
        assert 1 <= graphs[SWITCH_AT] - graphs[SWITCH_AT - 1] <= N_BLOCKS, graphs
        assert all(g == graphs[SWITCH_AT] for g in graphs[SWITCH_AT:]), graphs
    if replicate_group is not None:  # HSDP: the replicas agree
        import torch.distributed as dist

        world = dist.get_world_size(replicate_group)
        tensors = [s["out"] for s in rec["steps"]] + [
            g[n] for s in rec["steps"] for g in [s["grads"]] for n in sorted(g)
        ]
        for t in tensors:
            t = t.contiguous()
            gathered = [torch.empty_like(t) for _ in range(world)]
            dist.all_gather(gathered, t, group=replicate_group)
            assert all(torch.equal(t, other) for other in gathered), "the replicas disagree"
    del copy_out


def check_control(rec):
    """The run that leaves out ``refill``: the same checks see the stale scale, from the second step after the switch on."""
    fp8_steps = [s for s in rec["steps"] if s["mode"] == "fp8"]
    first, later = fp8_steps[0], fp8_steps[1:]
    assert all(all(ok.values()) for ok in first["bytes"].values()), (
        "the first FP8 gather builds the weight with its scale"
    )
    stale = [(s["step"], n) for s in later for n, ok in s["bytes"].items() if not ok["scale_inv"]]
    assert stale, "a gather that never refills the scale was not seen"
    assert all(ok["fp8"] and ok["col_q"] and ok["col_s"] for s in fp8_steps for ok in s["bytes"].values()), (
        "only the scale is stale"
    )
    assert not all(s["out_equal"] for s in later), "the stale scale did not change the forward"
    return stale


def _worker(rank, world, port, mesh_shape, compiled, reshards, control):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    try:
        replicate_group = None
        if len(mesh_shape) == 1:
            mesh = init_device_mesh("cuda", mesh_shape)
            shard_group = mesh.get_group()
        else:
            mesh = init_device_mesh("cuda", mesh_shape, mesh_dim_names=("replicate", "shard"))
            shard_group, replicate_group = mesh["shard"].get_group(), mesh["replicate"].get_group()
        for reshard in reshards:
            rec = run_switch(mesh, shard_group, reshard, compiled)
            check_switch(rec, replicate_group=replicate_group)
            if rank == 0:
                steps = rec["steps"]
                print(
                    f"FP8_SWITCH_CASE mesh={mesh_shape} compiled={compiled} reshard={reshard} steps={len(steps)} "
                    f"amax_changes={len(rec['amax'])} copy_out_calls={rec['calls']} fallbacks={rec['fallback_calls']} "
                    f"distrusted={rec['layouts_distrusted']} refills={rec['stats']['fp8_post_out']} graphs={rec['graphs']} "
                    f"replicas={'agree' if replicate_group is not None else 'none'}",
                    flush=True,
                )
            del rec
        if control:
            rec = run_switch(mesh, shard_group, reshards[0], compiled, skip_refill=True)
            stale = check_control(rec)
            if rank == 0:
                print(f"FP8_SWITCH_CONTROL reshard={reshards[0]} stale_scale_seen_at={stale[:2]}", flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _spawn(world, mesh_shape, compiled, reshards, control=False):
    import torch.multiprocessing as mp

    mp.spawn(
        _worker, args=(world, _free_port(), mesh_shape, compiled, reshards, control), nprocs=world, join=True
    )


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_fsdp2_switches_from_the_a6w4_packs_to_the_fp8_packs():
    _spawn(2, (2,), False, [True, False], control=True)


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_gpu_two_rank_fsdp2_compiled_blocks_recompile_once_at_the_switch():
    _spawn(2, (2,), True, [True, False])


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="needs four GPUs")
def test_gpu_hsdp_2x2_switches_from_the_a6w4_packs_to_the_fp8_packs():
    """Mesh 2 replicate x 2 shard: the weight sees the shard mesh (2 ranks), the amax is reduced over the shard group, the replicas agree."""
    _spawn(4, (2, 2), False, [True, False])


@requires_gfx950
@needs_fsdp2_records
@pytest.mark.multigpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="needs four GPUs")
def test_gpu_hsdp_2x2_compiled_blocks_recompile_once_at_the_switch():
    _spawn(4, (2, 2), True, [True, False])
