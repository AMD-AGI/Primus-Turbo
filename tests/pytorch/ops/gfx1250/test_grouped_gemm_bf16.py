###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The bf16 grouped GEMM's FlyDSL backend on gfx1250, through the backend registry and ``grouped_gemm``: which calls
it takes, which Kernel Cell runs them, and the wgrad fused into a weight's ``main_grad``. The kernels themselves are
tested in the Cells, ``primus_turbo/kernels/grouped_gemm/gfx1250/bf16_*/tests``.

The fused wgrad is what Megatron's ``gradient_accumulation_fusion`` asks for: ``main_grad[g] += dy[rows_g].T @
x[rows_g]``, instead of a bf16 dW and a separate ``main_grad.add_``. The shapes and routing are those of a Muse Spark
expert layer as one GPU of the EP4 run sees it: 64 local experts, top-8 routing of a 4096-token micro-batch, fc1
``[64, 8192, 4096]`` (gate and up of a 4096 FFN over the 4096 latent) and fc2 ``[64, 4096, 4096]``, two micro-batches
accumulated into the same ``main_grad``, with the backend pinned and ``fuse_bgrad_accum_pattern="megatron"``, as
Primus does. A bf16 ``main_grad`` (Kimi K3.1 Pro keeps its main_grads in bf16) gets the old ``out`` added to the fp32
accumulators and the sum rounded once, as MegaMoE's wgrad does.
"""

import pytest
import torch
import torch.nn.functional as F

import primus_turbo.pytorch as pt
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.utils import is_gfx1250

pytest.importorskip("flydsl", reason="the FlyDSL gfx1250 grouped GEMM lives behind flydsl")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()), reason="needs a gfx1250 (MI455X) GPU"
)

# Muse Spark expert layer, one GPU of the EP4 run
NUM_EXPERTS = 64
TOPK = 8
TOKENS = 4096  # sequence 4096, micro-batch 1
LATENT = 4096  # expert input width
FFN = 4096
MICRO_BATCHES = 2

# One bf16 rounding of a sum: at most half an ulp, 2^-8 of the value (so of the expert's largest), plus the fp32
# accumulation error of the sum and of its reference.
ONE_ROUNDING = 2**-8 + 1e-4


def _routing(seed, num_experts=NUM_EXPERTS, tokens=TOKENS, topk=TOPK):
    """Rows per expert of a softmax top-k router over N(0, 1) logits, after the token permute."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(tokens, num_experts, device="cuda", generator=g)
    experts = logits.softmax(-1).topk(topk, dim=-1).indices
    lens = torch.bincount(experts.flatten(), minlength=num_experts).to(torch.int64)
    offs = torch.zeros(num_experts + 1, dtype=torch.int64, device="cuda")
    offs[1:] = lens.cumsum(0)
    return lens, offs


def _fp32_wgrad(dy, x, offs):
    """``out[g] = dy[rows_g].T @ x[rows_g]`` in fp32."""
    o = offs.tolist()
    out = torch.zeros(len(o) - 1, dy.shape[1], x.shape[1], dtype=torch.float32, device="cuda")
    for e in range(len(o) - 1):
        if o[e + 1] > o[e]:
            out[e] = dy[o[e] : o[e + 1]].float().T @ x[o[e] : o[e + 1]].float()
    return out


def _max_rel_err(got, expected):
    scale = expected.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1.0)
    return ((got - expected).abs() / scale).max().item()


@pytest.fixture
def flydsl_grouped_gemm():
    """Pin the bf16 grouped GEMM to FlyDSL, as Primus's ``turbo_grouped_gemm_backend: bf16:flydsl`` does."""
    saved = GlobalBackendManager._grouped_gemm_backend
    GlobalBackendManager.set_grouped_gemm_backend(BackendType.FLYDSL, PrecisionType.BF16_FP16_FP32)
    yield
    GlobalBackendManager._grouped_gemm_backend = saved


def _expert_mlp_step(w1, w2, seed, fuse):
    """One micro-batch of the expert MLP, forward and backward. Returns what the fp32 reference needs."""
    g = torch.Generator(device="cuda").manual_seed(1000 + seed)
    lens, offs = _routing(seed)
    m = int(offs[-1])
    x = torch.randn(m, LATENT, device="cuda", generator=g).to(torch.bfloat16).requires_grad_()
    dy = torch.randn(m, LATENT, device="cuda", generator=g).to(torch.bfloat16)
    pattern = "megatron" if fuse else None
    h = pt.ops.grouped_gemm(x, w1, lens, offs, trans_b=True, fuse_bgrad_accum_pattern=pattern)
    h.retain_grad()
    gate, up = h.chunk(2, dim=-1)
    act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    act.retain_grad()
    y = pt.ops.grouped_gemm(act, w2, lens, offs, trans_b=True, fuse_bgrad_accum_pattern=pattern)
    y.backward(dy)
    return x.detach(), h.grad, act.detach(), act.grad, dy, offs


def _expert_weights(main_grad_dtype=torch.float32):
    g = torch.Generator(device="cuda").manual_seed(7)
    w1 = (torch.randn(NUM_EXPERTS, 2 * FFN, LATENT, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(NUM_EXPERTS, LATENT, FFN, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    ws = []
    for w in (w1, w2):
        w = torch.nn.Parameter(w)
        w.main_grad = torch.zeros(w.shape, dtype=main_grad_dtype, device="cuda")
        w.grad_added_to_main_grad = False
        ws.append(w)
    return ws


def test_muse_spark_expert_wgrads_into_main_grad(flydsl_grouped_gemm):
    """Two micro-batches of fc1 / fc2 through ``grouped_gemm`` with the wgrad fused into fp32 main_grad,
    against an fp32 reference of the same gradients and against today's bf16 dW + ``main_grad.add_``."""
    w1, w2 = _expert_weights()
    sep1, sep2 = _expert_weights()  # the same values: same seed
    ref1 = torch.zeros_like(w1.main_grad)
    ref2 = torch.zeros_like(w2.main_grad)
    for mb in range(MICRO_BATCHES):
        x, dh, act, dact, dy, offs = _expert_mlp_step(w1, w2, mb, fuse=True)
        assert w1.grad_added_to_main_grad and w2.grad_added_to_main_grad
        ref1 += _fp32_wgrad(dh, x, offs)
        ref2 += _fp32_wgrad(dy, act, offs)
        # today's path: the wgrad returns a bf16 dW and Megatron's hook adds it into main_grad
        _expert_mlp_step(sep1, sep2, mb, fuse=False)
        for w in (sep1, sep2):
            w.main_grad.add_(w.grad)
            w.grad = None
    for got, sep, ref in ((w1.main_grad, sep1.main_grad, ref1), (w2.main_grad, sep2.main_grad, ref2)):
        # the dgrads that feed the wgrads are identical in both runs, so the reference is exact for both
        assert _max_rel_err(got, ref) < 1e-5
        assert (got - ref).abs().sum() <= (sep - ref).abs().sum()
        assert _max_rel_err(sep, ref) < 2**-7


def test_muse_spark_expert_wgrads_into_bf16_main_grad(flydsl_grouped_gemm):
    """The same two micro-batches into a bf16 main_grad: each fused wgrad rounds the sum once, so main_grad ends up
    within a bf16 rounding per micro-batch of the fp32 reference, and at least as close to it as today's bf16 dW +
    ``main_grad.add_``, which rounds twice per micro-batch."""
    w1, w2 = _expert_weights(torch.bfloat16)
    sep1, sep2 = _expert_weights(torch.bfloat16)
    ref1 = torch.zeros(w1.shape, dtype=torch.float32, device="cuda")
    ref2 = torch.zeros(w2.shape, dtype=torch.float32, device="cuda")
    for mb in range(MICRO_BATCHES):
        x, dh, act, dact, dy, offs = _expert_mlp_step(w1, w2, mb, fuse=True)
        assert w1.grad_added_to_main_grad and w2.grad_added_to_main_grad
        ref1 += _fp32_wgrad(dh, x, offs)
        ref2 += _fp32_wgrad(dy, act, offs)
        _expert_mlp_step(sep1, sep2, mb, fuse=False)
        for w in (sep1, sep2):
            w.main_grad.add_(w.grad)
            w.grad = None
    for got, sep, ref in ((w1.main_grad, sep1.main_grad, ref1), (w2.main_grad, sep2.main_grad, ref2)):
        assert got.dtype == torch.bfloat16
        assert _max_rel_err(got.float(), ref) < MICRO_BATCHES * ONE_ROUNDING
        assert (got.float() - ref).abs().sum() <= (sep.float() - ref).abs().sum() * 1.001


def test_muse_spark_expert_wgrads_merged(flydsl_grouped_gemm, first_write, monkeypatch):
    """``PRIMUS_TURBO_WGRAD_ACCUM_MERGE=2`` under a consumer that announces two writes per step: fc2's wgrad of
    the first micro-batch is held, and one GEMM over both micro-batches' rows then stores their sum."""
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_MERGE", "2")
    w = _expert_weights()[1]
    w.main_grad.fill_(float("nan"))
    ref = torch.zeros(w.shape, device="cuda")
    first_write.begin_step(writes_per_step=MICRO_BATCHES)
    for mb in range(MICRO_BATCHES):
        assert w.main_grad.isnan().all(), "written before the step's last micro-batch"
        g = torch.Generator(device="cuda").manual_seed(1000 + mb)
        lens, offs = _routing(mb)
        act = torch.randn(int(offs[-1]), FFN, device="cuda", generator=g).to(torch.bfloat16)
        dy = torch.randn(int(offs[-1]), LATENT, device="cuda", generator=g).to(torch.bfloat16)
        # without group_offs: the merged wgrad needs the offsets grouped_gemm derives from the lengths
        y = pt.ops.grouped_gemm(
            act.requires_grad_(), w, lens, trans_b=True, fuse_bgrad_accum_pattern="megatron"
        )
        y.backward(dy)
        ref += _fp32_wgrad(dy, act.detach(), offs)
    assert _max_rel_err(w.main_grad, ref) < 1e-5


def _problem(out_m, out_n, counts, seed=0):
    if counts is None:
        lens, offs = _routing(seed)
    else:
        lens = torch.tensor(counts, dtype=torch.int64, device="cuda")
        offs = torch.zeros(len(counts) + 1, dtype=torch.int64, device="cuda")
        offs[1:] = lens.cumsum(0)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    m = int(offs[-1])
    a = torch.randn(m, out_m, device="cuda", generator=g).to(torch.bfloat16)
    b = torch.randn(m, out_n, device="cuda", generator=g).to(torch.bfloat16)
    return a, b, lens, offs, _fp32_wgrad(a, b, offs)


def _old_out(shape, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=g, dtype=torch.float32) * 16


def _misaligned(shape, dtype):
    """A contiguous view one element past a 16-byte boundary, as a main_grad can sit in its gradient bucket."""
    n = shape[0] * shape[1] * shape[2]
    return torch.zeros(n + 16, dtype=dtype, device="cuda")[1 : 1 + n].view(shape)


def test_backend_stores_the_first_write_of_a_step(first_write):
    """After the consumer's ``begin_step`` the first write a caller allows replaces an fp32 ``out``, whatever it
    held, and is logged as a first-write slice; the next one accumulates. Without a consumer, or without the
    caller's ``allow_overwrite``, every write accumulates."""
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
        GroupedGEMMVariableKFlyDSLBackend as backend,
    )

    x, dy, lens, offs, _ = _problem(LATENT, LATENT, None)
    kw = dict(trans_a=True, trans_b=False, trans_c=True, num_cu=None, inplace_add_to_out=True)

    def write(out, **extra):
        backend.execute(x, dy, lens, offs, **kw, out=out, **extra)

    once = torch.zeros(NUM_EXPERTS, LATENT, LATENT, device="cuda")
    write(once)
    twice = once.clone()
    write(twice)
    out = torch.full_like(once, float("nan"))
    write(out, allow_overwrite=True)  # no consumer: added to the NaNs
    first_write.begin_step()
    write(out)  # not allowed by the caller: added again
    assert out.isnan().all()
    write(out, allow_overwrite=True)
    assert torch.equal(out, once)
    write(out, allow_overwrite=True)
    assert torch.equal(out, twice)
    first_write.begin_step()
    assert (out.data_ptr(), out.numel(), out.dtype) in first_write.first_write_slices()


def test_only_a_pinned_backend_may_store(flydsl_grouped_gemm, monkeypatch):
    """The dispatcher's own choice (default, fallback or tuned) can change between the writes of one ``out``, and
    the first-write rule does not see a write by a backend that only adds: the caller's ``allow_overwrite``
    reaches a pinned backend alone."""
    from primus_turbo.pytorch.kernels.grouped_gemm import grouped_gemm_impl as impl

    allowed = []
    stub = classmethod(lambda cls, *choices, **kw: allowed.append(kw["allow_overwrite"]))
    monkeypatch.setattr(impl.GroupedGEMMVariableKKernelDispatcher, "dispatch", stub)
    x, dy, lens, offs, _ = _problem(LATENT, LATENT, None)
    out = torch.zeros(NUM_EXPERTS, LATENT, LATENT, device="cuda")
    write = (x, dy, lens, offs, True, False, True, None, BackendType.TRITON.value, out)
    impl.grouped_gemm_variable_k_accum_impl(*write, allow_overwrite=True)
    monkeypatch.setattr(GlobalBackendManager, "_grouped_gemm_backend", {})  # nothing pinned
    impl.grouped_gemm_variable_k_accum_impl(*write, allow_overwrite=True)
    assert allowed == [True, False]


@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_backend_takes_accumulating_calls(out_dtype):
    """The registry's FlyDSL wgrad backend admits a beta = 1 call into an fp32 or a bf16 ``out``, swaps the
    operands for ``trans_c`` as the op's wgrad does, and adds into ``out``; it declines an fp16 ``out``."""
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
        GroupedGEMMVariableKFlyDSLBackend as backend,
    )

    x, dy, lens, offs, _ = _problem(LATENT, LATENT, None)
    ref = _fp32_wgrad(dy, x, offs)  # [E, out, in], the weight's own layout
    old = _old_out(tuple(ref.shape)).to(out_dtype)
    out = old.clone()
    kw = dict(trans_a=True, trans_b=False, trans_c=True, num_cu=None, inplace_add_to_out=True, out=out)
    assert backend.can_handle(x, dy, lens, offs, **kw)
    assert not backend.can_handle(x, dy, lens, offs, **{**kw, "out": out.to(torch.float16)})
    assert not backend.can_handle(
        x, dy, lens, offs, **{**kw, "out": _misaligned(tuple(out.shape), out_dtype)}
    )
    backend.execute(x, dy, lens, offs, **kw)
    tol = 1e-5 if out_dtype == torch.float32 else ONE_ROUNDING
    assert _max_rel_err(out.float(), old.float() + ref) < tol


def test_dispatcher_key_tells_the_out_dtypes_apart():
    """A tuned choice for an fp32 main_grad must not serve a bf16 one: the backends do not take the same outs."""
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
        GroupedGEMMVariableKKernelDispatcher as dispatcher,
    )

    x, dy, lens, offs, _ = _problem(512, 512, [300])
    kw = dict(a=x, b=dy, group_lens=lens, group_offs=offs, trans_a=True, trans_b=False, trans_c=True)
    kw.update(num_cu=None, maybe_pre_sync=False)
    keys = {
        dispatcher.make_key(
            **kw, inplace_add_to_out=True, out=torch.empty(1, 512, 512, dtype=dt, device="cuda")
        )
        for dt in (torch.float32, torch.bfloat16)
    }
    assert len(keys) == 2
    assert dispatcher.make_key(**kw) not in keys


CELL = "grouped_gemm/gfx1250/bf16_"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_the_pinned_backend_runs_the_cells(flydsl_grouped_gemm, dtype):
    """Forward, dgrad and wgrad of one call, with empty experts: right against fp32, and each is
    reported under the Cell that ran it."""
    g, n, k = 5, 1536, 1024
    lens = torch.tensor([700, 0, 1, 1300, 0], device="cuda")
    rng = torch.Generator(device="cuda").manual_seed(3)
    m = int(lens.sum())
    x, w, dy = (torch.randn(s, device="cuda", generator=rng).to(dtype) for s in ((m, k), (g, n, k), (m, n)))
    x.requires_grad_()
    w.requires_grad_()
    reset_dispatch_report()
    out = pt.ops.grouped_gemm(x, w, lens, trans_b=True)
    out.backward(dy)
    ran = {r["kernel"] for r in dispatch_report() if "GroupedGEMM" in r["dispatcher"]}
    assert ran == {
        CELL + "nt_grouped_m_tdm_flydsl",
        CELL + "nn_grouped_m_tdm_flydsl",
        CELL + "variable_k_tdm_flydsl",
    }
    offs = F.pad(lens.cumsum(0), (1, 0)).tolist()
    rows = list(zip(offs, offs[1:]))
    for got, ref in (
        (out, torch.cat([x[i:j].float() @ w[e].float().T for e, (i, j) in enumerate(rows)])),
        (x.grad, torch.cat([dy[i:j].float() @ w[e].float() for e, (i, j) in enumerate(rows)])),
        (w.grad, torch.stack([dy[i:j].float().T @ x[i:j].float() for i, j in rows])),
    ):
        assert got.dtype == dtype and got.shape == ref.shape
        assert (got.float() - ref).norm() < 3e-3 * ref.norm()
    assert not w.grad[1].any() and not w.grad[4].any()


def _takes(a, b, trans_b, **kw):
    from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_impl import (
        GroupedGEMMFlyDSLBackend as backend,
    )

    lens = torch.zeros(b.shape[0], dtype=torch.int64, device="cuda")
    call = dict(trans_a=False, trans_b=trans_b, num_cu=None, schedule="static")
    return backend.can_handle(a, b, lens, F.pad(lens, (1, 0)), **{**call, **kw})


def test_backend_declines_what_the_cells_cannot_run():
    """Then the dispatcher falls back to Triton, unless the backend is pinned."""

    def bf16(*shape):
        return torch.empty(shape, dtype=torch.bfloat16, device="cuda")

    a, nt, nn = bf16(4096, 2048), bf16(8, 768, 2048), bf16(8, 2048, 768)
    assert _takes(a, nt, True) and _takes(a, nn, False)
    assert _takes(a[:0], nt, True), "no rows: nothing to compute"
    assert not _takes(a, nt, True, num_cu=32) and not _takes(a, nt, True, schedule="work_steal")
    assert _takes(a, nt, True, num_cu=torch.cuda.get_device_properties(0).multi_processor_count)
    assert not _takes(bf16(4096, 4096)[:, :2048], nt, True), "not contiguous"
    assert not _takes(a[:, :2040].contiguous(), nt[..., :2040].contiguous(), True), (
        "k is not a multiple of 32"
    )
    assert not _takes(a, bf16(8, 2048, 764), False), "a dgrad whose n is not a multiple of 8"


def test_no_rows(flydsl_grouped_gemm):
    w = torch.randn(4, 512, 256, device="cuda").to(torch.bfloat16).requires_grad_()
    x = torch.empty(0, 256, dtype=torch.bfloat16, device="cuda").requires_grad_()
    out = pt.ops.grouped_gemm(x, w, torch.zeros(4, dtype=torch.int64, device="cuda"), trans_b=True)
    assert out.shape == (0, 512)
    out.sum().backward()
    assert x.grad.shape == (0, 256) and not w.grad.any()
