###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP8 (MX_BLOCKWISE) through the op layer on gfx1250: gemm_fp8 and grouped_gemm_fp8 on the FlyDSL
MX kernels and their one operand layout (``ops.utils.MX_A`` / ``MX_B`` / ``MX_W``). On the card, against BF16 and
the fp32 emulation of the recipe; host-only, on a faked arch: what gfx1250 refuses or leaves to upstream's path."""

import importlib
import itertools

import pytest
import torch
import torch.nn.functional as F

import primus_turbo.pytorch.core.quantized_tensor as qt_mod
import primus_turbo.pytorch.ops.utils as ops_utils
from primus_turbo.pytorch.core.backend import (
    BackendChoice,
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.dispatch import _cells as dispatch_cells
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingRecipe,
    float8_e4m3,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
    create_quantized_weight,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.ops import (
    gemm_fp8,
    grouped_gemm_fp8,
    mx_wgrad_accum_supported,
)
from primus_turbo.pytorch.ops.gemm.dispatch import _fp8 as gemm_fp8_kernels
from primus_turbo.pytorch.ops.gemm.dispatch import api as gemm_dispatch
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import _fp8 as grouped_dispatch
from primus_turbo.pytorch.ops.utils import MX_A, MX_B, MX_W, mx1250_recipes
from tests.pytorch.ref.mxfp8_ref import dequant, quant_2d, quant_dual, snr_db

# the modules (``primus_turbo.pytorch.ops`` re-exports the functions under the same names)
gemm_fp8_mod = importlib.import_module("primus_turbo.pytorch.ops.gemm.fp8")
grouped_gemm_fp8_mod = importlib.import_module("primus_turbo.pytorch.ops.grouped_gemm.fp8")

on_gfx1250 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx1250()), reason="gfx1250 MXFP8 kernels"
)
BF16, RAW_W = torch.bfloat16, ScalingRecipe(use_2d_block=True)


def _config(fmt=Format.E4M3):
    return Float8QuantConfig(
        format=fmt, granularity=ScalingGranularity.MX_BLOCKWISE, scale_dtype=ScaleDtype.E8M0, block_size=32
    )


MX = _config()
# (experts, rows, H, I): toy; the DSv3 routed experts at 8192 tokens (top-8 over 32 local experts)
TOY, DSV3 = (4, 1000, 512, 256), (32, 65536, 7168, 2048)


@pytest.fixture(autouse=True)
def _backend_state():
    GlobalBackendManager.reset()
    yield
    GlobalBackendManager.reset()


def _randn(*shape, scale=1.0, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()


def _dense_data(M, N, K, seed=0):
    return _randn(M, K, seed=seed), _randn(N, K, scale=K**-0.5, seed=seed + 1), _randn(M, N, seed=seed + 2)


def _leaves(*tensors):
    return [t.clone().requires_grad_() for t in tensors]


def _check(name, got, ref, snr_min):
    s = snr_db(got, ref)
    cos = F.cosine_similarity(got.double().flatten(), ref.double().flatten(), dim=0).item()
    assert s >= snr_min and cos >= 0.995, f"{name}: SNR {s:.2f} dB, cos {cos:.5f}"


def _cached(w, main_grad_dtype=None, seed=6):
    """The weight as a framework caches it: both MXFP8 copies, and (``main_grad_dtype``) a main_grad to add into."""
    q, q_t = create_quantized_weight(w, float8_e4m3, MX, need_weight_transpose_cache=True)
    assert q.scaling_recipe == MX_W and q_t.scaling_recipe == MX_W
    if main_grad_dtype is not None:
        q.main_grad = _randn(*w.shape, scale=1e-3, seed=seed).to(main_grad_dtype)
        q.grad_added_to_main_grad = False
    return QuantizedTensorPair(q, q_t)


# ---------------------------------------------------------------------------------------------------- dense linear


# toy; M / N / K tails (the quantizer pads K to 128); DSv3's q_down at 1024 tokens
@on_gfx1250
@pytest.mark.parametrize("M, N, K", [(256, 512, 384), (200, 144, 320), (1024, 1536, 7168)])
def test_linear(M, N, K):
    """out / dx / dw against BF16 and against the recipe in fp32 (the same quantization: only the GEMM's
    accumulation order and the bf16 rounding of the result differ)."""
    x, w, dy = _dense_data(M, N, K)
    xg, wg = _leaves(x, w)
    out = gemm_fp8(xg, wg, trans_b=True, out_dtype=BF16, config=MX)
    out.backward(dy)
    xr, sxr, xc, sxc = quant_dual(x)  # activation / gradient: 1x32 rows and columns; weight: 32x32 blocks
    wq, sw, wt, swt = quant_2d(w)
    gr, sgr, gc, sgc = quant_dual(dy)
    mm = lambda a, sa, b, sb: dequant(a, sa) @ dequant(b, sb).t()  # noqa: E731
    emulated = (mm(xr, sxr, wq, sw), mm(gr, sgr, wt, swt), mm(gc, sgc, xc, sxc))
    xf, wf, dyf = x.float(), w.float(), dy.float()
    for name, got, bf, emu in zip(
        ("out", "dx", "dw"), (out, xg.grad, wg.grad), (xf @ wf.t(), dyf @ wf, dyf.t() @ xf), emulated
    ):
        assert got.dtype == BF16 and got.shape == bf.shape, name
        s_bf, s_emu = snr_db(got, bf), snr_db(got, emu)
        assert s_bf >= 25 and s_emu >= 50, f"{name}: SNR vs bf16 {s_bf:.2f} dB, vs the recipe {s_emu:.2f} dB"


@on_gfx1250
def test_cached_weight():
    """A weight quantized ahead by ``create_quantized_weight`` is what the op quantizes a plain weight into: the
    same bits. Without its transposed copy, the op re-quantizes that from the cache's dequantized values."""
    x, w, dy = _dense_data(512, 1536, 1024)
    pair = _cached(w)
    res = []
    for b in (w, pair, pair.data):
        xg = x.clone().requires_grad_()
        out = gemm_fp8(xg, b, trans_b=True, out_dtype=BF16, config=MX)
        out.backward(dy)
        res.append((out, xg.grad))
    plain, cached, no_transpose = res
    assert torch.equal(cached[0], plain[0]) and torch.equal(cached[1], plain[1])
    assert torch.equal(no_transpose[0], plain[0]) and snr_db(no_transpose[1], plain[1]) >= 40
    # as a framework runs it: the cached pair, the wgrad added into its main_grad
    fused, wl = _cached(w, torch.float32), w.clone().requires_grad_()
    main_grad0 = fused.data.main_grad.clone()
    kw = dict(trans_b=True, out_dtype=BF16, config=MX)
    gemm_fp8(x, wl, **kw).backward(dy)
    out = gemm_fp8(x.clone().requires_grad_(), fused, fuse_bgrad_accum_pattern="megatron", **kw)
    out.backward(dy)
    assert fused.data.grad_added_to_main_grad and torch.equal(out, plain[0])
    assert snr_db(fused.data.main_grad.double() - main_grad0.double(), wl.grad) >= 40


@on_gfx1250
def test_custom_ops_and_dispatcher(monkeypatch):
    """An eager MX linear runs its three GEMMs through the custom ops and the dispatcher, which records gfx1250's
    MXFP8 Cell as the default, the accumulating wgrad included; a pinned FP8 GEMM backend runs the same bits."""
    x, w, dy = _dense_data(512, 1536, 1024)

    def run(fuse=None):
        """out, dx and dw: returned, or (``fuse``) added into a zero fp32 main_grad."""
        xg, wg = x.clone().requires_grad_(), torch.nn.Parameter(w.clone())
        wg.main_grad, wg.grad_added_to_main_grad = torch.zeros_like(w, dtype=torch.float32), False
        out = gemm_fp8(xg, wg, trans_b=True, out_dtype=BF16, config=MX, fuse_bgrad_accum_pattern=fuse)
        out.backward(dy)
        return out, xg.grad, wg.main_grad if fuse else wg.grad

    calls = []
    for name in ("gemm_fp8_impl", "gemm_fp8_accum_impl"):
        real = getattr(gemm_fp8_mod, name)
        monkeypatch.setattr(gemm_fp8_mod, name, lambda *a, real=real, **k: calls.append(1) or real(*a, **k))
    reset_dispatch_report()
    default = run() + run("megatron")
    assert len(calls) == 6, "fwd, dgrad and wgrad through the custom ops, twice"
    # FlyDSL as the ops' default backend, the accumulating wgrad included: not a fallback from another one
    assert dispatch_report() == [
        {
            "dispatcher": "GEMMFP8KernelDispatcher",
            "backend": "FLYDSL",
            "source": "default",
            "kernel": "gemm/gfx1250/mxfp8_nt_tdm_flydsl",
            "calls": 6,
        }
    ]
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP8)
    pinned = run() + run("megatron")
    for a, b in zip(default, pinned):
        assert torch.equal(a, b)


@on_gfx1250
def test_wgrad_first_write_stores(first_write):
    """After the consumer's ``begin_step`` the fused wgrad's first write replaces an fp32 main_grad, whatever it
    held, with the bits of an add into zeros, and is logged as a first-write slice; the next one accumulates.
    Without a consumer every write accumulates. Only a pinned backend stores (``_select.stores_allowed``)."""
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP8)
    x, w, dy = _dense_data(512, 768, 384)

    def write(main_grad):
        wg = torch.nn.Parameter(w.clone())
        wg.main_grad, wg.grad_added_to_main_grad = main_grad, False
        kw = dict(trans_b=True, out_dtype=BF16, config=MX, fuse_bgrad_accum_pattern="megatron")
        gemm_fp8(x, wg, **kw).backward(dy)

    once = torch.zeros(w.shape, dtype=torch.float32, device="cuda")
    write(once)
    twice = once.clone()
    write(twice)
    main_grad = torch.full_like(once, float("nan"))
    write(main_grad)  # no consumer: added to the NaNs
    assert main_grad.isnan().all()
    first_write.begin_step()
    write(main_grad)
    assert torch.equal(main_grad, once)
    write(main_grad)
    assert torch.equal(main_grad, twice)
    first_write.begin_step()
    assert (main_grad.data_ptr(), main_grad.numel(), main_grad.dtype) in first_write.first_write_slices()


# ------------------------------------------------------------------------------------ wgrad into main_grad (beta=1)


@on_gfx1250
@pytest.mark.parametrize(
    "grouped, main_grad_dtype, auto_tune",
    [(False, torch.bfloat16, False), (True, torch.float32, False), (True, torch.float32, True)],
)
def test_wgrad_accum(monkeypatch, grouped, main_grad_dtype, auto_tune):
    """``fuse_bgrad_accum_pattern``: the wgrad added into main_grad in the GEMM epilogue (two micro-batches, on top
    of an existing gradient) against the returned wgrad added by the caller. With auto-tune the candidates are timed
    on a buffer of their own: main_grad is added into once."""
    if auto_tune:
        _pin(monkeypatch, None, grouped=grouped, auto_tune=True)
    if grouped:
        lens = torch.full((4,), 256, device="cuda", dtype=torch.int64)
        rows, shape = 1024, (4, 512, 384)
    else:
        rows, shape = 512, (768, 384)
    weight = _randn(*shape, scale=1 / 16, seed=1)
    xs = [_randn(rows, shape[-1], scale=1 / 16, seed=2 + i) for i in range(2)]
    dys = [_randn(rows, shape[-2], scale=1 / 16, seed=4 + i) for i in range(2)]
    main_grad0 = _randn(*shape, scale=1 / 16, seed=6).to(main_grad_dtype)
    assert mx_wgrad_accum_supported(grouped, main_grad0)

    def accumulate(fused):
        w = torch.nn.Parameter(weight.clone())
        w.main_grad, w.grad_added_to_main_grad = main_grad0.clone(), False
        kw = dict(trans_b=True, config=MX, fuse_bgrad_accum_pattern="megatron" if fused else None)
        for x, dy in zip(xs, dys):
            out = grouped_gemm_fp8(x, w, lens, **kw) if grouped else gemm_fp8(x, w, out_dtype=BF16, **kw)
            out.backward(dy)
            assert w.grad.shape == w.shape
            if not fused:
                w.main_grad.add_(w.grad.to(main_grad_dtype))
            w.grad = None
        assert w.grad_added_to_main_grad is fused
        return w.main_grad

    fused, unfused = accumulate(True), accumulate(False)
    # the same quantized operands: the epilogue rounds once, the caller's add twice
    torch.testing.assert_close(fused, unfused, rtol=1e-2, atol=1e-2)
    assert not torch.equal(fused, main_grad0), "main_grad was not accumulated into"


# -------------------------------------------------------------------------------------------------- routed experts


def _cases(*axes, dsv3, toy=TOY, big=DSV3):
    """Every value of ``axes`` at the toy shape, plus one case at the DSv3 shape (the ``dsv3`` values)."""

    def case(name, shape, rest):
        return pytest.param(shape, *rest, id="-".join([name, *(str(v).replace("torch.", "") for v in rest)]))

    return [case("toy", toy, rest) for rest in itertools.product(*axes)] + [case("dsv3", big, dsv3)]


def _group_lens(G, M, skew):
    if not skew:
        return torch.full((G,), M // G, dtype=torch.int64, device="cuda")
    w = torch.tensor(
        [(7 * g) % 11 for g in range(G)], dtype=torch.float64
    )  # 0..10: empty experts, ragged sizes
    lens = (w / w.sum() * M).floor().long()
    lens[int(w.argmax())] += M - int(lens.sum())
    return lens.cuda()


def _mlp_data(shape, skew=True):
    G, M, H, I = shape
    x, dy = _randn(M, H, seed=1), _randn(M, H, seed=4)
    w1, w2 = _randn(G, 2 * I, H, scale=H**-0.5, seed=2), _randn(G, H, I, scale=I**-0.5, seed=3)
    probs = torch.rand(M, device="cuda", generator=torch.Generator(device="cuda").manual_seed(5))
    return x, w1, w2, probs, dy, _group_lens(G, M, skew)


def _mlp_bf16(x, w1, w2, lens, probs):
    """The BF16 experts: per expert fc1 -> silu(gate) * up * prob -> fc2."""
    out, o = [], 0
    for g, n in enumerate(lens.tolist()):
        gate, up = (x[o : o + n] @ w1[g].t()).chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float() * probs[o : o + n, None]).bfloat16()
        out.append(act @ w2[g].t())
        o += n
    return torch.cat(out)


def _check_grouped_gemm(shape, skew, config, backend, snr_min=25):
    """fc1-shaped grouped_gemm_fp8: y / dx / dw against per-expert BF16 GEMMs, on ``backend``'s grouped GEMMs."""
    G, M, H, I = shape
    lens = _group_lens(G, M, skew)
    x, w, dy = _randn(M, H, seed=1), _randn(G, 2 * I, H, scale=H**-0.5, seed=2), _randn(M, 2 * I, seed=3)
    xg, wg = _leaves(x, w)
    reset_dispatch_report()
    out = grouped_gemm_fp8(xg, wg, lens, trans_b=True, config=config)
    out.backward(dy)
    ran = {row["backend"] for row in dispatch_report() if row["dispatcher"].startswith("GroupedGEMM")}
    assert ran == {backend}, ran
    ref_y, ref_dx, ref_dw = torch.empty_like(out), torch.empty_like(x), torch.zeros_like(w)
    o = 0
    for g, n in enumerate(lens.tolist()):
        ref_y[o : o + n] = x[o : o + n] @ w[g].t()
        ref_dx[o : o + n] = dy[o : o + n] @ w[g]
        ref_dw[g] = dy[o : o + n].t() @ x[o : o + n]
        o += n
    for name, got, ref in (("y", out, ref_y), ("dx", xg.grad, ref_dx), ("dw", wg.grad, ref_dw)):
        _check(name, got, ref, snr_min)


@on_gfx1250
@pytest.mark.parametrize(
    "shape, skew", [(TOY, False), (TOY, True), ((3, 500, 160, 48), True)], ids=["uniform", "skew", "k160-n96"]
)
def test_grouped_gemm(shape, skew):
    """grouped_gemm_fp8 on the FlyDSL MX GEMMs (also K and N off the 128 grid)."""
    _check_grouped_gemm(shape, skew, MX, "FLYDSL")


@on_gfx1250
def test_grouped_gemm_refuses_another_format():
    """HYBRID (E5M2 gradients) has no MX GEMM on gfx1250: the call raises, no other backend runs it."""
    with pytest.raises(NotImplementedError, match="gfx1250"):
        _check_grouped_gemm(TOY, True, _config(Format.HYBRID), "FLYDSL")


def _combine(rows, order, k):
    """Each token's k permuted rows summed in a fixed order (fp32): a deterministic unpermute / permute backward."""
    return rows.float().index_select(0, order).view(-1, k, rows.shape[1]).sum(1).to(rows.dtype)


class _Permute(torch.autograd.Function):
    """Stand-in for a framework's MoE permute: a placeholder without values (``lazy``) or the materialized rows."""

    @staticmethod
    def forward(ctx, x, d2s, order, k, lazy):
        ctx.order, ctx.k = order, k
        if lazy:
            return torch.empty(1, x.shape[1], dtype=x.dtype, device=x.device).expand(d2s.numel(), x.shape[1])
        return x.index_select(0, d2s.long())

    @staticmethod
    def backward(ctx, grad):
        return _combine(grad, ctx.order, ctx.k), None, None, None, None


# ------------------------------------------------------------------------------------- host-only, on a faked arch

_OPS = (gemm_fp8_mod, grouped_gemm_fp8_mod)


@pytest.fixture
def arch(monkeypatch):
    """Fake the arch the op layer sees (its modules' ``is_gfx*``; MXFP8 itself reported as supported)."""

    def fake(name):
        for mod in (
            ops_utils,
            qt_mod,
            gemm_dispatch,
            gemm_fp8_kernels,
            grouped_dispatch,
            *_OPS,
        ):
            for query in ("is_gfx942", "is_gfx950", "is_gfx1250"):
                if hasattr(mod, query):
                    monkeypatch.setattr(mod, query, lambda query=query: query == f"is_{name}")
            if hasattr(mod, "arch_of"):  # the dense GEMM asks the architecture of the operands' GPU
                monkeypatch.setattr(mod, "arch_of", lambda index=None: name)
            if hasattr(mod, "check_mxfp8_support"):
                monkeypatch.setattr(mod, "check_mxfp8_support", lambda: (True, ""))

    return fake


def _pin(monkeypatch, backend, grouped=False, auto_tune=False):
    choice = BackendChoice(backend=backend, auto_tune=auto_tune)
    getter = "get_grouped_gemm_backend" if grouped else "get_gemm_backend"
    monkeypatch.setattr(GlobalBackendManager, getter, classmethod(lambda cls, precision: choice))


def _empty(*shape, dtype=BF16, device="cpu"):
    return torch.empty(*shape, dtype=dtype, device=device)


def _qt(shape, recipe, axis=-1):
    """A host-side MXFP8 QuantizedTensor carrying ``recipe``."""
    data = torch.zeros(shape, dtype=float8_e4m3)
    scale = torch.zeros(*shape[:-1], shape[-1] // 32, dtype=torch.uint8)
    meta = dict(shape=torch.Size(shape), orig_dtype=BF16, dest_dtype=float8_e4m3, granularity=MX.granularity)
    return QuantizedTensor(data, scale, block_size=32, scaling_recipe=recipe, quantized_axis=axis, **meta)


REFUSED = "MXFP8 on gfx1250 runs on its FlyDSL kernels"


def test_gfx1250_recipes(arch, monkeypatch):
    """gfx1250 runs E4M3 with bf16 operands and a bf16 output in its MX GEMM layout; anything else is refused with
    one error that says so."""
    arch("gfx1250")
    a, w, wg = _empty(32, 64), _empty(48, 64), _empty(2, 64, 64)
    qa, qa_t, qw = _qt((32, 64), MX_A), _qt((32, 64), MX_B, -2), _qt((48, 64), MX_W)
    raw = _qt((48, 64), RAW_W), _qt((48, 64), RAW_W, -2)
    assert mx1250_recipes("op", MX, BF16, a, None, w, None) == (MX_A, MX_B, MX_W)
    assert mx1250_recipes("op", MX, BF16, a, None, wg, None, wg, None, glu_width=128) == (MX_A, MX_B, MX_W)
    assert mx1250_recipes("op", MX, BF16, qa, qa_t, qw, None) == (MX_A, MX_B, MX_W)
    refused = {
        "HYBRID (E5M2 gradients)": (_config(Format.HYBRID), BF16, a, None, w),
        "an fp16 output": (MX, torch.float16, a, None, w),
        "an fp16 weight": (MX, BF16, a, None, w.half()),
        "a weight without 16x16 blocks": (MX, BF16, a, None, _empty(40, 64)),
        "grouped weights need N, K % 32": (MX, BF16, a, None, _empty(2, 48, 64)),
        "a weight cached in the raw layout": (MX, BF16, a, None, *raw),
    }
    for what, args in refused.items():
        with pytest.raises(NotImplementedError, match=REFUSED):
            mx1250_recipes("op", *args)
            pytest.fail(f"not refused: {what}")
    # with a fuse pattern: a main_grad the wgrad cannot add into (a view at an element offset)
    unaligned = _param(2, 64, 64, offset=1)
    with pytest.raises(NotImplementedError, match="adds into a main_grad"):
        mx1250_recipes("op", MX, BF16, a, None, unaligned, fuse="megatron")
    with pytest.raises(NotImplementedError, match="intermediate width I of 128"):
        mx1250_recipes("op", MX, BF16, a, None, wg, None, wg, None, glu_width=64)


@pytest.mark.parametrize(
    "allow, begun, env, dtype",
    [(True, True, "1", torch.float32), (False, True, "1", torch.float32), (True, False, "1", torch.float32)]
    + [(True, True, "0", torch.float32), (True, True, "1", BF16)],
)
def test_wgrad_first_write_rule(first_write, monkeypatch, allow, begun, env, dtype):
    """A fused wgrad replaces an fp32 ``main_grad`` only on the first write after ``begin_step``, and only when
    the caller and ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT`` allow it; every other write accumulates."""
    monkeypatch.setenv("PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT", env)
    if begun:
        first_write.begin_step()
    main_grad = torch.empty(4, dtype=dtype)
    first = allow and begun and env == "1" and dtype == torch.float32
    assert first_write.first_write_stores(main_grad, allow) is first
    first_write.record_overwrite(main_grad, first_write=True)
    assert not first_write.first_write_stores(main_grad, True)


def test_wgrad_first_write_is_claimed_when_allowed(first_write):
    """The write ``first_write_stores`` allows is the step's first whether its kernel stores or adds: the later
    writes of the step add, so none replaces what an earlier micro-batch added. The next step claims it again."""
    main_grad = torch.empty(4, dtype=torch.float32)
    first_write.begin_step()
    assert first_write.first_write_stores(main_grad, True)  # its kernel adds: nothing recorded
    assert not first_write.first_write_due(main_grad)
    assert not first_write.first_write_stores(main_grad, True)
    first_write.begin_step()
    assert first_write.first_write_stores(main_grad, True)
    assert first_write.first_write_slices() == frozenset()


def _param(*shape, main_grad_dtype=torch.float32, offset=0):
    """A weight with a main_grad to add into: a view ``offset`` elements into its buffer (16-byte aligned at 0)."""
    p = torch.nn.Parameter(_empty(*shape))
    p.main_grad = torch.zeros(p.numel() + offset, dtype=main_grad_dtype)[offset:].view(shape)
    p.grad_added_to_main_grad = False
    return p


def test_gfx1250_view_refused(arch):
    arch("gfx1250")
    with pytest.raises(AssertionError, match="gfx1250's MX GEMM layout"):
        _qt((64, 64), MX_W).view(32, 128)
    arch("gfx950")
    assert _qt((64, 64), MX_W).view(32, 128).shape == (32, 128)  # there the flags are the CDNA4 shuffles


@pytest.mark.parametrize(
    "name, grouped, choice, main_grad, want",
    [
        ("gfx1250", False, None, dict(main_grad_dtype=torch.bfloat16), True),
        ("gfx1250", True, None, {}, True),
        ("gfx1250", True, None, dict(main_grad_dtype=torch.float16), False),
        ("gfx1250", False, None, dict(offset=1), False),  # not 16-byte aligned
        ("gfx1250", False, dict(backend=BackendType.FLYDSL), {}, True),
        ("gfx1250", False, dict(backend=BackendType.TRITON), {}, False),  # no other backend adds there
        (
            "gfx1250",
            False,
            dict(backend=None, auto_tune=True),
            {},
            True,
        ),  # the dense tuner times on a scratch out
        ("gfx1250", True, dict(backend=None, auto_tune=True), {}, True),  # the grouped tuner too
        ("gfx1250", True, dict(backend=BackendType.HIPBLASLT), {}, False),  # no MXFP8 Cell of it
        ("gfx950", False, None, {}, True),  # hipBLASLt adds there (its TAKES)
        ("gfx950", True, None, {}, True),  # the variable-K Cell of gfx950 too
        ("gfx942", False, None, {}, False),  # no MXFP8 GEMM there
    ],
)
def test_wgrad_accum_supported(arch, monkeypatch, name, grouped, choice, main_grad, want):
    arch(name)
    if choice is not None:
        _pin(monkeypatch, grouped=grouped, **choice)
    weight = _param(*((2, 64, 64) if grouped else (64, 64)), **main_grad)
    assert mx_wgrad_accum_supported(grouped, weight.main_grad) is want
    if want and not main_grad:
        assert not mx_wgrad_accum_supported(grouped, weight.main_grad[..., ::2])  # not contiguous


def _mx_operands(dtype, packed, k=384, groups=()):
    """MX GEMM operands (a [64, k], its scales, b [*groups, 32, k], its scales), on the GPU when there is one: the
    dense GEMM asks the architecture of the operands' GPU. The scales packed (gfx1250's layout) or raw."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def scale(*lead, rows):
        tail = (-(-rows // 32), -(-k // 128), 32, 4) if packed else (rows, k // 32)
        return torch.empty(*lead, *tail, dtype=torch.uint8, device=device)

    a, b = _empty(64, k, dtype=dtype, device=device), _empty(*groups, 32, k, dtype=dtype, device=device)
    return a, scale(rows=64), b, scale(*groups, rows=32)


def test_gfx1250_backends_take_mx(arch):
    """Which backends take an MXFP8 GEMM on gfx1250: FlyDSL alone, and only the operands in its MX GEMM
    layout; no backend takes raw operands."""
    if float8_e4m3 is not torch.float8_e4m3fn:
        pytest.skip("gfx1250's E4M3 is not this process's, and the dispatch knows a format by its dtype")
    arch("gfx1250")
    # the offsets on the operands' GPU, as the Cells read them
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mx, offs = ScalingGranularity.MX_BLOCKWISE, torch.tensor([0, 32, 64], device=device)
    keys = {}  # dispatcher -> its tune-cache key per layout
    # raw operands in this process's E4M3 dtype, the layout's in gfx1250's
    for packed, dtype, want in (
        (False, float8_e4m3, [set()] * 3),
        (True, torch.float8_e4m3fn, [{"FLYDSL"}] * 3),
    ):
        a, sa, b, sb = _mx_operands(dtype, packed)
        dense = dict(a=a, a_scale_inv=sa, trans_a=False, b=b, b_scale_inv=sb, trans_b=True, trans_c=False)
        a, sa, b, sb = _mx_operands(dtype, packed, groups=(2,))
        grouped = dict(a=a, b=b, a_scales=sa, b_scales=sb, group_lens=offs[1:], group_offs=offs)
        grouped.update(trans_a=False, trans_b=True, num_cu=None)
        a, sa, b, sb = _mx_operands(dtype, packed, k=256)  # the column copies [rows, tokens]
        variable_k = dict(a=a, b=b, a_scales=sa, b_scales=sb, group_lens=offs[1:] * 4, group_offs=offs * 4)
        variable_k.update(trans_a=False, trans_b=False, trans_c=False, num_cu=None)
        tables = (
            (gemm_fp8_kernels.GEMMFP8KernelDispatcher, dense),
            (grouped_dispatch.GroupedGEMMFP8KernelDispatcher, grouped),
            (grouped_dispatch.GroupedGEMMFP8VariableKKernelDispatcher, variable_k),
        )
        for (dispatcher, kwargs), takes in zip(tables, want):
            kwargs.update(out_dtype=BF16, granularity=mx)
            got = {t.name for t, e in dispatcher._backends.items() if e.impl.can_handle(**kwargs)}
            assert got == takes, (packed, dispatcher.__name__, got)
            if dispatcher is not gemm_fp8_kernels.GEMMFP8KernelDispatcher:
                same = {n: kwargs[n].to(torch.float8_e4m3fn) for n in ("a", "b")}  # the layouts in one dtype
                keys.setdefault(dispatcher.__name__, []).append(dispatcher.make_key(**{**kwargs, **same}))
    # the grouped tune caches keep the layouts apart (a cached choice runs without can_handle): the keys, the request
    # metadata, of equal shapes and dtypes differ in the scales alone (a_scales and b_scales)
    for name, (raw, layout) in keys.items():
        differ = {i for i, (r, q) in enumerate(zip(raw, layout)) if r != q}
        assert len(raw) == len(layout) and differ == {3, 4}, (name, raw, layout)


@pytest.mark.parametrize(
    "name, choice, want",
    [
        ("gfx1250", None, "block16"),
        ("gfx1250", dict(backend=BackendType.FLYDSL, auto_tune=True), "block16"),
        ("gfx1250", dict(backend=BackendType.TRITON), "row_major"),  # no Cell of it runs MXFP8 there
        ("gfx1250", dict(kernel="gemm/gfx1250/mxfp8_nt_tdm_flydsl"), "block16"),
        ("gfx1250", dict(kernel="gemm/gfx1250/fp8_tensorwise_persistent_triton"), "row_major"),  # not MXFP8
        ("gfx950", None, "row_major"),  # hipBLASLt
        ("gfx950", dict(backend=BackendType.TURBO), "row_major"),  # its Cell's manifest names no other format
    ],
)
def test_mxfp8_operand_format(arch, monkeypatch, name, choice, want):
    """What a front end quantizes MXFP8 operands into: the operand format of the Cell that the GEMM runs for what
    the user set, row-major where a library runs it."""
    arch(name)
    if choice is not None:
        choice = BackendChoice(**choice)
        monkeypatch.setattr(
            GlobalBackendManager, "get_gemm_backend", classmethod(lambda cls, precision: choice)
        )
    assert gemm_dispatch.mxfp8_operand_format(0) == want


_GROUPED_M_1250 = "grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl"


@pytest.mark.parametrize(
    "name, choice, want, k_blocked",
    [
        ("gfx1250", None, "block16", False),
        ("gfx1250", dict(backend=BackendType.FLYDSL, auto_tune=True), "block16", False),
        ("gfx1250", dict(backend=BackendType.HIPBLASLT), "row_major", False),  # no MXFP8 Cell of it
        ("gfx1250", dict(backend=BackendType.TRITON), "row_major", False),  # no grouped FP8 backend at all
        ("gfx1250", dict(kernel=_GROUPED_M_1250), "block16", False),
        # a Cell of the other harness: the grouped-M calls run their default
        ("gfx1250", dict(kernel="grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl"), "block16", False),
        # no such Cell: the dispatcher says so when the call runs
        ("gfx1250", dict(kernel="grouped_gemm/gfx1250/no_such_cell"), "row_major", False),
        ("gfx950", None, "row_major", True),  # its grouped-M Cell reads b_k_blocked as well
        ("gfx950", dict(backend=BackendType.CK), "row_major", False),
        ("gfx950", dict(kernel="grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl"), "row_major", True),
        ("gfx942", None, "row_major", False),  # the libraries
    ],
)
def test_grouped_mxfp8_operand_format(arch, monkeypatch, name, choice, want, k_blocked):
    """What a front end quantizes the operands of the MXFP8 grouped GEMMs into, and whether it may store an expert
    weight K-blocked: the manifests of the Cells they run for what the user set, row-major where a library runs."""
    arch(name)
    if choice is not None:
        choice = BackendChoice(**choice)
        monkeypatch.setattr(
            GlobalBackendManager, "get_grouped_gemm_backend", classmethod(lambda cls, precision: choice)
        )
    assert grouped_dispatch.mxfp8_operand_format(0) == want
    assert grouped_dispatch.mxfp8_reads_k_blocked(0) is k_blocked


def test_grouped_front_end_quantizes_as_its_cells_read(arch, monkeypatch):
    """grouped_gemm_fp8 asks the MXFP8 grouped GEMMs, not the architecture: on gfx1250 with a pinned backend that has
    no MXFP8 Cell, the operands are quantized row-major (and that backend refuses the call)."""
    arch("gfx1250")
    _pin(monkeypatch, BackendType.HIPBLASLT, grouped=True)
    lens, offs = torch.tensor([16, 16]), torch.tensor([0, 16, 32])
    x, dy = _empty(32, 64).requires_grad_(), _empty(32, 64)
    rec = _Recorder(
        monkeypatch,
        grouped_gemm_fp8_mod,
        _QUANTIZERS,
        grouped_gemm_fp8_impl=lambda *a, **k: _empty(32, 64),
        grouped_gemm_fp8_variable_k_impl=lambda *a, **k: _empty(2, 64, 64),
    )
    grouped_gemm_fp8(x, _empty(2, 64, 64).requires_grad_(), lens, offs, trans_b=True, config=MX).backward(dy)
    assert rec.gfx1250() == [False] * 3


@on_gfx1250
def test_a_call_that_may_store_is_worded_with_out_replaced(monkeypatch):
    """``gemm_fp8_add(may_store=True)`` runs the pinned Cell with ``out`` replaced, the harness's default write, and
    says so; the next accumulation of the same kind is worded with ``write="add"`` again (the kinds the dispatcher
    keeps its choices by tell the two apart)."""
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP8)
    monkeypatch.setattr(gemm_fp8_kernels.GEMMFP8KernelDispatcher, "_chosen", {})
    ran = []
    monkeypatch.setattr(
        dispatch_cells,
        "_entry",
        lambda kernel_id, layout: lambda *operands, **form: ran.append((kernel_id, form)),
    )
    a, sa, b, sb = _mx_operands(torch.float8_e4m3fn, packed=True)
    main_grad, mx = torch.zeros(64, 32, device="cuda"), ScalingGranularity.MX_BLOCKWISE

    def add(**kw):
        return gemm_dispatch.gemm_fp8_add(a, sa, False, b, sb, True, BF16, False, mx, main_grad, **kw)

    assert [add(may_store=True), add(), add(may_store=True), add()] == [True, False, True, False]
    kernel, stored = "gemm/gfx1250/mxfp8_nt_tdm_flydsl", {"operand_format": "block16"}
    assert ran == [(kernel, stored), (kernel, {**stored, "write": "add"})] * 2


class _Recorder:
    """Stand-ins for the quantizers (their kwargs are recorded) and the GEMM custom ops of an op module."""

    def __init__(self, monkeypatch, mod, quantizers, **gemms):
        self.calls = []
        for name, n in quantizers.items():
            monkeypatch.setattr(mod, name, lambda *a, n=n, **kw: self.calls.append(kw) or (_empty(1),) * n)
        for name, result in gemms.items():
            monkeypatch.setattr(mod, name, result)

    def gfx1250(self):
        """Per quantizer call: whether it was asked for gfx1250's MX GEMM layout or its permute handoff."""
        recipes = ("scaling_recipe", "scaling_recipe_for_trans")
        return [
            any(kw.get(r) in (MX_A, MX_B, MX_W) for r in recipes) or "dest2src" in kw or "total_m" in kw
            for kw in self.calls
        ]


_QUANTIZERS = {"grouped_quantize_fp8_with_trans": 8, "quantize_fp8_with_trans": 4}
_never = lambda what: lambda *a, **k: pytest.fail(what)  # noqa: E731


def test_weight_cache_layout_by_arch(arch, monkeypatch):
    """create_quantized_weight (MXFP8): on gfx1250 both copies in its MX GEMM layout from one quantizer call, for a
    weight its MXFP8 ops take in that layout, an error for another; elsewhere, and for a 1-D weight, the raw 2-D
    blocks."""
    import primus_turbo.pytorch.ops.quantization as quantization

    w, calls, generic = torch.nn.Parameter(_empty(64, 64)), [], []

    def dual(weight, dtype, granularity, **kw):
        calls.append(dict(kw, detached=not weight.requires_grad and not torch.is_grad_enabled()))
        code, scale = torch.zeros(64, 64, dtype=float8_e4m3), torch.zeros(2, 1, 32, 4, dtype=torch.uint8)
        return code, scale, code.clone(), scale.clone()

    monkeypatch.setattr(quantization, "quantize_fp8_with_trans", dual)
    monkeypatch.setattr(QuantizedTensor, "quantize", lambda *a, **kw: generic.append(kw["scaling_recipe"]))
    arch("gfx1250")
    q, q_t = create_quantized_weight(w, float8_e4m3, MX, need_weight_transpose_cache=True)
    assert calls == [dict(block_size=32, scaling_recipe=MX_W, scaling_recipe_for_trans=MX_W, detached=True)]
    assert (q.scaling_recipe, q.quantized_axis, q_t.scaling_recipe, q_t.quantized_axis) == (MX_W, 1, MX_W, 0)
    assert create_quantized_weight(w, float8_e4m3, MX)[1] is None and not generic
    # a grouped weight the MX GEMMs do not take: HYBRID; expert dims not % 32
    for grouped, config in ((_empty(2, 64, 64), _config(Format.HYBRID)), (_empty(2, 48, 64), MX)):
        with pytest.raises(NotImplementedError, match="gfx1250"):
            create_quantized_weight(grouped, float8_e4m3, config)
    create_quantized_weight(_empty(64), float8_e4m3, MX)  # a 1-D one: the generic path's answer
    arch("gfx950")
    create_quantized_weight(w, float8_e4m3, MX)
    assert generic == [RAW_W] * 2 and len(calls) == 2


def test_gfx1250_ops_refuse_up_front(arch, monkeypatch):
    """gemm_fp8 and create_quantized_weight raise that error before anything is quantized. So does
    gemm_fp8 for a main_grad the fused wgrad cannot add into, before the weight is marked."""
    arch("gfx1250")
    for mod in _OPS:
        for name in ("quantize_mxfp8_impl", "grouped_quantize_fp8_with_trans", "quantize_fp8_with_trans"):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, lambda *a, **k: pytest.fail("quantized before the check"))
    hybrid = _config(Format.HYBRID)
    x, w = _empty(32, 64), _empty(64, 64)
    calls = (
        lambda: gemm_fp8(x, w, trans_b=True, out_dtype=BF16, config=hybrid),
        lambda: create_quantized_weight(w, float8_e4m3, hybrid),
    )
    for call in calls:
        with pytest.raises(NotImplementedError, match=REFUSED):
            call()

    dense = dict(trans_b=True, out_dtype=BF16, config=MX, fuse_bgrad_accum_pattern="megatron")
    # a main_grad at an element offset into a flat gradient buffer (data_ptr % 16 = 4)
    p = _param(*w.shape, offset=1)
    with pytest.raises(NotImplementedError, match="main_grad that is bf16 or fp32"):
        gemm_fp8(x, p, **dense)
    assert not p.grad_added_to_main_grad, "the weight was marked before the check"


def test_other_archs_keep_upstream_path(arch, monkeypatch):
    """Off gfx1250 the MXFP8 ops ask the quantizers for none of gfx1250's layouts and run none of its
    kernels."""
    arch("gfx950")
    lens, offs = torch.tensor([16, 16]), torch.tensor([0, 16, 32])
    x, dy = _empty(32, 64).requires_grad_(), _empty(32, 64)
    rec = _Recorder(
        monkeypatch,
        gemm_fp8_mod,
        {"quantize_mxfp8_impl": 4},
        gemm_fp8_impl=lambda *a, **k: _empty(64, 64),
    )
    square = _empty(64, 64).requires_grad_(), _empty(64, 64).requires_grad_()
    gemm_fp8(*square, trans_b=True, out_dtype=BF16, config=MX).backward(_empty(64, 64))
    assert rec.gfx1250() == [False] * 3  # a, b, grad_out

    rec = _Recorder(
        monkeypatch,
        grouped_gemm_fp8_mod,
        _QUANTIZERS,
        grouped_gemm_fp8_impl=lambda *a, **k: _empty(32, 64),
        grouped_gemm_fp8_variable_k_impl=lambda *a, **k: _empty(2, 64, 64),
    )
    grouped_gemm_fp8(x, _empty(2, 64, 64).requires_grad_(), lens, offs, trans_b=True, config=MX).backward(dy)
    assert rec.gfx1250() == [False] * 3
