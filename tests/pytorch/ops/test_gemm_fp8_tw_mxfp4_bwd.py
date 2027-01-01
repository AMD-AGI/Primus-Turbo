###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``gemm_fp8`` with a tensorwise FP8 forward on delayed scales and an MXFP4 backward on the 16-point Hadamard.

``Float8QuantConfig(granularity=TENSORWISE, strategy=DELAYED, dgrad_format=E2M1_X2, wgrad_format=E2M1_X2)`` and a
``ForwardDelayedScalingState`` (``primus_turbo.pytorch.core.make_forward_state``).

Host tests (no GPU; the casts, the GEMM and the packers are stubbed where the route's body runs): the config (the one
combination that is accepted and every refusal around it, each naming its field), every refusal of the route before any
kernel, the route against a real ``DelayedScaling`` recipe (the scales and amaxes the casts see call by call, the
output-gradient slot untouched), and the autograd function on stubbed ops (padding of M, what is saved, which gradients).
GPU tests (gfx950): the forward and the gradients against the fp32 linear, the first call against the existing tensorwise
``gemm_fp8`` bit for bit, the delayed protocol on the real cast, a recomputed forward, the padding of M.
"""

import dataclasses
import importlib

import pytest
import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.delayed_scaling import DelayedScaling
from primus_turbo.pytorch.core.delayed_scaling_forward import (
    ForwardDelayedScalingState,
    make_forward_state,
)
from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig,
    Float8QuantConfig,
    Format,
    ScaleDtype,
    ScalingGranularity,
    ScalingStrategy,
    float8_e4m3,
)
from primus_turbo.pytorch.core.utils import is_gfx950_device
from primus_turbo.pytorch.ops.grouped_gemm_fp8 import grouped_gemm_fp8
from primus_turbo.pytorch.ops.grouped_mlp_fp8 import grouped_mlp_fp8

# the module, not the function the package re-exports under the same name
fp8_ops = importlib.import_module("primus_turbo.pytorch.ops.gemm_fp8")

F4 = Format.E2M1_X2
BF16 = torch.bfloat16
CPU = torch.device("cpu")
FP8_MAX = torch.finfo(float8_e4m3).max
H16 = Float8QuantConfig(strategy=ScalingStrategy.DELAYED, dgrad_format=F4, wgrad_format=F4)
GPU = torch.cuda.is_available() and is_gfx950_device(torch.device("cuda"))


def _t(*shape, dtype=BF16, device="cpu"):
    return torch.randn(shape, dtype=dtype, device=device)


def _mx(**kwargs):
    return Float8QuantConfig(
        granularity=ScalingGranularity.MX_BLOCKWISE, block_size=32, scale_dtype=ScaleDtype.E8M0, **kwargs
    )


@pytest.fixture
def host_gfx950(monkeypatch):
    """A pretend gfx950 device for the route's check, on CPU tensors."""
    monkeypatch.setattr(fp8_ops, "is_gfx950_device", lambda device: True)


# ── the config: the one new combination and every refusal around it ───────────────────────────────────────────


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: H16, id="tensorwise-delayed-e2m1"),
        pytest.param(
            lambda: dataclasses.replace(H16, fp4_backward=Float4QuantConfig()), id="default-fp4_backward"
        ),
        pytest.param(lambda: _mx(dgrad_format=F4, wgrad_format=F4), id="mx_blockwise-e2m1 (#826)"),
        pytest.param(
            lambda: Float8QuantConfig(strategy=ScalingStrategy.DELAYED), id="tensorwise-delayed (#721)"
        ),
        pytest.param(lambda: Float8QuantConfig(), id="default"),
    ],
)
def test_the_accepted_configs(make):
    config = make()
    assert config.mxfp4_backward() == (config.dgrad_format == F4)
    source, globals_ = (
        config.__fx_repr__()
    )  # a config that holds a config must round-trip through torch.compile
    assert eval(source, dict(globals_)) == config
    assert hash(config) == hash(dataclasses.replace(config))


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        # the new combination needs DELAYED, E4M3 and a recipe without knobs
        (dict(), ValueError, "needs strategy=DELAYED"),
        (dict(strategy=ScalingStrategy.DELAYED, format=Format.E5M2), ValueError, "needs format=E4M3"),
        (dict(strategy=ScalingStrategy.DELAYED, format=Format.HYBRID), ValueError, "needs format=E4M3"),
        (
            dict(strategy=ScalingStrategy.DELAYED, fp4_backward=Float4QuantConfig(use_gradient_sr=True)),
            ValueError,
            "no knobs",
        ),
        (
            dict(strategy=ScalingStrategy.DELAYED, fp4_backward=Float4QuantConfig(scale_rounding_mode=1)),
            ValueError,
            "no knobs",
        ),
        (
            dict(
                strategy=ScalingStrategy.DELAYED,
                fp4_backward=Float4QuantConfig(default_backend=BackendType.FLYDSL),
            ),
            ValueError,
            "no knobs",
        ),
        (dict(strategy=ScalingStrategy.DELAYED, scale_dtype=ScaleDtype.E8M0), AssertionError, "FP32 scales"),
        # the rest of #826's and #721's refusals stay
        (
            dict(granularity=ScalingGranularity.ROWWISE, strategy=ScalingStrategy.DELAYED),
            ValueError,
            r"MX_BLOCKWISE \(gemm_fp4's recipe\) and TENSORWISE",
        ),
        (
            dict(granularity=ScalingGranularity.BLOCKWISE, block_size=128),
            ValueError,
            r"MX_BLOCKWISE \(gemm_fp4's recipe\) and TENSORWISE",
        ),
    ],
)
def test_the_refusals_of_the_new_combination_and_its_neighbours(kwargs, error, match):
    with pytest.raises(error, match=match):
        Float8QuantConfig(dgrad_format=F4, wgrad_format=F4, **kwargs)


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        (dict(strategy=ScalingStrategy.DELAYED, dgrad_format=F4), ValueError, "dgrad_format =="),
        (dict(strategy=ScalingStrategy.DELAYED, wgrad_format=F4), ValueError, "dgrad_format =="),
        (dict(dgrad_format=Format.E4M3, wgrad_format=Format.E4M3), ValueError, "None or E2M1_X2"),
        (dict(strategy=ScalingStrategy.DELAYED, fp4_backward=Float4QuantConfig()), ValueError, "only read"),
        (
            dict(
                granularity=ScalingGranularity.MX_BLOCKWISE,
                block_size=32,
                scale_dtype=ScaleDtype.E8M0,
                strategy=ScalingStrategy.DELAYED,
            ),
            AssertionError,
            "TENSORWISE",
        ),
    ],
)
def test_the_refusals_that_did_not_change(kwargs, error, match):
    with pytest.raises(error, match=match):
        Float8QuantConfig(**kwargs)


def test_the_mx_blockwise_recipe_of_826_is_unchanged():
    with pytest.raises(ValueError, match="HYBRID"):
        _mx(format=Format.HYBRID, dgrad_format=F4, wgrad_format=F4)
    assert _mx(
        dgrad_format=F4, wgrad_format=F4, fp4_backward=Float4QuantConfig(use_gradient_sr=True)
    ).mxfp4_backward()


@pytest.mark.parametrize(
    "op", [grouped_gemm_fp8, grouped_mlp_fp8], ids=["grouped_gemm_fp8", "grouped_mlp_fp8"]
)
def test_the_grouped_ops_refuse_the_new_combination(op):
    """A config shared between dense and grouped layers must not give MXFP4 gradients on one and FP8 on the other."""
    with pytest.raises(ValueError, match="dense gemm_fp8 only"):
        op(*([None] * (3 if op is grouped_gemm_fp8 else 5)), config=H16)


# ── the route, on the host ────────────────────────────────────────────────────────────────────────────────────


class _Ops:
    """The kernels the route reaches, stubbed on the CPU, and a record of every call. The pack raises its ``amax`` to the
    abs-max in place, as the real op does, with a scale or without."""

    def __init__(self, monkeypatch):
        self.calls = []
        monkeypatch.setattr(fp8_ops, "quantize_fp8_mxfp4_h16_dual_impl", self.dual)
        monkeypatch.setattr(fp8_ops, "gemm_fp8_impl", self.gemm)
        monkeypatch.setattr(fp8_ops, "gemm_mxfp4_h16_bwd_impl", self.bwd)

    def named(self, name):
        return [c for c in self.calls if c[0] == name]

    def dual(self, x, scale, amax, pack_col):
        """One operand: a cast (``("cast", shape, scale, amax)``) and, when asked, its column pack (``("col", shape)``)."""
        self.calls.append(("cast", tuple(x.shape), scale, amax))
        if amax is not None:
            amax.copy_(torch.maximum(amax, x.detach().abs().amax().float()))
        scale_inv = torch.ones(()) if scale is None else 1.0 / scale
        q = torch.zeros(x.shape, dtype=float8_e4m3)
        if not pack_col:
            empty = torch.zeros(0, dtype=torch.uint8)
            return q, scale_inv, empty, empty.clone()
        self.calls.append(("col", tuple(x.shape)))
        r, c = x.shape
        return (
            q,
            scale_inv,
            torch.zeros(c, r // 2, dtype=torch.uint8),
            torch.zeros(c, r // 32, dtype=torch.uint8),
        )

    def gemm(self, a, a_si, trans_a, b, b_si, trans_b, out_dtype, trans_c, *, granularity, default_backend):
        self.calls.append(
            ("gemm", tuple(a.shape), tuple(b.shape), trans_a, trans_b, out_dtype, default_backend)
        )
        return torch.zeros(a.shape[0], b.shape[0], dtype=out_dtype)

    def col(self, x):
        self.calls.append(("col", tuple(x.shape)))
        r, c = x.shape
        return torch.zeros(c, r // 2, dtype=torch.uint8), torch.zeros(c, r // 32, dtype=torch.uint8)

    def bwd(self, grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad):
        self.calls.append(
            ("bwd", tuple(grad_out.shape), tuple(w_col.shape), tuple(x_col.shape), want_dgrad, want_wgrad)
        )
        m, n = grad_out.shape
        k = w_col.shape[0] if want_dgrad else x_col.shape[0]
        return (
            grad_out.new_ones((m, k)) if want_dgrad else grad_out.new_empty((0,)),
            grad_out.new_ones((n, k)) if want_wgrad else grad_out.new_empty((0,)),
        )


class _PreQuantized:
    """Stands for a ``QuantizedTensor`` operand: the route refuses it by type before it reads anything."""


def _state(recipe=None, config=H16, **kwargs):
    return make_forward_state(recipe or DelayedScaling(), config, CPU, **kwargs)


def _gemm(x, w, state, **kwargs):
    return fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16, scaling_state=state, **kwargs)


@pytest.mark.parametrize(
    "case, error, match",
    [
        ("no_state", ValueError, "takes a scaling_state with a ScalingStrategy.DELAYED config and only then"),
        ("plain_state", TypeError, "make_forward_state"),
        ("other_format", ValueError, "scaling_state was made for format"),
        ("input_only_state", ValueError, "made for operands=\\('input',\\)"),
        ("quantized_operand", ValueError, "pre-quantized operands are not supported"),
        ("trans_a", ValueError, "trans_a=False and trans_b=True"),
        ("trans_b_false", ValueError, "trans_a=False and trans_b=True"),
        ("fuse_bgrad", ValueError, "fuse_bgrad_accum_pattern"),
        ("out_dtype", ValueError, "bf16 output"),
        ("state_device", ValueError, "scaling_state is on"),
        ("k_not_256", ValueError, "N and K must be multiples of 256"),
        ("n_not_256", ValueError, "N and K must be multiples of 256"),
        # 0 is a multiple of 256: a zero N was refused only by the weight's cast, after the activation's had run
        ("n_zero", ValueError, "N and K must be positive multiples of 256.*N=0 K=512"),
        ("k_zero", ValueError, "N and K must be positive multiples of 256.*N=256 K=0"),
        ("fp16", ValueError, "operands must be bf16"),
        ("k_mismatch", ValueError, "K mismatch"),
        ("m_zero", ValueError, "M must be positive"),
    ],
)
def test_every_refusal_of_the_route_comes_before_any_kernel(host_gfx950, monkeypatch, case, error, match):
    ops = _Ops(monkeypatch)
    recipe = DelayedScaling()
    x, w, state = _t(300, 512), _t(256, 512), _state(recipe)
    kwargs = dict(trans_a=False, trans_b=True)
    if case == "no_state":
        state = None
    elif case == "plain_state":
        state = recipe.make_state(Float8QuantConfig(strategy=ScalingStrategy.DELAYED), CPU)
    elif case == "other_format":
        state = make_forward_state(
            recipe, Float8QuantConfig(format=Format.E5M2, strategy=ScalingStrategy.DELAYED), CPU
        )
    elif case == "input_only_state":
        state = _state(recipe, operands=("input",))
    elif case == "quantized_operand":
        monkeypatch.setattr(fp8_ops, "QuantizedTensor", _PreQuantized)
        x = _PreQuantized()
    elif case == "trans_a":
        kwargs["trans_a"] = True
    elif case == "trans_b_false":
        kwargs["trans_b"] = False
    elif case == "fuse_bgrad":
        kwargs["fuse_bgrad_accum_pattern"] = "megatron"
    elif case == "out_dtype":
        kwargs["out_dtype"] = torch.float32
    elif case == "state_device":
        state = make_forward_state(recipe, H16, torch.device("meta"))
    elif case == "k_not_256":
        x, w = _t(300, 384), _t(256, 384)
    elif case == "n_not_256":
        w = _t(384, 512)
    elif case == "n_zero":
        w = _t(0, 512)
    elif case == "k_zero":
        x, w = _t(300, 0), _t(256, 0)
    elif case == "fp16":
        x = _t(300, 512, dtype=torch.float16)
    elif case == "k_mismatch":
        w = _t(256, 768)
    elif case == "m_zero":
        x = _t(0, 512)
    with pytest.raises(error, match=match):
        fp8_ops.gemm_fp8(x, w, config=H16, scaling_state=state, **kwargs)
    assert ops.calls == []


def test_a_device_that_is_not_gfx950_is_refused_before_any_kernel(monkeypatch):
    ops = _Ops(monkeypatch)
    with pytest.raises(RuntimeError, match="requires a gfx950 device"):
        _gemm(_t(300, 512), _t(256, 512), _state())
    assert ops.calls == []


def test_the_route_is_taken_for_the_new_combination_only(monkeypatch):
    seen = []
    monkeypatch.setattr(fp8_ops, "_gemm_fp8_mxfp4_h16", lambda *args: seen.append(args) or "h16")
    monkeypatch.setattr(
        fp8_ops.FP8GemmTensorFunction,
        "apply",
        classmethod(lambda cls, *args: seen.append(args) or "tensorwise"),
    )
    a, b = _t(256, 512), _t(256, 512)
    state = _state()
    assert fp8_ops.gemm_fp8(a, b, trans_b=True, config=H16, scaling_state=state) == "h16"
    assert seen[-1][5] is H16 and seen[-1][7] is state
    assert fp8_ops.gemm_fp8(a, b, trans_b=True) == "tensorwise"  # the default config never reaches it
    delayed = Float8QuantConfig(strategy=ScalingStrategy.DELAYED)
    plain = DelayedScaling().make_state(delayed, CPU)
    assert (
        fp8_ops.gemm_fp8(a, b, trans_b=True, config=delayed, scaling_state=plain) == "tensorwise"
    )  # nor #721's
    assert len(seen) == 3


def test_a_plain_state_with_the_new_config_is_refused_by_the_route_not_run_as_an_fp8_backward(
    host_gfx950, monkeypatch
):
    ops = _Ops(monkeypatch)
    monkeypatch.setattr(
        fp8_ops.FP8GemmTensorFunction,
        "apply",
        classmethod(lambda cls, *a: pytest.fail("the all-FP8 function ran")),
    )
    plain = DelayedScaling().make_state(Float8QuantConfig(strategy=ScalingStrategy.DELAYED), CPU)
    with pytest.raises(TypeError, match="ForwardDelayedScalingState"):
        _gemm(_t(256, 512), _t(256, 512), plain)
    assert ops.calls == []


# ── the route against a real recipe: what the casts see, call by call ─────────────────────────────────────────


def test_the_casts_see_the_scales_and_amaxes_of_the_state_call_by_call(host_gfx950, monkeypatch):
    ops = _Ops(monkeypatch)
    recipe = DelayedScaling()
    state = _state(recipe)
    prev_amax = None
    seen = []
    for step, scale in enumerate((2.0, 4.0, 3.0)):
        x, w = _t(300, 512) * scale, _t(256, 512)
        ops.calls.clear()
        with torch.no_grad():
            out = _gemm(x, w, state)
        cast_x, cast_w = ops.named("cast")
        seen.append(
            (cast_x[2] is not None, cast_x[3] is not None, cast_w[2] is not None, cast_w[3] is not None)
        )
        assert out.shape == (300, 256) and out.dtype == BF16
        if step > 0:
            # ready: the casts get the state's own scale and amax tensors, and the cast raises the amax in place
            assert cast_x[2] is state.scale[0] and cast_x[3] is state.amax[0]
            assert cast_w[2] is state.scale[1] and cast_w[3] is state.amax[1]
            assert torch.equal(state.scale[0], torch.tensor(FP8_MAX) / prev_amax)
        # what this call recorded is the abs-max of what it cast (the padded activation: the zero rows add nothing)
        assert float(state.amax[0]) == float(x.abs().amax()) and float(state.amax[1]) == float(w.abs().amax())
        prev_amax = state.amax[0].clone()
        recipe.step()
        assert state.ready and recipe._waiting == [] and recipe._ready_poll is None
    # the first call casts dynamically (no scale passed, the amax given to be recorded beside the cast), the next two with
    # the scale
    assert seen == [(False, True, False, True)] + [(True, True, True, True)] * 2


def test_the_output_gradient_slot_is_never_passed_to_a_cast_or_changed(host_gfx950, monkeypatch):
    ops = _Ops(monkeypatch)
    recipe = DelayedScaling()
    state = _state(recipe)
    state.scale[2].fill_(7.0)  # values no cast should ever see
    for _ in range(3):
        state.amax[2].fill_(float("inf"))
        x, w = _t(256, 512).requires_grad_(), _t(256, 512).requires_grad_()
        out = _gemm(x, w, state)
        out.backward(torch.ones_like(out))
        assert torch.isinf(state.amax[2])  # neither the forward nor the backward recorded into it
        recipe.step()
    slot = (state.scale[2], state.amax[2])
    for call in ops.named("cast"):
        assert all(arg is not t for arg in call[2:] for t in slot)
    assert float(state.scale[2]) == 7.0  # step() found no usable amax for it and kept the scale
    assert state._ready == (True, True, True)


def test_a_deep_copy_casts_dynamically_and_records_nothing(host_gfx950, monkeypatch):
    import copy

    ops = _Ops(monkeypatch)
    recipe = DelayedScaling()
    state = _state(recipe)
    _gemm(_t(256, 512), _t(256, 512), state)
    recipe.step()
    clone = copy.deepcopy(state)
    assert isinstance(clone, ForwardDelayedScalingState)
    ops.calls.clear()
    _gemm(_t(256, 512), _t(256, 512), clone)
    assert [(c[2], c[3]) for c in ops.named("cast")] == [(None, None), (None, None)]
    assert float(clone.amax[0]) == 0.0


def test_a_ready_operand_that_does_not_record_this_step_passes_no_amax(host_gfx950, monkeypatch):
    ops = _Ops(monkeypatch)
    recipe = DelayedScaling(refresh_interval=2)
    state = _state(recipe)
    seen = []
    for _ in range(3):
        ops.calls.clear()
        _gemm(_t(256, 512), _t(256, 512), state)
        seen.append([(c[2] is not None, c[3] is not None) for c in ops.named("cast")])
        recipe.step()
    # (scale passed, amax passed): the first call is dynamic and records, the second is ready and the interval skips its
    # record, the third records
    assert seen == [[(False, True)] * 2, [(True, False)] * 2, [(True, True)] * 2]


# ── the autograd function on the stubbed ops ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("m", [300, 256])
def test_forward_pads_m_casts_the_padded_activation_and_slices_back(host_gfx950, monkeypatch, m):
    ops = _Ops(monkeypatch)
    mp = 512 if m == 300 else 256
    x, w = _t(m, 512), _t(256, 512)
    out = _gemm(x, w, _state())
    assert out.shape == (m, 256) and out.dtype == BF16
    assert ops.named("cast")[0][1] == (mp, 512) and ops.named("cast")[1][1] == (256, 512)
    assert ops.named("gemm") == [("gemm", (mp, 512), (256, 512), False, True, BF16, BackendType.FLYDSL.value)]
    assert (
        ops.named("col") == [] and ops.named("bwd") == []
    )  # no gradient wanted: no column pack, no backward


@pytest.mark.parametrize(
    "wants, packs",
    [
        ((True, True), [("col", (512, 512)), ("col", (256, 512))]),
        ((True, False), [("col", (256, 512))]),
        ((False, True), [("col", (512, 512))]),
    ],
)
def test_backward_packs_only_what_it_reads_and_returns_only_the_gradients_it_was_asked_for(
    host_gfx950, monkeypatch, wants, packs
):
    ops = _Ops(monkeypatch)
    m, n, k = 300, 256, 512
    x, w = _t(m, k).requires_grad_(wants[0]), _t(n, k).requires_grad_(wants[1])
    out = _gemm(x, w, _state())
    assert (
        ops.named("col") == packs
    )  # packed with the casts: the padded activation's (wgrad), then the weight's (dgrad)
    out.backward(torch.ones_like(out))
    (call,) = ops.named("bwd")
    assert call[1] == (m, n) and call[4:] == wants
    assert (x.grad is not None) == wants[0] and (w.grad is not None) == wants[1]
    assert (x.grad is None or x.grad.shape == (m, k)) and (w.grad is None or w.grad.shape == (n, k))


def test_no_grad_and_no_requires_grad_save_and_run_no_backward(host_gfx950, monkeypatch):
    ops = _Ops(monkeypatch)
    x, w = _t(256, 512), _t(256, 512)
    _gemm(x, w, _state())
    with torch.no_grad():
        _gemm(x.requires_grad_(), w.requires_grad_(), _state())
    assert ops.named("col") == [] and ops.named("bwd") == []


def test_float8_linear_refuses_the_new_combination_and_points_to_gemm_fp8():
    """``Float8Linear`` makes plain states and evaluates with a DYNAMIC copy of its config, which this config refuses: it
    says so and names the way to run the combination, in the constructor, ``from_float`` and a config assignment."""
    from primus_turbo.pytorch.modules import Float8Linear

    match = "does not take a TENSORWISE config with an E2M1_X2.*make_forward_state"
    with pytest.raises(ValueError, match=match):
        Float8Linear(512, 256, config=H16, delayed_scaling=DelayedScaling(), device="cpu")
    with pytest.raises(ValueError, match=match):  # also without the recipe the DELAYED config asks for
        Float8Linear(512, 256, config=H16, device="cpu")
    linear = torch.nn.Linear(512, 256, device="cpu")
    with pytest.raises(ValueError, match=match):
        Float8Linear.from_float(linear, config=H16, delayed_scaling=DelayedScaling())
    assert type(linear) is torch.nn.Linear  # validated before the class changed
    plain = Float8Linear(512, 256, device="cpu")
    with pytest.raises(ValueError, match=match):
        plain.config = H16
    assert plain.config.granularity == ScalingGranularity.TENSORWISE and plain.scaling_state is None


# ── GPU (gfx950) ──────────────────────────────────────────────────────────────────────────────────────────────

needs_gpu = pytest.mark.skipif(not GPU, reason="needs a gfx950 GPU")


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _gpu_inputs(m, n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=BF16, generator=g)
    w = torch.randn(n, k, device="cuda", dtype=BF16, generator=g) * 0.05
    return x, w


def _gpu_state(recipe=None):
    return make_forward_state(recipe or DelayedScaling(), H16, "cuda")


def _check_against_the_fp32_linear(m, n, k, steps=3):
    """The first call casts dynamically, the later ones with the scales ``recipe.step()`` found: all of them are an FP8
    forward and an MXFP4 backward of the fp32 linear."""
    recipe = DelayedScaling()
    state = _gpu_state(recipe)
    for step in range(steps):
        x, w = _gpu_inputs(m, n, k, seed=step)
        x.requires_grad_()
        w.requires_grad_()
        g = torch.randn(m, n, device="cuda", dtype=BF16)
        xr, wr = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
        (xr @ wr.T).backward(g.float())
        out = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16, scaling_state=state)
        out.backward(g)
        recipe.step()
        assert out.shape == (m, n) and out.dtype == BF16
        assert _cos(out, (xr @ wr.T)) > 0.99  # E4M3 x E4M3, tensorwise
        assert _cos(x.grad, xr.grad) > 0.95 and _cos(w.grad, wr.grad) > 0.95  # MXFP4 backward
    assert state.ready


@needs_gpu
@pytest.mark.parametrize("m", [256, 300, 4096])
def test_gpu_forward_and_gradients_match_the_fp32_linear(m):
    _check_against_the_fp32_linear(m, 512, 2048)


@needs_gpu
def test_gpu_n_and_k_need_only_be_multiples_of_256():
    """K = 1280 and N = 768 are multiples of 256 and of neither 512 nor 1024: the tiles of the packers and the GEMMs."""
    _check_against_the_fp32_linear(300, 768, 1280)


@needs_gpu
def test_gpu_the_first_call_is_the_existing_tensorwise_forward_bit_for_bit():
    """Not ready, the operands cast dynamically: the forward is the one ``gemm_fp8`` runs for a DYNAMIC tensorwise config
    on FlyDSL, and the state has recorded the abs-max of each operand."""
    m, n, k = 512, 512, 1024
    x, w = _gpu_inputs(m, n, k, seed=3)
    state = _gpu_state()
    ours = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16, scaling_state=state)
    today = fp8_ops.gemm_fp8(x, w, trans_b=True, config=Float8QuantConfig(default_backend=BackendType.FLYDSL))
    assert torch.equal(ours, today)
    assert float(state.amax[0]) == float(x.float().abs().amax()) and float(state.amax[1]) == float(
        w.float().abs().amax()
    )
    assert float(state.amax[2]) == 0.0


@needs_gpu
def test_gpu_the_delayed_protocol_on_the_real_cast():
    """Call t casts with ``448 / amax`` of call t-1 (the first with its own amax), records its own amax, and the recipe's
    step() turns it into the next scale."""
    m, n, k = 512, 512, 1024
    recipe = DelayedScaling()
    state = _gpu_state(recipe)
    assert not state.ready
    prev = None
    for step in range(4):
        x, w = _gpu_inputs(m, n, k, seed=10 + step)
        x = x * (1 + step)
        scales = (state.scale[0].clone(), state.scale[1].clone())
        out = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16, scaling_state=state)
        assert float(state.amax[0]) == float(x.float().abs().amax())
        recipe.step()
        assert state.ready and recipe._waiting == []
        assert torch.equal(state.scale[0], torch.tensor(FP8_MAX, device="cuda") / x.float().abs().amax())
        used_x = scales[0] if prev is not None else state.scale[0]
        used_w = scales[1] if prev is not None else state.scale[1]
        x_fp8 = (x.float() * used_x).clamp(-FP8_MAX, FP8_MAX).to(float8_e4m3)
        w_fp8 = (w.float() * used_w).clamp(-FP8_MAX, FP8_MAX).to(float8_e4m3)
        ref = (x_fp8.float() @ w_fp8.float().T) / (used_x * used_w)
        assert _cos(out, ref) > 0.9999
        prev = scales


@needs_gpu
def test_gpu_a_recomputed_forward_is_bitwise_the_first_and_the_slot_of_the_gradient_is_untouched():
    """Scales change only in ``step()``, so a second forward between two steps (activation checkpointing, a replay) casts
    as the first did and records the same maximum."""
    m, n, k = 512, 512, 1024
    recipe = DelayedScaling()
    state = _gpu_state(recipe)
    x, w = _gpu_inputs(m, n, k, seed=1)
    fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16, scaling_state=state)
    recipe.step()
    first = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16, scaling_state=state)
    amax = state.amax[0].clone()
    again = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16, scaling_state=state)
    assert torch.equal(first, again) and torch.equal(state.amax[0], amax)
    xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
    fp8_ops.gemm_fp8(xg, wg, trans_b=True, config=H16, scaling_state=state).backward(
        torch.ones(m, n, device="cuda", dtype=BF16)
    )
    recipe.step()
    assert float(state.scale[2]) == 1.0 and float(state.amax[2]) == 0.0 and state._ready == (True, True, True)


@needs_gpu
def test_gpu_the_padding_of_m_is_zero_rows_and_changes_nothing_else():
    n, k = 512, 1024
    x, w = _gpu_inputs(300, n, k, seed=4)
    out = fp8_ops.gemm_fp8(x, w, trans_b=True, config=H16, scaling_state=_gpu_state())
    padded = torch.cat([x, torch.zeros(212, k, device="cuda", dtype=BF16)])
    out_padded = fp8_ops.gemm_fp8(padded, w, trans_b=True, config=H16, scaling_state=_gpu_state())
    assert torch.equal(out, out_padded[:300])
