###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_turbo.flydsl.utils.launch_cache``: one ``flyc.compile`` per key, a key that covers what
the trace bakes in, and no direct ``@flyc.jit`` call on a cache hit.

The FlyDSL-backed GELU, adaLN, flex attention and DiT q/k norm + RoPE backward ops launch through it too:
calling a ``@flyc.jit`` function directly re-traces its Python body on every call (about 8-35 ms of host time
per op call on gfx950), however warm the kernel cache is. Their tests check that each op's launcher has a
compiled object after its first call and that repeating the call with the same shapes adds none; the autotuned
QKV RoPE and SwiGLU launchers are checked the same way through ``deep_ep.launch_cache.run_autotuned``."""

import functools
import inspect

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch
from flydsl.compiler.jit_function import JitFunction
from flydsl.compiler.kernel_function import CompilationContext

from primus_turbo.flydsl.activation import gelu_kernel
from primus_turbo.flydsl.deep_ep import launch_cache as ep_launch_cache
from primus_turbo.flydsl.normalization import adaln_modulate_kernel, gated_residual_adaln_kernel
from primus_turbo.flydsl.rope import dit_qk_norm_rope_kernel, rope_kernel
from primus_turbo.flydsl.utils import launch_cache, swiglu_kernel
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
)
from primus_turbo.pytorch.kernels.flex_attention import flex_attention_flydsl_impl
from primus_turbo.pytorch.ops import dit_qk_norm_rope, flex_attention
from primus_turbo.pytorch.ops.activation import linear_gelu
from primus_turbo.pytorch.ops.normalization import adaln_modulate, gated_residual_adaln
from tests.pytorch.ops.determinism_helper import require_gfx950
from tests.pytorch.ops.test_mega_moe_activation import _make_pool

_THREADS = 64


@functools.lru_cache(maxsize=None)
def _axpb_kernel(scale: int):
    @flyc.kernel(known_block_size=[_THREADS, 1, 1])
    def axpb(X: fx.Tensor, Y: fx.Tensor, b: fx.Int32):
        i = fx.block_idx.x * fx.Int32(_THREADS) + fx.thread_idx.x
        v = buffer_load(create_buffer_resource(X, max_size=True), i, vec_width=1, dtype=fx.T.i32)
        buffer_store(v * fx.Int32(scale) + b, create_buffer_resource(Y, max_size=True), i)

    return axpb


@flyc.jit
def _launch_axpb(X, Y, b, grid, scale: fx.Constexpr[int], stream: fx.Stream, extra: fx.Constexpr[int] = 0):
    _axpb_kernel(scale + extra)(X, Y, b).launch(grid=(grid, 1, 1), block=(_THREADS, 1, 1), stream=stream)


@pytest.fixture
def compiles(monkeypatch):
    """Every flyc.compile the launch cache makes, and a fresh cache."""
    made = []
    compile = flyc.compile

    def counted(launch, *args):
        made.append(args)
        return compile(launch, *args)

    monkeypatch.setattr(launch_cache.flyc, "compile", counted)
    monkeypatch.setattr(launch_cache, "_COMPILED", {})
    return made


@pytest.fixture
def direct_calls(monkeypatch):
    """Top-level calls of a @flyc.jit function. flydsl 0.3.4 compiles through one, 0.5 does not."""
    from flydsl._mlir import ir

    calls = []
    call = JitFunction.__call__

    def counted(self, *args, **kwargs):
        if ir.Context.current is None:
            calls.append(self)
        return call(self, *args, **kwargs)

    monkeypatch.setattr(JitFunction, "__call__", counted)
    return calls


def _run(n, scale, b=7, **kwargs):
    x = torch.randint(-1000, 1000, (n,), dtype=torch.int32, device="cuda")
    y = torch.empty_like(x)
    grid = n // _THREADS
    stream = torch.cuda.current_stream()
    if kwargs:
        launch_cache.run_launcher(_launch_axpb, x, y, b, grid, scale, stream=stream, **kwargs)
    else:
        launch_cache.run_launcher(_launch_axpb, x, y, b, grid, scale, stream)
    torch.cuda.synchronize()
    return x, y


def test_one_compile_per_key(compiles, direct_calls):
    for n in (64, 256, 64 * 1024):  # a bare tensor compiles layout-dynamic, b and grid are runtime
        x, y = _run(n, 3)
        torch.testing.assert_close(y, x * 3 + 7)
    assert len(compiles) == 1
    x, y = _run(128, 5)  # a Constexpr value is baked into the trace
    torch.testing.assert_close(y, x * 5 + 7)
    assert len(compiles) == 2
    for _ in range(10):
        x, y = _run(128, 5, b=-2)
        torch.testing.assert_close(y, x * 5 - 2)
    assert len(compiles) == 2
    # only the compiles themselves may go through JitFunction.__call__
    assert len(direct_calls) <= len(compiles)


def test_kwargs_and_defaults(compiles):
    x, y = _run(64, 3, extra=2)
    torch.testing.assert_close(y, x * 5 + 7)
    x, y = _run(64, 3, extra=0)  # the default, spelled out: same key as leaving it out
    torch.testing.assert_close(y, x * 3 + 7)
    x, y = _run(64, 3)
    torch.testing.assert_close(y, x * 3 + 7)
    assert len(compiles) == 2


def test_compile_runs_the_launch_once(compiles):
    """The miss is the launch: an accumulating kernel would fold a second run into its output."""
    x = torch.zeros(64, dtype=torch.int32, device="cuda")
    y = torch.zeros_like(x)
    stream = torch.cuda.current_stream()
    launch_cache.run_launcher(_launch_axpb, y, y, 1, 1, 1, stream)  # y = y * 1 + 1
    torch.cuda.synchronize()
    torch.testing.assert_close(y, x + 1)
    launch_cache.run_launcher(_launch_axpb, y, y, 1, 1, 1, stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, x + 2)

    cache = {}
    launch_cache.run_compiled(cache, "k", _launch_axpb, y, y, 1, 1, 1, stream, 0)
    torch.cuda.synchronize()
    torch.testing.assert_close(y, x + 3)
    assert len(cache) == 1


def test_key():
    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    stream = None
    base = launch_cache.launch_key(_launch_axpb, (x, x, 1, 1, 3, stream, 0))
    assert (
        launch_cache.launch_key(
            _launch_axpb, (torch.zeros(16, 2, dtype=torch.bfloat16),) * 2 + (2, 9, 3, stream, 0)
        )
        == base
    )
    assert launch_cache.launch_key(_launch_axpb, (x, x, 1, 1, 4, stream, 0)) != base  # Constexpr
    assert launch_cache.launch_key(_launch_axpb, (x.float(), x, 1, 1, 3, stream, 0)) != base  # dtype
    assert launch_cache.launch_key(_launch_axpb, (x.flatten(), x, 1, 1, 3, stream, 0)) != base  # rank
    assert launch_cache.launch_key(_launch_axpb, (x.t(), x, 1, 1, 3, stream, 0)) != base  # unit-stride axis
    assert launch_cache.launch_key(_launch_axpb, (x, x, True, 1, 3, stream, 0)) != base  # i1 vs i32
    with CompilationContext.compile_hints({"waves_per_eu": 2}):
        assert launch_cache.launch_key(_launch_axpb, (x, x, 1, 1, 3, stream, 0)) != base
    static = launch_cache.launch_key(_launch_axpb, (flyc.from_torch_tensor(x), x, 1, 1, 3, stream, 0))
    assert static != base
    assert static != launch_cache.launch_key(
        _launch_axpb,
        (flyc.from_torch_tensor(torch.zeros(4, 16, dtype=torch.bfloat16)), x, 1, 1, 3, stream, 0),
    )


def test_graph_capture(compiles):
    x = torch.randint(-1000, 1000, (256,), dtype=torch.int32, device="cuda")
    y = torch.empty_like(x)
    stream = torch.cuda.Stream()
    _run(256, 3)  # compiled before the capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        launch_cache.run_launcher(_launch_axpb, x, y, 7, 4, 3, torch.cuda.current_stream())
    for _ in range(3):
        x.copy_(torch.randint_like(x, -1000, 1000))
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y, x * 3 + 7)
    assert len(compiles) == 1


def test_plain_callable_passes_through():
    seen = []
    launch_cache.run_launcher(lambda *a, **k: seen.append((a, k)), 1, 2, k=3)
    assert seen == [((1, 2), {"k": 3})]


def _bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _has_compiled(launcher) -> bool:
    return any(isinstance(key, tuple) and key[0] is launcher for key in launch_cache._COMPILED)


def _check_cached(launcher, call):
    call()  # compiles, or hits an earlier test's entry
    assert _has_compiled(launcher), "the op did not launch through run_launcher"
    n_compiled = len(launch_cache._COMPILED)
    call()  # same shapes: no new compiled object
    assert len(launch_cache._COMPILED) == n_compiled


def test_linear_gelu_forward_backward_use_cached_launch():
    require_gfx950("the FlyDSL GELU")
    x, w, b, prefix = _bf16(2048, 128), _bf16(3072, 128), _bf16(3072), _bf16(2048, 3072)

    def call():
        out = linear_gelu(x, w, b, prefix)
        out.backward(torch.ones_like(out))

    for t in (x, w, b, prefix):
        t.requires_grad_(True)
    _check_cached(gelu_kernel._compiled_fwd, call)


def test_adaln_modulate_forward_backward_use_cached_launch():
    require_gfx950("the FlyDSL adaLN modulation")
    x_txt, x_img = _bf16(1, 128, 3072), _bf16(1, 256, 3072)
    scale, shift = _bf16(1, 3072), _bf16(1, 3072)
    for t in (x_txt, x_img, scale, shift):
        t.requires_grad_(True)

    def call():
        r_txt, r_img, y = adaln_modulate(x_txt, x_img, scale, shift, 1e-6)
        (y.sum() + r_txt.sum() + r_img.sum()).backward()

    _check_cached(adaln_modulate_kernel._compiled_fwd, call)
    assert _has_compiled(adaln_modulate_kernel._compiled_bwd)


def test_gated_residual_adaln_forward_backward_use_cached_launch():
    require_gfx950("the FlyDSL gated residual + adaLN")
    streams = [_bf16(1, 256, 3072) for _ in range(2)]
    mods = [_bf16(1, 3072) for _ in range(3)]
    x_img, a_img = streams
    g_img, s_img, h_img = mods
    txt_streams = [_bf16(1, 128, 3072) for _ in range(2)]
    txt_mods = [_bf16(1, 3072) for _ in range(3)]
    x_txt, a_txt = txt_streams
    g_txt, s_txt, h_txt = txt_mods
    leaves = (x_img, a_img, g_img, s_img, h_img, x_txt, a_txt, g_txt, s_txt, h_txt)
    for t in leaves:
        t.requires_grad_(True)

    def call():
        outs = gated_residual_adaln(*leaves, 1e-6)
        sum(o.sum() for o in outs).backward()

    _check_cached(gated_residual_adaln_kernel._compiled_fwd, call)
    assert _has_compiled(gated_residual_adaln_kernel._compiled_bwd)


def _dit_qk_norm_rope_stage(B=2, S=128, H=16):
    """Leaves and a call of ``dit_qk_norm_rope`` over two streams with bias, forward and backward (the Flux
    double-stream block); ``B * S`` is one token per block of the backward's grid."""
    D = dit_qk_norm_rope_kernel.D
    img, txt = _bf16(B, S, 3 * H * D), _bf16(B, S, 3 * H * D)
    ws = [(1 + 0.3 * _bf16(D)).requires_grad_() for _ in range(4)]
    biases = [_bf16(3 * H * D).requires_grad_() for _ in range(2)]
    cos, sin = (_bf16(2 * S, D) for _ in range(2))
    img.requires_grad_()
    txt.requires_grad_()

    def call():
        q, k, v = dit_qk_norm_rope(
            img, ws[0], ws[1], cos, sin, 1e-6, layout="bshd", round_normed=False, bias=biases[0],
            txt_qkv=txt, w_txt_q=ws[2], w_txt_k=ws[3], txt_bias=biases[1],
        )  # fmt: skip
        for t in (img, txt, *ws, *biases):
            t.grad = None
        torch.autograd.backward((q, k, v), [torch.ones_like(t) for t in (q, k, v)])
        torch.cuda.synchronize()
        return [t.grad.clone() for t in (img, txt, *ws, *biases)]

    return call


def test_dit_qk_norm_rope_backward_uses_cached_launch(direct_calls):
    """Under FlyDSL 0.5 a direct call of the backward's launcher retraced it to MLIR on every call, many times the
    kernel's run time in host time. The same shapes again must trace nothing."""
    require_gfx950("the FlyDSL DiT q/k norm + RoPE backward")
    call = _dit_qk_norm_rope_stage()
    out = call()  # compiles, or hits an earlier test's entry
    assert _has_compiled(dit_qk_norm_rope_kernel._build()), "the backward did not launch through run_launcher"
    n_compiled = len(launch_cache._COMPILED)
    direct_calls.clear()
    again = call()
    assert len(launch_cache._COMPILED) == n_compiled  # same shapes: no new compiled object
    assert not direct_calls, (
        "the backward launcher ran as a direct @flyc.jit call (a retrace under FlyDSL 0.5)"
    )
    for a, b in zip(out, again):  # and the same bits
        assert torch.equal(a, b)


@pytest.mark.parametrize("nseg", [1, 2])
def test_dit_qk_norm_rope_bwd_launch_hands_its_launcher_to_run_launcher(monkeypatch, nseg):
    """Any GPU arch will do (the module needs one to import, this test does not use it): the launch is one
    ``run_launcher`` call with ``_build()``'s launcher and no keywords, so that no launch pays for a signature
    bind. After the launcher come all of its parameters, in its order: tensors and the stream as the objects
    passed in, scalars by value and type (``n_tok1`` and ``s_src1`` are 0 for one stream)."""
    seen = []
    monkeypatch.setattr(launch_cache, "run_launcher", lambda *args, **kwargs: seen.append((args, kwargs)))
    launcher = dit_qk_norm_rope_kernel._build()

    def distinct(n):  # n tensors, no two the same object, so that a swapped pair of arguments is seen
        return [torch.zeros(1) for _ in range(n)]

    src, dsrc, bias, w = distinct(2), distinct(2), distinct(2), distinct(4)
    dq, dk, dv, cos, sin, part = distinct(6)
    stream = object()
    layout = dict(TS=3, HS=5, QO=7, KO=11, VO=13, NB=17, SB=0, segs=[(256, 19), (512, 23)][:nseg])
    dit_qk_norm_rope_kernel.dit_qk_norm_rope_bwd_launch(
        src[:nseg], dsrc[:nseg], dq, dk, dv, [(w[0], w[1]), (w[2], w[3])][:nseg], cos, sin, part,
        H=29, s_out=31, eps=1e-6, biases=bias[:nseg], bias_grad=False, layout=layout, cs_row_stride=37,
        cs_per_batch=True, round_normed=False, stream=stream,
    )  # fmt: skip
    assert len(seen) == 1
    ((args, kwargs),) = seen
    assert not kwargs, "every argument of the launcher must be positional"
    assert args[0] is launcher
    params = list(inspect.signature(launcher.func).parameters)
    assert len(args) - 1 == len(params)
    got = dict(zip(params, args[1:]))
    last = nseg - 1  # one stream repeats its segment in the launcher's second slot
    objects = dict(
        SRC0=src[0], SRC1=src[last], DSRC0=dsrc[0], DSRC1=dsrc[last], DQ=dq, DK=dk, DV=dv,
        WQ0=w[0], WK0=w[1], WQ1=w[2 * last], WK1=w[2 * last + 1], COS=cos, SIN=sin,
        B0=bias[0], B1=bias[last], PART=part, stream=stream,
    )  # fmt: skip
    scalars = dict(
        H=29, NSEG=nseg, n_tok0=256, s_src0=19, n_tok1=512 * last, s_src1=23 * last, s_out=31, eps=1e-6,
        add_bias=1, bias_grad=0, TS=3, HS=5, QO=7, KO=11, VO=13, NB=17, SB=0, CSS=37, CSB=1, ROUND=0,
    )  # fmt: skip
    assert set(got) == set(objects) | set(scalars)
    for name, obj in objects.items():
        assert got[name] is obj, name
    assert {k: (type(got[k]), got[k]) for k in scalars} == {k: (type(v), v) for k, v in scalars.items()}


def test_flex_attention_forward_backward_use_cached_launch():
    q, k, v = (_bf16(1, 4, 384, 64).requires_grad_(True) for _ in range(3))

    def call():
        out = flex_attention(q, k, v, kernel_options={"BACKEND": "FLYDSL"})
        out.backward(torch.ones_like(out))

    def caches():
        kernels = (
            *flex_attention_flydsl_impl._FORWARDS.values(),
            *flex_attention_flydsl_impl._BACKWARDS.values(),
        )
        return [kernel._compiled for kernel in kernels]

    call()
    assert caches() and all(caches()), "flex attention did not launch through run_launcher_cached"
    n_compiled = sum(map(len, caches()))
    call()
    assert sum(map(len, caches())) == n_compiled


def _has_autotuned(tuner) -> bool:
    return any(
        key[0] == id(tuner) and entry[1] is not None for key, entry in ep_launch_cache._AUTOTUNED.items()
    )


def _check_autotuned(tuners, call):
    out = call()  # tunes and compiles, or hits an earlier test's entry
    for tuner in tuners:
        assert _has_autotuned(tuner), f"{tuner.fn.func.__name__} did not launch through run_autotuned"
    n_compiled = len(ep_launch_cache._AUTOTUNED)
    again = call()  # same shapes: no new compiled object, same bits
    assert len(ep_launch_cache._AUTOTUNED) == n_compiled
    for a, b in zip(out, again):
        assert torch.equal(a, b)
    return out


@pytest.mark.parametrize("npg", [4, 8])  # Llama 3.1 8B (32 heads / 8 groups), Llama 2 70B (64 / 8)
def test_qkv_rope_forward_backward_use_cached_launch(npg):
    """The MLPerf Llama RoPE: under FlyDSL 0.5 each direct call of its autotuned launchers cost 9 ms forward and
    18 ms backward of host time on MI355X, about 3x the step time of Llama 2 70B LoRA."""
    require_gfx950("the FlyDSL QKV RoPE")
    S, B, NG, D = 1024, 2, 8, rope_kernel._D
    qkv = _bf16(S, B, NG, (npg + 2) * D)
    freqs = torch.randn(S, 1, 1, D, device="cuda", dtype=torch.float32)
    split = [npg * D, D, D]

    def call():
        q, k, v = rope_kernel.flydsl_qkv_rope_forward(qkv, freqs, freqs, split)
        return q, k, v, rope_kernel.flydsl_qkv_rope_backward(q, k, v, freqs, freqs, split)

    q, k, v, g = _check_autotuned(
        [
            rope_kernel._compiled_rope_qkv_merged,
            rope_kernel._compiled_rope_bwd_rotate,
            rope_kernel._compiled_rope_bwd_copy,
        ],
        call,
    )
    # the uncached path (the autotuner called directly) gives the same bits
    q_ref = torch.empty_like(q)
    k_ref, v_ref = torch.empty_like(k), torch.empty_like(v)
    rope_kernel._compiled_rope_qkv_merged(
        PACKED=qkv,
        Q_FREQS=freqs,
        K_FREQS=freqs,
        Q_OUT=q_ref,
        K_OUT=k_ref,
        V_OUT=v_ref,
        NG=NG,
        B=B,
        total_rows=S * B,
        npg=npg,
        stream=torch.cuda.current_stream(),
    )
    assert torch.equal(q, q_ref) and torch.equal(k, k_ref) and torch.equal(v, v_ref)


def test_swiglu_forward_backward_use_cached_launch():
    require_gfx950("the FlyDSL SwiGLU")
    l1, dact, scale, ntb, _, _, _ = _make_pool(1536)

    def call():
        act = swiglu_kernel.swiglu_flydsl_kernel(l1, ntb, scale=scale)
        return act, swiglu_kernel.swiglu_backward_flydsl_kernel(dact, l1, ntb, scale=scale)

    _check_autotuned([swiglu_kernel._compiled_swiglu, swiglu_kernel._compiled_swiglu_bwd], call)


def test_gated_residual_adaln_with_biases_use_cached_launch():
    require_gfx950("the FlyDSL gated residual + adaLN")
    leaves = [_bf16(1, s, 3072) for s in (256, 256)] + [_bf16(1, 3072) for _ in range(3)]
    leaves += [_bf16(1, s, 3072) for s in (128, 128)] + [_bf16(1, 3072) for _ in range(3)]
    biases = [_bf16(3072), _bf16(3072)]
    for t in leaves + biases:
        t.requires_grad_(True)

    def call():
        outs = gated_residual_adaln(*leaves, 1e-6, *biases)
        sum(o.sum() for o in outs).backward()

    _check_cached(gated_residual_adaln_kernel._compiled_fwd, call)
    assert _has_compiled(gated_residual_adaln_kernel._compiled_bwd)
    assert all(b.grad is not None and b.grad.shape == (3072,) for b in biases)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
