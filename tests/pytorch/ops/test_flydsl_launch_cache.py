###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The FlyDSL-backed GELU and adaLN ops launch through ``run_launcher``'s cached ``flyc.compile`` objects, and
the autotuned QKV RoPE and SwiGLU launchers through ``run_autotuned``'s.

Calling a ``@flyc.jit`` function directly re-traces its Python body on every call (about 8-35 ms of host
time per op call on gfx950), however warm the kernel cache is; a cached compiled object does not. These
tests check that each op's launcher has a compiled object after its first call and that repeating the
call with the same shapes adds none."""

import pytest
import torch

from primus_turbo.flydsl.activation import gelu_kernel
from primus_turbo.flydsl.deep_ep import launch_cache
from primus_turbo.flydsl.normalization import adaln_modulate_kernel, gated_residual_adaln_kernel
from primus_turbo.flydsl.rope import rope_kernel
from primus_turbo.flydsl.utils import swiglu_kernel
from primus_turbo.pytorch.ops.activation import linear_gelu
from primus_turbo.pytorch.ops.normalization import adaln_modulate, gated_residual_adaln
from tests.pytorch.ops.determinism_helper import require_gfx950
from tests.pytorch.ops.test_mega_moe_activation import _make_pool


def _bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def _has_compiled(launcher) -> bool:
    return any(key[0] == id(launcher) for key in launch_cache._COMPILED)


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


def _has_autotuned(tuner) -> bool:
    return any(key[0] == id(tuner) and entry[1] is not None for key, entry in launch_cache._AUTOTUNED.items())


def _check_autotuned(tuners, call):
    out = call()  # tunes and compiles, or hits an earlier test's entry
    for tuner in tuners:
        assert _has_autotuned(tuner), f"{tuner.fn.func.__name__} did not launch through run_autotuned"
    n_compiled = len(launch_cache._AUTOTUNED)
    again = call()  # same shapes: no new compiled object, same bits
    assert len(launch_cache._AUTOTUNED) == n_compiled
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
