###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU-only checks of qk_rmsnorm_rope_across_heads: input guards and the registered fake (meta) implementations."""

import pytest
import torch

pytest.importorskip("triton")
from primus_turbo.pytorch.ops.rope import qk_rmsnorm_rope_across_heads  # noqa: E402

N, HD = 5120, 128


def _inputs(T=8, S=4):
    qkv = torch.zeros(T, 3 * N, dtype=torch.bfloat16)
    g = torch.ones(N, dtype=torch.bfloat16)
    cos = torch.zeros(1, S, 1, HD)
    return qkv, g, g.clone(), cos, cos.clone()


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda a: (a[0][:, :-1],) + a[1:], "qkv must be \\[T, 3 \\* N\\]"),
        (lambda a: (a[0].float(),) + a[1:], "bfloat16"),
        (lambda a: a[:1] + (a[1][:10],) + a[2:], "gamma_q"),
        (lambda a: a[:3] + (a[3][:, :, :, :63], a[4][:, :, :, :63]), "even"),
        (lambda a: a[:3] + (a[3][:, :, :, :96], a[4][:, :, :, :96]), "divide N"),
        (lambda a: a[:3] + (a[3][0], a[4][0]), "freqs"),
        (lambda a: (a[0][:6],) + a[1:], "multiple of S"),
    ],
)
def test_guards_raise_value_error(mutate, match):
    args = mutate(_inputs())
    with pytest.raises(ValueError, match=match):
        qk_rmsnorm_rope_across_heads(*args)


def test_eps_none_is_rejected():
    qkv, gq, gk, cos, sin = _inputs()
    with pytest.raises(ValueError, match="eps"):
        qk_rmsnorm_rope_across_heads(qkv, gq, gk, cos, sin, None)


def test_cpu_tensors_are_rejected():
    with pytest.raises(ValueError, match="CUDA"):
        qk_rmsnorm_rope_across_heads(*_inputs())


def test_fake_implementations_have_the_registered_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        qkv = torch.empty(8, 3 * N, dtype=torch.bfloat16)
        g = torch.empty(N, dtype=torch.bfloat16)
        cos = torch.empty(4, HD)
        q, k, rq, rk = torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads(qkv, g, g, cos, cos, 1e-6)
        assert q.shape == k.shape == (8, N) and q.dtype == torch.bfloat16
        assert rq.shape == rk.shape == (8,) and rq.dtype == torch.float32
        d = torch.empty(8, N, dtype=torch.bfloat16)
        dqkv, dgq, dgk, db = torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads_bwd(
            d, d, d, qkv, g, g, cos, cos, rq, rk
        )
        assert dqkv.shape == qkv.shape and dgq.shape == dgk.shape == (N,) and db.shape == (0,)
        *_, db = torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads_bwd(
            d, d, d, qkv, g, g, cos, cos, rq, rk, True
        )
        assert db.shape == (3 * N,) and db.dtype == torch.float32


def test_fake_implementations_follow_the_channel_count():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        qkv = torch.empty(8, 3 * 1536, dtype=torch.bfloat16)
        g = torch.empty(1536, dtype=torch.bfloat16)
        cos = torch.empty(4, 64)
        q, k, _, _ = torch.ops.primus_turbo.qk_rmsnorm_rope_across_heads(qkv, g, g, cos, cos, 1e-6)
        assert q.shape == k.shape == (8, 1536)
