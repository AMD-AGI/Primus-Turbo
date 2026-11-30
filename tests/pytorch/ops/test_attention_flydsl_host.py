###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host-side gates of the gfx950 FlyDSL attention, no GPU: which shapes the non-causal kernels take, the dense
dispatcher's tune key."""

import pytest
import torch

pytest.importorskip("flydsl")

from primus_turbo.pytorch.core.backend import BackendType  # noqa: E402
from primus_turbo.pytorch.kernels.attention import attention_impl  # noqa: E402
from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import (  # noqa: E402
    flydsl_noncausal_bwd_unsupported,
)
from primus_turbo.pytorch.kernels.attention.attention_impl import (  # noqa: E402
    FlashAttnDenseDispatcher,
    resolve_flash_attn_backend,
)


def test_flydsl_noncausal_backward_refuses_unsupported():
    q = torch.zeros(500, 2, 8, 128, dtype=torch.bfloat16)
    assert flydsl_noncausal_bwd_unsupported(q, q) is not None  # Skv not a multiple of 256
    q = torch.zeros(512, 2, 8, 128, dtype=torch.bfloat16)
    assert flydsl_noncausal_bwd_unsupported(q, q) is None
    assert flydsl_noncausal_bwd_unsupported(q, q, deterministic=True) is not None
    for shape in ((0, 2, 8, 128), (512, 0, 8, 128)):  # empty sequence / batch: no zero grid
        e = torch.zeros(shape, dtype=torch.bfloat16)
        assert flydsl_noncausal_bwd_unsupported(e, e) is not None


def test_dense_tune_key_carries_backward_inputs():
    """FlyDSL's can_handle depends on ``deterministic`` and ``needs_backward`` (non-causal and strided gates), so
    a tuned pick cached for one value must not be replayed for the other."""
    q = torch.empty(2, 512, 8, 128, dtype=torch.bfloat16, device="meta")
    kw = dict(causal=False, qkv_format="sbhd")
    keys = {
        FlashAttnDenseDispatcher.make_key(q, q, q, deterministic=d, needs_backward=nb, **kw)
        for d in (False, True)
        for nb in (False, True)
    }
    assert len(keys) == 4


def _default_chosen(monkeypatch, shape, causal, user_backend=None, gfx1250=False):
    """The default backend resolve_flash_attn_backend hands the dispatcher (no GPU: the dispatcher is stubbed)."""
    seen = {}

    def fake_resolve(default, user, **kwargs):
        seen["default"], seen["user"] = default, user
        return user if user is not None else default

    monkeypatch.setattr(FlashAttnDenseDispatcher, "resolve", staticmethod(fake_resolve))
    monkeypatch.setattr(attention_impl, "is_gfx1250", lambda: gfx1250)
    q = torch.empty(shape, dtype=torch.bfloat16, device="meta")  # [B, S, H, D] view
    got = resolve_flash_attn_backend(
        varlen=False, user_backend=user_backend, q=q, k=q, v=q, causal=causal, qkv_format="sbhd"
    )
    return got, seen


@pytest.mark.parametrize(
    "shape", [(2, 256, 8, 128), (2, 512, 8, 128), (2, 256, 8, 64), (2, 512, 8, 64), (2, 1024, 8, 128)]
)
def test_noncausal_default_is_aiter(monkeypatch, shape):
    """Dense non-causal FlyDSL is opt-in: no shape defaults to it (D 128 S 256 / 512, D 64, S 1024 included)."""
    got, seen = _default_chosen(monkeypatch, shape, causal=False)
    assert got == seen["default"] == BackendType.AITER


@pytest.mark.parametrize("shape", [(2, 512, 8, 128), (2, 512, 8, 64), (2, 1024, 8, 128)])
def test_user_pin_overrides_noncausal_default(monkeypatch, shape):
    for pin in (BackendType.FLYDSL, BackendType.AITER):
        got, seen = _default_chosen(monkeypatch, shape, causal=False, user_backend=pin)
        assert got == seen["user"] == pin


@pytest.mark.parametrize("D", [64, 128])
def test_causal_default_unchanged(monkeypatch, D):
    got, seen = _default_chosen(monkeypatch, (2, 4096, 8, D), causal=True)
    assert got == seen["default"] == BackendType.FLYDSL


def test_noncausal_default_unchanged_on_gfx1250(monkeypatch):
    got, seen = _default_chosen(monkeypatch, (2, 4096, 8, 128), causal=False, gfx1250=True)
    assert got == seen["default"] == BackendType.FLYDSL
