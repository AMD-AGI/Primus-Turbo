###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""gfx942 forward tiles of the Triton FP8 tensorwise grouped GEMM at the GPT-OSS-20B expert shapes
(``grouped_gemm_fp8_heuristic_gfx942``): which calls take them, the config they give, and, on gfx942,
that the outputs and gradients are bitwise those of the default 256x256x128 tile."""

import pytest
import torch

from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
)
from primus_turbo.pytorch.core.utils import is_gfx942
from primus_turbo.pytorch.ops import grouped_gemm_fp8
from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_heuristic_gfx942 as heuristic
from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_kernel as kernel

E4M3 = torch.float8_e4m3fnuz
E5M2 = torch.float8_e5m2fnuz
FC1, FC2 = (5760, 2944), (2880, 2944)
# The table as shipped (the tests swap the module's table out).
TILES = dict(heuristic.GFX942_GG_FP8_TW_FWD_TILES)

gfx942_only = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx942()), reason="gfx942 forward tiles"
)


@pytest.fixture
def table(monkeypatch):
    """Sets the tile table for a test, with the config cache cleared around it."""

    def use(tiles):
        monkeypatch.setattr(heuristic, "GFX942_GG_FP8_TW_FWD_TILES", tiles)
        kernel._get_gg_fp8_tw_fwd_config.cache_clear()

    yield use
    kernel._get_gg_fp8_tw_fwd_config.cache_clear()


@pytest.mark.parametrize(
    ("N", "K", "a_dtype", "b_dtype", "trans_b", "stride_bk", "expected"),
    [
        (*FC1, E4M3, E4M3, True, 1, (256, 256, 64)),
        (*FC2, E4M3, E4M3, True, 1, (256, 128, 128)),
        # dgrad (NN): B's K stride is not 1
        (2944, 5760, E4M3, E4M3, False, 2944, None),
        (*FC2, E4M3, E4M3, False, 2944, None),
        # mixed operands, other shapes
        (*FC1, E5M2, E4M3, True, 1, None),
        (4096, 4096, E4M3, E4M3, True, 1, None),
    ],
)
def test_forward_tile(N, K, a_dtype, b_dtype, trans_b, stride_bk, expected):
    assert heuristic.gfx942_gg_fp8_tw_fwd_tile(N, K, a_dtype, b_dtype, trans_b, stride_bk) == expected


@pytest.mark.parametrize("gfx942", [True, False])
def test_config_takes_the_tile_on_gfx942_only(monkeypatch, table, gfx942):
    """Only the block sizes change, and only on gfx942; the rest is the default selection's."""
    monkeypatch.setattr(kernel, "is_gfx950", lambda: False)
    monkeypatch.setattr(kernel, "is_gfx942", lambda: gfx942)
    monkeypatch.setattr(kernel, "origama_select_params", lambda *args, **kwargs: None)
    monkeypatch.setattr(kernel, "get_num_cus", lambda: 304)

    def config(N, K):
        return kernel._get_gg_fp8_tw_fwd_config(
            32768, N, K, torch.bfloat16, E4M3, E4M3, True, 4, 304, 4 * 32768, 1, 1
        )

    table({})
    default = {shape: config(*shape) for shape in (FC1, FC2, (4096, 4096))}
    assert default[FC1][:3] == default[FC2][:3] == (256, 256, 128)
    table(dict(TILES))
    for shape in (FC1, FC2, (4096, 4096)):
        tile = TILES.get(shape) if gfx942 else None
        expected = default[shape] if tile is None else (*tile, *default[shape][3:])
        assert config(*shape) == expected, shape


@gfx942_only
@pytest.mark.parametrize("shape", [FC1, FC2], ids=["fc1", "fc2"])
def test_kernel_output_bitwise_equal(table, shape):
    N, K = shape
    G = 4
    lens = torch.tensor([4096 + 1000, 4096 - 3000, 4096 + 1500, 4096 + 500], device="cuda")
    offs = torch.zeros(G + 1, dtype=torch.int64, device="cuda")
    offs[1:] = torch.cumsum(lens, 0)
    gen = torch.Generator(device="cuda").manual_seed(0)
    a = (torch.randn(int(lens.sum()), K, device="cuda", generator=gen) * 2).to(E4M3)
    b = (torch.randn(G, N, K, device="cuda", generator=gen) * 2).to(E4M3)
    sa, sb = torch.tensor(0.01, device="cuda"), torch.tensor(0.02, device="cuda")

    outs = []
    for tiles in ({}, dict(TILES)):
        table(tiles)
        outs.append(kernel.grouped_gemm_fp8_tensorwise_triton_kernel(a, b, sa, sb, offs, trans_b=True))
    assert torch.equal(outs[0], outs[1])


@gfx942_only
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID])
@pytest.mark.parametrize("N", [FC1[0], FC2[0]], ids=["fc1", "fc2"])
def test_grouped_gemm_fp8_forward_backward_bitwise_equal(table, fmt, N):
    """Through the public op on Triton: forward, dgrad and wgrad are bitwise equal with and without the
    table, at hidden size 2880 (K 2944 once padded)."""
    G, K = 4, 2880
    lens = torch.tensor([4096 + 1000, 4096 - 3000, 4096 + 1500, 4096 + 500], device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(int(lens.sum()), K, device="cuda", dtype=torch.bfloat16, generator=gen)
    w = torch.randn(G, N, K, device="cuda", dtype=torch.bfloat16, generator=gen) / K**0.5
    dy = torch.randn(int(lens.sum()), N, device="cuda", dtype=torch.bfloat16, generator=gen)
    config = Float8QuantConfig(format=fmt, granularity=ScalingGranularity.TENSORWISE)

    GlobalBackendManager.set_grouped_gemm_backend(BackendType.TRITON)
    try:
        results = []
        for tiles in ({}, dict(TILES)):
            table(tiles)
            xg, wg = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            y = grouped_gemm_fp8(xg, wg, lens, trans_b=True, config=config)
            y.backward(dy)
            results.append((y.detach(), xg.grad, wg.grad))
    finally:
        GlobalBackendManager.reset()
    for name, before, after in zip(("out", "dgrad", "wgrad"), *results):
        assert torch.equal(before, after), name
