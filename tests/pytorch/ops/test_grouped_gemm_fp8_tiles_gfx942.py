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
import triton

from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    Format,
    ScalingGranularity,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.core.utils import is_gfx942
from primus_turbo.pytorch.ops import grouped_gemm_fp8
from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_heuristic_gfx942 as heuristic
from primus_turbo.triton.grouped_gemm import grouped_gemm_fp8_kernel as kernel

E4M3, E5M2 = float8_e4m3, float8_e5m2
FC1, FC2 = (5760, 2944), (2880, 2944)
HIDDEN = 2880  # GPT-OSS-20B's hidden size; K 2944 once padded to 128
ROWS = 32768  # rows per group the table was measured at
# Ragged groups that average above MIN_ROWS_PER_GROUP
LENS = [20000, 15000, 19000, 18000]
# The table as shipped (the tests swap the module's table out).
TILES = dict(heuristic.GFX942_GG_FP8_TW_FWD_TILES)

gfx942_only = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx942()), reason="gfx942 forward tiles"
)


@pytest.fixture
def table(monkeypatch):
    """Sets the tile table for a test, with the config cache cleared; ``table.calls`` records the block sizes
    of every config the kernel asked for since."""
    real = kernel._get_gg_fp8_tw_fwd_config
    calls = []

    def spy(*args):
        config = real(*args)
        calls.append(config[:3])
        return config

    spy.cache_clear = real.cache_clear
    monkeypatch.setattr(kernel, "_get_gg_fp8_tw_fwd_config", spy)

    def use(tiles):
        monkeypatch.setattr(heuristic, "GFX942_GG_FP8_TW_FWD_TILES", tiles)
        real.cache_clear()
        calls.clear()

    use.calls = calls
    yield use
    real.cache_clear()


@pytest.mark.parametrize(
    ("N", "K", "avg_m", "a_dtype", "b_dtype", "trans_b", "stride_bk", "expected"),
    [
        (*FC1, ROWS, E4M3, E4M3, True, 1, (256, 256, 64)),
        (*FC2, ROWS, E4M3, E4M3, True, 1, (256, 128, 128)),
        # NN (a forward's dgrad): B's K stride is not 1
        (2944, 5760, ROWS, E4M3, E4M3, False, 2944, None),
        (*FC2, ROWS, E4M3, E4M3, False, 2944, None),
        # two FP8 formats, other shapes, groups below the measured size
        (*FC1, ROWS, E5M2, E4M3, True, 1, None),
        (4096, 4096, ROWS, E4M3, E4M3, True, 1, None),
        (*FC1, heuristic.MIN_ROWS_PER_GROUP - 1, E4M3, E4M3, True, 1, None),
    ],
)
def test_forward_tile(N, K, avg_m, a_dtype, b_dtype, trans_b, stride_bk, expected):
    assert heuristic.gfx942_gg_fp8_tw_fwd_tile(N, K, avg_m, a_dtype, b_dtype, trans_b, stride_bk) == expected


@pytest.mark.parametrize("gfx942", [True, False])
@pytest.mark.parametrize("cus", [304, 2048])
def test_config_takes_the_tile_on_gfx942_only(monkeypatch, table, gfx942, cus):
    """Only the block sizes, and the grid sized for them, change, and only on gfx942."""
    monkeypatch.setattr(kernel, "is_gfx950", lambda: False)
    monkeypatch.setattr(kernel, "is_gfx942", lambda: gfx942)
    monkeypatch.setattr(kernel, "origama_select_params", lambda *args, **kwargs: None)
    monkeypatch.setattr(kernel, "get_num_cus", lambda: cus)

    def config(N, K, G=4, rows=ROWS):
        return kernel._get_gg_fp8_tw_fwd_config(
            rows, N, K, torch.bfloat16, E4M3, E4M3, True, G, cus, G * rows, 1, 1
        )

    cases = [(FC1, 4, ROWS), (FC2, 4, ROWS), (FC2, 1, 16384), ((4096, 4096), 4, ROWS), (FC1, 4, 1024)]
    table({})
    default = [config(*shape, G, rows) for shape, G, rows in cases]
    assert default[0][:3] == default[1][:3] == (256, 256, 128)
    table(dict(TILES))
    for (shape, G, rows), before in zip(cases, default):
        tile = TILES.get(shape) if gfx942 and rows >= heuristic.MIN_ROWS_PER_GROUP else None
        if tile is None:
            expected = before
        else:
            grid = min(triton.cdiv(G * rows, tile[0]) * triton.cdiv(shape[0], tile[1]), cus)
            chunk = 64 if grid >= kernel.NUM_XCDS * 64 else 32
            expected = (*tile, *before[3:7], chunk, grid)
        assert config(*shape, G, rows) == expected, (shape, G, rows)


@gfx942_only
@pytest.mark.parametrize("shape", [FC1, FC2], ids=["fc1", "fc2"])
def test_kernel_output_bitwise_equal(table, shape):
    N, K = shape
    G = len(LENS)
    offs = torch.zeros(G + 1, dtype=torch.int64, device="cuda")
    offs[1:] = torch.cumsum(torch.tensor(LENS, device="cuda"), 0)
    gen = torch.Generator(device="cuda").manual_seed(0)
    a = (torch.randn(sum(LENS), K, device="cuda", generator=gen) * 2).to(E4M3)
    b = (torch.randn(G, N, K, device="cuda", generator=gen) * 2).to(E4M3)
    sa, sb = torch.tensor(0.01, device="cuda"), torch.tensor(0.02, device="cuda")

    outs = []
    for tiles in ({}, dict(TILES)):
        table(tiles)
        outs.append(kernel.grouped_gemm_fp8_tensorwise_triton_kernel(a, b, sa, sb, offs, trans_b=True))
        assert table.calls[-1] == (TILES[shape] if tiles else (256, 256, 128))
    assert torch.equal(outs[0], outs[1])


@gfx942_only
@pytest.mark.parametrize("fmt", [Format.E4M3, Format.HYBRID])
@pytest.mark.parametrize("N", [FC1[0], FC2[0]], ids=["fc1", "fc2"])
def test_grouped_gemm_fp8_forward_backward_bitwise_equal(table, fmt, N):
    """Through the public op on Triton: forward, dgrad and wgrad are bitwise equal with and without the
    table, at hidden size 2880 (K 2944 once padded); the forward took the table's tile."""
    G = len(LENS)
    lens = torch.tensor(LENS, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(sum(LENS), HIDDEN, device="cuda", dtype=torch.bfloat16, generator=gen)
    w = torch.randn(G, N, HIDDEN, device="cuda", dtype=torch.bfloat16, generator=gen) / HIDDEN**0.5
    dy = torch.randn(sum(LENS), N, device="cuda", dtype=torch.bfloat16, generator=gen)
    config = Float8QuantConfig(format=fmt, granularity=ScalingGranularity.TENSORWISE)

    GlobalBackendManager.set_grouped_gemm_backend(BackendType.TRITON)
    try:
        results = []
        for tiles in ({}, dict(TILES)):
            table(tiles)
            xg, wg = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
            y = grouped_gemm_fp8(xg, wg, lens, trans_b=True, config=config)
            assert table.calls[0] == (TILES[(N, FC1[1])] if tiles else (256, 256, 128))
            y.backward(dy)
            results.append((y.detach(), xg.grad, wg.grad))
    finally:
        GlobalBackendManager.reset()
    for name, before, after in zip(("out", "dgrad", "wgrad"), *results):
        assert torch.equal(before, after), name
