###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Launch shape of the FlyDSL MXFP4 dense GEMM: one tile per workgroup by default (the persistent
walk on request), and the N tile as before -- 192 where it fills the last dispatch round of an
idle GPU -- unless the caller asks for the contention-aware launch (``allow_narrow_n_tile=False``,
``Float4QuantConfig.use_contention_aware_launch``), which keeps the 256-wide tile everywhere.

The policy tests need FlyDSL but no GPU (the CU count is pinned). The GEMM tests need gfx950:
every launch shape must give the same bits, with canonical and with prepacked scales.
"""

import pytest
import torch

pytest.importorskip("flydsl")

from primus_turbo.common.flux import p3_enabled  # noqa: E402
from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel_stock as G  # noqa: E402
from primus_turbo.pytorch.core.low_precision import (  # noqa: E402
    Float4QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
)
from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl_stock as I  # noqa: E402
from primus_turbo.pytorch.ops.quantization import quantize_fp4  # noqa: E402

# The launch before the one-tile default: the persistent walk (the N tile was already the default).
_LEGACY = dict(max_tiles_per_wg=G._MXFP4_TPW_MAX)
# The contention-aware launch: no 192-wide N tile.
_CONTENTION = dict(allow_narrow_n_tile=False)


@pytest.fixture
def ncu_256(monkeypatch):
    """Pin the CU count the pickers read (MI355X: 256) so the policy tests need no device."""
    monkeypatch.setattr(G, "_MXFP4_NCU", [256])


# 8192x3072x12288 is the shape the narrow tile was introduced for: 32x12 = 384 tiles of 256 are
# 1.5 dispatch rounds on 256 CUs, 32x16 = 512 tiles of 192 are two full ones.
_NARROW_PICK = (8192, 3072, 12288)


# (M, N, K) -> the N tile the picker chose before the contention-aware option existed (256 CUs). The
# 192 rows are Flux backward A4W4 GEMMs and MoE expert GEMMs it narrows; the 256 rows are shapes
# it declines (no dispatch round saved).
_MAIN_PICK = {
    (8192, 3072, 12288): 192,
    (3072, 12288, 16384): 192,
    (12288, 3072, 16384): 192,
    (12288, 3072, 8192): 192,
    (2048, 6144, 32768): 192,
    (2048, 1920, 8192): 192,
    (16384, 3072, 12288): 256,
    (16384, 12288, 3072): 256,
    (9216, 3072, 16384): 256,
    (8192, 3072, 3072): 256,
    (1024, 1024, 1024): 256,
}


@pytest.mark.parametrize("shape", list(_MAIN_PICK))
def test_n_tile_default_is_mains_pick_and_contention_keeps_256(shape, ncu_256):
    M, N, K = shape
    # default: the pick before the option existed, 192 included
    assert G._mxfp4_pick_block_n(M, N, K) == _MAIN_PICK[shape]
    assert G.mxfp4_packed_scale_block_n(M, N, K) == _MAIN_PICK[shape]
    # contention-aware: the 256-wide tile on every shape; the packed-layout helper follows the
    # same option, so a direct packer stays in step
    assert G._mxfp4_pick_block_n(M, N, K, allow_narrow=False) == 256
    assert G.mxfp4_packed_scale_block_n(M, N, K, allow_narrow_n_tile=False) == 256


def test_glu_never_narrows(ncu_256):
    M, N, K = _NARROW_PICK
    assert G._mxfp4_pick_block_n(M, N, K, glu=True) == 256


def test_tiles_per_wg_cap(ncu_256):
    n_pids = (64, 16)  # 1024 tiles = 4 rounds of 256
    assert G._mxfp4_tiles_per_wg(n_pids, 3072, True) == G._MXFP4_TPW_MAX
    assert G._mxfp4_tiles_per_wg(n_pids, 3072, True, 2) == 2
    assert G._mxfp4_tiles_per_wg(n_pids, 3072, True, G._MXFP4_GEMM_TPW_DEFAULT) == 1
    assert G._MXFP4_GEMM_TPW_DEFAULT == 1


def test_launch_shape_is_part_of_the_launch_key_and_sizes_the_workspace(monkeypatch):
    # The fused launch cache keys on every `_compile_mxfp4_fused` option, the cap included.
    assert dict(G._MXFP4_FUSED_OPTS)["tpw_max"] == G._MXFP4_TPW_MAX
    # The packed-scale workspace is allocated per call (no module-level cache, which CUDA graph
    # trees would keep alive outside the graph) and sized by the launch tile.
    made = []

    class _FakeTorch:
        int32 = torch.int32

        @staticmethod
        def empty(n, dtype, device):
            made.append(n)
            return object()

    monkeypatch.setattr(G, "torch", _FakeTorch)
    assert not hasattr(G, "_MXFP4_SCALE_WS")
    G._get_mxfp4_scale_ws(8192, 3072, 12288, "cuda:0", 256, 256)
    G._get_mxfp4_scale_ws(8192, 3072, 12288, "cuda:0", 192, 256)
    G._get_mxfp4_scale_ws(8192, 3072, 12288, "cuda:0", 256, 256)
    # [a_sp, b_sp] per call: the narrow tile's B slab has more 256-dword regions (16 vs 12)
    assert len(made) == 6 and made[3] > made[1] and made[4:] == made[:2]


class _KeySeen(Exception):
    pass


@pytest.mark.parametrize(
    "kw",
    [{}, _CONTENTION, {"max_tiles_per_wg": 2}, _LEGACY, {**_LEGACY, **_CONTENTION}],
    ids=["default", "contention", "tpw2", "legacy", "legacy_contention"],
)
def test_engine_key_carries_the_launch_shape(kw, ncu_256, monkeypatch):
    """The engine caches one compiled launch per key, so the key must carry every launch-shape
    input: the N / M tile (`_bn`, `_bm`) and the tiles-per-WG cap. Host-side: the key is
    captured at the engine, nothing is compiled or run."""
    seen = []

    class _Engine:
        @staticmethod
        def entry(key, make):
            seen.append(key)
            raise _KeySeen

    monkeypatch.setattr(G, "_GEMM_MXFP4", _Engine)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    M, N, K = _NARROW_PICK
    a = torch.empty((M, K // 2), dtype=torch.uint8)
    b = torch.empty((N, K // 2), dtype=torch.uint8)
    a_s = torch.empty((M, K // 32), dtype=torch.uint8)
    b_s = torch.empty((N, K // 32), dtype=torch.uint8)
    with pytest.raises(_KeySeen):
        G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, **kw)
    bn = 256 if kw.get("allow_narrow_n_tile", True) is False else G._MXFP4_BLOCK_N_ALT
    tpw = kw.get("max_tiles_per_wg", G._MXFP4_GEMM_TPW_DEFAULT)
    assert seen[0][-3:] == (bn, G._mxfp4_pick_block_m(M, N, K), tpw)


def test_flydsl_backend_forwards_the_option_and_the_key_carries_it(monkeypatch):
    """The GEMM dispatcher hands the option to FlyDSL and keys its backend choice on it (FlyDSL
    runs a different kernel without the narrow tile, so the race can come out differently).
    Host-side: the kernel call is captured, nothing runs."""
    got = []
    monkeypatch.setattr(I, "gemm_mxfp4_flydsl_kernel", lambda *a, **k: got.append(k))
    a = torch.empty((256, 128), dtype=torch.uint8)
    s = torch.empty((256, 8), dtype=torch.uint8)
    kw = dict(
        a=a,
        a_scale_inv=s,
        trans_a=False,
        b=a,
        b_scale_inv=s,
        trans_b=True,
        out_dtype=torch.bfloat16,
        trans_c=False,
        granularity=ScalingGranularity.MX_BLOCKWISE,
    )
    I.GEMMFP4FlyDSLBackend.execute(**kw)
    I.GEMMFP4FlyDSLBackend.execute(**kw, allow_narrow_n_tile=False)
    assert [k["allow_narrow_n_tile"] for k in got] == [True, False]
    key = I.GEMMFP4KernelDispatcher.make_key
    assert key(**kw) == key(**kw, allow_narrow_n_tile=True)
    assert key(**kw) != key(**kw, allow_narrow_n_tile=False)


def test_lora_gemm_calls_the_stock_kernel(monkeypatch):
    """The frozen-base LoRA path passes rank_a / rank_b / scales_prepacked, which only the stock kernel takes; it
    must not go through the shim, which serves the P3 fork under FLUX_FP4_PASSES. Host-side: the stock kernel is
    replaced by a capture, so under P3 a call that reached the fork would raise instead."""
    from primus_turbo.flydsl.gemm import lora_fp4_frozen as L

    got = []
    monkeypatch.setattr(G, "gemm_mxfp4_flydsl_kernel", lambda *a, **k: got.append(k))
    a = torch.empty((256, 128), dtype=torch.uint8)
    s = torch.empty((256, 8), dtype=torch.uint8)
    ra, rb = torch.empty((256, 16)), torch.empty((256, 16))
    L._gemm_nt(a, s, a, s, torch.bfloat16, None, rank_a=ra, rank_b=rb)
    assert got[0]["rank_a"] is ra and got[0]["rank_b"] is rb


def test_config_field_is_opt_in():
    assert Float4QuantConfig().use_contention_aware_launch is False
    on = Float4QuantConfig(use_contention_aware_launch=True)
    assert on != Float4QuantConfig() and hash(on) != hash(Float4QuantConfig())
    # torch.compile regenerates the config from its FX repr, the field included
    src, globals_ = on.__fx_repr__()
    assert eval(src, globals_) == on


def _require_gfx950():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.major, props.minor) != (9, 5):
        pytest.skip("FlyDSL MXFP4 GEMM requires gfx950")


def _quant(x, two_d):
    recipe = ScalingRecipe(
        use_2d_block=two_d, use_sr=False, use_rht=False, shuffle_scale=False, shuffle_out=False
    )
    return quantize_fp4(
        x,
        torch.float4_e2m1fn_x2,
        ScalingGranularity.MX_BLOCKWISE,
        block_size=32,
        axis=1,
        scaling_recipe=recipe,
    )


# (M, N, K): the narrow-N shape, a grid the persistent walk takes four tiles per WG on
# (64 x 16 = 1024 tiles), and a small one that takes neither.
_SHAPES = [_NARROW_PICK, (16384, 4096, 3072), (1024, 1024, 1024)]
_ARMS = ({}, _LEGACY, _CONTENTION, {**_LEGACY, **_CONTENTION})


@pytest.mark.parametrize("M,N,K", _SHAPES)
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_every_launch_shape_is_bit_identical(M, N, K, out_dtype):
    _require_gfx950()
    torch.manual_seed(1234)
    a, a_s = _quant(torch.randn((M, K), dtype=torch.bfloat16, device="cuda"), False)
    b, b_s = _quant(torch.randn((N, K), dtype=torch.bfloat16, device="cuda"), True)

    out = G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, out_dtype=out_dtype)
    assert torch.isfinite(out.float()).all()
    for kw in _ARMS[1:]:
        assert torch.equal(out, G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, out_dtype=out_dtype, **kw)), kw
    assert torch.equal(out, G.gemm_mxfp4_flydsl_kernel(a, a_s, b, b_s, out_dtype=out_dtype))

    # Prepacked scales must be packed for the launch shape they are read with.
    for kw in _ARMS:
        narrow = kw.get("allow_narrow_n_tile", True)
        a_sp, b_sp = G.preshuffle_mxfp4_scales(
            a_s, b_s, M, N, K, out_dtype=out_dtype, allow_narrow_n_tile=narrow
        )
        packed = G.gemm_mxfp4_flydsl_kernel(
            a, a_sp, b, b_sp, out_dtype=out_dtype, scales_prepacked=True, k=K, **kw
        )
        assert torch.equal(out, packed), kw
        # stating the tile they were packed for changes nothing where it is the launch's
        bn = G.mxfp4_packed_scale_block_n(M, N, K, allow_narrow_n_tile=narrow)
        stated = G.gemm_mxfp4_flydsl_kernel(
            a, a_sp, b, b_sp, out_dtype=out_dtype, scales_prepacked=True, k=K, packed_scale_block_n=bn, **kw
        )
        assert torch.equal(out, stated), kw


@pytest.mark.parametrize("tpw", [0, G._MXFP4_TPW_MAX + 1])
def test_max_tiles_per_wg_is_validated(tpw):
    # Host-side: the argument check runs before anything touches a device, so CPU tensors do.
    a = torch.zeros((256, 128), dtype=torch.uint8)
    a_s = torch.zeros((256, 8), dtype=torch.uint8)
    with pytest.raises(AssertionError, match="max_tiles_per_wg"):
        G.gemm_mxfp4_flydsl_kernel(a, a_s, a, a_s, max_tiles_per_wg=tpw)


def _packed(dim, K, tile):
    """A packed scale slab (int32 dwords) of the size a ``tile``-wide tile's layout has."""
    return torch.zeros((dim + tile - 1) // tile * 256 * ((K + 255) // 256 * 2), dtype=torch.int32)


def _prepacked_call(M, N, K, a_tile, b_tile, **kw):
    """A prepacked call on CPU tensors: the tile checks run before anything touches a device."""
    a = torch.zeros((M, K // 2), dtype=torch.uint8)
    b = torch.zeros((N, K // 2), dtype=torch.uint8)
    return G.gemm_mxfp4_flydsl_kernel(
        a, _packed(M, K, a_tile), b, _packed(N, K, b_tile), scales_prepacked=True, k=K, **kw
    )


@pytest.mark.parametrize("narrow", [True, False])
def test_prepacked_scales_of_the_other_tile_raise(narrow, ncu_256):
    # The narrow-pick shape: 192-wide by default, 256-wide with the contention-aware option. Scales
    # packed for the tile the launch does not pick used to be read as the wrong layout, silently.
    M, N, K = _NARROW_PICK
    picked = G.mxfp4_packed_scale_block_n(M, N, K, allow_narrow_n_tile=narrow)
    other = 256 if picked == 192 else 192
    assert picked == (192 if narrow else 256)
    # the buffer size gives it away ...
    with pytest.raises(ValueError, match=f"layout of a {picked}-wide tile"):
        _prepacked_call(M, N, K, 256, other, allow_narrow_n_tile=narrow)
    # ... and so does the stated tile, before the sizes are looked at
    with pytest.raises(ValueError, match=f"packed for a {other}-wide N tile"):
        _prepacked_call(M, N, K, 256, picked, allow_narrow_n_tile=narrow, packed_scale_block_n=other)


def test_stated_tile_catches_what_the_size_cannot(ncu_256):
    # N = 384: two 192-wide tiles or two 256-wide ones, so both layouts have the same size, and at
    # K = 8192 the default launch picks the 192 tile. Only the stated tile can tell them apart.
    M, N, K = 1024, 384, 8192
    assert G.mxfp4_packed_scale_block_n(M, N, K) == 192
    assert _packed(N, K, 192).numel() == _packed(N, K, 256).numel()
    with pytest.raises(ValueError, match="packed for a 256-wide N tile"):
        _prepacked_call(M, N, K, 256, 256, packed_scale_block_n=256)


def test_prepacked_a_scale_of_the_wrong_shape_raises(ncu_256):
    # A slab packed for twice the rows: the A tile never narrows, so only the size is wrong.
    M, N, K = 1024, 1024, 1024
    a = torch.zeros((M, K // 2), dtype=torch.uint8)
    with pytest.raises(ValueError, match="packed a_scale holds"):
        G.gemm_mxfp4_flydsl_kernel(
            a, _packed(2 * M, K, 256), a, _packed(N, K, 256), scales_prepacked=True, k=K
        )


def test_flydsl_tuning_slab_has_the_launch_tile_size(ncu_256):
    # The autotune times FlyDSL on a packed slab; it must be the size the launch reads, or the
    # tile check above would take FlyDSL out of the race on every shape the default narrows.
    M, N, K = _NARROW_PICK
    a = torch.zeros((M, K // 2), dtype=torch.uint8)
    b = torch.zeros((N, K // 2), dtype=torch.uint8)
    for narrow in (True, False):
        kw = I.GEMMFP4FlyDSLBackend.tuning_kwargs(a=a, b=b, allow_narrow_n_tile=narrow)
        bn = G.mxfp4_packed_scale_block_n(M, N, K, allow_narrow_n_tile=narrow)
        assert kw["preshuffled"]
        assert kw["a_scale_inv"].numel() == _packed(M, K, 256).numel()
        assert kw["b_scale_inv"].numel() == _packed(N, K, bn).numel()


def test_gemm_fp4_contention_aware_config_same_bits(monkeypatch):
    """``gemm_fp4`` on the FlyDSL backend: the config field reaches all three GEMMs as
    ``allow_narrow_n_tile=False`` and changes no bit of the output or either gradient. The fwd
    shape is one the default launch narrows."""
    _require_gfx950()
    if p3_enabled():
        # The public op dispatches to the P3 fork's impl, which ignores allow_narrow_n_tile (its kernel has no
        # narrow tile) and never reaches the stock impl this test spies on.
        pytest.skip("the P3 fork's GEMM has no narrow-tile choice")
    from primus_turbo.pytorch.core.backend import BackendType, GlobalBackendManager
    from primus_turbo.pytorch.ops.gemm_fp4 import gemm_fp4

    seen = []
    kernel = I.gemm_mxfp4_flydsl_kernel

    def spy(*a, **k):
        seen.append(k.get("allow_narrow_n_tile"))
        return kernel(*a, **k)

    monkeypatch.setattr(I, "gemm_mxfp4_flydsl_kernel", spy)
    M, N, K = _NARROW_PICK
    torch.manual_seed(1234)
    a0 = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
    b0 = torch.randn((N, K), dtype=torch.bfloat16, device="cuda")
    g = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")
    res = {}
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL)
    GlobalBackendManager.set_auto_tune(False)
    try:
        for on in (False, True):
            a, b = a0.clone().requires_grad_(), b0.clone().requires_grad_()
            cfg = Float4QuantConfig(use_contention_aware_launch=on)
            out = gemm_fp4(a, b, trans_b=True, out_dtype=torch.bfloat16, config=cfg)
            out.backward(g)
            res[on] = (out.detach(), a.grad, b.grad)
    finally:
        GlobalBackendManager.reset()
    assert seen == [True] * 3 + [False] * 3
    for x, y in zip(res[False], res[True]):
        assert torch.isfinite(x.float()).all()
        assert torch.equal(x, y)
