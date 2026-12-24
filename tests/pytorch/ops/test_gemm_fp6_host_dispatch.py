###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host side of the MXFP6 GEMM op bodies and of the MXFP6 / MXFP4 FlyDSL launches they reach.

* ``_args_ok``: the cheap test of the common case accepts only what the op bodies' full checks accept;
* the dispatch shortcuts take the dispatcher's own pick and step aside when a backend is set or autotune is on:
  ``_dispatch_checked`` (FLYDSL_HYBRID on either MXFP6 layout) and ``_fp4_gemm_out``'s replay of FLYDSL's MXFP4 launch
  (``gemm_mxfp4_prepacked_out``), whose bits are the dispatcher path's;
* the MXFP6 hybrid kernel (its aiter entry, ``kblk``) takes operands as device addresses: the kernel keeps the
  tensor build's kernarg layout, the addresses are those of the views the tensor launcher built, and the launch
  compiles once and then only launches.
"""

import contextlib
import inspect

import pytest
import torch

from primus_turbo.flydsl.gemm import gemm_mxfp4_kernel as G4
from primus_turbo.flydsl.gemm import gemm_mxfp6_hybrid_kernel as K6
from primus_turbo.flydsl.gemm.tilescale import ts_gemm_hybrid_op
from primus_turbo.common.flydsl.gemm_tile import gemm_helper as gemm_helper
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
)
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import gemm_fp4_impl as fp4
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_impl as impl
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    mxfp6_pack_sizes,
)

MX = ScalingGranularity.MX_BLOCKWISE
requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="the MXFP6 GEMMs require gfx950"
)


@pytest.fixture(autouse=True)
def _clean_backend_state():
    GlobalBackendManager.reset()
    yield
    GlobalBackendManager.reset()


# ── the MXFP6 kernel on device addresses (host only) ─────────────────────────────────────────────────────────


def _kernel_params(monkeypatch, layout, bias):
    """The parameters of the kernel ``_build_mxfp6_hybrid_kernel`` defines (FlyDSL's kernel decorator stubbed)."""
    seen = {}

    def fake_kernel(**kw):
        def deco(fn):
            seen.setdefault(fn.__name__, list(inspect.signature(fn).parameters.values()))
            return fn

        return deco

    monkeypatch.setattr(gemm_helper.flyc, "kernel", fake_kernel)
    K6._build_mxfp6_hybrid_kernel(K=1024, mn=(512, 768), bias=bias, layout=layout)
    name = f"gemm_mxfp6_{layout}_hybrid"
    return seen[f"{name}_bias" if bias else name]


def _kernarg_offsets(params):
    off, out = 0, {}
    for p in params:
        size = 8 if p.annotation is gemm_helper.fx.Int64 else 4
        off = (off + size - 1) // size * size
        out[p.name] = off
        off += size
    return out


# Argument offsets of the tensor-argument build (its code object's kernarg metadata, FlyDSL 0.3.4.1): a 1-D tensor
# is its pointer and a 4-byte block, a 2-D one its pointer and a 16-byte block.
_TENSOR_BUILD_OFFSETS = {
    "aiter": {"A0": 0, "A1": 16, "B0": 32, "B1": 48, "C": 64, "A_scale": 88, "B_scale": 104, "c_m": 116, "c_n": 120,
              "Bias": 128},
    "kblk": {"A0": 0, "A1": 24, "B0": 48, "B1": 72, "C": 96, "A_scale": 120, "B_scale": 136, "c_m": 148, "c_n": 152,
             "Bias": 160},
}  # fmt: skip


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("layout", ["aiter", "kblk"])
def test_mxfp6_kernel_keeps_the_tensor_kernarg_layout(monkeypatch, layout, bias):
    """Each address is followed by the by-value block of the tensor argument it replaces (AITER's blobs, the scale
    slabs and the bias 1-D; kblk's planes and C 2-D), so every argument sits where the tensor build had it."""
    off = _kernarg_offsets(_kernel_params(monkeypatch, layout, bias))
    want = {nm: o for nm, o in _TENSOR_BUILD_OFFSETS[layout].items() if bias or nm != "Bias"}
    assert {nm: off[nm] for nm in want} == want
    assert set(off) - set(want) == {nm for nm in off if "_pad" in nm}


def test_launch_compiles_once_then_launches(monkeypatch):
    calls = []

    class Compiled:
        def __call__(self, *args):
            calls.append(("call", args))

    def fake_compile(launch, *args):
        calls.append(("compile", args))
        return Compiled()

    monkeypatch.setattr(K6, "_COMPILED", {})
    monkeypatch.setattr(K6, "_LAUNCH_CACHE", {})
    monkeypatch.setattr(K6, "_HOT", {})
    monkeypatch.setattr(K6, "_build_mxfp6_hybrid_kernel", lambda **kw: "launch")
    monkeypatch.setattr(K6.flyc, "compile", fake_compile)
    monkeypatch.setattr(K6, "current_stream", lambda dev: 0xABC)
    monkeypatch.setattr(K6.torch.cuda, "device", lambda d: contextlib.nullcontext())
    current = [3]
    monkeypatch.setattr(K6.torch.cuda, "current_device", lambda: current[0])
    dev = torch.device("cuda", 3)
    ptrs = (1, 2, 3, 4, 5, 6)
    K6._launch("kblk", 512, 768, 1024, ptrs, None, 7, dev)
    K6._launch("kblk", 512, 768, 1024, ptrs, 8, 7, dev)  # with a bias: another kernel
    K6._launch("kblk", 512, 768, 1024, ptrs, None, 9, dev)
    current[0] = 0  # another current device: the launch switches to the operands' device (stubbed) first
    K6._launch("kblk", 512, 768, 1024, ptrs, None, 9, dev)
    args = (1, 2, 3, 4, 7, 5, 6, 512, 768, 0xABC)
    assert calls == [
        ("compile", args),
        ("compile", (1, 2, 3, 4, 7, 5, 6, 512, 768, 8, 0xABC)),
        ("call", (1, 2, 3, 4, 9, 5, 6, 512, 768, 0xABC)),
        ("call", (1, 2, 3, 4, 9, 5, 6, 512, 768, 0xABC)),
    ]
    with pytest.raises(ValueError, match="does not support"):
        K6._launch("kblk", 500, 768, 1024, ptrs, None, 7, dev)


def test_kblk_on_tilescale_buffers_passes_the_plane_addresses(monkeypatch):
    """``ts_gemm_hybrid_op``'s kblk run hands the kernel the addresses of the views the tensor path built: per row chunk,
    A's C0 and C1 rows, the scale rows and C's rows; B's two planes and scales whole."""
    seen = []
    monkeypatch.setattr(ts_gemm_hybrid_op, "gemm_mxfp6_kblk_launch", lambda *a: seen.append(a))
    monkeypatch.setattr(
        ts_gemm_hybrid_op, "_MAX_OUT_BYTES", 2 * 256 * 768 * 2 + 1
    )  # two tile rows per launch
    m, n, k = 1280, 768, 1024
    a, a_s = (torch.empty(x, dtype=torch.uint8) for x in mxfp6_pack_sizes(m, k, "ts_a"))
    b, b_s = (torch.empty(x, dtype=torch.uint8) for x in mxfp6_pack_sizes(n, k, "ts_b"))
    out = torch.empty((m, n), dtype=torch.bfloat16)
    bias = torch.empty(n, dtype=torch.bfloat16)
    ts_gemm_hybrid_op._run_kblk(a, a_s, b, b_s, out, k, bias, None)
    want = []
    for m0, m1 in ((0, 512), (512, 1024), (1024, 1280)):
        a_c0 = a[m0 * k // 2 : m1 * k // 2]
        a_c1 = a[m * k // 2 + m0 * k // 4 : m * k // 2 + m1 * k // 4]
        sa = a_s.view(torch.int32)[m0 * k // 128 : m1 * k // 128]
        want.append((a_c0.data_ptr(), a_c1.data_ptr(), sa.data_ptr(), b.data_ptr(), b[n * k // 2 :].data_ptr(),
                     b_s.data_ptr(), out[m0:m1].data_ptr(), m1 - m0, n, k, bias.data_ptr(), out.device))  # fmt: skip
    assert seen == want


# ── the op bodies (gfx950) ───────────────────────────────────────────────────────────────────────────────────


def _blobs(m, n, k, layout):
    a_l, b_l = impl.MXFP6_GEMM_LAYOUTS[layout]
    return tuple(
        torch.zeros(x, dtype=torch.uint8, device="cuda")
        for x in (*mxfp6_pack_sizes(m, k, a_l), *mxfp6_pack_sizes(n, k, b_l))
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the common case is CUDA buffers")
@pytest.mark.parametrize("layout", ["aiter", "tilescale", "fp4"])
def test_args_ok_accepts_only_what_the_checks_accept(layout, monkeypatch):
    # host logic: any GPU, with gfx950 pretended
    monkeypatch.setattr(impl, "_GFX950_BY_INDEX", {})
    monkeypatch.setattr(impl, "is_gfx950_device", lambda device: True)
    m, n, k = 512, 768, 1024
    blobs = _blobs(m, n, k, layout)
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    bias = torch.zeros(n, dtype=torch.bfloat16, device="cuda")

    def ok(*bl, mm=m, gran=MX.value, b=bias, o=out, lay=layout):
        return impl._args_ok(*bl, mm, n, k, gran, b, lay, o)

    assert ok(*blobs) and ok(*blobs, b=None) and ok(*blobs, o=None)
    a, a_s, b, b_s = blobs
    bad = [
        ok(a.view(torch.int8), a_s, b, b_s),
        ok(a[:-16], a_s, b, b_s),
        ok(a.cpu(), a_s, b, b_s),
        ok(a, a_s, b, b_s.cpu()),
        ok(a, a_s, b.view(2, -1), b_s),
        ok(*blobs, mm=m + 256),
        ok(*blobs, gran=MX.value + 1),
        ok(*blobs, lay="ts"),
        ok(*blobs, b=bias[:-1]),
        ok(*blobs, b=bias.float()),
        ok(*blobs, b=bias.cpu()),
        ok(*blobs, o=out.t()),
        ok(*blobs, o=out[:256]),
        ok(*blobs, o=out.float()),
        ok(*blobs, o=torch.empty((n, m), dtype=torch.bfloat16, device="cuda").t()),
    ]
    if layout == "fp4":  # every fp4 blob 16-byte aligned (``_validate_blobs``)
        shifted = torch.zeros(b_s.numel() + 16, dtype=torch.uint8, device="cuda")[4 : 4 + b_s.numel()]
        bad.append(ok(a, a_s, b, shifted))
    assert not any(bad)


def _x(rows, cols, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(rows, cols, device="cuda", generator=g) * 2).to(torch.bfloat16)


@requires_gfx950
def test_fp4_replays_the_dispatched_flydsl_launch(monkeypatch):
    """The first ``layout="fp4"`` GEMM of a shape goes through the MXFP4 dispatcher; with no MXFP4 backend set and
    autotune off, repeats replay FLYDSL's launch, with the dispatcher path's bits. A backend set, or autotune on,
    sends every call through the dispatcher again."""
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import quantize_mxfp6_row

    m, n, k = 1024, 768, 3072
    ap, a_s = quantize_mxfp6_row(_x(m, k, 1), "fp4_a")
    bp, b_s = quantize_mxfp6_row(_x(n, k, 2), "fp4_b")
    ref = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    G4.gemm_mxfp4_flydsl_kernel(ap.view(m, k // 2), a_s.view(torch.int32), bp.view(n, k // 2),
                                b_s.view(torch.int32), out=ref, scales_prepacked=True, k=k,
                                allow_narrow_n_tile=False)  # fmt: skip
    dispatched = []
    real = fp4.GEMMFP4KernelDispatcher.dispatch.__func__
    monkeypatch.setattr(
        fp4.GEMMFP4KernelDispatcher,
        "dispatch",
        classmethod(lambda cls, *a, **kw: dispatched.append(1) or real(cls, *a, **kw)),
    )
    replayed = []
    real_replay = impl.gemm_mxfp4_prepacked_out
    monkeypatch.setattr(
        impl,
        "gemm_mxfp4_prepacked_out",
        lambda *a, **kw: replayed.append(real_replay(*a, **kw)) or replayed[-1],
    )
    impl._FP4_ON_FLYDSL.clear()
    outs = []
    for _ in range(3):
        outs.append(torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda"))
        impl.gemm_fp6_out_impl(ap, a_s, bp, b_s, outs[-1], m, n, k, MX.value, layout="fp4")
    assert dispatched == [1] and replayed == [True, True]
    for o in outs:
        assert torch.equal(o.view(torch.int16), ref.view(torch.int16))
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL, PrecisionType.FP4)
    impl.gemm_fp6_out_impl(ap, a_s, bp, b_s, outs[0], m, n, k, MX.value, layout="fp4")
    GlobalBackendManager.reset()
    GlobalBackendManager.set_auto_tune(True)
    impl.gemm_fp6_out_impl(ap, a_s, bp, b_s, outs[1], m, n, k, MX.value, layout="fp4")
    torch.cuda.synchronize()
    assert dispatched == [1, 1, 1] and replayed == [True, True]
    for o in outs:
        assert torch.equal(o.view(torch.int16), ref.view(torch.int16))


@requires_gfx950
def test_fp4_replay_steps_aside_when_the_entry_is_repicked(monkeypatch):
    """A replay holds the launch of one picked entry and one N-tile option: once the op no longer holds that entry
    for the key, the full call runs (and records the launch it then makes). A replay asking for the other N-tile
    option misses, and a call at another tiles-per-WG cap records nothing."""
    from primus_turbo.common.flydsl.autotune.engine import Entry

    m, n, k = 512, 768, 1024
    a8 = torch.zeros((m, k // 2), dtype=torch.int8, device="cuda")
    b8 = torch.zeros((n, k // 2), dtype=torch.int8, device="cuda")
    sa = torch.zeros(m * k // 128, dtype=torch.int32, device="cuda")
    sb = torch.zeros(n * k // 128, dtype=torch.int32, device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    G4._MXFP4_PREPACKED_LAUNCH.clear()
    G4.gemm_mxfp4_flydsl_kernel(
        a8, sa, b8, sb, out=out, scales_prepacked=True, k=k, allow_narrow_n_tile=False
    )
    assert G4.gemm_mxfp4_prepacked_out(a8, sa, b8, sb, out, m, n, k, allow_narrow_n_tile=False)
    assert not G4.gemm_mxfp4_prepacked_out(a8, sa, b8, sb, out, m, n, k)  # the other N-tile option
    key, entry = G4._MXFP4_PREPACKED_LAUNCH[(m, n, k, torch.bfloat16, False)]
    # an equal entry, not the same one
    monkeypatch.setitem(G4._GEMM_MXFP4.entries, key, Entry(entry.config, entry.raw, tuned=entry.tuned))
    assert not G4.gemm_mxfp4_prepacked_out(a8, sa, b8, sb, out, m, n, k, allow_narrow_n_tile=False)
    # a call at another tiles-per-WG cap records nothing
    G4._MXFP4_PREPACKED_LAUNCH.clear()
    G4.gemm_mxfp4_flydsl_kernel(a8, sa, b8, sb, out=out, scales_prepacked=True, k=k, max_tiles_per_wg=4)
    assert G4._MXFP4_PREPACKED_LAUNCH == {}
    # a call the replay does not cover (beta = 1) records nothing
    G4._MXFP4_PREPACKED_LAUNCH.clear()
    G4.gemm_mxfp4_flydsl_kernel(a8, sa, b8, sb, out=out, beta=1.0, scales_prepacked=True, k=k)
    assert G4._MXFP4_PREPACKED_LAUNCH == {}


@requires_gfx950
def test_fp4_replay_records_go_with_autotune_clear():
    """``runtime.clear()`` forgets the picks and the replay records with them (no retired entry kept alive)."""
    from primus_turbo.common.flydsl.autotune import runtime as autotune_runtime

    m, n, k = 512, 768, 1024
    a8 = torch.zeros((m, k // 2), dtype=torch.int8, device="cuda")
    b8 = torch.zeros((n, k // 2), dtype=torch.int8, device="cuda")
    sa = torch.zeros(m * k // 128, dtype=torch.int32, device="cuda")
    sb = torch.zeros(n * k // 128, dtype=torch.int32, device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    G4.gemm_mxfp4_flydsl_kernel(a8, sa, b8, sb, out=out, scales_prepacked=True, k=k)
    assert (m, n, k, torch.bfloat16, True) in G4._MXFP4_PREPACKED_LAUNCH
    autotune_runtime.clear()
    assert G4._MXFP4_PREPACKED_LAUNCH == {}
    assert not G4.gemm_mxfp4_prepacked_out(a8, sa, b8, sb, out, m, n, k)


@requires_gfx950
@pytest.mark.parametrize("layout", ["aiter", "tilescale"])
def test_fp6_dispatch_shortcut_is_the_dispatchers_pick(monkeypatch, layout):
    """With no MXFP6 backend set and autotune off the op bodies run the default backend (the native FLYDSL kernel on
    AITER's layout; FLYDSL_HYBRID where ``default_backend`` names it, the only reader of the tilescale layout) without
    the dispatcher; a backend set goes through it. Same bits either way."""
    from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import quantize_mxfp6_row

    m, n, k = 512, 768, 1024
    roles = impl.MXFP6_GEMM_LAYOUTS[layout]
    blobs = quantize_mxfp6_row(_x(m, k, 3), roles[0]) + quantize_mxfp6_row(_x(n, k, 4), roles[1])
    bias = _x(1, n, 5).view(n)
    dispatched = []
    real = impl.GEMMFP6KernelDispatcher.dispatch.__func__
    monkeypatch.setattr(
        impl.GEMMFP6KernelDispatcher,
        "dispatch",
        classmethod(lambda cls, *a, **kw: dispatched.append(kw.get("layout")) or real(cls, *a, **kw)),
    )
    outs = [torch.empty((m, n), dtype=torch.bfloat16, device="cuda") for _ in range(3)]
    hybrid = BackendType.FLYDSL_HYBRID.value
    impl.gemm_fp6_out_impl(*blobs, outs[0], m, n, k, MX.value, bias, layout=layout, default_backend=hybrid)
    got = impl.gemm_fp6_impl(
        *blobs, m, n, k, torch.bfloat16, MX.value, bias, layout=layout, default_backend=hybrid
    )
    assert dispatched == []
    if layout == "aiter":  # the built-in default (native FLYDSL) takes the shortcut too, with the same bits
        native = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        impl.gemm_fp6_out_impl(*blobs, native, m, n, k, MX.value, bias, layout=layout)
        assert dispatched == [] and torch.equal(native.view(torch.int16), outs[0].view(torch.int16))
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL_HYBRID, PrecisionType.FP6)
    impl.gemm_fp6_out_impl(*blobs, outs[1], m, n, k, MX.value, bias, layout=layout)
    assert dispatched == [layout]
    for o in (outs[1], got):
        assert torch.equal(o.view(torch.int16), outs[0].view(torch.int16))
