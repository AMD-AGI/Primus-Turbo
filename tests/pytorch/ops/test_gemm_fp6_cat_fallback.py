###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``gemm_fp6_cat_out_impl`` on gfx950: the two-segment kernel (FLYDSL_HYBRID, opt-in, tilescale operands) and the native
FLYDSL entry (two native GEMMs and a torch epilogue, AITER's layout; the default) hold the same contract by tolerance,
not bitwise (the two-GEMM entry rounds each GEMM's result before summing): both are held to the fp64 result of the
unquantized product (MXFP6's resolution); the FLYDSL entry is bitwise its own contract (a torch emulation built from the
two ``gemm_fp6`` outputs) and within two bf16 steps of the kernel on the same data. The FLYDSL entry runs the native
FlyDSL GEMMs only (the dispatch report of the inner GEMMs shows no FLYDSL_HYBRID row), with or without a user pin; no
entry is raced by autotune. The settings follow ``gemm_fp6``'s rules: FLYDSL_HYBRID (a pin or ``default_backend``) on
AITER's layout is the FLYDSL entry, no error and no fallback, with the bits of the native one; tilescale operands with
no opt-in run the hybrid as the dispatcher's warned FALLBACK (STRICT_DISPATCH raises); tilescale operands the kernel
refuses have no reader and raise.
"""

import pytest
import torch

from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import gemm_fp6_cat_impl as cat
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_cat_impl import gemm_fp6_cat_out_impl
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import gemm_fp6_impl, mxfp6_pack_role
from primus_turbo.pytorch.kernels.gemm.gemm_tilescale_utils import tilescale_cat_kernel_for
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    quantize_mxfp6_row,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="MXFP6 GEMMs require gfx950"
)

HYBRID, NATIVE = BackendType.FLYDSL_HYBRID, BackendType.FLYDSL

# (M, N, K, K2, gate rows); the first three are served by the two-segment kernel, "off table" is not (24 gate rows is
# not a power of two): its tilescale call is refused by FLYDSL_HYBRID and has no other reader.
_SHAPES = {
    "flux_g32": (4096, 3072, 3072, 12288, 32),
    "g4": (1024, 3072, 3072, 12288, 4),
    "flux2_klein4b": (1024, 3072, 3072, 9216, 32),
    "off_table_g24": (3072, 3072, 3072, 12288, 24),
}


@pytest.fixture(autouse=True)
def _clean():
    GlobalBackendManager.reset()
    reset_dispatch_report()
    yield
    GlobalBackendManager.reset()
    reset_dispatch_report()


def _case(shape, seed=0):
    m, n, k, k2, batch = shape
    g = torch.Generator(device="cuda").manual_seed(seed)
    bf = torch.bfloat16
    xa = torch.randn(m, k, device="cuda", generator=g).to(bf)
    xm = torch.randn(m, k2, device="cuda", generator=g).to(bf)
    wa = (torch.randn(n, k, device="cuda", generator=g) * 0.02).to(bf)
    wm = (torch.randn(n, k2, device="cuda", generator=g) * 0.02).to(bf)
    bias = torch.randn(n, device="cuda", generator=g).to(bf)
    x = torch.randn(m, n, device="cuda", generator=g).to(bf)
    gate = (0.1 * torch.randn(batch, 3 * n, device="cuda", generator=g)).to(bf)[:, 2 * n :]
    return xa, xm, wa, wm, bias, x, gate


def _packs(xa, xm, wa, wm, layout):
    ra, rb = mxfp6_pack_role(layout, True), mxfp6_pack_role(layout, False)
    out = []
    for xx, ww in ((xa, wa), (xm, wm)):
        a, sa = quantize_mxfp6_row(xx, ra)
        b, sb = quantize_mxfp6_row(ww, rb)
        out += [a, sa, b, sb]
    return out


def _run(shape, layout, seed=0, default_backend=None):
    m, n, k, k2, _ = shape
    xa, xm, wa, wm, bias, x, gate = _case(shape, seed)
    out, h = torch.empty_like(x), torch.empty_like(x)
    packs = _packs(xa, xm, wa, wm, layout)
    gemm_fp6_cat_out_impl(*packs, bias, x, gate, out, h, k, k2, layout, default_backend)
    ref = xa.double() @ wa.double().t() + xm.double() @ wm.double().t() + bias.double()
    want_out = x.double() + gate.double().repeat(m // gate.shape[0], 1) * ref
    return out, h, ref, want_out


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _picks():
    return {(r["backend"], r["source"]): r["calls"] for r in dispatch_report() if "Cat" in r["dispatcher"]}


def _inner_backends():
    """The backends of the inner ``gemm_fp6`` GEMMs (the cat op's own dispatcher rows left out)."""
    return {r["backend"] for r in dispatch_report() if r["dispatcher"] == "GEMMFP6KernelDispatcher"}


def _ulp(v):
    """bf16 spacing at ``|v|`` (8 significant bits)."""
    e = torch.floor(torch.log2(v.double().abs().clamp_min(2.0**-100)))
    return torch.exp2(e - 7)


@pytest.mark.parametrize("name", ["flux_g32", "g4", "flux2_klein4b"])
def test_default_is_the_flydsl_entry_and_the_hybrid_kernel_is_opt_in(name):
    shape = _SHAPES[name]
    assert tilescale_cat_kernel_for(*shape) is not None
    out, h, ref, want_out = _run(shape, "aiter")
    assert _picks() == {("FLYDSL", "default"): 1} and _inner_backends() == {"FLYDSL"}
    assert _rel(h, ref) < 0.05 and _rel(out, want_out) < 0.05
    reset_dispatch_report()
    out, h, ref, want_out = _run(shape, "tilescale", default_backend=HYBRID.value)
    assert _picks() == {("FLYDSL_HYBRID", "default"): 1} and _inner_backends() == set()
    assert _rel(h, ref) < 0.05 and _rel(out, want_out) < 0.05
    reset_dispatch_report()
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    _run(shape, "tilescale")
    assert _picks() == {("FLYDSL_HYBRID", "user"): 1}


@pytest.mark.parametrize("name", ["flux_g32", "g4", "flux2_klein4b"])
@pytest.mark.parametrize("how", ["pin", "config_default"])
def test_flydsl_entry_runs_native_gemms_on_aiters_layout(name, how):
    """The FLYDSL entry (user pin, or ``default_backend=FLYDSL`` of the config): two native GEMMs and the torch
    epilogue, within MXFP6's resolution of fp64 and of the two-segment kernel on the same data. The inner GEMMs are
    native (no FLYDSL_HYBRID pick), also without a user pin."""
    shape = _SHAPES[name]
    _, k_h, _, _ = _run(
        shape, "tilescale", default_backend=HYBRID.value
    )  # the kernel, tilescale packs of the same data
    reset_dispatch_report()
    if how == "pin":
        GlobalBackendManager.set_gemm_backend(NATIVE, PrecisionType.FP6)
        out, h, ref, want_out = _run(shape, "aiter")
        assert _picks() == {("FLYDSL", "user"): 1}
    else:
        out, h, ref, want_out = _run(shape, "aiter", default_backend=NATIVE.value)
        assert _picks() == {("FLYDSL", "default"): 1}
    assert _inner_backends() == {"FLYDSL"}
    assert _rel(h, ref) < 0.05 and _rel(out, want_out) < 0.05
    assert (
        _rel(h, k_h) < 2e-2
    )  # different pack layouts quantise alike; plus the extra rounding of two partial sums


@pytest.mark.parametrize(
    "name, chunk_rows",
    [("flux_g32", None), ("g4", None), ("flux2_klein4b", None), ("flux_g32", 1000)],
    ids=["flux_g32", "g4", "flux2_klein4b", "flux_g32_in_chunks"],
)
def test_flydsl_entry_is_its_contract_bitwise_and_two_steps_from_the_kernel(monkeypatch, name, chunk_rows):
    """The FLYDSL entry equals a torch emulation of its contract built from the two native ``gemm_fp6`` outputs, bit
    for bit, and the two-segment kernel (tilescale packs of the same data) within 2 bf16 steps of ``|h|`` plus the
    rounding of the two partial sums (the two-GEMM entry rounds each GEMM to bf16 first). These shapes fit one chunk
    of the torch epilogue, so one case sets a small chunk size and the epilogue runs several chunks on the real GEMMs."""
    shape = _SHAPES[name]
    m, n, k, k2, batch = shape
    if chunk_rows is not None:
        monkeypatch.setattr(cat, "_EPILOGUE_CHUNK_ELEMS", chunk_rows * n)
        assert len(list(cat._epilogue_chunks(m, batch, n))) > 1
    xa, xm, wa, wm, bias, x, gate = _case(shape)
    ts = _packs(xa, xm, wa, wm, "tilescale")
    k_out, k_h = torch.empty_like(x), torch.empty_like(x)
    gemm_fp6_cat_out_impl(*ts, bias, x, gate, k_out, k_h, k, k2, "tilescale", HYBRID.value)
    assert _picks() == {("FLYDSL_HYBRID", "default"): 1}
    packs = _packs(xa, xm, wa, wm, "aiter")
    f_out, f_h = torch.empty_like(x), torch.empty_like(x)
    gemm_fp6_cat_out_impl(*packs, bias, x, gate, f_out, f_h, k, k2, "aiter", None)
    assert _picks() == {("FLYDSL_HYBRID", "default"): 1, ("FLYDSL", "default"): 1}
    g = ScalingGranularity.MX_BLOCKWISE.value
    a1 = gemm_fp6_impl(*packs[:4], m, n, k, torch.bfloat16, g, None, "aiter", NATIVE.value)
    a2 = gemm_fp6_impl(*packs[4:], m, n, k2, torch.bfloat16, g, None, "aiter", NATIVE.value)
    h32 = (a1.float() + a2.float()).bfloat16().float() + bias.float()
    rows = torch.arange(m, device="cuda") % batch
    want_out = (h32 * gate.float()[rows] + x.float()).bfloat16()
    assert torch.equal(f_h, h32.bfloat16()) and torch.equal(f_out, want_out)
    # per element against the kernel: two bf16 steps of |h|, plus the three half-step roundings of the partial sums
    # (each GEMM's result, then their sum) that the kernel's single fp32 accumulator does not make: 1.5 * 2^-8 of
    # |a1| + |a2| at most, bounded here by 2^-7
    slack = 2 * _ulp(k_h) + 2.0**-7 * (a1.double().abs() + a2.double().abs())
    assert bool(((f_h.double() - k_h.double()).abs() <= slack).all())
    gate_rows = gate.double().abs()[rows]
    slack_out = slack * gate_rows + 2 * _ulp(torch.maximum(k_out.double().abs(), x.double().abs()))
    assert bool(((f_out.double() - k_out.double()).abs() <= slack_out).all())


def test_the_hybrid_setting_on_aiters_layout_is_the_flydsl_entry_bit_for_bit(monkeypatch):
    """A FLYDSL_HYBRID pin or ``default_backend`` on AITER's layout selects the FLYDSL entry (no error, no fallback, no
    strict error), the way ``gemm_fp6`` runs the hybrid's aiter entry there. Under the pin the inner GEMMs run on the
    hybrid's aiter entry, under ``default_backend`` on the native kernel, and ``out`` and ``h`` are bit for bit the
    native run's: the two FlyDSL backends return the same bits."""
    import primus_turbo.common.envs as envs

    shape = _SHAPES["g4"]
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    try:
        want_out, want_h, _, _ = _run(shape, "aiter")
        assert _picks() == {("FLYDSL", "default"): 1} and _inner_backends() == {"FLYDSL"}
        reset_dispatch_report()
        out, h, ref, want_ref = _run(shape, "aiter", default_backend=HYBRID.value)
        assert _picks() == {("FLYDSL", "default"): 1} and _inner_backends() == {"FLYDSL"}
        assert torch.equal(out, want_out) and torch.equal(h, want_h)
        assert _rel(h, ref) < 0.05 and _rel(out, want_ref) < 0.05
        reset_dispatch_report()
        GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
        out, h, _, _ = _run(shape, "aiter")
        assert _picks() == {("FLYDSL", "user"): 1} and _inner_backends() == {"FLYDSL_HYBRID"}
        assert torch.equal(out, want_out) and torch.equal(h, want_h)
    finally:
        monkeypatch.delenv("PRIMUS_TURBO_STRICT_DISPATCH")
        envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")


def test_tilescale_operands_without_an_opt_in_are_a_warned_fallback_and_strict_mode_raises(monkeypatch):
    """With no pin, ``default_backend`` or ``fp6:autotune`` the default (FLYDSL) cannot read tilescale operands: the
    dispatcher's fallback runs the hybrid kernel, the only reader, as it does for ``gemm_fp6``: warned, a FALLBACK row,
    and an error under STRICT_DISPATCH. The result is the kernel's."""
    import primus_turbo.common.envs as envs
    from primus_turbo.pytorch.core import backend as backend_module

    shape = _SHAPES["g4"]
    warnings = []
    monkeypatch.setattr(backend_module.logger, "warning", lambda msg, *a, **kw: warnings.append(msg))
    out, h, ref, want_out = _run(shape, "tilescale")
    assert _picks() == {("FLYDSL_HYBRID", "fallback"): 1} and _inner_backends() == set()
    assert len(warnings) == 1 and "fallback backend FLYDSL_HYBRID" in warnings[0]
    assert _rel(h, ref) < 0.05 and _rel(out, want_out) < 0.05
    k_out, k_h, _, _ = _run(shape, "tilescale", default_backend=HYBRID.value)
    assert torch.equal(out, k_out) and torch.equal(h, k_h)  # the same kernel, opted in
    monkeypatch.setenv("PRIMUS_TURBO_STRICT_DISPATCH", "1")
    envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")
    try:
        with pytest.raises(RuntimeError, match="STRICT_DISPATCH"):
            _run(shape, "tilescale")
        _run(shape, "tilescale", default_backend=HYBRID.value)  # opted in: no fallback
    finally:
        monkeypatch.delenv("PRIMUS_TURBO_STRICT_DISPATCH")
        envs.reset_cache("PRIMUS_TURBO_STRICT_DISPATCH")


def test_off_table_gate_rows_have_no_tilescale_reader_and_raise():
    """A gate table of 24 rows is outside the two-segment kernel's rule: FLYDSL_HYBRID refuses the tilescale call, the
    FLYDSL entry reads AITER's layout only, so the call raises (the plan never packs tilescale there:
    ``mxfp6_cat_supported``); the same data in AITER's layout runs the FLYDSL entry."""
    shape = _SHAPES["off_table_g24"]
    assert tilescale_cat_kernel_for(*shape) is None
    with pytest.raises(ValueError, match="nothing can read the tilescale operands"):
        _run(shape, "tilescale", default_backend=HYBRID.value)
    GlobalBackendManager.set_gemm_backend(HYBRID, PrecisionType.FP6)
    with pytest.raises(ValueError, match="cannot handle"):  # a pin that cannot take the call raises
        _run(shape, "tilescale")
    GlobalBackendManager.reset()
    out, h, ref, want_out = _run(shape, "aiter")
    assert _picks() == {("FLYDSL", "default"): 1}
    assert _rel(h, ref) < 0.05 and _rel(out, want_out) < 0.05


def test_aiter_pin_runs_aiters_gemms_on_aiters_layout():
    GlobalBackendManager.set_gemm_backend(BackendType.AITER, PrecisionType.FP6)
    out, h, ref, want_out = _run(_SHAPES["g4"], "aiter")
    assert _picks() == {("AITER", "user"): 1}
    assert _inner_backends() == {"AITER"}
    assert _rel(h, ref) < 0.05 and _rel(out, want_out) < 0.05


def test_autotune_never_races_the_cat_backends():
    GlobalBackendManager.set_auto_tune(True)
    _run(_SHAPES["g4"], "tilescale", default_backend=HYBRID.value)
    assert _picks() == {("FLYDSL_HYBRID", "default"): 1}
    reset_dispatch_report()
    _run(_SHAPES["g4"], "aiter")
    assert _picks() == {("FLYDSL", "default"): 1}
