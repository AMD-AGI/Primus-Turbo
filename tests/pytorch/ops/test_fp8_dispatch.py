###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The operators' choice of a kernel for low-precision operands (``pytorch/ops/gemm/dispatch/api.py``, ``_fp8.py``,
``pytorch/ops/grouped_gemm/dispatch/_fp8.py``): the defaults per architecture, what a tuned choice may serve, how an
MXFP8 grouped call reads in the words of its harnesses, and what the Cell that runs a call takes."""

import pytest
import torch

from primus_turbo.common.backend import BackendChoice
from primus_turbo.common.device import build_ck, is_gfx950, is_gfx1250
from primus_turbo.common.operand_format import mx
from primus_turbo.kernels import _build
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.dispatch import _cells as _dispatch_cells
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
    check_mxfp8_support,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.ops import gemm_fp8, grouped_gemm_fp8, mx_wgrad_accum_supported
from primus_turbo.pytorch.ops.gemm.dispatch import _fp8 as fp8
from primus_turbo.pytorch.ops.gemm.dispatch import api as dispatch
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import _fp8 as dispatch_grouped_fp8
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import api as dispatch_grouped

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

BF16 = torch.bfloat16
TENSORWISE, ROWWISE = ScalingGranularity.TENSORWISE, ScalingGranularity.ROWWISE
BLOCKWISE, MX = ScalingGranularity.BLOCKWISE, ScalingGranularity.MX_BLOCKWISE


@pytest.fixture
def arch(monkeypatch):
    """Sets the architecture the dispatch sees, with the CK kernels built."""

    def fake(name):
        modules = (dispatch, fp8)
        monkeypatch.setattr(_build, "_installed", lambda library: True)
        _dispatch_cells._lacks.cache_clear()
        for module in (*modules, dispatch_grouped, dispatch_grouped_fp8):
            for known in ("gfx942", "gfx950", "gfx1250"):
                if hasattr(module, f"is_{known}"):
                    monkeypatch.setattr(module, f"is_{known}", lambda known=known: known == name)
            for attr, value in (("arch_of", lambda index=None: name), ("build_ck", lambda: True)):
                if hasattr(module, attr):
                    monkeypatch.setattr(module, attr, value)

    return fake


@pytest.mark.parametrize("name", ["gfx942", "gfx950", "gfx1250"])
def test_the_default_backends(arch, name):
    """The dense GEMM's default follows the scales, and a config may name another one; gfx1250's MXFP8 GEMMs have one
    kernel (``pytorch/ops/gemm/dispatch/policies``). The grouped GEMM's is CK where it runs and accumulates nothing,
    and for MXFP8 that of ``pytorch/ops/grouped_gemm/dispatch/policies``: FlyDSL's Cells where an architecture has
    them."""
    arch(name)
    a = torch.zeros(1)
    dense = {g: dispatch._default(fp8.CONTRACT[g], a).name for g in ScalingGranularity}
    mx = {"gfx950": "TURBO", "gfx1250": "FLYDSL"}.get(name, "HIPBLASLT")
    assert dense == {TENSORWISE: "HIPBLASLT", ROWWISE: "TRITON", BLOCKWISE: "TRITON", MX: mx}
    assert dispatch._default("gemm", a) is BackendType.HIPBLASLT
    assert dispatch._default(fp8.CONTRACT[TENSORWISE], a, BackendType.CK) is BackendType.CK
    turbo = dispatch._default(fp8.CONTRACT[MX], a, BackendType.TURBO)
    assert turbo is (BackendType.FLYDSL if name == "gfx1250" else BackendType.TURBO)
    assert dispatch.prefers_nt() is (name != "gfx942")

    grouped = lambda *args: dispatch_grouped_fp8._default(a, *args).backend.name  # noqa: E731
    harness = dispatch_grouped_fp8.HARNESS
    library = "HIPBLASLT" if name == "gfx1250" else "CK"
    assert [grouped(harness[TENSORWISE, False]), grouped(harness[ROWWISE, False])] == [library] * 2
    assert [grouped(harness[TENSORWISE, True]), grouped(harness[ROWWISE, True])] == [library] * 2
    assert grouped(harness[TENSORWISE, True], True) == "HIPBLASLT"
    # no MXFP8 GEMM of gfx942: neither library runs it
    mx = ["HIPBLASLT", "HIPBLASLT"] if name == "gfx942" else ["FLYDSL"] * 2
    assert [grouped(harness[MX, False]), grouped(harness[MX, True], True)] == mx


def test_a_choice_for_a_returning_call_does_not_serve_an_accumulating_one():
    """A cached choice runs without ``can_handle``: a backend without a beta=1 epilogue, tuned for the call that
    returns its result, would leave ``out`` as it was. One ``out`` is told from another by what ``can_handle`` asks
    about it."""
    a, scale = torch.zeros(64, 64, dtype=float8_e4m3), torch.ones(1)
    dense = dict(a=a, b=a, a_scale_inv=scale, b_scale_inv=scale, trans_a=False, trans_b=True, trans_c=False)
    dense.update(out_dtype=BF16, granularity=TENSORWISE)
    lens, offs = torch.tensor([32, 32]), torch.tensor([0, 32, 64])
    grouped = dict(a=a, b=a, a_scales=scale, b_scales=scale, group_lens=lens, group_offs=offs, num_cu=None)
    grouped.update(trans_a=True, trans_b=False, trans_c=False, out_dtype=BF16, granularity=TENSORWISE)
    for dispatcher, call, shape in (
        (fp8.GEMMFP8KernelDispatcher, dense, (64, 64)),
        (dispatch_grouped_fp8.GroupedGEMMFP8VariableKKernelDispatcher, grouped, (2, 64, 64)),
    ):
        fp32, bf16 = torch.zeros(shape), torch.zeros(shape, dtype=BF16)
        wide = torch.zeros(*shape[:-1], 128)[..., ::2]
        keys = [dispatcher.make_key(**call)]
        keys += [dispatcher.make_key(**call, inplace_add_to_out=True, out=out) for out in (fp32, bf16, wide)]
        assert len(set(keys)) == 4, dispatcher.__name__


def test_the_key_of_an_fp8_call_holds_its_scales():
    """The key of a dense FP8 call is its request metadata: scales that differ in what the words of the call read
    (shape, dtype, contiguity) make another kind of call, as do equal ones of another layout. The key held the rank
    of the scales alone before."""
    a = torch.zeros(64, 32, dtype=float8_e4m3)
    rows = torch.ones(64)
    call = dict(a=a, b=a, a_scale_inv=rows, b_scale_inv=rows, trans_a=False, trans_b=True, trans_c=False)
    call.update(out_dtype=BF16, granularity=ROWWISE)
    scales = (rows, rows.view(64, 1), rows.to(BF16), torch.ones(64, 2)[:, 0])
    keys = [fp8.GEMMFP8KernelDispatcher.make_key(**{**call, "a_scale_inv": scale}) for scale in scales]
    assert len(set(keys)) == len(scales)
    assert (
        fp8.GEMMFP8KernelDispatcher.make_key(**call) == keys[0]
    )  # (a clone on the host may be aligned otherwise)


@needs_gpu
@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_auto_tune_keeps_a_fused_gradient(monkeypatch, grouped):
    """A returned weight gradient, then a fused one of the same shape, with auto-tune on and CK the winner of the first:
    CK does not accumulate, and the second must reach ``main_grad`` all the same, once."""
    if not build_ck() or is_gfx1250():
        pytest.skip("CK runs neither here nor in this build")
    dispatcher = (
        dispatch_grouped_fp8.GroupedGEMMFP8VariableKKernelDispatcher
        if grouped
        else fp8.GEMMFP8KernelDispatcher
    )
    kernel = (
        "grouped_gemm/generic/fp8_tensorwise_variable_k_ck" if grouped else "gemm/generic/fp8_tensorwise_ck"
    )
    ck = dispatcher._cells.cell_backend(kernel)
    monkeypatch.setattr(dispatcher, "_cache", type(dispatcher._cache)(16))
    monkeypatch.setattr(
        dispatcher, "profile", classmethod(lambda cls, impl, **kw: 1.0 if impl is ck else 2.0)
    )
    gen = torch.Generator(device="cuda").manual_seed(0)
    x, dy = (torch.randn(256, 256, device="cuda", generator=gen).to(BF16) for _ in range(2))
    lens = torch.tensor([100, 156], device="cuda")
    w0 = torch.randn(*((2,) if grouped else ()), 256, 256, device="cuda", generator=gen).to(BF16)

    def backward(fuse):
        w = torch.nn.Parameter(w0.clone())
        w.main_grad, w.grad_added_to_main_grad = torch.full(w.shape, 2.0, device="cuda"), False
        options = dict(trans_b=True, config=Float8QuantConfig(), fuse_bgrad_accum_pattern=fuse)
        inputs = (x.clone().requires_grad_(), w) + ((lens,) if grouped else ())
        (grouped_gemm_fp8 if grouped else gemm_fp8)(*inputs, **options).backward(dy)
        return w.main_grad - 2.0 if fuse else w.grad.float()

    GlobalBackendManager.set_auto_tune(True)
    reset_dispatch_report()
    try:
        returned = backward(None)
        assert "CK" in {r["backend"] for r in dispatch_report() if r["dispatcher"] == dispatcher.__name__}
        fused = backward("megatron")
    finally:
        GlobalBackendManager.reset()
    assert returned.abs().max() > 1
    assert (fused - returned).norm() < 1e-2 * returned.norm()


@needs_gpu
@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_only_a_pinned_choice_may_store(monkeypatch, grouped):
    """The caller's leave to store into ``out`` reaches the dispatcher of an MXFP8 wgrad only where every write of one
    ``out`` runs the same choice: a pinned kernel, or a pinned backend while auto-tune is off. The dispatcher's own
    choice can change from one step to the next, and would then add into a ``main_grad`` left uncleared for a store."""
    if grouped:
        dispatcher = dispatch_grouped_fp8.GroupedGEMMFP8VariableKKernelDispatcher
        kernel, backend = "grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl", BackendType.FLYDSL
        pin = GlobalBackendManager.set_grouped_gemm_backend
    else:
        dispatcher = fp8.GEMMFP8KernelDispatcher
        kernel, backend = "gemm/gfx950/mxfp8_nt_4wave_hip", BackendType.TURBO
        pin = GlobalBackendManager.set_gemm_backend
    monkeypatch.setattr(
        dispatcher, "dispatch", classmethod(lambda cls, *choices, **kw: kw.get("may_store", False))
    )
    a = torch.zeros(64, 256, dtype=float8_e4m3, device="cuda")
    scales = torch.zeros(64, 8, dtype=torch.uint8, device="cuda")
    out = torch.zeros(64, 64, device="cuda")
    lens, offs = torch.tensor([64], device="cuda"), torch.tensor([0, 64], device="cuda")

    def stores(auto_tune=False, **pinned):
        GlobalBackendManager.reset()
        GlobalBackendManager.set_auto_tune(auto_tune)
        if pinned:
            pin(precision=PrecisionType.FP8, **pinned)
        if grouped:
            return dispatch_grouped_fp8.grouped_gemm_fp8_variable_k_into(
                a, a, scales, scales, lens, offs, True, False, False, BF16, MX, out, may_store=True
            )
        return dispatch.gemm_fp8_add(a, scales, False, a, scales, True, BF16, False, MX, out, may_store=True)

    try:
        assert not stores()
        assert stores(backend=backend) and stores(kernel=kernel)
        assert not stores(auto_tune=True, backend=backend) and stores(auto_tune=True, kernel=kernel)
    finally:
        GlobalBackendManager.reset()


def _mx_grouped(n=32, k=256, block16=False, groups=2, rows=64):
    """The operands of an MXFP8 grouped-M call on the GPU: ``a`` ``[rows, k]``, ``b`` ``[groups, n, k]``, and their
    scales row-major or packed (block16, in gfx1250's E4M3)."""
    dtype = torch.float8_e4m3fn if block16 else float8_e4m3
    a = torch.zeros(rows, k, dtype=dtype, device="cuda")
    b = torch.zeros(groups, n, k, dtype=dtype, device="cuda")

    def scales(*lead, rows):
        tail = (-(-rows // 32), k // 128, 32, 4) if block16 else (rows, k // 32)
        return torch.zeros(*lead, *tail, dtype=torch.uint8, device="cuda")

    offs = torch.arange(groups + 1, device="cuda") * (rows // groups)
    call = dict(a=a, b=b, a_scales=scales(rows=rows), b_scales=scales(groups, rows=n), group_lens=offs.diff())
    call.update(group_offs=offs, trans_a=False, trans_b=True, out_dtype=BF16, granularity=MX, num_cu=None)
    return call


def _said(cells, call):
    return [(c.arch, c.precision, dict(c.shape), dict(c.form), c.how) for c in cells.calls(**call)]


@needs_gpu
@pytest.mark.gfx1250
def test_the_wording_of_an_mxfp8_grouped_m_call(arch):
    """The operand format by the scales and ``b_k_blocked``, the out dtype, and a limit on the CUs as a hint: worded
    with ``cap_cu`` first and without it for a Cell that does not take it. A call of no format is not worded."""
    arch("gfx950")
    cells, call = dispatch_grouped_fp8.GROUPED_M_FP8, _mx_grouped()
    shape = {"g": 2, "m": 64, "n": 32, "k": 256}
    assert _said(cells, call) == [("gfx950", "mxfp8_e4m3", shape, {}, ())]
    assert _said(cells, {**call, "b_k_blocked": True}) == [
        ("gfx950", "mxfp8_e4m3", shape, {"operand_format": "b_k_blocked"}, ())
    ]
    assert [f for *_, f, _ in _said(cells, {**call, "out_dtype": torch.float16})] == [{"out": "fp16"}]
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    assert [f for *_, f, _ in _said(cells, {**call, "num_cu": cus // 2})] == [{"cap_cu": True}, {}]
    assert [f for *_, f, _ in _said(cells, {**call, "num_cu": cus})] == [{}]  # all of them: no limit
    for change, why in (
        ({"granularity": BLOCKWISE}, "no harness has words"),
        ({"out_dtype": torch.float32}, "not bfloat16 or float16"),
        ({"b_scales": call["b_scales"][:, :16]}, "no format"),
    ):
        assert _said(cells, {**call, **change}) == [], change
        assert why in cells.why_no_call(None, **{**call, **change}), change


@needs_gpu
@pytest.mark.gfx1250
def test_block16_operands_of_the_grouped_m_call(arch):
    """Packed scales are block16 where ``n`` is a multiple of 32 (the packed scales of ``b`` hold 32 of its rows)."""
    if float8_e4m3 is not torch.float8_e4m3fn:
        pytest.skip("block16 is E4M3FN, which this process's E4M3 is not")
    arch("gfx1250")
    cells = dispatch_grouped_fp8.GROUPED_M_FP8
    assert [f for *_, f, _ in _said(cells, _mx_grouped(block16=True))] == [{"operand_format": "block16"}]
    assert _said(cells, _mx_grouped(n=48, block16=True)) == []
    assert _said(cells, {**_mx_grouped(block16=True), "b_k_blocked": True}) == []


@needs_gpu
@pytest.mark.gfx1250
@pytest.mark.parametrize("trans_c", [False, True])
def test_the_wording_of_an_mxfp8_variable_k_call(arch, trans_c):
    """The column copies ``a`` ``[m, k]`` and ``b`` ``[n, k]`` (exchanged by ``trans_c``), and the writes: an ``out``
    that may be replaced and is fp32 is worded as an overwrite first, then as an addition."""
    arch("gfx950")
    cells = dispatch_grouped_fp8.VARIABLE_K_FP8
    a, b = (torch.zeros(rows, 512, dtype=float8_e4m3, device="cuda") for rows in (64, 96))
    sa, sb = (torch.zeros(t.shape[0], 16, dtype=torch.uint8, device="cuda") for t in (a, b))
    offs = torch.tensor([0, 128, 512], device="cuda")
    call = dict(a=a, b=b, a_scales=sa, b_scales=sb, group_lens=offs.diff(), group_offs=offs, trans_a=False)
    call.update(trans_b=False, trans_c=trans_c, out_dtype=BF16, granularity=MX, num_cu=None)
    m, n = (96, 64) if trans_c else (64, 96)
    shape = {"g": 2, "m": m, "n": n, "k": 512}
    assert _said(cells, call) == [("gfx950", "mxfp8_e4m3", shape, {}, ("overwrite",))]
    fp32, bf16 = torch.zeros(2, m, n, device="cuda"), torch.zeros(2, m, n, dtype=BF16, device="cuda")
    into = dict(call, inplace_add_to_out=True)
    added = {"write": "add"}
    assert [(f, h) for *_, f, h in _said(cells, {**into, "out": bf16, "may_store": True})] == [
        (added, ("add",))
    ]
    assert [(f, h) for *_, f, h in _said(cells, {**into, "out": fp32})] == [
        ({**added, "out": "fp32"}, ("add",))
    ]
    stores = [({"out": "fp32"}, ("overwrite",)), ({**added, "out": "fp32"}, ("add",))]
    assert [(f, h) for *_, f, h in _said(cells, {**into, "out": fp32, "may_store": True})] == stores
    assert _said(cells, {**into, "out": fp32[:1]}) == []
    assert "not a contiguous" in cells.why_no_call(None, **{**into, "out": fp32[:1]})


@needs_gpu
@pytest.mark.parametrize("granularity", [TENSORWISE, ROWWISE])
def test_the_wording_of_a_grouped_call_scaled_per_tensor_or_row(arch, granularity):
    """Grouped-M in NT and NN, and variable-K exchanged for ``trans_c`` with the precision of the exchanged operands,
    each in the words of the harness of its scales; scales of another shape are not worded."""
    arch("gfx950")
    rowwise, e4, e5 = granularity == ROWWISE, float8_e4m3, float8_e5m2
    g, m, n, k = 2, 64, 32, 128
    offs = torch.tensor([0, 24, m], device="cuda")
    a = torch.zeros(m, k, dtype=e4, device="cuda")
    for trans_b, layout in ((True, "NT"), (False, "NN")):
        b = torch.zeros((g, n, k) if trans_b else (g, k, n), dtype=e4, device="cuda")
        sa = torch.ones((m, 1) if rowwise else (), device="cuda")
        sb = torch.ones(((g, n, 1) if trans_b else (g, 1, n)) if rowwise else (), device="cuda")
        call = dict(
            a=a, b=b, a_scales=sa, b_scales=sb, group_lens=offs.diff(), group_offs=offs, trans_a=False
        )
        call.update(trans_b=trans_b, out_dtype=BF16, granularity=granularity, num_cu=None)
        (said,) = dispatch_grouped_fp8.GROUPED_M_FP8.calls(**call)
        assert said.harness == dispatch_grouped_fp8.HARNESS[granularity, False]
        assert (said.layout, said.precision, dict(said.shape)) == (
            layout,
            "fp8_e4m3",
            {"g": g, "m": m, "n": n, "k": k},
        )
        if rowwise:
            assert dispatch_grouped_fp8.GROUPED_M_FP8.calls(**{**call, "b_scales": sb[:1]}) == ()
    lhs, rhs = torch.zeros(k, m, dtype=e5, device="cuda"), torch.zeros(k, n, dtype=e4, device="cuda")
    sa, sb = (torch.ones((1, t.shape[1]) if rowwise else (), device="cuda") for t in (lhs, rhs))
    call = dict(a=lhs, b=rhs, a_scales=sa, b_scales=sb, group_lens=offs.diff(), group_offs=offs, trans_a=True)
    call.update(trans_b=False, trans_c=True, out_dtype=BF16, granularity=granularity, num_cu=None)
    said = dispatch_grouped_fp8.VARIABLE_K_FP8.calls(**call)
    assert [(c.precision, dict(c.form), c.how) for c in said] == [
        ("fp8_e5m2xe4m3", {"trans_c": True}, ("overwrite", False)),
        ("fp8_e4m3xe5m2", {}, ("overwrite", True)),
    ]
    assert {c.harness for c in said} == {dispatch_grouped_fp8.HARNESS[granularity, True]}


# ---- what the kernel that runs a call takes: its Cell's manifest ----


@pytest.mark.parametrize("name", ["gfx942", "gfx950", "gfx1250"])
def test_what_runs_the_mxfp8_gemms_takes(name):
    """``CellDispatcher.takes`` answers for the kernel that runs a call: a Cell by its manifest, and nothing (None)
    where nothing does. So the
    operand format, and whether the MXFP8 weight gradient adds into a ``main_grad``, are answered on every GPU; what
    the bf16 grouped GEMM merges is not changed by it."""
    dense = fp8.GEMMFP8KernelDispatcher.takes(name, "gemm_mxfp8", "NT")
    harness = dispatch_grouped_fp8.VARIABLE_K_FP8.mx_harness
    grouped = dispatch_grouped_fp8.GroupedGEMMFP8VariableKKernelDispatcher.takes(name, harness, "NT")
    if name == "gfx942":  # no MXFP8 GEMM runs there
        assert dense is None and grouped is None
    elif name == "gfx950":
        assert dense == _dispatch_cells.cell_of("gemm/gfx950/mxfp8_nt_4wave_hip").takes
        assert grouped == _dispatch_cells.cell_of("grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl").takes
    else:
        assert dense == _dispatch_cells.cell_of("gemm/gfx1250/mxfp8_nt_tdm_flydsl").takes
    assert _dispatch_cells.operand_formats(dense)[0] == (mx.BLOCK16 if name == "gfx1250" else mx.ROW_MAJOR)
    fp32, half = torch.zeros(64, 64), torch.zeros(64, 64, dtype=BF16)
    # the dense default of gfx950, TURBO's Cell, replaces out
    adds = {"gfx942": (False, False), "gfx950": (False, True), "gfx1250": (True, True)}[name]
    for takes, expected in zip((dense, grouped), adds):
        assert _dispatch_cells.adds_into(takes, fp32) is expected
        assert _dispatch_cells.adds_into(takes, half) is expected
        assert not _dispatch_cells.adds_into(takes, fp32[:, ::2])

    pin = lambda backend: fp8.GEMMFP8KernelDispatcher.takes(  # noqa: E731
        name, "gemm_mxfp8", "NT", BackendChoice(backend=backend)
    )
    assert pin(BackendType.CK) is None  # no MXFP8 GEMM of CK
    if name == "gfx950":  # hipBLASLt's Cell adds into out
        assert _dispatch_cells.adds_into(pin(BackendType.HIPBLASLT), fp32)
    assert dispatch_grouped._default_adds(name) is (name == "gfx1250")


@needs_gpu
@pytest.mark.gfx1250
def test_a_library_runs_the_forms_it_names(arch):
    """hipBLASLt's MXFP8 Cell reads operands row-major (its manifest's ``takes``): a call of ``block16`` operands is not
    run by it, and the reason names the form."""
    if float8_e4m3 is not torch.float8_e4m3fn:
        pytest.skip("block16 is E4M3FN, which this process's E4M3 is not")
    arch("gfx950")
    m, n, k = 64, 64, 256
    a, b = (torch.zeros(rows, k, dtype=float8_e4m3, device="cuda") for rows in (m, n))

    def scales(rows, operand_format):
        dtype = torch.uint8 if operand_format == mx.BLOCK16 else torch.float8_e8m0fnu
        return torch.zeros(mx.scale_shape(rows, k, operand_format), dtype=dtype, device="cuda")

    call = dict(a=a, b=b, trans_a=False, trans_b=True, out_dtype=BF16, trans_c=False, granularity=MX)
    block16 = dict(call, a_scale_inv=scales(m, mx.BLOCK16), b_scale_inv=scales(n, mx.BLOCK16))
    row_major = dict(call, a_scale_inv=scales(m, mx.ROW_MAJOR), b_scale_inv=scales(n, mx.ROW_MAJOR))
    hipblaslt = fp8.GEMMFP8KernelDispatcher._backends[BackendType.HIPBLASLT].impl
    assert hipblaslt.select(**row_major) is fp8.CELLS.cell_backend("gemm/gfx950/mxfp8_hipblaslt")
    assert hipblaslt.select(**block16) is None
    assert "block16" in hipblaslt.why_not(**block16)


@needs_gpu
@pytest.mark.gfx1250
def test_mx_wgrad_accum_supported_asks_the_gemm():
    """A framework asks before it lets the MXFP8 weight gradient be added into ``main_grad``: answered by the GEMM of
    the GPU, whatever runs it there, a Cell or a library. True for a contiguous fp32 ``main_grad`` where the GPU runs
    MXFP8 with a kernel that adds, False where it does not (the dense default of gfx950 replaces out), and for a
    ``main_grad`` that is not contiguous."""
    supported = check_mxfp8_support()[0]
    for grouped in (False, True):
        main_grad = torch.zeros((2, 256, 256) if grouped else (256, 256), device="cuda")
        adds = supported and (grouped or not is_gfx950())
        assert mx_wgrad_accum_supported(grouped, main_grad) is adds, grouped
        assert not mx_wgrad_accum_supported(grouped, main_grad[..., ::2]), grouped
    if supported and is_gfx950():
        GlobalBackendManager.set_gemm_backend(BackendType.HIPBLASLT, PrecisionType.FP8)
        try:
            assert mx_wgrad_accum_supported(False, torch.zeros(256, 256, device="cuda"))
        finally:
            GlobalBackendManager.reset()
