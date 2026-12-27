###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The operators' choice of a kernel for low-precision operands (``kernels/gemm/dispatch.py``, ``dispatch_fp8.py``,
``dispatch_fp4.py``, ``kernels/grouped_gemm/dispatch_fp8.py``): the defaults per architecture, what a tuned choice may serve,
and how an MXFP8 grouped call reads in the words of its harnesses."""

import pytest
import torch

from primus_turbo.common.device import is_gfx1250
from primus_turbo.kernels.gemm import dispatch
from primus_turbo.kernels.gemm import dispatch_fp4 as fp4
from primus_turbo.kernels.gemm import dispatch_fp6 as fp6
from primus_turbo.kernels.gemm import dispatch_fp8 as fp8
from primus_turbo.kernels.grouped_gemm import dispatch as dispatch_grouped
from primus_turbo.kernels.grouped_gemm import dispatch_fp8 as dispatch_grouped_fp8
from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
    float8_e4m3,
)
from primus_turbo.pytorch.ops import gemm_fp8, grouped_gemm_fp8

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

BF16 = torch.bfloat16
TENSORWISE, ROWWISE = ScalingGranularity.TENSORWISE, ScalingGranularity.ROWWISE
BLOCKWISE, MX = ScalingGranularity.BLOCKWISE, ScalingGranularity.MX_BLOCKWISE


@pytest.fixture
def arch(monkeypatch):
    """Sets the architecture the dispatch sees, with the CK kernels built."""

    def fake(name):
        for module in (dispatch, fp8, fp4, fp6, dispatch_grouped, dispatch_grouped_fp8):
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
    kernel (``kernels/gemm/defaults``). The grouped GEMM's is CK where it runs and accumulates nothing, and for MXFP8
    that of ``kernels/grouped_gemm/defaults``: FlyDSL's Cells where an architecture has them."""
    arch(name)
    a = torch.zeros(1)
    dense = {g: dispatch._default(fp8.CONTRACT[g], a).name for g in ScalingGranularity}
    mx = "FLYDSL" if name == "gfx1250" else "HIPBLASLT"
    assert dense == {TENSORWISE: "HIPBLASLT", ROWWISE: "TRITON", BLOCKWISE: "TRITON", MX: mx}
    assert dispatch._default("gemm", a) is BackendType.HIPBLASLT
    assert dispatch._default(fp8.CONTRACT[TENSORWISE], a, BackendType.CK) is BackendType.CK
    turbo = dispatch._default(fp8.CONTRACT[MX], a, BackendType.TURBO)
    assert turbo is (BackendType.FLYDSL if name == "gfx1250" else BackendType.TURBO)
    assert fp8.prefers_nt() is (name != "gfx942")

    grouped = lambda *args: dispatch_grouped_fp8._default(a, *args).backend.name  # noqa: E731
    m = dispatch_grouped_fp8.GROUPED_M_MX.harness, dispatch_grouped_fp8.GROUPED_M_LIBRARY
    k = dispatch_grouped_fp8.VARIABLE_K_MX.harness, dispatch_grouped_fp8.VARIABLE_K_LIBRARY
    library = "HIPBLASLT" if name == "gfx1250" else "CK"
    assert [grouped(*m, TENSORWISE), grouped(*m, ROWWISE)] == [library] * 2
    assert grouped(*k, TENSORWISE, True) == "HIPBLASLT"
    mx = ["CK", "HIPBLASLT"] if name == "gfx942" else ["FLYDSL"] * 2
    assert [grouped(*m, MX), grouped(*k, MX, True)] == mx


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
        (fp4.GEMMFP4KernelDispatcher, dense, (64, 64)),
        (dispatch_grouped_fp8.GroupedGEMMFP8VariableKKernelDispatcher, grouped, (2, 64, 64)),
    ):
        fp32, bf16 = torch.zeros(shape), torch.zeros(shape, dtype=BF16)
        wide = torch.zeros(*shape[:-1], 128)[..., ::2]
        keys = [dispatcher.make_key(**call)]
        keys += [dispatcher.make_key(**call, inplace_add_to_out=True, out=out) for out in (fp32, bf16, wide)]
        assert len(set(keys)) == 4, dispatcher.__name__


@needs_gpu
@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_auto_tune_keeps_a_fused_gradient(monkeypatch, grouped):
    """A returned weight gradient, then a fused one of the same shape, with auto-tune on and CK the winner of the first:
    CK does not accumulate, and the second must reach ``main_grad`` all the same, once."""
    if not fp8.build_ck() or is_gfx1250():
        pytest.skip("CK runs neither here nor in this build")
    dispatcher = (
        dispatch_grouped_fp8.GroupedGEMMFP8VariableKKernelDispatcher
        if grouped
        else fp8.GEMMFP8KernelDispatcher
    )
    ck = dispatcher._backends[BackendType.CK].impl
    ck = getattr(ck, "existing_kernel", ck)  # a backend with Cells: its kernel outside them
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
    cells, call = dispatch_grouped_fp8.GROUPED_M_MX, _mx_grouped()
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
        ({"granularity": TENSORWISE}, "not an MXFP8 call"),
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
    cells = dispatch_grouped_fp8.GROUPED_M_MX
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
    cells = dispatch_grouped_fp8.VARIABLE_K_MX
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
