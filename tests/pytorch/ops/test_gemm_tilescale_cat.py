###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The two-segment tilescale GEMM with the gated-residual epilogue, run through ``gemm_fp6_cat_out_impl``'s FLYDSL_HYBRID
entry (the kernel op is private: ``test_the_kernel_op_is_private_and_reached_only_through_the_dispatcher``).

Host only: the shape rule (and that it agrees with the generator's), the envelope, the kernel's inline-asm block,
operand validation before any launch. gfx950 (skipped elsewhere), at the shapes of ``gemm_cat_shapes_helper`` (M is
compiled into the kernel, so each is its own kernel): the model shapes inside the envelope at the M they are served at
(M 4096 to 32768: Flux.1's single-block linear2 at N 3072, K 3072 + 12288 and 1 to 64 gate rows, Flux.2 dev, Flux.2
klein 4B, HunyuanImage 2.1, HunyuanVideo; the top corner is M 32768 with 64 gate rows) and the rule's edge cases: the
same widths at a smaller M, gate tables of 256 rows (the per-unit path of the epilogue), K2 < K and a K too short for
a K loop:

  - ``h`` and ``out`` bitwise against the shape-generic tilescale kernel on the K-concatenated operands (the same
    fp32 accumulation order: segment 0's K steps, then segment 1's) followed by a torch emulation of the
    epilogue contract (``h32 = bf16(acc) + bias``, ``h = bf16(h32)``, ``out = bf16(fma(gate, h32, x))``);
  - ``h`` within MXFP6's resolution of the unquantized product, ``out`` the gated residual of ``h``;
  - a strided gate (a chunk of a modulation table) equals its contiguous copy, and repeated runs give the same bits.
"""

import itertools
import re

import pytest
import torch

from primus_turbo.flydsl.gemm.tilescale import ts_gemm_hybrid_asm
from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_asm import TsCat, ts_gemm_cat_asm
from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.gemm import gemm_tilescale_impl as impl
from primus_turbo.pytorch.kernels.gemm import gemm_tilescale_utils as U
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_cat_impl import gemm_fp6_cat_out_impl
from primus_turbo.pytorch.kernels.gemm.gemm_tilescale_utils import (
    TILESCALE_CAT_ENVELOPE,
    TilescaleCatKernel,
    tilescale_cat_kernel_for,
    tilescale_cat_shape_ok,
    tilescale_kernel_for,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    quantize_mxfp6_row,
)
from tests.pytorch.ops.gemm_cat_shapes_helper import (
    CAT_ENVELOPE_SHAPES,
    CAT_SHAPES,
)

requires_gfx950 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950()), reason="tilescale GEMMs require gfx950"
)

M, N, K0, K1, B = 16384, 3072, 3072, 12288, 32


# ── host only ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_kernel_op_is_private_and_reached_only_through_the_dispatcher():
    """No public path runs the two-segment kernel outside ``GEMMFP6CatKernelDispatcher``: the kernel op is private (not
    in ``__all__``, no public name, not under its old op name), and the one call of it in the package is the hybrid
    entry's ``execute``; the kernel's host function is called by that op alone (outside its own module). The calls are
    counted in the package's sources, not looked up by file, so moving a module does not break this."""
    import inspect
    import pathlib

    import primus_turbo
    from primus_turbo.pytorch.kernels.gemm import gemm_fp6_cat_impl as cat

    assert impl.__all__ == []
    assert not hasattr(impl, "gemm_tilescale_cat_out_impl")
    assert not hasattr(torch.ops.primus_turbo, "gemm_tilescale_cat_out_impl")
    texts = [p.read_text() for p in pathlib.Path(primus_turbo.__file__).parent.rglob("*.py")]
    assert not [t for t in texts if "gemm_tilescale_cat_out_impl" in t]
    # the op: its definition and one call, which is the hybrid entry's execute
    assert sum(t.count("_gemm_tilescale_cat_out(") for t in texts) == 2
    assert inspect.getsource(cat.GEMMFP6CatHybridBackend.execute).count("_gemm_tilescale_cat_out(") == 1
    # the kernel's host function: one call outside its own module, which is the op's body
    (own,) = [t for t in texts if "def ts_gemm_a6w6_cat(" in t]
    assert sum(t.count("ts_gemm_a6w6_cat(") for t in texts if t is not own) == 1
    assert inspect.getsource(impl._gemm_tilescale_cat_out._init_fn).count("ts_gemm_a6w6_cat(") == 1


def test_rule():
    kern = tilescale_cat_kernel_for(M, N, K0, K1, B)
    assert kern is not None and (kern.m, kern.n, kern.k, kern.k2, kern.batch) == (M, N, K0, K1, B)
    assert kern.name == f"ts_gemm_a6w6_cat_{M}x{N}x{K0}x{K1}_b{B}"
    for shape in (
        (M // 2, N, K0, K1, B),  # the image rows of a last single block
        (2 * M, N, K0, K1, 64),  # 64 sequences
        (M, 6144, 6144, 18432, 8),  # Flux.2 dev
        (M, 3584, 3584, 14336, 16),  # HunyuanImage 2.1
        (M, N, K1, K0, 1),  # K2 < K, one gate row
        (512, 256, 768, 768, 256),  # the smallest Ks, a tile's worth of gate rows
    ):
        assert tilescale_cat_kernel_for(*shape) is not None, shape
    for shape in (
        (M + 128, N, K0, K1, B),  # M not a multiple of 256
        (M, N + 128, K0, K1, B),  # N not a multiple of 256
        (M, N, K0 + 128, K1 + 128, B),  # K not a multiple of 256
        (M, N, K0 + 256, K1, B),  # K + K2 not a multiple of 512
        (M, N, 512, K1, B),  # K below 768
        (M, N, K0, 256, B),  # K2 below 512
        (M, N, K0, K1, 24),  # gate rows not a power of two
        (M, N, K0, K1, 512),  # more gate rows than a tile has
        (M, N, K0, K1, 0),
    ):
        assert tilescale_cat_kernel_for(*shape) is None, shape
    with pytest.raises(ValueError, match="no two-segment tilescale kernel"):
        TilescaleCatKernel(name="ts_gemm_a6w6_cat_x", m=M, n=N, k=K0, k2=K1, batch=24)


def test_rule_agrees_with_the_generator():
    """``tilescale_cat_shape_ok`` (plain arithmetic) is the generator's ``cat_shape_ok``, on a grid around every
    bound; the kernel symbols are the table's names."""
    ts_gemm_hybrid_kernel = pytest.importorskip("primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_kernel")
    ms = (0, 256, 384, 512, 16384)
    ks = (256, 512, 768, 1024, 1280, 3072, 12288)
    gs = (0, 1, 2, 3, 16, 24, 32, 64, 256, 512)
    for shape in itertools.product(ms, ms, ks, ks, gs):
        assert tilescale_cat_shape_ok(*shape) == ts_gemm_hybrid_asm.cat_shape_ok(*shape), shape
    assert U.CAT_MAX_GATE_ROWS == ts_gemm_hybrid_asm.CAT_MAX_GATE_ROWS
    for shape in ((M, N, K0, K1, B), (512, 256, 768, 768, 4)):
        kern = tilescale_cat_kernel_for(*shape)
        assert kern.name == ts_gemm_hybrid_kernel.cat_kernel_name(*shape)
    with pytest.raises(ValueError, match="gate rows"):
        ts_gemm_cat_asm(TsCat(K0 // 128, K1 // 128, M, N, 24))


def test_envelope():
    """The envelope: Flux.1's single block at 32 and 64 sequences (all rows and the image rows) and the other
    single-stream model shapes it was chosen from; its bounds are the bounding box of those shapes, its Ks are the
    separate GEMMs' tilescale classes, and nothing outside the rule is in it."""
    listed = (
        (16384, 6144, 6144, 18432, 8),  # Flux.2 dev
        (16384, 3072, 3072, 9216, 32),  # Flux.2 klein 4B
        (16384, 3584, 3584, 14336, 16),  # HunyuanImage 2.1
        (32768, 3072, 3072, 12288, 1),  # HunyuanVideo, one sequence
        (4096, 3072, 3072, 12288, 8),
    )
    for shape in listed:
        assert TILESCALE_CAT_ENVELOPE.contains(*shape), shape
    for shape in ((M, N, K0, K1, 32), (M // 2, N, K0, K1, 32), (2 * M, N, K0, K1, 64), (M, N, K0, K1, 64)):
        assert TILESCALE_CAT_ENVELOPE.contains(*shape), shape
    assert not TILESCALE_CAT_ENVELOPE.contains(M, N, K0, K1, 24)
    assert not TILESCALE_CAT_ENVELOPE.contains(M, N, K0, K1, 128)  # correct, but not a gate table it covers
    assert not TILESCALE_CAT_ENVELOPE.contains(M + 256, N, K0 + 128, K1, 32)
    lo, hi = TILESCALE_CAT_ENVELOPE.m
    assert not TILESCALE_CAT_ENVELOPE.contains(lo - 256, N, K0, K1, 32)
    assert not TILESCALE_CAT_ENVELOPE.contains(hi + 256, N, K0, K1, 32)
    grid = itertools.product((8192, 16384, 32768), (3072, 6144), (3072, 6144), (9216, 12288), (1, 64))
    for m, n, k, k2, g in grid:
        if TILESCALE_CAT_ENVELOPE.contains(m, n, k, k2, g):
            assert tilescale_cat_shape_ok(m, n, k, k2, g)
            assert tilescale_kernel_for(m, n, k) is not None and tilescale_kernel_for(m, n, k2) is not None


def test_the_shared_shapes_cover_the_envelope():
    """The gfx950 bitwise test runs the kernels a caller gets: every shape of the helper's envelope group is inside
    ``TILESCALE_CAT_ENVELOPE``, the group reaches its lowest and highest M and most gate rows (M is compiled into the
    kernel, so another M does not stand in for it), and the shapes outside the group are outside the envelope."""
    inside = {shape for shape in CAT_SHAPES.values() if TILESCALE_CAT_ENVELOPE.contains(*shape)}
    assert inside == set(CAT_ENVELOPE_SHAPES.values())
    assert min(shape[0] for shape in inside) == TILESCALE_CAT_ENVELOPE.m[0]
    assert max(shape[0] for shape in inside) == TILESCALE_CAT_ENVELOPE.m[1]
    assert max(shape[4] for shape in inside) == max(TILESCALE_CAT_ENVELOPE.gate_rows)


# the block's structure (K loop or none, per-unit gate loads or a preloaded table, K2 < K), from the shared shapes
BLOCK_SHAPES = {
    name: CAT_SHAPES[name] for name in ("flux1_g32", "flux1_g64", "flux1_g1", "k2_below_k", "no_kloop_g256")
}


@pytest.mark.parametrize("shape", BLOCK_SHAPES.values(), ids=BLOCK_SHAPES.keys())
def test_block(shape):
    """The kernel's inline-asm block: both segments' K steps, the segment switch, the epilogue's stores; gate tables
    of more than 32 rows load one gate row per store unit."""
    m, n, k, k2, g = shape
    nb = (k + k2) // 128
    blk = ts_gemm_cat_asm(TsCat(k // 128, k2 // 128, m, n, g))
    if blk.kloop_trips:
        assert blk.kloop_trips >= 2 and blk.kloop_start + 12 * blk.kloop_trips <= nb
        assert blk.steps_emitted + 12 * (blk.kloop_trips - 1) == nb
        assert blk.text.count("s_cbranch_scc1 2b") == 1
    else:  # every step emitted once
        assert blk.steps_emitted == nb and "s_cbranch" not in blk.text
    assert blk.text.count("v_mfma_scale_f32_16x16x128_f8f6f4") == 64 * blk.steps_emitted
    # 32 store units, each storing out and h; x loaded per unit
    assert len(re.findall(r"buffer_store_dwordx4 ", blk.text)) == 64
    assert len(re.findall(r"v_pk_fma_f32 ", blk.text)) == 32 * 4
    # gate loads land in v160-191; so do the x loads of every fourth unit (v192)
    gate_loads = len(re.findall(r"buffer_load_dwordx4 v\[1[6-9]\d:", blk.text)) - 8
    assert gate_loads == (32 if g > 32 else 8)  # one per store unit, or 2 rows x 4 column chunks per tile
    cons = blk.constraints.split(",")
    for reg in ("~{scc}", "~{memory}", "~{v232}", "~{v255}", "~{a255}"):
        assert reg in cons


def _cpu_operands(m=M, n=N, k0=K0, k1=K1, b=B, ldg=None):
    u8 = lambda nbytes: torch.zeros(nbytes, dtype=torch.uint8)  # noqa: E731
    seg = lambda k: (u8(m * k * 3 // 4), u8(m * k // 32), u8(n * k * 3 // 4), u8(n * k // 32))  # noqa: E731
    a, sa, bb, sb = seg(k0)
    a2, sa2, b2, sb2 = seg(k1)
    table = torch.zeros(b, ldg or 3 * n, dtype=torch.bfloat16)
    bf = lambda *s: torch.zeros(*s, dtype=torch.bfloat16)  # noqa: E731
    return [a, sa, bb, sb, a2, sa2, b2, sb2, bf(n), bf(m, n), table[:, :n], bf(m, n), bf(m, n), k0, k1]


def test_validation_runs_before_the_launch():
    ops = _cpu_operands()
    assert impl._select_cat(*ops).name == tilescale_cat_kernel_for(M, N, K0, K1, B).name
    bad = list(ops)
    bad[10] = torch.zeros(24, 3 * N, dtype=torch.bfloat16)[:, :N]  # 24 gate rows: not a power of two
    with pytest.raises(ValueError, match="no tilescale cat kernel"):
        impl._select_cat(*bad)
    bad = list(ops)
    bad[12] = bad[11]  # h aliases out
    with pytest.raises(ValueError, match="must not overlap"):
        impl._select_cat(*bad)
    bad = list(ops)
    bad[10] = torch.zeros(B, 3 * N + 4, dtype=torch.bfloat16)[:, :N]  # row stride not a multiple of 8
    with pytest.raises(ValueError, match="row stride"):
        impl._select_cat(*bad)
    bad = list(ops)
    bad[10] = torch.zeros(N, B, dtype=torch.bfloat16).t()  # column stride not 1
    with pytest.raises(ValueError, match="unit column stride"):
        impl._select_cat(*bad)
    bad = list(ops)
    bad[4] = bad[4][:-16]  # segment 1's A is short
    with pytest.raises(ValueError, match="segment 1"):
        impl._select_cat(*bad)
    bad = list(ops)
    bad[8] = torch.zeros(N, dtype=torch.float32)
    with pytest.raises(ValueError, match="bias"):
        impl._select_cat(*bad)
    bad = list(ops)
    bad[10] = bad[11].view(-1)[: B * N].view(B, N)  # the gate table inside out
    with pytest.raises(ValueError, match="gate and bias must not overlap"):
        impl._select_cat(*bad)
    bad = list(ops)
    bad[8] = bad[12].view(-1)[:N]  # the bias inside h
    with pytest.raises(ValueError, match="gate and bias must not overlap"):
        impl._select_cat(*bad)


_SMALL = (256, 256, 768, 768, 8)  # (M, N, K, K2, gate rows): the smallest shape both segments allow
_OPERANDS = ("a", "a_scale", "b", "b_scale", "a2", "a2_scale", "b2", "b2_scale")


def _beside(nbytes, m, n, shared):
    """A byte buffer of ``nbytes`` and a bf16 [m, n] that begins ``shared`` bytes before the buffer's end: they overlap
    by ``shared`` bytes (none: the target begins where the buffer ends). Both start on a 16-byte boundary."""
    raw = torch.zeros(nbytes - shared + m * n * 2, dtype=torch.uint8)
    return raw[:nbytes], raw[nbytes - shared :].view(torch.bfloat16).view(m, n)


@pytest.mark.parametrize("target", ["out", "h"])
@pytest.mark.parametrize("operand", _OPERANDS)
def test_an_operand_must_not_overlap_out_or_h(operand, target):
    """Finished tiles write ``out`` and ``h`` while the other tiles still read every operand: an operand buffer or
    scale slab sharing a byte with either is refused; one that ends where the target begins is not."""
    m, n, k, k2, b = _SMALL
    i, t = _OPERANDS.index(operand), 11 if target == "out" else 12
    ops = _cpu_operands(m, n, k, k2, b)
    ops[i], ops[t] = _beside(impl._nbytes(ops[i]), m, n, 0)
    impl._select_cat(*ops)  # adjacent
    ops[i], ops[t] = _beside(impl._nbytes(ops[i]), m, n, 16)
    local = operand.replace("2", "")  # the message names a segment's operands a, a_scale, b, b_scale
    with pytest.raises(ValueError, match=rf"operand {local} \(segment {i // 4}\) must not overlap out or h"):
        impl._select_cat(*ops)


def test_the_gate_span_is_checked_against_int32():
    """The kernel forms the gate descriptor's byte size, ``((batch - 1) * ldg + N) * 2``, and the gate's row offsets in
    32-bit arithmetic; the op keeps that span inside the signed Int32 range. A table past the limit is refused, one
    that spans exactly the limit is taken (the limit is lowered to the span of a small table to test the edge; the
    real one is checked below)."""
    m, n, k, k2, b = _SMALL
    ops = _cpu_operands(m, n, k, k2, b, ldg=3 * n)
    span = ((b - 1) * 3 * n + n) * 2
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(impl, "_MAX_INT32", span)
        impl._select_cat(*ops)
        mp.setattr(impl, "_MAX_INT32", span - 1)
        with pytest.raises(ValueError, match=f"gate spans {span} bytes"):
            impl._select_cat(*ops)
    assert impl._MAX_INT32 == 2**31 - 1


def test_a_gate_spanning_more_than_int32_is_refused():
    """A real table past the limit (a row stride that puts the span just beyond it; the allocation is not touched)."""
    m, n, k, k2, b = _SMALL
    ldg = (2**31 // 2 // (b - 1)) // 8 * 8 + 8
    try:
        table = torch.empty_strided((b, n), (ldg, 1), dtype=torch.bfloat16)
    except RuntimeError:
        pytest.skip("cannot reserve the table")
    ops = _cpu_operands(m, n, k, k2, b)
    ops[10] = table
    with pytest.raises(ValueError, match="gate spans"):
        impl._select_cat(*ops)


def test_a_one_row_gate_ignores_its_row_stride():
    """With one gate row the kernel reads no row stride: a view whose size-1 dimension has any stride is taken, and the
    launch passes N (the stride is an Int32 argument)."""
    K = pytest.importorskip("primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_kernel")
    m, n, k, k2, _ = _SMALL
    ops = _cpu_operands(m, n, k, k2, 1)
    ops[10] = torch.zeros(1, n, dtype=torch.bfloat16).as_strided((1, n), (2**40, 1))
    assert impl._select_cat(*ops).name == tilescale_cat_kernel_for(m, n, k, k2, 1).name
    assert K.cat_args(*ops)[-1] == n


def test_a_refused_tilescale_call_says_why(monkeypatch):
    """The op's error for a tilescale call the kernel refuses carries the kernel's own reason (here the gate's row
    stride), not only the advice to pack AITER's layout."""
    from primus_turbo.pytorch.kernels.gemm import gemm_fp6_cat_impl as cat

    monkeypatch.setattr(cat, "is_gfx950_device", lambda device: True)
    m, n, k, k2, b = _SMALL
    ops = _cpu_operands(m, n, k, k2, b)
    # a row stride that is not a multiple of 8
    ops[10] = torch.zeros(b, 3 * n + 4, dtype=torch.bfloat16)[:, :n]
    with pytest.raises(ValueError, match="nothing can read the tilescale operands") as err:
        cat.gemm_fp6_cat_out_impl._init_fn(*ops, "tilescale", BackendType.FLYDSL_HYBRID.value)
    assert f"gate row stride must be >= {n} and a multiple of 8, got {3 * n + 4}" in str(err.value)


def test_a_refused_tilescale_call_says_why_under_a_pin(monkeypatch):
    """The same under a FLYDSL_HYBRID pin (``set_gemm_backend``, ``PRIMUS_TURBO_GEMM_BACKEND=fp6:flydsl_hybrid``),
    where the dispatcher's own error is "User specified backend ... cannot handle the given inputs" and does not
    say why. The words stay: the GPU fallback test matches them."""
    from primus_turbo.pytorch.core.backend import GlobalBackendManager, PrecisionType
    from primus_turbo.pytorch.kernels.gemm import gemm_fp6_cat_impl as cat

    monkeypatch.setattr(cat, "is_gfx950_device", lambda device: True)
    m, n, k, k2, b = _SMALL
    ops = _cpu_operands(m, n, k, k2, b)
    ops[10] = torch.zeros(b, 3 * n + 4, dtype=torch.bfloat16)[
        :, :n
    ]  # a row stride that is not a multiple of 8
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL_HYBRID, PrecisionType.FP6)
    try:
        with pytest.raises(ValueError, match="cannot handle") as err:
            cat.gemm_fp6_cat_out_impl._init_fn(*ops, "tilescale")
    finally:
        GlobalBackendManager.reset()
    assert f"gate row stride must be >= {n} and a multiple of 8, got {3 * n + 4}" in str(err.value)


@pytest.mark.parametrize("operand", _OPERANDS)
def test_an_untagged_operand_of_another_dtype_is_refused_with_its_reason(operand, monkeypatch):
    """A pack tag is only judged where a packer set one, so an untagged blob reaches the kernel's own checks: a bf16
    operand is refused like any operand the kernel cannot read (``can_handle`` is False, a ``ValueError`` names the
    operand, on the default route and under a pin), not by a ``TypeError`` out of ``can_handle``."""
    from primus_turbo.pytorch.core.backend import GlobalBackendManager, PrecisionType
    from primus_turbo.pytorch.kernels.gemm import gemm_fp6_cat_impl as cat

    monkeypatch.setattr(cat, "is_gfx950_device", lambda device: True)
    m, n, k, k2, b = _SMALL
    ops = _cpu_operands(m, n, k, k2, b)
    i = _OPERANDS.index(operand)
    ops[i] = ops[i].view(torch.bfloat16)  # the same bytes, as bf16
    local = operand.replace("2", "")  # the message names a segment's operands a, a_scale, b, b_scale
    why = f"operand {local} (segment {i // 4}) must be a byte (or int32) buffer, got torch.bfloat16"
    assert cat.GEMMFP6CatHybridBackend.can_handle(*ops, "tilescale") is False
    assert why in cat._hybrid_refusal(*ops, "tilescale")
    with pytest.raises(ValueError, match="nothing can read the tilescale operands") as err:
        cat.gemm_fp6_cat_out_impl._init_fn(*ops, "tilescale", BackendType.FLYDSL_HYBRID.value)
    assert why in str(err.value)
    GlobalBackendManager.reset()
    GlobalBackendManager.set_gemm_backend(BackendType.FLYDSL_HYBRID, PrecisionType.FP6)
    try:
        with pytest.raises(ValueError, match="cannot handle") as err:
            cat.gemm_fp6_cat_out_impl._init_fn(*ops, "tilescale")
    finally:
        GlobalBackendManager.reset()
    assert why in str(err.value)


# ── gfx950 ────────────────────────────────────────────────────────────────────────────────────────────────────


# (M, N, K, K2, gate rows) of ``gemm_cat_shapes_helper``: every K + K2 is one a shape-generic kernel serves, for the
# bitwise comparison
GPU_SHAPES, GPU_IDS = list(CAT_SHAPES.values()), list(CAT_SHAPES)


def _gpu_case(shape, seed=0):
    m, n, k, k2, batch = shape
    g = torch.Generator(device="cuda").manual_seed(seed)
    bf = torch.bfloat16
    xa = torch.randn(m, k, device="cuda", generator=g).to(bf)  # the attention output (out-projection input)
    xm = torch.randn(m, k2, device="cuda", generator=g).to(bf)  # GELU(fc1) (fc2 input)
    wa = (torch.randn(n, k, device="cuda", generator=g) * 0.02).to(bf)
    wm = (torch.randn(n, k2, device="cuda", generator=g) * 0.02).to(bf)
    bias = torch.randn(n, device="cuda", generator=g).to(bf)
    x = torch.randn(m, n, device="cuda", generator=g).to(bf)
    table = (0.1 * torch.randn(batch, 3 * n, device="cuda", generator=g)).to(bf)
    gate = table[:, 2 * n :]  # [batch, N], row stride 3N: the chunk AdaLN hands the block
    return xa, xm, wa, wm, bias, x, gate


def _packs(xa, xm, wa, wm):
    a, sa = quantize_mxfp6_row(xa, "ts_a")
    b, sb = quantize_mxfp6_row(wa, "ts_b")
    a2, sa2 = quantize_mxfp6_row(xm, "ts_a")
    b2, sb2 = quantize_mxfp6_row(wm, "ts_b")
    return a, sa, b, sb, a2, sa2, b2, sb2


def _run(packs, bias, x, gate, k, k2):
    out = torch.empty_like(x)
    h = torch.empty_like(x)
    gemm_fp6_cat_out_impl(
        *packs,
        bias,
        x,
        gate,
        out,
        h,
        k,
        k2,
        layout="tilescale",
        default_backend=BackendType.FLYDSL_HYBRID.value,
    )
    return out, h


def _generic(a, sa, b, sb, m, n, k):
    """``A @ B^T`` through the shape-generic tilescale kernel of K's class."""
    from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_kernel import ts_gemm_a6_generic

    kern = tilescale_kernel_for(m, n, k)
    assert kern is not None
    acc = torch.empty(m, n, dtype=torch.bfloat16, device=a.device)
    ts_gemm_a6_generic(a, sa, b, sb, acc, k, kcls=kern.kcls)
    return acc


def _gate_rows(gate, m):
    """sbhd rows: row s * batch + b takes gate row b."""
    return gate.repeat(m // gate.shape[0], 1)


def _epilogue(acc_bf16, bias, x, gate):
    h32 = acc_bf16.float() + bias.float()
    g = _gate_rows(gate, x.shape[0])
    out = (g.double() * h32.double() + x.double()).float().to(torch.bfloat16)
    return out, h32.to(torch.bfloat16)


@requires_gfx950
@pytest.mark.parametrize("shape", GPU_SHAPES, ids=GPU_IDS)
def test_bitwise_against_the_generic_kernel_and_the_epilogue_contract(shape):
    m, n, k, k2, _ = shape
    xa, xm, wa, wm, bias, x, gate = _gpu_case(shape)
    out, h = _run(_packs(xa, xm, wa, wm), bias, x, gate, k, k2)
    # The same codes and scales as one K + K2 operand pair: one accumulator over the same K steps.
    a, sa = quantize_mxfp6_row(torch.cat([xa, xm], 1), "ts_a")
    b, sb = quantize_mxfp6_row(torch.cat([wa, wm], 1), "ts_b")
    acc = _generic(a, sa, b, sb, m, n, k + k2)
    want_out, want_h = _epilogue(acc, bias, x, gate)
    assert torch.equal(h, want_h)
    assert torch.equal(out, want_out)


@requires_gfx950
@pytest.mark.parametrize("shape", GPU_SHAPES, ids=GPU_IDS)
def test_against_the_unquantized_product(shape):
    _, _, k, k2, _ = shape
    xa, xm, wa, wm, bias, x, gate = _gpu_case(shape, 1)
    out, h = _run(_packs(xa, xm, wa, wm), bias, x, gate, k, k2)
    # bf16 inputs through MXFP6 (3 mantissa bits, Hadamard-rotated groups): the sum is within a few percent.
    ref = (xa.double() @ wa.double().t() + xm.double() @ wm.double().t()) + bias.double()
    assert ((h.double() - ref).norm() / ref.norm()).item() < 0.05
    want_out = x.double() + _gate_rows(gate, x.shape[0]).double() * h.double()
    torch.testing.assert_close(out.double(), want_out, rtol=1e-2, atol=1e-2 * want_out.abs().max().item())


@requires_gfx950
@pytest.mark.parametrize("shape", GPU_SHAPES, ids=GPU_IDS)
def test_strided_gate_and_repeatability(shape):
    _, _, k, k2, _ = shape
    xa, xm, wa, wm, bias, x, gate = _gpu_case(shape, 2)
    packs = _packs(xa, xm, wa, wm)
    out, h = _run(packs, bias, x, gate, k, k2)
    out_c, h_c = _run(packs, bias, x, gate.contiguous(), k, k2)
    assert torch.equal(out, out_c) and torch.equal(h, h_c)
    for _ in range(3):
        out_r, h_r = _run(packs, bias, x, gate, k, k2)
        assert torch.equal(out, out_r) and torch.equal(h, h_r)
