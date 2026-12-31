###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The tilescale kernel table and the generator of the kernels' inline-asm block. Host only.

The block is plain Python (``ts_gemm_hybrid_asm``), so its K-loop structure, its operand interface and the table's K
classes are checked here without FlyDSL or a GPU. The kernels themselves are checked on gfx950 through the
launcher (``test_gemm_tilescale.py``).
"""

import re

import pytest

from primus_turbo.flydsl.gemm.gemm_mxfp6_hybrid_common import KLOOP_PERIOD
from primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_asm import (
    generic_kmin,
    generic_ref_nb,
    ts_gemm_asm,
)
from primus_turbo.pytorch.kernels.gemm.gemm_tilescale_utils import (
    TILESCALE_KERNELS,
    tilescale_kernel_for,
)

VARIANTS = [(kcls, bias) for kcls in (0, 4, 8) for bias in (False, True)]
IDS = [f"c{c}{'-bias' if b else ''}" for c, b in VARIANTS]


def test_names_are_unique_and_tilescale_named():
    names = [k.name for k in TILESCALE_KERNELS]
    assert len(names) == len(set(names)) == 6
    assert all(n.startswith("ts_gemm_a6w6_generic_kc") for n in names)


def test_kernel_fields():
    for k in TILESCALE_KERNELS:
        assert k.kcls in (0, 4, 8) and k.kmin % 512 == 0


@pytest.mark.parametrize("kernel", TILESCALE_KERNELS, ids=lambda k: k.name)
def test_table_kmin_is_the_generators(kernel):
    assert kernel.kmin == generic_kmin(kernel.kcls, bias=kernel.bias)


@pytest.mark.parametrize("kernel", TILESCALE_KERNELS, ids=lambda k: k.name)
def test_table_name_is_the_kernel_symbol(kernel):
    """The table names each kernel by the symbol the launcher compiles it under."""
    ts_gemm_hybrid_kernel = pytest.importorskip("primus_turbo.flydsl.gemm.tilescale.ts_gemm_hybrid_kernel")
    assert kernel.name == ts_gemm_hybrid_kernel.generic_kernel_name(kernel.kcls, kernel.bias)


@pytest.mark.parametrize("bias", [False, True])
def test_coverage(bias):
    """Every K that is a multiple of 512 and at least its class minimum is served, by the kernel of its class."""
    kmin = {0: 3072, 4: 2048, 8: 2560}
    for k in range(512, 20000, 512):
        kern = tilescale_kernel_for(512, 768, k, bias=bias)
        cls = (k // 128) % 12
        if k < kmin[cls]:
            assert kern is None, k
        else:
            assert kern is not None and kern.kcls == cls and kern.bias == bias, k
    assert tilescale_kernel_for(512, 768, 3072 + 256, bias=bias) is None  # K % 512
    assert tilescale_kernel_for(500, 768, 3072, bias=bias) is None  # M % 256
    assert tilescale_kernel_for(512, 700, 3072, bias=bias) is None  # N % 256


@pytest.mark.parametrize("kcls,bias", VARIANTS, ids=IDS)
def test_generic_block_is_shared_by_its_class(kcls, bias):
    """The generic block takes the K-loop trips as an operand, so every K of the class must emit the same text,
    and the trip count the kernel computes, (K/128 - steps) / 12 + 1, must be the generator's. (At K = kmin the
    kernel runs the loop body once; the generator only recognises a loop it sees twice, so that K is not emitted
    on its own.)"""
    ref = ts_gemm_asm(generic_ref_nb(kcls), bias=bias)
    nb0 = ref.steps_emitted
    assert nb0 * 128 == generic_kmin(kcls, bias=bias) and (nb0 % KLOOP_PERIOD) == kcls
    for nb in range(nb0 + KLOOP_PERIOD, nb0 + 4 * KLOOP_PERIOD, KLOOP_PERIOD):
        blk = ts_gemm_asm(nb, bias=bias)
        assert blk.text == ref.text and blk.constraints == ref.constraints
        assert blk.kloop_trips == (nb - nb0) // KLOOP_PERIOD + 1


def _execute(blk, trips):
    """The block's instructions in execution order at a trip operand of ``trips``: runs the K-loop counter and the
    branches to the local labels, and drops them (and the labels) from the stream."""
    lines = [ln.strip() for ln in blk.text.split("\n") if ln.strip()]
    labels = {ln[:-1]: i for i, ln in enumerate(lines) if re.fullmatch(r"\d+:", ln)}
    okc = re.search(r"s_sub_u32 (\$\d+), \$\d+, 1\n", blk.text).group(1)
    out, pc, cnt, scc = [], 0, None, False
    while pc < len(lines):
        ln = lines[pc]
        pc += 1
        if re.fullmatch(r"\d+:", ln):
            continue
        if ln.startswith(f"s_mov_b32 {okc},"):
            cnt = trips
        elif ln.startswith(f"s_add_u32 {okc},") and ln.endswith(", 1") and okc not in ln.split(",")[1]:
            cnt = trips + 1
        elif ln == f"s_sub_u32 {okc}, {okc}, 1":
            cnt -= 1
        elif ln == f"s_cmp_lg_u32 {okc}, 0":
            scc = cnt != 0
        elif ln.startswith(("s_cbranch_scc1 ", "s_branch ")):
            if scc or ln.startswith("s_branch "):
                pc = labels[ln.split()[1][:-1]]
        else:
            assert okc not in ln, ln
            out.append(ln)
    return out


@pytest.mark.parametrize("kcls,bias", VARIANTS, ids=IDS)
def test_kloop_entry_runs_every_step_in_order(kcls, bias):
    """The block enters its K loop at a computed point (the steps after the last whole trip that repeat the body
    run as one more, partial trip), so the text holds fewer K128 steps than run. Executed at the kernel's trip
    operand, every K of the class must run K/128 steps: 64 MFMAs and one barrier each (+ the entry barrier), the
    first without accumulator input, and step b on scale VGPR set (b // 2) % 2, half b % 2 -- the order the
    unrolled schedule has."""
    blk = ts_gemm_asm(generic_ref_nb(kcls), bias=bias)
    assert blk.steps_in_text <= blk.steps_emitted
    for nb in range(blk.steps_emitted, blk.steps_emitted + 3 * KLOOP_PERIOD + 1, KLOOP_PERIOD):
        run = _execute(blk, (nb - blk.steps_emitted) // KLOOP_PERIOD + 1)
        mfma = [ln for ln in run if ln.startswith("v_mfma")]
        assert len(mfma) == 64 * nb and sum(ln == "s_barrier" for ln in run) == nb + 1
        for b in range(nb):
            step = mfma[64 * b : 64 * b + 64]
            assert all((", 0, " in ln) == (b == 0) for ln in step)
            sat = {int(re.search(r", v(\d+) op_sel", ln).group(1)) for ln in step}
            assert {(v - 8) // 8 for v in sat} == {(b // 2) % 2} and {v % 2 for v in sat} == {b % 2}


def _operands(blk):
    cons = blk.constraints.split(",")
    outs = [c for c in cons if c.startswith("=")]
    ins = [c for c in cons if not c.startswith(("=", "~"))]
    clob = [c for c in cons if c.startswith("~")]
    return outs, ins, clob


@pytest.mark.parametrize("kcls,bias", VARIANTS, ids=IDS)
def test_generic_block_interface(kcls, bias):
    blk = ts_gemm_asm(generic_ref_nb(kcls), bias=bias)
    outs, ins, clob = _operands(blk)
    # outputs: 17 scratch SGPRs + 2 tile slots; inputs: 4 + 4 + 9 + 4 + 6 + 8 + 2 + 4 (+ 2 bias) + 7 generic
    # + 2 full-line store deltas
    assert len(outs) == 19 and blk.result_type.count("i32") == 19
    assert len(ins) == 41 + (2 if bias else 0) + 7 + 2
    assert ins[35:37] == ["17", "18"]  # the tile slots, tied to outputs 17 and 18
    for reg in ("~{scc}", "~{memory}", "~{a0}", "~{a255}", "~{v8}", "~{v208}"):
        assert reg in clob
    assert "~{m0}" not in clob  # reserved: LLVM warns on it (the block's M0 writes are its last use)
    used = {int(x) for x in re.findall(r"\$(\d+)", blk.text)}
    assert max(used) < len(outs) + len(ins)
    # one hardware K loop, one barrier per K128 step, every MFMA scaled FP6 x FP6
    assert blk.text.count("s_cbranch_scc1 2b") == 1
    steps = blk.steps_in_text  # K128 steps in the text, the loop body once
    assert blk.text.count("s_barrier") == steps + 1
    assert blk.text.count("v_mfma_scale_f32_16x16x128_f8f6f4") == 64 * steps
    assert "cbsz:4" not in blk.text and "cbsz:2" in blk.text
    assert blk.text.rstrip().endswith("lgkmcnt(0)")


def test_waits_stay_in_range():
    for kcls, bias in VARIANTS:
        text = ts_gemm_asm(generic_ref_nb(kcls), bias=bias).text
        for n in re.findall(r"vmcnt\((\d+)\)", text):
            assert 0 <= int(n) <= 63
        for n in re.findall(r"lgkmcnt\((\d+)\)", text):
            assert 0 <= int(n) <= 15


@pytest.mark.parametrize("kcls", [-4, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12])
def test_generic_ref_nb_refuses_the_classes_no_kernel_serves(kcls):
    """K a multiple of 512 makes K/128 a multiple of 4: only the classes 0, 4 and 8 exist. The classes 2, 6 and 10 used
    to loop forever here (their reference counts never reach a two-trip count)."""
    with pytest.raises(ValueError, match="class must be 0, 4 or 8"):
        generic_ref_nb(kcls)


@pytest.mark.parametrize("nb", [1, 2, 4, 5, 6, 10])
def test_generator_refuses_a_shape_it_cannot_serve(nb):
    """A shape guard is a ValueError (an assert is stripped by ``python -O``): K a multiple of 512, at least 768."""
    with pytest.raises(ValueError, match="multiple of 512"):
        ts_gemm_asm(nb)
