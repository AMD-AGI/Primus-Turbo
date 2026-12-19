###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Wait states inside the generated MXFP6 asm blocks (CPU only).

LLVM's hazard recognizer does not look inside an inline-asm block, so a generator pads its own text. This runs the
gfx950 hazard rules of ``primus_turbo.flydsl.utils.asm_block`` (LLVM's ``GCNHazardRecognizer`` rules, with the pass
count of the f8f6f4 MFMAs taken from their cbsz / blgp formats) over the text of every block the MXFP6 GEMMs generate:

* the aiter-layout / kblk entry (``gemm_mxfp6_hybrid_asm.mxfp6_hybrid_asm``): both layouts, with and without a
  bias, over the K sizes the kernel serves;
* the tilescale kernels (``ts_gemm_hybrid_asm``): the generic block of each K-loop class the kernels serve, with and
  without a bias.

The text is the generator's own (``$n`` operands, their register kinds from the constraint string). A violation lists
the consumer, the register, the wait states it gets and the ones the rule needs.
"""

import re

import pytest

from primus_turbo.flydsl.gemm import gemm_mxfp6_hybrid_asm as M
from primus_turbo.flydsl.gemm.tilescale import ts_gemm_hybrid_asm as T
from primus_turbo.flydsl.utils import asm_block as AB
from primus_turbo.flydsl.utils import asm_check as AC


def _lines(text: str) -> list:
    out = []
    for ln in text.split("\n"):
        ln = ln.strip()
        if ln and not (ln.startswith(".") and not ln.endswith(":")):
            out.append(ln)
    return out


def _violations(text: str, constraints: str) -> list:
    lines = _lines(text)
    found = AB.hazards(lines, AB.GFX950, AB.operand_kinds(constraints), limit=1000)
    return [
        f"{lines[i]!r} reads {reg} {got} wait states after {lines[j][:90]!r}; needs {need}"
        for i, reg, need, got, j in found
    ]


# K128 steps of the aiter / kblk entry (NB), as the kernel's generator takes them: 2 .. 6 are K = 256 .. 768 (the
# short-K shapes), 128 is K = 16384 (the deep-K shapes ``_k_supported`` of the dispatcher reaches).
_ENTRY_NB = (2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 60, 96, 128)


def _entry_blocks():
    """Every (layout, bias, NB) the generator serves. A combination it serves must generate (no skipping on an
    error, which could silently drop a K size); one it does not serve is not listed."""
    for layout in ("aiter", "kblk"):
        for bias in (False, True):
            for nb in _ENTRY_NB:
                if not M.k_supported(nb):
                    continue
                blk = M.mxfp6_hybrid_asm(nb, nb * 64, nb * 32, 3072 * 2, bias, layout)
                yield f"{layout} bias={int(bias)} NB={nb}", blk.text, blk.constraints


@pytest.mark.parametrize(
    "name,text,cons", list(_entry_blocks()), ids=lambda v: v if isinstance(v, str) and " " in v else ""
)
def test_aiter_entry_block_has_no_hazard(name, text, cons):
    assert _violations(text, cons) == []


def test_aiter_entry_blocks_are_checked():
    """The parametrisation above is not empty: both layouts, both epilogues and the short-K and deep-K sizes are all
    in it."""
    names = [n for n, _, _ in _entry_blocks()]
    assert len(names) == 4 * len(_ENTRY_NB)
    assert {n.split()[0] for n in names} == {"aiter", "kblk"}
    assert {n.split()[1] for n in names} == {"bias=0", "bias=1"}
    assert {int(n.rsplit("=", 1)[1]) for n in names} == set(_ENTRY_NB)


def _dma_m0_gaps(text):
    """(lines, [(line index of an LDS-DMA load, wait states between its M0 write and it)]) for every LDS-DMA load
    of a block."""
    lines = _lines(text)
    out, m0 = [], None
    for i, ln in enumerate(lines):
        if ln.startswith("s_add_u32 m0,"):
            m0 = i
        elif ln.startswith("buffer_load") and " lds" in ln:
            out.append((i, sum(AB._ws(x) for x in lines[m0 + 1 : i])))
    return lines, out


def _m0_texts():
    for layout in ("aiter", "kblk"):
        blk = M.mxfp6_hybrid_asm(24, 24 * 64, 24 * 32, 3072 * 2, False, layout)
        yield f"entry {layout}", (blk.text, blk.constraints)
    for kcls in (0, 4, 8):
        blk = T.ts_gemm_asm(T.generic_ref_nb(kcls))
        yield f"tilescale kcls={kcls}", (blk.text, blk.constraints)


@pytest.mark.parametrize("name,block", list(_m0_texts()), ids=lambda v: v if isinstance(v, str) else "")
def test_only_the_prologue_dma_is_padded_for_m0(name, block):
    """The M0 write of a loop DMA is a slot ahead of its load (the generator's schedule, not padding); the 36
    prologue DMAs (3 stages x 12), whose writes are back to back with their loads, get the model's ``s_nop 0``."""
    lines, gaps = _dma_m0_gaps(block[0])
    first_barrier = next(i for i, ln in enumerate(lines) if ln.startswith("s_barrier"))
    assert len(gaps) > 36 and all(g >= 1 for _, g in gaps)
    padded = [i for i, _ in gaps if lines[i - 1] == "s_nop 0"]
    assert len(padded) == 36 and all(i < first_barrier for i in padded)
    assert not any(lines[i - 1] == "s_nop 0" for i, _ in gaps if i > first_barrier)


@pytest.mark.parametrize("name,block", list(_m0_texts()), ids=lambda v: v if isinstance(v, str) else "")
def test_the_m0_check_sees_a_missing_wait_state(name, block):
    """Not vacuous: moving a loop DMA's M0 write to right before its load is the violation the rule is about."""
    text, cons = block
    lines, gaps = _dma_m0_gaps(text)
    first_barrier = next(k for k, ln in enumerate(lines) if ln.startswith("s_barrier"))
    i = next(i for i, _ in gaps if i > first_barrier)
    j = max(k for k in range(i) if lines[k].startswith("s_add_u32 m0,"))
    planted = lines[:j] + lines[j + 1 : i] + [lines[j], lines[i]] + lines[i + 1 :]
    found = AB.hazards_by_rule(planted, AB.GFX950, AB.operand_kinds(cons))
    assert [f[0] for f in found] == ["salu_m0_read"]


def _tilescale_blocks():
    for kcls in (0, 4, 8):
        for bias in (False, True):
            b = T.ts_gemm_asm(T.generic_ref_nb(kcls), bias=bias)
            yield f"tilescale generic kcls={kcls} bias={int(bias)}", b.text, b.constraints


@pytest.mark.parametrize(
    "name,text,cons", list(_tilescale_blocks()), ids=lambda v: v if isinstance(v, str) and " " in v else ""
)
def test_tilescale_block_has_no_hazard(name, text, cons):
    assert _violations(text, cons) == []


# The two-segment (cat) block of the two-segment tilescale GEMM: both segments' K steps, the segment switch (running
# DMA / voffset / scale offsets), the gated-residual epilogue; gate tables of <= 32 rows are preloaded, larger ones
# load one gate row per store unit. (M, N, K, K2, gate rows) as ``test_gemm_tilescale_cat.BLOCK_SHAPES`` and the
# widths of the models the envelope was chosen from.
_CAT_SHAPES = {
    "flux g32": (16384, 3072, 3072, 12288, 32),
    "g64 (per-unit gate rows)": (16384, 3072, 3072, 12288, 64),
    "g256": (2048, 3072, 3072, 12288, 256),
    "g1": (16384, 3072, 3072, 12288, 1),
    "k2 below k": (1024, 512, 4096, 1024, 32),
    "no k loop": (512, 256, 2048, 2048, 256),
    "flux.2 dev": (16384, 6144, 6144, 18432, 8),
    "hunyuanimage": (16384, 3584, 3584, 14336, 16),
}


def _cat_blocks():
    for name, (m, n, k, k2, g) in _CAT_SHAPES.items():
        b = T.ts_gemm_cat_asm(T.TsCat(k // 128, k2 // 128, m, n, g))
        yield f"cat {name}", b.text, b.constraints


@pytest.mark.parametrize(
    "name,text,cons", list(_cat_blocks()), ids=lambda v: v if isinstance(v, str) and " " in v else ""
)
def test_cat_block_has_no_hazard(name, text, cons):
    assert _violations(text, cons) == []


@pytest.mark.parametrize(
    "name,text,cons", list(_cat_blocks()), ids=lambda v: v if isinstance(v, str) and " " in v else ""
)
def test_cat_block_check_is_not_vacuous(name, text, cons):
    """The block text checked above is the cat kernel's: it holds the MFMAs of both segments, the gated-residual
    epilogue (accumulator reads, the packed fma) and its stores; and the checker sees a hazard planted in it: the
    accumulator read of the last MFMA's own result, placed right after that MFMA (4 wait states short of the rule), is
    a violation, while the block as generated has none."""
    lines = text.split("\n")
    mfma = [i for i, ln in enumerate(lines) if ln.lstrip().startswith("v_mfma")]
    assert len(mfma) >= 1024  # both segments' K steps: 16 x 16 x 128 tiles over (K + K2) / 128 steps
    for op in ("v_accvgpr_read_b32", "v_pk_fma_f32", "buffer_store_dwordx4"):
        assert any(ln.lstrip().startswith(op) for ln in lines), op
    assert _violations(text, cons) == []
    last = mfma[-1]
    dest = lines[last].split()[1].rstrip(",")  # a[252:255]
    first = dest[2:].split(":")[0] if dest.startswith("a[") else dest[1:]
    planted = lines[: last + 1] + [f"v_accvgpr_read_b32 v132, a{first}"] + lines[last + 1 :]
    found = _violations("\n".join(planted), cons)
    assert found and f"a{first}" in found[0], found


def _bare(text):
    """The block's lines without any ``s_nop``: what the generator schedules, before the model pads it."""
    return [ln for ln in _lines(text) if not ln.startswith("s_nop")]


def _all_blocks():
    yield from _entry_blocks()
    yield from _tilescale_blocks()
    yield from _cat_blocks()


# The rules the padding is for: the first three accumulator reads of a no-bias aiter / kblk epilogue (an MFMA result
# read 5 / 6 / 7 wait states after a 4-pass MFMA where 8 are needed: ``_STORE_AGE`` MFMAs of slack), each
# v_permlane16_swap (2 wait states after the VALU that wrote its operand: 64 per block, 32 store units x 2 swaps)
# and the prologue DMAs (M0 written back to back). Nothing else fires: no DPP, store-data or readlane rule.
@pytest.mark.parametrize(
    "name,text,cons", list(_all_blocks()), ids=lambda v: v if isinstance(v, str) and " " in v else ""
)
def test_every_s_nop_is_the_models(name, text, cons):
    """The generators place no wait state by hand: stripping every ``s_nop`` from a block and padding it with the
    model (``asm_block.fill_hazards``) gives the block back, the padding is needed (the bare block violates exactly
    the rules named above) and there is no ``s_nop`` the rules do not ask for."""
    lines = _lines(text)
    bare = _bare(text)
    kinds = AB.operand_kinds(cons)
    assert AB.fill_hazards(bare, AB.GFX950, kinds) == lines
    rules = {}
    for rule, *_ in AB.hazards_by_rule(bare, AB.GFX950, kinds, limit=100000):
        rules[rule] = rules.get(rule, 0) + 1
    short = 3 if (name.split()[0] in ("aiter", "kblk") and "bias=0" in name) else 0
    assert set(rules) == {"salu_m0_read", "permlane_vgpr"} | ({"mfma_result"} if short else set()), rules
    assert rules.get("mfma_result", 0) == short, rules
    assert rules["permlane_vgpr"] == 64, rules
    # 12 DMAs per stage, three stages prefilled (an entry block of NB < 3 steps prefills NB)
    prologue = 12 * (min(3, int(name.rsplit("=", 1)[1])) if name.split()[0] in ("aiter", "kblk") else 3)
    assert rules["salu_m0_read"] == prologue, rules


# ---- exit drain: no register-writing load in flight when the block ends --------------------------------------------
# A block that ends with a scale load (or any register-writing load) in flight lets LLVM reuse its destination
# registers while the late return still overwrites them; every LDS-DMA and scale load must have retired, only the C
# stores (which write no register) may still be in flight. The rule is asm_check's own (the one ``operand_block``
# runs at build time for a block built with ``drain_after=False``).


@pytest.mark.parametrize(
    "name,text,cons", list(_all_blocks()), ids=lambda v: v if isinstance(v, str) and " " in v else ""
)
def test_every_block_exits_drained(name, text, cons):
    lines = AC.block_lines(text)
    assert AC.loads_in_flight_at_exit(lines) == {}
    assert lines[-1].startswith("s_waitcnt")  # the exit wait is the block's last instruction
    # not vacuous: the rule sees a register-writing load of either counter left in flight at the end of this block
    assert "vmcnt" in AC.loads_in_flight_at_exit(lines + ["buffer_load_dwordx4 v[8:11], $1, $2, 0 offen"])
    assert "lgkmcnt" in AC.loads_in_flight_at_exit(lines + ["ds_read_b128 v[20:23], $1 offset:0"])


# ---- the K loop carries no padding; what the block needs from its neighbours; rules the model lacks -----------------


def _loops(lines):
    """``(label line, branch line)`` of every backward branch of a block (the hardware K loop)."""
    out = []
    for i, ln in enumerate(lines):
        m = re.fullmatch(r"s_(?:cbranch_\w+|branch)\s+(\d+)b", ln)
        if m:
            out.append((max(j for j in range(i) if lines[j] == f"{m.group(1)}:"), i))
    return out


@pytest.mark.parametrize(
    "name,text,cons", list(_all_blocks()), ids=lambda v: v if isinstance(v, str) and " " in v else ""
)
def test_no_s_nop_inside_the_k_loop(name, text, cons):
    """The padding is outside the hardware K loop in every block: a schedule change that makes the model pad the loop
    (where a pad is paid once per trip) fails here instead of slowing the kernel down silently."""
    lines = _lines(text)
    for lo, hi in _loops(lines):
        assert [ln for ln in lines[lo : hi + 1] if ln.startswith("s_nop")] == [], (name, lo, hi)


def test_the_k_loop_check_is_not_vacuous():
    """The tilescale blocks have a hardware loop, the check finds it, and a pad planted inside it is seen."""
    for name, text, _cons in _tilescale_blocks():
        lines = _lines(text)
        loops = _loops(lines)
        assert loops, name
        lo, hi = loops[0]
        planted = lines[: lo + 1] + ["s_nop 0"] + lines[lo + 1 :]
        assert any(ln.startswith("s_nop") for ln in planted[lo : hi + 2])


def _operands(cons):
    """(inputs, outputs) of a block as ``("$", n)`` operands, from its constraint string."""
    ins, outs, n = [], [], 0
    for c in cons.split(","):
        if c.startswith("~"):
            continue
        (outs if c.startswith(("=", "+")) else ins).append(("$", n))
        n += 1
    return ins, outs


@pytest.mark.parametrize(
    "name,text,cons", list(_all_blocks()), ids=lambda v: v if isinstance(v, str) and " " in v else ""
)
def test_block_entry_and_exit_need_no_padding_from_the_neighbours(name, text, cons):
    """``fill_hazards`` does not look at code outside the block, so the block must not need any: an input that a VALU
    wrote right before the block (what LLVM's code does) is not read too early inside it, and an output the block wrote
    last is not read too early by the code after it."""
    ins, outs = _operands(cons)
    pads = AB.required_pads(_lines(text), ins, outs, AB.GFX950, AB.operand_kinds(cons))
    assert pads == (0, 0), (name, pads)


# The rules the helper does not model (see ``asm_block.WaitStates``) cannot fire in these blocks; each is a check.
def _unmodeled_rule_offenders(lines):
    """The lines that could trigger a rule the model lacks."""
    bad = []
    data = set()
    for ln in lines:
        wide = AB._wide_store(ln, AB.GFX950)
        if wide:
            data |= wide[0]
    for ln in lines:
        mn, ops = AB._split(ln)
        if mn is None:
            continue
        mfma = mn.startswith(("v_mfma", "v_smfmac"))
        # MFMA write after write / write after read (``checkMAIVALUHazards``): only MFMAs write an AGPR, and every SrcC is
        # an AGPR range or zero, so no VALU, DS or VMEM instruction writes an MFMA's destination or SrcC
        if mfma and not (ops[3] == "0" or ops[3].startswith("a[")):
            bad.append(ln)
        if not mfma and any(r[0] == "a" for r in AB.reads_writes(ln)[1]):
            bad.append(ln)
        # DGEMM and dot rules
        if re.match(r"v_(dot|mfma_f64|mfma_f32_\w*f64)", mn):
            bad.append(ln)
        # the dest-select forwarding rule: a VALU with SDWA, ``dst_sel`` or an ``op_sel`` modifier
        if mn.startswith("v_") and not mfma and ("_sdwa" in mn or "dst_sel" in ln or "op_sel" in ln):
            bad.append(ln)
        # a wide store's data is written by VALU instructions only (a load or a scalar write of it is not modeled)
        if not mn.startswith("v_") and set(AB.reads_writes(ln)[1]) & data:
            bad.append(ln)
    return bad


@pytest.mark.parametrize(
    "name,text,cons", list(_all_blocks()), ids=lambda v: v if isinstance(v, str) and " " in v else ""
)
def test_blocks_hold_no_instruction_of_a_rule_the_model_lacks(name, text, cons):
    assert _unmodeled_rule_offenders(_lines(text)) == []


def test_the_guard_of_the_unmodeled_rules_sees_each_planted_instruction():
    """Not vacuous: the checks fire on an AGPR written by a load, an MFMA whose SrcC is a VGPR, a dot instruction, a VALU
    with ``dst_sel`` / ``op_sel``, and the data of a wide store written by a load."""
    lines = _lines(M.mxfp6_hybrid_asm(24, 24 * 64, 24 * 32, 3072 * 2).text)
    assert _unmodeled_rule_offenders(lines) == []
    store = next(ln for ln in lines if AB._wide_store(ln, AB.GFX950))
    data = sorted(AB._wide_store(store, AB.GFX950)[0])[0]
    assert data[0] == "v"
    mfma = next(ln for ln in lines if ln.startswith("v_mfma") and AB._split(ln)[1][3].startswith("a["))
    planted = {
        "ds_read_b32 a0, v1": 1,
        mfma.replace(AB._split(mfma)[1][3], "v[200:203]"): 1,
        "v_dot2_f32_bf16 v1, v2, v3, v4": 1,
        "v_mov_b32_sdwa v1, v2 dst_sel:WORD_1": 1,
        "v_cvt_pk_bf16_f32 v1, v2, v3 op_sel:[0,0,1]": 1,
        f"ds_read_b32 v{data[1]}, v1": 1,
    }
    for ln, n in planted.items():
        assert len(_unmodeled_rule_offenders(lines + [store, ln])) >= n, ln


@pytest.mark.parametrize("nb", [0, 1, 3, 5])
def test_entry_generator_refuses_an_odd_or_empty_k(nb):
    """Shape guards of the generator are ValueErrors, not asserts (stripped by ``python -O``)."""
    with pytest.raises(ValueError, match="even number of K128 steps"):
        M.mxfp6_hybrid_asm(nb, nb * 64, nb * 32, 6144)


def test_entry_generator_refuses_an_unknown_layout():
    with pytest.raises(ValueError, match="layout must be"):
        M.mxfp6_hybrid_asm(24, 24 * 64, 24 * 32, 6144, False, "tilescale")
