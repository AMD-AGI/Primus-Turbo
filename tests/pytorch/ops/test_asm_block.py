###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests of the hybrid-kernel helpers: ``asm_block`` (register interface, clobbers, wait states,
placement, cache keys, check hook) and ``asm_check`` (the interpreter base and its mutation helpers)."""

import os
import re
import subprocess
import sys
import textwrap

import pytest

from primus_turbo.common.flydsl.asm import asm_block as AB
from primus_turbo.common.flydsl.asm import asm_check as AC

try:
    import torch  # noqa: F401

    _HAVE_TORCH = True
except ImportError:
    _HAVE_TORCH = False

# ---- registers in text ---------------------------------------------------------------------------------


def test_regs_in_parses_every_register_form():
    assert AB.regs_in("v7") == [("v", 7)]
    assert AB.regs_in("v[4:6], s[8:9]") == [("v", 4), ("v", 5), ("v", 6), ("s", 8), ("s", 9)]
    assert AB.regs_in("acc[0:1], a5, acc7") == [("a", 0), ("a", 1), ("a", 5), ("a", 7)]
    assert AB.regs_in("$12, $3") == [("$", 12), ("$", 3)]
    assert AB.regs_in("m0, vcc_lo, exec, scc") == [("x", "m0"), ("x", "vcc"), ("x", "exec"), ("x", "scc")]
    assert AB.regs_in("neg(v104), 0x1a5, vmcnt(3), 4286578688") == [("v", 104)]


def test_reads_writes_follow_the_instruction_classes():
    rw = AB.reads_writes
    r, w = rw("v_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], v[8:11], v[0:3]")
    assert w == [("v", i) for i in range(4)] and ("v", 0) in r and ("v", 11) in r
    r, w = rw("v_mfma_f32_16x16x32_bf16 $0, v[4:7], v[8:11], 0")
    assert w == [("$", 0)] and ("$", 0) not in r
    r, w = rw("ds_write_b64 v12, v[56:57] offset:32768")
    assert w == [] and r == [("v", 12), ("v", 56), ("v", 57)]
    r, w = rw("buffer_load_dwordx4 $3, $4, $5 offen lds")
    assert w == [] and ("x", "m0") in r and ("$", 5) in r
    r, w = rw("buffer_load_dwordx2 v[8:9], $1, $2, $3 offen")
    assert w == [("v", 8), ("v", 9)]
    assert rw("s_add_u32 s1, s2, 4")[1] == [("s", 1), ("x", "scc")]
    assert rw("s_mul_i32 s1, s2, 4")[1] == [("s", 1)]
    assert rw("s_cmp_lg_u32 $5, 0") == ([("$", 5)], [("x", "scc")])
    assert ("x", "scc") in rw("s_cbranch_scc1 1b")[0]
    assert ("x", "scc") in rw("s_cselect_b32 s68, s68, 0")[0]
    assert rw("s_addk_i32 s59, 16") == ([("s", 59)], [("s", 59), ("x", "scc")])
    assert rw("v_cmp_lt_u32_e64 s[60:61], v20, s95")[1] == [("s", 60), ("s", 61)]
    assert rw("v_cmp_lt_u32 vcc, v20, v21")[1] == [("x", "vcc")]
    r, w = rw("v_permlane16_swap_b32 v116, v118")
    assert set(r) == set(w) == {("v", 116), ("v", 118)}
    assert rw("s_add_u32 m0, $1, 4096")[1] == [("x", "m0"), ("x", "scc")]
    assert rw("v_add_f32_dpp v56, v124, v56 quad_perm:[0, 0, 0, 0] row_mask:15 bank_mask:15")[1] == [
        ("v", 56)
    ]
    assert rw(".Lhyb_loop:") == ([], []) and rw(".p2align 8") == ([], [])


# ---- the register interface ----------------------------------------------------------------------------


def _ops(n_acc=2):
    o = AB.Operands()
    acc = o.out("=a", "vector<4xf32>", n_acc)
    (cnt,) = o.out("=&s", "i32")
    rd = o.inp("v", 2)
    (rs,) = o.inp("s")
    return o, acc, cnt, rd, rs


def _gemm_body(acc, cnt, rd, rs, nsteps=3):
    body = [f"s_mov_b32 ${cnt}, {nsteps}", "1:"]
    body += [f"ds_read_b128 v[8:11], ${rd[0]}", f"ds_read_b128 v[12:15], ${rd[1]}", "s_waitcnt lgkmcnt(0)"]
    body += [f"v_mfma_f32_16x16x32_bf16 ${a}, v[8:11], v[12:15], ${a}" for a in acc]
    body += [f"s_sub_u32 ${cnt}, ${cnt}, 1", f"s_cmp_lg_u32 ${cnt}, 0", "s_cbranch_scc1 1b"]
    return body


def test_operand_block_derives_clobbers_and_types():
    o, acc, cnt, rd, rs = _ops()
    body = [f"v_mfma_f32_16x16x32_bf16 ${a}, v[8:11], v[12:15], 0" for a in acc]
    body = [
        f"ds_read_b128 v[8:11], ${rd[0]}",
        f"ds_read_b128 v[12:15], ${rd[1]}",
        "s_waitcnt lgkmcnt(0)",
    ] + body
    body += [f"s_mov_b32 ${cnt}, 0"]
    blk, info = AB.operand_block(body, o)
    want = ["=a", "=a", "=&s", "v", "v", "s"] + [f"~{{v{r}}}" for r in range(8, 16)]
    assert blk.constraints == ",".join(want)  # no special register written
    assert blk.result_type == "!llvm.struct<(vector<4xf32>, vector<4xf32>, i32)>"
    # scratch ranges are clobbered whole
    blk2, _ = AB.operand_block(body, o, scratch=[("v", 8, 19)])
    assert blk2.constraints.endswith(",".join(f"~{{v{r}}}" for r in range(8, 20)))
    with pytest.raises(ValueError, match="outside the declared scratch"):
        AB.operand_block(body, o, scratch=[("v", 8, 11)])


def test_operand_block_splits_multi_line_elements():
    o = AB.Operands()
    vo, mb, rs, so = o.inp("v"), o.inp("s"), o.inp("s"), o.inp("s")
    # one wait state between the write of M0 and the DMA (see test_m0_write_before_lds_dma)
    pair = (
        f"s_add_u32 m0, ${mb[0]}, 4096\ns_nop 0\nbuffer_load_dwordx4 ${vo[0]}, ${rs[0]}, ${so[0]} offen lds"
    )
    blk, info = AB.operand_block([pair], o)
    assert info.specials == ("m0", "scc", "memory")  # the DMA (third line) writes LDS
    assert info.required_before == 2  # VALU SGPR -> VMEM 5, less the drain, the s_add and the s_nop
    assert blk.text.split("\n")[1:2] == AB.nops(2) and pair in blk.text


def test_operand_block_result_types():
    o = AB.Operands()
    (x,) = o.out("=v", "f32")
    (y,) = o.inp("v")
    blk, _ = AB.operand_block([f"v_mov_b32 ${x}, ${y}"], o, drain_before=False, drain_after=False)
    assert blk.result_type == "f32"
    o = AB.Operands()
    (y,) = o.inp("v")
    blk, _ = AB.operand_block([f"ds_write_b32 ${y}, ${y}"], o)
    assert blk.result_type == "" and blk.constraints == "v,~{memory}"


def test_operand_block_interface_errors():
    o, acc, cnt, rd, rs = _ops()
    ok = _gemm_body(acc, cnt, rd, rs)
    # the accumulating chain reads its outputs before the first write
    with pytest.raises(ValueError, match="read before the block writes it"):
        AB.operand_block(ok, o)
    first = [f"v_mfma_f32_16x16x32_bf16 ${a}, v[8:11], v[12:15], 0" for a in acc]
    pre = [f"ds_read_b128 v[8:11], ${rd[0]}", f"ds_read_b128 v[12:15], ${rd[1]}", "s_waitcnt lgkmcnt(0)"]
    AB.operand_block(pre + first + ok, o)
    with pytest.raises(ValueError, match="writes input operand"):
        AB.operand_block(pre + first + ok + [f"s_mov_b32 ${rs}, 0"], o)
    with pytest.raises(ValueError, match=r"reads v20 before"):
        AB.operand_block(pre + first + ok + ["v_mov_b32 v8, v20"], o)
    with pytest.raises(ValueError, match=r"is not an operand"):
        AB.operand_block(pre + first + ok + ["s_mov_b32 $40, 0"], o)
    # an arch-VGPR output written while a VGPR input is still to be read needs early-clobber (the MXFP4
    # K loop's traded accumulators)
    o2 = AB.Operands()
    (acc_v,) = o2.out("=v", "vector<4xf32>")
    rd2 = o2.inp("v", 2)
    body = [
        f"ds_read_b128 v[8:11], ${rd2[0]}",
        "s_waitcnt lgkmcnt(0)",
        f"v_mfma_f32_16x16x32_bf16 ${acc_v}, v[8:11], v[8:11], 0",
        f"ds_read_b128 v[8:11], ${rd2[1]}",
        "s_waitcnt lgkmcnt(0)",
        f"v_mfma_f32_16x16x32_bf16 ${acc_v}, v[8:11], v[8:11], ${acc_v}",
    ]
    with pytest.raises(ValueError, match="early-clobber"):
        AB.operand_block(body, o2)
    o3 = AB.Operands()
    o3.out("=&v", "vector<4xf32>")
    o3.inp("v", 2)
    AB.operand_block(body, o3)
    with pytest.raises(AssertionError):
        o3.out("=v", "i32")  # outputs after inputs would renumber the inputs


# ---- wait states ---------------------------------------------------------------------------------------


def test_nops():
    assert AB.nops(0) == []
    assert AB.nops(1) == ["s_nop 0"]
    assert AB.nops(16) == ["s_nop 15"]
    assert AB.nops(18) == ["s_nop 15", "s_nop 1"]
    assert AB.nops(32) == ["s_nop 15", "s_nop 15"]


def _acc_block(tail=(), **kw):
    o = AB.Operands()
    (acc,) = o.out("=v", "vector<4xf32>")
    (a,) = o.inp("v")
    body = [f"v_mfma_f32_32x32x64_f8f6f4 ${acc}, ${a}, ${a}, 0", *tail]
    return AB.operand_block(body, o, **kw)


def test_pad_after_covers_the_last_mfma():
    ws = AB.GFX950
    need = ws.xdl(ws.mfma_passes("v_mfma_f32_32x32x64_f8f6f4"))  # 16 passes: 16 + 3 + 1
    assert need == 20
    blk, info = _acc_block()
    assert info.required_after == need - 1  # the drain waitcnt is one wait state
    assert blk.text.split("\n")[-len(AB.nops(need - 1)) :] == AB.nops(need - 1)
    blk, info = _acc_block(tail=["s_nop 7"])
    assert info.required_after == need - 1 - 8
    with pytest.raises(ValueError, match="pad_after 4 <"):
        _acc_block(pad_after=4)
    blk, info = _acc_block(pad_after=32)
    assert blk.text.endswith("s_nop 15\ns_nop 15")


def _scaled_mfma(shape, a_fmt, b_fmt):
    return (
        f"v_mfma_scale_f32_{shape}_f8f6f4 v[0:3], v[8:13], v[14:19], v[0:3], v20, v21 "
        f"op_sel_hi:[0,0,0] cbsz:{a_fmt} blgp:{b_fmt}"
    )


# wait states LLVM (gfx950) inserts between a scaled MFMA and the first VALU read of its result: 8 when both
# operands are fp6 / bf6 / fp4 (4 passes), 12 when an operand is 8-bit (8 passes); 32x32x64: 12 / 20
@pytest.mark.parametrize(
    "shape,a_fmt,b_fmt,need",
    [
        ("16x16x128", 2, 2, 8),  # fp6 x fp6
        ("16x16x128", 3, 3, 8),  # bf6 x bf6
        ("16x16x128", 4, 4, 8),  # fp4 x fp4
        ("16x16x128", 2, 4, 8),  # fp6 x fp4 (a6w4)
        ("16x16x128", 0, 0, 12),  # fp8 x fp8
        ("16x16x128", 4, 0, 12),  # fp4 x fp8
        ("16x16x128", 0, 2, 12),  # fp8 x fp6
        ("32x32x64", 2, 2, 12),
        ("32x32x64", 4, 4, 12),
        ("32x32x64", 0, 0, 20),
    ],
)
def test_f8f6f4_passes_follow_cbsz_and_blgp(shape, a_fmt, b_fmt, need):
    ws = AB.GFX950
    mfma = _scaled_mfma(shape, a_fmt, b_fmt)
    assert ws.xdl(ws.mfma_passes("v_mfma_scale_f32_%s_f8f6f4" % shape, mfma)) == need
    read = "v_cvt_pk_bf16_f32 v30, v0, v1"
    # `need` wait states between the MFMA and the read are enough, one fewer is a hazard
    ok = [mfma, *AB.nops(need), read]
    assert AB.hazards(ok) == []
    short = [mfma, *AB.nops(need - 1), read]
    hz = AB.hazards(short)
    assert [(h[1], h[2], h[3]) for h in hz][0] == (("v", 0), need, need - 1)


def test_f8f6f4_passes_without_formats_stay_conservative():
    ws = AB.GFX950
    assert ws.mfma_passes("v_mfma_scale_f32_16x16x128_f8f6f4") == 8  # no line: the 8-bit bound
    assert (
        ws.mfma_passes("v_mfma_scale_f32_16x16x128_f8f6f4", "v_mfma_scale_f32_16x16x128_f8f6f4 v[0:3]") == 8
    )
    assert ws.mfma_passes("v_mfma_scale_f32_16x16x128_f8f6f4", _scaled_mfma("16x16x128", 2, 2)) == 4
    # only one modifier given: the other operand is fp8 (format 0)
    one = "v_mfma_scale_f32_16x16x128_f8f6f4 v[0:3], v[8:13], v[14:19], v[0:3], v20, v21 cbsz:4"
    assert ws.mfma_passes("v_mfma_scale_f32_16x16x128_f8f6f4", one) == 8
    # other MFMAs are untouched
    assert (
        ws.mfma_passes("v_mfma_f32_32x32x16_bf16", "v_mfma_f32_32x32x16_bf16 a[0:15], v[0:3], v[4:7], 0") == 8
    )


def test_fp6_block_pad_after_uses_the_narrow_count():
    o = AB.Operands()
    (acc,) = o.out("=v", "vector<4xf32>")
    (a,) = o.inp("v")
    blk, info = AB.operand_block(
        [f"v_mfma_scale_f32_16x16x128_f8f6f4 ${acc}, ${a}, ${a}, 0, 0, 0 cbsz:2 blgp:2"], o
    )
    assert info.required_after == 8 - 1  # drain is one wait state; fp8 would need 12 - 1
    blk, info = AB.operand_block(
        [f"v_mfma_scale_f32_16x16x128_f8f6f4 ${acc}, ${a}, ${a}, 0, 0, 0 cbsz:0 blgp:0"], o
    )
    assert info.required_after == 12 - 1


def test_pad_before_covers_the_first_input_reads():
    # VALU -> MFMA operand: 2 wait states; the drain is one
    blk, info = _acc_block()
    assert info.required_before == 1 and blk.text.split("\n")[:2] == [AB.DRAIN, "s_nop 0"]
    blk, info = _acc_block(drain_before=False)
    assert info.required_before == 2 and blk.text.split("\n")[0] == "s_nop 1"
    # VALU-written SGPR (v_readfirstlane) -> VMEM: 5
    o = AB.Operands()
    (rs,) = o.inp("s")
    (vo,) = o.inp("v")
    blk, info = AB.operand_block([f"buffer_load_dword v8, ${vo}, ${rs}, 0 offen"], o)
    assert info.required_before == 4
    blk, info = AB.operand_block(["s_nop 3", f"buffer_load_dword v8, ${vo}, ${rs}, 0 offen"], o)
    assert info.required_before == 0


def test_hazards_inside_the_block():
    o = AB.Operands()
    (a,) = o.inp("v")
    body = [
        "v_mfma_f32_16x16x32_bf16 v[8:11], $0, $0, 0",
        "v_cvt_pk_bf16_f32 v12, v8, v9",
        "ds_write_b32 $0, v12",
    ]
    with pytest.raises(ValueError, match="hazard"):
        AB.operand_block(body, o)
    need = AB.GFX950.xdl(4)
    fixed = body[:1] + AB.nops(need) + body[1:]
    _, info = AB.operand_block(fixed, o)
    assert not info.hazards
    # VALU -> MFMA operand
    body = ["v_perm_b32 v8, $0, $0, 0x5040100", "v_mfma_f32_16x16x32_bf16 v[12:15], v[8:11], v[8:11], 0"]
    hz = AB.hazards(["v_mov_b32 v9, 0", "v_mov_b32 v10, 0", "v_mov_b32 v11, 0"] + body)
    assert hz == [(4, ("v", 8), 2, 0, 3), (4, ("v", 11), 2, 1, 2)]
    assert AB.hazards(body[:1] + ["s_nop 1"] + body[1:]) == []


def test_hazards_follow_the_loop_back_edge():
    # the MFMA at the end of the loop body feeds the VALU at its head on the next trip
    lines = [
        "s_mov_b32 s0, 3",
        "1:",
        "v_add_f32 v20, v8, v20",
        "v_mfma_f32_16x16x32_bf16 v[8:11], v[12:15], v[12:15], 0",
        "s_sub_u32 s0, s0, 1",
        "s_cmp_lg_u32 s0, 0",
        "s_cbranch_scc1 1b",
    ]
    hz = AB.hazards(lines)
    assert hz and all(lines[i].startswith("v_add_f32") for i, *_ in hz)
    assert hz[0][3] == 3  # three SALU instructions on the back edge
    fixed = lines[:4] + ["s_nop 7"] + lines[4:]
    assert AB.hazards(fixed) == []


def test_same_tuple_accumulation_is_not_a_hazard():
    lines = ["v_mfma_f32_16x16x32_bf16 v[8:11], v[12:15], v[12:15], v[8:11]"] * 3
    assert AB.hazards(lines) == []
    lines = [
        "v_mfma_f32_16x16x32_bf16 v[8:11], v[12:15], v[12:15], 0",
        "v_mfma_f32_16x16x32_bf16 v[16:19], v[8:11], v[12:15], 0",
    ]
    assert AB.hazards(lines)  # result as SrcA


# ---- the LLVM rules beyond the MFMA table (GCNHazardRecognizer, gfx950) -------------------------------------


def _rules(lines):
    return {h[0] for h in AB.hazards_by_rule(lines)}


_DMA = "buffer_load_dwordx4 v1, s[8:11], 0 offen lds"
_DPP = "v_add_f32_dpp v6, v5, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
_EXEC = "v_cmpx_gt_u32 v0, v1"
# (rule, the instruction that writes, the instruction that reads, wait states LLVM requires between them)
_RULE_CASES = [
    # checkReadM0Hazards: a SALU write of M0 -> an LDS-DMA load, 1 wait state
    ("salu_m0_read", "s_mov_b32 m0, s4", _DMA, 1),
    ("salu_m0_read", "s_add_u32 m0, s4, 4096", _DMA, 1),
    ("salu_m0_read", "s_mov_b32 m0, s4", "global_load_lds_dwordx4 v1, s[2:3] offset:0", 1),
    ("salu_m0_read", "s_mov_b32 m0, s4", "s_sendmsg sendmsg(MSG_INTERRUPT)", 1),
    # checkPermlaneHazards: a VALU write of a permlane operand 2, v_cmpx -> permlane 4
    ("permlane_vgpr", "v_cvt_pk_bf16_f32 v3, v0, v1", "v_permlane16_swap_b32 v3, v4", 2),
    ("permlane_vgpr", "v_cvt_pk_bf16_f32 v4, v0, v1", "v_permlane32_swap_b32 v3, v4", 2),
    ("permlane_exec", _EXEC, "v_permlane16_swap_b32 v3, v4", 4),
    # checkDPPHazards: any write of the VGPR 2, a VALU write of EXEC 5
    ("dpp_vgpr", "v_add_f32 v5, v1, v2", _DPP, 2),
    ("dpp_vgpr", "ds_read_b32 v5, v7", _DPP, 2),
    ("dpp_exec", _EXEC, _DPP, 5),
    # checkRWLaneHazards (lane select 4), checkVALUHazards under hasVDecCoExecHazard (EXEC 4, VGPR 1, SGPR / VCC 2)
    ("rwlane_select", "v_readfirstlane_b32 s6, v1", "v_readlane_b32 s7, v2, s6", 4),
    ("rwlane_select", "v_readfirstlane_b32 s6, v1", "v_writelane_b32 v2, s5, s6", 4),
    ("rwlane_exec", _EXEC, "v_readfirstlane_b32 s7, v2", 4),
    ("rwlane_exec", _EXEC, "v_writelane_b32 v2, s5, s6", 4),
    ("readlane_vgpr", "v_add_f32 v2, v0, v1", "v_readfirstlane_b32 s7, v2", 1),
    ("readlane_vgpr", "v_add_f32 v2, v0, v1", "v_readlane_b32 s7, v2, s8", 1),
    ("valu_sgpr_valu", "v_readfirstlane_b32 s6, v1", "v_add_u32 v3, s6, v4", 2),
    ("valu_sgpr_valu", "v_cmp_lt_u32 vcc, v0, v1", "v_cndmask_b32 v2, v3, v4, vcc", 2),
    ("mfma_exec", _EXEC, "v_mfma_f32_16x16x32_bf16 v[8:11], v[12:15], v[16:19], 0", 4),
    # the existing VALU SGPR -> VMEM rule, 5
    ("valu_sgpr_vmem", "v_readfirstlane_b32 s6, v1", "buffer_load_dword v8, v2, s[4:7], s6 offen", 5),
]


@pytest.mark.parametrize(
    "rule,prod,cons,need", _RULE_CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(_RULE_CASES)]
)
def test_llvm_rule_positive_negative_and_boundary(rule, prod, cons, need):
    assert rule in _rules([prod, cons])  # positive: back to back
    assert _rules([prod, *AB.nops(need), cons]) == set()  # negative: exactly the required wait states
    short = [prod, *AB.nops(need - 1), cons]  # boundary: one wait state short
    assert rule in _rules(short)
    hz = [h for h in AB.hazards_by_rule(short) if h[0] == rule]
    assert hz and all(h[3] == need and h[4] == need - 1 for h in hz)
    # the same through the build-time check of a block (physical registers read before written are other errors)
    _, info = AB.operand_block([prod, cons], AB.Operands(), strict=False)
    assert any(f"hazard ({rule})" in e for e in info.errors)


def test_m0_write_before_lds_dma():
    # every instruction between the write and the DMA is a wait state, an s_nop k is k + 1
    pad = "s_mov_b32 s5, 1"
    assert _rules(["s_mov_b32 m0, s4", pad, _DMA]) == set()
    assert _rules(["s_mov_b32 m0, s4", "s_nop 0", _DMA]) == set()
    assert _rules(["s_mov_b32 m0, s4", "s_waitcnt lgkmcnt(0)", _DMA]) == set()
    # only a SALU write counts: a VALU write of M0 has no rule; a read of M0 by a scalar op is no consumer
    assert _rules(["v_readfirstlane_b32 m0, v1", _DMA]) == set()
    assert _rules(["s_mov_b32 m0, s4", "s_mov_b32 s5, m0"]) == set()
    # paths: the branch on the back edge is the one wait state between the write at the bottom and the DMA at the top
    assert _rules(["1:", _DMA, "s_mov_b32 m0, s4", "s_cbranch_scc1 1b"]) == set()
    assert "salu_m0_read" in _rules(
        ["s_mov_b32 m0, s4", "1:", _DMA, "s_cbranch_scc1 1b"]
    )  # fall-through into it
    assert "salu_m0_read" in _rules(
        ["s_cbranch_scc1 1f", "s_mov_b32 m0, s4", "1:", _DMA]
    )  # the join after the write
    # an LDS-DMA that is not preceded by a write in the block is not a violation (M0 set before the block)
    assert _rules([_DMA, _DMA]) == set()
    # global_load_lds_* is an LDS-DMA: it reads M0 and writes no register
    r, w = AB.reads_writes("global_load_lds_dwordx4 v1, s[2:3] offset:0")
    assert w == [] and ("x", "m0") in r
    assert AB._specials(["global_load_lds_dwordx4 v1, s[2:3] offset:0"]) == ("memory",)


def test_m0_rule_in_the_build_check():
    o = AB.Operands()
    vo, mb, rs, so = o.inp("v"), o.inp("s"), o.inp("s"), o.inp("s")
    dma = f"buffer_load_dwordx4 ${vo[0]}, ${rs[0]}, ${so[0]} offen lds"
    with pytest.raises(ValueError, match=r"hazard \(salu_m0_read\).*needs 1"):
        AB.operand_block([f"s_add_u32 m0, ${mb[0]}, 4096", dma], o)
    blk, info = AB.operand_block([f"s_add_u32 m0, ${mb[0]}, 4096", "s_nop 0", dma], o)
    assert not info.hazards
    blk, info = AB.operand_block([f"s_add_u32 m0, ${mb[0]}, 4096", dma], o, strict=False)
    assert [h[0] for h in AB.hazards_by_rule(info.lines)] == ["salu_m0_read"]
    assert any("salu_m0_read" in e for e in info.errors)


@pytest.mark.parametrize(
    "store,write,window",
    [
        ("buffer_store_dwordx4 v[4:7], v8, s[0:3], 0 offen", "v_mov_b32 v5, 0", 2),  # literal soffset
        ("buffer_store_dwordx3 v[4:6], v8, s[0:3], 0 offen offset:16", "v_mov_b32 v6, 0", 2),
        ("buffer_store_dwordx4 v[4:7], v8, s[0:3], s12 offen", "v_mov_b32 v7, 0", 1),  # SGPR soffset
        ("global_store_dwordx4 v[8:9], v[4:7], off", "v_add_u32 v4, v1, v2", 2),  # FLAT: always 2
        ("flat_store_dwordx4 v[8:9], v[4:7]", "v_add_u32 v4, v1, v2", 2),
        ("buffer_store_format_xyzw v[4:7], v8, s[0:3], 0 offen", "v_mov_b32 v4, 0", 2),
    ],
)
def test_wide_store_data_is_not_overwritten_early(store, write, window):
    rule = "wide_store_data"
    assert rule in _rules([store, write])
    assert _rules([store, *AB.nops(window), write]) == set()
    assert rule in _rules([store, *AB.nops(window - 1), write])  # one wait state short is still a violation
    hz = [h for h in AB.hazards_by_rule([store, write]) if h[0] == rule]
    assert hz and hz[0][3] == window and hz[0][4] == 0


def test_wide_store_data_rule_is_selective():
    st4 = "buffer_store_dwordx4 v[4:7], v8, s[0:3], 0 offen"
    assert _rules([st4, "v_mov_b32 v8, 0"]) == set()  # the address VGPR is not store data
    assert _rules([st4, "v_mov_b32 v9, 0"]) == set()
    assert (
        _rules(["buffer_store_dwordx2 v[4:5], v8, s[0:3], 0 offen", "v_mov_b32 v4, 0"]) == set()
    )  # <= 64 bit
    assert _rules(["buffer_store_dword v4, v8, s[0:3], 0 offen", "v_mov_b32 v4, 0"]) == set()
    assert _rules(["global_store_dwordx2 v[8:9], v[4:5], off", "v_mov_b32 v4, 0"]) == set()
    assert _rules([st4, "s_mov_b32 s4, 0"]) == set()  # not a VALU write
    # a VALU that is not a write of the data (it only reads it) is not flagged
    assert _rules([st4, "v_add_u32 v10, v4, v5"]) == set()
    # an MFMA writes through the same rule
    mf = "v_mfma_f32_16x16x32_bf16 v[4:7], v[12:15], v[16:19], 0"
    assert "wide_store_data" in _rules([st4, mf])
    # no LLVM rule for a VALU write of the address or data VGPR of a VMEM issued after it (gfx9 interlocks it)
    for write in ("v_mov_b32 v8, 0", "v_mov_b32 v4, 0"):
        assert _rules([write, st4]) == set()
        assert (
            _rules(
                ["v_add_u32 v8, v1, v2", "v_add_u32 v9, v1, v2", "buffer_load_dword v3, v8, s[0:3], 0 offen"]
            )
            == set()
        )


def test_dpp_and_permlane_rules_in_the_block_head():
    # an input VGPR is assumed written by a VALU right before the block: the DPP / permlane reads need the pad
    o = AB.Operands()
    (a,) = o.inp("v")
    blk, info = AB.operand_block(
        [f"v_mov_b32_dpp v8, ${a} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"], o
    )
    assert info.required_before == 2 - 1  # DPP 2, less the drain
    assert blk.text.split("\n")[:2] == [AB.DRAIN, "s_nop 0"]
    with pytest.raises(ValueError, match="pad_before 0 <"):
        AB.operand_block(
            [f"v_mov_b32_dpp v8, ${a} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"], o, pad_before=0
        )
    o = AB.Operands()
    (a,) = o.inp("v")
    body = [f"v_mov_b32 v9, ${a}", "v_permlane16_swap_b32 v9, v10"]
    with pytest.raises(ValueError, match="permlane_vgpr"):
        AB.operand_block(body, o, scratch=[("v", 9, 10)])


def test_trans_forwarding_excludes_a_transcendental_consumer():
    # LLVM checkVALUHazards: !isTRANS(VALU): a transcendental reading a transcendental result needs nothing
    assert _rules(["v_exp_f32 v1, v0", "v_rcp_f32 v2, v1"]) == set()
    assert "trans_valu" in _rules(["v_exp_f32 v1, v0", "v_add_f32 v2, v1, v1"])
    assert _rules(["v_exp_f32 v1, v0", "s_nop 0", "v_add_f32 v2, v1, v1"]) == set()


def test_mfma_srcc_overlap_needs_passes_plus_two():
    ws = AB.GFX950
    assert ws.xdl_srcc(4) == 6 and ws.xdl_srcc(8) == 10 and ws.xdl_srcc(16) == 18  # + 1 + gfx950
    first = "v_mfma_f32_16x16x32_bf16 v[8:11], v[16:19], v[20:23], 0"
    second = "v_mfma_f32_16x16x32_bf16 v[24:27], v[16:19], v[20:23], v[8:15]"  # overlaps, not the same tuple
    assert AB.hazards([first, *AB.nops(ws.xdl_srcc(4)), second]) == []
    hz = AB.hazards([first, *AB.nops(ws.xdl_srcc(4) - 1), second])
    assert hz and hz[0][2:4] == (ws.xdl_srcc(4), ws.xdl_srcc(4) - 1)
    # as SrcA / SrcB the full count applies
    third = "v_mfma_f32_16x16x32_bf16 v[24:27], v[8:11], v[20:23], 0"
    assert AB.hazards([first, *AB.nops(ws.xdl(4)), third]) == []
    assert AB.hazards([first, *AB.nops(ws.xdl(4) - 1), third])


def test_mfma_pass_counts_follow_the_gfx950_scheduling_model():
    ws = AB.GFX950
    for mn, passes in [
        ("v_mfma_f32_4x4x4_16b_f16", 2),
        ("v_mfma_f32_16x16x16_f16", 4),
        ("v_mfma_f32_16x16x32_bf16", 4),
        ("v_mfma_f32_16x16x32_fp8_fp8", 4),
        ("v_mfma_i32_16x16x64_i8", 4),
        ("v_smfmac_f32_16x16x32_f16", 4),
        ("v_smfmac_i32_16x16x64_i8", 4),
        ("v_mfma_f32_16x16x4_f32", 8),
        ("v_mfma_f32_32x32x8_f16", 8),
        ("v_mfma_f32_32x32x16_bf16", 8),
        ("v_mfma_f32_32x32x16_fp8_fp8", 8),
        ("v_mfma_i32_32x32x32_i8", 8),
        ("v_smfmac_f32_32x32x16_f16", 8),
        ("v_mfma_f32_32x32x4_2b_f32", 16),
        ("v_mfma_scale_f32_16x16x128_f8f6f4", 8),  # no formats given: the 8-bit count
        ("v_mfma_scale_f32_32x32x64_f8f6f4", 16),
    ]:
        assert ws.mfma_passes(mn) == passes, mn
        assert ws.xdl(passes) == passes + 3 + int(passes != 2)


def test_rules_that_llvm_does_not_have_stay_unchecked():
    # "no rule: not modeled": a hand-placed s_nop here is neither required nor flagged
    cvt = "v_cvt_pk_bf16_f32 v3, v0, v1"
    assert _rules([cvt, "buffer_store_dword v3, v8, s[0:3], 0 offen"]) == set()  # VALU -> store data
    assert _rules([cvt, "buffer_store_dword v1, v3, s[0:3], 0 offen"]) == set()  # VALU -> store address
    assert _rules(["v_permlane16_swap_b32 v3, v4", "buffer_store_dword v3, v8, s[0:3], 0 offen"]) == set()
    assert (
        _rules(["v_add_u32 v8, v1, v2", "v_add_u32 v9, v8, v2", "buffer_load_dword v3, v8, s[0:3], 0 offen"])
        == set()
    )


def test_tied_operands_take_the_kind_of_their_output():
    # an input tied to an output ("0") is a register of the output's kind: the VALU SGPR -> VMEM pad of the first
    # read applies to it
    o = AB.Operands()
    o.out("=s", "i32")
    (t,) = o.inp("0")
    (vo,) = o.inp("v")
    blk, info = AB.operand_block([f"buffer_load_dword v8, ${vo}, ${t}, 0 offen"], o)
    assert info.required_before == 5 - 1  # VALU SGPR -> VMEM, less the drain


# ---- placement -----------------------------------------------------------------------------------------


def test_place_puts_the_label_at_the_offset():
    lines = ["s_mov_b32 s0, 0", ".Lloop:", "s_nop 0"]
    out = AB.place(lines, ".Lloop:", 72)
    i = out.index(".Lloop:")
    assert out[: i - 18] == ["s_mov_b32 s0, 0", ".p2align 8"] and out[i - 18 : i] == ["s_nop 0"] * 18
    with pytest.raises(AssertionError):
        AB.place(lines, ".Lmissing:", 0)
    with pytest.raises(AssertionError):
        AB.place(lines, ".Lloop:", 6)


# ---- cache keys ----------------------------------------------------------------------------------------


def test_block_is_a_tuple_of_str_and_keys_differ():
    o = AB.Operands()
    (y,) = o.inp("v")
    b1, _ = AB.operand_block([f"ds_write_b32 ${y}, ${y}"], o)
    b2, _ = AB.operand_block([f"ds_write_b32 ${y}, ${y} offset:64"], o)
    b3, _ = AB.operand_block([f"ds_write_b32 ${y}, ${y}"], o, specials=())
    assert isinstance(b1, tuple) and all(isinstance(x, str) for x in b1)
    assert len({b1.key, b2.key, b3.key}) == 3  # text and constraints both feed the key
    assert AB.operand_block([f"ds_write_b32 ${y}, ${y}"], o)[0] == b1
    assert re.fullmatch(r"[0-9a-f]{16}", b1.key)


_TOY_KERNEL = textwrap.dedent(
    """
    import os, sys
    out = sys.argv[1]
    os.environ["COMPILE_ONLY"] = os.environ["FLYDSL_COMPILE_COMPILE_ONLY"] = "1"
    os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx950")
    os.environ["FLYDSL_DUMP_IR"] = "1"
    os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import torch
    from primus_turbo.common.flydsl.asm import asm_block as AB

    class _Stream:
        cuda_stream = 0

    def build(text):
        blk, _ = AB.operand_block([text], AB.Operands())

        @flyc.kernel(known_block_size=[64, 1, 1])
        def k(X: fx.Tensor):
            AB.emit(blk, [])

        @flyc.jit
        def launch(X: fx.Tensor, stream: fx.Stream):
            k(X).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

        return launch

    for i, text in enumerate(sys.argv[2:]):
        os.environ["FLYDSL_DUMP_DIR"] = os.path.join(out, str(i))
        flyc.compile(build(text), torch.zeros(64), _Stream())
    """
)


@pytest.mark.skipif(not _HAVE_TORCH, reason="the toy kernel is compiled with torch operands")
def test_a_kernel_closing_over_a_changed_block_is_a_different_build(tmp_path):
    """Behavioural, on any supported FlyDSL (compile-only, no GPU): two kernels that differ only in the text of the
    block they emit give two different ISAs, each with its own text, in one process (so no cache hands the first
    kernel's binary to the second) -- the property the block's ``NamedTuple`` form exists for."""
    pytest.importorskip("flydsl.compiler")
    script = tmp_path / "toy.py"
    script.write_text(_TOY_KERNEL)
    texts = ("s_nop 0", "s_nop 1", "s_nop 0")
    proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "out"), *texts],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    isas = [next((tmp_path / "out" / str(i)).rglob("*_final_isa.s")).read_text() for i in range(3)]
    for isa, text in zip(isas, texts):
        assert re.search(rf"^\s*{text}\s*$", isa, re.M), text
    assert isas[0] == isas[2] and isas[0] != isas[1]


# ---- the check hook ------------------------------------------------------------------------------------


def test_checks_run_at_build_time():
    seen = []

    def chk(blk, info):
        seen.append((blk.key, len(info.lines)))
        return ["toy error"] if "offset:64" in blk.text else []

    o = AB.Operands()
    (y,) = o.inp("v")
    AB.operand_block([f"ds_write_b32 ${y}, ${y}"], o, checks=[chk])
    with pytest.raises(ValueError, match="toy error"):
        AB.operand_block([f"ds_write_b32 ${y}, ${y} offset:64"], o, checks=[chk])
    assert len(seen) == 2


# ---- asm_check ----------------------------------------------------------------------------------------


class _Toy(AC.Machine):
    """Two-stage LDS pipeline: DMA ``buffer_load_dword $vo, $rs, $so offen lds`` fills the stage at M0
    (cell = (stage)), ``ds_read_b32 vN, $rd offset:s*4`` reads it into a register, ``v_add_f32`` consumes."""

    def __init__(self):
        super().__init__()
        self.s[2] = ("k", 0)
        self.sum = []

    def op_buffer_load_dword(self, ins):
        assert ins.has("lds")
        base, off = self.s[ins.op(2)]
        rec = self.issue_vm(dict(k=off))
        self.lds_write(self.m0[1], rec, what=f"step {off}")
        self.m0 = None

    def op_ds_read_b32(self, ins):
        rec = self.issue_lg()
        c = self.lds_read(ins.imm("offset") // 4, rec, what="read")
        self.load_regs([ins.vrange(0)[0]], rec, k=c and c["writer"]["k"])

    def op_v_add_f32(self, ins):
        (r,) = self.need_ready([ins.vrange(1)[0]], "add")
        if r is not None:
            self.sum.append(r["k"])


def _toy_lines(n=6):
    L = []
    for k in range(2):
        L += [f"s_add_u32 m0, $1, {k}", "buffer_load_dword $0, $3, $2 offen lds", "s_add_u32 $2, $2, 1"]
    for k in range(n):
        st = k % 2
        L += ["s_waitcnt vmcnt(1)" if k + 1 < n else "s_waitcnt vmcnt(0)", "s_barrier"]
        L += [
            f"ds_read_b32 v{8 + st}, $4 offset:{st * 4}",
            "s_waitcnt lgkmcnt(0)",
            f"v_add_f32 v20, v{8 + st}, v20",
        ]
        if k + 2 < n:
            L += [
                "s_barrier",
                f"s_add_u32 m0, $1, {st}",
                "buffer_load_dword $0, $3, $2 offen lds",
                "s_add_u32 $2, $2, 1",
            ]
    return L


def test_machine_runs_a_clean_pipeline():
    m = _Toy().run(_toy_lines())
    assert m.check() == [] and m.sum == list(range(6))


def test_machine_flags_broken_pipelines():
    lines = _toy_lines()
    errs = _Toy().run(AC.weaken_waits(lines, "vmcnt", 1)).check()
    assert any("not retired" in e for e in errs)
    errs = _Toy().run(AC.weaken_waits(lines, "lgkmcnt", 1)).check()
    assert any("before its load retired" in e for e in errs)
    errs = _Toy().run(AC.drop_line(lines, lambda ln: ln == "s_barrier", 3)).check()
    assert any("still being read" in e or "not retired" in e for e in errs)
    wrong = AC.replace_line(
        lines, lambda ln: "offset:4" in ln, lambda ln: ln.replace("offset:4", "offset:0"), 0
    )
    assert any("not retired" in e for e in _Toy().run(wrong).check())  # stage 0 holds step 2, in flight


def test_machine_runs_hardware_loops_and_rejects_unknown_instructions():
    class _Cnt(AC.Machine):
        def __init__(self):
            super().__init__()
            self.n = 0

        def op_v_nop(self, ins):
            self.n += 1

    lines = [
        "s_mov_b32 $0, 5",
        "1:",
        "v_nop",
        "s_sub_u32 $0, $0, 1",
        "s_cmp_lg_u32 $0, 0",
        "s_cbranch_scc1 1b",
    ]
    assert _Cnt().run(lines).n == 5
    lines = [
        "s_mov_b32 $0, 2",
        ".Lx:",
        "v_nop",
        "s_sub_u32 $0, $0, 1",
        "s_cmp_eq_u32 $0, 0",
        "s_cbranch_scc0 .Lx",
    ]
    assert _Cnt().run(lines).n == 2
    with pytest.raises(AssertionError, match="does not know"):
        _Cnt().run(["v_bogus v0"])
    m = _Cnt()
    m.run(["s_waitcnt vmcnt(64)"])
    assert m.check()


# ---- exit drain: no register-writing load in flight when the block exits (the bug class of #693) ------------


def _lds_loop(wait_after):
    """A loop of nine LDS reads per trip, the last phase prefetching the next trip's operands, then the exit."""
    body = ["s_mov_b32 s0, 4", "1:"]
    body += [f"ds_read_b128 v[{8 + 4 * i}:{11 + 4 * i}], v1 offset:{16 * i}" for i in range(9)]
    body += ["s_waitcnt vmcnt(0) lgkmcnt(9)", "s_barrier"]  # a phase barrier: nine reads stay in flight
    body += ["s_sub_u32 s0, s0, 1", "s_cmp_lg_u32 s0, 0", "s_cbranch_scc1 1b"]
    return body + wait_after


def test_exit_drain_flags_the_in_flight_lds_reads_of_693():
    left = AC.loads_in_flight_at_exit(_lds_loop([]))
    assert list(left) == ["lgkmcnt"] and len(left["lgkmcnt"]) == 9
    # the negative control: the block that ends with s_waitcnt lgkmcnt(0) is clean, and so is a larger wait
    # count that retires every read (the in-order queue holds nine)
    assert AC.loads_in_flight_at_exit(_lds_loop(["s_waitcnt lgkmcnt(0)"])) == {}
    assert AC.loads_in_flight_at_exit(_lds_loop(["s_waitcnt lgkmcnt(8)"])) != {}
    # removing the drain from the clean block (the mutation helper) brings the violation back
    fixed = _lds_loop(["s_waitcnt lgkmcnt(0)"])
    assert AC.loads_in_flight_at_exit(AC.drop_line(fixed, lambda ln: ln == "s_waitcnt lgkmcnt(0)")) != {}
    assert AC.loads_in_flight_at_exit(AC.weaken_waits(fixed, "lgkmcnt", 1, skip=1)) != {}


def test_exit_drain_counts_only_register_writing_loads():
    # LDS-DMA loads write LDS, stores and ds_write write memory: none is a register-writing load
    body = [
        "s_add_u32 m0, s2, 0",
        "buffer_load_dword v0, s[4:7], 0 offen lds",
        "global_load_lds_dword v0, s[2:3]",
        "buffer_store_dword v1, v0, s[4:7], 0 offen",
        "ds_write_b128 v2, v[4:7]",
        "global_atomic_add v0, v1, s[2:3]",
    ]
    assert AC.loads_in_flight_at_exit(body) == {}
    # the register-writing forms are flagged on their own counter
    assert list(AC.loads_in_flight_at_exit(["buffer_load_dword v0, v1, s[4:7], 0 offen"])) == ["vmcnt"]
    assert list(AC.loads_in_flight_at_exit(["global_load_dwordx4 v[0:3], v4, s[2:3]"])) == ["vmcnt"]
    assert list(AC.loads_in_flight_at_exit(["s_load_dwordx2 s[0:1], s[2:3], 0x10"])) == ["lgkmcnt"]
    assert list(AC.loads_in_flight_at_exit(["ds_add_rtn_u32 v0, v1, v2"])) == ["lgkmcnt"]
    assert list(AC.loads_in_flight_at_exit(["global_atomic_add v0, v1, v2, s[2:3] sc0"])) == ["vmcnt"]
    flat = AC.loads_in_flight_at_exit(["flat_load_dword v0, v[2:3]"])
    assert sorted(flat) == ["lgkmcnt", "vmcnt"]  # a flat load occupies both counters
    # an in-flight DMA ahead of a load does not hide the load; a wait to the DMA count leaves exactly the load
    assert AC.loads_in_flight_at_exit(
        [
            "buffer_load_dword v0, s[4:7], 0 offen lds",
            "global_load_dword v1, v2, s[2:3]",
            "s_waitcnt vmcnt(1)",
        ]
    ) == {"vmcnt": [1]}
    assert (
        AC.loads_in_flight_at_exit(
            [
                "global_load_dword v1, v2, s[2:3]",
                "buffer_load_dword v0, s[4:7], 0 offen lds",
                "s_waitcnt vmcnt(1)",
            ]
        )
        == {}
    )


def test_exit_drain_follows_branches_and_loops():
    ld = "ds_read_b64 v[2:3], v1"
    # one path drains, the other does not: the exit can be reached with the load in flight
    cond = [
        "s_cmp_eq_u32 s0, 0",
        "s_cbranch_scc1 2f",
        ld,
        "s_waitcnt lgkmcnt(0)",
        "s_branch 3f",
        "2:",
        ld,
        "3:",
    ]
    assert AC.loads_in_flight_at_exit(cond) == {"lgkmcnt": [6]}
    assert AC.loads_in_flight_at_exit(cond + ["s_waitcnt lgkmcnt(0)"]) == {}
    # a load issued after the loop's wait is in flight at the exit, a wait after the loop retires it
    loop = [
        "1:",
        "s_waitcnt lgkmcnt(0)",
        ld,
        "s_sub_u32 s0, s0, 1",
        "s_cmp_lg_u32 s0, 0",
        "s_cbranch_scc1 1b",
    ]
    assert AC.loads_in_flight_at_exit(loop) == {"lgkmcnt": [2]}
    assert AC.loads_in_flight_at_exit(loop + ["s_waitcnt lgkmcnt(0)"]) == {}
    # a counter that grows every trip (no wait in the loop) terminates and is still reported
    assert AC.loads_in_flight_at_exit(["1:", ld, "s_cbranch_scc1 1b"]) == {"lgkmcnt": [1]}
    # s_endpgm ends the wave: nothing is left in flight for anyone
    assert AC.loads_in_flight_at_exit([ld, "s_endpgm"]) == {}


def test_exit_drain_decodes_numeric_waitcnt_and_scalar_loads():
    # gfx9 encoding: vmcnt = bits 3:0 and 15:14, expcnt 6:4, lgkmcnt 11:8
    assert AC.loads_in_flight_at_exit(["ds_read_b32 v0, v1", "s_waitcnt 0"]) == {}
    assert AC.loads_in_flight_at_exit(["ds_read_b32 v0, v1", "s_waitcnt 0xc07f"]) == {}
    assert AC.loads_in_flight_at_exit(["ds_read_b32 v0, v1", "s_waitcnt 0xc17f"]) == {"lgkmcnt": [0]}
    # scalar loads can return out of order: a wait above zero retires none of them, a wait to zero all
    smem = ["s_load_dword s0, s[2:3], 0", "ds_read_b32 v0, v1"]
    assert AC.loads_in_flight_at_exit(smem + ["s_waitcnt lgkmcnt(1)"]) == {"lgkmcnt": [0, 1]}
    assert AC.loads_in_flight_at_exit(smem + ["s_waitcnt lgkmcnt(0)"]) == {}
    assert (
        AC.loads_in_flight_at_exit(["ds_read_b32 v0, v1 ; trailing comment", "s_waitcnt lgkmcnt(0) // done"])
        == {}
    )


def test_exit_drain_is_a_build_time_check_of_blocks_that_do_not_drain():
    o = AB.Operands()
    (rd,) = o.inp("v")
    body = [f"ds_read_b128 v[8:11], ${rd}", "v_mov_b32 v4, 0"]
    # the default frame ends with s_waitcnt vmcnt(0) lgkmcnt(0): nothing can be in flight
    AB.operand_block(body, o, scratch=[("v", 4, 11)])
    with pytest.raises(ValueError, match="register-writing LDS / scalar loads in flight"):
        AB.operand_block(body, o, scratch=[("v", 4, 11)], drain_after=False)
    AB.operand_block(body + ["s_waitcnt lgkmcnt(0)"], o, scratch=[("v", 4, 11)], drain_after=False)
    # and as a checks= hook on a block that is not framed by the helper's drain
    _, info = AB.operand_block(body, o, scratch=[("v", 4, 11)], drain_after=False, strict=False)
    assert any("s_waitcnt lgkmcnt(0)" in e for e in info.errors)
    assert AC.exit_drained(None, info) and AC.exit_drained(None, AB.BlockInfo(lines=body + [AB.DRAIN])) == []


# ---- fill_hazards: the smallest padding the rules need, inserted before the consumer --------------------------


def _mfma(dst="a[0:3]", src="0"):
    return (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 {dst}, v[8:13], v[14:19], {src}, v1, v2 "
        "op_sel:[0,0,0] op_sel_hi:[0,0,0] cbsz:2 blgp:2"
    )


def test_fill_hazards_leaves_clean_text_alone():
    text = ["s_mov_b32 s0, 1", "v_add_u32 v0, v1, v2", "s_nop 1", "v_mul_lo_u32 v3, v0, v0"]
    assert AB.fill_hazards(text) == text
    assert AB.fill_hazards([]) == []


def test_fill_hazards_pads_the_mfma_result_read_to_the_rule():
    # a 4-pass fp6 MFMA -> accvgpr_read of its result needs 8 wait states; 3 instructions in between leave 3
    text = [_mfma(), "s_nop 0", "s_nop 0", "s_nop 0", "v_accvgpr_read_b32 v20, a0"]
    assert AB.hazards(text)
    out = AB.fill_hazards(text)
    assert AB.hazards(out) == []
    assert out[:4] == text[:4] and AB.nops(5) == out[4:-1] and out[-1] == text[-1]


def test_fill_hazards_is_minimal_and_shared_between_consumers():
    # three reads of the same MFMA result one after another: the pad before the first (8 wait states: it follows the
    # MFMA directly) covers the next two, which are not padded again
    reads = [f"v_accvgpr_read_b32 v{20 + e}, a{e}" for e in range(3)]
    text = [_mfma(), *reads]
    out = AB.fill_hazards(text)
    assert AB.hazards(out) == []
    assert out == [text[0], "s_nop 7", *reads]
    # one wait state less is a violation: no more padding than the rule needs
    assert AB.hazards([text[0], "s_nop 6", *reads])


def test_fill_hazards_covers_the_m0_rule():
    text = ["s_add_u32 m0, s4, 4096", "buffer_load_dwordx4 v1, s[8:11], s5 offen lds"]
    assert [h[0] for h in AB.hazards_by_rule(text)] == ["salu_m0_read"]
    assert AB.fill_hazards(text) == [text[0], "s_nop 0", text[1]]
    spaced = [text[0], "s_mov_b32 s9, 1", text[1]]
    assert AB.fill_hazards(spaced) == spaced


def test_fill_hazards_dpp_and_permlane_rules():
    text = [
        "v_cvt_pk_bf16_f32 v10, v1, v2",
        "v_cvt_pk_bf16_f32 v11, v3, v4",
        "v_permlane16_swap_b32 v10, v11",
        "v_mov_b32_dpp v12, v10 row_ror:8 row_mask:0xf bank_mask:0xc",
    ]
    out = AB.fill_hazards(text)
    assert AB.hazards(out) == []
    # the permlane reads v11, written by the VALU right before it: 2 wait states (v10 has one more); the DPP read of
    # v10, written by the permlane right before it: 2
    assert out == [text[0], text[1], "s_nop 1", text[2], "s_nop 1", text[3]]


def _loop(*, entry_write):
    """A hardware-loop shape: the permlane at the top of the body reads v7, which the VALU at the bottom of the body
    writes right before the back edge. With ``entry_write`` the entry path also writes v7, right before the label."""
    head = ["s_mov_b32 s10, 4"] + (["v_mov_b32 v7, 0"] if entry_write else [])
    body = [
        "2:",
        "v_permlane16_swap_b32 v0, v7",
        "s_sub_u32 s10, s10, 1",
        "s_cmp_lg_u32 s10, 0",
        "v_add_u32 v7, v1, v2",
        "s_cbranch_scc1 2b",
    ]
    return head + body


def test_fill_hazards_loop_carried_hazard_crosses_the_back_edge():
    # only the back edge is short: the producer is below its consumer in line order, one branch from it
    text = _loop(entry_write=False)
    found = AB.hazards_by_rule(text)
    assert [(r, i, j) for r, i, _reg, _need, _got, j in found] == [("permlane_vgpr", 2, 5)]
    assert found[0][3] - found[0][4] == 1  # 2 needed, 1 present (the branch)
    out = AB.fill_hazards(text)
    assert AB.hazards(out) == []
    # the one wait state goes between the label and the permlane: every path into the label runs it
    assert out == text[:2] + ["s_nop 0"] + text[2:]
    # and a pad placed before the label would leave the back edge short
    assert AB.hazards(text[:1] + ["s_nop 0"] + text[1:])


def test_fill_hazards_loop_entry_and_back_edge_take_the_larger_pad():
    # the entry path (producer right before the label: 2 needed, 0 present) and the back edge (1 short) both reach the
    # permlane; the single pad after the label is the larger of the two and the entry path is clean as well
    text = _loop(entry_write=True)
    found = AB.hazards_by_rule(text)
    assert sorted((j, need - got) for _r, _i, _reg, need, got, j in found) == [(1, 2), (6, 1)]
    out = AB.fill_hazards(text)
    assert AB.hazards(out) == []
    assert out == text[:3] + ["s_nop 1"] + text[3:]


def test_fill_hazards_forward_branch_does_not_trust_a_pad_the_path_skips():
    # the pad before the first DPP read lies between the producer and the second one in line order, but the
    # forward branch skips it; the second round of the fill finds the short path and pads it
    dpp = "v_mov_b32_dpp v{d}, v0 row_ror:8 row_mask:0xf bank_mask:0xf"
    text = [
        "v_add_u32 v0, v1, v2",
        "s_cbranch_scc1 3f",
        dpp.format(d=4),
        "3:",
        dpp.format(d=6),
        "s_endpgm",
    ]
    assert [(r, i) for r, i, *_ in AB.hazards_by_rule(text)] == [("dpp_vgpr", 2), ("dpp_vgpr", 4)]
    out = AB.fill_hazards(text)
    assert AB.hazards(out) == []
    assert out[out.index("3:") + 1] != text[4]  # a pad follows the label: the branch path needed one
    # the first round alone cannot do it
    with pytest.raises(ValueError):
        AB.fill_hazards(text, max_rounds=1)


def test_fill_hazards_raises_if_it_cannot_satisfy_a_rule():
    text = [_mfma(), "v_accvgpr_read_b32 v20, a0"]
    with pytest.raises(ValueError):
        AB.fill_hazards(text, max_rounds=0)


def test_operand_kinds_reads_constraints_and_ties():
    assert AB.operand_kinds("=&s,=v,v,s,0,~{v8},~{scc}") == {
        ("$", 0): "s",
        ("$", 1): "v",
        ("$", 2): "v",
        ("$", 3): "s",
        ("$", 4): "s",
    }
