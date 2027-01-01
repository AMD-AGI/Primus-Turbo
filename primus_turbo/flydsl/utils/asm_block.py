###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""One inline-asm block inside a FlyDSL kernel: the *hybrid* kernel pattern.

A hybrid kernel is a plain FlyDSL kernel (tile walk, buffer resources, LDS arrays and addresses, epilogue)
whose hot loop is a single inline-asm block emitted by a Python generator. LLVM treats the block as a black
box, so everything it would normally get right for its own code has to be stated by the block:

* **the register interface** (``operand_block``): the block takes ``$n`` operands declared with
  :class:`Operands` and derives the clobbers (the physical registers and special registers the text writes),
  then checks the declared operands against the text (an input written, an output read before written, a
  missing early-clobber);
* **counters**: the block starts and ends with ``s_waitcnt vmcnt(0) lgkmcnt(0)`` (``drain_before`` /
  ``drain_after``) -- its own waits assume an empty queue, and the compiler's waits after it do not know
  about loads it leaves in flight. A block built with ``drain_after=False`` must drain its register-writing
  loads itself: :func:`primus_turbo.flydsl.utils.asm_check.loads_in_flight_at_exit` checks it at build time
  (LLVM reuses the destination registers of a load it cannot see, and the late return overwrites them);
* **wait states**: LLVM's hazard recognizer does not look inside the block, so the block pads its own head
  and tail (``pad_before`` / ``pad_after``: an ``int`` or ``"auto"`` = what :func:`required_pads` computes
  for a worst-case producer / consumer outside the block), and :func:`hazards` lists the wait-state
  violations inside it, for the rules of LLVM's gfx950 hazard recognizer that :class:`WaitStates` lists with
  their LLVM functions and counts (MFMA result -> VALU / memory read / MFMA operand, VALU -> MFMA operand,
  VALU SGPR -> VMEM, SALU write of M0 -> LDS-DMA, DPP, permlane, readlane, wide-store data) and the ones it
  does not model; a generator that schedules without counting wait states lets :func:`fill_hazards` insert
  the padding the rules need (and :func:`operand_kinds` gives it the register kinds of ``$n`` operands);
* **placement** (:func:`place`): put a label at a fixed byte offset of a 256-byte line (loop placement can
  matter by >10%);
* **cache keys**: :class:`AsmBlock` is a ``NamedTuple`` of ``str`` (text, constraints, result type, key), so a
  kernel that closes over the block is keyed on all of it by FlyDSL (which keys closures of type str / tuple /
  scalar only, by repr; dicts, dataclasses and other objects are skipped);
* **checkers** (``checks=``): callables ``fn(block, info) -> [error, ...]`` run at build time (CPU
  interpreters such as :mod:`primus_turbo.flydsl.utils.asm_check` plug in here).

Everything except :func:`emit` is plain Python (no FlyDSL / torch import), so generators and their checks run
on any CPU.
"""

from __future__ import annotations

import functools
import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, NamedTuple, Optional, Sequence, Tuple, Union

from primus_turbo.flydsl.utils.asm_check import exit_drained

__all__ = [
    "AsmBlock",
    "BlockInfo",
    "Operands",
    "WaitStates",
    "DRAIN",
    "emit",
    "extract",
    "fill_hazards",
    "hazards",
    "hazards_by_rule",
    "nops",
    "operand_block",
    "operand_kinds",
    "place",
    "reads_writes",
    "regs_in",
    "required_pads",
]

Reg = Tuple[str, Union[int, str]]  # ('v' | 's' | 'a', n) physical, ('$', n) operand, ('x', name) special

DRAIN = "s_waitcnt vmcnt(0) lgkmcnt(0)"

# ---------------------------------------------------------------------------------------------------------
# registers in instruction text
# ---------------------------------------------------------------------------------------------------------

_RX = re.compile(
    r"(?<![\w$.])(?:(acc|[vsa])(?:\[(\d+):(\d+)\]|(\d+))(?![\w])|\$(\d+)(?!\d)"
    r"|(m0|vcc_lo|vcc_hi|vcc|exec_lo|exec_hi|exec|scc)(?![\w]))"
)
_SPECIAL = {"vcc_lo": "vcc", "vcc_hi": "vcc", "exec_lo": "exec", "exec_hi": "exec"}
_MODIFIERS = (
    "offset",
    "offen",
    "idxen",
    "lds",
    "glc",
    "slc",
    "nt",
    "sc0",
    "sc1",
    "quad_perm",
    "row_mirror",
    "row_half_mirror",
    "row_share",
    "row_xmask",
    "row_bcast",
    "wave_shl",
    "wave_shr",
    "wave_rol",
    "wave_ror",
    "dpp8",
    "row_mask",
    "bank_mask",
    "row_shl",
    "row_shr",
    "row_ror",
    "bound_ctrl",
    "op_sel",
    "op_sel_hi",
    "cbsz",
    "abid",
    "blgp",
    "neg_lo",
    "neg_hi",
    "clamp",
    "mul",
    "div",
)
_MOD_RX = re.compile(r"\s(?:" + "|".join(_MODIFIERS) + r")\b")


def regs_in(text: str) -> list:
    """Registers named in ``text``, one entry per register: ``('v', 7)``, ``('a', 0)`` (``a0`` / ``acc0``),
    ``('s', 9)``, ``('$', 3)`` (an inline-asm operand) or ``('x', 'm0' | 'vcc' | 'exec' | 'scc')``."""
    out = []
    for m in _RX.finditer(text):
        kind, lo, hi, one, op, sp = m.groups()
        if op is not None:
            out.append(("$", int(op)))
        elif sp is not None:
            out.append(("x", _SPECIAL.get(sp, sp)))
        else:
            k = "a" if kind in ("acc", "a") else kind
            lo, hi = (int(lo), int(hi)) if lo is not None else (int(one), int(one))
            out += [(k, i) for i in range(lo, hi + 1)]
    return out


def _split(line: str):
    """(mnemonic, operand strings with modifiers stripped) of an instruction line, or (None, []) for a
    label, directive, comment or blank line."""
    line = re.split(r";|//", line, maxsplit=1)[0].strip()
    if not line or line.endswith(":") or line.startswith("."):
        return None, []
    mn, _, rest = line.partition(" ")
    ops = [o.strip() for o in re.split(r",(?![^\[]*\])", rest)] if rest.strip() else []
    ops = [_MOD_RX.split(" " + o)[0].strip() for o in ops]
    return mn, [o for o in ops if o]


_NO_DST = (
    "buffer_store",
    "global_store",
    "flat_store",
    "scratch_store",
    "buffer_atomic",
    "global_atomic",
    "ds_write",
    "ds_add",
    "ds_store",
    "s_cmp",
    "s_bitcmp",
    "s_cbranch",
    "s_branch",
    "s_waitcnt",
    "s_barrier",
    "s_nop",
    "s_endpgm",
    "s_setprio",
    "s_sleep",
    "s_sendmsg",
    "s_dcache",
    "s_icache",
    "s_trap",
    "v_nop",
    "s_set_gpr_idx",
)
# SALU instructions that write SCC (s_mov / s_movk / s_mul_i32 / s_cselect / s_bfm / s_brev do not)
_SCC_W = re.compile(
    r"^s_(add|sub|addc|subb|addk|cmp|cmpk|bitcmp|and|or|xor|andn2|orn2|nand|nor|xnor|not|lshl|lshr|ashr"
    r"|bfe|min|max|abs|absdiff|bcnt|quadmask|wqm)"
)
_SCC_R = re.compile(r"^s_(cselect|cbranch_scc|addc|subb|cmov)")
_TRANS = re.compile(r"^v_(exp|log|rcp|rsq|sqrt|sin|cos)_")


def _is_lds_dma(mn: str, line: str) -> bool:
    """A load whose destination is LDS (LLVM's ``isLDSDMA``): ``buffer_load_* ... lds`` and ``global_load_lds_*``."""
    return mn.startswith(("buffer_load", "global_load", "flat_load")) and (
        re.search(r"\slds\b", line) is not None or "_lds_" in mn
    )


def reads_writes(line: str):
    """(registers read, registers written) of one instruction line (see :func:`regs_in` for the register
    form). Implicit special registers are included (SCC of SALU arithmetic and compares, VCC of VOPC / carry
    forms, EXEC of v_cmpx, M0 read by an LDS-DMA load). Memory is not a register (see ``_writes_memory``)."""
    mn, ops = _split(line)
    if mn is None:
        return [], []
    if mn.startswith("v_cmpx"):
        return regs_in(" ".join(ops)), [("x", "exec")]
    if mn.startswith("v_cmp_") and not mn.endswith("_e64"):  # VOPC: VCC (explicit or not)
        src = ops[1:] if ops and ops[0] in ("vcc", "vcc_lo") else ops
        return regs_in(" ".join(src)), [("x", "vcc")]
    lds_dma = _is_lds_dma(mn, line)
    if mn.startswith(_NO_DST) or lds_dma:
        r = regs_in(" ".join(ops))
        if lds_dma:
            r.append(("x", "m0"))
    elif mn in ("v_permlane16_swap_b32", "v_permlane32_swap_b32", "v_swap_b32"):
        r = regs_in(" ".join(ops))
        return r, list(r)
    else:
        w = regs_in(ops[0]) if ops else []
        r = regs_in(" ".join(ops[1:]))
        if mn.startswith(("s_addk", "s_mulk", "s_cmovk", "v_mac_", "v_fmac_")):
            r += w
        if _SCC_W.match(mn):
            w = w + [("x", "scc")]
        if _SCC_R.match(mn):
            r = r + [("x", "scc")]
        if mn.startswith(("v_cndmask_b32", "v_addc", "v_subb")) and not mn.endswith("_e64"):
            r = r + [("x", "vcc")]
        if mn.startswith(("v_add_co_u32", "v_sub_co_u32", "v_subrev_co_u32", "v_addc", "v_subb")) and not (
            mn.endswith("_e64")
        ):
            w = w + [("x", "vcc")]
        if mn.startswith("s_") and "saveexec" in mn:
            w = w + [("x", "exec")]
            r = r + [("x", "exec")]
        return r, w
    if _SCC_W.match(mn):
        return r, [("x", "scc")]
    if _SCC_R.match(mn):
        r = r + [("x", "scc")]
    return r, []


def _writes_memory(line: str) -> bool:
    mn, _ = _split(line)
    if mn is None:
        return False
    if mn.startswith(("buffer_store", "global_store", "flat_store", "scratch_store", "ds_write", "ds_store")):
        return True
    if "atomic" in mn or mn.startswith("ds_add"):
        return True
    return _is_lds_dma(mn, line)


# ---------------------------------------------------------------------------------------------------------
# wait states
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WaitStates:
    """Software wait-state rules for code LLVM cannot see, as LLVM's ``GCNHazardRecognizer`` has them for gfx950
    (the GFX9 generation, ``FeatureGFX940Insts`` + ``FeatureGFX950Insts``). Sources: ``GCNHazardRecognizer.cpp``,
    ``GCNSubtarget.h``, ``SISchedule.td`` of ROCm/llvm-project at bdc35841c97f (the compiler of the ``rocm/primus:v26.9``
    image, AMD clang 24.0.0git; the numbers are the same in llvm-project ``main`` of 2026-11-25). Wait states are
    counted like LLVM does: ``s_nop k`` = k + 1, any other instruction = 1, labels and directives 0.

    Modeled (the field is the count; the LLVM function and its condition in brackets):

    * ``xdl`` / ``xdl_read`` [``checkMAIVALUHazards``, ``GFX940_XDL_N_PassWriteVgprVALUMemExpReadWaitStates``;
      ``checkMAIHazards90A``, ``GFX940_XDL_N_PassWritesVGPROverlappedSrcABWaitStates``]: XDL (MFMA / SMFMAC) result
      -> read by a VALU, VMEM, DS or accvgpr read, or as SrcA / SrcB of another MFMA: ``passes + 3 + (gfx950 and
      passes != 2)``. Result -> SrcC of another MFMA that overlaps but is not the same tuple
      [``GFX940_XDL_N_PassWritesVGPROverlappedXDLOrSMFMASrcCWaitStates``]: ``passes + 1 + gfx950``; the same tuple:
      0 (2 for a 2-pass MFMA, ``GFX940_SMFMA4x4WritesVGPRFullSrcCWaitStates``).
    * ``valu_mfma`` = 2 [``checkMAIHazards90A``, ``LegacyVALUNotDotWritesVGPRWaitStates``]: VALU write of a VGPR -> MFMA operand;
      ``mfma_exec`` = 4 [``VALUWritesExecWaitStates``]: VALU write of EXEC (``v_cmpx``) -> MFMA.
    * ``valu_sgpr_vmem`` = 5 [``checkVMEMHazards``, ``VmemSgprWaitStates``; ``hasVMEMReadSGPRVALUDefHazard``]: VALU write
      of an SGPR (``v_readfirstlane``, ``v_cmp_e64``) -> VMEM that reads that SGPR.
    * ``trans`` = 1 [``checkVALUHazards``, ``TransDefWaitstates``; ``hasTransForwardingHazard``]: transcendental VALU
      -> a non-transcendental VALU that reads the result.
    * ``salu_m0_read`` = 1 [``checkReadM0Hazards``, ``ReadM0WaitStates``; ``hasReadM0LdsDmaHazard`` and
      ``hasReadM0SendMsgHazard`` / ``hasReadM0MovRelInterpHazard`` / ``hasReadM0LdsDirectHazard`` are all true for the
      GFX9 generation]: a SALU write of M0 -> an LDS-DMA load (``buffer_load ... lds``, ``global_load_lds_*``), also
      ``s_sendmsg`` / ``s_ttracedata`` / GDS, ``s_movrel*``, ``v_interp*``, ``ds_*_addtid_b32``, ``lds_direct``.
    * ``permlane_vgpr`` = 2, ``permlane_exec`` = 4 [``checkPermlaneHazards``, ``VALUWritesVDstWaitStates``,
      ``VCmpXWritesExecWaitStates``; ``hasGFX950Insts``]: VALU write of a VGPR operand (or ``v_cmpx`` write of EXEC) ->
      ``v_permlane16_swap_b32`` / ``v_permlane32_swap_b32`` (the whole ``isPermlane`` family).
    * ``dpp_vgpr`` = 2, ``dpp_exec`` = 5 [``checkDPPHazards``, ``DppVgprWaitStates``, ``DppExecWaitStates``]: a write of a
      VGPR by any instruction (VALU, load, MFMA) -> a DPP instruction that reads it; VALU write of EXEC -> DPP.
    * ``rwlane_select`` = 4 [``checkRWLaneHazards``, ``RWLaneWaitStates``]: VALU write of the SGPR that selects the lane
      of ``v_readlane_b32`` / ``v_writelane_b32``. ``rwlane_exec`` = 4 and ``readlane_vgpr`` = 1
      [``checkVALUHazards``, ``VALUWriteEXECRWLane``, ``VALUWriteVGPRReadlaneRead``; ``hasVDecCoExecHazard`` =
      ``FeatureGFX940Insts``]: VALU write of EXEC -> readlane / readfirstlane / writelane, and VALU write of the VGPR
      -> ``v_readlane_b32`` / ``v_readfirstlane_b32``. ``valu_sgpr_valu`` = 2 [same function,
      ``VALUWriteSGPRVALUReadWaitstates``]: VALU write of an SGPR or VCC -> a VALU that reads it.
    * ``store_data`` = 2, ``store_data_sgpr_soffset`` = 1 [``checkVALUHazardsHelper`` ->
      ``checkSOFFSETWindowVALUHazardsHelper``, ``createsVALUHazard``; ``hasVDecCoExecHazard``]: a VALU write of a VGPR
      that is the data of a store of more than 64 bits (``dwordx3`` / ``dwordx4``, ``format_xyz`` / ``xyzw``) issued
      less than that many wait states earlier: 1 for a MUBUF / MTBUF store with an SGPR ``soffset``, 2 for a MUBUF
      store with a literal ``soffset`` and for FLAT / global / scratch stores.

    Passes per MFMA from ``passes`` (first matching substring). They are LLVM's scheduling-model counts
    (``SIDPGFX950FullSpeedModel`` in ``SISchedule.td``): 4x4 = 2; 16x16x{8,16,32,64} = 4; 16x16x4 / x1 = 8; 32x32x{8,16,32}
    = 8; 32x32x{1,2,4} = 16; ``f8f6f4``: 16x16x128 = 4 and 32x32x64 = 8 when neither operand is 8-bit, twice that otherwise
    (see ``mfma_passes``). Shapes not listed take the conservative 32x32 / 16x16 counts.

    Not modeled (a pair these rules do not cover is not checked): MFMA -> VALU write of the same VGPR (write-after-write)
    and VALU write of an MFMA's SrcC (write-after-read) [``checkMAIVALUHazards``]; DGEMM and dot rules; the dest-select
    forwarding rule (1 wait state after a VALU with SDWA ``dst_sel`` or a high-half ``op_sel`` destination, FP8 / FP4
    conversions with ``op_sel``) [``getDstSelForwardingOperand``]; the soft-clause rule under XNACK
    [``checkSoftClauseHazards``]; MFMA padding (``-amdgpu-mfma-padding-ratio``, off by default). There is no LLVM rule for
    a VALU write of a VGPR that a following VMEM reads as address or data (gfx9 interlocks it) or for a permlane result
    read by a store: a ``s_nop`` placed there by hand is not checked. A write of the data of a wide store by something
    other than a VALU is not modeled either (the CDNA4 ISA guide asks 1 wait state for any write; LLVM does not model it),
    and the guide asks 0 wait states for an SGPR-``soffset`` buffer store where LLVM, and so this model, asks 1.

    One difference from LLVM's search: a path of the walk back from a consumer ends at the most recent write of the
    register by any instruction, while LLVM keeps looking past writes that are not of the hazard's class (a VALU write,
    then a load writing the same VGPR, then a permlane reading it: LLVM still pads for the VALU). Such a sequence is
    a write after write, which is physically harmless (the later write wins), so the model is less strict only there."""

    xdl_read: int = 3
    gfx950: bool = True
    valu_mfma: int = 2
    mfma_exec: int = 4
    valu_sgpr_vmem: int = 5
    trans: int = 1
    salu_m0_read: int = 1
    permlane_vgpr: int = 2
    permlane_exec: int = 4
    dpp_vgpr: int = 2
    dpp_exec: int = 5
    rwlane_select: int = 4
    rwlane_exec: int = 4
    readlane_vgpr: int = 1
    valu_sgpr_valu: int = 2
    store_data: int = 2
    store_data_sgpr_soffset: int = 1
    passes: Tuple[Tuple[str, int], ...] = (
        ("32x32x16_bf16", 8),  # gfx950
        ("32x32x16_f16", 8),
        ("16x16x32_bf16", 4),
        ("16x16x32_f16", 4),
        (
            "16x16x128_f8f6f4",
            8,
        ),  # an 8-bit operand (cbsz / blgp 0, 1); fp6 / fp4 x fp6 / fp4: see mfma_passes
        ("32x32x64_f8f6f4", 16),
        ("16x16x16", 4),  # SISchedule.td, SIDPGFX950FullSpeedModel
        ("16x16x32", 4),
        ("16x16x64", 4),
        ("32x32x8", 8),
        ("32x32x16", 8),
        ("32x32x32", 8),
        ("32x32", 16),
        ("16x16", 8),
        ("4x4", 2),
    )
    default_passes: int = 16

    def mfma_passes(self, mn: str, line: Optional[str] = None) -> int:
        """Passes of an MFMA. For the ``f8f6f4`` shapes the count depends on the operand formats, which the
        instruction's ``cbsz`` (A) and ``blgp`` (B) modifiers give (0 / 1 = fp8 / bf8, 2 / 3 = fp6 / bf6, 4 = fp4):
        LLVM's ``PredIsF8_MFMA_SCALE`` is "either format is 8-bit" (a missing modifier is format 0); when it is not,
        the MFMA takes half the passes of the 8-bit case (4 instead of 8 for ``16x16x128``, 8 instead of 16 for
        ``32x32x64``: LLVM inserts 8 / 12 wait states, not 12 / 20). With ``line`` unset, the 8-bit (conservative)
        count is returned."""
        for shape, p in self.passes:
            if shape in mn:
                if "f8f6f4" in shape and line is not None and self._narrow_operands(line):
                    return p // 2
                return p
        return self.default_passes

    @staticmethod
    def _narrow_operands(line: str) -> bool:
        a = re.search(r"\bcbsz:(\d+)", line)
        b = re.search(r"\bblgp:(\d+)", line)
        return bool(a and b) and int(a.group(1), 0) >= 2 and int(b.group(1), 0) >= 2

    def xdl(self, passes: int) -> int:
        return passes + self.xdl_read + int(self.gfx950 and passes != 2)

    def xdl_srcc(self, passes: int) -> int:
        """Result of an XDL MFMA -> SrcC of an XDL MFMA that overlaps it without being the same tuple."""
        return passes + 1 + int(self.gfx950)

    @property
    def max_window(self) -> int:
        return self.xdl(max(p for _, p in self.passes)) + 1


GFX950 = WaitStates()


def nops(n: int) -> list:
    """``s_nop`` lines worth ``n`` wait states (``s_nop k`` = k + 1, k <= 15): 32 -> two ``s_nop 15``."""
    out = []
    while n > 0:
        k = min(n, 16)
        out.append(f"s_nop {k - 1}")
        n -= k
    return out


@functools.lru_cache(maxsize=1 << 16)  # _walk_back asks for a few thousand lines, millions of times
def _ws(line: str) -> int:
    mn, ops = _split(line)
    if mn is None:
        return 0
    if mn == "s_nop":
        return int(ops[0], 0) + 1 if ops else 1
    return 1


def _is_xdl(mn):
    return mn.startswith(("v_mfma", "v_smfmac"))


def _is_valu(mn):
    return mn.startswith("v_") and not _is_xdl(mn)


def _is_vmem(mn):
    return mn.startswith(("buffer_", "global_", "flat_", "scratch_"))


def _is_dpp(mn):
    return mn.startswith("v_") and "_dpp" in mn


def _reads_m0_hazard(mn, line):
    """Instructions LLVM checks with ``checkReadM0Hazards`` (all GFX9): LDS-DMA, SendMsg / trace data / GDS, s_movrel,
    VINTRP, ds_*_addtid, lds_direct."""
    return (
        _is_lds_dma(mn, line)
        or mn.startswith(("s_sendmsg", "s_ttracedata", "s_movrel", "v_interp"))
        or (mn.startswith("ds_") and ("_addtid_" in mn or re.search(r"\bgds\b", line) is not None))
        or "lds_direct" in line
    )


def _consumer_reads(line, kinds=None):
    """[(register, category)] of a line's reads: 'mfma_ab', 'mfma_c', 'valu' ('valu_t' for a transcendental),
    'vmem_v', 'vmem_s', 'ds_v', 'other', plus the categories of the rules that name a consumer: 'valu_s' (a VALU
    reads an SGPR / VCC), 'dpp_v' / 'dpp_x', 'perm_v' / 'perm_x', 'rw_v' / 'rw_lane' / 'rw_x', 'mfma_x', 'm0'. A
    register can appear under several categories."""
    mn, ops = _split(line)
    if mn is None:
        return []
    if _is_xdl(mn):
        out = [(x, "mfma_ab") for x in regs_in(" ".join(ops[1:3]))]
        if len(ops) > 3:
            out += [(x, "mfma_c") for x in regs_in(ops[3])]
        out += [(x, "mfma_ab") for x in regs_in(" ".join(ops[4:]))]  # scale VGPRs
        out.append((("x", "exec"), "mfma_x"))
        return out
    r, _ = reads_writes(line)
    out = []
    dpp_src = set(regs_in(" ".join(ops[1:]))) if _is_dpp(mn) else set()
    valu = _is_valu(mn)
    for x in r:
        if x[0] == "x":
            if x[1] == "m0" and _reads_m0_hazard(mn, line):
                out.append((x, "m0"))
            elif x[1] == "vcc" and valu:
                out.append((x, "valu_s"))
            continue
        k = _kind(x, kinds)
        if valu:
            out.append((x, "valu_t" if _TRANS.match(mn) else "valu"))
            if k == "s":
                out.append((x, "valu_s"))
            if x in dpp_src and k in "va":
                out.append((x, "dpp_v"))
            if mn.startswith("v_permlane") and k in "va":
                out.append((x, "perm_v"))
        elif _is_vmem(mn):
            out.append((x, "vmem_s" if k == "s" else "vmem_v"))
        elif mn.startswith("ds_"):
            out.append((x, "ds_v"))
        else:
            out.append((x, "other"))
    if valu:
        if _is_dpp(mn):
            out.append((("x", "exec"), "dpp_x"))
        if mn.startswith("v_permlane"):
            out.append((("x", "exec"), "perm_x"))
        if mn.startswith(("v_readlane", "v_readfirstlane", "v_writelane")):
            out.append((("x", "exec"), "rw_x"))
        if mn.startswith(("v_readlane", "v_readfirstlane")) and len(ops) > 1:
            out += [(x, "rw_v") for x in regs_in(ops[1]) if _kind(x, kinds) in "va"]
        if mn.startswith(("v_readlane", "v_writelane")) and len(ops) > 2:
            out += [(x, "rw_lane") for x in regs_in(ops[2]) if _kind(x, kinds) == "s"]
    if _reads_m0_hazard(mn, line) and ("x", "m0") not in r:
        out.append((("x", "m0"), "m0"))
    return out


def _producer(line, ws: WaitStates):
    """(kind, written regs, passes) of a line: kind 'xdl', 'valu', 'trans', 'salu_m0' (a SALU write of M0) or
    'other' (any other instruction that writes a register: loads, ...; a source only for the DPP rule), else None.
    The written registers include M0 / EXEC / VCC where they are hazard sources."""
    mn, _ = _split(line)
    if mn is None:
        return None, [], 0
    _, w = reads_writes(line)
    wx = [x for x in w if x[0] == "x" and x[1] in ("m0", "exec", "vcc")]
    w = [x for x in w if x[0] != "x"]
    if _is_xdl(mn):
        return "xdl", w, ws.mfma_passes(mn, line)
    if _is_valu(mn):
        return ("trans" if _TRANS.match(mn) else "valu"), w + wx, 0
    if mn.startswith("s_") and ("x", "m0") in wx:
        return "salu_m0", [("x", "m0")], 0
    return ("other" if w else None), w, 0


_RULE = {
    "mfma_ab": "mfma_result",
    "mfma_c": "mfma_result",
    "valu": "mfma_result",
    "valu_t": "mfma_result",
    "vmem_v": "mfma_result",
    "ds_v": "mfma_result",
    "vmem_s": "valu_sgpr_vmem",
    "valu_s": "valu_sgpr_valu",
    "dpp_v": "dpp_vgpr",
    "dpp_x": "dpp_exec",
    "perm_v": "permlane_vgpr",
    "perm_x": "permlane_exec",
    "rw_v": "readlane_vgpr",
    "rw_lane": "rwlane_select",
    "rw_x": "rwlane_exec",
    "mfma_x": "mfma_exec",
    "m0": "salu_m0_read",
}


def _rule_name(pkind, cat):
    if pkind == "xdl":
        return "mfma_result"
    if pkind == "trans" and cat == "valu":
        return "trans_valu"
    if cat in ("mfma_ab", "mfma_c") and pkind in ("valu", "trans"):
        return "valu_mfma"
    return _RULE.get(cat, cat)


def _need(pkind, passes, kind, cat, same_tuple, ws: WaitStates):
    """Wait states a ``pkind`` producer of a register of ``kind`` ('v' / 's' / 'a' / 'x') needs before a read of
    category ``cat`` (see :class:`WaitStates` for the LLVM rule behind each count)."""
    if pkind == "xdl":
        if cat == "mfma_c":
            if same_tuple:
                return 2 if passes == 2 else 0  # dependent accumulation into the same tuple: interlocked
            return ws.xdl_srcc(passes)
        if cat in ("mfma_ab", "valu", "valu_t", "vmem_v", "ds_v"):
            return ws.xdl(passes)
        return 0
    if pkind in ("valu", "trans"):
        if cat in ("mfma_ab", "mfma_c") and kind in "va":
            return ws.valu_mfma
        if cat == "vmem_s" and kind == "s":
            return ws.valu_sgpr_vmem
        if pkind == "trans" and cat == "valu":
            return ws.trans
        return {
            "dpp_v": ws.dpp_vgpr,
            "dpp_x": ws.dpp_exec,
            "perm_v": ws.permlane_vgpr,
            "perm_x": ws.permlane_exec,
            "rw_v": ws.readlane_vgpr,
            "rw_lane": ws.rwlane_select,
            "rw_x": ws.rwlane_exec,
            "mfma_x": ws.mfma_exec,
            "valu_s": ws.valu_sgpr_valu,
        }.get(cat, 0)
    if pkind == "other" and cat == "dpp_v":
        return ws.dpp_vgpr
    if pkind == "salu_m0" and cat == "m0":
        return ws.salu_m0_read
    return 0


def _labels(lines):
    names = {}
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.endswith(":") and " " not in s:
            names.setdefault(s[:-1], []).append(i)
    return names


def _target(names, i, ref):
    m = re.fullmatch(r"(\d+)([bf])", ref)
    if m:
        cands = names.get(m.group(1), [])
        c = [j for j in cands if j < i] if m.group(2) == "b" else [j for j in cands if j > i]
        return (c[-1] if m.group(2) == "b" else c[0]) if c else None
    c = names.get(ref)
    return c[0] if c else None


def _preds(lines):
    """Predecessor lists of every line (fall-through and branches; local labels ``1b`` / ``1f`` resolved as
    GNU as does)."""
    names = _labels(lines)
    preds = [[] for _ in lines]
    for i, ln in enumerate(lines):
        mn, ops = _split(ln)
        fall = True
        if mn is not None and mn.startswith(("s_branch", "s_cbranch")):
            t = _target(names, i, ops[0]) if ops else None
            if t is not None:
                preds[t].append(i)
            fall = not mn.startswith("s_branch")
        if mn == "s_endpgm":
            fall = False
        if fall and i + 1 < len(lines):
            preds[i + 1].append(i)
    return preds


def _walk_back(lines, preds, start, ws_limit, stop=None):
    """Yield ``(j, n)`` for every line ``j`` on a path backwards from the consumer at ``start`` (exclusive;
    ``start == len(lines)``: right after the block), ``n`` = wait states strictly between ``j`` and the
    consumer, up to ``ws_limit``; ``j = -1`` when a path reaches the block entry. A path ends after a line
    for which ``stop(j)`` holds."""
    if start >= len(lines):
        stack = [(len(lines) - 1, 0)] if lines else []
        if not lines:
            yield -1, 0
    else:
        stack = [(p, 0) for p in preds[start]]
        if start == 0:
            yield -1, 0
    seen = set()
    while stack:
        j, n = stack.pop()
        if (j, n) in seen or n >= ws_limit:
            continue
        seen.add((j, n))
        yield j, n
        if stop is not None and stop(j):
            continue
        nn = n + _ws(lines[j])
        if j == 0 and nn < ws_limit:
            yield -1, nn
        for p in preds[j]:
            stack.append((p, nn))


def _kind(reg, kinds):
    return kinds.get(reg, reg[0]) if kinds else reg[0]


_WIDE_STORE = re.compile(r"_dwordx[34]$|_format_xyzw?$")
_LITERAL = re.compile(r"-?(0x[0-9a-fA-F]+|\d+)")


def _wide_store(line, ws: WaitStates):
    """``(data registers, wait states a VALU write of them must be that far from the store)`` for a store of more
    than 64 bits (LLVM ``createsVALUHazard``), else None. MUBUF / MTBUF: ``ws.store_data_sgpr_soffset`` when
    ``soffset`` is a register, ``ws.store_data`` when it is a literal; FLAT / global / scratch: ``ws.store_data``."""
    mn, ops = _split(line)
    if mn is None or "d16" in mn or not _WIDE_STORE.search(mn):
        return None
    if mn.startswith(("buffer_store", "tbuffer_store")):
        if not ops:
            return None
        so = ops[3] if len(ops) > 3 else None
        window = (
            ws.store_data
            if so is None or _LITERAL.fullmatch(so) or so == "off"
            else ws.store_data_sgpr_soffset
        )
        return set(regs_in(ops[0])), window
    if mn.startswith(("global_store", "flat_store", "scratch_store")) and len(ops) > 1:
        return set(regs_in(ops[1])), ws.store_data
    return None


def hazards_by_rule(
    lines: Sequence[str], ws: WaitStates = GFX950, kinds: Optional[dict] = None, limit: int = 50
):
    """Like :func:`hazards`, with the rule's name first: sorted ``[(rule, consumer line, register, needed, got,
    producer line)]``. Rules: ``mfma_result``, ``valu_mfma``, ``mfma_exec``, ``valu_sgpr_vmem``, ``trans_valu``,
    ``salu_m0_read``, ``permlane_vgpr``, ``permlane_exec``, ``dpp_vgpr``, ``dpp_exec``, ``rwlane_select``,
    ``rwlane_exec``, ``readlane_vgpr``, ``valu_sgpr_valu``, ``wide_store_data`` (see :class:`WaitStates`)."""
    lines = list(lines)
    preds = _preds(lines)
    out = set()
    writes = [_producer(ln, ws) for ln in lines]
    hot = {x for kind, pw, _ in writes if kind for x in pw}  # registers some hazard source writes
    for i, ln in enumerate(lines):
        for reg, cat in _consumer_reads(ln, kinds):
            if reg not in hot:
                continue
            same_src = set(regs_in(_split(ln)[1][3])) if cat == "mfma_c" else None
            for j, n in _walk_back(
                lines, preds, i, ws.max_window, stop=lambda j, reg=reg: reg in writes[j][1]
            ):
                if j < 0:
                    continue
                pkind, pw, passes = writes[j]
                if pkind is None or reg not in pw:
                    continue
                need = _need(pkind, passes, _kind(reg, kinds), cat, same_src == set(pw), ws)
                if n < need:
                    out.add((_rule_name(pkind, cat), i, reg, need, n, j))
                    if len(out) >= limit:
                        return sorted(out)
    stores = [_wide_store(ln, ws) for ln in lines]
    if any(stores):
        for i, ln in enumerate(lines):
            mn, _ = _split(ln)
            if mn is None or not mn.startswith("v_"):  # a VALU write (LLVM: any VALU def, MFMA included)
                continue
            written = {x for x in reads_writes(ln)[1] if x[0] in "va"}
            for j, n in _walk_back(lines, preds, i, 2):
                if j < 0 or stores[j] is None:
                    continue
                data, window = stores[j]
                if n < window:
                    for reg in sorted(written & data):
                        out.add(("wide_store_data", i, reg, window, n, j))
    return sorted(out)[:limit]


def hazards(lines: Sequence[str], ws: WaitStates = GFX950, kinds: Optional[dict] = None, limit: int = 50):
    """Wait-state violations inside a block (a register written and then read inside it; for ``wide_store_data``
    written while a wide store still reads it): sorted ``[(consumer line, register, needed, got, producer line)]``,
    at most ``limit``. ``kinds`` maps ``('$', n)`` operands to their register kind ('v' / 's' / 'a'). See
    :func:`hazards_by_rule` for the rule of each entry and :class:`WaitStates` for the rules and their LLVM source."""
    return [h[1:] for h in hazards_by_rule(lines, ws, kinds, limit)]


def required_pads(
    lines: Sequence[str],
    inputs: Iterable[Reg],
    outputs: Iterable[Reg],
    ws: WaitStates = GFX950,
    kinds: Optional[dict] = None,
    producer_before: str = "valu",
    consumer_after: Sequence[str] = ("valu", "mfma_ab", "vmem_s"),
):
    """(wait states needed before the block, after it). Inputs are assumed written by a ``producer_before``
    instruction right before the block (LLVM's code: VALU), outputs read right after it by each category in
    ``consumer_after``. Before: for each read of an input on a path from the entry that does not rewrite it,
    ``need - wait states from the entry``; after: for each last write of an output, ``need - wait states to
    the end``."""
    lines = list(lines)
    inputs, outputs = set(inputs), set(outputs)
    preds = _preds(lines)
    writes = [_producer(ln, ws) for ln in lines]
    before = 0
    for i, ln in enumerate(lines):
        for reg, cat in _consumer_reads(ln, kinds):
            if reg not in inputs:
                continue
            need = _need(producer_before, 0, _kind(reg, kinds), cat, False, ws)
            if not need:
                continue
            for j, n in _walk_back(lines, preds, i, need, stop=lambda j, reg=reg: reg in writes[j][1]):
                if j < 0:
                    before = max(before, need - n)
    after = 0
    for reg in outputs:
        for j, n in _walk_back(
            lines, preds, len(lines), ws.max_window, stop=lambda j, reg=reg: reg in writes[j][1]
        ):
            if j < 0:
                continue
            pkind, pw, passes = writes[j]
            if pkind and reg in pw:
                for cat in consumer_after:
                    after = max(after, _need(pkind, passes, _kind(reg, kinds), cat, False, ws) - n)
    return before, after


def operand_kinds(constraints: str) -> dict:
    """``{('$', n): 'v' | 's' | 'a'}`` for the operands of an LLVM constraint string, for ``kinds=`` of :func:`hazards` /
    :func:`fill_hazards` (clobbers ``~{..}`` are not operands; a digit ties an input to that operand's kind). A pinned
    register constraint such as ``{v0}`` is not supported (its kind would be read as ``{``)."""
    kinds, n = {}, 0
    for c in constraints.split(","):
        if c.startswith("~"):
            continue
        c = c.lstrip("=&+")
        kinds[("$", n)] = kinds[("$", int(c))] if c.isdigit() else c[0]
        n += 1
    return kinds


def fill_hazards(
    lines: Sequence[str],
    ws: WaitStates = GFX950,
    kinds: Optional[dict] = None,
    max_rounds: int = 4,
):
    """``lines`` with the ``s_nop`` padding :func:`hazards` finds missing inserted right before each consumer, the
    smallest padding that satisfies every rule of :class:`WaitStates` for the instruction order given (a generator
    schedules, this pads; smallest in the straight-line code, while across a loop edge a pad goes before the consumer
    even if only the entry path needs it). Violations are processed in order of the consumer line; a pad already inserted between a
    producer and a later consumer counts for that consumer (one ``s_nop 2`` before the first of three
    accumulator reads covers the next two), a producer after its consumer (a loop-carried hazard) gets no such credit,
    so the padding is never short, and at worst a few wait states long. The result is checked again (up to
    ``max_rounds`` passes) and :class:`ValueError` is raised if a rule is still violated. Branch targets and labels
    keep their lines: a pad goes between a label and its first instruction, which every path into the label runs."""
    lines = list(lines)
    for _ in range(max_rounds):
        found = hazards_by_rule(lines, ws, kinds, limit=1 << 30)
        if not found:
            return lines
        by_consumer = {}
        for _rule, i, _reg, need, got, j in found:
            by_consumer.setdefault(i, []).append((need - got, j))
        pad = {}
        for i in sorted(by_consumer):
            deficit = 0
            for d, j in by_consumer[i]:
                credit = sum(pad.get(k, 0) for k in range(j + 1, i + 1)) if 0 <= j < i else 0
                deficit = max(deficit, d - credit)
            if deficit > 0:
                pad[i] = deficit
        out = []
        for i, ln in enumerate(lines):
            if i in pad:
                out += nops(pad[i])
            out.append(ln)
        lines = out
    left = hazards_by_rule(lines, ws, kinds, limit=5)
    if left:
        raise ValueError(f"fill_hazards: {len(left)}+ violations left after {max_rounds} rounds: {left}")
    return lines


# ---------------------------------------------------------------------------------------------------------
# placement
# ---------------------------------------------------------------------------------------------------------


def place(lines: Sequence[str], label: str, offset: int, line_bytes: int = 256, filler: str = "s_nop 0"):
    """Put the label line ``label`` at byte ``offset`` (mod ``line_bytes``) of the code: ``.p2align`` to the
    line, then ``offset / 4`` 4-byte ``filler`` instructions (executed once) before it. The kernel's entry is
    256-byte aligned in the code object, so the block's ``.p2align`` is an absolute alignment."""
    assert offset % 4 == 0 and 0 <= offset < line_bytes and line_bytes & (line_bytes - 1) == 0
    p2 = line_bytes.bit_length() - 1
    pad = [filler] * (offset // 4)
    out, hit = [], 0
    for x in lines:
        if x == label:
            out += [f".p2align {p2}", *pad]
            hit += 1
        out.append(x)
    assert hit == 1, f"label {label!r} found {hit} times"
    return out


# ---------------------------------------------------------------------------------------------------------
# the block
# ---------------------------------------------------------------------------------------------------------


class AsmBlock(NamedTuple):
    """The block as FlyDSL needs it. A tuple of str: a kernel closing over it is cache-keyed on all of it."""

    text: str
    constraints: str
    result_type: str  # "" = no results
    key: str  # sha256 prefix of the three fields (a short, stable tag for names / logs)


@dataclass
class BlockInfo:
    """What the builder derived (not part of the cache key; never close over it in a kernel)."""

    lines: list
    clobbers: tuple = ()  # physical registers
    specials: tuple = ()  # m0 / vcc / exec / scc / memory clobbers
    n_outputs: int = 0
    pad_before: int = 0
    pad_after: int = 0
    required_before: int = 0
    required_after: int = 0
    hazards: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


_SPECIAL_ORDER = ("m0", "vcc", "exec", "scc", "memory")


def _sort_regs(regs):
    return sorted(regs, key=lambda x: (x[0], x[1]))


def _specials(lines):
    sp = set()
    for ln in lines:
        _, w = reads_writes(ln)
        sp |= {x[1] for x in w if x[0] == "x"}
        if _writes_memory(ln):
            sp.add("memory")
    return tuple(s for s in _SPECIAL_ORDER if s in sp)


def _struct(types):
    if not types:
        return ""
    if len(types) == 1:
        return types[0]
    return "!llvm.struct<(" + ", ".join(types) + ")>"


def _key(text, cons, rty):
    h = hashlib.sha256("\0".join((text, cons, rty)).encode()).hexdigest()
    return h[:16]


def _pinned_regs(constraint):
    """Registers of a pinned constraint ``{v[0:3]}`` / ``={a5}`` / ``=&{s[8:11]}``, else None."""
    m = re.search(r"\{([^}]*)\}", constraint)
    if not m:
        return None
    return regs_in(m.group(1))


class Operands:
    """``$n`` operand numbering for :func:`operand_block`: declare every output first (``out``), then the
    inputs (``inp``); each call returns the new operands' indices."""

    def __init__(self):
        self.cons, self.types, self.n_out = [], [], 0

    def out(self, constraint: str, type_: str, k: int = 1) -> list:
        assert constraint.startswith("="), constraint
        assert len(self.cons) == self.n_out, "declare every output before the first input"
        r = list(range(len(self.cons), len(self.cons) + k))
        self.cons += [constraint] * k
        self.types += [type_] * k
        self.n_out += k
        return r

    def inp(self, constraint: str, k: int = 1) -> list:
        assert not constraint.startswith(("=", "~")), constraint
        r = list(range(len(self.cons), len(self.cons) + k))
        self.cons += [constraint] * k
        return r

    def __len__(self):
        return len(self.cons)


def _lines(body):
    """One instruction per element (generators often emit a pair of lines as one string)."""
    return [x for ln in body for x in ln.split("\n")]


def _frame(body, drain_before, drain_after, pad_before, pad_after):
    head = ([DRAIN] if drain_before else []) + nops(pad_before)
    tail = ([DRAIN] if drain_after else []) + nops(pad_after)
    return head + list(body) + tail


def _finish(
    info,
    body,
    outs_regs,
    in_regs,
    cons_list,
    types,
    drain_before,
    drain_after,
    pad_before,
    pad_after,
    ws,
    check_hazards,
    checks,
    kinds=None,
    strict=True,
):
    # pads: computed on the block as it will run (drains included, pads excluded)
    probe = _frame(body, drain_before, drain_after, 0, 0)
    rb, ra = required_pads(probe, in_regs, outs_regs, ws, kinds)
    pb = rb if pad_before == "auto" else int(pad_before)
    pa = ra if pad_after == "auto" else int(pad_after)
    if pb < rb:
        info.errors.append(f"pad_before {pb} < {rb} wait states needed for the block's first input reads")
    if pa < ra:
        info.errors.append(f"pad_after {pa} < {ra} wait states needed after the block's last output writes")
    lines = _frame(body, drain_before, drain_after, pb, pa)
    info.lines, info.pad_before, info.pad_after = lines, pb, pa
    info.required_before, info.required_after = rb, ra
    if check_hazards:
        by_rule = hazards_by_rule(lines, ws, kinds)
        info.hazards = [h[1:] for h in by_rule]
        for rule, i, reg, need, got, j in by_rule:
            info.errors.append(
                f"hazard ({rule}): {lines[i].strip()!r} uses {reg} {got} wait states after {lines[j].strip()!r} "
                f"(needs {need})"
            )
    text = "\n".join(lines)
    cons = ",".join(cons_list)
    rty = _struct(types)
    blk = AsmBlock(text, cons, rty, _key(text, cons, rty))
    if not drain_after:  # the frame's own drain is what keeps register-writing loads from outliving the block
        info.errors += exit_drained(blk, info)
    for fn in checks:
        info.errors += list(fn(blk, info))
    if info.errors and strict:
        raise ValueError("asm block: " + "; ".join(info.errors[:8]))
    return blk, info


def operand_block(
    body: Sequence[str],
    ops: Operands,
    *,
    scratch: Sequence[Tuple[str, int, int]] = (),
    specials: Optional[Sequence[str]] = None,
    drain_before: bool = True,
    drain_after: bool = True,
    pad_before: Union[int, str] = "auto",
    pad_after: Union[int, str] = "auto",
    ws: WaitStates = GFX950,
    check_hazards: bool = True,
    checks: Sequence[Callable] = (),
    strict: bool = True,
):
    """A block whose values come and go through ``$n`` operands (``ops``) and whose physical registers are
    private scratch: every physical register the text writes becomes a clobber (``scratch``: ranges
    ``(kind, lo, hi)`` that are clobbered whole -- reserved even where a variant does not write them -- and
    outside of which the text may not write). ``specials``: the m0 / vcc / exec / scc / memory clobbers
    (default: derived from the text). Returns ``(AsmBlock, BlockInfo)``; raises ``ValueError`` on an
    interface error, an insufficient pad or (``check_hazards``) a wait-state violation inside the block
    (``strict=False``: only record them in ``info.errors``). Body elements may hold several lines."""
    body = _lines(body)
    info = BlockInfo(lines=body, n_outputs=ops.n_out)
    nops_ = len(ops)
    written_ops, read_first = set(), []
    phys_w, phys_seen_w = set(), set()
    first_w, last_r = {}, {}
    for i, ln in enumerate(body):
        r, w = reads_writes(ln)
        for x in r:
            if x[0] == "$":
                if x[1] >= nops_:
                    info.errors.append(f"line {i}: ${x[1]} is not an operand")
                    continue
                last_r[x[1]] = i
                if x[1] < ops.n_out and x[1] not in written_ops:
                    read_first.append(x[1])
            elif x[0] in "vsa" and x not in phys_seen_w:
                info.errors.append(
                    f"line {i}: reads {x[0]}{x[1]} before the block writes it ({ln.strip()!r})"
                )
        for x in w:
            if x[0] == "$":
                if x[1] >= nops_:
                    info.errors.append(f"line {i}: ${x[1]} is not an operand")
                elif x[1] >= ops.n_out:
                    info.errors.append(f"line {i}: writes input operand ${x[1]} ({ln.strip()!r})")
                else:
                    written_ops.add(x[1])
                    first_w.setdefault(x[1], i)
            elif x[0] in "vsa":
                phys_w.add(x)
                phys_seen_w.add(x)
    for o in sorted(set(read_first)):
        info.errors.append(f"output ${o} read before the block writes it")
    for o in range(ops.n_out):
        c = ops.cons[o]
        if o not in written_ops and _pinned_regs(c) is None:
            info.warnings.append(f"output ${o} is never written (its value is undefined)")
        cls = c.lstrip("=&")[:1]
        if "&" in c or o not in first_w:
            continue
        for k in range(ops.n_out, nops_):
            if ops.cons[k][:1] == cls and last_r.get(k, -1) > first_w[o]:
                info.errors.append(
                    f"output ${o} ({c}) is written (line {first_w[o]}) before input ${k} ({ops.cons[k]}) is "
                    f"last read (line {last_r[k]}): make it early-clobber ('=&{cls}')"
                )
                break
    reserved = {(k, i) for k, lo, hi in scratch for i in range(lo, hi + 1)}
    if scratch:
        for x in _sort_regs(phys_w - reserved):
            info.errors.append(f"writes {x[0]}{x[1]} outside the declared scratch ranges")
    clob = _sort_regs(phys_w | reserved)
    sp = tuple(specials) if specials is not None else _specials(body)
    info.clobbers, info.specials = tuple(clob), sp
    outs = [("$", o) for o in range(ops.n_out)]
    ins = [("$", k) for k in range(ops.n_out, nops_)]
    cons = list(ops.cons) + [f"~{{{k}{n}}}" for k, n in clob] + [f"~{{{s}}}" for s in sp]
    kinds = {}
    for k, c in enumerate(ops.cons):
        if c.isdigit() and ("$", int(c)) in kinds:  # tied to an earlier operand: same register kind
            kinds[("$", k)] = kinds[("$", int(c))]
        else:
            kinds[("$", k)] = (_pinned_regs(c) or [(c.lstrip("=&")[:1],)])[0][0]
    return _finish(
        info,
        body,
        outs,
        ins,
        cons,
        list(ops.types),
        drain_before,
        drain_after,
        pad_before,
        pad_after,
        ws,
        check_hazards,
        checks,
        kinds,
        strict,
    )


# ---------------------------------------------------------------------------------------------------------
# FlyDSL side
# ---------------------------------------------------------------------------------------------------------


def emit(block: AsmBlock, inputs: Sequence):
    """Emit ``block`` in the current FlyDSL kernel with raw MLIR ``inputs`` (in operand order); returns the
    result value (a struct, a single value, or None)."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm as _llvm

    rty = ir.Type.parse(block.result_type) if block.result_type else None
    return _llvm.inline_asm(rty, list(inputs), block.text, block.constraints, has_side_effects=True)


def extract(res, index: int, type_: str):
    """Field ``index`` (of MLIR type text ``type_``) of a block's struct result."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm as _llvm

    return _llvm.extractvalue(ir.Type.parse(type_), res, [index])
