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
  violations inside it (MFMA result -> VALU / memory read, VALU -> MFMA operand, VALU SGPR -> VMEM, ...);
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
    "hazards",
    "nops",
    "operand_block",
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
    lds_dma = mn.startswith("buffer_load") and re.search(r"\slds\b", line) is not None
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
    return mn.startswith("buffer_load") and re.search(r"\slds\b", line) is not None


# ---------------------------------------------------------------------------------------------------------
# wait states
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WaitStates:
    """Software wait-state rules for code LLVM cannot see, after LLVM's ``GCNHazardRecognizer`` for gfx940 /
    gfx950 (``checkMAIVALUHazards``): XDL (MFMA) result -> VALU / VMEM / LDS / accvgpr read or another MFMA's
    SrcA / B: ``passes + xdl_read`` (+ 1 on gfx950 unless 2 passes); VALU write -> MFMA operand:
    ``valu_mfma``; VALU SGPR write (``v_readfirstlane``, ``v_cmp_e64``) -> VMEM reading that SGPR:
    ``valu_sgpr_vmem``; VALU transcendental -> VALU read: ``trans``. Passes per MFMA from ``passes`` (first
    matching substring). These are LLVM's rules for the instruction pairs they cover (the f8f6f4 MFMA pass counts
    were measured against LLVM's output, see ``mfma_passes``; the bf16 / f16 entries follow the FLOP rates and
    were not re-measured), and a pair they do not cover is not checked."""

    xdl_read: int = 3
    gfx950: bool = True
    valu_mfma: int = 2
    valu_sgpr_vmem: int = 5
    trans: int = 1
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
        ("32x32", 16),
        ("16x16", 8),
        ("4x4", 2),
    )
    default_passes: int = 16

    def mfma_passes(self, mn: str, line: Optional[str] = None) -> int:
        """Passes of an MFMA. For the ``f8f6f4`` shapes the count depends on the operand formats, which the
        instruction's ``cbsz`` (A) and ``blgp`` (B) modifiers give (0 / 1 = fp8 / bf8, 2 / 3 = fp6 / bf6, 4 = fp4):
        when both operands are 6 or 4 bit the MFMA takes half the passes of the 8-bit case (4 instead of 8 for
        ``16x16x128``, 8 instead of 16 for ``32x32x64``: LLVM inserts 8 / 12 wait states, not 12 / 20). With
        ``line`` unset, the 8-bit (conservative) count is returned. A 6-bit A with an 8-bit B is counted as
        8-bit as well (LLVM gives one wait state fewer for ``16x16x128``)."""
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


def _consumer_reads(line, kinds=None):
    """[(register, category)] of a line's reads: 'mfma_ab', 'mfma_c', 'valu', 'vmem_v', 'vmem_s', 'ds_v',
    'other'."""
    mn, ops = _split(line)
    if mn is None:
        return []
    if _is_xdl(mn):
        out = [(x, "mfma_ab") for x in regs_in(" ".join(ops[1:3]))]
        if len(ops) > 3:
            out += [(x, "mfma_c") for x in regs_in(ops[3])]
        out += [(x, "mfma_ab") for x in regs_in(" ".join(ops[4:]))]  # scale VGPRs
        return out
    r, _ = reads_writes(line)
    out = []
    for x in r:
        if x[0] == "x":
            continue
        if _is_valu(mn):
            out.append((x, "valu"))
        elif _is_vmem(mn):
            out.append((x, "vmem_s" if _kind(x, kinds) == "s" else "vmem_v"))
        elif mn.startswith("ds_"):
            out.append((x, "ds_v"))
        else:
            out.append((x, "other"))
    return out


def _producer(line, ws: WaitStates):
    """(kind, written regs, passes) of a line: kind 'xdl', 'valu', 'trans' or None (not a hazard source)."""
    mn, _ = _split(line)
    if mn is None:
        return None, [], 0
    _, w = reads_writes(line)
    w = [x for x in w if x[0] != "x"]
    if _is_xdl(mn):
        return "xdl", w, ws.mfma_passes(mn, line)
    if _is_valu(mn):
        return ("trans" if _TRANS.match(mn) else "valu"), w, 0
    return None, w, 0


def _need(pkind, passes, kind, cat, same_tuple, ws: WaitStates):
    """Wait states a ``pkind`` producer of a register of ``kind`` ('v' / 's' / 'a') needs before a read of
    category ``cat``."""
    if pkind == "xdl":
        if cat == "mfma_c" and same_tuple:
            return 0  # dependent accumulation into the same tuple: interlocked
        if cat in ("mfma_ab", "mfma_c", "valu", "vmem_v", "ds_v"):
            return ws.xdl(passes)
        return 0
    if pkind in ("valu", "trans"):
        if cat in ("mfma_ab", "mfma_c") and kind in "va":
            return ws.valu_mfma
        if cat == "vmem_s" and kind == "s":
            return ws.valu_sgpr_vmem
        if pkind == "trans" and cat == "valu":
            return ws.trans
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


def hazards(lines: Sequence[str], ws: WaitStates = GFX950, kinds: Optional[dict] = None, limit: int = 50):
    """Wait-state violations inside a block (a register written and then read inside it): sorted
    ``[(consumer line, register, needed, got, producer line)]``, at most ``limit``. ``kinds`` maps ``('$', n)``
    operands to their register kind ('v' / 's' / 'a')."""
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
                    out.add((i, reg, need, n, j))
                    if len(out) >= limit:
                        return sorted(out)
    return sorted(out)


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
        info.hazards = hazards(lines, ws, kinds)
        for i, reg, need, got, j in info.hazards:
            info.errors.append(
                f"hazard: {lines[i].strip()!r} reads {reg} {got} wait states after {lines[j].strip()!r} "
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
    kinds = {("$", k): (_pinned_regs(c) or [(c.lstrip("=&")[:1],)])[0][0] for k, c in enumerate(ops.cons)}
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
