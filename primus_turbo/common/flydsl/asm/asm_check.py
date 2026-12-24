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

"""CPU interpreters for generated inline-asm blocks (hybrid kernels; see ``asm_block``).

A hybrid kernel's asm block is checked by *running its text* on CPU with symbolic data: every load knows
what it moves, every LDS cell and register knows what it holds, and the interpreter checks the pipeline
rules the GPU will not report -- an LDS read of data whose DMA has not retired, a DMA over data still being
read, an MFMA on a fragment still in flight, the wrong K step / scale byte / accumulator. The same
mechanics recur in every such checker (the MXFP6 GEMM checkers); :class:`Machine` holds them and a kernel's
checker adds only its data model:

* control flow: labels (``1:`` / ``1b``, named), ``s_cbranch_scc0/1``, ``s_branch``, ``s_cmp_*``,
  ``s_mov_b32`` / ``s_add_u32`` / ``s_sub_u32`` / ``s_cselect_b32`` on SGPR values (ints or ``(base, offset)``
  symbols) -- hardware loops run as written;
* counters: ``vmcnt`` / ``lgkmcnt`` queues retired in issue order by ``s_waitcnt`` (``issue_vm`` /
  ``issue_lg``; counter limits 63 / 15 checked), ``s_barrier`` intervals (``self.bar``);
* LDS cells with cross-wave rules (``lds_write`` / ``lds_read``): a read needs the writer retired in an
  *earlier* barrier interval (every wave waited, then all passed a barrier); a write needs every earlier
  reader retired in an earlier interval;
* registers: ``load_regs`` marks registers pending on a memory op, ``need_ready`` checks them;
* ``s_add_u32 m0, x, imm`` sets ``self.m0`` for the next LDS-DMA;
* everything else goes to ``op_<mnemonic>(ins)`` of the subclass; an unknown instruction is an error
  (the checker must understand the whole block).

Mutation helpers (``weaken_waits``, ``drop_line``, ``replace_line``) make the tests that show a checker is
not vacuous: each rule it claims must fire on a block that breaks it.

:func:`loads_in_flight_at_exit` / :func:`exit_drained` are a separate, data-model-free rule for any block, read
from its text alone: *no register-writing load (an LDS read, a scalar load, a global / buffer load into
registers) may still be in flight when the block exits*. LLVM cannot see memory traffic that opaque asm started,
so it takes the destination registers of such a load for dead at the block's end and hands them to the next
value it computes, which the late return then overwrites -- silently, and only under memory pressure.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, List, Optional, Sequence

__all__ = [
    "Ins",
    "Machine",
    "block_lines",
    "drop_line",
    "exit_drained",
    "loads_in_flight_at_exit",
    "replace_line",
    "weaken_waits",
]

_OP = re.compile(r"\$(\d+)")
_SPLIT = re.compile(r",(?![^\[]*\])")


def block_lines(text: str) -> List[str]:
    """Non-empty, stripped lines of a block (directives dropped: they do not execute)."""
    lines = [ln.strip() for ln in text.split("\n")]
    return [ln for ln in lines if ln and not (ln.startswith(".") and not ln.endswith(":"))]


class Ins:
    """One instruction: ``mn``, ``args`` (comma-separated, the last carries the modifiers), ``line``."""

    __slots__ = ("mn", "args", "line", "rest")

    def __init__(self, line: str):
        self.line = line
        self.mn, _, self.rest = line.partition(" ")
        self.args = [a.strip() for a in _SPLIT.split(self.rest)] if self.rest else []

    def op(self, i: int) -> int:
        """Operand index of ``$n`` argument ``i``."""
        return int(_OP.match(self.args[i].split()[0]).group(1))

    def vrange(self, i: int):
        """(lo, hi) of register argument ``i`` (``v[4:7]`` / ``v5`` / ``a[0:3]`` / ``acc5``)."""
        m = re.match(r"(?:acc|[vsa])(?:\[(\d+):(\d+)\]|(\d+))", self.args[i])
        lo = int(m.group(1) or m.group(3))
        return lo, int(m.group(2) or lo)

    def imm(self, name: str, default: int = 0) -> int:
        m = re.search(name + r":(\d+)", self.line)
        return int(m.group(1)) if m else default

    def has(self, flag: str) -> bool:
        return re.search(r"\s" + flag + r"\b", self.line) is not None


class Machine:
    """Symbolic executor of one block (one wave's instruction stream; model the other waves in the
    subclass's LDS / DMA handlers). Subclass, add ``op_<mnemonic>`` handlers, then ``run(lines)`` and
    ``check()``."""

    VM_MAX, LG_MAX = 63, 15
    MAX_STEPS = 1_000_000

    def __init__(self):
        self.errors: List[str] = []
        self.bar = 0  # barrier interval
        self.vm: list = []  # outstanding vector-memory ops (dicts), issue order
        self.lg: list = []  # outstanding LDS / SMEM ops
        self.s: dict = {}  # SGPR (operand index or name) -> int | (base, offset)
        self.scc = 0
        self.m0 = None
        self.lds: dict = {}  # cell -> dict(writer=rec, readers=[rec], **meta)
        self.regs: dict = {}  # register -> dict(op=rec, ready=bool, **meta)
        self.steps = 0

    # ---- reporting ----
    def err(self, msg: str):
        self.errors.append(f"[interval {self.bar}] {msg}")

    def check(self) -> List[str]:
        out = list(self.errors)
        if self.vm or self.lg:
            out.append(f"{len(self.vm)} vector-memory / {len(self.lg)} LDS ops still in flight at exit")
        return out

    # ---- counters ----
    def issue_vm(self, rec: Optional[dict] = None) -> dict:
        rec = rec if rec is not None else {}
        rec.setdefault("retired", None)
        self.vm.append(rec)
        return rec

    def issue_lg(self, rec: Optional[dict] = None) -> dict:
        rec = rec if rec is not None else {}
        rec.setdefault("retired", None)
        self.lg.append(rec)
        return rec

    def _retire(self, rec):
        rec["retired"] = self.bar
        for reg in rec.get("regs", ()):
            r = self.regs.get(reg)
            if r is not None and r["op"] is rec:
                r["ready"] = True

    def wait(self, vm: Optional[int], lg: Optional[int]):
        if vm is not None:
            if vm > self.VM_MAX:
                self.err(f"vmcnt({vm}) does not fit")
            while len(self.vm) > vm:
                self._retire(self.vm.pop(0))
        if lg is not None:
            if lg > self.LG_MAX:
                self.err(f"lgkmcnt({lg}) does not fit")
            while len(self.lg) > lg:
                self._retire(self.lg.pop(0))

    @staticmethod
    def retired_before(rec: dict, bar: int) -> bool:
        return rec.get("retired") is not None and rec["retired"] < bar

    # ---- LDS ----
    def lds_write(self, cell, rec: dict, what: str = "", **meta):
        """``rec`` (a DMA / ds_write) writes ``cell``: every reader of the old contents must have retired in
        an earlier barrier interval."""
        old = self.lds.get(cell)
        if old is not None:
            for rd in old["readers"]:
                if not self.retired_before(rd, self.bar):
                    self.err(
                        f"{what or 'write'} overwrites LDS {cell} ({old.get('what', '')}) still being read"
                    )
                    break
        self.lds[cell] = dict(writer=rec, readers=[], what=what, **meta)

    def lds_read(self, cell, rec: dict, what: str = ""):
        """``rec`` reads ``cell``: its writer must have retired in an earlier barrier interval. Returns the
        cell's record (None if never written)."""
        c = self.lds.get(cell)
        if c is None:
            self.err(f"{what or 'read'} of LDS {cell}: never written")
            return None
        if not self.retired_before(c["writer"], self.bar):
            self.err(
                f"{what or 'read'} of LDS {cell} ({c.get('what', '')}): DMA not retired in an earlier interval"
            )
        c["readers"].append(rec)
        return c

    # ---- registers ----
    def load_regs(self, regs: Iterable, rec: dict, **meta):
        rec.setdefault("regs", [])
        for reg in regs:
            rec["regs"].append(reg)
            self.regs[reg] = dict(op=rec, ready=False, **meta)

    def need_ready(self, regs: Iterable, what: str) -> list:
        """Records of ``regs`` (an error if one was never loaded or is still in flight)."""
        out = []
        for reg in regs:
            r = self.regs.get(reg)
            if r is None:
                self.err(f"{what}: register {reg} never loaded")
            elif not r["ready"]:
                self.err(f"{what} before its load retired (register {reg})")
            out.append(r)
        return out

    # ---- SGPR values ----
    def val(self, a: str):
        a = a.split()[0]
        if a.startswith("$"):
            return self.s.get(int(a[1:]))
        if re.fullmatch(r"s\d+", a):
            return self.s.get(a)
        return int(a, 0)

    def _sdst(self, a: str):
        a = a.split()[0]
        return int(a[1:]) if a.startswith("$") else a

    @staticmethod
    def _arith(x, y, sign):
        if isinstance(x, tuple):
            return (x[0], x[1] + sign * y)
        if isinstance(y, tuple):
            assert sign > 0
            return (y[0], y[1] + x)
        return x + sign * y

    # ---- execution ----
    def run(self, lines: Sequence[str]):
        lines = [ln for ln in lines if ln and not (ln.startswith(".") and not ln.endswith(":"))]
        labels: dict = {}
        for i, ln in enumerate(lines):
            if ln.endswith(":"):
                labels.setdefault(ln[:-1], []).append(i)
        pc = 0
        while pc < len(lines):
            self.steps += 1
            assert self.steps < self.MAX_STEPS, "runaway"
            ln = lines[pc]
            pc += 1
            if ln.endswith(":"):
                continue
            ins = Ins(ln)
            jump = self.step(ins)
            if jump is not None:
                m = re.fullmatch(r"(\d+)([bf])", jump)
                cands = labels.get(m.group(1) if m else jump, [])
                if m and m.group(2) == "b":
                    cands = [j for j in cands if j < pc - 1][-1:]
                elif m:
                    cands = [j for j in cands if j >= pc][:1]
                assert cands, f"no label {jump}"
                pc = cands[0]
        return self

    def step(self, ins: Ins) -> Optional[str]:
        """Execute one instruction; returns a branch target label or None."""
        mn, a = ins.mn, ins.args
        h = getattr(self, "op_" + mn, None)
        if h is not None:
            return h(ins)
        if mn == "s_waitcnt":
            vm = re.search(r"vmcnt\((\d+)\)", ins.rest)
            lg = re.search(r"lgkmcnt\((\d+)\)", ins.rest)
            self.wait(int(vm.group(1)) if vm else None, int(lg.group(1)) if lg else None)
        elif mn == "s_barrier":
            self.bar += 1
        elif mn in ("s_nop", "s_setprio", "v_nop"):
            pass
        elif mn in ("s_add_u32", "s_add_i32") and a[0] == "m0":
            self.m0 = (self.val_m0(a[1]), int(a[2], 0))
        elif mn == "s_mov_b32" and a[0] == "m0":
            self.m0 = (self.val_m0(a[1]), 0)
        elif mn == "s_mov_b32":
            self.s[self._sdst(a[0])] = self.val(a[1])
        elif mn in ("s_add_u32", "s_add_i32", "s_sub_u32", "s_sub_i32"):
            sign = 1 if mn.startswith("s_add") else -1
            self.s[self._sdst(a[0])] = self._arith(self.val(a[1]), self.val(a[2]), sign)
        elif mn.startswith("s_cmp_"):
            x, y = self.val(a[0]), self.val(a[1])
            rel = mn.split("_")[2]
            self.scc = int(
                {"lg": x != y, "eq": x == y, "ge": x >= y, "gt": x > y, "le": x <= y, "lt": x < y}[rel]
            )
        elif mn == "s_cselect_b32":
            self.s[self._sdst(a[0])] = self.val(a[1]) if self.scc else self.val(a[2])
        elif mn == "s_cbranch_scc1":
            return a[0] if self.scc else None
        elif mn == "s_cbranch_scc0":
            return a[0] if not self.scc else None
        elif mn == "s_branch":
            return a[0]
        else:
            raise AssertionError(f"interpreter does not know: {ins.line}")
        return None

    def val_m0(self, a: str):
        """What ``s_add_u32 m0, a, imm`` records as M0's base: the operand index for ``$n``, else the value."""
        a = a.split()[0]
        return int(a[1:]) if a.startswith("$") else self.val(a)


# ---- mutations ------------------------------------------------------------------------------------------


def weaken_waits(lines: Sequence[str], counter: str, delta: int, skip: int = 0, after: Optional[str] = None):
    """Raise every ``counter`` (``vmcnt`` / ``lgkmcnt``) wait by ``delta``, except the first ``skip`` and
    any before the first line equal to ``after`` (e.g. ``"s_barrier"``: keep the prologue)."""
    out, seen, armed = [], 0, after is None
    for ln in lines:
        if not armed and ln == after:
            armed = True
        mm = re.search(counter + r"\((\d+)\)", ln)
        if armed and mm and ln.startswith("s_waitcnt"):
            seen += 1
            if seen > skip:
                ln = ln.replace(mm.group(0), f"{counter}({int(mm.group(1)) + delta})")
        out.append(ln)
    return out


def drop_line(lines: Sequence[str], pred: Callable[[str], bool], nth: int = 0):
    """``lines`` without the ``nth`` line matching ``pred``."""
    idx = [i for i, ln in enumerate(lines) if pred(ln)]
    assert len(idx) > nth, "no such line"
    i = idx[nth]
    return list(lines[:i]) + list(lines[i + 1 :])


def replace_line(lines: Sequence[str], pred: Callable[[str], bool], fn: Callable[[str], str], nth: int = 0):
    """``lines`` with ``fn`` applied to the ``nth`` line matching ``pred`` (``nth=None``: every one)."""
    idx = [i for i, ln in enumerate(lines) if pred(ln)]
    pick = set(idx) if nth is None else {idx[nth]}
    return [fn(ln) if i in pick else ln for i, ln in enumerate(lines)]


# ---- exit drain ---------------------------------------------------------------------------------------------

_QUEUE_CAP = 96  # queues longer than this fold their oldest entries together (a wait retires from the oldest)
_WAIT_FIELDS = (("vmcnt", re.compile(r"\bvmcnt\((\d+)\)")), ("lgkmcnt", re.compile(r"\blgkmcnt\((\d+)\)")))
_REG_LDS = ("ds_read", "ds_load", "ds_bpermute", "ds_permute", "ds_swizzle", "ds_consume", "ds_append")


def _memory_op(mn: str, line: str):
    """``(counters, writes_registers, is_smem)`` of a memory instruction, or ``None``.

    ``counters`` lists the counters the op occupies (``flat_*`` uses both). An op that writes LDS (the ``... lds``
    DMA forms) or memory does not write registers."""
    if mn.startswith("ds_"):
        reg = mn.startswith(_REG_LDS) or "_rtn" in mn
        return ("lgkmcnt",), reg, False
    if mn.startswith(("s_load", "s_buffer_load", "s_scratch_load", "s_memtime", "s_memrealtime")):
        return ("lgkmcnt",), True, True
    if mn.startswith(("s_store", "s_buffer_store", "s_dcache", "s_atc")):
        return ("lgkmcnt",), False, True
    if mn.startswith(("buffer_", "global_", "scratch_", "flat_")):
        dma = re.search(r"\slds\b", line) is not None or "_lds" in mn
        if mn.startswith(("buffer_load", "global_load", "scratch_load", "flat_load")):
            reg = not dma
        elif "atomic" in mn:  # returns the old value with glc / sc0 (or the _rtn forms)
            reg = re.search(r"\s(glc|sc0)\b", line) is not None or "_rtn" in mn
        else:
            reg = False  # stores, cache-control ops
        return (("vmcnt", "lgkmcnt") if mn.startswith("flat_") else ("vmcnt",)), reg, False
    return None


def _decode_waitcnt(rest: str):
    """``{counter: n}`` of an ``s_waitcnt`` operand: named fields, or the gfx9 immediate encoding."""
    out = {}
    for name, rx in _WAIT_FIELDS:
        m = rx.search(rest)
        if m:
            out[name] = int(m.group(1))
    if not out and re.fullmatch(r"\s*(0x[0-9a-fA-F]+|\d+)\s*", rest):
        v = int(rest, 0)
        out = {"vmcnt": (v & 0xF) | ((v >> 14) & 0x3) << 4, "lgkmcnt": (v >> 8) & 0xF}
    return out


def _fold(q, n):
    """Queue ``q`` (oldest first, ``(writes_registers, is_smem, line_no)`` entries) kept to ``n`` entries."""
    if len(q) <= n:
        return q
    k = len(q) - n + 1
    head = q[:k]
    reg = [e for e in head if e[0]]
    return [(bool(reg), any(e[1] for e in head), (reg or head)[-1][2])] + q[k:]


def _join(a, b):
    """The worse of two queues at a join point: aligned by their newest entries, flags or-ed."""
    if a is None:
        return b
    if len(a) < len(b):
        a, b = b, a
    pad = len(a) - len(b)
    out = list(a[:pad])
    for x, y in zip(a[pad:], b):
        reg = x[0] or y[0]
        out.append((reg, x[1] or y[1], x[2] if x[0] else (y[2] if y[0] else x[2])))
    return out


def loads_in_flight_at_exit(lines: Sequence[str]) -> dict:
    """Register-writing loads a block can leave in flight when it exits: ``{counter: [line numbers]}``.

    The numbers index ``lines`` (0-based) and name the load instructions; a counter with no entry is clean.
    Forward dataflow over the block's control flow, loops included: each of ``vmcnt`` and ``lgkmcnt`` is a
    queue of the ops issued on it, retired from the oldest by ``s_waitcnt <counter>(N)`` until ``N`` are
    left (a queue that holds a scalar-memory load cannot be trusted to retire in order, so a wait above 0
    retires nothing from it). Where paths join the longer queue and the union of the flags win. Exits are
    falling off the end of ``lines`` and a branch to a label outside them; ``s_endpgm`` is not an exit (the
    wave is gone). A load that writes LDS (``buffer_load ... lds``) or memory is not a register-writing load.
    """
    from primus_turbo.common.flydsl.asm.asm_block import _labels, _split, _target

    lines = list(lines)
    names = _labels(lines)
    state: List[Optional[dict]] = [None] * (len(lines) + 1)  # the queues entering line i (the last: the exit)

    def merge(i, st):
        old = state[i]
        new = st if old is None else {c: _join(old[c], st[c]) for c in st}
        if old is None or any(new[c] != old[c] for c in new):
            state[i] = new
            return True
        return False

    merge(0, {"vmcnt": [], "lgkmcnt": []})
    work = [0]
    while work:
        i = work.pop()
        if i >= len(lines):
            continue
        st = {c: list(q) for c, q in state[i].items()}
        mn, ops = _split(lines[i])
        succ = [i + 1]
        if mn is not None:
            if mn == "s_waitcnt":
                for c, n in _decode_waitcnt(
                    lines[i].split(None, 1)[1] if " " in lines[i].strip() else ""
                ).items():
                    q = st[c]
                    if q and any(e[1] for e in q) and n > 0:
                        continue
                    del q[: max(len(q) - n, 0)]
            elif mn.startswith(("s_branch", "s_cbranch")):
                t = _target(names, i, ops[0]) if ops else None
                tgt = len(lines) if t is None else t
                succ = ([] if mn.startswith("s_branch") else [i + 1]) + [tgt]
            elif mn == "s_endpgm":
                succ = []
            else:
                op = _memory_op(mn, lines[i])
                if op is not None:
                    for c in op[0]:
                        st[c] = _fold(st[c] + [(op[1], op[2], i)], _QUEUE_CAP)
        for j in succ:
            if merge(j, st):
                work.append(j)
    out = {}
    for c, q in (state[len(lines)] or {}).items():
        regs = sorted({e[2] for e in q if e[0]})
        if regs:
            out[c] = regs
    return out


def exit_drained(block, info) -> List[str]:
    """A ``checks=`` hook for ``operand_block``: one error per counter that can leave a
    register-writing load in flight at the block's exit (see :func:`loads_in_flight_at_exit`)."""
    lines = info.lines
    what = {"lgkmcnt": "LDS / scalar loads", "vmcnt": "global / buffer loads"}
    return [
        f"the block can exit with {len(ix)} register-writing {what[c]} in flight (e.g. {lines[ix[-1]].strip()!r}): "
        f"end it with s_waitcnt {c}(0), LLVM reuses their destination registers"
        for c, ix in loads_in_flight_at_exit(lines).items()
    ]
