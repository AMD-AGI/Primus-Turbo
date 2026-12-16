#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

# isa_cmp.py <base.s> <new.s>: per kernel, instruction count and opcode-sequence diff of two
# isa_dump.sh outputs (operands dropped, so register renaming does not count).
import collections
import difflib
import re
import sys


def funcs(path):
    out, name = collections.OrderedDict(), None
    for line in open(path):
        m = re.match(r"^(\S+) <(.+)>:$", line) or re.match(r"^<(.+)>:$", line)
        if m:
            name = m.groups()[-1]
            out[name] = []
            continue
        s = line.strip()
        if name and s and not s.startswith(("/", "Disassembly")):
            out[name].append(s.split()[0])
    return out


a, b = funcs(sys.argv[1]), funcs(sys.argv[2])
for k in a:
    if k not in b:
        print("only in base:", k)
        continue
    x, y = a[k], b[k]
    if x == y:
        continue
    sm = difflib.SequenceMatcher(None, x, y, autojunk=False)
    ops = [(t, x[i1:i2], y[j1:j2]) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
    dx = collections.Counter(x) - collections.Counter(y)
    dy = collections.Counter(y) - collections.Counter(x)
    print(
        f"{k[:90]}: {len(x)} -> {len(y)} insts; removed {dict(dx)} added {dict(dy)}; {len(ops)} edit blocks"
    )
for k in b:
    if k not in a:
        print("only in new:", k)
