"""Scheme 4 sign XOR after the LDS read in the grouped MXFP8 GEMMs (TTGIR + LLVM IR stage hooks).

With the Scheme 4 K-block sign XORed into an operand right after its global load (NB_XPOST=0), Triton's pipeliner can
no longer stream that operand straight into LDS (`ttg.async_copy_global_to_local`): it takes a register round trip
(`tt.load` -> XOR -> `ttg.local_store`), which costs about 20% (persistent) / 50% (variable-K wgrad) against plain.
With NB_XPOST=1 the kernels leave the operands unsigned, so both are async-copied to LDS exactly as in the plain
kernels, and this hook inserts the XOR on one dot-operand fragment right after its `ttg.local_load`, with the sign of
the K-block that dot consumes:

    in the pipelined K-loop (scf.for %iv = 0 to %ub): block %iv      -> bit ((%iv & 1) ^ s0)
    the j-th peeled iteration after the loop:          block max(%ub, 0) + j  -> bit (((max(%ub, 0) + j) & 1) ^ s0)

(the loop computes block %iv while it loads the next stages; %ub = loop_k - stages + 1, negative when loop_k < stages - 1:
the loop then runs no iteration and the peeled iterations start at block 0). s0, the sign of the tile's
K-block 0: persistent = %nb_sg; variable-K wgrad = %nb_sg ^ ((m_start // 128) & 1) (its K-blocks are global 128-blocks
of the group's padded token axis, the load-site form ((nb_blk0 + ki) & 1) ^ sigma). The fragment: persistent A
(NUMBUG_S4_XPOST=b: B), variable-K the LHS tile (NUMBUG_S4_XPOST_VK=b: RHS); a sign shared by a whole 128-K block
commutes between the operands (the WMMA sees the same products), so every choice is bit-identical to the load-site
XOR. The hook only rewrites a compile that defines %nb_sg (Scheme 4) and has no i8 XOR on an operand tile (the
NB_XPOST=1 form); it raises if the structure is not the expected one (exactly one K-loop read, 1-3 peeled reads, each
feeding one tt.dot_scaled, K tile 128), so an unsigned operand can never pass silently. The pipeline depth is derived
from the IR, not from a configured num_stages: P peeled reads require %ub = loop_k - P and peeled dot j under
`scf.if (loop_k >= j + 1)` (_check_pipeline); any other pipeliner output (num_stages / autotune change, Triton upgrade)
refuses to compile.

LLVM IR stage (transform_llir): Triton lowers that XOR element-wise; after O3 the SLP vectorizer leaves it as
`xor <4 x i8>` on 4-byte pieces of each 16-byte LDS read, re-concatenated byte-wise into the <64 x i8> WMMA operand,
which the backend legalizes into 16-bit SWAR (v_xor_b16 / v_lshlrev_b16 / v_bitop3_b16, ~2.7x the plain instruction
count). The LLIR hook rebuilds every such WMMA operand (`bitcast <64 x i8> %v to <16 x i32>` whose 64 bytes are four
whole 16-byte LDS reads XORed with one splat byte m) as the plain kernel builds it (concatenation of the four reads)
followed by one `xor <16 x i32>` with m * 0x01010101 (16 v_xor_b32 per operand, the same bits). The old chain is left
dead (removed by instruction selection); any masked operand of another shape raises.
"""
import os
import re
import tempfile

XPOST_STATS = {"kernels": 0, "sites": 0}
# Kernel name of the NB_XPOST=1 launch in flight (scheme2.fused_kernel_args sets it, scheme2.launch_hit and the grouped
# launchers' finally clear it; scheme2.XPOST_EXPECT is this list). A TTGIR compile of that kernel that this hook leaves
# unchanged (no %nb_sg, an i8 XOR still at the load, a renamed value) would run with an unsigned operand: _hook raises.
EXPECT = [None]
# NUMBUG_S4_XPOST=b: the sign goes on the B fragment instead (A (-B) has the same products as (-A) B, and B has half the
# A operand registers per warp here); 1 / a: on A
OP = 1 if os.environ.get("NUMBUG_S4_XPOST", "1").lower() == "b" else 0
_KNAME = "_grouped_mxfp8_persistent_gemm_kernel"
_VKNAME = "_grouped_mxfp8_variable_k_gemm_kernel"
# variable-K wgrad (NUMBUG_S4_XPOST_VK=a|b, default a: the K-block sign on the LHS tile; b (RHS) is as fast within noise
# and needs 14 more VGPRs)
OP_VK = 1 if os.environ.get("NUMBUG_S4_XPOST_VK", "a").lower() == "b" else 0
_LLF = (r"^(\s*)(%[\w#]+) = ttg\.local_load .* -> tensor<(\d+)x(\d+)x(f8E4M3FN|f8E5M2), "
        r"(#ttg\.dot_op<\{{opIdx = {op}, parent = #[\w]+, kWidth = \d+\}}>)>")
_FOR = re.compile(r"^(\s*)%[\w#:]+ = scf\.for (%[\w]+) = %c0_i32 to (%[\w]+) step %c1_i32 iter_args")
_SG = re.compile(r"^\s*(%nb_sg(?:_\d+)?) = arith\.andi .* : i32")
_MSTART = re.compile(r"^\s*(%m_start_\d+) = tt\.load %m_start : !tt\.ptr<i64>")
_CI32 = re.compile(r"^%c(-?\d+)_i32(?:_\d+)?$")  # the MLIR printer's name of an i32 arith.constant


def _indent(s):
    return len(s) - len(s.lstrip())


def _i32_const(lines, name):
    """value of the i32 constant %name (None if it is not one)"""
    m = _CI32.match(name)
    if m:
        return int(m.group(1))
    pat = re.compile(r"^\s*" + re.escape(name) + r" = arith\.constant (-?\d+) : i32\b")
    v = [int(x.group(1)) for x in map(pat.match, lines) if x]
    return v[0] if len(v) == 1 else None


def _region_op(lines, q):
    """index of the op whose region holds line q: the first non-blank line above it with a smaller indentation (a
    `} else {` there means q is in an else region)"""
    ind = _indent(lines[q])
    return next((r for r in range(q - 1, -1, -1) if lines[r].strip() and _indent(lines[r]) < ind), None)


def _block_def(lines, q, name):
    """right-hand side of the definition of %name among the ops above line q in q's own block, else None"""
    ind = _indent(lines[q])
    pat = re.compile(r"^\s*" + re.escape(name) + r" = (.*)$")
    for r in range(q - 1, -1, -1):
        if not lines[r].strip() or _indent(lines[r]) > ind:
            continue  # blank, or inside a nested region of an earlier op
        if _indent(lines[r]) < ind:
            return None  # start of the block
        m = pat.match(lines[r])
        if m:
            return m.group(1)
    return None


def _check_pipeline(lines, h, iv, ub, uses):
    """Fail closed unless the software pipeline has the shape the K-block formula assumes, derived from this IR (not
    from a configured num_stages): uses = [in-loop dot, peeled dot 0, .., peeled dot P-1] (line indices).
      - %ub = arith.subi %X, P (P = the number of peeled reads), defined in the block of the K-loop;
      - the in-loop dot sits directly in the K-loop body (%iv = 0 .. %ub step 1: blocks 0 .. ub - 1, nothing if ub <= 0);
      - peeled dot j sits in the then region of `scf.if %g` with %g = arith.cmpi sge, %X, j + 1 (it runs iff block j
        exists).
    Then peeled dot j computes block max(ub, 0) + j: loop_k = X >= P -> the loop ran ub = X - P iterations and the
    peeled dots finish blocks X - P .. X - 1; X < P -> the loop ran none and peeled dot j < X computes block j."""
    P = len(uses) - 1
    d = _block_def(lines, h, ub)
    m = re.match(r"arith\.subi (%[\w#]+), (%[\w#]+) : i32\b", d or "")
    if not m or _i32_const(lines, m.group(2)) != P:
        raise RuntimeError(f"nb_xpost: K-loop bound {ub} = {d!r}, want arith.subi loop_k, {P} for {P} peeled reads "
                           "(pipeliner output changed: refusing to compile)")
    X = m.group(1)
    if _region_op(lines, uses[0]) != h:
        raise RuntimeError("nb_xpost: the K-loop dot is not directly in the K-loop body (refusing to compile)")
    for j, q in enumerate(uses[1:]):
        r = _region_op(lines, q)
        mi = re.match(r"^\s*%[\w#:]+ = scf\.if (%[\w#]+) ", lines[r]) if r is not None else None
        g = _block_def(lines, r, mi.group(1)) if mi else None
        mg = re.match(r"arith\.cmpi sge, (%[\w#]+), (%[\w#]+) : i32\b", g or "")
        if not mg or mg.group(1) != X or _i32_const(lines, mg.group(2)) != j + 1:
            raise RuntimeError(f"nb_xpost: peeled dot {j} is not guarded by scf.if (loop_k >= {j + 1}) "
                               f"(guard {g!r}; pipeliner output changed: refusing to compile)")


def transform_text(t: str) -> str:
    """The TTGIR text with the K-block sign XOR after each LDS read of the signed operand (module docstring);
    unchanged if not an NB_XPOST compile of one of the two grouped kernels."""
    vk = f"@{_VKNAME}(" in t
    if not (vk or f"@{_KNAME}(" in t) or "%nb_sg" not in t:
        return t
    lines = t.split("\n")
    if any(re.search(r"arith\.xori .* : tensor<\d+x\d+xi8", l) for l in lines):
        return t  # NB_XPOST=0: the XOR already sits at the load
    op = OP_VK if vk else OP
    LL = re.compile(_LLF.format(op=op))
    sg = [(i, m.group(1)) for i, m in ((i, _SG.match(l)) for i, l in enumerate(lines)) if m]
    lls = [(i, m) for i, m in ((i, LL.match(l)) for i, l in enumerate(lines)) if m]
    if len(sg) != 1 or not 2 <= len(lls) <= 4:
        raise RuntimeError(f"nb_xpost: unexpected TTGIR ({len(sg)} nb_sg, {len(lls)} opIdx {op} local_load)")
    i_sg, nb_sg = sg[0]
    i0 = lls[0][0]
    # the K-loop holding the first read: the closest scf.for above it, and its closing brace
    h = next((j for j in range(i0, -1, -1) if _FOR.match(lines[j])), None)
    if h is None:
        raise RuntimeError("nb_xpost: no K-loop above the first LDS read")
    fm = _FOR.match(lines[h])
    ind, iv, ub = fm.group(1), fm.group(2), fm.group(3)
    close = next((j for j in range(h + 1, len(lines)) if lines[j].startswith(ind + "}")), None)
    inside = [x for x in lls if close is not None and h < x[0] < close]
    after = [x for x in lls if close is not None and x[0] > close]
    if close is None or len(inside) != 1 or len(after) != len(lls) - 1 or not after:
        raise RuntimeError(f"nb_xpost: reads not (1 in the K-loop, rest after it): loop {h}-{close}, "
                           f"reads {[x[0] for x in lls]}")
    if not i_sg < h:
        raise RuntimeError("nb_xpost: %nb_sg not defined before the K-loop")
    bk = {int(m.group(4 if op == 0 else 3)) for _, m in lls}
    if bk != {128}:
        raise RuntimeError(f"nb_xpost: K tile {bk} != 128")
    sgv = "%nbv_sg" if vk else nb_sg  # the sign of K-block 0 of the tile (variable-K: defined below)
    out = list(lines)
    # K-block of each read: the pipelined loop computes block iv; the j-th peeled read after it is block
    # max(ub, 0) + j (ub < 0 when loop_k < stages - 1, e.g. a 1-block group in the 3-stage variable-K kernel)
    sites = [(inside[0][0], inside[0][1], iv, 0)] + [(i, m, ub, j) for j, (i, m) in enumerate(after)]
    lhs = r"%[\w#]+ scale %[\w#]+, " if op else ""  # B: the second operand of tt.dot_scaled
    uses = []
    for i, m, _, _ in sites:
        pat = re.compile(r"(tt\.dot_scaled " + lhs + ")" + re.escape(m.group(2)) + " scale")
        use = [q for q in range(i + 1, len(lines)) if pat.search(lines[q])]
        if len(use) != 1:
            raise RuntimeError(f"nb_xpost: {m.group(2)} feeds {len(use)} tt.dot_scaled (want 1)")
        uses.append(use[0])
    _check_pipeline(lines, h, iv, ub, uses)
    # insert from the bottom so earlier indices stay valid
    for k, (i, m, src, j) in reversed(list(enumerate(sites))):
        sp, ll, R, C, f8, enc = m.groups()
        n = f"%nbx{k}"
        ti, tf = f"tensor<{R}x{C}xi8, {enc}>", f"tensor<{R}x{C}x{f8}, {enc}>"
        ins = [f"{sp}{n}_c1 = arith.constant 1 : i32"]
        if src == ub:  # peeled: block max(ub, 0) + j
            ins += [f"{sp}{n}_c0 = arith.constant 0 : i32", f"{sp}{n}_mx = arith.maxsi {src}, {n}_c0 : i32"]
            src = f"{n}_mx"
            if j:
                ins += [f"{sp}{n}_cj = arith.constant {j} : i32", f"{sp}{n}_u = arith.addi {src}, {n}_cj : i32"]
                src = f"{n}_u"
        ins += [
            f"{sp}{n}_k = arith.andi {src}, {n}_c1 : i32",
            f"{sp}{n}_s = arith.xori {n}_k, {sgv} : i32",
            f"{sp}{n}_t = arith.trunci {n}_s : i32 to i8",
            f"{sp}{n}_c7 = arith.constant 7 : i8",
            f"{sp}{n}_m = arith.shli {n}_t, {n}_c7 : i8",
            f"{sp}{n}_v = tt.splat {n}_m : i8 -> {ti}",
            f"{sp}{n}_a = tt.bitcast {ll} : {tf} -> {ti}",
            f"{sp}{n}_x = arith.xori {n}_a, {n}_v : {ti}",
            f"{sp}{n}_r = tt.bitcast {n}_x : {ti} -> {tf}",
        ]
        pat = re.compile(r"(tt\.dot_scaled " + lhs + ")" + re.escape(ll) + " scale")
        use = [q for q in range(i + 1, len(out)) if pat.search(out[q])]
        if len(use) != 1:
            raise RuntimeError(f"nb_xpost: {ll} feeds {len(use)} tt.dot_scaled (want 1)")
        out[use[0]] = pat.sub(lambda mm: f"{mm.group(1)}{n}_r scale", out[use[0]], count=1)
        out[i + 1:i + 1] = ins
    # variable-K: the K-blocks are global 128-blocks of the group's padded token axis -> K-block 0 has the sign
    # sigma ^ (m_start // 128 & 1) (the load-site form ((nb_blk0 + ki) & 1) ^ sigma); persistent: sigma
    sp = re.match(r"^(\s*)", lines[i_sg]).group(1)
    if vk:
        ms = [m.group(1) for m in map(_MSTART.match, lines[:i_sg]) if m]
        if len(ms) != 1:
            raise RuntimeError(f"nb_xpost: variable-K: {len(ms)} m_start loads before %nb_sg (want 1)")
        pre = [f"{sp}%nbv_c128 = arith.constant 128 : i64",
               f"{sp}%nbv_b = arith.divsi {ms[0]}, %nbv_c128 : i64",
               f"{sp}%nbv_t = arith.trunci %nbv_b : i64 to i32",
               f"{sp}%nbv_c1 = arith.constant 1 : i32",
               f"{sp}%nbv_p = arith.andi %nbv_t, %nbv_c1 : i32",
               f"{sp}%nbv_sg = arith.xori %nbv_p, {nb_sg} : i32"]
        out[i_sg + 1:i_sg + 1] = pre
    XPOST_STATS["sites"] += len(sites)
    XPOST_STATS["kernels"] += 1
    return "\n".join(out)


_NM = r"%[-\w.$]+"
_L_SHUF = re.compile(rf"^(\s*)({_NM}) = shufflevector <(\d+) x i8> ({_NM}|poison|undef), <\d+ x i8> ({_NM}|poison|undef), "
                     rf"<(\d+) x i32> (zeroinitializer|poison|undef|<[^>]*>)")
_L_LOAD = re.compile(rf"^\s*({_NM}) = load <16 x i8>, ptr addrspace\(3\) ")
_L_XOR = re.compile(rf"^\s*({_NM}) = xor <(\d+) x i8> ({_NM}), ({_NM})")
_L_INS = re.compile(rf"^\s*({_NM}) = insertelement <(\d+) x i8> (?:poison|undef), i8 ({_NM}), i(?:32|64) 0\b")
_L_ROOT = re.compile(rf"^(\s*)({_NM}) = bitcast <64 x i8> ({_NM}) to <16 x i32>(.*)$")
_L_DEF = re.compile(rf"^\s*({_NM}) = ")
LLIR_STATS = {"kernels": 0, "operands": 0}


def _nbn(v):
    return "%nbxp." + v[1:].strip('"') + "."


def _mask(txt, n):
    if txt == "zeroinitializer":
        return [0] * n
    if txt in ("poison", "undef"):
        return [None] * n
    return [None if e.strip() in ("i32 poison", "i32 undef") else int(e.split()[1]) for e in txt[1:-1].split(",")]


def transform_llir(t: str) -> str:
    """The LLVM IR text with every XOR-masked A operand rebuilt as concat(4 LDS reads) ^ splat32 (module docstring);
    unchanged if the module has no such operand."""
    if (f"@{_KNAME}(" not in t and f"@{_VKNAME}(" not in t) or " xor <" not in t:
        return t
    lines = t.split("\n")
    prov = {}  # <N x i8> value -> per byte (leaf value, byte, xor byte m or None) / None (poison)
    loads, splat, roots = set(), {}, []
    for i, l in enumerate(lines):
        m = _L_LOAD.match(l)
        if m:
            loads.add(m.group(1))
            prov[m.group(1)] = [(m.group(1), k, None) for k in range(16)]
            continue
        m = _L_INS.match(l)
        if m:
            splat[m.group(1)] = ("ins", m.group(3))
            continue
        m = _L_SHUF.match(l)
        if m:
            _, nm, n, a, b, w, mk = m.groups()
            n, w = int(n), int(w)
            if a in splat and splat[a][0] == "ins" and b in ("poison", "undef") and mk == "zeroinitializer":
                splat[nm] = ("splat", splat[a][1])
            pa = prov.get(a) or ([None] * n if a in ("poison", "undef") else [(a, k, None) for k in range(n)])
            pb = prov.get(b) or ([None] * n if b in ("poison", "undef") else [(b, k, None) for k in range(n)])
            prov[nm] = [None if k is None else (pa[k] if k < n else pb[k - n]) for k in _mask(mk, w)]
            continue
        m = _L_XOR.match(l)
        if m:
            nm, n, a, b = m.group(1), int(m.group(2)), m.group(3), m.group(4)
            if b not in splat and a in splat:
                a, b = b, a
            if b in splat and splat[b][0] == "splat" and a in prov:
                sm = splat[b][1]
                prov[nm] = [None if e is None else ((e[0], e[1], sm) if e[2] is None else ("?", 0, "?"))
                            for e in prov[a]]
            continue
        m = _L_ROOT.match(l)
        if m and m.group(3) in prov and any(e is not None and e[2] is not None for e in prov[m.group(3)]):
            roots.append((i, m))
    if not roots:
        return t
    defs = {}
    for i, l in enumerate(lines):
        m = _L_DEF.match(l)
        if m:
            defs.setdefault(m.group(1), i)
    ins_after = {}  # line index -> lines to insert after it
    masks = {}
    for i, m in roots:
        sp, r, v, tail = m.groups()
        p = prov[v]
        ms = {e[2] for e in p if e is not None}
        runs = [p[16 * j:16 * j + 16] for j in range(4)]
        ok = len(ms) == 1 and None not in ms and "?" not in ms and all(
            all(e is not None and e[0] == run[0][0] and e[1] == k for k, e in enumerate(run)) and run[0][0] in loads
            for run in runs)
        if not ok:
            raise RuntimeError(f"nb_xpost llir: XOR-masked WMMA operand {r} of unexpected shape")
        sm = ms.pop()
        if sm not in masks:
            if sm not in defs:
                raise RuntimeError(f"nb_xpost llir: sign byte {sm} not defined in the module")
            q = _nbn(sm)  # LLVM local names may not start with a digit: %nbxp.<name>.<suffix>
            ins_after.setdefault(defs[sm], []).extend([
                f"  {q}z = zext i8 {sm} to i32",
                f"  {q}w = mul i32 {q}z, 16843009",
                f"  {q}i = insertelement <16 x i32> poison, i32 {q}w, i64 0",
                f"  {q}v = shufflevector <16 x i32> {q}i, <16 x i32> poison, <16 x i32> zeroinitializer"])
            masks[sm] = f"{q}v"
        L = [run[0][0] for run in runs]
        q = _nbn(r)
        pz = lambda k: ", ".join(["i32 poison"] * k)  # noqa: E731
        rg = lambda a, b: ", ".join(f"i32 {k}" for k in range(a, b))  # noqa: E731
        lines[i] = "\n".join([
            f"{sp}{q}0 = shufflevector <16 x i8> {L[0]}, <16 x i8> {L[1]}, <64 x i32> <{rg(0, 32)}, {pz(32)}>",
            f"{sp}{q}1 = shufflevector <16 x i8> {L[2]}, <16 x i8> poison, <64 x i32> <{rg(0, 16)}, {pz(48)}>",
            f"{sp}{q}2 = shufflevector <64 x i8> {q}0, <64 x i8> {q}1, <64 x i32> <{rg(0, 32)}, {rg(64, 80)}, {pz(16)}>",
            f"{sp}{q}3 = shufflevector <16 x i8> {L[3]}, <16 x i8> poison, <64 x i32> <{rg(0, 16)}, {pz(48)}>",
            f"{sp}{q}4 = shufflevector <64 x i8> {q}2, <64 x i8> {q}3, <64 x i32> <{rg(0, 48)}, {rg(64, 80)}>",
            f"{sp}{q}5 = bitcast <64 x i8> {q}4 to <16 x i32>",
            f"{sp}{r} = xor <16 x i32> {q}5, {masks[sm]}{tail}"])
    for j in sorted(ins_after, reverse=True):
        lines[j + 1:j + 1] = ins_after[j]
    LLIR_STATS["kernels"] += 1
    LLIR_STATS["operands"] += len(roots)
    kn = _VKNAME if f"@{_VKNAME}(" in t else _KNAME
    print(f"[numbug] nb_xpost llir: {kn}: {len(roots)} operands XORed as <16 x i32> ({len(masks)} sign bytes)", flush=True)
    return "\n".join(lines)


def _hook(mod):
    t = mod.str()
    t2 = transform_text(t)
    if t2 is t:
        exp = EXPECT[0]
        if exp is not None and f"@{exp}(" in t:
            raise RuntimeError(f"nb_xpost: NB_XPOST=1 compile of {exp} was not rewritten (no %nb_sg, or the operand "
                               "XOR is still at the global load); its operand would stay unsigned: refusing to compile")
        return mod
    from triton._C.libtriton import ir

    fd, path = tempfile.mkstemp(suffix=".ttgir", prefix="nb_xpost_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(t2)
        new = ir.parse_mlir_module(path, mod.context)
    finally:
        os.unlink(path)
    new.context = mod.context
    if not new.verify():
        raise RuntimeError("nb_xpost: rewritten TTGIR does not verify")
    vk = f"@{_VKNAME}(" in t
    print(f"[numbug] nb_xpost: {_VKNAME if vk else _KNAME}: sign XOR on the {'B' if (OP_VK if vk else OP) else 'A'} "
          f"fragment after the LDS read ({len(re.findall(r'%nbx[0-9]+_r = ', t2))} sites)", flush=True)
    return new


def install():
    from primus_turbo import triton_stage_hooks

    triton_stage_hooks.register_ttgir(f"nb_xpost_v3_{'b' if OP else 'a'}{'b' if OP_VK else 'a'}", _hook)
    triton_stage_hooks.register_llir("nb_xpost_llir_v1", transform_llir)  # sorted before the i8 XOR -> i32 hook
