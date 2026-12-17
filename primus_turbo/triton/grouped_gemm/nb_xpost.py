"""Scheme 4 sign XOR after the LDS read in the grouped MXFP8 persistent GEMM (TTGIR stage hook).

With the Scheme 4 sign XOR applied right after the global load of A (NB_XPOST=0), Triton's pipeliner can no longer
stream A straight into LDS (`ttg.async_copy_global_to_local`): A takes a register round trip (`tt.load` -> XOR ->
`ttg.local_store`), which costs about 20% against plain. With NB_XPOST=1 the kernel leaves A unsigned, so A is
async-copied to LDS exactly as in the plain kernel, and this hook inserts the XOR on A's dot-operand fragment right
after its `ttg.local_load`, with the sign of the K-block that dot consumes:

    in the pipelined K-loop (scf.for %iv = 0 to %ub): block %iv    -> bit ((%iv & 1) ^ %nb_sg)
    the peeled last iteration after the loop:          block %ub    -> bit ((%ub & 1) ^ %nb_sg)

(the loop computes block %iv while it loads %iv + 1; the prologue loads block 0; %ub = loop_k - 1). The XOR moves the
same bits as the load-site XOR into the same WMMA operand, so the output is bit-identical. The hook only rewrites a
compile of `_grouped_mxfp8_persistent_gemm_kernel` that defines %nb_sg (Scheme 4) and has no i8 XOR on an A tile (the
NB_XPOST=1 form); it raises if the structure is not the expected one (exactly one K-loop A read and one peeled A
read, each feeding one tt.dot_scaled), so an unsigned A can never pass silently.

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
# NUMBUG_S4_XPOST=b: the sign goes on the B fragment instead (A (-B) has the same products as (-A) B, and B has half the
# A operand registers per warp here); 1 / a: on A
OP = 1 if os.environ.get("NUMBUG_S4_XPOST", "1").lower() == "b" else 0
_KNAME = "_grouped_mxfp8_persistent_gemm_kernel"
_LL = re.compile(r"^(\s*)(%[\w#]+) = ttg\.local_load .* -> tensor<(\d+)x(\d+)x(f8E4M3FN|f8E5M2), "
                 rf"(#ttg\.dot_op<\{{opIdx = {OP}, parent = #[\w]+, kWidth = \d+\}}>)>")
_FOR = re.compile(r"^(\s*)%[\w#:]+ = scf\.for (%[\w]+) = %c0_i32 to (%[\w]+) step %c1_i32 iter_args")
_SG = re.compile(r"^\s*(%nb_sg(?:_\d+)?) = arith\.andi .* : i32")


def transform_text(t: str) -> str:
    """The TTGIR text with the A sign XOR after each A LDS read (see the module docstring); unchanged if not an
    NB_XPOST compile."""
    if f"@{_KNAME}" not in t or "%nb_sg" not in t:
        return t
    lines = t.split("\n")
    if any(re.search(r"arith\.xori .* : tensor<\d+x\d+xi8", l) for l in lines):
        return t  # NB_XPOST=0: the XOR already sits at the load
    sg = [m.group(1) for m in map(_SG.match, lines) if m]
    lls = [(i, m) for i, m in ((i, _LL.match(l)) for i, l in enumerate(lines)) if m]
    if len(sg) != 1 or len(lls) != 2:
        raise RuntimeError(f"nb_xpost: unexpected TTGIR ({len(sg)} nb_sg, {len(lls)} opIdx {OP} local_load)")
    nb_sg = sg[0]
    (i0, m0), (i1, m1) = lls
    # the K-loop holding the first A read: the closest scf.for above it, and its closing brace
    h = next((j for j in range(i0, -1, -1) if _FOR.match(lines[j])), None)
    if h is None:
        raise RuntimeError("nb_xpost: no K-loop above the A LDS read")
    fm = _FOR.match(lines[h])
    ind, iv, ub = fm.group(1), fm.group(2), fm.group(3)
    close = next((j for j in range(h + 1, len(lines)) if lines[j].startswith(ind + "}")), None)
    if close is None or not (h < i0 < close < i1):
        raise RuntimeError(f"nb_xpost: A reads not (in loop, after loop): loop {h}-{close}, reads {i0}, {i1}")
    if not any(re.match(rf"^\s*{re.escape(nb_sg)} = ", l) for l in lines[:h]):
        raise RuntimeError("nb_xpost: %nb_sg not defined before the K-loop")
    out = list(lines)
    # insert from the bottom so earlier indices stay valid
    for k, (i, m, src) in reversed(list(enumerate(((i0, m0, iv), (i1, m1, ub))))):
        sp, ll, R, C, f8, enc = m.groups()
        n = f"%nbx{k}"
        ti, tf = f"tensor<{R}x{C}xi8, {enc}>", f"tensor<{R}x{C}x{f8}, {enc}>"
        ins = [
            f"{sp}{n}_c1 = arith.constant 1 : i32",
            f"{sp}{n}_k = arith.andi {src}, {n}_c1 : i32",
            f"{sp}{n}_s = arith.xori {n}_k, {nb_sg} : i32",
            f"{sp}{n}_t = arith.trunci {n}_s : i32 to i8",
            f"{sp}{n}_c7 = arith.constant 7 : i8",
            f"{sp}{n}_m = arith.shli {n}_t, {n}_c7 : i8",
            f"{sp}{n}_v = tt.splat {n}_m : i8 -> {ti}",
            f"{sp}{n}_a = tt.bitcast {ll} : {tf} -> {ti}",
            f"{sp}{n}_x = arith.xori {n}_a, {n}_v : {ti}",
            f"{sp}{n}_r = tt.bitcast {n}_x : {ti} -> {tf}",
        ]
        lhs = r"%[\w#]+ scale %[\w#]+, " if OP else ""  # B: the second operand of tt.dot_scaled
        pat = re.compile(r"(tt\.dot_scaled " + lhs + ")" + re.escape(ll) + " scale")
        use = [j for j in range(i + 1, len(out)) if pat.search(out[j])]
        if len(use) != 1:
            raise RuntimeError(f"nb_xpost: {ll} feeds {len(use)} tt.dot_scaled (want 1)")
        out[use[0]] = pat.sub(lambda mm: f"{mm.group(1)}{n}_r scale", out[use[0]], count=1)
        out[i + 1:i + 1] = ins
    XPOST_STATS["kernels"] += 1
    XPOST_STATS["sites"] += 2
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
    if f"@{_KNAME}(" not in t or " xor <" not in t:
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
    print(f"[numbug] nb_xpost llir: {_KNAME}: {len(roots)} A operands XORed as <16 x i32> ({len(masks)} sign bytes)",
          flush=True)
    return "\n".join(lines)


def _hook(mod):
    t = mod.str()
    t2 = transform_text(t)
    if t2 is t:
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
    print(f"[numbug] nb_xpost: {_KNAME}: sign XOR on the {'B' if OP else 'A'} fragment after the LDS read (2 sites)",
          flush=True)
    return new


def install():
    from primus_turbo import triton_stage_hooks

    triton_stage_hooks.register_ttgir(f"nb_xpost_v1_{'b' if OP else 'a'}", _hook)
    triton_stage_hooks.register_llir("nb_xpost_llir_v1", transform_llir)  # sorted before the i8 XOR -> i32 hook
