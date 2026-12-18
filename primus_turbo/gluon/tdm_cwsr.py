"""CWSR-safe TDM issue for gfx1250 Gluon / Triton kernels (amdgcn-stage hook, see primus_turbo.triton_stage_hooks).

A KFD queue eviction (CWSR context save / restore) that lands on a TDM (tensor_load_to_lds / tensor_store_from_lds) in
flight can corrupt a kernel silently, in either cluster mode (cluster > 1 additionally faults). Two failure modes are
known on gfx1250:

1. replay: the instruction after the TDM is executed a second time after the restore. When it is non-idempotent (an
   in-place address update such as ``s_add_nc_u64 s[a], s[a], ...``, a barrier signal) the kernel computes a wrong tile
   or faults. Fix: a ``v_nop`` right after the TDM (replaying it is harmless).
2. drop: the TDM itself is lost while TENSORcnt still counts it as done, so its LDS stage keeps stale data (no fault).
   Mitigation ("dup"): issue every TDM twice and double the ``s_wait_tensorcnt`` counts. A lost first copy is re-issued
   by the second (the restored PC), a lost second copy was preceded by the first. Two copies back to back can still
   be lost together (both in the SQ skid buffer at the context save: residual drops measured on amdgpu 7.2.4), so by
   default the copies are spaced by ``GAP_NOPS`` x ``s_nop 0xf`` (>= 64 cycles, "dupnop": 0 drops where back-to-back
   copies still drop, at the same kernel time). This is a mitigation, not a fix: only the trap-handler PC rewind or
   no evictions are complete.

PRIMUS_TURBO_GEMM_TDM_VNOP=1 (default) appends the v_nop. PRIMUS_TURBO_GEMM_TDM_DUP (default 0) selects the dup:
  0 | off                       no copies
  1 | all | nop | dupnop        loads and stores: TDM, GAP_NOPS x s_nop 0xf, TDM copy ("dupnop", the dup default)
  loads | nop_loads             the same for the loads only
  b2b | b2b_loads               the copies back to back (the original dup, kept for A/B tests)
Any other value is an error. With a dup, each ``s_wait_tensorcnt n`` becomes ``min(2 n, PRIMUS_TURBO_GEMM_TDM_WAITCAP)``
(default 10, the largest count the compiler emits; a smaller count only waits for more TDMs, so a capped count is still
correct). With VNOP and the default dup: TDM, 4 x s_nop 0xf, TDM copy, v_nop. Applied to every compile that contains a
TDM (dsv4up / dsv4up_split / dsv4s GEMMs, the MX quantizer, ...), plain and sign-scheme compiles alike. The data each
TDM moves and the order of every arithmetic instruction are unchanged, so the results are bit-identical.
The settings (v_nop, dup, gap, cap) are part of the hook name, which enters Triton's cache keys.
"""
import re

GAP_NOPS = 4  # s_nop 0xf between the two copies of a TDM (16 wait states each)
TDM_CWSR_STATS = {"kernels": 0, "tdm": 0, "dup": 0, "nop": 0, "vnop": 0, "waits": 0, "by_kernel": {}}
_TDM = re.compile(r"^([ \t]*)tensor_(load_to|store_from)_lds\w*\b")
_WAIT = re.compile(r"^([ \t]*)s_wait_tensorcnt\s+(0x[0-9a-fA-F]+|\d+)\b(.*)$")
_NAME = re.compile(r"^\s*\.globl\s+(\S+)", re.M)
# PRIMUS_TURBO_GEMM_TDM_DUP value -> (which TDMs are copied: "" none / "all" / "loads", s_nop 0xf between the copies)
DUP_MODES = {
    "0": ("", 0), "": ("", 0), "off": ("", 0),
    "1": ("all", GAP_NOPS), "all": ("all", GAP_NOPS), "nop": ("all", GAP_NOPS), "dupnop": ("all", GAP_NOPS),
    "loads": ("loads", GAP_NOPS), "nop_loads": ("loads", GAP_NOPS),
    "b2b": ("all", 0), "b2b_loads": ("loads", 0),
}


def settings():
    """(vnop, dup, gap, cap) of this process: dup "" / "all" / "loads", gap = s_nop 0xf between the copies."""
    import primus_turbo.common.envs as envs

    val = str(envs.PRIMUS_TURBO_GEMM_TDM_DUP).strip().lower()
    if val not in DUP_MODES:
        raise ValueError(f"PRIMUS_TURBO_GEMM_TDM_DUP={envs.PRIMUS_TURBO_GEMM_TDM_DUP!r}: expected one of "
                         f"{', '.join(repr(k) for k in DUP_MODES if k)}")
    dup, gap = DUP_MODES[val]
    return bool(envs.PRIMUS_TURBO_GEMM_TDM_VNOP), dup, gap, int(envs.PRIMUS_TURBO_GEMM_TDM_WAITCAP)


def hook_name(vnop: bool, dup: str, cap: int, gap: int) -> str:
    """Name of the registered transform (enters Triton's cache keys; sorts before the numbug / coverage ISA taps)."""
    return f"cwsr_tdm_v2_n{int(vnop)}_d{dup or 0}_g{gap if dup else 0}_c{cap}"


def transform(src: str, vnop: bool, dup: str, cap: int, gap: int = GAP_NOPS) -> str:
    """The amdgcn text with every TDM followed by gap x s_nop 0xf and its copy (dup), then a v_nop (vnop); waits
    rewritten (dup)."""
    if "tensor_" not in src or ("tensor_load_to_lds" not in src and "tensor_store_from_lds" not in src):
        return src
    out, n_tdm, n_dup, n_nop, n_vnop, n_wait = [], 0, 0, 0, 0, 0
    for line in src.split("\n"):
        m = _TDM.match(line)
        if m:
            ind = m.group(1) or chr(9)
            out.append(line)
            n_tdm += 1
            if dup == "all" or (dup == "loads" and m.group(2) == "load_to"):
                out += [f"{ind}s_nop 0xf"] * gap
                out.append(line)
                n_nop += gap
                n_dup += 1
            if vnop:
                out.append(f"{ind}v_nop")
                n_vnop += 1
            continue
        if dup:
            w = _WAIT.match(line)
            if w:
                n = int(w.group(2), 0)
                n2 = min(2 * n, max(cap, n))
                if n2 != n:
                    line = f"{w.group(1)}s_wait_tensorcnt {hex(n2)}{w.group(3)}"
                    n_wait += 1
        out.append(line)
    m = _NAME.search(src)
    name = m.group(1) if m else "?"
    s = TDM_CWSR_STATS
    s["kernels"] += 1
    s["tdm"] += n_tdm
    s["dup"] += n_dup
    s["nop"] += n_nop
    s["vnop"] += n_vnop
    s["waits"] += n_wait
    s["by_kernel"][name] = s["by_kernel"].get(name, 0) + 1
    return "\n".join(out)


def install():
    """Register the hook with the settings of this process (read once: they are part of the hook name, which enters
    Triton's cache keys, so a binary is never reused under other settings)."""
    vnop, dup, gap, cap = settings()
    if not (vnop or dup):
        return

    def _hook(src: str) -> str:
        return transform(src, vnop, dup, cap, gap)

    from primus_turbo import triton_stage_hooks

    # the name sorts before the numbug / coverage ISA taps, so they see the final text
    triton_stage_hooks.register_amdgcn(hook_name(vnop, dup, cap, gap), _hook)


install()
