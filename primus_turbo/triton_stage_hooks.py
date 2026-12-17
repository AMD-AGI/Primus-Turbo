"""One composable Triton stages-inspection hook for Primus-Turbo's compile-time IR transforms.

Triton has a single global slot (``triton.knobs.runtime.add_stages_inspection_hook``). Turbo needs more than one user
of it (the dsv4up warp-pipeline lockstep transform, the sign-scheme C-negate fold), so every user registers a named
transform here and one hook applies all of them. A hook that was installed by someone else before ``install()`` is
chained (called first), not replaced.

The hook's key enters Triton's on-disk cache key and its hash the in-memory one (and FastLaunch's key), so both are
built from the registered transform names (which carry a version suffix): changing a transform means changing its name.
"""
from triton import knobs

_TTGIR = {}  # name -> fn(module) -> module (the TritonGPU module after make_ttgir; may re-parse a rewritten text)
_LLIR = {}  # name -> fn(llvm_ir: str) -> str
_AMDGCN = {}  # name -> fn(amdgcn: str) -> str
_PREV = []  # foreign hook found at install time


def _key():
    # Triton reads the no-argument call as (key, hash): the key is appended to the on-disk cache key
    # (compiler.compile), the hash to the in-memory specialization (JITFunction.run) and FastLaunch's key. Both must
    # name the registered transforms, or a binary built under one transform set is reused from the disk cache under
    # another (e.g. a PRIMUS_TURBO_GEMM_EVICT_SAFE=1 run loading a kernel compiled without the lockstep transform).
    names = sorted("ttgir:" + n for n in _TTGIR) + sorted(_LLIR) + sorted("asm:" + n for n in _AMDGCN)
    prev = _PREV[0]() if _PREV and _PREV[0] is not None else None
    ident = "+".join(names) + (f"|{prev[0]}:{prev[1]}" if prev else "")
    return "primus_turbo_stages:" + ident, ident


def _hook(*args):
    if not args:
        return _key()
    if _PREV and _PREV[0] is not None:
        _PREV[0](*args)
    _self, stages, _options, _language, _capability = args
    if _TTGIR and "ttgir" in stages:
        orig_g = stages["ttgir"]

        def ttgir(src, metadata):
            out = orig_g(src, metadata)
            for name in sorted(_TTGIR):
                out = _TTGIR[name](out)
            return out

        stages["ttgir"] = ttgir
    if _LLIR and "llir" in stages:
        orig = stages["llir"]

        def llir(src, metadata):
            out = orig(src, metadata)
            for name in sorted(_LLIR):
                out = _LLIR[name](out)
            return out

        stages["llir"] = llir
    if _AMDGCN and "amdgcn" in stages:
        orig_a = stages["amdgcn"]

        def amdgcn(src, metadata):
            out = orig_a(src, metadata)
            for name in sorted(_AMDGCN):
                out = _AMDGCN[name](out)
            return out

        stages["amdgcn"] = amdgcn


def install():
    cur = knobs.runtime.add_stages_inspection_hook
    if cur is _hook:
        return
    if not _PREV:
        _PREV.append(cur)
    knobs.runtime.add_stages_inspection_hook = _hook


def register_ttgir(name, fn):
    _TTGIR[name] = fn
    install()


def register_llir(name, fn):
    _LLIR[name] = fn
    install()


def register_amdgcn(name, fn):
    _AMDGCN[name] = fn
    install()
