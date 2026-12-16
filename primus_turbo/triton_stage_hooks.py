"""One composable Triton stages-inspection hook for Primus-Turbo's compile-time IR transforms.

Triton has a single global slot (``triton.knobs.runtime.add_stages_inspection_hook``). Turbo needs more than one user
of it (the dsv4up warp-pipeline lockstep transform, the sign-scheme C-negate fold), so every user registers a named
transform here and one hook applies all of them. A hook that was installed by someone else before ``install()`` is
chained (called first), not replaced.

The hook's hash enters Triton's cache key (and FastLaunch's key), so it is built from the registered transform names
(which carry a version suffix): changing a transform means changing its name.
"""
from triton import knobs

_LLIR = {}  # name -> fn(llvm_ir: str) -> str
_AMDGCN = {}  # name -> fn(amdgcn: str) -> str
_PREV = []  # foreign hook found at install time


def _key():
    names = sorted(_LLIR) + sorted("asm:" + n for n in _AMDGCN)
    prev = _PREV[0]() if _PREV and _PREV[0] is not None else None
    return "primus_turbo_stages", "+".join(names) + (f"|{prev[0]}:{prev[1]}" if prev else "")


def _hook(*args):
    if not args:
        return _key()
    if _PREV and _PREV[0] is not None:
        _PREV[0](*args)
    _self, stages, _options, _language, _capability = args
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


def register_llir(name, fn):
    _LLIR[name] = fn
    install()


def register_amdgcn(name, fn):
    _AMDGCN[name] = fn
    install()
