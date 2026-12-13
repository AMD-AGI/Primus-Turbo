###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``primus_zero._C``, the one extension of Zero (submodules ``ep``, ``collective``, ``gemm``,
``collective_gemm``), loaded on first use so that ``import primus_zero`` works without it."""

import functools

__all__ = ["arch", "available", "max_copy_bytes", "module", "require"]


def module(sub: str = "collective"):
    """The submodule ``sub`` of primus_zero._C (ep, collective, gemm or collective_gemm), None if not built."""
    try:
        import primus_zero._C as ext
    except ImportError:
        return None
    return getattr(ext, sub)


def require(sub: str = "collective"):
    mod = module(sub)
    if mod is None:
        raise RuntimeError("Zero needs primus_zero._C (zero/build.sh, gfx1250 or gfx950)")
    return mod


def available() -> bool:
    """Whether primus_zero._C is built (gfx1250 or gfx950)."""
    return module() is not None


@functools.lru_cache(maxsize=None)
def arch() -> str:
    """The architecture primus_zero._C is built for: "gfx1250" or "gfx950"."""
    return require().arch()


@functools.lru_cache(maxsize=None)
def max_copy_bytes() -> int:
    """The most bytes one SDMA COPY_LINEAR moves (gfx1250: 64 MiB, gfx950: 4 MiB)."""
    return require().max_copy_bytes()
