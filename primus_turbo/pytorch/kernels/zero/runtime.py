###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero modules of ``primus_turbo.pytorch._C`` (``zero_ep``, ``zero_collective``), present when the build
has Zero (``BUILD_ZERO_BACKEND``: gfx1250, else gfx950)."""

import functools

__all__ = ["arch", "available", "max_copy_bytes", "module", "require"]


def module(sub: str = "collective"):
    """``primus_turbo.pytorch._C.zero_<sub>``, None if the build has no Zero."""
    try:
        from primus_turbo.pytorch import _C
    except ImportError:
        return None
    return getattr(_C, f"zero_{sub}", None)


def require(sub: str = "collective"):
    mod = module(sub)
    if mod is None:
        raise RuntimeError("Zero is not in this build of Primus-Turbo (GPU_ARCHS with gfx1250 or gfx950)")
    return mod


def available() -> bool:
    """Whether this build has Zero (gfx1250 or gfx950)."""
    return module() is not None


@functools.lru_cache(maxsize=None)
def arch() -> str:
    """The architecture Zero is built for: "gfx1250" or "gfx950"."""
    return require().arch()


@functools.lru_cache(maxsize=None)
def max_copy_bytes() -> int:
    """The most bytes one SDMA COPY_LINEAR moves (gfx1250: 64 MiB, gfx950: 4 MiB)."""
    return require().max_copy_bytes()
