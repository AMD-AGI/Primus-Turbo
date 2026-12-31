###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Where the copied host code (``workspace``, ``pusher``, ``plan``, ``op``) finds the Cell's library: production's
``primus_turbo.pytorch.kernels.zero.runtime`` (cacd0a7a), which looks up the package's extension, here the
``Native`` binding of this Cell's own library, installed by ``src/bind.py`` when the tools load the Cell's entry.
That is the library of the process, as an import would be; it holds no state of a call or of a group (those are the
``context``'s)."""

_NATIVE = []


def install(native) -> None:
    """Make ``native`` (``native.Native``) the library of the copied code; the first one stays (one library per
    process and Cell)."""
    if not _NATIVE:
        _NATIVE.append(native)


def module(sub: str = "collective"):
    """The library (``sub`` names production's extension module; this library has them all), None before
    ``install``."""
    return _NATIVE[0] if _NATIVE else None


def require(sub: str = "collective"):
    mod = module(sub)
    if mod is None:
        raise RuntimeError("the Cell's library is not loaded: take its entry with primus_turbo.kernels.entry")
    return mod


def available() -> bool:
    return module() is not None


def arch() -> str:
    """The architecture the library is built for: "gfx1250" or "gfx950"."""
    return require().arch()


def max_copy_bytes() -> int:
    """The most bytes one SDMA COPY_LINEAR moves (gfx1250: 64 MiB, gfx950: 4 MiB)."""
    return require().max_copy_bytes()
