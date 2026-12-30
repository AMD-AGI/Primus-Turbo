###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What ``bwd.py`` took from ``primus_turbo.common.envs`` and ``primus_turbo.common.logger`` in main: the one
environment variable it reads and a logger that warns once per message. A Cell's src imports only its own files,
its declared components and external libraries, so ``bwd.py`` imports this module as ``envs``.

``PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB``: the most dS scratch, in MiB, the backward holds at once (5120 when unset or
empty; anything else that is not a non-negative integer raises ValueError naming the variable), as main parses it.
Main caches the value at its first read (``envs.set_env`` changes it); here it is read at every backward.
"""

import logging
import os

_SCRATCH = "PRIMUS_TURBO_MLA_BWD_DS_SCRATCH_MB"
_SCRATCH_DEFAULT = 5120


def __getattr__(name):
    if name != _SCRATCH:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    raw = os.getenv(_SCRATCH)  # envs: allow (the variable main's envs.py declares)
    if not raw:
        return _SCRATCH_DEFAULT
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        raise ValueError(f"{_SCRATCH}={raw!r}: expected a non-negative integer (MiB)")
    return value


class _OnceLogger:
    """``warning(msg, once=True)``: main's logger call, on the ``primus_turbo`` logger of the logging module."""

    def __init__(self):
        self._log = logging.getLogger("primus_turbo")
        self._seen = set()

    def warning(self, msg, *args, once=False, **kwargs):
        if once:
            if msg in self._seen:
                return
            self._seen.add(msg)
        self._log.warning(msg, *args, **kwargs)


logger = _OnceLogger()
