###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""The H16 packers with their five switches taken from the environment: the legacy selection.

``mxfp4_h16_quant_kernel`` reads no environment variable. Its five switches are arguments:

====================  ======================================  =====================================================
argument              variable (legacy)                       packers that take it
====================  ======================================  =====================================================
``bias_fold``         ``PRIMUS_MXFP4_BIAS_FOLD`` (``"1"``)    ``bias_fold_mode``, ``dual_bias_packed_eligible`` and
                                                              the ``dual_bias`` / ``dual_bias_legs`` /
                                                              ``dual_bias_packed`` / ``dual_bias_gate`` packers
``turbo_packed``      ``FLUX_MXFP4_TURBO_PACKED`` (``"0"``)   ``warm_packed_scale_api``
``dgate_atomic``      ``PRIMUS_TURBO_DGATE_ACC_ATOMIC``       ``dual_bias_gate``
                      (not ``"0"``)
``strided_gate``      ``FLUX_GATE_STRIDED`` (``"0"``)         ``dual_bias_gate``
``amax_mode``         ``FLUX_L3_AMAX_MODE`` (``"wave"``)      the two ``fp8_mxfp4_dual*delayed`` packers
====================  ======================================  =====================================================

Callers that predate the arguments (Primus' native MXFP4 linear, a mounted ``gemm_a6w4_kernel_tuned.py``) reach the
packers through the selector ``mxfp4_quant_kernel`` or the old module name ``mxfp4_quant_kernel_flux`` and pass none
of them. ``view`` is the module's attribute access with those five variables bound as the defaults of the packers that
take them, so such a caller behaves as it did when the packer module read the variables itself; a caller that passes
a switch keeps what it passes. The variables are read once, when this module is imported (``PRIMUS_MXFP4_BIAS_FOLD``
was read at each plan build before, and a value changed in the middle of a process was seen by the next new shape
only). New code does not come through here: it imports ``mxfp4_h16_quant_kernel`` and passes the arguments, so no
environment variable reaches it.
"""

import functools
import inspect
import os

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.quantization import mxfp4_h16_quant_kernel as _h16

__all__ = ["SWITCHES", "read_switches", "view"]

#: The five switches, in the order of the table above.
SWITCHES = ("bias_fold", "turbo_packed", "dgate_atomic", "strided_gate", "amax_mode")


def read_switches() -> dict:
    """The five switches as the legacy environment sets them (the defaults of the unset variables are the defaults of
    the packers' arguments)."""
    return {
        "bias_fold": os.environ.get("PRIMUS_MXFP4_BIAS_FOLD", "1") == "1",
        "turbo_packed": os.environ.get("FLUX_MXFP4_TURBO_PACKED", "0") == "1",
        "dgate_atomic": envs.PRIMUS_TURBO_DGATE_ACC_ATOMIC,
        "strided_gate": os.environ.get("FLUX_GATE_STRIDED", "0") == "1",
        "amax_mode": os.environ.get("FLUX_L3_AMAX_MODE", "wave"),
    }


def _bind(fn, switches: dict):
    """``fn`` with the switches it takes defaulted to ``switches``; ``fn`` itself when it takes none, or when one it takes
    has no default (an internal builder that is handed the switch, not a packer a caller leaves it out of)."""
    params = inspect.signature(fn).parameters
    names = [n for n in SWITCHES if n in params]
    if not names or any(params[n].default is inspect.Parameter.empty for n in names):
        return fn
    position = {n: list(params).index(n) for n in names}
    defaults = {n: switches[n] for n in names}

    @functools.wraps(fn)
    def bound(*args, **kwargs):
        for name, value in defaults.items():
            if name not in kwargs and position[name] >= len(args):
                kwargs[name] = value
        return fn(*args, **kwargs)

    bound.__signature__ = inspect.signature(fn).replace(
        parameters=[p.replace(default=defaults[p.name]) if p.name in defaults else p for p in params.values()]
    )
    return bound


class _LegacyView:
    """Attribute access on ``module`` that binds the switches (module docstring). Plays the module for the selector
    ``mxfp4_quant_kernel`` and the old-name module: ``getattr`` and ``dir`` are all they use."""

    def __init__(self, module, switches: dict):
        self._module = module
        self._switches = switches
        # The module-level values the old module derived from the same variables.
        self.GATE_ROW_STRIDE_OK = switches["strided_gate"]
        self._TURBO_PACKED = switches["turbo_packed"]
        self._DGATE_ACC_ATOMIC = switches["dgate_atomic"]
        self._l3_amax_mode = lambda: module._check_amax_mode(switches["amax_mode"])

    def __getattr__(self, name):
        # Only names the view has not set come here; an AttributeError tells the selector to try the stock module.
        value = getattr(self._module, name)
        if not callable(value):
            # A module global (``_PACKED_API``, ``_PACKED_GEMM_MOD``, ...) that a packer rebinds later
            # (``warm_packed_scale_api``): read it live, so a read before the rebinding does not stay.
            return value
        if inspect.isfunction(value) and not name.startswith("_"):
            value = _bind(value, self._switches)
        # a callable: resolved once, so the bound packer is the same object each time
        self.__dict__[name] = value
        return value

    def __dir__(self):
        return sorted(
            set(dir(self._module))
            | {"GATE_ROW_STRIDE_OK", "_TURBO_PACKED", "_DGATE_ACC_ATOMIC", "_l3_amax_mode"}
        )


view = _LegacyView(_h16, read_switches())
