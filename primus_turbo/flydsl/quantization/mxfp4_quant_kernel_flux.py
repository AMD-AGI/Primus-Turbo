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

"""The old name of ``mxfp4_h16_quant_kernel``, kept so that importers of it still resolve (a mounted
``gemm_a6w4_kernel_tuned.py``, Primus' native MXFP4 linear). It is the packer module with the legacy environment
switches bound (``mxfp4_h16_legacy_env``): what the module did when it read those variables itself. New code imports
``mxfp4_h16_quant_kernel`` and passes the arguments."""

from primus_turbo.flydsl.quantization.mxfp4_h16_legacy_env import view as _view

__all__ = sorted(n for n in dir(_view) if not n.startswith("_"))


def __getattr__(name):
    return getattr(_view, name)


def __dir__():
    return dir(_view)
