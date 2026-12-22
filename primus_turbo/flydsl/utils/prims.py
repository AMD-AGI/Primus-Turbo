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

"""Compatibility alias: the device primitives are the component ``primus_turbo/common/flydsl/prims``.

This name resolves to that module itself (the same object, private names included), so existing
``from primus_turbo.flydsl.utils import prims`` and ``from ...prims import x`` keep
working unchanged. New code imports ``primus_turbo.common.flydsl.prims.prims``. The alias
goes away when the last kernel that uses it has migrated (tracking issue #879).
"""

import sys

from primus_turbo.common.flydsl.prims import prims as _component

sys.modules[__name__] = _component
