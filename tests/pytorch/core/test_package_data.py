###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Sources the package compiles at run time must be installed with it.

An editable install reads them from the source tree, so only a non-editable install (the release
workflow's validate job installs the sdist) shows one that package_data in setup.py leaves out.
"""

from pathlib import Path

import primus_turbo

_RUNTIME_COMPILED_SOURCES = ("jax/lax/flydsl_launch.cc",)


def test_runtime_compiled_sources_are_installed():
    root = Path(primus_turbo.__file__).parent
    missing = [rel for rel in _RUNTIME_COMPILED_SOURCES if not (root / rel).is_file()]
    assert not missing, f"not installed with primus_turbo, add them to package_data in setup.py: {missing}"
