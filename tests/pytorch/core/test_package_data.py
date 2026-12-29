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


def test_every_directory_of_modules_is_a_package():
    """find_packages installs a directory of modules only if it has an __init__.py; a Cell's are package data. Seen
    in the source tree, which an editable install imports from: the installed tree lacks what it left out."""
    root = Path(primus_turbo.__file__).parent
    cells = {manifest.parent for manifest in root.glob("kernels/**/manifest.yaml")}
    missing = sorted(
        str(directory.relative_to(root))
        for directory in {module.parent for module in root.rglob("*.py")}
        if not (directory / "__init__.py").is_file()
        and "__pycache__" not in directory.parts
        and not any(cell == directory or cell in directory.parents for cell in cells)
    )
    assert not missing, f"not installed by setup.py, add an __init__.py: {missing}"
