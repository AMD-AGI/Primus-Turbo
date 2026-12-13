###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""primus-zero: the package primus_zero and its extension primus_zero._C, built from zero/ alone.

    cd zero && pip install -e . --no-build-isolation    # or: zero/build.sh (in place)

GPU_ARCHS selects the architecture (build_config.target_arch); PyTorch (ROCm) must be installed.
"""

import importlib.util
import os
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("primus_zero_build_config", ROOT / "build_config.py")
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)

    os.environ.setdefault("CXX", config.hipcc())
    arch = config.target_arch(os.environ.get("GPU_ARCHS"))
    if arch is None:
        raise SystemExit("primus_zero._C builds for gfx1250 or gfx950: set GPU_ARCHS")
    ext = config.extension(arch)
    if ext is None:
        raise SystemExit("primus_zero._C needs libhsakmt.a")

    setup(
        name="primus-zero",
        version="0.1.0",
        description="Zero: SDMA-driven expert parallelism, collectives and collective GEMMs on AMD GPUs",
        license="MIT",
        python_requires=">=3.10",
        packages=find_packages("python"),
        package_dir={"": "python"},
        ext_modules=[ext],
        cmdclass={"build_ext": config.build_extension_class().with_options(use_ninja=True)},
    )
