#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# Builds primus_zero._C from zero/ alone, in place (python/primus_zero/_C*.so), for gfx1250 or gfx950:
# the first of them in GPU_ARCHS (';'-separated; unset or native: this machine's GPU). Runs from any
# directory; an edit recompiles only the files it touches. Keep MAX_JOBS the same between builds: it is
# part of the compile command (-parallel-jobs), so a different value recompiles every file. For an
# editable install instead: cd zero && pip install -e . --no-build-isolation
#
#   [GPU_ARCHS=gfx950] [MAX_JOBS=64] zero/build.sh [build_ext options]

set -euo pipefail
cd "$(dirname "$0")"
exec python3 setup.py build_ext --inplace "$@"
