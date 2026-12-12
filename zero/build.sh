#!/usr/bin/env bash
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
#
# Builds primus_turbo.zero._C (zero/csrc) alone, in place, for gfx1250 (MI455X; ZeroEP and the
# Zero* collective GEMMs) or gfx950 (MI355X; ZeroEP): GPU_ARCHS, else gfx1250. The rest of
# Primus-Turbo must have been built once from a tree that has zero/ (MAX_JOBS=64 GPU_ARCHS=gfx1250
# python3 setup.py build_ext --inplace): a primus_turbo.pytorch._C built before still binds the
# Zero* types, and importing both fails with 'type "Engine" is already registered'. From then on an
# edit under zero/csrc recompiles only the files it touches. Keep MAX_JOBS the same as for that
# build: it is part of the compile command, so a different value recompiles every kernel.
#
#   [GPU_ARCHS=gfx950] zero/build.sh [build_ext options]

set -euo pipefail
cd "$(dirname "$0")/.."
export GPU_ARCHS="${GPU_ARCHS:-gfx1250}" PRIMUS_TURBO_ZERO_ONLY=1 MAX_JOBS="${MAX_JOBS:-64}"
exec python3 setup.py build_ext --inplace "$@"
