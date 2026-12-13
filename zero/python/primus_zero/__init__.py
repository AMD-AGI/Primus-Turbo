###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Zero: ops whose data moves on the SDMA copy engines, with the packets written by the GPU, on MI455X
(gfx1250) and MI355X (gfx950).

    runtime          the extension, symmetric memory over HIP IPC, environment variables
    ep               ZeroEP: MoE expert-parallel dispatch and combine
    collective       a group's workspace and SDMA pusher; the standalone collectives (gfx1250)
    gemm             the plain GEMMs on the HipKittens-derived tile
    collective_gemm  ZeroAG + GEMM, GEMM + ZeroRS and the all-to-all GEMMs

Their kernels live in zero/csrc and build into ``primus_zero._C``, loaded with the first op."""

# primus_zero._C links libc10 / libtorch without a path to them: torch has to be loaded first.
import torch  # noqa: F401
