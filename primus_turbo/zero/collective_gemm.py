###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Primus-Turbo's import path of the Zero* collective GEMMs, which live in primus_zero
(``primus_zero.collective``, ``primus_zero.gemm``, ``primus_zero.collective_gemm``)."""

# ruff: noqa: F401
from primus_zero.collective.pusher import (
    _PUSHERS,
    DEFAULT_NUM_QUEUES,
    GFX1250_NUM_QUEUES,
    ZeroPusher,
    default_num_queues,
    get_zero_pusher,
)
from primus_zero.collective.workspace import (
    _WORKSPACES,
    A2A_GEMM_FLAG_REGION,
    AG_FLAG_REGION,
    AG_HEAD_FLAG_REGION,
    BANK_ALIGN,
    COLLECTIVES_FLAG_REGION,
    EB,
    FLAG_BYTES,
    FLAG_REGION_BYTES,
    FLAGS_PER_REGION,
    GEMM_A2A_FLAG_REGION,
    MAX_CHUNKS,
    NUM_FLAG_REGIONS,
    RS_FLAG_REGION,
    WORKSPACE_NAME,
    ZeroWorkspace,
    _align,
    get_zero_workspace,
)
from primus_zero.collective_gemm.ops import (
    _a2a_gemm_stagger_chunks,
    _fit_chunks,
    default_a2a_gemm_chunks,
    default_gemm_a2a_chunks,
    default_rs_chunks,
    zero_a2a_gemm,
    zero_ag_gemm,
    zero_ag_gemm_group,
    zero_gemm_a2a,
    zero_gemm_rs,
    zero_gemm_rs_group,
)
from primus_zero.gemm.ops import (
    _WGRAD_WS,
    _check_operands,
    _device_cus,
    _num_cus,
    _tile,
    _wgrad_workspace,
    default_wgrad_split,
    gemm_tiles,
    zero_gemm,
    zero_gemm_wgrad,
)
from primus_zero.runtime.extension import (
    arch as _arch,
)
from primus_zero.runtime.extension import (
    available as zero_collective_available,
)
from primus_zero.runtime.extension import (
    max_copy_bytes as _max_copy_bytes,
)
from primus_zero.runtime.extension import (
    module as _module,
)
from primus_zero.runtime.extension import (
    require as _require_module,
)

__all__ = [
    "default_a2a_gemm_chunks",
    "default_gemm_a2a_chunks",
    "default_rs_chunks",
    "default_wgrad_split",
    "gemm_tiles",
    "get_zero_pusher",
    "get_zero_workspace",
    "zero_a2a_gemm",
    "zero_ag_gemm",
    "zero_ag_gemm_group",
    "zero_collective_available",
    "zero_gemm",
    "zero_gemm_a2a",
    "zero_gemm_rs",
    "zero_gemm_rs_group",
    "zero_gemm_wgrad",
]
