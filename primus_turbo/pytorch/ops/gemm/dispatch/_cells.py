###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The words the dense GEMMs of every precision share for a call ``op(a) @ op(b)``: its layout and its Cells' common
part."""

from typing import Optional, Tuple

from primus_turbo.common.backend import BackendType
from primus_turbo.pytorch.core.dispatch._cells import Cells
from primus_turbo.pytorch.ops.gemm.dispatch import policies

__all__ = ["LAYOUT", "GEMMCells"]

# (trans_a, trans_b) -> the layout as the contracts of the Kernel Cells name it
LAYOUT = {(False, True): "NT", (False, False): "NN", (True, False): "TN", (True, True): "TT"}


class GEMMCells(Cells):
    """The Cells of the dense GEMM, whatever the precision: which one a backend runs by default is in ``policies/``."""

    operator = "gemm"

    def default_cell(
        self, technology: str, arch: str, harness: str, layout: str
    ) -> Optional[Tuple[str, bool]]:
        return policies.cell(arch, technology, harness)

    def default_backend(self, arch: str, harness: str) -> Optional[BackendType]:
        return policies.of(arch).backend.get(harness)

    def why_no_form(self, field: str, value) -> str:
        if field == "write":
            return (
                "it does not accumulate into an existing output (the fused weight gradient, "
                "fuse_bgrad_accum_pattern); turn the fusion off, or pin a backend"
            )
        return super().why_no_form(field, value)
