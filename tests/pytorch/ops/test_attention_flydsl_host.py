###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Host-side gates of the gfx950 FlyDSL attention, no GPU: which shapes the non-causal backward takes."""

import pytest
import torch

pytest.importorskip("flydsl")

from primus_turbo.pytorch.kernels.attention.attention_flydsl_impl import (  # noqa: E402
    flydsl_noncausal_bwd_unsupported,
)


def test_flydsl_noncausal_backward_refuses_unsupported():
    q = torch.zeros(500, 2, 8, 128, dtype=torch.bfloat16)
    assert flydsl_noncausal_bwd_unsupported(q, q) is not None  # Skv not a multiple of 256
    q = torch.zeros(512, 2, 8, 128, dtype=torch.bfloat16)
    assert flydsl_noncausal_bwd_unsupported(q, q) is None
    assert flydsl_noncausal_bwd_unsupported(q, q, deterministic=True) is not None
    for shape in ((0, 2, 8, 128), (512, 0, 8, 128)):  # empty sequence / batch: no zero grid
        e = torch.zeros(shape, dtype=torch.bfloat16)
        assert flydsl_noncausal_bwd_unsupported(e, e) is not None
