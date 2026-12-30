###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``WgradTask.release()`` drops every tensor the task holds (CPU only)."""

import gc
import weakref

import torch

from primus_turbo.pytorch.core.deferred_wgrad import WgradTask


def test_release_drops_the_operands_and_the_parameters():
    param = torch.nn.Parameter(torch.zeros(2))
    operand = torch.ones(2)
    refs = (weakref.ref(param), weakref.ref(operand))
    task = WgradTask((param,), lambda x: x, (operand,), "t")
    del param, operand
    gc.collect()
    assert all(r() is not None for r in refs), "a live task must keep what it computes from"
    task.release()
    task.release()  # idempotent
    gc.collect()
    assert all(r() is None for r in refs), "a released task still references its operands or its parameter"
    assert task.released and task.params == ()
