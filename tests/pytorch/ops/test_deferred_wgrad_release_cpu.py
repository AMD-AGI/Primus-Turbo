###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``WgradTask.release()`` drops every tensor the task holds (CPU only)."""

import gc
import warnings
import weakref

import pytest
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


def test_a_release_during_compute_does_not_change_the_gradient_count():
    """``compute()`` checks the number of gradients against the parameters it read under its lock; a ``release()`` from
    another thread while ``fn`` runs clears ``params`` and must not turn a good result into an error."""
    param = torch.nn.Parameter(torch.zeros(2))
    box = []
    task = WgradTask((param,), lambda x: (box[0].release(), x * 2)[1], (torch.ones(2),), "t")
    box.append(task)
    (grad,) = task.compute()
    assert torch.equal(grad, torch.full((2,), 2.0)) and task.released


def test_a_task_dropped_before_compute_warns():
    task = WgradTask((torch.nn.Parameter(torch.zeros(2)),), lambda x: x, (torch.ones(2),), "lost-wgrad")
    with pytest.warns(RuntimeWarning, match=r"lost-wgrad.*never computed"):
        del task
        gc.collect()


@pytest.mark.parametrize("how", ["computed", "released", "failed"])
def test_a_task_that_ran_or_was_released_does_not_warn_when_dropped(how):
    def fn(x):
        if how == "failed":
            raise ValueError("dW failed")
        return x

    task = WgradTask((torch.nn.Parameter(torch.zeros(2)),), fn, (torch.ones(2),), "t")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if how == "released":
            task.release()
        elif how == "failed":
            with pytest.raises(ValueError, match="dW failed"):
                task.compute()
        else:
            task.compute()
        del task
        gc.collect()
    assert [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)] == []
