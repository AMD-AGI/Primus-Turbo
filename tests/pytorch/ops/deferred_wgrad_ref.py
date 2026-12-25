###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Test-only helpers for deferred weight gradients: a list sink and a reference executor.

The executor is what a framework does in its weight step: compute every task's dW in push order, add up the
gradients of a parameter that several tasks share (what the autograd engine's input buffer does before one
gradient accumulator runs), then hand each result to the parameter's real ``AccumulateGrad`` through the engine,
so ``grad_dtype`` handling and post-accumulate hooks run exactly as they do on the immediate path.
"""

import threading
from collections import OrderedDict
from typing import List

import torch
from torch.autograd.graph import get_gradient_edge


class ListSink:
    """Collects tasks; records the thread each one was pushed from."""

    def __init__(self):
        self.tasks: List = []
        self.threads: List[int] = []
        self._lock = threading.Lock()

    def push(self, task) -> None:
        with self._lock:
            self.tasks.append(task)
            self.threads.append(threading.get_ident())

    def take(self) -> List:
        with self._lock:
            tasks, self.tasks, self.threads = self.tasks, [], []
        return tasks


def run_tasks(tasks, release: bool = True) -> list:
    """Weight step: dW of every task in push order, summed per parameter, fed through ``AccumulateGrad``.

    Returns a copy of each task's raw dW tuple (the accumulator may take over the tensors it is fed).
    """
    per_param: "OrderedDict[int, list]" = OrderedDict()
    raws = []
    for task in tasks:
        dws = task.compute()
        # the immediate path's dW has no autograd history; neither may a deferred one, whatever grad mode it ran in
        assert not any(d.requires_grad for d in dws), f"{task.label!r}: the deferred dW requires grad"
        raws.append(tuple(d.clone() for d in dws))
        for p, dw in zip(task.params, dws):
            # The engine casts every gradient to the accumulator's dtype (FSDP2's grad_dtype, else the
            # parameter's) before its input buffer adds them, so a shared weight is summed in that dtype.
            dw = dw.to(getattr(p, "grad_dtype", None) or p.dtype)
            entry = per_param.setdefault(id(p), [p, None])
            entry[1] = dw if entry[1] is None else entry[1] + dw
        if release:
            task.release()
    if per_param:
        params = [e[0] for e in per_param.values()]
        torch.autograd.backward([get_gradient_edge(p) for p in params], [e[1] for e in per_param.values()])
    return raws
