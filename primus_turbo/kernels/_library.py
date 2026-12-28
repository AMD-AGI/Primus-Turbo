###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The interface of a kernel outside the Kernel Cells, a library's: what an adapter in ``kernels/<operator>/libraries/``
implements, and what the dispatch runs, times and reports beside the Cells. Importing it imports no framework."""

from abc import ABC, abstractmethod
from typing import Dict, Optional, Type

__all__ = ["KernelBackend"]


class KernelBackend(ABC):
    # What a kernel outside the Kernel Cells (a library's) runs of the calls of each harness of its operator, in the
    # words of a Cell's manifest (``Cell.takes``): ``{harness: {field: values}}``, a field left out standing for the
    # first value the harness's ``TAKES`` gives it (operands in row_major, an ``out`` that is replaced). The calls of a
    # harness it has no entry for, it does not run. ``can_handle`` decides the rest, within these forms.
    TAKES: Dict[str, Dict[str, list]] = {}

    @staticmethod
    @abstractmethod
    def can_handle(**kwargs) -> bool:
        raise NotImplementedError("can_handle is not implemented")

    @staticmethod
    @abstractmethod
    def execute(**kwargs):
        raise NotImplementedError("execute is not implemented")

    @classmethod
    def select(cls, **kwargs) -> Optional[Type["KernelBackend"]]:
        """The implementation that runs these arguments, or None when the backend does not take them. The backend
        itself, unless it offers several (Kernel Cells): the dispatcher records and executes what this returns."""
        return cls if cls.can_handle(**kwargs) else None

    @staticmethod
    def kernel_id(**kwargs) -> Optional[str]:
        """Which kernel ``execute`` runs for these arguments, for ``dispatch_report()``. None: the backend does not
        say, and the report names the backend only."""
        return None

    @staticmethod
    def why_not(**kwargs) -> Optional[str]:
        """Why this backend does not take these arguments, for the error of a call that nothing runs; None when
        ``can_handle`` alone knows."""
        return None

    @staticmethod
    def tuning_kwargs(**kwargs):
        """Arguments to TIME this backend with, which need not be the ones it will run on.

        A backend whose steady-state cost depends on an operand layout the pipeline chooses
        upstream is otherwise timed on whatever layout the tuning call happened to arrive with
        -- and since that layout also decides which backends can run at all, the race ends up
        ratifying a choice made before it. Restating the operands in the layout this backend
        would be fed in deployment puts every candidate on its own best contract.

        Only timing reads these, so they do not have to produce the right answer: scale bytes
        drive no control flow and cost the same whatever they hold.
        """
        return kwargs
