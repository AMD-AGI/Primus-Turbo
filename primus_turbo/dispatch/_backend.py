###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What a dispatcher runs, times and reports: a backend, which runs a call itself or names the implementation that
does (a Kernel Cell). Importing it imports no framework."""

from abc import ABC, abstractmethod
from typing import Optional, Type

__all__ = ["KernelBackend"]


class KernelBackend(ABC):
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
