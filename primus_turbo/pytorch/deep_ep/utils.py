###############################################################################

# Copyright (c) 2025 DeepSeek. All rights reserved.

# Modification Copyright© 2025 Advanced Micro Devices, Inc. All rights reserved.

#

# See LICENSE for license information.

###############################################################################

from typing import Any, Optional, Tuple

import torch
import torch.distributed as dist

from ._compat import EventHandle


class DeferredRecvCounts(list):
    """A worst-case dispatch's (``num_worst_tokens > 0``) received token count per local expert, copied to
    pinned host memory right behind the notify kernel, with no wait in the dispatch.

    An empty list to code that expects the worst-case dispatch to return no counts (``numel()`` is 0);
    ``wait()`` blocks only until the notify has run, not the dispatch queued after it.
    """

    def __init__(self, host_counts: torch.Tensor, ready: torch.cuda.Event) -> None:
        super().__init__()
        self._host_counts = host_counts
        self._ready = ready

    def numel(self) -> int:
        return 0

    def wait(self) -> list:
        """The received token count of every local expert (aligned as the dispatch's ``expert_alignment``)."""
        self._ready.synchronize()
        return self._host_counts.tolist()


class EventOverlap:
    """
    A wrapper class to manage CUDA events, also for better overlapping convenience.

    Attributes:
        event: the CUDA event captured.
        extra_tensors: an easier way to simulate PyTorch tensor `record_stream`, may be useful with CUDA graph.
    """

    def __init__(
        self, event: Optional[EventHandle] = None, extra_tensors: Optional[Tuple[torch.Tensor]] = None
    ) -> None:
        """
        Initialize the class.

        Arguments:
            event: the CUDA event captured.
            extra_tensors: an easier way to simulate PyTorch tensor `record_stream`, may be useful with CUDA graph.
        """
        self.event = event

        # NOTES: we use extra tensors to achieve stream recording, otherwise,
        # stream recording will be incompatible with CUDA graph.
        self.extra_tensors = extra_tensors

    def current_stream_wait(self) -> None:
        """
        The current stream `torch.cuda.current_stream()` waits for the event to be finished.
        """
        assert self.event is not None
        self.event.current_stream_wait()

    def __enter__(self) -> Any:
        """
        Utility for overlapping and Python `with` syntax.

        You can overlap the kernels on the current stream with the following example:
        ```python
        event_overlap = event_after_all_to_all_kernels()
        with event_overlap():
            do_something_on_current_stream()
        # After exiting the `with` scope, the current stream with wait the event to be finished.
        ```
        """
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """
        Utility for overlapping and Python `with` syntax.

        Please follow the example in the `__enter__` function.
        """
        if self.event is not None:
            self.event.current_stream_wait()


def check_nvlink_connections(group: dist.ProcessGroup):
    """
    Check NVLink connection between every pair of GPUs.

    Arguments:
        group: the communication group.
    """
    # TODO
