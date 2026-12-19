###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The SDMA queues the DeepEP V2 kernels drive (``Buffer(v2_sdma=V2SdmaConfig(...))``).

A process has one pool of queues per device and set of peers, made at its first use and kept until the
process ends (``csrc/kernels/deep_ep/v2_sdma_queues.cu``): every V2 runtime with those peers shares it,
and none shares it with ZeroEP. A kernel moves a queue's write cursor without a reservation, so all the
launches that post on a pool have to come from one stream: the first launch fixes it, and a launch
from another stream raises rather than corrupt a queue (two producers on different streams have hung
MES on MI455X).
"""

from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import torch

__all__ = [
    "V2SdmaConfig",
    "V2SdmaQueues",
    "kfd_node",
    "checked_v2_sdma_config",
    "v2_sdma_available",
    "v2_sdma_queues",
]


def _module():
    try:
        import primus_turbo.pytorch._C.deep_ep_v2_sdma as module
    except ImportError:
        return None
    return module


def v2_sdma_available() -> bool:
    """Whether this build carries the V2 SDMA queues (builds that link the KFD thunk)."""
    return _module() is not None


class V2SdmaConfig(NamedTuple):
    """``Buffer(v2_sdma=...)``: the DeepEP V2 kernels send their rows to the other ranks with the SDMA
    engines instead of the CUs (gfx1250 and gfx950, experimental). The combine always does; the dispatch
    does when ``dispatch_chunk_rows`` is set. Each is the number of rows per completion fence, the
    granularity at which a receiver sees a peer's rows; 0 (the dispatch's default) leaves the dispatch on
    the CUs. The default, the combine alone in 1024-row chunks, is the recommended setting. Every rank of
    the group has to pass the same config."""

    combine_chunk_rows: int = 1024
    dispatch_chunk_rows: int = 0

    @property
    def enabled(self) -> bool:
        return self.combine_chunk_rows > 0


def checked_v2_sdma_config(config: Optional[V2SdmaConfig]) -> V2SdmaConfig:
    """``config`` checked, or ``V2SdmaConfig(0, 0)`` (no SDMA) for ``None``."""
    if config is None:
        return V2SdmaConfig(0, 0)
    if not isinstance(config, V2SdmaConfig):
        raise TypeError(f"v2_sdma takes a V2SdmaConfig, got {type(config).__name__}")
    for name, minimum in (("combine_chunk_rows", 1), ("dispatch_chunk_rows", 0)):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"V2SdmaConfig.{name} takes an integer >= {minimum}, got {value!r}")
    return config


def _require_module():
    module = _module()
    if module is None:
        raise RuntimeError(
            "DeepEP v2 SDMA: this build of Primus-Turbo has no DeepEP V2 SDMA queues "
            "(they are built where the KFD thunk libhsakmt.a is linked); leave Buffer's v2_sdma unset"
        )
    return module


def kfd_node(device: int) -> int:
    """The KFD topology node of ``device``, which names the same GPU in every process."""
    return int(_require_module().kfd_node(device))


class V2SdmaQueues:
    """The SDMA queue pool of ``device``, queue ``p`` to the peer on KFD node ``peer_nodes[p]``:
    ``device_queues`` is the device address of its ``sdma::DeviceQueue[num_queues]`` array."""

    def __init__(self, device: int, peer_nodes: Sequence[int]) -> None:
        pool = _require_module().queue_pool(device, list(peer_nodes))
        self.device = device
        self.device_queues = int(pool.device_queues)
        self.num_queues = int(pool.num_queues)
        self.ring_bytes = int(pool.ring_bytes)
        self.engines = list(pool.engines)
        self._stream: Optional[int] = None

    def check_stream(self, stream: torch.cuda.Stream) -> None:
        """Take a launch on ``stream``: the first one fixes the pool's stream, any other stream raises."""
        handle = stream.cuda_stream
        if self._stream is None:
            self._stream = handle
        elif handle != self._stream:
            raise RuntimeError(
                f"DeepEP v2 SDMA: the SDMA queues of device {self.device} take launches from "
                f"one stream, first {self._stream:#x}, now {handle:#x}; launch every DeepEP v2 call of the "
                "process on one stream, or leave Buffer's v2_sdma unset"
            )


_POOLS: Dict[Tuple[int, Tuple[int, ...]], V2SdmaQueues] = {}


def v2_sdma_queues(device: int, peer_nodes: Sequence[int]) -> V2SdmaQueues:
    """The process's SDMA queue pool of ``device`` to ``peer_nodes``, made at the first call."""
    key = (device, tuple(peer_nodes))
    pool = _POOLS.get(key)
    if pool is None:
        pool = _POOLS[key] = V2SdmaQueues(device, peer_nodes)
    return pool
