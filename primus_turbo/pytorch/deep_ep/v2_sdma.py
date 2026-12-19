###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The SDMA queues the DeepEP V2 kernels drive (``Buffer(v2_sdma=V2SdmaConfig(...))``).

A process has one pool of queues per device and set of peers, made at its first use and kept until the
process ends (``csrc/kernels/deep_ep/v2_sdma_queues.cu``): every V2 runtime with those peers shares it,
and none shares it with ZeroEP. A kernel moves a queue's write cursor without a reservation, so one
kernel at a time may post on a pool (two producers on different streams have hung MES on MI455X): a
launch from another stream than the pool's last one first waits for that stream, with a warning
(``V2SdmaQueues.order``). The rule belongs to the pool, so it holds whichever buffers share it. Launches
come from one host thread at a time.
"""

from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import torch

from primus_turbo.common.logger import logger

__all__ = [
    "V2SdmaConfig",
    "V2SdmaQueues",
    "kfd_node",
    "checked_v2_sdma_config",
    "default_v2_sdma_config",
    "pools_agreed",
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
    engines instead of the CUs (gfx1250 and gfx950, experimental). The combine and the dispatch each
    have a switch: the number of rows per completion fence, the granularity at which a receiver sees a
    peer's rows, where 0 leaves that operation on the CUs. ``V2SdmaConfig(0, 0)`` turns both off.
    Without ``v2_sdma`` a buffer takes its architecture's default (``default_v2_sdma_config``). Every
    rank of the group has to pass the same config."""

    combine_chunk_rows: int = 1024
    dispatch_chunk_rows: int = 0

    @property
    def enabled(self) -> bool:
        return self.combine_chunk_rows > 0 or self.dispatch_chunk_rows > 0


# both operations on SDMA where both were measured faster than the CUs (MI355X, EP8, DeepSeek-V3 shape:
# docs/design/deep_ep_v2_mi355.md); elsewhere both off: on MI455X at 64 CUs the SDMA dispatch took 19-95%
# longer than on the CUs (chunks of 4096 down to 64 rows)
_DEFAULTS = {"gfx950": V2SdmaConfig(combine_chunk_rows=1024, dispatch_chunk_rows=512)}


def default_v2_sdma_config(arch: str) -> V2SdmaConfig:
    """The config of a V2 buffer on ``arch`` that passes no ``v2_sdma``: both operations on SDMA on gfx950,
    both on the CUs elsewhere."""
    return _DEFAULTS.get(arch, V2SdmaConfig(0, 0))


def checked_v2_sdma_config(config: Optional[V2SdmaConfig], arch: str) -> V2SdmaConfig:
    """``config`` checked, or ``arch``'s default for ``None``."""
    if config is None:
        return default_v2_sdma_config(arch)
    if not isinstance(config, V2SdmaConfig):
        raise TypeError(f"v2_sdma takes a V2SdmaConfig, got {type(config).__name__}")
    for name in config._fields:
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"V2SdmaConfig.{name} takes an integer >= 0, got {value!r}")
    return config


def pools_agreed(errors: Sequence[Optional[str]], explicit: bool) -> bool:
    """Whether the ranks of a group use their SDMA queues, from each rank's error setting them up (``None``:
    none). Every rank decides from the same list, so they all run the same kernels. A failure raises
    where the config was passed (``explicit``); for a default config it warns once and the buffer stays
    on the CUs."""
    failed = [f"rank {rank}: {error}" for rank, error in enumerate(errors) if error is not None]
    if not failed:
        return True
    message = "DeepEP v2 SDMA: the SDMA queues could not be set up (" + "; ".join(failed) + ")"
    if explicit:
        raise RuntimeError(message)
    logger.warning(
        f"{message}; this buffer takes the default SDMA config, so it falls back to the CUs", once=True
    )
    return False


def _require_module():
    module = _module()
    if module is None:
        raise RuntimeError(
            "DeepEP v2 SDMA: this build of Primus-Turbo has no DeepEP V2 SDMA queues "
            "(they are built where the KFD thunk libhsakmt.a is linked); pass v2_sdma=V2SdmaConfig(0, 0)"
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
        self._stream: Optional[torch.cuda.Stream] = None

    def order(self, stream: torch.cuda.Stream) -> None:
        """Take a launch on ``stream``, from another stream than the last one if need be: it first waits for
        all the work enqueued on the pool's last stream so far, that stream's last launch on the pool
        included, so one kernel at a time posts. Launches come from one host thread at a time."""
        if self._stream is not None and stream.cuda_stream != self._stream.cuda_stream:
            logger.warning(
                f"DeepEP v2 SDMA: launches on the SDMA queues of device {self.device} come from more than "
                "one stream; each waits for the stream of the one before, so they do not overlap",
                once=True,
            )
            stream.wait_event(self._stream.record_event())
        self._stream = stream


_POOLS: Dict[Tuple[int, Tuple[int, ...]], V2SdmaQueues] = {}


def v2_sdma_queues(device: int, peer_nodes: Sequence[int]) -> V2SdmaQueues:
    """The process's SDMA queue pool of ``device`` to ``peer_nodes``, made at the first call."""
    key = (device, tuple(peer_nodes))
    pool = _POOLS.get(key)
    if pool is None:
        pool = _POOLS[key] = V2SdmaQueues(device, peer_nodes)
    return pool
