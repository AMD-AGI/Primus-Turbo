###############################################################################
# Copyright (c) 2025 DeepSeek. All rights reserved.
#
# Modification Copyright© 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The performance config of a dispatch or combine and the defaults of main's ``Buffer``.

``Config`` is ``PyConfig`` of ``primus_turbo/pytorch/deep_ep/_compat.py`` (the fields of
``primus_turbo::deep_ep::Config``, with its checks); the defaults are ``Buffer.get_dispatch_config`` and
``Buffer.get_combine_config`` for 2, 4 and 8 ranks with ``Buffer.num_sms`` = 20. The intranode kernels read
``num_sms`` and the two NVL fields; a call also takes any object with those three attributes (main's C++
``Config``).
"""

NUM_SMS = 20  # Buffer.num_sms


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class Config:
    """``primus_turbo::deep_ep::Config``: the CUs of a dispatch / combine (two per channel) and the token
    chunks of its channel rings."""

    def __init__(
        self,
        num_sms: int = NUM_SMS,
        num_max_nvl_chunked_send_tokens: int = 6,
        num_max_nvl_chunked_recv_tokens: int = 256,
        num_max_rdma_chunked_send_tokens: int = 6,
        num_max_rdma_chunked_recv_tokens: int = 256,
    ) -> None:
        if num_sms < 0:
            raise ValueError("Config: num_sms must be non-negative")
        if not (0 < num_max_nvl_chunked_send_tokens < num_max_nvl_chunked_recv_tokens):
            raise ValueError("Config: need 0 < nvl chunked send tokens < nvl chunked recv tokens")
        if num_max_rdma_chunked_send_tokens <= 0 or num_max_rdma_chunked_recv_tokens <= 0:
            raise ValueError("Config: rdma chunked tokens must be positive")
        num_max_rdma_chunked_recv_tokens = _align(num_max_rdma_chunked_recv_tokens, num_max_rdma_chunked_send_tokens)
        if not (num_max_rdma_chunked_send_tokens <= num_max_rdma_chunked_recv_tokens // 2):
            raise ValueError("Config: rdma chunked send tokens must be at most half the recv tokens")
        self.num_sms = num_sms
        self.num_max_nvl_chunked_send_tokens = num_max_nvl_chunked_send_tokens
        self.num_max_nvl_chunked_recv_tokens = num_max_nvl_chunked_recv_tokens
        self.num_max_rdma_chunked_send_tokens = num_max_rdma_chunked_send_tokens
        self.num_max_rdma_chunked_recv_tokens = num_max_rdma_chunked_recv_tokens

    def __repr__(self) -> str:
        return (
            f"Config(num_sms={self.num_sms}, nvl_send={self.num_max_nvl_chunked_send_tokens}, "
            f"nvl_recv={self.num_max_nvl_chunked_recv_tokens})"
        )


# Buffer.get_dispatch_config / get_combine_config of main for the intranode group sizes
_DISPATCH = {2: (24, 256, 6, 128), 4: (6, 256, 6, 128), 8: (6, 256, 6, 128)}
_COMBINE = {2: (10, 256, 6, 128), 4: (9, 256, 6, 128), 8: (4, 256, 6, 128)}


def dispatch_config(num_ranks: int, num_sms: int = NUM_SMS) -> Config:
    """The recommended dispatch config of main for ``num_ranks``."""
    if num_ranks not in _DISPATCH:
        raise ValueError(f"no intranode dispatch config for {num_ranks} ranks")
    return Config(num_sms, *_DISPATCH[num_ranks])


def combine_config(num_ranks: int, num_sms: int = NUM_SMS) -> Config:
    """The recommended combine config of main for ``num_ranks``."""
    if num_ranks not in _COMBINE:
        raise ValueError(f"no intranode combine config for {num_ranks} ranks")
    return Config(num_sms, *_COMBINE[num_ranks])
