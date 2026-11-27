###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""User-facing DeepEP MoE API.

Public surface (12 symbols) — everything else is internal:

  setup            One-call DeepEP bootstrap, required before first
                   moe_dispatch / moe_combine.
  moe_dispatch     All-to-all token dispatch to selected experts.
  moe_dispatch_fp8 moe_dispatch sending FP8 (1x128-block scaled) tokens,
                   bfloat16 gradient.
  moe_combine      All-to-all expert-output combine (inverse of dispatch).
  Config           Tuning knobs (num_sms, chunked send/recv tokens).
  set_ep_group     Pin EP group without a ``jax.sharding.Mesh`` (advanced).
  get_ep_size      Query the EP-group size frozen by ``setup()``.
  is_internode     Query whether the EP group spans multiple nodes
                   (frozen at ``setup()`` time; used by handle-interpretation
                   branches in framework code).
  reset_runtime    Reset all DeepEP state (tests / multi-config jobs).
  permute_preprocess  Expert-sorted layout of local top-k ids (row map,
                   group sizes, capacity overflow flag).
  permute          Gather tokens (and routing weights) into expert-sorted
                   rows for a grouped GEMM.
  unpermute        Weighted per-token sum of expert-sorted rows (inverse
                   of permute).

See ``setup`` docstring for the full bootstrap contract; see
``moe_dispatch`` for the in-graph API.
"""

from .moe_dispatch_combine import (
    Config,
    get_ep_size,
    is_internode,
    moe_combine,
    moe_dispatch,
    moe_dispatch_fp8,
    reset_runtime,
    set_ep_group,
    setup,
)
from .moe_permute import permute, permute_preprocess, unpermute

__all__ = [
    "Config",
    "get_ep_size",
    "is_internode",
    "moe_combine",
    "moe_dispatch",
    "moe_dispatch_fp8",
    "permute",
    "permute_preprocess",
    "reset_runtime",
    "set_ep_group",
    "setup",
    "unpermute",
]
