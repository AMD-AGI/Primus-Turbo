###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Primus Turbo ZeroEP overflow guard

A ZeroEP dispatch that needs more rows than its pool's receive capacity delivers nothing on every
rank of the expert-parallel group: that layer's output and gradients are zero for the micro-batch,
and the pool's overflow flag is set. Before every optimizer step one all-reduce over the world finds
whether any rank overflowed. If so the step is skipped the way Megatron skips an fp16 overflow
(``optimizer.step()`` returns ``update_successful=False``; the iteration counts as skipped), the
gradients are dropped and every ZeroEP pool grows its capacity 1.5x for the next iteration.

Install as primus/backends/megatron/patches/turbo/zero_ep_overflow_patches.py (patch modules there are
discovered automatically). It applies when ``use_turbo_zero_ep`` is on.
"""

from primus.backends.megatron.patches.turbo.utils import is_primus_turbo_can_patch
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0


def _is_zero_ep_enabled(ctx: PatchContext) -> bool:
    return bool(getattr(get_args(ctx), "use_turbo_zero_ep", False)) and is_primus_turbo_can_patch(ctx)


@register_patch(
    "megatron.turbo.zero_ep_overflow_guard",
    backend="megatron",
    phase="before_train",
    description="Skip the optimizer step and grow the ZeroEP capacity when a dispatch overflowed",
    condition=_is_zero_ep_enabled,
)
def patch_zero_ep_overflow_guard(ctx: PatchContext):
    import megatron.training.training as mt_training

    from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import (
        zero_ep_grow_capacity,
        zero_ep_overflow_check,
    )

    if getattr(mt_training.train_step, "_zero_ep_hooked", False):
        return
    orig_train_step = mt_training.train_step

    def train_step(forward_step_func, data_iterator, model, optimizer, *args, **kwargs):
        if not getattr(optimizer.step, "_zero_ep_hooked", False):
            orig_step = optimizer.step

            def step(*step_args, **step_kwargs):
                # Every rank of the world steps once per iteration, after the last backward: the
                # check is collective and no ZeroEP transfer is held, so the pools may resize.
                if zero_ep_overflow_check():
                    optimizer.zero_grad()
                    capacities = zero_ep_grow_capacity()
                    warning_rank_0(
                        "[Patch:megatron.turbo.zero_ep_overflow_guard] a ZeroEP dispatch overflowed its "
                        f"receive capacity: optimizer step skipped, capacities now {capacities} rows"
                    )
                    return False, None, None
                return orig_step(*step_args, **step_kwargs)

            step._zero_ep_hooked = True
            optimizer.step = step
        return orig_train_step(forward_step_func, data_iterator, model, optimizer, *args, **kwargs)

    train_step._zero_ep_hooked = True
    mt_training.train_step = train_step
    log_rank_0(
        "[Patch:megatron.turbo.zero_ep_overflow_guard] optimizer.step checks ZeroEP overflow (one "
        "all-reduce per iteration)"
    )
