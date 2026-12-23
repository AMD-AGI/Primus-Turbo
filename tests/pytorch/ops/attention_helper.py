###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import pytest

from primus_turbo.pytorch.kernels.attention.attention_impl import (
    FlashAttnDenseDispatcher,
    FlashAttnVarlenDispatcher,
    resolve_flash_attn_backend,
)


def pinned_backend_takes(backend, varlen=False, **kwargs) -> bool:
    """Whether a pinned backend implements these inputs (True when nothing is pinned).

    A False also asserts the resolver refuses them outright: a backend the caller pinned must
    never be swapped for another one behind their back. So the combos this returns False for
    stay covered -- by that refusal -- instead of dropping out of the run as skips.
    """
    if backend is None:
        return True
    dispatcher = FlashAttnVarlenDispatcher if varlen else FlashAttnDenseDispatcher
    if dispatcher._backends[backend].impl.can_handle(**kwargs):
        return True
    with pytest.raises(ValueError, match="cannot handle the given inputs"):
        resolve_flash_attn_backend(varlen=varlen, user_backend=backend, **kwargs)
    return False
