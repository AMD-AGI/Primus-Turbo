###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the operators share of the choice of a kernel: the Ops side of the Kernel Cells, without any operator.

``_select.py`` holds the one way a kernel is chosen (a pinned kernel, a pinned backend, auto-tune, the default, the
fallback), how it is timed and reported; ``_backend.py`` what a dispatcher runs; ``_request.py`` a call as the dispatch
reads it; ``_cells.py`` brings the Kernel Cells into it; ``_tune_store.py`` keeps what auto-tune chose on disk.

What belongs to one operator is in its package, ``primus_turbo/pytorch/ops/<operator>/``: ``dispatch/api.py`` is what
its front end calls, ``dispatch/policies/<arch>.py`` what runs when nobody asks for anything else, and
``contracts/<contract>.py`` what a Kernel Cell of one signature implements and how it is judged. The Cells themselves
are the Kernels side's (``primus_turbo/kernels``), whose tools import nothing from here or from an operator's
``dispatch/`` and read the contracts by name.

Nothing here imports an operator or any other module of ``primus_turbo.pytorch``
(``python -m primus_turbo.kernels check``), so that the operators depend on it and not it on them.
"""
