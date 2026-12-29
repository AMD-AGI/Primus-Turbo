###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Which kernel runs a call of an operator, for every front end: the Ops side of the Kernel Cells.

``_select.py`` holds the one way a kernel is chosen (a pinned kernel, a pinned backend, auto-tune, the default, the
fallback), how it is timed and reported; ``_cells.py`` brings the Kernel Cells into it; ``_tune_store.py`` keeps what
auto-tune chose on disk. ``<operator>/api.py`` is what the front ends call, and ``<operator>/policies/<arch>.py`` what
runs when nobody asks for anything else.

``<operator>/contracts/<contract>.py`` says what a Kernel Cell of one signature implements and how it is judged: the
words of the contract, which the Cells are held to and ``<operator>/`` words a call in, and its harness, which the
tests and the benchmarks of the Cells run. The Cells themselves are the Kernels side's (``primus_turbo/kernels``),
which imports nothing from here but reads the contracts by name. Nothing here imports a front end.
"""
