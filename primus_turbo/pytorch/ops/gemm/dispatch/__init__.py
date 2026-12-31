###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The dispatch of the dense GEMM: ``api.py`` has the entries the front end calls (``../bf16.py``, ``../fp8.py``), one
module per signature family (``_bf16.py``, ``_fp8.py``) its dispatcher, ``_cells.py`` what the families share of the
Cells, and ``policies/<arch>.py`` the defaults of each architecture, as data. The contracts they word a call in are in
``../contracts/``, and what every operator shares of the choice in ``primus_turbo/pytorch/core/dispatch/``.

Of ``primus_turbo.pytorch`` it imports only that shared code and the ``dispatch/`` and ``contracts/`` of operators
(``python -m primus_turbo.kernels check``): nothing of autograd, of the quantized tensors or of a module.
"""
