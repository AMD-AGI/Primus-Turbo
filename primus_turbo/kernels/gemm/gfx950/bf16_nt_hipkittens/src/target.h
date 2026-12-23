/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The one architecture the Zero* kernels build for, from the PRIMUS_TURBO_<ARCH> defines setup.py
// passes for every offload arch: gfx1250 when the build targets it, else gfx950 (setup.py's
// zero_arch() makes the same choice and builds csrc/kernels/zero only when there is one). In a
// build for more archs than that one, the device passes of the others compile no Zero code:
// PRIMUS_TURBO_ZERO_SKIP_PASS marks them, and every Zero source is empty under it.
#pragma once

#if defined(PRIMUS_TURBO_GFX1250)
#define PRIMUS_TURBO_ZERO_GFX1250 1
#elif defined(PRIMUS_TURBO_GFX950)
#define PRIMUS_TURBO_ZERO_GFX950 1
#else
#error "csrc/kernels/zero builds for gfx1250 (PRIMUS_TURBO_GFX1250) or gfx950 (PRIMUS_TURBO_GFX950)"
#endif

#if defined(__HIP_DEVICE_COMPILE__) &&                                                             \
    ((defined(PRIMUS_TURBO_ZERO_GFX1250) && !defined(__gfx1250__)) ||                              \
     (defined(PRIMUS_TURBO_ZERO_GFX950) && !defined(__gfx950__)))
#define PRIMUS_TURBO_ZERO_SKIP_PASS 1
#endif
