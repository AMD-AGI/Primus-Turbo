/***************************************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 **************************************************************************************************/

// The host-side checks of the Zero* code: the subset of Primus-Turbo's primus_turbo/macros.h that
// zero/csrc uses, with the same names and messages, so primus_zero builds without Primus-Turbo.
#pragma once

#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace primus_turbo {

template <typename T, typename = typename std::enable_if<std::is_arithmetic<T>::value>::type>
inline std::string to_string_like(const T &val) {
    return std::to_string(val);
}

inline const std::string &to_string_like(const std::string &val) noexcept {
    return val;
}

constexpr const char *to_string_like(const char *val) noexcept {
    return val;
}

template <typename... Ts> inline std::string concat_strings(const Ts &...args) {
    std::string str;
    str.reserve(1024);
    (..., (str += to_string_like(args)));
    return str;
}

} // namespace primus_turbo

#define PRIMUS_TURBO_ERROR(...)                                                                    \
    do {                                                                                           \
        throw ::std::runtime_error(                                                                \
            ::primus_turbo::concat_strings(__FILE__ ":", __LINE__, " in function ", __func__,      \
                                           ": ", ::primus_turbo::concat_strings(__VA_ARGS__)));    \
    } while (false)

#define PRIMUS_TURBO_CHECK(expr, ...)                                                              \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            PRIMUS_TURBO_ERROR("Assertion failed: " #expr ". ",                                    \
                               ::primus_turbo::concat_strings(__VA_ARGS__));                       \
        }                                                                                          \
    } while (false)

#define PRIMUS_TURBO_CHECK_HIP(expr)                                                               \
    do {                                                                                           \
        const hipError_t status_PRIMUS_TURBO_CHECK_HIP = (expr);                                   \
        if (status_PRIMUS_TURBO_CHECK_HIP != hipSuccess) {                                         \
            PRIMUS_TURBO_ERROR("HIP Error: ", hipGetErrorString(status_PRIMUS_TURBO_CHECK_HIP));   \
        }                                                                                          \
    } while (false)
