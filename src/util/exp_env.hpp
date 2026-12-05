#pragma once

#include <cstdlib>
#include <string_view>

namespace miter {

/// Research switches read from the environment (`MITER_EXP_*`, off when unset). They are read
/// once per fit, never at prediction, and leave every default fit unchanged.

/// Whether switch `name` is on: set, non-empty and not "0".
inline bool exp_flag(const char* name) noexcept {
    const char* v = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
    return v != nullptr && *v != '\0' && std::string_view(v) != "0";
}

/// Integer value of switch `name` (`fallback` when unset, empty or not a number).
inline int exp_int(const char* name, int fallback) noexcept {
    const char* v = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || x < 0 || x > 1000000) {
        return fallback;
    }
    return static_cast<int>(x);
}

} // namespace miter
