#pragma once

#include <cstdlib>

namespace miter {

/// Experiment switch (benchmarks/results/exp_e19b_oblique_sampled_prereg.md): an environment
/// variable set to "1". Read once per process at the first use; removed after the decision.
inline bool exp_flag(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

} // namespace miter
