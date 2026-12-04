#pragma once

// E27 (experiment only): honest split selection in miter's symmetric trees (after UnbiasedGBM,
// Zhang, Zhang, Li, IJCAI 2023, in its two-part form D1 = D2, the paper's best).
//
// MITER_EXP_E27, one token; unset or empty = off (bit-identical to main):
//   H   each tree splits its rows at random into halves A and B. Every level (candidate, threshold)
//       is chosen on A only. The level is kept only if its honest gain on B is > 0:
//         sum over children of G_A G_B / (H + lambda) - the same over the parents,
//       with H on all rows. Since E[G_A G_B] = E[G_A] E[G_B], a useless split has expected honest
//       gain 0, so the depth of each tree adapts to the data. Leaf values use all rows.
//   HN  the same choice on A, but every level is kept (no honest stop): separates the cost of
//       choosing on half the rows from the effect of the stop.
//   H1..H5  (E27b) as H, but the first k levels are always kept: the honest stop is tested only
//       from level k + 1 on. H0 would equal H. Guards interactions whose first split has a small
//       gain of its own.
// Leaf-wise trees are unchanged.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "core/exp_gate.hpp"

namespace miter {

struct E27Flags {
    bool honest = false;        // H or HN: choose on A
    bool stop = false;          // H: honest stop on B
    std::size_t min_depth = 0U; // E27b: levels kept without the stop test
};

inline E27Flags parse_e27_flags(const char* raw) {
    E27Flags f;
    if (raw == nullptr) {
        return f;
    }
    const std::string s(raw);
    if (s == "H") {
        f.honest = true;
        f.stop = true;
    } else if (s.size() == 2U && s[0] == 'H' && s[1] >= '1' && s[1] <= '5') {
        f.honest = true;
        f.stop = true;
        f.min_depth = static_cast<std::size_t>(s[1] - '0');
    } else if (s == "HN") {
        f.honest = true;
    } else if (!s.empty()) {
        throw std::invalid_argument("Unknown MITER_EXP_E27 value: " + s);
    }
    return f;
}

// The switch as the current fit sees it: off when MITER_EXP_GATE does not admit the fit.
inline const E27Flags& e27_flags() {
    static const E27Flags flags = parse_e27_flags(std::getenv("MITER_EXP_E27"));
    static const E27Flags off{};
    return exp_gate_is_open() ? flags : off;
}

// Row r of tree t is in B: a hash of (seed, tree, original row index), half the rows.
inline bool e27_in_b(std::uint64_t seed, std::uint64_t tree, std::uint64_t row) noexcept {
    std::uint64_t z = (seed * 0x9E3779B97F4A7C15ULL) ^
                      ((tree + 0xE27E27ULL) * 0xBF58476D1CE4E5B9ULL) ^
                      (row * 0x94D049BB133111EBULL);
    z ^= z >> 30U;
    z *= 0xBF58476D1CE4E5B9ULL;
    z ^= z >> 27U;
    z *= 0x94D049BB133111EBULL;
    z ^= z >> 31U;
    return (z & 1U) != 0U;
}

} // namespace miter
