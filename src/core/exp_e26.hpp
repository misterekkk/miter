#pragma once

// E26 (experiment only): CatBoost's small-data mechanisms in miter's symmetric trees.
//
// MITER_EXP_E26 is a comma-separated list of tokens; unset or empty = off (bit-identical to main):
//   R   split-score noise as CatBoost's random_strength = 1: one draw per (candidate, threshold)
//       for axis and oblique candidates (the threshold is chosen on noisy scores), then a fresh
//       draw per candidate to compare candidates (categorical and CTR candidates get only this
//       second draw).
//   R1  only the per-candidate draw (E10's scheme, but per oblique direction, not per level).
//   Z   boosting starts from 0 instead of the class prior (binary, multiclass) or the weighted
//       mean (regression). Applies to every tree type.
//   U   classification split scores with unit hessians (the sample weight); leaf values stay
//       Newton (true hessians).
//
// Noise sd per tree, as CatBoost (and E10): random_strength * RMS(g) / sqrt(mean h) * decay, with
// decay = 1 / (1 + exp(round * learning_rate - ln n)). The noise is added on the scale of
// sqrt(level score), as CatBoost adds it to its Cosine score; under U, mean h = 1 and the scale is
// CatBoost's.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "core/exp_gate.hpp"
#include "core/rng.hpp"

namespace miter {

struct E26Flags {
    bool noise_bins = false; // R
    bool noise_cand = false; // R or R1
    bool zero_start = false; // Z
    bool unit_h = false;     // U
};

inline E26Flags parse_e26_flags(const char* raw) {
    E26Flags f;
    if (raw == nullptr) {
        return f;
    }
    const std::string s(raw);
    std::size_t i = 0;
    while (i <= s.size()) {
        const std::size_t j = std::min(s.find(',', i), s.size());
        const std::string tok = s.substr(i, j - i);
        if (tok == "R") {
            f.noise_bins = true;
            f.noise_cand = true;
        } else if (tok == "R1") {
            f.noise_cand = true;
        } else if (tok == "Z") {
            f.zero_start = true;
        } else if (tok == "U") {
            f.unit_h = true;
        } else if (!tok.empty()) {
            throw std::invalid_argument("Unknown MITER_EXP_E26 token: " + tok);
        }
        i = j + 1U;
    }
    return f;
}

// The switch as the current fit sees it: off when MITER_EXP_GATE does not admit the fit.
inline const E26Flags& e26_flags() {
    static const E26Flags flags = parse_e26_flags(std::getenv("MITER_EXP_E26"));
    static const E26Flags off{};
    return exp_gate_is_open() ? flags : off;
}

constexpr std::uint64_t kPurposeE26Noise = 0xE26E26ULL;
constexpr std::uint64_t kE26SecondDraw = 1023U; // sub-index of the per-candidate draw

// Candidate kinds in the noise id (id = kind << 40 | index).
constexpr std::uint64_t kE26Axis = 1U;
constexpr std::uint64_t kE26Cat = 2U;
constexpr std::uint64_t kE26Oblique = 3U;
constexpr std::uint64_t kE26Ctr = 4U;
constexpr std::uint64_t kE26ObliqueRefit = 5U;

struct ScoreNoise {
    double sd = 0.0;
    double parent_total =
        0.0;           // sum of the level's parent scores: gain + parent_total = level score
    bool bins = false; // per-threshold draws (token R)
    std::uint64_t seed = 0;
    std::uint64_t tree = 0;
    std::uint64_t level = 0;

    bool on() const noexcept { return sd > 0.0; }
    bool on_bins() const noexcept { return sd > 0.0 && bins; }

    static std::uint64_t id(std::uint64_t kind, std::uint64_t index) noexcept {
        return (kind << 40U) | index;
    }

    // Noisy gain: sqrt(level score) + sd * z, squared back with its sign, minus the parent total,
    // so a noisy gain compares with other noisy gains of the same level.
    double with(double gain, double z) const noexcept {
        const double s = std::sqrt(std::max(gain + parent_total, 0.0)) + sd * z;
        return s * std::abs(s) - parent_total;
    }

    // One draw keyed by (candidate, sub): the per-candidate draw.
    double apply(double gain, std::uint64_t cand_id, std::uint64_t sub) const noexcept {
        CounterRng rng(seed, tree, level, cand_id * 1024U + sub, kPurposeE26Noise);
        return with(gain, rng.next_normal());
    }

    // The per-threshold draws of one candidate: one stream, drawn in scan order.
    CounterRng bin_stream(std::uint64_t cand_id) const noexcept {
        return CounterRng(seed, tree, level, cand_id * 1024U, kPurposeE26Noise ^ 0xB1B1ULL);
    }
};

} // namespace miter
