#pragma once

// MITER_EXP_MC (research switch, off by default; notes/miter_v2/PORT_MC.md): how a shared
// multiclass tree (MulticlassTrees::Shared, or Auto at K >= 4) scores its splits.
//   unset / "0": the random-projection sketch (E24a SH_RP): one structure grown on
//                s_i = sum_k v_k g_ik with fresh Gaussian v and unit hessians each round.
//   "shex":      exact joint Newton scoring (E24 SH_EX, notes/mc_kxk/pilot_k3b): a split's gain is
//                sum_k [G_kL^2 / (H_kL + lam) + G_kR^2 / (H_kR + lam) - G_k^2 / (H_k + lam)] summed
//                over the leaves, with each class's own softmax hessian. The grower runs on K
//                stacked copies of the rows (position k n + i is row i with class k's g, h), each
//                class starting in its own root leaf (leaf id = k << depth | path), so every
//                per-leaf statistic of the engine (gain, UGAIN's noise, A1, BRD's wy, ...) is the
//                per-(class, leaf) one, and summing over leaves sums over classes too.
//
// Exact while K * 2^max_depth <= 65536 (16-bit leaf ids, core/leaf_id.hpp): every shared fit
// (K <= 64, depth <= 8: at most 16384 cells), so the sketch fallback (Python warns) is a hard
// limit that shared trees never reach (it was K * 2^depth <= 256 with 8-bit ids, notes/v3clean).
// Cost: K row passes per histogram (K histograms), where the sketch has one; the level's
// histogram buffers hold K x 2^(depth-1) cells (memory grows with K, see notes/v3clean).

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "core/leaf_id.hpp"

namespace miter::exp_mc {

enum class McMode { Sketch = 0, Exact = 1 };

/// Largest number of (class, leaf) cells of a stacked tree: the 16-bit leaf ids.
inline constexpr std::size_t kMaxStackedLeaves = kMaxLeafCells;

inline McMode mc_mode_from_env() {
    const char* raw = std::getenv("MITER_EXP_MC"); // NOLINT(concurrency-mt-unsafe)
    if (raw == nullptr || *raw == '\0' || std::strcmp(raw, "0") == 0) {
        return McMode::Sketch;
    }
    if (std::strcmp(raw, "shex") == 0) {
        return McMode::Exact;
    }
    throw std::invalid_argument(std::string("MITER_EXP_MC: unknown value '") + raw +
                                "' (expected 'shex' or unset)");
}

/// Whether K classes fit the stacked grower at this depth: K * 2^depth <= 65536.
inline bool exact_fits(std::size_t k_classes, std::size_t depth) noexcept {
    return depth <= 8U && (k_classes << depth) <= kMaxStackedLeaves;
}

} // namespace miter::exp_mc
