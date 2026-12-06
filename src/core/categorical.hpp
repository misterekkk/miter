#pragma once

#include <miter/model.hpp>
#include <miter/params.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>

#include "core/histogram.hpp"

namespace miter {

struct CatSplitCandidate {
    double gain = -std::numeric_limits<double>::infinity();
    std::uint32_t feature = 0;
    CatBitset left_bitset;
    bool default_go_left = true;
    bool valid = false;
};

// MITER_EXP_EBCAT (research switch, off by default; notes/idcat/EBCAT_PREREG_DRAFT.md):
// empirical-Bayes (DerSimonian-Laird) shrinkage of the per-category gradient means before the
// grouped (partition) categorical search. Over the leaves l (one for leaf-wise trees, the level's
// leaves for symmetric trees) and the bins b with h_lb > 0, with leaf means m_l = G_l / H_l and
// the tree's noise variance v = sum g^2 / sum h:
//   D = sum h_lb (g_lb / h_lb - m_l)^2 / v, df = sum_l (bins of l - 1),
//   W = sum_l (H_l - sum_b h_lb^2 / H_l) / v, tau2 = max(0, (D - df) / W).
// Returns tau2 (0 when there is no evidence of between-category variance, or v <= 0) and the
// leaf means in m_out[l] (0 for skipped leaves). leaf_c == nullptr: every leaf counts; otherwise
// leaves with leaf_c[l] <= 0 are skipped. fh[l * stride + b], b < nb.
double ebcat_tau2(const HistBin* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
                  const std::int32_t* leaf_c, double v, double* m_out) noexcept;

// MITER_EXP_EBCAT: the shrunken gradient sum of one bin, h (m + B (g / h - m)) with
// B = tau2 / (tau2 + v / h) = tau2 h / (tau2 h + v). A bin with h <= 0 gets 0.
inline double ebcat_shrunk_g(double g, double h, double m, double tau2, double v) noexcept {
    if (!(h > 0.0)) {
        return 0.0;
    }
    const double base = h * m;
    const double th = tau2 * h;
    return base + (th / (th + v)) * (g - base);
}

/**
 * @brief Find the best K1 categorical split across all active categorical features.
 *
 * Uses zero heap allocations inside the hot loop (at most 255 codes per categorical feature).
 * ebcat_v >= 0: MITER_EXP_EBCAT is on with the tree's noise variance v (grouped search only).
 */
CatSplitCandidate find_best_cat_split(const FeatureHistLayout& layout, const HistBin* hist,
                                      double parent_g, double parent_h, std::int32_t parent_c,
                                      const Params& params, double ebcat_v = -1.0) noexcept;

} // namespace miter
