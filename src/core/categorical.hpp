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
    // MITER_EXP_CATROUTE (filled by cat_route_fill for the chosen split only): the codes with no
    // training rows where the split was chosen, and the probability that such a code goes left.
    // route_left < 0: not recorded (the switch is off).
    CatBitset absent_bitset;
    double route_left = -1.0;
};

// MITER_EXP_CATROUTE (research switch, off by default; notes/m1_routing/REPORT.md): routing of
// the categorical codes a split never saw in training. Modes: 0 = off (absent codes go to
// default_go_left, the larger-hessian side), 1 = "eb" (empirical Bayes, the proposal), 2 = "h"
// (training hessian mass), 3 = "lvl" (one unit per category cell). Unset / "0" = off, "1" / "eb",
// "h", "lvl"; throws std::invalid_argument on another value. Acts on symmetric and leaf-wise
// trees; training is unchanged (the split, its set and default_go_left are as without it), only
// the stored routing and prediction change.
inline constexpr int kCatRouteOff = 0;
inline constexpr int kCatRouteEb = 1;
inline constexpr int kCatRouteHessian = 2;
inline constexpr int kCatRouteLevels = 3;
inline constexpr int kCatRouteLevelHessian = 4; // "lvlh": cell h / n_c (each level its mean h)
inline constexpr int kCatRouteRare = 5;         // "rare": cell h / n_c^2 (rarer levels weigh more)
int catroute_mode_from_env();

// MITER_EXP_CATROUTE: fills c.absent_bitset (codes b < nb with no rows in any counted leaf) and
// c.route_left for a valid candidate c chosen on the histogram fh[l * stride + b] (b < nb) of
// n_leaves leaves (leaf_c == nullptr: all count; else leaves with leaf_c[l] <= 0 are skipped).
// An absent code's side is unknown: the split carries no information on it, so the row's value
// is the expectation over the side, P(left) = W_L / (W_L + W_R), where W_S sums a weight over the
// (leaf, category) cells with rows that the split sends to side S:
//   eb:  w = h / (1 + h tau2 / v_l)  (the cell's effective sample size under the random-effect
//        model theta_c ~ N(mu, tau2), noise v per unit hessian: the precision weight of the
//        best linear unbiased estimate of mu, the expected effect of a new category; tau2 from
//        ebcat_tau2 with the same v / v_leaf, so tau2 = 0 gives the hessian mass);
//   h:   w = h  (the training hessian mass: P(left) of a row of the node, C4.5 / TreeSHAP cover);
//   lvl: w = 1  (each category cell one draw: tau2 -> infinity).
// When W_L + W_R is not positive and finite, P(left) is 1 or 0 by default_go_left.
void cat_route_fill(CatSplitCandidate& c, const HistBin* fh, std::size_t n_leaves,
                    std::size_t stride, std::size_t nb, const std::int32_t* leaf_c, int mode,
                    double v, const double* v_leaf = nullptr) noexcept;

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
// v_leaf != nullptr (MITER_EXP_UGAIN=pq): leaf l's own noise variance v_leaf[l] (the level's
// posterior phi_l) in place of v, with the DerSimonian-Laird weights h / v_l:
//   tau2 = max(0, (sum h (g / h - m_l)^2 / v_l - df) / sum_l (H_l - sum h^2 / H_l) / v_l);
// leaves with v_l <= 0 are skipped.
double ebcat_tau2(const HistBin* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
                  const std::int32_t* leaf_c, double v, double* m_out,
                  const double* v_leaf = nullptr) noexcept;

// MITER_EXP_EBCAT with MITER_EXP_UGAIN: the posterior variance of a bin's shrunken gradient sum,
// v h B with B = tau2 h / (tau2 h + v) (the noise left in h * theta given the data). A partition's
// score is then its posterior expected gain, sum over children (G~^2 + V) / (H + lambda) minus the
// parent's: the same target (the true signal gain) that UGAIN's (G^2 - Q) estimates for a fixed
// split, so the EB-shrunken families compete with the others on one scale.
inline double ebcat_post_var(double h, double tau2, double v) noexcept {
    if (!(h > 0.0) || !(v > 0.0)) {
        return 0.0;
    }
    const double th = tau2 * h;
    return v * h * (th / (th + v));
}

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
