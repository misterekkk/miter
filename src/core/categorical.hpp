#pragma once

#include <miter/model.hpp>
#include <miter/params.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "core/exp_noise.hpp"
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
// v_leaf != nullptr (MITER_EXP_UGAIN=pq): leaf l's own noise variance v_leaf[l] (the level's
// posterior phi_l) in place of v, with the DerSimonian-Laird weights h / v_l:
//   tau2 = max(0, (sum h (g / h - m_l)^2 / v_l - df) / sum_l (H_l - sum h^2 / H_l) / v_l);
// leaves with v_l <= 0 are skipped.
// sh_r > 0 (MITER_EXP_SMALLH): each bin's h is its secant information exp_noise::sec_h(g, h, sh_r)
// (a bin of rows the model calls certain and gets wrong no longer adds ~ g^2 / h ~ 1 / h to D).
// sc_q (MITER_EXP_BRD=catsc; acts only with sh_r > 0): a bin's term of D is
// exp_noise::sc_2ll(g - h~ m, h, sh_r, c sh_hcap), twice its self-concordant log-likelihood gain,
// in place of the quadratic form h~ (g / h~ - m)^2 = (g - h~ m)^2 / h~, which is half of it for
// a confidently wrong bin (BRD v2.1 §6.2: x = R |G| / H large). The weights (m, W) keep h~.
double ebcat_tau2(const HistBin* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
                  const std::int32_t* leaf_c, double v, double* m_out,
                  const double* v_leaf = nullptr, double sh_r = 0.0, double sh_hcap = 0.0,
                  bool sc_q = false) noexcept;

// MITER_EXP_EBCAT with the Q channel (MITER_EXP_UGAIN): one leaf's noise variance per unit hessian
// from the spread within its categories, sum_b (Q_b - G_b^2 / n_b) n_b / H_b / (n - C_used), with
// Q_b the bin's sum of g^2 (qb[b].g). The leaf's total spread (phi_l, or sum g^2 / sum h) also
// holds the between-category signal that tau2 measures, which biased tau2 low (-6 % at 16 rows per
// level, -33 % at 3) and fired the tau2 = 0 gate too often (audit 2026-12-07 LEAF #3). Returns
// -1 when there is no within-category degree of freedom or the estimate is not positive.
// sh_r > 0 (MITER_EXP_SMALLH): H_b is the bin's secant information.
inline double ebcat_within_v(const HistBin* fb, const HistBin* qb, std::size_t nb,
                             double sh_r = 0.0, double sh_hcap = 0.0) noexcept {
    double ss = 0.0;
    std::int64_t n = 0;
    std::int64_t used = 0;
    for (std::size_t b = 0; b < nb; ++b) {
        if (fb[b].c > 0 && fb[b].h > 0.0) {
            const auto c = static_cast<double>(fb[b].c);
            const double within = qb[b].g - fb[b].g * fb[b].g / c;
            ss += (within > 0.0 ? within : 0.0) * c /
                  exp_noise::sec_h(fb[b].g, fb[b].h, sh_r, c * sh_hcap);
            n += fb[b].c;
            ++used;
        }
    }
    if (n - used < 1) {
        return -1.0;
    }
    const double v = ss / static_cast<double>(n - used);
    return (v > 0.0 && std::isfinite(v)) ? v : -1.0;
}
// MITER_EXP_EBCAT=ctr=trend: the DerSimonian-Laird estimate of an empirical-Bayes meta-regression
// for an ordered column (a CTR's bins). Per leaf l, the bin means y_b = g_b / h_b (b < nb, h_b > 0)
// are fitted by the h-weighted line m_l + beta_l (x_b - xbar_l) in the bins' positions x[b]; tau2
// is the variance of the true bin means around that line:
//   D = sum h (y_b - m_l - beta_l (x_b - xbar_l))^2 / v_l, df = sum_l (bins of l - p_l),
//   W = sum_l (H_l - sum h^2 / H_l - sum h^2 (x - xbar_l)^2 / Sxx_l) / v_l,
//   tau2 = max(0, (D - df) / W), Sxx_l = sum h (x - xbar_l)^2, p_l = 2 (1 when Sxx_l = 0, then
//   beta_l = 0). W is the meta-regression's trace of the weights minus the hat-matrix term.
// Out per leaf (0 for skipped leaves): m_out = G_l / H_l, beta_out, xbar_out, sxx_out. v_leaf[l]
// is leaf l's noise variance (leaves with v_l <= 0 count for the fit but not for tau2). The result
// does not change under an affine map of x. leaf_c as ebcat_tau2.
double ebcat_tau2_trend(const HistBin* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
                        const std::int32_t* leaf_c, const double* x, const double* v_leaf,
                        double* m_out, double* beta_out, double* xbar_out,
                        double* sxx_out) noexcept;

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
 * eb_own_prior (MITER_EXP_EBCAT's smooth token): a shrunken partition drops cat_smooth and cat_l2,
 * as in the symmetric learner (scan_sym_cat_feature).
 */
CatSplitCandidate find_best_cat_split(const FeatureHistLayout& layout, const HistBin* hist,
                                      double parent_g, double parent_h, std::int32_t parent_c,
                                      const Params& params, double ebcat_v = -1.0,
                                      bool eb_own_prior = false) noexcept;

} // namespace miter
