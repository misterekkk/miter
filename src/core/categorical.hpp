#pragma once

#include <miter/model.hpp>
#include <miter/params.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/histogram.hpp"

namespace miter {

struct CatSplitCandidate {
    double gain = -std::numeric_limits<double>::infinity();
    // MITER_EXP_EBCAT=pool,share: this scan's raw tau_g^2 moment in noise units and its null
    // sampling variance (NaN when the table has no within-bin df), for the shared prior.
    double eb_rho = std::numeric_limits<double>::quiet_NaN();
    double eb_rho_var = std::numeric_limits<double>::quiet_NaN();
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
double ebcat_tau2(const HistBin* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
                  const std::int32_t* leaf_c, double v, double* m_out,
                  const double* v_leaf = nullptr) noexcept;

// MITER_EXP_EBCAT=pool: a two-level empirical-Bayes model of the (leaf, bin) cells of one level,
// theta_lb = m_l + alpha_b + gamma_lb: alpha_b ~ N(abar, tau_a^2) is the category's effect shared
// by every leaf of the level (a symmetric level applies one partition to all its leaves), gamma_lb
// ~ N(0, tau_g^2) its leaf-specific part; cell mean g / h has noise v_l / h. Moments
// (DerSimonian-Laird): tau_g^2 from the spread of a bin's cells around the bin's pooled mean
// (sum_b (cells of b - 1) df), then tau_a^2 from the spread of the pooled means D_b with noise
// 1 / sum_l 1 / (v_l / h_lb + tau_g^2) (bins - 1 df). The posterior mean of a cell is
// m_l + a_b + c_lb (d_lb - a_b), a_b = abar + tau_a^2 / (tau_a^2 + s_b) (D_b - abar),
// c_lb = tau_g^2 / (tau_g^2 + v_l / h_lb); its posterior variance (1 - c)^2 Var(alpha_b | data) +
// c v_l / h_lb. One leaf (the root) reduces to ebcat_tau2's model exactly (tau_g^2 = 0).
// Writes per cell (l * stride + b) the shrunken gradient sum h * posterior mean (gt_out) and the
// posterior variance of that sum (pv_out); cells with c <= 0 or h <= 0 get 0. m_out[l]: the leaf
// means. nv_out (optional): the sampling-noise variance of each shrunken cell sum with the
// shrinkage weights held fixed (MITER_EXP_EBCAT=unb; the leaf mean and abar taken as known).
// total_gate 1 (MITER_EXP_EBCAT=tot): tau_a^2 + tau_g^2 is the full table's single truncated
// moment estimate (the per-cell model's evidence gate), split by the two marginal moments.
// total_gate 2 ("totg"): only tau_g^2 comes from that split (a share of the total, which the full
// table knows far better than the 1-2 df per bin of the within-bin moment); tau_a^2 keeps its own.
// total_gate 3 ("share", with share != nullptr): tau_g^2 / vbar (vbar = the H-weighted mean of
// v_l) is the posterior mean of a normal-normal model over every table of the fit so far,
// rho_j ~ N(mu, omega^2), raw moment rho^_j ~ N(rho_j, V_j), V_j = 2 df_g / (W_g vbar)^2 (its null
// sampling variance): rho~ = mu + omega^2 / (omega^2 + V) (rho^ - mu), truncated at 0 once. mu and
// omega^2 are the DerSimonian-Laird moments of the earlier tables (EbVarShare); without a
// prior it is pool. raw_out (optional): {rho^, V} of this table (NaN when df_g = 0).
// Returns false (no evidence the categories differ: tau_a^2 = tau_g^2 = 0) or true.
struct EbVarShare {
    double mu = 0.0;
    double omega2 = 0.0;
};
bool ebcat_pool(const HistBin* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
                const std::int32_t* leaf_c, const double* v_leaf, double* m_out, double* gt_out,
                double* pv_out, double* nv_out = nullptr, int total_gate = 0,
                const EbVarShare* share = nullptr, double* raw_out = nullptr) noexcept;

// Running DerSimonian-Laird pool of the tables' raw tau_g^2 moments (MITER_EXP_EBCAT=share),
// updated in a fixed order (deterministic for any thread count).
// The random-effects mean needs sum_j 1 / (V_j + omega^2) (and with rho_j) at the current
// omega^2, which changes with every table. They are kept as power sums at an anchor a,
// A_k = sum (V_j + a)^-(k+1), B_k = sum rho_j (V_j + a)^-(k+1) (k < kTerms, updated in O(kTerms)
// per table), and evaluated by the series sum_k (-delta)^k A_k, delta = omega^2 - a, while
// |delta| <= kRatio min_j (V_j + a): truncation error <= kRatio^kTerms ~ 5e-20 relative, below
// double rounding. Otherwise the sums are rebuilt at a = omega^2 (O(n), exactly the direct sums
// in table order; omega^2 moves by O(1/n) per table, so this is O(1) amortised).
struct EbVarPool {
    static constexpr int kTerms = 16;
    static constexpr double kRatio = 0.0625;
    std::vector<double> rho; // the tables' raw moments rho^_j
    std::vector<double> var; // and their null sampling variances V_j
    double s1 = 0.0;         // sum 1 / V
    double s2 = 0.0;         // sum 1 / V^2
    double sx = 0.0;         // sum rho / V
    double sxx = 0.0;        // sum rho^2 / V
    double anchor = 0.0;     // a
    double min_va = std::numeric_limits<double>::infinity(); // min_j (V_j + a)
    double pa[kTerms] = {};                                  // A_k
    double pb[kTerms] = {};                                  // B_k
    std::size_t rebuilds = 0;
    void add(double r, double v);
    // The prior from the tables so far: omega^2 from the DerSimonian-Laird moment, mu the
    // random-effects mean (weights 1 / (V_j + omega^2)); false with fewer than 2 tables.
    [[nodiscard]] bool prior(EbVarShare& out) noexcept;

private:
    void accumulate(double r, double v) noexcept;
};

// MITER_EXP_EBCAT=unb: the sampling-noise variance of a per-cell shrunken sum h (m + B d) with the
// weight B = tau2 h / (tau2 h + v) held fixed, B^2 h v. G~^2 minus this is unbiased for the squared
// expected shrunken sum for any tau2, so the partition's score has null mean 0 even when the
// truncated moment estimate gives a spurious tau2 > 0 (as UGAIN's G^2 - Q for a fixed split).
inline double ebcat_noise_var(double h, double tau2, double v) noexcept {
    if (!(h > 0.0) || !(v > 0.0)) {
        return 0.0;
    }
    const double th = tau2 * h;
    const double b = th / (th + v);
    return b * b * h * v;
}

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
