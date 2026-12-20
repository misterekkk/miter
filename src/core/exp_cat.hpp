#pragma once

// MITER_EXP_BRD=catanova (research switch, off by default; notes/miter_v2/PORT_CAT.md, piece 4b):
// the BRD v2.1 prototype's two-level ANOVA empirical-Bayes categorical family
// (notes/gemini_brd_v21/sim_brd_v21.py eval_cat_v21) with Gemini's 2026-12-10 fix A2
// (notes/gemini_handoff_2026-12-10/HANDOFF.md Entry 2, notes/gemfix/proto/e2patch.py
// eval_cat_v21_patched): for a self-concordant loss (R > 0) the ANOVA statistics Q_a and q_g are
// sums of the exact self-concordant 2LL (exp_noise::sc_2ll), and the secant information H~ is kept
// only in the DerSimonian-Laird denominators and the shrinkage weights (the prototype's secant
// quadratic form halved Q at large x). For R = 0 (squared loss) H~ = H and the prototype's
// original quadratic form is used (e2patch leaves R = 0 on the original function).
//
// Over the leaves l and the category bins b of one column, with per-(l, b) sums g, h, u (the
// nominal variance unit), L (the smoothness cap) and counts c, leaf sums G_l, H_l, U_l, L_l, C_l
// and the leaves' noise phi_l (Var(g) = phi u):
//   m_l = G_l / H_l, g~ = g - h m_l, h~ = sec_h(g~, h, L) (R > 0, else h),
//   alpha_l = H_l / U_l, w_l = alpha_l / phi_l, W_b = sum_l h~ w_l, G_b = sum_l g~ w_l;
//   the C active bins (W_b > 1e-12), mu = sum G_b / sum W_b;
//   Q_a = sum_b sc_2ll(sum_l (g~ - h mu), sum_l h, sum_l L) * (sum_l h w_l / sum_l h)  (R > 0)
//       = sum_b W_b (G_b / W_b - mu)^2                                                 (R = 0),
//   tau_a^2 = max(0, (Q_a - (C - 1)) / (sum W - sum W^2 / sum W)),
//   alpha_b = B_b (G_b / W_b - mu), B_b = tau_a^2 W_b / (tau_a^2 W_b + 1);
//   leaf x category interactions over the leaves with >= 2 valid cells:
//   q_g = sum_l w_l sum_b sc_2ll(g~ - h alpha_b, h, L)   (R = 0: sum h (g~ / h - alpha_b)^2),
//   w_g = sum_l w_l (sum h~ - sum h~^2 / sum h~), df_g = max(sum_l (cells_l - 1) - (C - 1), 0),
//   tau_g^2 = max(0, (q_g - df_g) / w_g);
//   lp = ln p of the ANOVA: chi2_{C-1}(Q_a), or with df_g >= 1 min(0, min(lp_main, lp_all) + ln 2)
//   with lp_all = chi2_{C-1+df_g}(Q_a + q_g); kappa4 > 0 (MITER_EXP_BRD=pbox) divides both by the
//   Pitman-Box factors (exact Gaussian identity at kappa4 = 0). catcomb: ln 2 -> ln(2 - r), the
//   exact null of the minimum of the two nested tests (combine_lp).
// tau_a^2 = tau_g^2 = 0: gated (the column enters Storey's list with lp, but has no partition).
// Otherwise the cells are shrunk, g_shr = h (m_l + alpha_b) + B_lb (g - h (m_l + alpha_b)) with
// B_lb = tau_g^2 h~ alpha_l / (tau_g^2 h~ alpha_l + phi_l); the bins are ordered by alpha_b, or,
// when only the interaction is present (tau_a^2 <= 1e-15, tau_g^2 > 0, > 1 leaf; use_svd), by the
// leading right singular vector of the leaf x bin matrix of standardized shrunk residuals (5 power
// steps from the bin of largest column norm). Every prefix of at most min(lim, C_act - 1) bins of
// that order, from both ends, is a partition; the best by the shrunk 2LL gain T_shr (sum over the
// splittable leaves of sc_2ll(left) + sc_2ll(right) - sc_2ll(parent)) is returned with its raw
// statistics (the noise nu, the information W, W_int and the leaves' chi-square c_tot, c_main).
// Leaves: split iff both children have >= min_c rows and H > 1e-12; a partition is refused if a
// child of any leaf has 1 .. min_c - 1 rows.
//
// Every sum runs in (leaf, bin) order; the only functions are exp_noise::sec_h / sc_2ll,
// exp_a1::log_chi2_sf and sqrt (no new libm calls; catcomb adds detm's exp / log / expm1 / lgamma).
// Sorting is stable with the bin index as tie break, so the result is the same on every platform
// and thread count.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "core/exp_fast.hpp"
#include "core/exp_lookelsewhere.hpp"
#include "core/exp_noise.hpp"
#include "core/exp_prof.hpp"

namespace miter::exp_cat {

inline constexpr double kLn2 = 0.69314718055994530942;
// catbin: floor of the Pitman-Box variance factor (kappa4 < 0 shrinks it; the exact variance is
// >= 0, the floor only guards the pooled-kappa4 approximation).
inline constexpr double kVaMin = 1e-12;

/// Inputs: per (leaf, bin) arrays of n_leaves * nb in leaf-major order ([l * nb + b]).
struct AnovaIn {
    std::size_t n_leaves = 0U;
    std::size_t nb = 0U;
    const double* hg = nullptr;
    const double* hh = nullptr;
    const double* hu = nullptr;
    const double* hL = nullptr;
    const std::int32_t* hc = nullptr;
    const double* leaf_g = nullptr;
    const double* leaf_h = nullptr;
    const double* leaf_u = nullptr;
    const double* leaf_L = nullptr;
    const std::int32_t* leaf_c = nullptr;
    const double* phi = nullptr;
    double R = 0.0;
    std::int32_t min_c = 1;
    bool use_svd = true;
    double kappa4 = 0.0;
    int lim = 32; // prefix length cap (the prototype's 32, the engine's max_cat_threshold)
    // MITER_EXP_BRD=catdf: the main-effect test on the EB-weighted statistic sum_b B_b q_b with
    // Satterthwaite's effective degrees of freedom (sum B)^2 / sum B^2 (see cat_anova).
    bool eff_df = false;
    // MITER_EXP_BRD=catpool: the leaf x category test spends degrees of freedom the way the EB
    // shrinks the levels (see cat_anova): a level pulled fully to the mean adds nothing to the
    // removed main effect, so its cells stay in the residual's degrees of freedom.
    bool pool_df = false;
    // MITER_EXP_BRD=catbin (needs catpool): the score form of the test for every loss (the
    // statistics and the EB moments G^2 / H on the raw hessian, as at R = 0; the partition gain
    // keeps the loss's R), referred to the scaled chi-square with its first two null moments:
    // E Q = df, Var Q = 2 df + kappa4 (sum 1 / n_c - (2 C - 1) / N) with n_c in rows and kappa4 the
    // level's pooled standardized excess kurtosis, its sign kept (the caller passes it; < 0 for
    // light-tailed residuals such as balanced binary labels). For squared loss with kappa4 >= 0
    // this is catpool with pbox. notes/catbin/REPORT.md.
    bool score = false;
    // MITER_EXP_BRD=catcomb (needs catanova): the main and the joint test combined by the exact
    // null of their minimum p-value under the nested model T = X + Y (combine_lp) instead of the
    // Bonferroni min + ln 2. notes/catcomb/REPORT.md.
    bool comb = false;
    // MITER_EXP_BRD=f8 (R6 F8, notes/astra_fix_r6/SPEC_CPP.md): Q_a in the pooled form
    // sum_b T(sum_l (g~ - h mu), H_b, L_b) sum_l h w_l / H_b also when the test is quadratic
    // (R = 0 or catbin's score form; T = G^2 / H there).
    bool f8 = false;
    // The target's variance scale (regression: Var(y); 1 otherwise): the floors on y-unit
    // variances (phi, tau^2, nu) are in units of vref and those on information (W = h / phi) in
    // 1 / vref, so a fit on y * s equals the fit on y (#57, V4 triage).
    double vref = 1.0;
};

struct AnovaOut {
    bool none = true;  // the prototype's None: fewer than 2 categories carry information
    bool gated = true; // no between-category variance (tau_a^2 = tau_g^2 = 0) or no partition
    double lp = 0.0;   // ln p of the ANOVA (Storey's list and the -ln p currency)
    double q_a = 0.0;  // main-effect statistic
    double q_g = 0.0;  // leaf x category statistic
    double df_g = 0.0; // its degrees of freedom
    int c_eff = 0;     // active categories
    double tau_a2 = 0.0;
    double tau_g2 = 0.0;
    bool svd = false;                 // the order came from the singular vector
    std::vector<std::uint16_t> order; // the bin order (ascending key)
    std::vector<std::uint8_t> left;   // nb flags: 1 = the bin is in the chosen prefix
    double T = 0.0;                   // shrunk 2LL gain of the partition (ranking statistic)
    double T_raw = 0.0;
    double nu = 0.0;
    double W = 0.0;
    double W_int = 0.0;
    double c_tot = 0.0;
    double c_main = 0.0;
    int s = 0;           // splittable leaves
    double h_left = 0.0; // total hessian of the prefix bins
};

// The prototype's sc_2ll_arr / secant_h_arr (H floored at 1e-30) on the engine's functions; a cap
// L > 0 gives the prototype's descent-lemma floor and secant cap. L <= 0 (sample weights, no cap
// known) keeps the engine's convention: no floor, no cap.
inline double sc2(double G, double H, double L, double R) noexcept {
    return exp_noise::sc_2ll(G, std::max(H, 1e-30), R, L);
}

inline double sech(double G, double H, double L, double R) noexcept {
    return exp_noise::sec_h(G, std::max(H, 1e-30), R, L);
}

// MITER_EXP_BRD=catcomb (needs catanova; notes/catcomb): the main-effect test and the joint test
// combined by the exact null of their minimum p-value. The joint statistic T contains the main one
// X: T = X + Y, Y the leaf x category increment, independent of X under the null (exact for a
// Gaussian projection). X / va ~ chi2_{df_a / va} and T / vt ~ chi2_{df_t / vt} (the tests' scaled
// chi-squares); Y gets the difference of their moments: E Y = df_y = df_t - df_a,
// Var Y = 2 (df_t vt - df_a va) = 2 df_y vy. With p_m = min(p_main, p_all) and the critical values
// a = va chi2^-1(p_m), b = vt chi2^-1(p_m) (one of them the observed statistic):
//   P(min <= p_m) = p_m (2 - r), r = P(X >= a, X + Y >= b) / p_m
//                 = [P(X >= max(a, b)) + int_a^b f_X(x) P(Y >= b - x) dx] / p_m,
// so the Bonferroni ln 2 becomes ln(2 - r), r in [0, 1] the null chance that the joint test also
// rejects when the main test does. df_y <= 0 (levels nested in the leaves) or vy <= 0: no nesting,
// the Bonferroni ln 2 stays. notes/catcomb/comb.py is the numpy reference (same steps).
inline constexpr int kCombNgl = 32;
// Gauss-Legendre nodes and weights on [0, 1] (numpy leggauss(32), mapped).
inline constexpr double kCombGlU[kCombNgl] = {
    0.001368069075259215, 0.007194244227365865, 0.017618872206246805, 0.03254696203113017,
    0.051839422116973954, 0.07531619313371501,  0.10275810201602881,  0.13390894062985514,
    0.16847786653489238,  0.20614212137961885,  0.24655004553388532,  0.28932436193468236,
    0.33406569885893617,  0.38035631887393145,  0.42776401920860174,  0.4758461671561308,
    0.5241538328438692,   0.5722359807913983,   0.6196436811260685,   0.6659343011410639,
    0.7106756380653176,   0.7534499544661146,   0.7938578786203812,   0.8315221334651076,
    0.8660910593701449,   0.8972418979839711,   0.924683806866285,    0.948160577883026,
    0.9674530379688698,   0.9823811277937532,   0.9928057557726342,   0.9986319309247408};
inline constexpr double kCombGlW[kCombNgl] = {
    0.003509305004735181, 0.008137197365453243, 0.012696032654631364, 0.017136931456510816,
    0.021417949011113463, 0.02549902963118798,  0.02934204673926773,  0.0329111113881808,
    0.0361728970544241,   0.03909694789353506,  0.04165596211347331,  0.04382604650220184,
    0.045586939347881855, 0.04692219954040219,  0.0478193600396373,   0.04827004425736379,
    0.04827004425736379,  0.0478193600396373,   0.04692219954040219,  0.045586939347881855,
    0.04382604650220184,  0.04165596211347331,  0.03909694789353506,  0.0361728970544241,
    0.0329111113881808,   0.02934204673926773,  0.02549902963118798,  0.021417949011113463,
    0.017136931456510816, 0.012696032654631364, 0.008137197365453243, 0.003509305004735181};
// The quadrature's bulk / tail split: mode + 4 sd of the main chi-square (numerics, not a test
// threshold; |r - adaptive quadrature| <= 5e-5 on 300 random configurations, notes/catcomb).
inline constexpr double kCombKsd = 4.0;

// 12-point Gauss-Legendre nodes and weights on [0, 1] for MITER_EXP_FAST=catfast.
inline constexpr int kCombNgl12 = 12;
inline constexpr double kCombGlU12[kCombNgl12] = {
    0.0092196828766403782, 0.047941371814762601, 0.11504866290284765, 0.20634102285669126,
    0.31608425050090994,   0.43738329574426554,  0.56261670425573451, 0.68391574949909006,
    0.79365897714330869,   0.88495133709715235,  0.95205862818523745, 0.99078031712335957};
inline constexpr double kCombGlW12[kCombNgl12] = {
    0.02358766819325564, 0.05346966299765938, 0.08003916427167318, 0.10158371336153295,
    0.11674626826917744, 0.12457352290670148, 0.12457352290670148, 0.11674626826917744,
    0.10158371336153295, 0.08003916427167318, 0.05346966299765938, 0.02358766819325564};

inline double log_chi2_pdf(double dof, double c) noexcept {
    const double a = 0.5 * dof;
    return -0.5 * c + (a - 1.0) * detm::log_det(c) - a * kLn2 - detm::lgamma_det(a);
}

inline double log_chi2_pdf_pre(double a, double norm_c, double c) noexcept {
    return -0.5 * c + (a - 1.0) * detm::log_det(c) - norm_c;
}

/// Returns true if [lm, min(0, lm + ln 2)] straddles any Storey threshold (0.01, 0.05, 0.10, 0.25,
/// 0.50). When gated (tau_a2 == 0 && tau_g2 == 0), combine_lp only changes Storey counts or a
/// near-best candidate's -ln p.
inline bool straddles_storey(double lm) noexcept {
    static constexpr double kThr[5] = {
        -4.60517018598809137, // ln(0.01)
        -2.99573227355399099, // ln(0.05)
        -2.30258509299404568, // ln(0.10)
        -1.38629436111989062, // ln(0.25)
        -0.69314718055994531, // ln(0.50)
    };
    const double hi = std::min(0.0, lm + kLn2);
    for (int i = 0; i < 5; ++i) {
        if (lm <= kThr[i] && kThr[i] <= hi) {
            return true;
        }
    }
    return false;
}

/// c with ln P(chi2_dof > c) = lp (lp < 0): bracket by doubling, then Newton on ln sf kept inside
/// the bracket (bisection when a step leaves it).
inline double chi2_isf_log(double dof, double lp) noexcept {
    double lo = 0.0;
    double hi = std::max(dof, 1.0);
    for (int i = 0; i < 2000; ++i) {
        if (exp_a1::log_chi2_sf(dof, hi) <= lp) {
            break;
        }
        lo = hi;
        hi *= 2.0;
    }
    double c = 0.5 * (lo + hi);
    for (int i = 0; i < 200; ++i) {
        const double ls = exp_a1::log_chi2_sf(dof, c);
        const double g = ls - lp;
        if (g > 0.0) {
            lo = c;
        } else {
            hi = c;
        }
        const double dg = -detm::exp_det(log_chi2_pdf(dof, c) - ls);
        double cn = (dg < 0.0) ? c - g / dg : 0.5 * (lo + hi);
        if (!(lo < cn && cn < hi)) {
            cn = 0.5 * (lo + hi);
        }
        if (std::fabs(cn - c) <= 1e-14 * c || hi - lo <= 1e-14 * hi) {
            return cn;
        }
        c = cn;
    }
    return c;
}

/// r of the nested model (see above); a negative value: the model does not apply.
inline double comb_r(double df_a, double va, double qa, double lp1, double df_t, double vt,
                     double qt, double lp2, bool fast = false) noexcept {
    const double lm = std::min(lp1, lp2);
    const double df_y = df_t - df_a;
    if (!(df_y > 0.0)) {
        return -1.0;
    }
    const double vy = (df_t * vt - df_a * va) / df_y;
    if (!(vy > 0.0)) {
        return -1.0;
    }
    const double ka = df_a / va;
    const double kt = df_t / vt;
    const double ky = df_y / vy;
    const double a = (lp1 <= lp2) ? qa : va * chi2_isf_log(ka, lm);
    const double b = (lp1 <= lp2) ? vt * chi2_isf_log(kt, lm) : qt;
    if (a >= b) {
        return 1.0;
    }
    const double a1 = a / va;
    const double b1 = b / va;
    double r = detm::exp_det(exp_a1::log_chi2_sf(ka, b1) - lm);
    // int_{a1}^{b1} f_ka(x) P(Y >= b - va x) dx / p_m in the main test's chi-square units: the bulk
    // [a1, c] on plain Gauss-Legendre, the tail [c, b1] after x = c - ln(1 - u E) / lam (takes out
    // the density's exponential decay at its log-slope lam at c, the slowest rate beyond c).
    const double ha = 0.5 * ka;
    const double norm_a = ha * kLn2 + detm::lgamma_det(ha);
    const auto g = [&](double x) {
        const double lpdf = fast ? log_chi2_pdf_pre(ha, norm_a, x) : log_chi2_pdf(ka, x);
        return detm::exp_det(lpdf - lm + exp_a1::log_chi2_sf(ky, (b - va * x) / vy));
    };
    const int ngl = fast ? kCombNgl12 : kCombNgl;
    const double* gl_u = fast ? kCombGlU12 : kCombGlU;
    const double* gl_w = fast ? kCombGlW12 : kCombGlW;
    const double mode = std::max(ka - 2.0, 0.0);
    const double c = std::min(b1, std::max(a1, mode + kCombKsd * std::sqrt(2.0 * ka)));
    if (c > a1) {
        double s = 0.0;
        for (int i = 0; i < ngl; ++i) {
            s += gl_w[i] * g(a1 + (c - a1) * gl_u[i]);
        }
        r += s * (c - a1);
    }
    if (b1 > c) {
        const double lam = (ka > 2.0) ? 0.5 - (0.5 * ka - 1.0) / c : 0.5;
        const double e = -detm::expm1_det(-lam * (b1 - c));
        double s = 0.0;
        for (int i = 0; i < ngl; ++i) {
            const double q = 1.0 - gl_u[i] * e;
            const double x = c - detm::log_det(q) / lam;
            s += gl_w[i] * g(x) * (e / (q * lam));
        }
        r += s;
    }
    return std::min(std::max(r, 0.0), 1.0);
}

/// catanova's lp from precomputed (lp1, lp2) or computed on demand.
inline double combine_lp_pre(double df_a, double va, double qa, double lp1, double df_t, double vt,
                             double qt, double lp2, bool comb, bool gated = false) noexcept {
    const double lm = std::min(lp1, lp2);
    if (!comb) {
        return std::min(0.0, lm + kLn2);
    }
    if (!(df_a > 0.0)) {
        return std::min(0.0, lm);
    }
    if (!(lm < 0.0)) {
        return std::min(0.0, lm + kLn2);
    }
    const bool fast = exp_fast::cfg().catfast;
    if (fast && gated && !straddles_storey(lm)) {
        // When gated (tau_a2 == 0 && tau_g2 == 0), the column cannot be selected for splitting;
        // if [lm, min(0, lm + ln 2)] does not straddle any Storey threshold, the exact ln(2-r)
        // offset cannot change Storey counts (only max_u could differ slightly if this gated col
        // were the global winner; guard very strong gated signals lm < -6.0 just in case).
        if (lm > -6.0) {
            return std::min(0.0, lm + kLn2);
        }
    }
    exp_prof::ScopedTimer prof_t(exp_prof::global().cat_comb_ns);
    if (exp_prof::enabled()) {
        ++exp_prof::global().cat_comb_calls;
    }
    const double r = comb_r(df_a, va, qa, lp1, df_t, vt, qt, lp2, fast);
    if (r < 0.0) {
        return std::min(0.0, lm + kLn2);
    }
    return std::min(0.0, lm + detm::log_det(2.0 - r));
}

/// catanova's lp from the main test (df_a, va, qa) and the joint test (df_t, vt, qt), the joint
/// test present. comb = false: today's Bonferroni min(0, min(lp_main, lp_all) + ln 2).
inline double combine_lp(double df_a, double va, double qa, double df_t, double vt, double qt,
                         bool comb) noexcept {
    const double lp1 = (df_a > 0.0) ? exp_a1::log_chi2_sf(df_a / va, qa / va) : 0.0;
    const double lp2 = exp_a1::log_chi2_sf(df_t / vt, qt / vt);
    return combine_lp_pre(df_a, va, qa, lp1, df_t, vt, qt, lp2, comb, false);
}

struct CatAnovaScratch {
    std::vector<std::int64_t> tot_c;
    std::vector<std::uint16_t> used;
    std::vector<double> m_l, alpha_leaf, inv_v;
    std::vector<double> g_cent, hh_dl;
    std::vector<double> w_cat, g_cat;
    std::vector<std::uint8_t> act;
    std::vector<double> q_bin, alpha_hat;
    std::vector<std::uint8_t> valid;
    std::vector<int> u_cnt;
    std::vector<double> n_cell, n_cat;
    std::vector<double> g_shr, lg_shr;
    std::vector<double> key, rm, cn, v, uv, vn;
    std::vector<std::size_t> idx;
    std::vector<double> gl_s, hl, ll, gl_raw, ul;
    std::vector<std::int64_t> cl;
};

inline AnovaOut cat_anova_impl(const AnovaIn& in);

/// Fast entry when caller already guarantees empty leaves (leaf_c <= 0) are zeroed.
inline AnovaOut cat_anova_clean(const AnovaIn& in) {
    exp_prof::ScopedTimer prof_t(exp_prof::global().cat_anova_ns);
    if (exp_prof::enabled()) {
        ++exp_prof::global().cat_anova_calls;
    }
    return cat_anova_impl(in);
}

/// The ANOVA over the leaves' cells. A leaf without rows (leaf_c <= 0) carries nothing: its cells
/// are read as zeros whatever the caller's buffer holds there (the engine's histogram build never
/// writes an empty leaf's cells, so they hold stale, thread-count dependent values; issue #36).
inline AnovaOut cat_anova(const AnovaIn& in) {
    exp_prof::ScopedTimer prof_t(exp_prof::global().cat_anova_ns);
    if (exp_prof::enabled()) {
        ++exp_prof::global().cat_anova_calls;
    }
    const std::size_t nl = in.n_leaves;
    const std::size_t nb = in.nb;
    bool dirty = false;
    for (std::size_t l = 0; l < nl && !dirty; ++l) {
        if (in.leaf_c[l] > 0) {
            continue;
        }
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t i = l * nb + b;
            if (in.hc[i] != 0 || in.hg[i] != 0.0 || in.hh[i] != 0.0 || in.hu[i] != 0.0 ||
                in.hL[i] != 0.0) {
                dirty = true;
                break;
            }
        }
    }
    if (!dirty) {
        return cat_anova_impl(in);
    }
    std::vector<double> hg(in.hg, in.hg + nl * nb);
    std::vector<double> hh(in.hh, in.hh + nl * nb);
    std::vector<double> hu(in.hu, in.hu + nl * nb);
    std::vector<double> hL(in.hL, in.hL + nl * nb);
    std::vector<std::int32_t> hc(in.hc, in.hc + nl * nb);
    for (std::size_t l = 0; l < nl; ++l) {
        if (in.leaf_c[l] > 0) {
            continue;
        }
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t i = l * nb + b;
            hg[i] = hh[i] = hu[i] = hL[i] = 0.0;
            hc[i] = 0;
        }
    }
    AnovaIn clean = in;
    clean.hg = hg.data();
    clean.hh = hh.data();
    clean.hu = hu.data();
    clean.hL = hL.data();
    clean.hc = hc.data();
    return cat_anova_impl(clean);
}

inline AnovaOut cat_anova_impl(const AnovaIn& in) {
    AnovaOut out;
    const std::size_t nl = in.n_leaves;
    const std::size_t nb = in.nb;
    const double R = in.R;
    // catbin: the ANOVA's statistics and EB moments in the score (quadratic) form G^2 / H on the
    // raw hessian, i.e. at R = 0 (for R = 0 nothing changes); the partition gain keeps R.
    const double Ra = in.score ? 0.0 : R;
    const auto at = [nb](std::size_t l, std::size_t b) { return l * nb + b; };
    const bool fast_s = exp_fast::cfg().catfast;
    thread_local CatAnovaScratch tls_sc;
    CatAnovaScratch local_sc;
    CatAnovaScratch& sc = fast_s ? tls_sc : local_sc;
    auto& tot_c = sc.tot_c;
    tot_c.assign(nb, 0);
    for (std::size_t l = 0; l < nl; ++l) {
        if (fast_s && in.leaf_c[l] <= 0) {
            continue;
        }
        for (std::size_t b = 0; b < nb; ++b) {
            tot_c[b] += in.hc[at(l, b)];
        }
    }
    auto& used = sc.used;
    used.clear();
    for (std::size_t b = 0; b < nb; ++b) {
        if (tot_c[b] > 0) {
            used.push_back(static_cast<std::uint16_t>(b));
        }
    }
    const std::size_t c_act = used.size();
    if (c_act < 2U) {
        return out;
    }
    auto& m_l = sc.m_l;
    auto& alpha_leaf = sc.alpha_leaf;
    auto& inv_v = sc.inv_v;
    m_l.resize(nl);
    alpha_leaf.resize(nl);
    inv_v.resize(nl);
    for (std::size_t l = 0; l < nl; ++l) {
        m_l[l] = (in.leaf_h[l] > 0.0) ? in.leaf_g[l] / std::max(in.leaf_h[l], 1e-30) : 0.0;
        alpha_leaf[l] = (in.leaf_u[l] > 0.0 && in.leaf_h[l] > 0.0)
                            ? in.leaf_h[l] / std::max(in.leaf_u[l], 1e-30)
                            : 1.0;
        inv_v[l] = (in.phi[l] > 0.0) ? alpha_leaf[l] / std::max(in.phi[l], 1e-30 * in.vref) : 0.0;
    }
    const std::size_t nc = nl * nb;
    auto& g_cent = sc.g_cent;
    auto& hh_dl = sc.hh_dl;
    g_cent.resize(nc);
    hh_dl.resize(nc);
    for (std::size_t l = 0; l < nl; ++l) {
        if (fast_s && in.leaf_c[l] <= 0) {
            std::fill_n(g_cent.data() + l * nb, nb, 0.0);
            std::fill_n(hh_dl.data() + l * nb, nb, 0.0);
            continue;
        }
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t i = at(l, b);
            g_cent[i] = in.hg[i] - in.hh[i] * m_l[l];
            if (Ra > 0.0) {
                hh_dl[i] =
                    (in.hc[i] > 0 && in.hh[i] > 0.0) ? sech(g_cent[i], in.hh[i], in.hL[i], R) : 0.0;
            } else {
                hh_dl[i] = in.hh[i];
            }
        }
    }
    auto& w_cat = sc.w_cat;
    auto& g_cat = sc.g_cat;
    w_cat.assign(nb, 0.0);
    g_cat.assign(nb, 0.0);
    for (std::size_t l = 0; l < nl; ++l) {
        if (fast_s && in.leaf_c[l] <= 0) {
            continue;
        }
        for (std::size_t b = 0; b < nb; ++b) {
            w_cat[b] += hh_dl[at(l, b)] * inv_v[l];
            g_cat[b] += g_cent[at(l, b)] * inv_v[l];
        }
    }
    auto& act = sc.act;
    act.assign(nb, 0U);
    int c_eff = 0;
    double sum_w = 0.0;
    double sum_g = 0.0;
    double sum_w2 = 0.0;
    for (std::size_t b = 0; b < nb; ++b) {
        if (w_cat[b] > 1e-12 / in.vref) {
            act[b] = 1U;
            ++c_eff;
            sum_w += w_cat[b];
            sum_g += g_cat[b];
            sum_w2 += w_cat[b] * w_cat[b];
        }
    }
    if (c_eff < 2) {
        return out;
    }
    out.none = false;
    out.c_eff = c_eff;
    const double mu_a = sum_g / sum_w;
    double q_a = 0.0;
    auto& q_bin = sc.q_bin;
    q_bin.assign(nb, 0.0); // catdf: each bin's share of Q_a
    if (Ra > 0.0 || in.f8) {
        // Fix A2: each bin's exact self-concordant 2LL about the weighted mean (f8: also the
        // quadratic G^2 / H at Ra = 0).
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] == 0U) {
                continue;
            }
            double gs = 0.0;
            double hs = 0.0;
            double ls = 0.0;
            double hw = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                const std::size_t i = at(l, b);
                gs += g_cent[i] - in.hh[i] * mu_a;
                hs += in.hh[i];
                ls += in.hL[i];
                hw += in.hh[i] * inv_v[l];
            }
            const double iv = (hs > 1e-18) ? hw / std::max(hs, 1e-30) : 0.0;
            q_bin[b] = sc2(gs, hs, ls, Ra) * iv;
            q_a += q_bin[b];
        }
    } else {
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] != 0U) {
                const double y = g_cat[b] / w_cat[b];
                q_bin[b] = w_cat[b] * (y - mu_a) * (y - mu_a);
                q_a += q_bin[b];
            }
        }
    }
    const double denom_a = sum_w - sum_w2 / sum_w;
    const double tau_a2 =
        (denom_a > 0.0) ? std::max(0.0, (q_a - (static_cast<double>(c_eff) - 1.0)) / denom_a) : 0.0;
    auto& alpha_hat = sc.alpha_hat;
    alpha_hat.assign(nb, 0.0);
    for (std::size_t b = 0; b < nb; ++b) {
        if (act[b] != 0U) {
            const double ba = (tau_a2 * w_cat[b]) / std::max(tau_a2 * w_cat[b] + 1.0, 1e-30);
            alpha_hat[b] = ba * (g_cat[b] / std::max(w_cat[b], 1e-30 / in.vref) - mu_a);
        }
    }
    // catpool: each level's share of the shrunk main effect's degrees of freedom,
    // kappa_b = (2 B_b - B_b^2) (1 - W_b / sum W) (the trace of the EB fit's hat matrix about the
    // weighted mean: C - 1 when every B_b = 1, 0 when every level is pulled to the mean), and the
    // matching share of Q_a, sum_b (2 B_b - B_b^2) q_b (= Q_a - the residual of the shrunk fit).
    double df_a_shr = 0.0;
    double q_a_shr = 0.0;
    if (in.pool_df) {
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] == 0U) {
                continue;
            }
            const double ba = (tau_a2 * w_cat[b]) / std::max(tau_a2 * w_cat[b] + 1.0, 1e-30);
            const double k = 2.0 * ba - ba * ba;
            df_a_shr += k * (1.0 - w_cat[b] / sum_w);
            q_a_shr += k * q_bin[b];
        }
    }
    double tau_g2 = 0.0;
    double q_g = 0.0;
    double df_g = 0.0;
    auto& valid = sc.valid;
    valid.assign(nc, 0U);
    if (nl > 1U) {
        auto& u_cnt = sc.u_cnt;
        u_cnt.assign(nl, 0);
        bool any_l = false;
        for (std::size_t l = 0; l < nl; ++l) {
            for (std::size_t b = 0; b < nb; ++b) {
                const std::size_t i = at(l, b);
                valid[i] = (in.hc[i] > 0 && hh_dl[i] > 0.0 && in.phi[l] > 0.0 && in.leaf_c[l] > 0)
                               ? 1U
                               : 0U;
                u_cnt[l] += valid[i];
            }
            any_l = any_l || u_cnt[l] >= 2;
        }
        if (any_l) {
            double w_g = 0.0;
            double dsum = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                if (u_cnt[l] < 2) {
                    continue;
                }
                double ql = 0.0;
                double hl = 0.0;
                double hl2 = 0.0;
                for (std::size_t b = 0; b < nb; ++b) {
                    const std::size_t i = at(l, b);
                    if (valid[i] == 0U) {
                        continue;
                    }
                    if (Ra > 0.0) {
                        ql += sc2(g_cent[i] - in.hh[i] * alpha_hat[b], in.hh[i], in.hL[i], R);
                    } else {
                        const double r = g_cent[i] / std::max(hh_dl[i], 1e-30) - alpha_hat[b];
                        ql += hh_dl[i] * r * r;
                    }
                    hl += hh_dl[i];
                    hl2 += hh_dl[i] * hh_dl[i];
                }
                q_g += ql * inv_v[l];
                w_g += (hl - hl2 / std::max(hl, 1e-30)) * inv_v[l];
                dsum += static_cast<double>(u_cnt[l] - 1);
            }
            // catpool: q_g is the residual of the SHRUNK main effect, so it keeps the degrees of
            // freedom the shrinkage did not spend: sum_l (cells_l - 1) - sum_b kappa_b.
            df_g = std::max(dsum - (in.pool_df ? df_a_shr : static_cast<double>(c_eff) - 1.0), 0.0);
            if (df_g >= 1.0 && w_g > 0.0) {
                tau_g2 = std::max(0.0, (q_g - df_g) / w_g);
            }
        }
    }
    // catdf: rare levels carry little information, and their EB weight B_b says how much. The
    // main-effect statistic sum_b B_b q_b (each q_b ~ chi2_1-like under the null) is referred to
    // Satterthwaite's scaled chi-square: scale sum B^2 / sum B, degrees of freedom (sum B)^2 /
    // sum B^2 (C - 1 when every B_b is equal, fewer when rare levels are shrunk away). No main
    // effect (tau_a^2 = 0, every B_b = 0): statistic and degrees of freedom 0.
    double df_a = static_cast<double>(c_eff) - 1.0;
    double q_a_t = q_a;
    if (in.eff_df) {
        double sb = 0.0;
        double sb2 = 0.0;
        double qw = 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] == 0U) {
                continue;
            }
            const double ba = (tau_a2 * w_cat[b]) / std::max(tau_a2 * w_cat[b] + 1.0, 1e-30);
            sb += ba;
            sb2 += ba * ba;
            qw += ba * q_bin[b];
        }
        if (sb2 > 0.0) {
            df_a = std::min(sb * sb / sb2, static_cast<double>(c_eff) - 1.0);
            q_a_t = qw / (sb2 / sb);
        } else {
            df_a = 0.0;
            q_a_t = 0.0;
        }
    }
    // The joint (main + leaf x category) test. catpool: the shrunk main effect's share plus the
    // residual of the shrunk fit, on its df_a_shr + df_g degrees of freedom (= sum_l (cells_l - 1),
    // the full within-leaf level test). Without it, the unshrunk Q_a (C - 1) plus the residual of
    // the shrunk fit counts the shrunk-away part of the main effect twice (null p-values far too
    // small at depth >= 1; notes/catpool/calib_null.txt).
    const double df_tot = in.pool_df ? df_a_shr + df_g : df_a + df_g;
    const double q_tot = in.pool_df ? q_a_shr + q_g : q_a_t + ((df_g >= 1.0) ? q_g : 0.0);
    double lp = 0.0;
    if (in.kappa4 > 0.0 || in.score) {
        // Pitman-Box: Var_H0(Q) = 2 df + kappa4 (sum 1 / n_c - (2 C - 1) / N).
        auto& n_cell = sc.n_cell;
        auto& n_cat = sc.n_cat;
        n_cell.resize(nc);
        n_cat.assign(nb, 0.0);
        for (std::size_t l = 0; l < nl; ++l) {
            if (fast_s && in.leaf_c[l] <= 0) {
                std::fill_n(n_cell.data() + l * nb, nb, 0.0);
                continue;
            }
            for (std::size_t b = 0; b < nb; ++b) {
                const std::size_t i = at(l, b);
                // catbin: cell sizes in rows (the Pitman-Box term kappa4 / n_c is a cell's
                // fourth cumulant over its variance squared for rows of equal variance).
                n_cell[i] = (!in.score && in.hc[i] > 0 && in.hu[i] > 0.0)
                                ? in.hh[i] * in.hh[i] / std::max(in.hu[i], 1e-30)
                                : static_cast<double>(in.hc[i]);
                n_cat[b] += n_cell[i];
            }
        }
        double n_tot = 0.0;
        double inv_na = 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] != 0U) {
                n_tot += n_cat[b];
                inv_na += 1.0 / std::max(n_cat[b], 1.0);
            }
        }
        n_tot = std::max(n_tot, 1.0);
        inv_na -= (2.0 * c_eff - 1.0) / n_tot;
        const double va =
            std::max(1.0 + in.kappa4 * std::max(inv_na, 0.0) / std::max(2.0 * df_a, 1e-12), kVaMin);
        const double lp_main = (df_a > 0.0) ? exp_a1::log_chi2_sf(df_a / va, q_a_t / va) : 0.0;
        if (df_g >= 1.0) {
            double inv_nt = 0.0;
            double sub = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                double n_leaf = 0.0;
                double c_leaf = 0.0;
                for (std::size_t b = 0; b < nb; ++b) {
                    const std::size_t i = at(l, b);
                    const bool vc =
                        in.hc[i] > 0 && hh_dl[i] > 0.0 && in.phi[l] > 0.0 && in.leaf_c[l] > 0;
                    if (vc) {
                        n_leaf += n_cell[i];
                        c_leaf += 1.0;
                        inv_nt += 1.0 / std::max(n_cell[i], 1.0);
                    }
                }
                if (n_leaf > 0.0) {
                    sub += (2.0 * c_leaf - 1.0) / std::max(n_leaf, 1.0);
                }
            }
            inv_nt -= sub;
            const double vt = std::max(
                1.0 + in.kappa4 * std::max(inv_nt, 0.0) / std::max(2.0 * df_tot, 1e-12), kVaMin);
            const double lp_all = exp_a1::log_chi2_sf(df_tot / vt, q_tot / vt);
            lp = in.comb ? combine_lp_pre(df_a, va, q_a_t, lp_main, df_tot, vt, q_tot, lp_all, true,
                                          tau_a2 <= 0.0 && tau_g2 <= 0.0)
                         : std::min(0.0, std::min(lp_main, lp_all) + kLn2);
        } else {
            lp = lp_main;
        }
    } else {
        const double lp_main = (df_a > 0.0) ? exp_a1::log_chi2_sf(df_a, q_a_t) : 0.0;
        if (df_g >= 1.0) {
            const double lp_all = exp_a1::log_chi2_sf(df_tot, q_tot);
            lp = in.comb ? combine_lp_pre(df_a, 1.0, q_a_t, lp_main, df_tot, 1.0, q_tot, lp_all,
                                          true, tau_a2 <= 0.0 && tau_g2 <= 0.0)
                         : std::min(0.0, std::min(lp_main, lp_all) + kLn2);
        } else {
            lp = lp_main;
        }
    }
    out.lp = lp;
    out.q_a = q_a;
    out.q_g = q_g;
    out.df_g = df_g;
    out.tau_a2 = tau_a2;
    out.tau_g2 = tau_g2;
    if (tau_a2 <= 0.0 && tau_g2 <= 0.0) {
        return out;
    }
    // Shrunk cells.
    auto& g_shr = sc.g_shr;
    auto& lg_shr = sc.lg_shr;
    g_shr.assign(nc, 0.0);
    lg_shr.assign(nl, 0.0);
    for (std::size_t l = 0; l < nl; ++l) {
        if (fast_s && in.leaf_c[l] <= 0) {
            continue;
        }
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t i = at(l, b);
            const double base = in.hh[i] * (m_l[l] + alpha_hat[b]);
            const double th = tau_g2 * (hh_dl[i] * alpha_leaf[l]);
            const double bg =
                (in.hc[i] > 0 && hh_dl[i] > 0.0) ? th / std::max(th + in.phi[l], 1e-30) : 0.0;
            g_shr[i] = (in.hc[i] > 0 && in.hh[i] > 0.0) ? base + bg * (in.hg[i] - base) : 0.0;
            lg_shr[l] += g_shr[i];
        }
    }
    // Order of the used bins.
    auto& key = sc.key;
    key.resize(c_act);
    if (in.use_svd && tau_a2 <= 1e-15 * in.vref && tau_g2 > 0.0 && nl > 1U) {
        out.svd = true;
        auto& rm = sc.rm;
        auto& cn = sc.cn;
        rm.resize(nl * c_act);
        cn.assign(c_act, 0.0);
        for (std::size_t l = 0; l < nl; ++l) {
            const double ml = lg_shr[l] / std::max(in.leaf_h[l], 1e-30);
            for (std::size_t k = 0; k < c_act; ++k) {
                const std::size_t i = at(l, used[k]);
                const double hu = hh_dl[i];
                const double sc = (hu > 0.0) ? std::sqrt(inv_v[l] / std::max(hu, 1e-30)) : 0.0;
                rm[l * c_act + k] = (g_shr[i] - in.hh[i] * ml) * sc;
            }
        }
        for (std::size_t l = 0; l < nl; ++l) {
            for (std::size_t k = 0; k < c_act; ++k) {
                cn[k] += rm[l * c_act + k] * rm[l * c_act + k];
            }
        }
        std::size_t k0 = 0U;
        for (std::size_t k = 1; k < c_act; ++k) {
            if (cn[k] > cn[k0]) {
                k0 = k;
            }
        }
        auto& v = sc.v;
        v.assign(c_act, 0.0);
        v[k0] = 1.0;
        auto& uv = sc.uv;
        auto& vn = sc.vn;
        uv.resize(nl);
        vn.resize(c_act);
        for (int it = 0; it < 5; ++it) {
            double un = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                double s = 0.0;
                for (std::size_t k = 0; k < c_act; ++k) {
                    s += rm[l * c_act + k] * v[k];
                }
                uv[l] = s;
                un += s * s;
            }
            un = std::sqrt(un);
            if (un <= 1e-15) {
                break;
            }
            double vnn = 0.0;
            for (std::size_t k = 0; k < c_act; ++k) {
                double s = 0.0;
                for (std::size_t l = 0; l < nl; ++l) {
                    s += rm[l * c_act + k] * (uv[l] / un);
                }
                vn[k] = s;
                vnn += s * s;
            }
            vnn = std::sqrt(vnn);
            if (vnn <= 1e-15) {
                break;
            }
            for (std::size_t k = 0; k < c_act; ++k) {
                v[k] = vn[k] / vnn;
            }
        }
        key = v;
    } else {
        for (std::size_t k = 0; k < c_act; ++k) {
            key[k] = alpha_hat[used[k]];
        }
    }
    auto& idx = sc.idx;
    idx.resize(c_act);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    std::stable_sort(idx.begin(), idx.end(),
                     [&key](std::size_t a, std::size_t b) { return key[a] < key[b]; });
    out.order.resize(c_act);
    for (std::size_t k = 0; k < c_act; ++k) {
        out.order[k] = used[idx[k]];
    }
    // Prefix partitions from both ends.
    const std::size_t lim =
        std::min<std::size_t>(static_cast<std::size_t>(std::max(in.lim, 1)), c_act - 1U);
    const std::int32_t min_c = in.min_c;
    bool found = false;
    int best_dir = 0;
    std::size_t best_t = 0U;
    auto& gl_s = sc.gl_s;
    auto& hl = sc.hl;
    auto& ll = sc.ll;
    auto& cl = sc.cl;
    gl_s.resize(nl);
    hl.resize(nl);
    ll.resize(nl);
    cl.resize(nl);
    for (int dir = 0; dir < 2; ++dir) {
        std::fill(gl_s.begin(), gl_s.end(), 0.0);
        std::fill(hl.begin(), hl.end(), 0.0);
        std::fill(ll.begin(), ll.end(), 0.0);
        std::fill(cl.begin(), cl.end(), 0);
        for (std::size_t t = 0; t < lim; ++t) {
            const std::size_t b = (dir == 0) ? out.order[t] : out.order[c_act - 1U - t];
            for (std::size_t l = 0; l < nl; ++l) {
                const std::size_t i = at(l, b);
                gl_s[l] += g_shr[i];
                hl[l] += in.hh[i];
                ll[l] += in.hL[i];
                cl[l] += in.hc[i];
            }
            bool bad = false;
            bool any_split = false;
            for (std::size_t l = 0; l < nl; ++l) {
                const std::int64_t cr = in.leaf_c[l] - cl[l];
                const double hr = in.leaf_h[l] - hl[l];
                bad = bad || (cl[l] > 0 && cl[l] < min_c) || (cr > 0 && cr < min_c);
                any_split =
                    any_split || (cl[l] >= min_c && cr >= min_c && hl[l] > 1e-12 && hr > 1e-12);
            }
            if (bad || !any_split) {
                continue;
            }
            double t_shr = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                const std::int64_t cr = in.leaf_c[l] - cl[l];
                const double hr = in.leaf_h[l] - hl[l];
                if (cl[l] >= min_c && cr >= min_c && hl[l] > 1e-12 && hr > 1e-12) {
                    const double lr = in.leaf_L[l] - ll[l];
                    t_shr += std::max(sc2(gl_s[l], hl[l], ll[l], R) +
                                          sc2(lg_shr[l] - gl_s[l], hr, lr, R) -
                                          sc2(lg_shr[l], in.leaf_h[l], in.leaf_L[l], R),
                                      0.0);
                }
            }
            if (found && !(t_shr > out.T)) {
                continue;
            }
            found = true;
            best_dir = dir;
            best_t = t;
            out.T = t_shr;
        }
    }
    if (found) {
        // The winner's raw statistics (T_raw, nu, s, W, W_int, c_tot, c_main, h_left), once: its
        // prefix sums are formed again in the scan's order (t = 0 .. best_t), so they are the
        // numbers the scan held when it found the winner.
        auto& gl_raw = sc.gl_raw;
        auto& ul = sc.ul;
        gl_raw.assign(nl, 0.0);
        ul.assign(nl, 0.0);
        std::fill(hl.begin(), hl.end(), 0.0);
        std::fill(ll.begin(), ll.end(), 0.0);
        std::fill(cl.begin(), cl.end(), 0);
        for (std::size_t t = 0; t <= best_t; ++t) {
            const std::size_t b = (best_dir == 0) ? out.order[t] : out.order[c_act - 1U - t];
            for (std::size_t l = 0; l < nl; ++l) {
                const std::size_t i = at(l, b);
                gl_raw[l] += in.hg[i];
                hl[l] += in.hh[i];
                ul[l] += in.hu[i];
                ll[l] += in.hL[i];
                cl[l] += in.hc[i];
            }
        }
        double t_raw = 0.0;
        double nu = 0.0;
        double w_sp = 0.0;
        double w_sp2 = 0.0;
        double c_tot = 0.0;
        double so_z = 0.0;
        double s_om = 0.0;
        int s_sp = 0;
        double h_left = 0.0;
        for (std::size_t l = 0; l < nl; ++l) {
            h_left += hl[l];
            const std::int64_t cr = in.leaf_c[l] - cl[l];
            const double hr = in.leaf_h[l] - hl[l];
            if (!(cl[l] >= min_c && cr >= min_c && hl[l] > 1e-12 && hr > 1e-12)) {
                continue;
            }
            const double gr = in.leaf_g[l] - gl_raw[l];
            const double ur = in.leaf_u[l] - ul[l];
            const double lr = in.leaf_L[l] - ll[l];
            const double tl = std::max(sc2(gl_raw[l], hl[l], ll[l], R) + sc2(gr, hr, lr, R) -
                                           sc2(in.leaf_g[l], in.leaf_h[l], in.leaf_L[l], R),
                                       0.0);
            const double ql = (ul[l] * in.phi[l]) / std::max(hl[l], 1e-30);
            const double qr = (ur * in.phi[l]) / std::max(hr, 1e-30);
            const double nul = (hr * ql + hl[l] * qr) / std::max(in.leaf_h[l], 1e-30);
            const double hle = sech(gl_raw[l], hl[l], ll[l], R);
            const double hre = sech(gr, hr, lr, R);
            const double wb = (hle * hre) / std::max(hle + hre, 1e-30);
            const double nb_ = std::max(nul, 1e-30 * in.vref);
            t_raw += tl;
            nu += nul;
            w_sp += wb;
            w_sp2 += wb * wb;
            c_tot += tl / nb_;
            const double sgn =
                (gr / std::max(hr, 1e-30) - gl_raw[l] / std::max(hl[l], 1e-30) >= 0.0) ? 1.0
                                                                                       : -1.0;
            const double om = wb / nb_;
            so_z += std::sqrt(om) * sgn * std::sqrt(std::max(tl / nb_, 0.0));
            s_om += om;
            ++s_sp;
        }
        out.T_raw = t_raw;
        out.nu = nu;
        out.s = s_sp;
        out.W = w_sp;
        out.W_int = (s_sp > 1) ? std::max(w_sp - w_sp2 / std::max(w_sp, 1e-30), 0.0) : 0.0;
        out.c_tot = c_tot;
        out.c_main = (s_sp > 1) ? (so_z * so_z) / std::max(s_om, 1e-30) : c_tot;
        out.h_left = h_left;
    }
    if (!found) {
        return out;
    }
    out.gated = false;
    out.left.assign(nb, 0U);
    for (std::size_t t = 0; t <= best_t; ++t) {
        const std::size_t b = (best_dir == 0) ? out.order[t] : out.order[c_act - 1U - t];
        out.left[b] = 1U;
    }
    return out;
}

} // namespace miter::exp_cat
