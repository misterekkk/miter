#pragma once

// MITER_EXP_BRD=core (research switch, off by default; notes/miter_v2/PORT_CORE.md): the
// statistical core of the BRD v2.1 prototype (notes/gemini_brd_v21/sim_brd_v21.py,
// grow_tree_brd_v21 and additive_interaction_tree_posterior_v21; notes/brd_depth/rule.py for
// EBDQ), as pure functions. The grower (symmetric_tree.cpp) supplies the statistics.
//
// Stage 5, acceptance and depth:
// - Each level's best split has U = -ln p_adj (scan- and family-corrected). Its chance maximum is
//   calibrated by a joint Westfall-Young bar: n_perm shadow growths on permuted gradients record
//   the largest U over the axis / categorical / CTR families and, apart, over the oblique family;
//   u0 = their Gumbel-robust mean (robust_gumbel_u0), m_eff = H^{-1}(u0) (the number of independent
//   tests whose expected maximum is u0; H = harmonic number), c_null = u0 / H(m_eff). The oblique
//   family pays only its excess search over the axis families (m_obl_eff = m_ob / m_ac, Sidak).
// - Storey: m_bar = max(1, pi0 m_eff / (1 + k_sig)) from the level's candidate p-values (the
//   share of nulls pi0 and the excess of small p-values k_sig); null_bar = c_null H(m_bar).
// - SBB posterior (Sellke-Bayarri-Berger bound): q = 1 / (1 + m_bar e^{-lbf}), lbf = U - 1 - ln U
//   (U > 1); the level's net evidence dev = U - null_bar (zero mean under the null).
// - Keep rule: grow while the cumulative evidence has not fallen for `lookahead` levels in a row;
//   keep the prefix k* = argmax_{k >= 1} sum_{d < k} dev_d. EBDQ: a tree whose best prefix still
//   has no net evidence keeps K_hat levels, the lower median of the posterior-weighted depths
//   sum_{d < k*} q_d of the fit's evidence-backed trees so far (1 while there is none).
// Stage 6, leaves: one Gaussian posterior over the kept levels (root, a main effect per level and
// the interactions below each level, variances from q_d and the level's excess evidence), solved
// exactly (tree belief propagation + a (K+1) x (K+1) system), plus a one-row Jeffreys prior per
// leaf; each classification leaf is then the exact 1-D MAP of its rows' log-likelihood under that
// prior.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

#include "core/det_math.hpp"
#include "core/exp_fast.hpp"
#include "core/exp_lookelsewhere.hpp"
#include "core/exp_noise.hpp"
#include "core/exp_stat_hp.hpp"
#include "core/leaf_id.hpp"

namespace miter::exp_brd {

inline constexpr double kEulerGamma = 0.57721566490153286;
// E[U] - median[U] of a Gumbel(ln M, 1) maximum: gamma + ln(ln 2).
inline constexpr double kGumbelMeanMinusMedian = 0.2107027443198685;
inline constexpr int kLookahead = 2;
inline constexpr int kNPerm = 8;
inline constexpr std::size_t kMaxK = 8U;

// H(m) = digamma(m + 1) + gamma: the expected maximum of m independent Exp(1) (the -ln p of the
// best of m null tests), continued to real m >= 1.
inline double harmonic_H(double m) noexcept {
    return exp_noise::digamma(std::max(m, 1.0) + 1.0) + kEulerGamma;
}

// H^{-1}(u) by bisection (the prototype's inv_harmonic_H: 32 halvings).
inline double inv_harmonic_H(double u) noexcept {
    if (!(u > 1.0)) {
        return 1.0;
    }
    double lo = 1.0;
    double hi = detm::exp_det(std::max(u - kEulerGamma, 0.0)) + 2.0;
    while (harmonic_H(hi) < u && hi < 1e9) {
        hi *= 2.0;
    }
    for (int i = 0; i < 32; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (harmonic_H(mid) < u) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// H^{-1}(u) bounded to [1, max(m_max, 1)].
inline double inv_harmonic_capped(double u, double m_max) noexcept {
    if (!(u > 1.0) || !(m_max > 1.0)) {
        return 1.0;
    }
    if (!std::isfinite(u) || u >= harmonic_H(m_max)) {
        return m_max;
    }
    return std::min(inv_harmonic_H(u), m_max);
}

// Gumbel-robust mean of the permutation maxima: min(mean, median + 0.2107) (the median as numpy's,
// the mean of the two middle values for an even count); the plain mean below 3 values.
inline double robust_gumbel_u0(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    double s = 0.0;
    for (const double x : v) {
        s += x;
    }
    const double mean = s / static_cast<double>(v.size());
    if (v.size() < 3U) {
        return mean;
    }
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2U;
    const double med = (v.size() % 2U == 1U) ? v[m] : 0.5 * (v[m - 1U] + v[m]);
    return std::min(mean, med + kGumbelMeanMinusMedian);
}

// The calibrated chance bar of one depth.
struct WyCal {
    double u0 = 1.0;
    double meff = 1.0;
    double c_null = 1.0;
    double m_obl_eff = 1.0;
};

// The joint Westfall-Young calibration from the shadows' maxima (ac: axis / categorical / CTR,
// ob: oblique; one entry per shadow), m_ac candidate features, m_ob oblique directions (0: none).
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfree-nonheap-object"
#endif
inline WyCal wy_calibrate(const std::vector<double>& ac, const std::vector<double>& ob, double m_ac,
                          double m_ob) {
    WyCal c;
    std::vector<double> joint = ac;
    m_ac = std::max(m_ac, 1.0);
    if (m_ob > 0.0 && ob.size() == ac.size()) {
        const double u0_ac = std::max(robust_gumbel_u0(ac), 1.0);
        const double m_ac_eff = inv_harmonic_capped(u0_ac, m_ac);
        const double u0_ob = std::max(robust_gumbel_u0(ob), 1.0);
        const double m_ob_raw = inv_harmonic_capped(u0_ob, m_ob);
        c.m_obl_eff = std::max(1.0, m_ob_raw / m_ac_eff);
        const double lt = detm::log_det(c.m_obl_eff);
        for (std::size_t r = 0; r < ac.size(); ++r) {
            joint[r] = std::max(ac[r], -exp_a1::log_sidak(-ob[r], lt));
        }
    } else {
        m_ob = 0.0;
    }
    c.u0 = std::max(robust_gumbel_u0(joint), 0.35);
    c.meff = inv_harmonic_capped(c.u0, m_ac + m_ob);
    c.c_null = c.u0 / harmonic_H(c.meff);
    return c;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

// Storey's m_bar from the level's candidate log p-values (unweighted: the prototype's Poisson
// information weights are 1 for every candidate with a few rows' information).
inline double storey_mbar(const std::vector<double>& lp, double meff) {
    const auto n = static_cast<double>(lp.size());
    if (!(n > 0.0)) {
        return std::max(1.0, meff);
    }
    double above = 0.0;
    for (const double l : lp) {
        above += (detm::exp_det(l) > 0.5) ? 1.0 : 0.0;
    }
    const double pi0 = std::min(1.0, (above + 1.0) / (0.5 * n + 1.0));
    double ksig = 0.0;
    for (const double t : {0.01, 0.05, 0.10, 0.25, 0.50}) {
        double le = 0.0;
        for (const double l : lp) {
            le += (detm::exp_det(l) <= t) ? 1.0 : 0.0;
        }
        ksig = std::max(ksig, meff * std::max(0.0, le / n - pi0 * t));
    }
    return std::max(1.0, (pi0 * meff) / (1.0 + ksig));
}

// The SBB posterior signal probability of a split with U = -ln p against m_bar tests.
inline double sbb_q(double u, double m_bar) noexcept {
    const double m = std::max(m_bar, 1.0);
    const double lbf = (u > 1.0) ? u - 1.0 - detm::log_det(u) : 0.0;
    const double lq = lbf - detm::log_det(m);
    if (lq >= 35.0) {
        return 1.0;
    }
    if (lq <= -35.0) {
        return 0.0;
    }
    return 1.0 / (1.0 + detm::exp_det(-lq));
}

// V21's kept prefix: k in [1, grown] maximising sum_{d < k} dev_d (the first on ties); 0 if
// nothing grew. best_ev gets the maximum.
inline std::size_t keep_prefix(const double* dev, std::size_t grown, double& best_ev) noexcept {
    best_ev = -std::numeric_limits<double>::infinity();
    if (grown == 0U) {
        return 0U;
    }
    std::size_t keep = 1U;
    double pref = dev[0];
    best_ev = pref;
    for (std::size_t k = 2U; k <= grown; ++k) {
        pref += dev[k - 1U];
        if (pref > best_ev) {
            best_ev = pref;
            keep = k;
        }
    }
    return keep;
}

// EBDQ's prior depth: max(1, floor(lower median of the votes)); 1 without votes.
inline std::size_t ebdq_khat(std::vector<double> votes) {
    if (votes.empty()) {
        return 1U;
    }
    std::sort(votes.begin(), votes.end());
    const double med = votes[(votes.size() - 1U) / 2U]; // statistics.median_low
    return static_cast<std::size_t>(std::max(1.0, std::floor(med)));
}

// Upper-tail standard normal quantile z with P(Z > z) = a (0 < a < 1): Acklam's rational start,
// then two Halley steps on erfc (|rel err| ~ 1e-15, as scipy.stats.norm.isf).
inline double norm_isf(double a) noexcept {
    if (!(a > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    if (!(a < 1.0)) {
        return -std::numeric_limits<double>::infinity();
    }
    const double p = 1.0 - a; // lower-tail probability (start only; refined on a below)
    constexpr double c_a[6] = {-3.969683028665376e+01, 2.209460984245205e+02,
                               -2.759285104469687e+02, 1.383577518672690e+02,
                               -3.066479806614716e+01, 2.506628277459239e+00};
    constexpr double c_b[5] = {-5.447609879822406e+01, 1.615858368580409e+02,
                               -1.556989798598866e+02, 6.680131188771972e+01,
                               -1.328068155288572e+01};
    constexpr double c_c[6] = {-7.784894002430293e-03, -3.223964580411365e-01,
                               -2.400758277161838e+00, -2.549732539343734e+00,
                               4.374664141464968e+00,  2.938163982698783e+00};
    constexpr double c_d[4] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                               3.754408661907416e+00};
    const double lo = std::min(a, p);
    double x = 0.0;
    if (lo < 0.02425) {
        const double q = std::sqrt(-2.0 * detm::log_det(lo));
        x = (((((c_c[0] * q + c_c[1]) * q + c_c[2]) * q + c_c[3]) * q + c_c[4]) * q + c_c[5]) /
            ((((c_d[0] * q + c_d[1]) * q + c_d[2]) * q + c_d[3]) * q + 1.0);
        x = (a < p) ? -x : x; // x = the lower quantile of lo; P(Z > z) = a is z = -x when lo = a
    } else {
        const double q = p - 0.5;
        const double r = q * q;
        x = (((((c_a[0] * r + c_a[1]) * r + c_a[2]) * r + c_a[3]) * r + c_a[4]) * r + c_a[5]) * q /
            (((((c_b[0] * r + c_b[1]) * r + c_b[2]) * r + c_b[3]) * r + c_b[4]) * r + 1.0);
    }
    for (int it = 0; it < 2; ++it) { // Halley on f(z) = 0.5 erfc(z / sqrt 2) - a
        const double e = 0.5 * detm::erfc_det(x / std::numbers::sqrt2) - a;
        const double u = -e * std::sqrt(2.0 * std::numbers::pi) * detm::exp_det(0.5 * x * x);
        x = x - u / (1.0 + 0.5 * x * u);
    }
    return x;
}

// EBDQ_WCNT_S (notes/brd_depth/wide/v2/README.md, cnt_rule.py; owner-approved 2026-12-09): the null
// mean mu0(k) = E[q_k 1(keep >= k) | evidence-backed] under pure noise for k = 2..8, from
// null_walk.py's Monte Carlo of V21's level walk (iid null levels, lookahead-2 stop, depth <= 8,
// keep = first argmax of the cumulative prefix, q = 1 / (1 + m e^{-lbf})), max over m in {1, 4, 16,
// 64, 256} per k (p0.json "mu0"; the max is m = 1 for every k).
inline constexpr std::array<double, 7> kWcntMu0 = {
    0.4011009438398103,  0.2877210811463127,   0.1742223464689878, 0.10701035445099115,
    0.06370200157640327, 0.038221548952820705, 0.01956929467920928};
// The bar's own one-sided level for m -> inf: 1 - exp(-e^{-gamma}) (p0.json "alpha"; WCNT's level).
inline constexpr double kWcntAlphaBar = 0.4296239983254678;
inline constexpr double kWcntAlphaStrict = 0.05;

// K_hat of an evidence-free tree under EBDQ_WCNT_S. sum_y[k - 2] = sum over the n evidence-backed
// trees so far of y_{t,k} = q_{t,k} 1(keep_t >= k) (q_{t,k}: the SBB posterior of the tree's level
// k, 1-based). Depth k passes if mean y > mu0(k) + z sqrt(mu0 (1 - mu0) / n) with z = isf(a_n),
// a_n = alpha 6 / (pi^2 n^2) / 7 when spend (alpha spent over the n-th backed tree, Bonferroni over
// k = 2..8: P(K_hat ever > 1 | noise) <= alpha), a_n = alpha otherwise (spend = false and alpha =
// kWcntAlphaBar is the uncorrected WCNT). The largest passing k, else 1.
inline std::size_t ebdqw_khat(const double* sum_y, std::size_t n, double alpha,
                              bool spend) noexcept {
    if (n == 0U) {
        return 1U;
    }
    const auto nd = static_cast<double>(n);
    const double a_n =
        spend ? alpha * 6.0 / (std::numbers::pi * std::numbers::pi * nd * nd) / 7.0 : alpha;
    const double z = norm_isf(a_n);
    std::size_t best = 1U;
    for (std::size_t k = 2U; k <= 8U; ++k) {
        const double mu = kWcntMu0[k - 2U];
        if (sum_y[k - 2U] / nd > mu + z * std::sqrt(mu * (1.0 - mu) / nd)) {
            best = k;
        }
    }
    return best;
}

// Solves A x = b (n <= 9) by Gaussian elimination with partial pivoting; A is overwritten.
// Returns false when a pivot is 0 (the caller adds a tiny ridge).
inline bool solve_small(double* A, double* b, std::size_t n) noexcept {
    for (std::size_t c = 0; c < n; ++c) {
        std::size_t piv = c;
        for (std::size_t r = c + 1U; r < n; ++r) {
            if (std::fabs(A[r * n + c]) > std::fabs(A[piv * n + c])) {
                piv = r;
            }
        }
        if (!(std::fabs(A[piv * n + c]) > 0.0)) {
            return false;
        }
        if (piv != c) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(A[c * n + j], A[piv * n + j]);
            }
            std::swap(b[c], b[piv]);
        }
        for (std::size_t r = c + 1U; r < n; ++r) {
            const double f = A[r * n + c] / A[c * n + c];
            if (f != 0.0) {
                for (std::size_t j = c; j < n; ++j) {
                    A[r * n + j] -= f * A[c * n + j];
                }
                b[r] -= f * b[c];
            }
        }
    }
    for (std::size_t c = n; c-- > 0U;) {
        double s = b[c];
        for (std::size_t j = c + 1U; j < n; ++j) {
            s -= A[c * n + j] * b[j];
        }
        b[c] = s / A[c * n + c];
    }
    return true;
}

// x = A^{-1} b and Ainv = A^{-1} for n <= 9 (a ridge of 1e-12 x trace on a singular A).
inline void solve_and_invert(const double* A, const double* b, std::size_t n, double* x,
                             double* Ainv) {
    double tr = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        tr += std::fabs(A[i * n + i]);
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        const double ridge = (attempt == 0) ? 0.0 : 1e-12 * std::max(tr, 1e-300);
        bool ok = true;
        std::vector<double> W(n * n);
        std::vector<double> rhs(n);
        for (std::size_t col = 0; col <= n && ok; ++col) {
            for (std::size_t i = 0; i < n * n; ++i) {
                W[i] = A[i];
            }
            for (std::size_t i = 0; i < n; ++i) {
                W[i * n + i] += ridge;
                rhs[i] = (col == n) ? b[i] : ((i == col) ? 1.0 : 0.0);
            }
            ok = solve_small(W.data(), rhs.data(), n);
            for (std::size_t i = 0; i < n && ok; ++i) {
                if (col == n) {
                    x[i] = rhs[i];
                } else {
                    Ainv[i * n + col] = rhs[i];
                }
            }
        }
        if (ok) {
            return;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            Ainv[i * n + j] = 0.0;
        }
    }
}

// Exact Gaussian belief propagation on the complete binary tree of depth K (leaf l's bit for level
// d is (l >> (K - 1 - d)) & 1), over M right-hand sides at once: leaf l observes lam[l] (precision)
// and rhs[l * M + j] (natural parameter); the edge from a level-d node to its children has variance
// tau_int2[d]; the root's prior precision is 1 / tau_root2 (+inf for tau_root2 <= 0). Returns each
// leaf's cavity (leave-leaf-out) prior precision and natural parameter, and its posterior mean.
// The prototype's _tree_bp_multi_rhs.
inline void tree_bp_multi_rhs(std::size_t K, const double* lam, const double* rhs, std::size_t M,
                              double tau_root2, const double* tau_int2, double* prior_prec,
                              double* prior_nat, double* post_mean,
                              const double* tau_leaf2 = nullptr) {
    const std::size_t L = std::size_t{1} << K;
    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> up_l(K + 1U);
    std::vector<std::vector<double>> up_e(K + 1U);
    up_l[K].assign(lam, lam + L);
    up_e[K].assign(rhs, rhs + L * M);
    const auto pass_edge = [M](std::vector<double>& l, std::vector<double>& e, double t2) {
        if (!(t2 > 0.0)) {
            return;
        }
        for (std::size_t i = 0; i < l.size(); ++i) {
            if (std::isinf(l[i])) {
                l[i] = 1.0 / t2;
                for (std::size_t j = 0; j < M; ++j) {
                    e[i * M + j] = 0.0;
                }
            } else {
                const double den = 1.0 + t2 * l[i];
                l[i] /= den;
                for (std::size_t j = 0; j < M; ++j) {
                    e[i * M + j] /= den;
                }
            }
        }
    };
    const auto pass_edge_leaf = [M](std::vector<double>& l, std::vector<double>& e,
                                    const double* t2_arr) {
        for (std::size_t i = 0; i < l.size(); ++i) {
            const double t2 = t2_arr[i];
            if (!(t2 > 0.0)) {
                continue;
            }
            if (std::isinf(l[i])) {
                l[i] = 1.0 / t2;
                for (std::size_t j = 0; j < M; ++j) {
                    e[i * M + j] = 0.0;
                }
            } else {
                const double den = 1.0 + t2 * l[i];
                l[i] /= den;
                for (std::size_t j = 0; j < M; ++j) {
                    e[i * M + j] /= den;
                }
            }
        }
    };
    for (std::size_t d = K; d-- > 0U;) {
        std::vector<double> l = up_l[d + 1U];
        std::vector<double> e = up_e[d + 1U];
        if (tau_leaf2 != nullptr && d + 1U == K) {
            pass_edge_leaf(l, e, tau_leaf2);
        } else {
            pass_edge(l, e, tau_int2[d]);
        }
        const std::size_t nl = std::size_t{1} << d;
        up_l[d].assign(nl, 0.0);
        up_e[d].assign(nl * M, 0.0);
        for (std::size_t i = 0; i < nl; ++i) {
            up_l[d][i] = l[2U * i] + l[2U * i + 1U];
            for (std::size_t j = 0; j < M; ++j) {
                up_e[d][i * M + j] = e[(2U * i) * M + j] + e[(2U * i + 1U) * M + j];
            }
        }
    }
    std::vector<double> dn_l(1U, (tau_root2 > 0.0) ? 1.0 / tau_root2 : kInf);
    std::vector<double> dn_e(M, 0.0);
    for (std::size_t d = 0; d < K; ++d) {
        std::vector<double> ml = up_l[d + 1U];
        std::vector<double> me = up_e[d + 1U];
        if (tau_leaf2 != nullptr && d + 1U == K) {
            pass_edge_leaf(ml, me, tau_leaf2);
        } else {
            pass_edge(ml, me, tau_int2[d]);
        }
        const std::size_t nl = std::size_t{1} << d;
        std::vector<double> cl(2U * nl);
        std::vector<double> ce(2U * nl * M);
        for (std::size_t i = 0; i < nl; ++i) {
            cl[2U * i] = dn_l[i] + ml[2U * i + 1U];
            cl[2U * i + 1U] = dn_l[i] + ml[2U * i];
            for (std::size_t j = 0; j < M; ++j) {
                ce[(2U * i) * M + j] = dn_e[i * M + j] + me[(2U * i + 1U) * M + j];
                ce[(2U * i + 1U) * M + j] = dn_e[i * M + j] + me[(2U * i) * M + j];
            }
        }
        if (tau_leaf2 != nullptr && d + 1U == K) {
            pass_edge_leaf(cl, ce, tau_leaf2);
        } else {
            pass_edge(cl, ce, tau_int2[d]);
        }
        dn_l = std::move(cl);
        dn_e = std::move(ce);
    }
    for (std::size_t l = 0; l < L; ++l) {
        prior_prec[l] = dn_l[l];
        const double tot = dn_l[l] + lam[l];
        const bool fin = std::isfinite(tot) && tot > 0.0;
        for (std::size_t j = 0; j < M; ++j) {
            prior_nat[l * M + j] = dn_e[l * M + j];
            post_mean[l * M + j] = fin ? (dn_e[l * M + j] + rhs[l * M + j]) / tot : 0.0;
        }
    }
}

// One tree's leaf posterior (the prototype's additive_interaction_tree_posterior_v21 with the
// jeffreys_L unit prior and c_unit). Inputs per leaf (L = 2^K): G, the raw hessian sum H, the
// effective (secant) information Heff, the noise phi per unit hessian (Var(g) / h), the row count
// c; l_unit = one row's information (sup h x mean weight). Outputs per leaf: the prior mean pm and
// precision pp (in the BP's units: precision of the leaf mean times phi... see PORT_CORE.md) and
// the Gaussian posterior mean post.
inline void tree_posterior(std::size_t K, const double* G, const double* H, const double* Heff,
                           const double* phi, const double* c, double l_unit, double c_unit,
                           double tau_root2, const double* tau_main2, const double* tau_int2,
                           double* pm, double* pp, double* post, int raw_mode = 0,
                           double vref = 1.0, bool local_lunit = false) {
    // vref: the target's variance scale (regression: Var(y), so that the floors below act alike
    // at any scale of y; classification 1). The floors are on variances (tau^2, the posterior
    // variance) in units of vref and on precisions in units of 1 / vref (#57, V4 triage).
    const double v_eps18 = 1e-18 * vref;
    const double v_eps30 = 1e-30 * vref;
    const double p_eps12 = 1e-12 / vref;
    // raw_mode (MITER_EXP_MCR6, exp_mcr6.hpp): 0 = as above; 1 = the prototype's unit_prior_mode
    // "none" (no root floor, the raw cavity mean / precision and posterior mean); 2 = the raw
    // outputs with the root floor (the caller adds its own unit prior).
    const std::size_t L = std::size_t{1} << K;
    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> lam_obs(L, 0.0);
    std::vector<double> eta_obs(L, 0.0);
    std::vector<char> valid(L, 0);
    for (std::size_t l = 0; l < L; ++l) {
        valid[l] = (H[l] > 0.0 && phi[l] > 0.0 && Heff[l] > 0.0 && c[l] > 0.0) ? 1 : 0;
        if (valid[l] != 0) {
            lam_obs[l] = Heff[l] / phi[l];
            eta_obs[l] = -G[l] / phi[l];
        }
    }
    double sum_main = 0.0;
    for (std::size_t d = 0; d < K; ++d) {
        sum_main += tau_main2[d];
    }
    if (raw_mode != 1) {
        tau_root2 = std::max(tau_root2, 0.5 * sum_main);
    }

    const auto finalize = [&](const double* pm_raw, const double* pp_raw, const double* post_raw) {
        if (raw_mode != 0) {
            for (std::size_t l = 0; l < L; ++l) {
                pm[l] = pm_raw[l];
                pp[l] = pp_raw[l];
                post[l] = post_raw[l];
            }
            return;
        }
        for (std::size_t l = 0; l < L; ++l) {
            const double l_eff =
                local_lunit
                    ? std::min(l_unit, std::max(H[l] / std::max(c[l], 1.0), 0.02 * l_unit))
                    : l_unit;
            const double lam_unit = (valid[l] != 0) ? c_unit * l_eff / phi[l] : 0.0;
            const bool fin = std::isfinite(pp_raw[l]);
            const double pp_fin = fin ? pp_raw[l] : 0.0;
            const double pp_tot = fin ? pp_fin + lam_unit : kInf;
            pm[l] = (fin && pp_tot > 0.0) ? (pp_fin * pm_raw[l]) / pp_tot : 0.0;
            pp[l] = pp_tot;
            const double tot_p = pp_tot + lam_obs[l];
            post[l] = (valid[l] != 0 && std::isfinite(tot_p) && tot_p > 0.0)
                          ? (pp_fin * pm_raw[l] + eta_obs[l]) / tot_p
                          : 0.0;
            static_cast<void>(post_raw);
        }
    };

    // Design: column 0 the root, column d + 1 level d's main effect (centred by the information
    // mass on each side).
    std::vector<double> S(L * (K + 1U), 1.0);
    double tot_mass = 0.0;
    for (std::size_t l = 0; l < L; ++l) {
        tot_mass += (valid[l] != 0) ? Heff[l] : 0.0;
    }
    for (std::size_t d = 0; d < K; ++d) {
        double p_left = 0.5;
        if (tot_mass > 1e-30) {
            double hl = 0.0;
            for (std::size_t l = 0; l < L; ++l) {
                if (((l >> (K - 1U - d)) & 1U) == 0U && valid[l] != 0) {
                    hl += Heff[l];
                }
            }
            p_left = std::clamp(hl / tot_mass, 1e-6, 1.0 - 1e-6);
        }
        for (std::size_t l = 0; l < L; ++l) {
            S[l * (K + 1U) + d + 1U] =
                (((l >> (K - 1U - d)) & 1U) == 1U) ? p_left : -(1.0 - p_left);
        }
    }
    std::vector<double> dvar(K + 1U);
    dvar[0] = tau_root2;
    for (std::size_t d = 0; d < K; ++d) {
        dvar[d + 1U] = tau_main2[d];
    }
    std::vector<std::size_t> act;
    for (std::size_t j = 0; j <= K; ++j) {
        if (dvar[j] > v_eps18) {
            act.push_back(j);
        }
    }
    bool has_int = false;
    for (std::size_t d = 0; d < K; ++d) {
        has_int = has_int || tau_int2[d] > v_eps18;
    }
    if (act.empty() && !has_int) {
        for (std::size_t l = 0; l < L; ++l) {
            pm[l] = 0.0;
            pp[l] = kInf;
            post[l] = 0.0;
        }
        return;
    }
    std::vector<double> pm_raw(L);
    std::vector<double> pp_raw(L);
    std::vector<double> post_raw(L);
    const std::size_t na = act.size();
    const auto sa = [&](std::size_t l, std::size_t a) { return S[l * (K + 1U) + act[a]]; };
    // Rows of C (L x na) and the na x na system M alpha = rhs; v_l = C_l M^{-1} C_l^T.
    const auto prior_from_post = [&](const std::vector<double>& pmean,
                                     const std::vector<double>& vpost) {
        for (std::size_t l = 0; l < L; ++l) {
            const double prec = (vpost[l] > v_eps30) ? 1.0 / vpost[l] : kInf;
            const double prp = std::isfinite(prec) ? std::max(prec - lam_obs[l], p_eps12) : kInf;
            pp_raw[l] = prp;
            pm_raw[l] = (std::isfinite(prp) && prp > p_eps12) ? (prec * pmean[l] - eta_obs[l]) / prp
                                                              : pmean[l];
            post_raw[l] = pmean[l];
        }
    };
    // Local-Global Student-t_nu / Empirical-Bayes Horseshoe interaction posterior
    // (MITER_EXP_STAT_HP=hsnu=X, X > 2.0): lets isolated corner interactions pass at full strength
    // while shrinking noisy interaction leaves onto the additive tree mu_add(l).
    const double hs_nu = exp_stat_hp::cfg().on ? exp_stat_hp::cfg().hs_nu : 0.0;
    std::vector<double> tau_int_hier;
    std::vector<double> tau_leaf2;
    const double* ti_use = tau_int2;
    const double* tl_use = nullptr;
    bool has_int_eff = has_int;
    if (hs_nu > 2.0 && K >= 2U) {
        std::vector<double> mu_add(L, 0.0);
        std::vector<double> v_add(L, 0.0);
        if (na > 0U) {
            std::vector<double> Mm0(na * na, 0.0);
            std::vector<double> rhs0(na, 0.0);
            for (std::size_t a = 0; a < na; ++a) {
                for (std::size_t b = 0; b < na; ++b) {
                    double s = 0.0;
                    for (std::size_t l = 0; l < L; ++l) {
                        s += sa(l, a) * lam_obs[l] * sa(l, b);
                    }
                    Mm0[a * na + b] = s + ((a == b) ? 1.0 / dvar[act[a]] : 0.0);
                }
                double r = 0.0;
                for (std::size_t l = 0; l < L; ++l) {
                    r += sa(l, a) * eta_obs[l];
                }
                rhs0[a] = r;
            }
            std::vector<double> alpha0(na);
            std::vector<double> Minv0(na * na);
            solve_and_invert(Mm0.data(), rhs0.data(), na, alpha0.data(), Minv0.data());
            for (std::size_t l = 0; l < L; ++l) {
                double m = 0.0;
                double v = 0.0;
                for (std::size_t a = 0; a < na; ++a) {
                    m += sa(l, a) * alpha0[a];
                    double t = 0.0;
                    for (std::size_t b = 0; b < na; ++b) {
                        t += sa(l, b) * Minv0[b * na + a];
                    }
                    v += t * sa(l, a);
                }
                mu_add[l] = m;
                v_add[l] = v;
            }
        }
        double tau_tot2 = 0.0;
        for (std::size_t d = 0; d < K; ++d) {
            tau_tot2 += std::max(tau_int2[d], 0.0);
        }
        if (has_int && tau_tot2 > v_eps18 && exp_fast::cfg().hsfix) {
            const double scale = (hs_nu - 2.0) / hs_nu;
            tau_leaf2.assign(L, 0.0);
            tau_int_hier.assign(K, 0.0);
            double v_hier = 0.0;
            for (std::size_t d = 0; d + 1U < K; ++d) {
                tau_int_hier[d] = tau_int2[d];
                v_hier += std::max(tau_int2[d], 0.0);
            }
            const double tau_leaf_base = std::max(tau_int2[K - 1U], 0.0);
            bool any_leaf = false;
            if (tau_leaf_base > v_eps18) {
                const double s0_2 = scale * tau_leaf_base;
                const double lo_cap = 0.05 * s0_2;
                for (std::size_t l = 0; l < L; ++l) {
                    if (valid[l] == 0 || !(lam_obs[l] > 0.0)) {
                        tau_leaf2[l] = tau_leaf_base;
                        continue;
                    }
                    const double r_l = (eta_obs[l] / lam_obs[l]) - mu_add[l];
                    const double sig2_l = (1.0 / lam_obs[l]) + v_add[l] + v_hier;
                    double lam_l2 = tau_leaf_base;
                    const double hi_cap = 25.0 * std::max(tau_tot2, sig2_l);
                    for (int it = 0; it < 3; ++it) {
                        const double den = lam_l2 + sig2_l;
                        if (!(den > v_eps30)) {
                            break;
                        }
                        const double v_post_l = (lam_l2 * sig2_l) / den;
                        const double m_post_l = (lam_l2 / den) * r_l;
                        const double e_d2 = m_post_l * m_post_l + v_post_l;
                        lam_l2 = std::clamp((hs_nu * s0_2 + e_d2) / (hs_nu - 1.0), lo_cap, hi_cap);
                    }
                    tau_leaf2[l] = lam_l2;
                }
                any_leaf = true;
            } else {
                const double thr_loc = 2.0 * detm::log_det(static_cast<double>(L)) + 2.0;
                for (std::size_t l = 0; l < L; ++l) {
                    if (valid[l] == 0 || !(lam_obs[l] > 0.0)) {
                        continue;
                    }
                    const double r_l = (eta_obs[l] / lam_obs[l]) - mu_add[l];
                    const double sig2_l = (1.0 / lam_obs[l]) + v_add[l] + tau_tot2;
                    const double z2_l = (sig2_l > v_eps30) ? (r_l * r_l / sig2_l) : 0.0;
                    if (z2_l > thr_loc) {
                        tau_leaf2[l] = std::max(0.0, r_l * r_l - thr_loc * sig2_l);
                        any_leaf = true;
                    }
                }
            }
            ti_use = tau_int_hier.data();
            tl_use = any_leaf ? tau_leaf2.data() : nullptr;
            has_int_eff = true;
        } else if (has_int && tau_tot2 > v_eps18) {
            const double scale = (hs_nu - 2.0) / hs_nu;
            const double s0_2 = scale * tau_tot2;
            tau_leaf2.assign(L, 0.0);
            tau_int_hier.assign(K, 0.0);
            for (std::size_t d = 0; d + 1U < K; ++d) {
                tau_int_hier[d] = scale * tau_int2[d];
            }
            for (std::size_t l = 0; l < L; ++l) {
                if (valid[l] == 0 || !(lam_obs[l] > 0.0)) {
                    tau_leaf2[l] = s0_2;
                    continue;
                }
                const double r_l = (eta_obs[l] / lam_obs[l]) - mu_add[l];
                const double sig2_l = (1.0 / lam_obs[l]) + v_add[l];
                double lam_l2 = tau_tot2;
                const double lo_cap = 0.05 * s0_2;
                const double hi_cap = 25.0 * std::max(tau_tot2, sig2_l);
                for (int it = 0; it < 3; ++it) {
                    const double den = lam_l2 + sig2_l;
                    if (!(den > v_eps30)) {
                        break;
                    }
                    const double v_post_l = (lam_l2 * sig2_l) / den;
                    const double m_post_l = (lam_l2 / den) * r_l;
                    const double e_d2 = m_post_l * m_post_l + v_post_l;
                    lam_l2 = std::clamp((hs_nu * s0_2 + e_d2) / (hs_nu + 1.0), lo_cap, hi_cap);
                }
                tau_leaf2[l] = lam_l2;
            }
            ti_use = tau_int_hier.data();
            tl_use = tau_leaf2.data();
            has_int_eff = true;
        } else {
            const double thr_loc = 2.0 * detm::log_det(static_cast<double>(L)) + 2.0;
            bool any_corner = false;
            tau_leaf2.assign(L, 0.0);
            for (std::size_t l = 0; l < L; ++l) {
                if (valid[l] == 0 || !(lam_obs[l] > 0.0)) {
                    continue;
                }
                const double r_l = (eta_obs[l] / lam_obs[l]) - mu_add[l];
                const double sig2_l = (1.0 / lam_obs[l]) + v_add[l];
                const double z2_l = (sig2_l > v_eps30) ? (r_l * r_l / sig2_l) : 0.0;
                if (z2_l > thr_loc) {
                    tau_leaf2[l] = std::max(0.0, r_l * r_l - thr_loc * sig2_l);
                    any_corner = true;
                }
            }
            if (any_corner) {
                tau_int_hier.assign(K, 0.0);
                ti_use = tau_int_hier.data();
                tl_use = tau_leaf2.data();
                has_int_eff = true;
            }
        }
    }
    if (!has_int_eff) {
        std::vector<double> Mm(na * na, 0.0);
        std::vector<double> rhs(na, 0.0);
        for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t b = 0; b < na; ++b) {
                double s = 0.0;
                for (std::size_t l = 0; l < L; ++l) {
                    s += sa(l, a) * lam_obs[l] * sa(l, b);
                }
                Mm[a * na + b] = s + ((a == b) ? 1.0 / dvar[act[a]] : 0.0);
            }
            double r = 0.0;
            for (std::size_t l = 0; l < L; ++l) {
                r += sa(l, a) * eta_obs[l];
            }
            rhs[a] = r;
        }
        std::vector<double> alpha(na);
        std::vector<double> Minv(na * na);
        solve_and_invert(Mm.data(), rhs.data(), na, alpha.data(), Minv.data());
        std::vector<double> pmean(L, 0.0);
        std::vector<double> vpost(L, 0.0);
        for (std::size_t l = 0; l < L; ++l) {
            double m = 0.0;
            double v = 0.0;
            for (std::size_t a = 0; a < na; ++a) {
                m += sa(l, a) * alpha[a];
                double t = 0.0;
                for (std::size_t b = 0; b < na; ++b) {
                    t += sa(l, b) * Minv[b * na + a];
                }
                v += t * sa(l, a);
            }
            pmean[l] = m;
            vpost[l] = v;
        }
        prior_from_post(pmean, vpost);
        finalize(pm_raw.data(), pp_raw.data(), post_raw.data());
        return;
    }
    if (na == 0U) {
        std::vector<double> pn(L);
        tree_bp_multi_rhs(K, lam_obs.data(), eta_obs.data(), 1U, 0.0, ti_use, pp_raw.data(),
                          pn.data(), post_raw.data(), tl_use);
        for (std::size_t l = 0; l < L; ++l) {
            pm_raw[l] = (std::isfinite(pp_raw[l]) && pp_raw[l] > 0.0) ? pn[l] / pp_raw[l] : 0.0;
        }
        finalize(pm_raw.data(), pp_raw.data(), post_raw.data());
        return;
    }
    const std::size_t Mc = 1U + na;
    std::vector<double> rhs_all(L * Mc);
    for (std::size_t l = 0; l < L; ++l) {
        rhs_all[l * Mc] = eta_obs[l];
        for (std::size_t a = 0; a < na; ++a) {
            rhs_all[l * Mc + 1U + a] = lam_obs[l] * sa(l, a);
        }
    }
    std::vector<double> pp_int(L);
    std::vector<double> pn_int(L * Mc);
    std::vector<double> Z(L * Mc);
    tree_bp_multi_rhs(K, lam_obs.data(), rhs_all.data(), Mc, 0.0, ti_use, pp_int.data(),
                      pn_int.data(), Z.data(), tl_use);
    const auto zs = [&](std::size_t l, std::size_t a) { return Z[l * Mc + 1U + a]; };
    std::vector<double> Mm(na * na, 0.0);
    std::vector<double> rhs(na, 0.0);
    for (std::size_t a = 0; a < na; ++a) {
        for (std::size_t b = 0; b < na; ++b) {
            double s = 0.0;
            for (std::size_t l = 0; l < L; ++l) {
                s += sa(l, a) * lam_obs[l] * (sa(l, b) - zs(l, b));
            }
            Mm[a * na + b] = s + ((a == b) ? 1.0 / dvar[act[a]] : 0.0);
        }
        double r = 0.0;
        for (std::size_t l = 0; l < L; ++l) {
            r += sa(l, a) * (eta_obs[l] - lam_obs[l] * Z[l * Mc]);
        }
        rhs[a] = r;
    }
    std::vector<double> alpha(na);
    std::vector<double> Minv(na * na);
    solve_and_invert(Mm.data(), rhs.data(), na, alpha.data(), Minv.data());
    std::vector<double> pmean(L, 0.0);
    std::vector<double> vpost(L, 0.0);
    for (std::size_t l = 0; l < L; ++l) {
        double add = 0.0;
        double zsa = 0.0;
        for (std::size_t a = 0; a < na; ++a) {
            add += sa(l, a) * alpha[a];
            zsa += zs(l, a) * alpha[a];
        }
        pmean[l] = add + Z[l * Mc] - zsa;
        const double tp = pp_int[l] + lam_obs[l];
        const double v_eta = (std::isfinite(tp) && tp > 0.0) ? 1.0 / tp : 0.0;
        double v_add = 0.0;
        for (std::size_t a = 0; a < na; ++a) {
            double t = 0.0;
            for (std::size_t b = 0; b < na; ++b) {
                t += (sa(l, b) - zs(l, b)) * Minv[b * na + a];
            }
            v_add += t * (sa(l, a) - zs(l, a));
        }
        vpost[l] = v_eta + v_add;
    }
    prior_from_post(pmean, vpost);
    finalize(pm_raw.data(), pp_raw.data(), post_raw.data());
}

// Exact 1-D MAP of a Bernoulli leaf: argmin_v sum_i w_i [log(1 + e^{F_i + v}) - y_i (F_i + v)]
// + pp (v - pm)^2 / 2 by safeguarded bracketed Newton (the root lies within sum w / pp of pm; at
// most 50 logits away), as the prototype's exact_1d_bernoulli_map. w = nullptr: unit weights.
inline double bernoulli_map(std::size_t n, const double* F, const double* y, const double* w,
                            double pm, double pp) noexcept {
    if (!std::isfinite(pp)) {
        return pm;
    }
    double sw = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sw += (w != nullptr) ? w[i] : 1.0;
    }
    const double span = std::min(sw / std::max(pp, 1e-12), 50.0);
    double lo = pm - span;
    double hi = pm + span;
    double v = pm;
    for (int it = 0; it < 30; ++it) {
        double grad = pp * (v - pm);
        double hess = pp;
        for (std::size_t i = 0; i < n; ++i) {
            const double z = std::clamp(F[i] + v, -40.0, 40.0);
            const double p = 1.0 / (1.0 + detm::exp_det(-z));
            const double wi = (w != nullptr) ? w[i] : 1.0;
            grad += wi * (p - y[i]);
            hess += wi * p * (1.0 - p);
        }
        if (std::fabs(grad) < 1e-11) {
            break;
        }
        if (grad < 0.0) {
            lo = std::max(lo, v);
        } else {
            hi = std::min(hi, v);
        }
        double vn = v - grad / std::max(hess, 1e-12);
        if (!(lo < vn && vn < hi)) {
            vn = 0.5 * (lo + hi);
        }
        if (std::fabs(vn - v) < 1e-10) {
            v = vn;
            break;
        }
        v = vn;
    }
    return v;
}

// ---------------------------------------------------------------------------------------------
// MITER_EXP_BRD=regfaith (= ksmyth, welch, pbox; piece 3, regression noise; the prototype's
// _noise_model "ksmyth", batch_eval_ordered_v2 use_welch, eval_cat_v21 kappa4;
// notes/gemini_brd_v21/sim_brd_v21.py). The engine's noise model Var(g_i) = h_i phi, so the
// prototype's unit u_i is h_i here.

/// Per-leaf sums for ksmyth over the rows of a level: cnt, H = sum h, H2 = sum h^2, S = sum r^2,
/// A2 = sum r^2 / h, A4 = sum r^4 / h^2, with r = g - h G / H (the leaf's own mean).
struct KsLeaf {
    double cnt = 0.0;
    double H = 0.0;
    double H2 = 0.0;
    double S = 0.0;
    double A2 = 0.0;
    double A4 = 0.0;
};

/// Pooled within-leaf standardized excess kurtosis m4 / m2^2 - 3 of z = r / sqrt(v_l h) over the
/// leaves with cnt >= 4 and v_l > vmin (v_l the leaf's variance per unit hessian), its sign kept
/// (>= -2 by Jensen; 0 without such leaves). MITER_EXP_BRD=catbin reads it as is.
inline double pooled_kurtosis_signed(std::size_t L, const KsLeaf* lv, const double* v,
                                     double vmin) noexcept {
    double n = 0.0;
    double m2 = 0.0;
    double m4 = 0.0;
    for (std::size_t l = 0; l < L; ++l) {
        if (lv[l].cnt >= 4.0 && v[l] > vmin && std::isfinite(v[l])) {
            n += lv[l].cnt;
            m2 += lv[l].A2 / v[l];
            m4 += lv[l].A4 / (v[l] * v[l]);
        }
    }
    if (!(n > 0.0)) {
        return 0.0;
    }
    m2 /= n;
    m4 /= n;
    return (m2 > 1e-18) ? m4 / (m2 * m2) - 3.0 : 0.0;
}

/// pooled_kurtosis_signed floored at 0 (pbox: heavy tails only).
inline double pooled_kurtosis(std::size_t L, const KsLeaf* lv, const double* v,
                              double vmin) noexcept {
    return std::max(0.0, pooled_kurtosis_signed(L, lv, v, vmin));
}

/// ksmyth: kurtosis-adjusted log-scale Smyth empirical Bayes of the leaves' phi (regression).
/// phi_bar = sum S / sum U_eff (U_eff = H - H2 / H), s2_l = S_l / U_eff_l on d_eff = U_eff^2 /
/// H2; kappa4 = pooled_kurtosis at s2 (vmin 1e-18 phi_bar); d* = d_eff / (1 + kappa4 / 2); Smyth
/// on max(s2, 1e-4 phi_bar) with d* (d* >= 1); d0 >= 2; phi_l = (d0 s0^2 + d* s2) / (d0 + d*),
/// at least 1e-4 phi_bar. Returns d0 (+inf: every phi = phi_bar). y -> c y and w -> c w
/// invariant (phi scales as c^2 / c).
inline double ksmyth_fit(std::size_t L, const KsLeaf* lv, double* phi,
                         double* kappa4_out = nullptr) noexcept {
    const std::size_t m = L;
    LeafBuf<double> s2(m);
    LeafBuf<double> dst(m);
    LeafBuf<double> ueff(m);
    LeafBuf<bool> act(m);
    double s_tot = 0.0;
    double u_tot = 0.0;
    std::size_t n_good = 0U;
    for (std::size_t l = 0; l < m; ++l) {
        const KsLeaf& x = lv[l];
        ueff[l] = (x.cnt >= 2.0 && x.H > 0.0) ? x.H - x.H2 / x.H : 0.0;
        if (ueff[l] > 1e-18 * std::max(x.H, 1e-300)) {
            s_tot += x.S;
            u_tot += ueff[l];
            ++n_good;
        } else {
            ueff[l] = 0.0;
        }
    }
    const double phi_bar = (u_tot > 0.0) ? s_tot / u_tot : 0.0;
    if (kappa4_out != nullptr) {
        *kappa4_out = 0.0;
    }
    const auto flat = [&] {
        for (std::size_t l = 0; l < m; ++l) {
            phi[l] = phi_bar;
        }
        return std::numeric_limits<double>::infinity();
    };
    if (!(phi_bar > 0.0) || n_good < 2U) {
        return flat();
    }
    std::size_t n_act = 0U;
    for (std::size_t l = 0; l < m; ++l) {
        const double de = (ueff[l] > 0.0 && lv[l].H2 > 0.0) ? ueff[l] * ueff[l] / lv[l].H2 : 0.0;
        act[l] = de > 0.0;
        dst[l] = de;
        s2[l] = act[l] ? lv[l].S / ueff[l] : phi_bar;
        n_act += act[l] ? 1U : 0U;
    }
    if (n_act < 2U) {
        return flat();
    }
    LeafBuf<double> v(m);
    for (std::size_t l = 0; l < m; ++l) {
        v[l] = act[l] ? s2[l] : 0.0;
    }
    const double k4 = pooled_kurtosis(m, lv, v, 1e-18 * phi_bar);
    if (kappa4_out != nullptr) {
        *kappa4_out = k4;
    }
    LeafBuf<double> s2l(m);
    LeafBuf<double> dfit(m);
    for (std::size_t l = 0; l < m; ++l) {
        dst[l] = act[l] ? dst[l] / (1.0 + 0.5 * k4) : 0.0;
        s2l[l] = act[l] ? std::max(s2[l], 1e-4 * phi_bar) : 0.0;
        dfit[l] = (act[l] && dst[l] >= 1.0) ? dst[l] : 0.0;
    }
    const exp_noise::NoiseFit fit = exp_noise::smyth_fit(m, s2l, dfit);
    if (std::isinf(fit.d0) || !(fit.s02 > 0.0) || !std::isfinite(fit.s02)) {
        return flat();
    }
    const double d0 = std::max(fit.d0, 2.0);
    for (std::size_t l = 0; l < m; ++l) {
        const double p = act[l] ? (d0 * fit.s02 + dst[l] * s2[l]) / (d0 + dst[l]) : fit.s02;
        phi[l] = std::max(p, 1e-4 * phi_bar);
    }
    return d0;
}

/// welch: the Bessel-corrected within-child Welch floor of a regression child's noise Q (the G
/// noise, per child): c >= 2 rows: c / (c - 1) max(Q - G^2 / H, 0) (Q = sum g^2; the within-child
/// sum of squares for unit hessians); one row: (g - h mu_p)^2 = Q - 2 mu_p G H + mu_p^2 H^2 with
/// mu_p the parent's mean. A child of one outlier row then scores G^2 - Q_floor ~ 0.
inline double welch_floor_q(double G, double H, double c, double Q, double mu_p) noexcept {
    if (!(H > 0.0)) {
        return 0.0;
    }
    if (c >= 2.0) {
        return c / (c - 1.0) * std::max(Q - G * G / H, 0.0);
    }
    return std::max(Q - 2.0 * mu_p * G * H + mu_p * mu_p * H * H, 0.0);
}

/// pbox: the Pitman-Box fourth-moment Satterthwaite factor of a categorical ANOVA over C >= 3
/// used categories with counts n_c (N total): va = 1 + kappa4 max(sum 1 / n_c - (2 C - 1) / N, 0)
/// / (2 (C - 1)); the statistic and its degrees of freedom are divided by va (va = 1 at kappa4 =
/// 0: the Gaussian chi-square).
inline double pitman_box_va(const double* n_c, std::size_t n_cat, double kappa4) noexcept {
    if (!(kappa4 > 0.0)) {
        return 1.0;
    }
    double inv = 0.0;
    double tot = 0.0;
    double C = 0.0;
    for (std::size_t c = 0; c < n_cat; ++c) {
        if (n_c[c] > 0.0) {
            inv += 1.0 / std::max(n_c[c], 1.0);
            tot += n_c[c];
            C += 1.0;
        }
    }
    if (C < 3.0) {
        return 1.0;
    }
    const double ia = inv - (2.0 * C - 1.0) / std::max(tot, 1.0);
    return 1.0 + kappa4 * std::max(ia, 0.0) / std::max(2.0 * (C - 1.0), 1e-12);
}

} // namespace miter::exp_brd
