#pragma once

// MITER_EXP_A1 (research switch, exp/ugain2-b): closed-form look-elsewhere penalties for the
// family ranking of symmetric levels. Each family's best split has the statistic c = gain / nu
// (nu = the level's null scale, about one chi-square unit per splittable leaf); a scan of k
// cutpoints over s leaves inflates its null tail by a trial factor T, and the family is ranked by
// gain - nu * 2 ln T (PSEL's form, with T in place of PSEL's fitted m_eff).
//
// Ordered scans (axis feature, oblique direction, CTR column): the sum over s independent leaves
// of squared standardized partial sums is a squared s-dimensional Brownian bridge over the cut
// fraction t in [eps, 1 - eps], eps = min_data_in_leaf / rows per leaf. Its maximum has the tail
//   P(max > c) ~ c^{s/2} e^{-c/2} / (2^{s/2} Gamma(s/2)) [(1 - s/c) ln((1 - eps)^2 / eps^2) + 4/c],
// which for s = 1 is Miller & Siegmund (1982, Biometrics 38:1011), as coded in R maxstat's
// pLausen92: phi(b)(b - 1/b) ln((1 - eps)^2 / eps^2) + 4 phi(b) / b with c = b^2. T = that tail /
// P(chi2_s > c), clamped to [1, k] (Bonferroni over the k cutpoints tried).
// One-hot categoricals (C one-vs-rest cuts, not a scan): T = C (C >= 3).
// Grouped categoricals (categories sorted by G/H, C - 1 prefix cuts of a data-chosen order): the
// gain of any two-group partition is at most the full between-category statistic, chi2 with
// s (C - 1) degrees of freedom under the null, so T = P(chi2_{s(C-1)} > c) / P(chi2_s > c),
// clamped to [1, 2^{C-1} - 1] (Bonferroni over all partitions).
// Below the region where the asymptotics hold (c < s + 3 for scans, c < s (C - 1) for grouped
// categoricals) T is evaluated at that edge, so the ranking key gain - nu * 2 ln T stays
// increasing in the gain.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace miter::exp_a1 {

// ln P(chi2_dof > c) (regularized upper incomplete gamma Q(dof / 2, c / 2)), in logs so that it
// stays finite far in the tail. Series for x < a + 1, Lentz continued fraction otherwise.
inline double log_chi2_sf(double dof, double c) noexcept {
    if (!(c > 0.0)) {
        return 0.0;
    }
    const double a = 0.5 * dof;
    const double x = 0.5 * c;
    const double log_pref = -x + a * std::log(x) - std::lgamma(a);
    constexpr double kEps = 1e-15;
    constexpr int kMaxIter = 100000;
    if (x < a + 1.0) {
        double term = 1.0 / a;
        double sum = term;
        for (int i = 1; i < kMaxIter; ++i) {
            term *= x / (a + static_cast<double>(i));
            sum += term;
            if (term < sum * kEps) {
                break;
            }
        }
        const double p = std::exp(log_pref + std::log(sum)); // lower P(a, x)
        return std::log1p(-std::min(p, 1.0 - 1e-300));
    }
    constexpr double kTiny = 1e-300;
    double b = x + 1.0 - a;
    double cc = 1.0 / kTiny;
    double dd = 1.0 / b;
    double h = dd;
    for (int i = 1; i < kMaxIter; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        dd = an * dd + b;
        if (std::fabs(dd) < kTiny) {
            dd = kTiny;
        }
        cc = b + an / cc;
        if (std::fabs(cc) < kTiny) {
            cc = kTiny;
        }
        dd = 1.0 / dd;
        const double del = dd * cc;
        h *= del;
        if (std::fabs(del - 1.0) < kEps) {
            break;
        }
    }
    return log_pref + std::log(h);
}

// ln of the scanned tail above (s-dimensional Miller-Siegmund); needs c > s.
inline double log_scan_tail(double c, double s, double eps) noexcept {
    const double e = std::clamp(eps, 1e-9, 0.45);
    const double span = 2.0 * std::log((1.0 - e) / e);
    const double bracket = (1.0 - s / c) * span + 4.0 / c;
    return 0.5 * s * std::log(c) - 0.5 * c - 0.5 * s * std::log(2.0) - std::lgamma(0.5 * s) +
           std::log(std::max(bracket, 1e-300));
}

// 2 ln T for an ordered scan of k cutpoints over s leaves at statistic c.
inline double pen_scan(double c, double s, double eps, double k) noexcept {
    if (!(k > 1.0) || !(s >= 1.0)) {
        return 0.0;
    }
    const double ce = std::max(std::isfinite(c) ? c : 0.0, s + 3.0);
    const double log_t = log_scan_tail(ce, s, eps) - log_chi2_sf(s, ce);
    return 2.0 * std::clamp(log_t, 0.0, std::log(k));
}

// 2 ln T for C one-vs-rest categorical cuts.
inline double pen_onehot(double n_cats) noexcept {
    return n_cats >= 3.0 ? 2.0 * std::log(n_cats) : 0.0;
}

// 2 ln T for a grouped (sorted-ratio) categorical with C categories over s leaves at c.
inline double pen_grouped(double c, double s, double n_cats) noexcept {
    if (!(n_cats >= 2.0) || !(s >= 1.0)) {
        return 0.0;
    }
    const double dof = s * (n_cats - 1.0);
    const double ce = std::max(std::isfinite(c) ? c : 0.0, dof);
    const double log_t = log_chi2_sf(dof, ce) - log_chi2_sf(s, ce);
    // ln(2^{C-1} - 1): the number of two-group partitions.
    const double log_cap =
        (n_cats - 1.0) * std::log(2.0) + std::log1p(-std::exp(-(n_cats - 1.0) * std::log(2.0)));
    return 2.0 * std::clamp(log_t, 0.0, std::max(log_cap, 0.0));
}

} // namespace miter::exp_a1
