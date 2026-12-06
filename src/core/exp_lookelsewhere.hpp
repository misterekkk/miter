#pragma once

// MITER_EXP_A1 (research switch, exp/ugain2-b): closed-form look-elsewhere correction for the
// family ranking of symmetric levels. A family's best split has the statistic c = gain / nu
// (nu = the level's null scale, about one chi-square unit per splittable leaf, so a fixed cut
// over s leaves is about chi2_s under the null). The family's look-elsewhere-adjusted p-value is
// p_adj = 1 - (1 - P(chi2_s > c))^T(c) (Sidak; = T * P(chi2_s > c) in the tail, < 1 in the bulk),
// T = the trial factor of the family's scan (k = cutpoints, from the bins present), and families
// are ranked by nu * (-2 ln p_adj): by adjusted p-value, as in ctree / maxstat variable selection,
// in gain units so that PSEL's code path compares the scores. For large c, -2 ln p_adj ~ c - 2 ln T
// + (a term common to every family with the same c), i.e. PSEL's form gain - nu * 2 ln m_eff with
// m_eff = T.
//
// Ordered scans (axis feature, oblique direction, CTR column; k cutpoints): the sum over s
// independent leaves of squared standardized partial sums is a squared s-dimensional Brownian
// bridge over the cut fraction t in [eps, 1 - eps], eps = min_data_in_leaf / rows per leaf, whose
// maximum has the tail
//   P(max > c) ~ c^{s/2} e^{-c/2} / (2^{s/2} Gamma(s/2)) [(1 - s/c) ln((1 - eps)^2 / eps^2) + 4/c].
// For s = 1 this is Miller & Siegmund (1982, Biometrics 38:1011), as coded in R maxstat's
// pLausen92: phi(b)(b - 1/b) ln((1 - eps)^2 / eps^2) + 4 phi(b) / b with c = b^2 (s > 1 checked by
// simulation, notes/ugain2/IMPL_B.md). T = that tail / P(chi2_s > c), clamped to [1, k]
// (Bonferroni over the k cutpoints); below c = s + 3 + sqrt(2 s) (3 above the chi2_s mean plus one
// sd), where the expansion is not usable (it is not even decreasing in c there), T is held at its
// value at that edge, so p_adj stays decreasing in c.
// One-hot categoricals (C one-vs-rest cuts, not a scan): T = C (C >= 3).
// Grouped categoricals (categories sorted by G/H, C - 1 prefix cuts of a data-chosen order): the
// gain of any two-group partition is at most the full between-category statistic, chi2 with
// s (C - 1) degrees of freedom under the null, so p_adj = P(chi2_{s(C-1)} > c), kept between the
// single-cut p-value and Sidak over the 2^{C-1} - 1 partitions. A conservative bound.
// Negative c (B2 or UGAIN can rank non-positive gains): the score continues linearly below 0.

#include <algorithm>
#include <cmath>
#include <cstddef>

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

// ln T for an ordered scan of k cutpoints over s leaves at statistic c >= 0.
inline double log_trials_scan(double c, double s, double eps, double k) noexcept {
    if (!(k > 1.0)) {
        return 0.0;
    }
    const double ce = std::max(c, s + 3.0 + std::sqrt(2.0 * s));
    return std::clamp(log_scan_tail(ce, s, eps) - log_chi2_sf(s, ce), 0.0, std::log(k));
}

// ln(1 - (1 - p)^T) from ln p and ln T (Sidak: T independent tests): ~ ln T + ln p in the tail
// and < 0 (p_adj < 1, strictly decreasing in c) in the bulk, where T * p would pass 1.
inline double log_sidak(double lp, double lt) noexcept {
    if (lp + lt < -30.0) {
        return lp + lt;
    }
    if (!(lp < 0.0)) {
        return 0.0;
    }
    const double lcdf =
        (lp < -std::log(2.0)) ? std::log1p(-std::exp(lp)) : std::log(-std::expm1(lp));
    const double pm = -std::expm1(std::exp(lt) * lcdf);
    return (pm > 0.0) ? std::log(pm) : lp + lt;
}

// Kinds of family.
enum class Family { Scan, OneHot, Grouped };

// ln p_adj of a family at statistic c >= 0 over s leaves (k = cutpoints of a scan, or the number of
// categories C of a categorical).
inline double log_p_adj(Family fam, double c, double s, double eps, double k) noexcept {
    const double lp = log_chi2_sf(s, c);
    switch (fam) {
    case Family::Scan:
        return log_sidak(lp, log_trials_scan(c, s, eps, k));
    case Family::OneHot:
        return log_sidak(lp, (k >= 3.0) ? std::log(k) : 0.0);
    case Family::Grouped: {
        if (!(k >= 2.0)) {
            return lp;
        }
        // ln(2^{C-1} - 1): the number of two-group partitions.
        const double log_parts =
            (k - 1.0) * std::log(2.0) + std::log1p(-std::exp(-(k - 1.0) * std::log(2.0)));
        // hi >= lo always (log_sidak can round 1 ulp below lp at T = 1).
        const double hi = std::max(log_sidak(lp, std::max(log_parts, 0.0)), lp);
        return std::clamp(log_chi2_sf(s * (k - 1.0), c), lp, hi);
    }
    }
    return lp;
}

// The ranking score in units of the statistic: -2 ln p_adj, continued with slope 1 below c = 0.
inline double score(Family fam, double c, double s, double eps, double k) noexcept {
    const double cf = std::isfinite(c) ? c : ((c > 0.0) ? 1e300 : -1e300);
    return -2.0 * log_p_adj(fam, std::max(cf, 0.0), s, eps, k) + std::min(cf, 0.0);
}

} // namespace miter::exp_a1
