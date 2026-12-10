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
#include <limits>
#include <vector>

#include "core/det_math.hpp"

namespace miter::exp_a1 {

// ln P(chi2_dof > c) (regularized upper incomplete gamma Q(dof / 2, c / 2)), in logs so that it
// stays finite far in the tail. Series for x < a + 1, Lentz continued fraction otherwise.
inline double log_chi2_sf(double dof, double c) noexcept {
    if (!(c > 0.0)) {
        return 0.0;
    }
    const double a = 0.5 * dof;
    const double x = 0.5 * c;
    const double log_pref = -x + a * detm::log_det(x) - detm::lgamma_det(a);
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
        const double p = detm::exp_det(log_pref + detm::log_det(sum)); // lower P(a, x)
        return detm::log1p_det(-std::min(p, 1.0 - 1e-300));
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
    return log_pref + detm::log_det(h);
}

// ln of the scanned tail above (s-dimensional Miller-Siegmund); needs c > s.
inline double log_scan_tail(double c, double s, double eps) noexcept {
    const double e = std::clamp(eps, 1e-9, 0.45);
    const double span = 2.0 * detm::log_det((1.0 - e) / e);
    const double bracket = (1.0 - s / c) * span + 4.0 / c;
    return 0.5 * s * detm::log_det(c) - 0.5 * c - 0.5 * s * detm::log_det(2.0) -
           detm::lgamma_det(0.5 * s) + detm::log_det(std::max(bracket, 1e-300));
}

// ln T for an ordered scan of k cutpoints over s leaves at statistic c >= 0.
inline double log_trials_scan(double c, double s, double eps, double k) noexcept {
    if (!(k > 1.0)) {
        return 0.0;
    }
    const double ce = std::max(c, s + 3.0 + std::sqrt(2.0 * s));
    return std::clamp(log_scan_tail(ce, s, eps) - log_chi2_sf(s, ce), 0.0, detm::log_det(k));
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
    const double lcdf = (lp < -detm::log_det(2.0)) ? detm::log1p_det(-detm::exp_det(lp))
                                                   : detm::log_det(-detm::expm1_det(lp));
    const double pm = -detm::expm1_det(detm::exp_det(lt) * lcdf);
    return (pm > 0.0) ? detm::log_det(pm) : lp + lt;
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
        return log_sidak(lp, (k >= 3.0) ? detm::log_det(k) : 0.0);
    case Family::Grouped: {
        if (!(k >= 2.0)) {
            return lp;
        }
        // ln(2^{C-1} - 1): the number of two-group partitions.
        const double log_parts = (k - 1.0) * detm::log_det(2.0) +
                                 detm::log1p_det(-detm::exp_det(-(k - 1.0) * detm::log_det(2.0)));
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

// MITER_EXP_A1=sf (A1-SF, exp/a1sf, notes/full/A1SF_REPORT.md): A1's p-values recalibrated per
// family class on SFLIP shadow growths of the fit's first tree (the null of the same data; the
// same shadows as MITER_EXP_MAXT). A1's p_adj is exact for a one-cut feature but conservative by
// 2-12x for scans and grouped categoricals (lambda shrink, the bridge approximation, the
// chi2_{C-1} bound), so families of different kinds are not equally likely to win under the null.
// With the cumulative hazard V = -ln(1 - p_adj) (V ~ Exp(1) if p_adj is exact), a class is modelled
// as theta V^beta ~ Exp(1) (Weibull in V; beta = theta = 1 is A1 itself), fitted by maximum
// likelihood on the shadows' statistics (one per candidate family per level and shadow). A family
// at c <= 0 has p_adj = 1 exactly (V infinite; it happens with MITER_EXP_UGAIN's debiased gain):
// that atom has mass pi = its share of the shadow statistics, and the Weibull is fitted to the
// others (a hurdle model). The recalibrated p-value is P(null statistic >= c):
//   p_sf = (1 - pi) (1 - exp(-H(V))),  H(V) = theta V^beta for V >= V0,
//                                       H(V) = theta V0^beta (V / V0) below V0,
// and p_sf = 1 at p_adj = 1. V0 = the smallest V seen in the shadows: inside the shadows' range
// the fit, beyond it (signal stronger than any null shadow) A1's tail shape scaled to meet the
// fit, so the tail is never an extrapolated power. No table: the shape is A1's, the scale is
// measured on the fit's own data.

// ln V = ln(-ln(1 - p)) from ln p; +inf when p = 1.
inline double log_hazard(double lp) noexcept {
    if (lp < -30.0) {
        return lp; // V = p (1 + p / 2 + ...)
    }
    if (!(lp < 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    const double v = (lp < -detm::log_det(2.0)) ? -detm::log1p_det(-detm::exp_det(lp))
                                                : -detm::log_det(-detm::expm1_det(lp));
    return detm::log_det(v);
}

// One class's calibration (on = false: A1 unchanged).
struct SfCal {
    bool on = false;
    double beta = 1.0;
    double log_theta = 0.0;
    double log_v0 = 0.0;
    double log1m_pi = 0.0; // ln(1 - pi), pi = share of statistics with p_adj = 1
    double n_obs = 0.0;    // all statistics
    double n_cens = 0.0;   // those with p_adj = 1
};

// ln p_sf from A1's ln p_adj.
inline double log_p_sf(double lp, const SfCal& cal) noexcept {
    if (!cal.on) {
        return lp;
    }
    const double lv = log_hazard(lp);
    if (!std::isfinite(lv)) {
        return 0.0;
    }
    const double lh = (lv >= cal.log_v0)
                          ? cal.log_theta + cal.beta * lv
                          : cal.log_theta + cal.beta * cal.log_v0 + (lv - cal.log_v0);
    if (lh < -30.0) {
        return cal.log1m_pi + lh;
    }
    const double hz = detm::exp_det(lh);
    return cal.log1m_pi + detm::log_det(-detm::expm1_det(-hz));
}

// Penalized maximum-likelihood Weibull fit of theta V^beta ~ Exp(1) to the statistics ln V
// (finite); n_cens more had p_adj = 1 (the atom, pi = n_cens / all). ln beta has a N(0, prior_sd^2)
// prior centred on A1's own shape (beta = 1), so a class with few shadow statistics keeps A1's
// shape and only its scale theta is measured; with many, the data decide. Needs at least
// min_events events with some spread; otherwise returns on = false. beta in [0.25, 4]. The
// penalized profile score in beta, d (1 / beta + mean_events(ln V) - sum V^beta ln V / sum V^beta)
// - ln beta / (prior_sd^2 beta), is decreasing there: bisection.
inline SfCal fit_sf(const std::vector<double>& logv, double n_cens, std::size_t min_events = 4U,
                    double prior_sd = 0.5) {
    SfCal cal;
    const std::size_t d = logv.size();
    cal.n_obs = static_cast<double>(d) + n_cens;
    cal.n_cens = n_cens;
    if (d < min_events) {
        return cal;
    }
    double xmin = logv[0];
    double xmax = logv[0];
    double mean_ev = 0.0;
    for (const double x : logv) {
        xmin = std::min(xmin, x);
        xmax = std::max(xmax, x);
        mean_ev += x;
    }
    mean_ev /= static_cast<double>(d);
    if (!(xmax - xmin > 1e-9)) {
        return cal;
    }
    // sums of exp(beta (x - xmax)) and of that times x.
    const auto sums = [&](double beta, double& s0, double& s1) {
        s0 = 0.0;
        s1 = 0.0;
        for (const double x : logv) {
            const double w = detm::exp_det(beta * (x - xmax));
            s0 += w;
            s1 += w * x;
        }
    };
    const auto score = [&](double beta) {
        double s0 = 0.0;
        double s1 = 0.0;
        sums(beta, s0, s1);
        return static_cast<double>(d) * (1.0 / beta + mean_ev - s1 / s0) -
               detm::log_det(beta) / (prior_sd * prior_sd * beta);
    };
    double lo = 0.25;
    double hi = 4.0;
    double beta = 1.0;
    if (score(lo) <= 0.0) {
        beta = lo;
    } else if (score(hi) >= 0.0) {
        beta = hi;
    } else {
        for (int it = 0; it < 60; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (score(mid) > 0.0) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        beta = 0.5 * (lo + hi);
    }
    double s0 = 0.0;
    double s1 = 0.0;
    sums(beta, s0, s1);
    cal.on = true;
    cal.beta = beta;
    // theta = d / sum V^beta, sum V^beta = exp(beta xmax) s0.
    cal.log_theta = detm::log_det(static_cast<double>(d)) - beta * xmax - detm::log_det(s0);
    cal.log_v0 = xmin;
    cal.log1m_pi = detm::log_det(static_cast<double>(d) / cal.n_obs);
    return cal;
}

} // namespace miter::exp_a1
