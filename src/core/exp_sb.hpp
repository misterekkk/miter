#pragma once

// MITER_EXP_BRD=sbtau (research switch, off by default; notes/port_fix/REPORT.md, Gemini's
// 2026-12-10 fix A3, notes/gemini_handoff_2026-12-10/HANDOFF.md Entry 2 and
// notes/gemfix/proto/e2patch.py strawderman_berger_B / _sb_tau2): a level's prior variance of its
// main effect (and of the interactions below it) from the smooth Strawderman-Berger posterior
// shrinkage instead of the hard method-of-moments truncation (c - df)_+.
//
// Model: c | gamma ~ (1 + gamma) chi2_df, prior B = gamma / (1 + gamma) ~ Uniform(0, 1). With
// u = 1 - B, a = df / 2 + 1 and z = c / 2 the posterior mean is
//   E[u | c, df] = (a / z) P(a + 1, z) / P(a, z)        (P = regularized lower incomplete gamma),
// B_SB = 1 - E[u] in [1e-6, 1 - 1e-6] (df >= 1, c >= 0 as in the prototype). The level's
//   B_eff = min(q_d B_SB, 1 - 1e-6), gamma = B_eff / (1 - B_eff), tau^2 = gamma nu / W
// (main: c = c_main, df = 1, W = sum w; interactions: c = c_int, df = s - 1, W = 2 W_int).
//
// Evaluation (no libm): for z < a + 1 the ratio of the two series
//   P(a, z) = z^a e^-z / Gamma(a + 1) S(a, z),  S(a, z) = sum_k z^k / prod_{j=1..k} (a + j),
// gives E[u] = a S(a + 1, z) / ((a + 1) S(a, z)) (no exponentials, exact at z = 0: a / (a + 1));
// for z >= a + 1 the Lentz continued fraction of Q(a, z) = 1 - P(a, z) and
// P(a + 1, z) = P(a, z) - z^a e^-z / Gamma(a + 1) give E[u] = (a / z) (1 - r / P(a, z)) with
// r = exp(a ln z - z - lgamma(a + 1)) (detm::log_det / exp_det / lgamma_det). Relative error vs
// scipy's gammainc < 1e-12 (gtest ExpSb.*, reference notes/port_fix/sb_ref.py). The prototype's
// two-term expansion at z <= 1e-4 a and its Gauss-Legendre fallback (P(a, z) < 1e-250) are
// replaced by the exact series, which covers both regimes.

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "core/det_math.hpp"

namespace miter::exp_sb {

namespace detail {

// S(a, z) = sum_k z^k / prod_{j=1..k} (a + j), for 0 <= z < a + 1 (terms fall from k = 1 on).
inline double series_s(double a, double z) noexcept {
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k < 100000; ++k) {
        term *= z / (a + static_cast<double>(k));
        sum += term;
        if (term <= 1e-17 * sum) {
            break;
        }
    }
    return sum;
}

// Q(a, z) by the modified Lentz continued fraction (z >= a + 1).
inline double upper_q(double a, double z) noexcept {
    constexpr double kTiny = 1e-300;
    double b = z + 1.0 - a;
    double c = 1.0 / kTiny;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i < 100000; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kTiny) {
            d = kTiny;
        }
        c = b + an / c;
        if (std::fabs(c) < kTiny) {
            c = kTiny;
        }
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) <= 1e-16) {
            break;
        }
    }
    const double lpre = a * detm::log_det(z) - z - detm::lgamma_det(a);
    return detm::exp_det(lpre) * h;
}

} // namespace detail

/// E[u | c, df] of the Strawderman-Berger model (a = df / 2 + 1, z = c / 2); df >= 1, c >= 0.
inline double sb_eu(double c, double df) noexcept {
    const double dfc = std::max(df, 1.0);
    const double cc = (c > 0.0 && std::isfinite(c)) ? c : (c > 0.0 ? 1e300 : 0.0);
    const double a = 0.5 * dfc + 1.0;
    const double z = 0.5 * cc;
    if (z < a + 1.0) {
        return a * detail::series_s(a + 1.0, z) / ((a + 1.0) * detail::series_s(a, z));
    }
    const double p = 1.0 - detail::upper_q(a, z);
    const double r = detm::exp_det(a * detm::log_det(z) - z - detm::lgamma_det(a + 1.0));
    return (a / z) * (1.0 - r / p);
}

/// B_SB(c, df) = 1 - E[u | c, df], clamped to [1e-6, 1 - 1e-6] (the prototype's clamp).
inline double sb_b(double c, double df) noexcept {
    return std::clamp(1.0 - sb_eu(c, df), 1e-6, 1.0 - 1e-6);
}

/// The prototype's _sb_tau2: tau^2 = gamma nu / W with B_eff = min(q B_SB(c, df), 1 - 1e-6),
/// gamma = B_eff / (1 - B_eff); 0 when W <= 1e-12, df <= 0 or q <= 0.
inline double sb_tau2(double c, double df, double q, double nu, double W) noexcept {
    if (!(W > 1e-12) || !(df > 0.0) || !(q > 0.0)) {
        return 0.0;
    }
    const double b_eff = std::min(q * sb_b(c, df), 1.0 - 1e-6);
    const double gam = b_eff / std::max(1.0 - b_eff, 1e-9);
    return gam * (nu / W);
}

} // namespace miter::exp_sb
