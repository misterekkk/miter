#pragma once

// Portable, deterministic elementary functions (issue #22): the same bits on every platform and
// compiler, unlike the system libm (glibc, Apple libm and the MSVC CRT round log / exp / lgamma /
// erfc differently in the last bits, and the research engine's discrete choices amplify that).
// Only IEEE basic operations (+ - * /, sqrt, floor, ldexp, bit casts) are used, all correctly
// rounded, and the build forbids FMA contraction (-ffp-contract=off, /fp:precise), so every
// platform evaluates the same sequence of roundings. Accuracy is a few ulp (relative ~1e-15),
// checked against libm by gtest DetMath.*; bit-identity with libm is not a goal.
//
// The polynomial style follows exp_noise's log1p_det (brd-speed round 2): Estrin's scheme for a
// short dependency chain.

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace miter::detm {

inline constexpr double kLn2Hi = 6.93147180369123816490e-01; // fdlibm split: k * kLn2Hi exact
inline constexpr double kLn2Lo = 1.90821492927058770002e-10;
inline constexpr double kLn2 = 0.6931471805599453094172321;
inline constexpr double kInvLn2 = 1.4426950408889634073599247;
inline constexpr double kSqrt2 = 1.4142135623730950488016887;
inline constexpr double kLnSqrt2Pi = 0.9189385332046727417803297; // 0.5 ln(2 pi)
inline constexpr double kInvSqrtPi = 0.5641895835477562869480795; // 1 / sqrt(pi)

namespace detail {

// 2 atanh(s) for |s| <= 0.1716 (s = (m - 1) / (m + 1), m in [sqrt(1/2), sqrt 2]), by its series to
// s^23: truncation < 1e-17 relative.
inline double log_atanh_series(double sv) noexcept {
    const double z = sv * sv;
    const double z2 = z * z;
    const double z4 = z2 * z2;
    const double z8 = z4 * z4;
    const double e0 = (1.0 / 3.0) + z * (1.0 / 5.0);
    const double e1 = (1.0 / 7.0) + z * (1.0 / 9.0);
    const double e2 = (1.0 / 11.0) + z * (1.0 / 13.0);
    const double e3 = (1.0 / 15.0) + z * (1.0 / 17.0);
    const double e4 = (1.0 / 19.0) + z * (1.0 / 21.0);
    const double f0 = e0 + z2 * e1;
    const double f1 = e2 + z2 * e3;
    const double f2 = e4 + z2 * (1.0 / 23.0);
    const double p = (f0 + z4 * f1) + z8 * f2;
    return 2.0 * sv + 2.0 * sv * (z * p);
}

// Splits a positive, finite, normal u into u = 2^k m, m in (sqrt(1/2), sqrt 2].
inline double split_mantissa(double u, double& k) noexcept {
    const auto bits = std::bit_cast<std::uint64_t>(u);
    const auto k0 = static_cast<std::int64_t>((bits >> 52U) & 0x7ffU) - 1023;
    double m = std::bit_cast<double>((bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL);
    const bool big = m > kSqrt2;
    m = big ? m * 0.5 : m;
    k = static_cast<double>(big ? k0 + 1 : k0);
    return m;
}

} // namespace detail

// ln(x). x < 0 or NaN: NaN; 0: -inf; +inf: +inf. Subnormals are scaled into the normal range.
inline double log_det(double x) noexcept {
    if (!(x > 0.0)) {
        return (x == 0.0) ? -std::numeric_limits<double>::infinity()
                          : std::numeric_limits<double>::quiet_NaN();
    }
    if (!(x < std::numeric_limits<double>::infinity())) {
        return x;
    }
    double shift = 0.0;
    if (x < std::numeric_limits<double>::min()) {
        x *= 18014398509481984.0; // 2^54
        shift = 54.0;
    }
    double k = 0.0;
    const double m = detail::split_mantissa(x, k);
    k -= shift;
    const double f = m - 1.0;
    const double logm = detail::log_atanh_series(f / (2.0 + f));
    return k * kLn2Hi + (logm + k * kLn2Lo);
}

// ln(1 + x) for finite x > -1 with 1 + x a normal number (callers guard the rest). Branch-free
// (vectorizable): the hot path of exp_noise::sec_h. The rounding of 1 + x is corrected by
// (x - (u - 1)) / u. The former exp_noise::log1p_det, moved here unchanged.
inline double log1p_det(double x) noexcept {
    const double u = 1.0 + x;
    double k = 0.0;
    const double m = detail::split_mantissa(u, k);
    const double f = m - 1.0;
    const double logm = detail::log_atanh_series(f / (2.0 + f));
    const double c = (x - (u - 1.0)) / u; // 0 when 1 + x is exact
    return k * kLn2Hi + (logm + (c + k * kLn2Lo));
}

// ln(1 + x) for any x: x = -1 gives -inf, x < -1 or NaN NaN, +inf +inf.
inline double log1p_safe_det(double x) noexcept {
    const double u = 1.0 + x;
    if (!(u > 0.0)) {
        return (u == 0.0) ? -std::numeric_limits<double>::infinity()
                          : std::numeric_limits<double>::quiet_NaN();
    }
    if (!(u < std::numeric_limits<double>::infinity())) {
        return u;
    }
    if (u < std::numeric_limits<double>::min()) {
        return log_det(u);
    }
    return log1p_det(x);
}

// e^x. Range reduction x = k ln 2 + r, |r| <= ln2 / 2 (Cody-Waite, k ln2_hi exact), Taylor series
// of e^r to r^13 (truncation < 5e-18 relative), then the exact scaling by 2^k (ldexp).
inline double exp_det(double x) noexcept {
    if (std::isnan(x)) {
        return x;
    }
    if (x > 709.782712893384) {
        return std::numeric_limits<double>::infinity();
    }
    if (x < -745.1332191019412) {
        return 0.0;
    }
    const double k = std::floor(x * kInvLn2 + 0.5);
    const double r = (x - k * kLn2Hi) - k * kLn2Lo;
    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double r8 = r4 * r4;
    // c_j = 1 / j!, j = 0..13, paired by Estrin.
    const double a0 = 1.0 + r;
    const double a1 = (1.0 / 2.0) + r * (1.0 / 6.0);
    const double a2 = (1.0 / 24.0) + r * (1.0 / 120.0);
    const double a3 = (1.0 / 720.0) + r * (1.0 / 5040.0);
    const double a4 = (1.0 / 40320.0) + r * (1.0 / 362880.0);
    const double a5 = (1.0 / 3628800.0) + r * (1.0 / 39916800.0);
    const double a6 = (1.0 / 479001600.0) + r * (1.0 / 6227020800.0);
    const double b0 = a0 + r2 * a1;
    const double b1 = a2 + r2 * a3;
    const double b2 = a4 + r2 * a5;
    const double c0 = b0 + r4 * b1;
    const double c1 = b2 + r4 * a6;
    const double p = c0 + r8 * c1;
    return std::ldexp(p, static_cast<int>(k));
}

// e^x - 1, accurate near 0 (Taylor to x^16 for |x| < 0.25, else exp_det(x) - 1, where the
// cancellation costs at most a factor ~4.5 in relative error).
inline double expm1_det(double x) noexcept {
    if (std::isnan(x)) {
        return x;
    }
    if (std::fabs(x) < 0.25) {
        // x (1 + x/2 (1 + x/3 (1 + ... (1 + x/16)))) by Horner: every factor is close to 1.
        double s = 1.0;
        for (int j = 16; j >= 2; --j) {
            s = 1.0 + s * (x / static_cast<double>(j));
        }
        return x * s;
    }
    return exp_det(x) - 1.0;
}

// ln Gamma(x) for x > 0 (x = 0: +inf; x < 0 or NaN: NaN). Below 10 the recurrence
// Gamma(x) = Gamma(x + n) / (x (x + 1) ... (x + n - 1)) moves x to [10, 11), where Stirling's
// series to x^-11 has truncation < 3e-15 absolute.
inline double lgamma_det(double x) noexcept {
    if (!(x > 0.0)) {
        return (x == 0.0) ? std::numeric_limits<double>::infinity()
                          : std::numeric_limits<double>::quiet_NaN();
    }
    if (!(x < std::numeric_limits<double>::infinity())) {
        return x;
    }
    double shift = 0.0;
    if (x < 10.0) {
        double prod = 1.0;
        while (x < 10.0) {
            prod *= x;
            x += 1.0;
        }
        shift = log_det(prod);
    }
    const double inv = 1.0 / x;
    const double f = inv * inv;
    // 1/(12x) - 1/(360x^3) + 1/(1260x^5) - 1/(1680x^7) + 1/(1188x^9) - 691/(360360x^11)
    const double series =
        inv * ((1.0 / 12.0) -
               f * ((1.0 / 360.0) -
                    f * ((1.0 / 1260.0) -
                         f * ((1.0 / 1680.0) - f * ((1.0 / 1188.0) - f * (691.0 / 360360.0))))));
    return ((x - 0.5) * log_det(x) - x + kLnSqrt2Pi + series) - shift;
}

// erfc(x). |x| < 1: 1 - erf by erf's Maclaurin series (erfc >= 0.157 there, so 1 - erf loses
// nothing); else the continued fraction
//   erfc(z) = e^{-z^2} / sqrt(pi) * 1 / (z + (1/2) / (z + 1 / (z + (3/2) / (z + ...))))
// evaluated bottom-up over a fixed depth of 200 (relative error < 4e-16 for z >= 1).
inline double erfc_det(double x) noexcept {
    if (std::isnan(x)) {
        return x;
    }
    const double z = std::fabs(x);
    double r = 0.0;
    if (z < 1.0) {
        // erf(z) = 2/sqrt(pi) sum_n (-1)^n z^(2n+1) / (n! (2n+1)), to n = 30 (term < 1e-30).
        const double z2 = z * z;
        double term = z; // (-1)^n z^(2n+1) / n!
        double sum = z;
        for (int n = 1; n <= 30; ++n) {
            term *= -z2 / static_cast<double>(n);
            sum += term / static_cast<double>(2 * n + 1);
        }
        const double erf = 2.0 * kInvSqrtPi * sum;
        r = 1.0 - erf;
        return (x < 0.0) ? 1.0 + erf : r;
    }
    if (z > 27.3) {
        r = 0.0; // below the smallest subnormal
    } else {
        double t = z;
        for (int j = 200; j >= 1; --j) {
            t = z + (0.5 * static_cast<double>(j)) / t;
        }
        // e^{-z^2} with z^2 split exactly: z = zh + zl, zh with 26 significant bits, so zh^2 is
        // exact and the rounding of z^2 (up to 7e-14 relative at z = 27) does not enter.
        const double zh =
            std::bit_cast<double>(std::bit_cast<std::uint64_t>(z) & 0xfffffffff8000000ULL);
        const double zl = z - zh;
        r = exp_det(-zh * zh) * exp_det(-(zl * (z + zh))) * kInvSqrtPi / t;
    }
    return (x < 0.0) ? 2.0 - r : r;
}

// 1 / (1 + e^{-z}) (logistic), with the e^{-z} of exp_det.
inline double sigmoid_det(double z) noexcept {
    return 1.0 / (1.0 + exp_det(-z));
}

// sin(x) and cos(x) for |x| up to ~1e5 (the RNG's Box-Muller angles are in [0, 2 pi)): Cody-Waite
// reduction by pi/2 in three parts (k * kPio2Hi and k * kPio2Mid exact for |k| < 2^20), then Taylor
// series on |r| <= pi/4 to r^17 / r^18 (truncation < 1e-19), quadrant by k mod 4.
inline void sincos_det(double x, double& s, double& c) noexcept {
    if (!std::isfinite(x)) {
        s = std::numeric_limits<double>::quiet_NaN();
        c = s;
        return;
    }
    constexpr double kTwoOverPi = 0.63661977236758134307553505349006;
    constexpr double kPio2Hi = 1.57079632673412561417e+00;  // fdlibm pio2_1 (33 bits)
    constexpr double kPio2Mid = 6.07710050650619224932e-11; // pio2_2 (33 bits)
    constexpr double kPio2Lo = 2.02226624879595063154e-21;  // pio2_2t
    const double k = std::floor(x * kTwoOverPi + 0.5);
    const double r = ((x - k * kPio2Hi) - k * kPio2Mid) - k * kPio2Lo;
    const double r2 = r * r;
    const double r4 = r2 * r2;
    const double r8 = r4 * r4;
    // sin r = r (1 + r2 P(r2)), P's coefficients (-1)^j / (2j+1)!, j = 1..8, by Estrin.
    const double sa0 = (-1.0 / 6.0) + r2 * (1.0 / 120.0);
    const double sa1 = (-1.0 / 5040.0) + r2 * (1.0 / 362880.0);
    const double sa2 = (-1.0 / 39916800.0) + r2 * (1.0 / 6227020800.0);
    const double sa3 = (-1.0 / 1307674368000.0) + r2 * (1.0 / 355687428096000.0);
    const double sp = (sa0 + r4 * sa1) + r8 * (sa2 + r4 * sa3);
    const double sn = r + r * (r2 * sp);
    // cos r = 1 - r2 / 2 + r4 Q(r2), Q's coefficients (-1)^j / (2j)!, j = 2..9.
    const double ca0 = (1.0 / 24.0) + r2 * (-1.0 / 720.0);
    const double ca1 = (1.0 / 40320.0) + r2 * (-1.0 / 3628800.0);
    const double ca2 = (1.0 / 479001600.0) + r2 * (-1.0 / 87178291200.0);
    const double ca3 = (1.0 / 20922789888000.0) + r2 * (-1.0 / 6402373705728000.0);
    const double cq = (ca0 + r4 * ca1) + r8 * (ca2 + r4 * ca3);
    const double cs = (1.0 - 0.5 * r2) + r4 * cq;
    const double q = k - 4.0 * std::floor(k * 0.25); // k mod 4, exact
    if (q == 0.0) {
        s = sn;
        c = cs;
    } else if (q == 1.0) {
        s = cs;
        c = -sn;
    } else if (q == 2.0) {
        s = -sn;
        c = -cs;
    } else {
        s = -cs;
        c = sn;
    }
}

} // namespace miter::detm
