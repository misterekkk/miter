// Portable elementary functions (core/det_math.hpp, issue #22): accuracy against the system libm
// (a reference only; bit-identity with it is not a goal), special values, and pinned bit patterns
// that every platform must reproduce (the point of the functions).

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <random>

#include "core/det_math.hpp"

namespace {

namespace dm = miter::detm;

double rel(double a, double r) {
    return (r == 0.0) ? std::fabs(a) : std::fabs(a - r) / std::fabs(r);
}

TEST(DetMath, LogMatchesLibm) {
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<double> U(-700.0, 700.0);
    double worst = 0.0;
    for (int i = 0; i < 200000; ++i) {
        const double x = std::exp(U(rng));
        if (std::fabs(x - 1.0) < 1e-3) {
            continue; // log ~ 0: relative error is not meaningful there (absolute below)
        }
        worst = std::max(worst, rel(dm::log_det(x), std::log(x)));
    }
    EXPECT_LT(worst, 4e-16);
    for (const double x : {0.999, 0.9999999, 1.0000001, 1.001}) {
        EXPECT_NEAR(dm::log_det(x), std::log(x), 2e-16);
    }
    EXPECT_EQ(dm::log_det(1.0), 0.0);
    EXPECT_NEAR(dm::log_det(5e-324), std::log(5e-324), 1e-12);
    EXPECT_NEAR(dm::log_det(1e-310), std::log(1e-310), 1e-12);
    EXPECT_EQ(dm::log_det(0.0), -std::numeric_limits<double>::infinity());
    EXPECT_TRUE(std::isnan(dm::log_det(-1.0)));
    EXPECT_TRUE(std::isnan(dm::log_det(std::numeric_limits<double>::quiet_NaN())));
    EXPECT_EQ(dm::log_det(std::numeric_limits<double>::infinity()),
              std::numeric_limits<double>::infinity());
}

TEST(DetMath, ExpMatchesLibm) {
    std::mt19937_64 rng(2);
    std::uniform_real_distribution<double> U(-740.0, 709.0);
    double worst = 0.0;
    for (int i = 0; i < 200000; ++i) {
        const double x = U(rng);
        const double r = std::exp(x);
        if (r < std::numeric_limits<double>::min()) {
            continue; // subnormal results: fewer significant bits
        }
        worst = std::max(worst, rel(dm::exp_det(x), r));
    }
    EXPECT_LT(worst, 6e-16);
    EXPECT_EQ(dm::exp_det(0.0), 1.0);
    EXPECT_EQ(dm::exp_det(800.0), std::numeric_limits<double>::infinity());
    EXPECT_EQ(dm::exp_det(-800.0), 0.0);
    EXPECT_NEAR(dm::exp_det(-744.0) / std::exp(-744.0), 1.0, 1e-3); // subnormal: a few bits
    EXPECT_EQ(dm::exp_det(-std::numeric_limits<double>::infinity()), 0.0);
    EXPECT_TRUE(std::isnan(dm::exp_det(std::numeric_limits<double>::quiet_NaN())));
}

TEST(DetMath, Expm1AndLog1p) {
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> U(-30.0, 3.0);
    double w1 = 0.0;
    double w2 = 0.0;
    for (int i = 0; i < 100000; ++i) {
        const double a = std::exp(U(rng));
        for (const double x : {a, -a}) {
            w1 = std::max(w1, rel(dm::expm1_det(x), std::expm1(x)));
            if (x > -1.0) {
                w2 = std::max(w2, rel(dm::log1p_safe_det(x), std::log1p(x)));
            }
        }
    }
    EXPECT_LT(w1, 2e-15);
    EXPECT_LT(w2, 2e-15);
    EXPECT_EQ(dm::log1p_safe_det(-1.0), -std::numeric_limits<double>::infinity());
    EXPECT_TRUE(std::isnan(dm::log1p_safe_det(-2.0)));
    EXPECT_EQ(dm::expm1_det(0.0), 0.0);
}

TEST(DetMath, LgammaMatchesLibm) {
    std::mt19937_64 rng(4);
    std::uniform_real_distribution<double> U(-20.0, 15.0);
    double worst = 0.0;
    for (int i = 0; i < 100000; ++i) {
        const double x = std::exp(U(rng)); // 2e-9 .. 3e6
        const double r = std::lgamma(x);
        // Absolute error near the zeros at 1 and 2, relative elsewhere.
        const double err = std::fabs(dm::lgamma_det(x) - r) / std::max(1.0, std::fabs(r));
        worst = std::max(worst, err);
    }
    EXPECT_LT(worst, 1e-14);
    EXPECT_NEAR(dm::lgamma_det(0.5), 0.5 * std::log(3.14159265358979323846), 4e-15);
    EXPECT_NEAR(dm::lgamma_det(1.0), 0.0, 4e-15); // 12.8 - 12.8 after the shift to [10, 11)
    EXPECT_NEAR(dm::lgamma_det(2.0), 0.0, 4e-15);
    EXPECT_EQ(dm::lgamma_det(0.0), std::numeric_limits<double>::infinity());
}

TEST(DetMath, ErfcMatchesLibm) {
    double worst = 0.0;
    for (int i = -60000; i <= 270000; ++i) {
        const double x = 1e-4 * static_cast<double>(i); // -6 .. 27
        const double r = std::erfc(x);
        if (r < std::numeric_limits<double>::min()) {
            continue;
        }
        worst = std::max(worst, rel(dm::erfc_det(x), r));
    }
    EXPECT_LT(worst, 5e-15);
    EXPECT_EQ(dm::erfc_det(40.0), 0.0);
    EXPECT_EQ(dm::erfc_det(-40.0), 2.0);
}

// The bits every platform must produce (computed once; a change here means the functions changed,
// which changes every BRD fit's hashes too).
TEST(DetMath, SinCosMatchesLibm) {
    double max_err = 0.0;
    for (int i = -20000; i <= 20000; ++i) {
        const double x = static_cast<double>(i) * 3.3e-4 * 3.0; // [-19.8, 19.8]
        double s = 0.0;
        double c = 0.0;
        dm::sincos_det(x, s, c);
        max_err = std::max(max_err, std::fabs(s - std::sin(x)));
        max_err = std::max(max_err, std::fabs(c - std::cos(x)));
    }
    EXPECT_LT(max_err, 4e-16);
    double s = 1.0;
    double c = 1.0;
    dm::sincos_det(0.0, s, c);
    EXPECT_EQ(s, 0.0);
    EXPECT_EQ(c, 1.0);
    std::uint64_t h = 1469598103934665603ULL;
    for (const double x : {0.1, 0.7, 1.3, 2.5, 3.9, 5.5, 6.2}) {
        dm::sincos_det(x, s, c);
        h = (h ^ std::bit_cast<std::uint64_t>(s)) * 1099511628211ULL;
        h = (h ^ std::bit_cast<std::uint64_t>(c)) * 1099511628211ULL;
    }
    std::printf("sincos pinned hash %016llx\n", static_cast<unsigned long long>(h));
    EXPECT_EQ(h, 0xa9a8cd92b2ec8582ULL) << "update the pin only when det_math changes on purpose";
}

TEST(DetMath, PinnedBits) {
    const auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };
    const double xs[] = {0.1, 0.7, 1.3, 2.5, 10.0, 123.456, 1e-7, 1e10};
    std::uint64_t h = 1469598103934665603ULL;
    for (const double x : xs) {
        for (const double v :
             {dm::log_det(x), dm::exp_det(x - 1.0), dm::exp_det(-x), dm::lgamma_det(x),
              dm::log1p_det(x), dm::expm1_det(-x * 0.01), dm::erfc_det(x * 0.5)}) {
            h = (h ^ bits(v)) * 1099511628211ULL;
        }
    }
    std::printf("det_math pinned hash %016llx\n", static_cast<unsigned long long>(h));
    EXPECT_EQ(h, 0xa9ec72baec49b89eULL) << "update the pin only when det_math changes on purpose";
}

} // namespace
